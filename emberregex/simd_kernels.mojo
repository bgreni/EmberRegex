"""Shuffle-based SIMD kernels (Hyperscan-style shufti/truffle).

Both kernels answer "which of these W input bytes belong to a fixed set of
up to 256 byte values?" using nibble-indexed table lookups instead of
per-byte table walks. The set is encoded at compile time into two 16-entry
tables; the scanners load simd_width_of[DType.uint8]() input bytes per
iteration regardless of platform.

- Shufti: candidate = lo_tbl[b & 0xF] & hi_tbl[b >> 4] != 0. Exact when the
  set's distinct high nibbles fit 8 bucket bits; cheapest (2 shuffles).
- Truffle: the set as a 16x16 bitmap split into two 16-entry tables (high
  nibbles 0-7 in t0, 8-15 in t1), row selected by lo nibble, bit by hi
  nibble. Encodes any byte set exactly (3 shuffles + select).

Kernels are only selected when the target has a native byte shuffle
(HAS_FAST_BYTE_SHUFFLE); elsewhere _dynamic_shuffle would expand to scalar
code slower than the table walk it replaces.

This module also hosts the *wide* table lookups (32 and 64 entries) that
back the Sheng shuffle DFA. A single index vector is still 16 lanes; what
widens is the table. AArch64 `tbl` takes a 1-4 register table operand
(vtbl1/2/4), so 32- and 64-entry lookups are one instruction there. x86
`pshufb` has no multi-register form, so wide lookups are NEON-only —
HAS_WIDE_BYTE_SHUFFLE gates them and other targets stay at 16 entries.
"""

from std.bit import count_trailing_zeros, pop_count
from std.math import iota
from std.memory import pack_bits
from std.sys import simd_width_of
from std.sys.info import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic

from .charset import BITMAP_WIDTH
from .simd_scan import (
    NARROW_MIN,
    NARROW_NEAR,
    NARROW_STEPS,
    first_lane_index,
    lane_bits,
    last_lane_index,
)
from .static_bytes import (
    pack_int_lists,
    static_bytes,
    table_bytes,
    unpack_int_lists,
)

# A nibble has 16 values — this is the lookup-table entry count for
# shufti/truffle/Teddy masks, NOT a vector width. Scan loops process
# simd_width_of[DType.uint8]() bytes per iteration; _dynamic_shuffle
# handles index vectors wider than the 16-entry table.
comptime NIBBLE_TABLE_SIZE = 16


enum AccelKind(Writable):
    """How a byte set is encoded as two nibble tables (`build_nib_masks`)."""

    case shufti
    """One bucket bit per distinct high nibble; exact for <= 8 of them
    (`shufti_encodable`)."""
    case truffle
    """A 16x16 membership bitmap; encodes any byte set."""


# has_sse4 is the x86 proxy for SSSE3 pshufb (SSE4 implies SSSE3).
comptime HAS_FAST_BYTE_SHUFFLE = (
    CompilationTarget.has_neon() or CompilationTarget.has_sse4()
)

# Multi-register table lookup (`tbl` with 2 or 4 table registers). NEON
# only: pshufb reads a single 16-byte register, and emulating 32/64 entries
# with 2-4 pshufb plus blends puts 3+ dependent ops on a chain that Sheng
# executes once per input byte.
comptime HAS_WIDE_BYTE_SHUFFLE = CompilationTarget.has_neon()

# One tbl/pshufb produces 16 result bytes, so the index vector is one
# 128-bit register no matter how wide the table is.
comptime SHUFFLE_INDEX_LANES = 16
comptime _ShuffleIndex = SIMD[DType.uint8, SHUFFLE_INDEX_LANES]

# 1 << (hi & 7) via lookup, indexed directly by the hi nibble (0..15).
comptime _POW2_HI = SIMD[DType.uint8, NIBBLE_TABLE_SIZE](
    1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
)

comptime _NibbleTable = SIMD[DType.uint8, NIBBLE_TABLE_SIZE]


@always_inline
def nibble_lookup[
    W: SIMDLength, //
](table: _NibbleTable, indices: SIMD[DType.uint8, W]) -> SIMD[DType.uint8, W]:
    """Per-lane table lookup: out[i] = table[indices[i]].

    Sole wrapper over the unstable `_dynamic_shuffle` API (single point of
    repair). Lowers to one tbl/pshufb per 16 index lanes. All callers pass
    indices < 16 by construction (nibbles), so the differing x86/NEON
    out-of-range semantics are never exercised.
    """
    return table._dynamic_shuffle(indices)


@always_inline
def table_lookup_32(
    table: SIMD[DType.uint8, 32], indices: _ShuffleIndex
) -> _ShuffleIndex:
    """Per-lane 32-entry lookup: out[i] = table[indices[i]].

    One `tbl` with a 2-register table (vtbl2). Measured at the same
    throughput as the 16-entry form on Apple silicon, so widening a DFA
    from 16 to 32 states is free.

    Indices must be < 32; out-of-range lanes read as 0 (NEON tbl), which
    no caller relies on.
    """
    return llvm_intrinsic[
        "llvm.aarch64.neon.tbl2", _ShuffleIndex, has_side_effect=False
    ](table.slice[16, offset=0](), table.slice[16, offset=16](), indices)


@always_inline
def table_lookup_64(
    table: SIMD[DType.uint8, 64], indices: _ShuffleIndex
) -> _ShuffleIndex:
    """Per-lane 64-entry lookup: out[i] = table[indices[i]].

    One `tbl` with a 4-register table (vtbl4). Roughly half the throughput
    of the 16/32-entry forms (measured 1.14 vs 0.53 ns per dependent
    lookup on M-series), so callers should widen only when they must —
    it is still well ahead of a computed-address table walk (2.0 ns).

    Indices must be < 64; out-of-range lanes read as 0 (NEON tbl), which
    no caller relies on.
    """
    return llvm_intrinsic[
        "llvm.aarch64.neon.tbl4", _ShuffleIndex, has_side_effect=False
    ](
        table.slice[16, offset=0](),
        table.slice[16, offset=16](),
        table.slice[16, offset=32](),
        table.slice[16, offset=48](),
        indices,
    )


@always_inline
def _sheng_step[
    cap: Int
](masks: StringLiteral, b: Byte, state_vec: _ShuffleIndex) -> _ShuffleIndex:
    """One Sheng transition (sheng.mojo): shuffle byte `b`'s `cap`-byte
    mask by the state vector (the state id broadcast across the index
    register; only lane 0 is ever read back, and its width is
    independent of the mask width).

    Each branch loads and shuffles at the literal tier width `cap`: only
    the tier this DFA needs is emitted, and the NEON-only tiers are never
    elaborated where cap is always NIBBLE_TABLE_SIZE.
    """
    var p = Pointer(to=masks.ptr()[unsafe_offset=Int(b) * cap])
    comptime if cap == NIBBLE_TABLE_SIZE:
        return nibble_lookup(
            p.unsafe_load[width=NIBBLE_TABLE_SIZE](), state_vec
        )
    elif cap == 32:
        return table_lookup_32(p.unsafe_load[width=32](), state_vec)
    else:
        comptime assert cap == 64
        return table_lookup_64(p.unsafe_load[width=64](), state_vec)


# --- Comptime mask builders -------------------------------------------------


# These run in the comptime interpreter once per accelerated state of
# every table — a `\\w+` self-loop hands them ~190 exit bytes — and there
# a pointer read or write is ~0.5 us where `list[i]` is ~50, a `for b in
# list` step about the same. So the byte lists are walked through raw
# pointers and the 16-entry tables written through them.


def shufti_encodable(stop_bytes: List[Int]) -> Bool:
    """Shufti is exact when the set's distinct high nibbles fit 8 buckets."""
    var seen = 0  # bit h: high nibble h occurs
    var count = 0
    var sp = stop_bytes.unsafe_ptr()
    for i in range(len(stop_bytes)):
        var bit = 1 << (sp[unsafe_offset=i] >> 4)
        if seen & bit == 0:
            seen |= bit
            count += 1
    return count <= 8


def build_shufti_masks(
    stop_bytes: List[Int], mut lo_tbl: List[Int], mut hi_tbl: List[Int]
):
    """Assign one bucket bit per distinct high nibble.

    b in set <=> lo_tbl[b & 0xF] & hi_tbl[b >> 4] != 0, exact because each
    hi_tbl entry carries exactly one bucket bit (see shufti_encodable).
    """
    lo_tbl = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    hi_tbl = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    var lo_p = lo_tbl.unsafe_ptr()
    var hi_p = hi_tbl.unsafe_ptr()
    var sp = stop_bytes.unsafe_ptr()
    var next_bucket = 0
    for i in range(len(stop_bytes)):
        var b = sp[unsafe_offset=i]
        var hi = b >> 4
        var bucket = hi_p[unsafe_offset=hi]
        if bucket == 0:
            bucket = 1 << next_bucket
            hi_p[unsafe_offset=hi] = bucket
            next_bucket += 1
        lo_p[unsafe_offset=b & 0x0F] = lo_p[unsafe_offset=b & 0x0F] | bucket


def build_truffle_masks(
    stop_bytes: List[Int], mut t0: List[Int], mut t1: List[Int]
):
    """16x16 membership bitmap: t0 rows cover hi 0-7, t1 rows hi 8-15."""
    t0 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    t1 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    var p0 = t0.unsafe_ptr()
    var p1 = t1.unsafe_ptr()
    var sp = stop_bytes.unsafe_ptr()
    for i in range(len(stop_bytes)):
        var b = sp[unsafe_offset=i]
        var lo = b & 0x0F
        var hi = b >> 4
        if hi < 8:
            p0[unsafe_offset=lo] = p0[unsafe_offset=lo] | (1 << hi)
        else:
            p1[unsafe_offset=lo] = p1[unsafe_offset=lo] | (1 << (hi - 8))


def nibble_table_from(flat: List[Int], idx: Int) -> _NibbleTable:
    """Comptime: materialize table `idx` from a flat 16-entries-per-table
    list into a SIMD constant."""
    var t = _NibbleTable()
    var fp = flat.unsafe_ptr()
    for i in range(NIBBLE_TABLE_SIZE):
        t[i] = UInt8(fp[unsafe_offset=idx * NIBBLE_TABLE_SIZE + i])
    return t


def stops_from_bitmap(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> List[Int]:
    """Comptime: expand a 256-bit byte bitmap into the byte-value list."""
    var stops = List[Int]()
    for b in range(256):
        if (bitmap[b >> 3] & (UInt8(1) << UInt8(b & 7))) != 0:
            stops.append(b)
    return stops^


def build_nib_masks(
    stop_bytes: List[Int], mut t0: List[Int], mut t1: List[Int]
) -> AccelKind:
    """Comptime: encode a byte set as nibble masks — shufti when exact,
    truffle otherwise — and return the kind."""
    if shufti_encodable(stop_bytes):
        build_shufti_masks(stop_bytes, t0, t1)
        return AccelKind.shufti
    build_truffle_masks(stop_bytes, t0, t1)
    return AccelKind.truffle


def build_class_masks(
    stop_bytes: List[Int],
) -> Tuple[AccelKind, _NibbleTable, _NibbleTable]:
    """Comptime: encode a byte set as (kind, t0, t1) for find_in_class."""
    var t0 = List[Int]()
    var t1 = List[Int]()
    var kind = build_nib_masks(stop_bytes, t0, t1)
    return (kind, nibble_table_from(t0, 0), nibble_table_from(t1, 0))


def accel_exits(exit_lanes: SIMD[DType.bool, 256]) -> List[Int]:
    """Comptime: the exit bytes (set lanes) of a state that self-loops on
    the other bytes, or empty when it never exits or never self-loops —
    nothing to skip either way."""
    # The lanes as four mask words (one `pack_bits`): a lane read per
    # byte, twice over, was ~2 ms per state in the comptime interpreter.
    var exits = List[Int]()
    var words = pack_bits[dtype=DType.uint64, width=4](exit_lanes)
    var none = (words[0] | words[1] | words[2] | words[3]) == 0
    var all = (words[0] & words[1] & words[2] & words[3]) == ~UInt64(0)
    if none or all:
        return exits^
    for j in range(4):
        var w = words[j]
        while w != 0:
            exits.append(64 * j + Int(count_trailing_zeros(w)))
            w &= w - 1
    return exits^


comptime _BIT16 = SIMD[DType.uint16, 16](1) << iota[DType.uint16, 16]()


struct AccelSet(Copyable, Movable):
    """Comptime acceleration data of a table: states that self-loop on all
    but an exit-byte set, which the walkers SIMD-scan to the next exit
    byte instead of stepping the table. <= 2 exit bytes (e.g. the `.*`
    state of `.*x`) use direct compares; larger sets (e.g. the `\\w+`
    self-loop) are nibble-encoded (`build_nib_masks`), only on targets
    with a native byte shuffle."""

    var states: List[Int]
    var exit1: List[Int]  # first exit byte per state
    var exit2: List[Int]  # second exit byte, or -1 if only one
    var nib_states: List[Int]
    var nib_kind: List[AccelKind]
    var nib_t0: List[Int]  # NIBBLE_TABLE_SIZE entries per state
    var nib_t1: List[Int]  # NIBBLE_TABLE_SIZE entries per state

    def __init__(out self):
        self.states = List[Int]()
        self.exit1 = List[Int]()
        self.exit2 = List[Int]()
        self.nib_states = List[Int]()
        self.nib_kind = List[AccelKind]()
        self.nib_t0 = List[Int]()
        self.nib_t1 = List[Int]()

    def add(mut self, s: Int, exits: List[Int]):
        """Comptime: accelerate state `s` over its non-empty exit set
        (`accel_exits`); a no-op for > 2 exits off shuffle targets."""
        if len(exits) <= 2:
            self.states.append(s)
            self.exit1.append(exits[0])
            self.exit2.append(exits[1] if len(exits) == 2 else -1)
        elif HAS_FAST_BYTE_SHUFFLE:
            var t0 = List[Int]()
            var t1 = List[Int]()
            self.nib_kind.append(build_nib_masks(exits, t0, t1))
            self.nib_states.append(s)
            self.nib_t0.extend(t0^)
            self.nib_t1.extend(t1^)

    def add_lanes(mut self, s: Int, exit_lanes: SIMD[DType.bool, 256]):
        """Comptime: `add(s, accel_exits(exit_lanes))` — the same entry,
        tables included — computed from the lanes without the byte list.

        The list form costs the comptime interpreter an append per exit
        byte and two walks of the list, and the common accelerated state
        is a class self-loop with ~200 exits (`\\w+`): ~10 ms per state,
        on three tables per pattern, plus ~2 ms for every state that turns
        out to have nothing to skip. Here the lanes become four mask words
        in one `pack_bits`, a row of the 16x16 byte grid is 16 bits of one
        of them, and each table is at most 16 select-and-ORs."""
        var words = pack_bits[dtype=DType.uint64, width=4](exit_lanes)
        var w0 = words[0]
        var w1 = words[1]
        var w2 = words[2]
        var w3 = words[3]
        if (w0 | w1 | w2 | w3) == 0 or (w0 & w1 & w2 & w3) == ~UInt64(0):
            return  # never exits, or never self-loops: nothing to skip
        var n = Int(
            pop_count(w0) + pop_count(w1) + pop_count(w2) + pop_count(w3)
        )
        if n <= 2:
            var e1 = -1
            var e2 = -1
            for j in range(4):
                var w = words[j]
                while w != 0:
                    var b = 64 * j + Int(count_trailing_zeros(w))
                    w &= w - 1
                    if e1 < 0:
                        e1 = b
                    else:
                        e2 = b
            self.states.append(s)
            self.exit1.append(e1)
            self.exit2.append(e2)
            return
        comptime if not HAS_FAST_BYTE_SHUFFLE:
            return
        # Rows of the grid = high nibbles, 16 bits each (bit = low nibble).
        # Shufti when at most 8 rows hold an exit (`shufti_encodable`), one
        # bucket bit per row in ascending order — the order
        # `build_shufti_masks` meets them in.
        var nrows = 0
        for hi in range(16):
            if (words[hi >> 2] >> UInt64(16 * (hi & 3))) & 0xFFFF != 0:
                nrows += 1
        var shufti = nrows <= 8
        var t0 = SIMD[DType.int32, 16](0)
        var t1 = SIMD[DType.int32, 16](0)
        var zero = SIMD[DType.int32, 16](0)
        var next_bucket = 0
        for hi in range(16):
            var bits = (words[hi >> 2] >> UInt64(16 * (hi & 3))) & 0xFFFF
            if bits == 0:
                continue
            var row = (SIMD[DType.uint16, 16](UInt16(bits)) & _BIT16).ne(0)
            if shufti:
                var bucket = Int32(1 << next_bucket)
                next_bucket += 1
                t0 = t0 | row.select(SIMD[DType.int32, 16](bucket), zero)
                t1[hi] = bucket
            elif hi < 8:
                t0 = t0 | row.select(
                    SIMD[DType.int32, 16](Int32(1 << hi)), zero
                )
            else:
                t1 = t1 | row.select(
                    SIMD[DType.int32, 16](Int32(1 << (hi - 8))), zero
                )
        self.nib_kind.append(AccelKind.shufti if shufti else AccelKind.truffle)
        self.nib_states.append(s)
        comptime assert NIBBLE_TABLE_SIZE == 16
        var at = len(self.nib_t0)
        self.nib_t0.resize(unsafe_uninit_length=at + 16)
        self.nib_t1.resize(unsafe_uninit_length=at + 16)
        self.nib_t0.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[
            Int64
        ]().unsafe_store(t0.cast[DType.int64]())
        self.nib_t1.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[
            Int64
        ]().unsafe_store(t1.cast[DType.int64]())

    def mask_word(self, word: Int) -> UInt64:
        """Comptime: bitmask of accelerated state ids in
        [word*64, (word+1)*64)."""
        var m = UInt64(0)
        for s in self.states:
            if s >> 6 == word:
                m |= UInt64(1) << UInt64(s & 63)
        for s in self.nib_states:
            if s >> 6 == word:
                m |= UInt64(1) << UInt64(s & 63)
        return m

    def any(self) -> Bool:
        """Comptime: does any state carry acceleration data?"""
        return len(self.states) > 0 or len(self.nib_states) > 0


def accel_pack(a: AccelSet) -> String:
    """Comptime: every field of `a` as little-endian `Int64` cells, the
    form `static_bytes` turns into a literal (see `accel_unpack`)."""
    var kinds = List[Int](capacity=len(a.nib_kind))
    for k in a.nib_kind:
        match k:
            case .shufti:
                kinds.append(0)
            case .truffle:
                kinds.append(1)
    var c = List[Int]()
    pack_int_lists(
        c,
        [
            a.states.copy(),
            a.exit1.copy(),
            a.exit2.copy(),
            a.nib_states.copy(),
            kinds^,
            a.nib_t0.copy(),
            a.nib_t1.copy(),
        ],
    )
    return table_bytes[DType.int64](c, len(c))


def accel_unpack(cells: StringLiteral) -> AccelSet:
    """Comptime: a field-for-field copy of the `AccelSet` that
    `accel_pack` flattened, for a walker that unrolls over it.

    Each `a.states[i]` / `nibble_table_from(a.nib_t0, i)` in the unrolled
    skip is a decl-level read, and such a read costs as much as the heap
    of the evaluation that PRODUCED the value (nfa_light.mojo) — for a
    set's multi-DFA the whole determinization, 40-90 ms per read. The copy
    is rebuilt from a literal, in an evaluation with nothing else in its
    heap. Use at decl level:

        comptime acc = accel_unpack(static_bytes[accel_pack(d.accel)]())
    """
    return accel_unpack_from(cells.ptr().unsafe_bitcast[Int64]())


def accel_unpack_from[
    origin: Origin, //
](p: Pointer[Int64, origin]) -> AccelSet:
    """The `AccelSet` `accel_pack` flattened, rebuilt from its cells."""
    var at = 0
    var f = unpack_int_lists(p, at)
    var a = AccelSet()
    a.states = f[0].copy()
    a.exit1 = f[1].copy()
    a.exit2 = f[2].copy()
    a.nib_states = f[3].copy()
    for k in f[4]:
        a.nib_kind.append(AccelKind.shufti if k == 0 else AccelKind.truffle)
    a.nib_t0 = f[5].copy()
    a.nib_t1 = f[6].copy()
    return a^


# --- Scanners ---------------------------------------------------------------


@always_inline
def _class_hit[
    W: Int, //, kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](v: SIMD[DType.uint8, W]) -> SIMD[DType.bool, W]:
    """Per-lane membership test of v in the encoded stop set."""
    var lo = v & 0x0F
    var hi = v >> 4
    comptime match kind:
        case .shufti:
            return (nibble_lookup(t0, lo) & nibble_lookup(t1, hi)).ne(0)
        case .truffle:
            var rows_low = nibble_lookup(t0, lo)
            var rows_high = nibble_lookup(t1, lo)
            var rows = (hi & 8).eq(0).select(rows_low, rows_high)
            return (rows & nibble_lookup(_POW2_HI, hi)).ne(0)


def _class_table_bytes(
    kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
) -> String:
    """Comptime: the encoded stop set as 256 bytes, 1 for a member — the
    form `static_bytes` turns into static data for `_class_contains`."""
    var v = SIMD[DType.uint8, 256](0)
    for b in range(256):
        var lo = b & 0x0F
        var hi = b >> 4
        var hit: Bool
        match kind:
            case .shufti:
                hit = (t0[lo] & t1[hi]) != 0
            case .truffle:
                var rows = t0[lo] if hi < 8 else t1[lo]
                hit = (rows & (UInt8(1) << UInt8(hi & 7))) != 0
        if hit:
            v[b] = 1
    var out = String(unsafe_uninit_length=256)
    Pointer(to=out.unsafe_ptr_mut()[unsafe_offset=0]).unsafe_store(v)
    return out^


@always_inline
def _class_contains[
    kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](b: Byte) -> Bool:
    """Scalar membership test (tail loop companion of _class_hit).

    One byte load from a 256-entry static table of the set
    (`_class_table_bytes`), not the two nibble tables: those are vector
    constants, and a dynamic lane read of one has no register form — each
    test stored the 16-byte table to the stack and loaded a byte back
    (twice for shufti), behind an index mask."""
    comptime table = static_bytes[_class_table_bytes(kind, t0, t1)]()
    return table.ptr()[unsafe_offset=Int(b)] != 0


@always_inline
def find_in_class[
    origin: Origin, //, kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](input: Span[Byte, origin], start: Int) -> Int:
    """First position >= start whose byte is in the encoded stop set, else
    len(input)."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var input_len = len(input)
    var pos = start
    while pos + W <= input_len:
        var v = ptr.unsafe_offset(pos).unsafe_load[width=W]()
        var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v))
        if bits != 0:
            return pos + first_lane_index(bits)
        pos += W
    if pos < input_len and input_len >= W:
        # The tail as one chunk overlapping the last, lanes before `pos`
        # masked off.
        var base = input_len - W
        var v = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var bits = lane_bits(
            _class_hit[kind=kind, t0=t0, t1=t1](v)
            & iota[DType.uint8, W]().ge(UInt8(pos - base))
        )
        return base + first_lane_index(bits) if bits != 0 else input_len
    comptime if NARROW_STEPS > 0:
        if input_len >= NARROW_MIN:
            # Shorter than a native chunk — tested for last, unlike in
            # simd_scan.mojo's scans: this one is inlined into loops of
            # near hits, and with the short arm first the clamp below was
            # computed on the LONG path (98 -> 108 instructions for a hit
            # in the first chunk, findall of `\\w+` over 200 bytes
            # +12-20 % in four layouts). A few bytes one at a time first: a class scan is usually for a pattern's first byte,
            # and on a line with a match every few bytes (`\\s+` over
            # words) the next one is closer than a call and a vector test
            # cost. Past them, the narrower vectors.
            var near = min(pos + NARROW_NEAR, input_len)
            while pos < near:
                if _class_contains[kind, t0, t1](input.unsafe_get(pos)):
                    return pos
                pos += 1
            if pos >= input_len:
                return input_len
            return _find_in_class_narrow[kind=kind, t0=t0, t1=t1](input, pos)
    while pos < input_len:
        if _class_contains[kind, t0, t1](input.unsafe_get(pos)):
            return pos
        pos += 1
    return input_len


@always_inline
def _repeats[
    W: Int, count: Int, origin: Origin
](p: Pointer[Byte, origin]) -> SIMD[DType.bool, W]:
    """The lanes k with `count` equal bytes from `p + k` on. Reads
    `W + count - 1` bytes."""
    var v = p.unsafe_load[width=W]()
    var bad = v ^ p.unsafe_offset(1).unsafe_load[width=W]()
    comptime for k in range(2, count):
        bad |= v ^ p.unsafe_offset(k).unsafe_load[width=W]()
    return bad.eq(0)


@always_inline
def find_repeated_byte[
    origin: Origin, //, count: Int
](input: Span[Byte, origin], start: Int) -> Int:
    """First position >= start with `count` (2 or more) equal bytes in a
    row, else len(input)."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var n = len(input)
    # The positions with room for `count` bytes.
    var stop = n - count + 1
    var pos = start

    # In dense text the next one is right here.
    var near = min(pos + NARROW_NEAR, stop) if stop >= W else stop
    while pos < near:
        var same = True
        comptime for k in range(1, count):
            same = same and ptr[unsafe_offset=pos] == ptr[unsafe_offset=pos + k]
        if same:
            return pos
        pos += 1
    while pos + W <= stop:
        var bits = lane_bits(_repeats[W, count](ptr.unsafe_offset(pos)))
        if bits != 0:
            return pos + first_lane_index(bits)
        pos += W
    if pos >= stop:
        return n
    # The tail as one chunk that overlaps the last.
    var base = stop - W
    var bits = lane_bits(
        _repeats[W, count](ptr.unsafe_offset(base))
        & iota[DType.uint8, W]().ge(UInt8(pos - base))
    )
    return base + first_lane_index(bits) if bits != 0 else n


@no_inline
def _find_in_class_narrow[
    origin: Origin, //, kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](input: Span[Byte, origin], start: Int) -> Int:
    """`find_in_class` for NARROW_MIN <= len(input) < the native chunk:
    the widest narrower vector that fits (NARROW_STEPS, simd_scan.mojo),
    at most one whole chunk and one overlapping the input's end."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var input_len = len(input)
    var pos = start
    assert input_len >= NARROW_MIN, "too short for the narrowest vector"
    assert pos < input_len, "nothing left to scan"
    comptime for s in range(NARROW_STEPS):
        comptime V = W >> (s + 1)
        if input_len >= V:
            if pos + V <= input_len:
                var v = ptr.unsafe_offset(pos).unsafe_load[width=V]()
                var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v))
                if bits != 0:
                    return pos + first_lane_index(bits)
                pos += V
                if pos >= input_len:
                    return input_len
            var base = input_len - V
            var v = ptr.unsafe_offset(base).unsafe_load[width=V]()
            var bits = lane_bits(
                _class_hit[kind=kind, t0=t0, t1=t1](v)
                & iota[DType.uint8, V]().ge(UInt8(pos - base))
            )
            return base + first_lane_index(bits) if bits != 0 else input_len
    return input_len  # not reached (see `_find_byte_narrow`)


@always_inline
def find_word_start[
    origin: Origin,
    //,
    kind: AccelKind,
    t0: _NibbleTable,
    t1: _NibbleTable,
    wkind: AccelKind,
    w0: _NibbleTable,
    w1: _NibbleTable,
](input: Span[Byte, origin], start: Int) -> Int:
    """First position p >= start whose byte is in the first set (kind, t0,
    t1) and whose predecessor is not in the word set (wkind, w0, w1) — a
    word start, when the first set holds only word bytes — else
    len(input)."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var input_len = len(input)
    var pos = start
    if pos == 0:
        if input_len > 0 and _class_contains[kind, t0, t1](input.unsafe_get(0)):
            return 0
        pos = 1
    while pos + W <= input_len:
        var v = ptr.unsafe_offset(pos).unsafe_load[width=W]()
        var u = ptr.unsafe_offset(pos - 1).unsafe_load[width=W]()
        var hit = _class_hit[kind=kind, t0=t0, t1=t1](v) & ~_class_hit[
            kind=wkind, t0=w0, t1=w1
        ](u)
        var bits = lane_bits(hit)
        if bits != 0:
            return pos + first_lane_index(bits)
        pos += W
    if pos < input_len and input_len > W:
        # The tail as one chunk ending at the input's end, lanes before
        # `pos` masked off (`pos >= 1`, so `base >= 1` too).
        var base = input_len - W
        var v = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var u = ptr.unsafe_offset(base - 1).unsafe_load[width=W]()
        var hit = (
            _class_hit[kind=kind, t0=t0, t1=t1](v)
            & ~_class_hit[kind=wkind, t0=w0, t1=w1](u)
            & iota[DType.uint8, W]().ge(UInt8(pos - base))
        )
        var bits = lane_bits(hit)
        return base + first_lane_index(bits) if bits != 0 else input_len
    while pos < input_len:
        if _class_contains[kind, t0, t1](
            input.unsafe_get(pos)
        ) and not _class_contains[wkind, w0, w1](input.unsafe_get(pos - 1)):
            return pos
        pos += 1
    return input_len


def rfind_in_class[
    origin: Origin, //, kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](input: Span[Byte, origin], pos: Int, floor: Int) -> Int:
    """Backward twin of find_in_class: the smallest p in [floor, pos]
    such that no byte of input[p:pos] is in the encoded stop set — i.e.
    one past the last stop byte before `pos`, or `floor`."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var p = pos
    while p - W >= floor:
        var v = ptr.unsafe_offset(p - W).unsafe_load[width=W]()
        var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v))
        if bits != 0:
            return p - W + last_lane_index(bits) + 1
        p -= W
    if p > floor and len(input) >= W:
        # The tail as one chunk ending at `p` (starting at 0 when `p` is
        # less than a chunk in), the lanes outside [floor, p) masked off.
        var base = max(p - W, 0)
        var v = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var lanes = iota[DType.uint8, W]()
        var bits = lane_bits(
            _class_hit[kind=kind, t0=t0, t1=t1](v)
            & lanes.ge(UInt8(floor - base))
            & lanes.lt(UInt8(p - base))
        )
        return base + last_lane_index(bits) + 1 if bits != 0 else floor
    while p > floor:
        if _class_contains[kind, t0, t1](input.unsafe_get(p - 1)):
            return p
        p -= 1
    return floor
