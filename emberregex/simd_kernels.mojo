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

from .raw import (
    Raw,
    max,
    min,
    ordinal,
    ramp,
    range,
    span_cut,
)
from .charset import BITMAP_WIDTH
from .simd_scan import (
    SHORT_MIN,
    SHORT_PAIR,
    load_short,
    short_bits,
    NARROW_NEAR,
    first_lane_index,
    lane_bits,
    last_lane_index,
)
from .static_bytes import static_bytes

# A nibble has 16 values — this is the lookup-table entry count for
# shufti/truffle/Teddy masks, NOT a vector width. Scan loops process
# simd_width_of[DType.uint8]() bytes per iteration; _dynamic_shuffle
# handles index vectors wider than the 16-entry table.
comptime NIBBLE_TABLE_SIZE = 16


enum AccelKind(Writable):
    """How a byte set is encoded as two nibble tables (`class_masks`)."""

    case shufti
    """One bucket bit per distinct high nibble; exact for <= 8 of
    them."""
    case outside
    """The shufti tables of the bytes that are NOT in the set, for one like the
    exits of `\\w+`: all of the high nibbles in it, a few in the rest."""
    case truffle
    """A 16x16 membership bitmap; encodes any byte set, with a shuffle and a
    select more."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


# has_sse4 is the x86 proxy for SSSE3 pshufb (SSE4 implies SSSE3).
comptime HAS_FAST_BYTE_SHUFFLE = (
    CompilationTarget.has_neon() or CompilationTarget.has_sse4()
)

# Multi-register table lookup (`tbl` with 2 or 4 table registers). NEON
# only: pshufb reads a single 16-byte register, and emulating 32/64 entries
# with 2-4 pshufb plus blends puts 3+ dependent ops on a chain that Sheng
# executes once per input byte.
comptime HAS_WIDE_BYTE_SHUFFLE = CompilationTarget.has_neon()

# `vpermb` (AVX-512 VBMI, Ice Lake and Zen 4 on) looks 64 bytes up in a table
# of 64 by their low six bits, for the price of one pshufb.
comptime HAS_TABLE_64 = simd_width_of[DType.uint8]() == 64 and (
    CompilationTarget._has_feature["avx512vbmi"]()
)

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
def table_lookup_64(
    table: SIMD[DType.uint8, 64], indices: SIMD[DType.uint8, 64]
) -> SIMD[DType.uint8, 64]:
    """Per-lane 64-entry lookup: out[i] = table[indices[i] & 63]. For
    `HAS_TABLE_64` targets."""
    return llvm_intrinsic[
        "llvm.x86.avx512.permvar.qi.512",
        SIMD[DType.uint8, 64],
        has_side_effect=False,
    ](table, indices)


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


comptime ByteBits = SIMD[DType.uint64, 4]
"""A set of bytes: bit b & 63 of word b >> 6. The form the comptime builders
take one in: the interpreter charges for each lane read, list element and
append, so a set of 230 bytes as a `List` cost it 5 ms here."""


def nibble_table_from(flat: List[Int], idx: Int) -> _NibbleTable:
    """Comptime: materialize table `idx` from a flat 16-entries-per-table
    list into a SIMD constant."""
    var t = _NibbleTable()
    var fp = Raw(flat.unsafe_ptr())
    for i in range(NIBBLE_TABLE_SIZE):
        t[i] = UInt8(fp[unsafe_offset=idx * NIBBLE_TABLE_SIZE + i])
    return t


comptime WORD_BITS = ByteBits(0x03FF000000000000, 0x07FFFFFE87FFFFFE, 0, 0)
"""The bytes `\\b` counts as word characters."""


def bits_of(bytes: List[Int]) -> ByteBits:
    """Comptime: a byte list as a set."""
    var out = ByteBits(0)
    var p = Raw(bytes.unsafe_ptr())
    for i in range(len(bytes)):
        var b = p[unsafe_offset=i]
        out[b >> 6] |= UInt64(1) << UInt64(b & 63)
    return out


def bits_between(lo: Int, hi: Int) -> ByteBits:
    """Comptime: the bytes `lo` to `hi`, both included."""
    var out = ByteBits(0)
    for j in range(4):
        var a = max(lo - 64 * j, 0)
        var b = min(hi - 64 * j, 63)
        if a <= b:
            out[j] = (~UInt64(0) >> UInt64(63 - (b - a))) << UInt64(a)
    return out


def few_bytes(set: ByteBits) -> SIMD[DType.uint8, 4]:
    """Comptime: the first bytes of `set` in order, zeros behind them."""
    var out = SIMD[DType.uint8, 4](0)
    var n = 0
    for j in range(4):
        var w = set[j]
        while w != 0 and n < 4:
            out[n] = UInt8(64 * j + Int(count_trailing_zeros(w)))
            n += 1
            w &= w - 1
    return out


def bits_count(set: ByteBits) -> Int:
    """Comptime: how many bytes `set` has."""
    var n = pop_count(set)
    return Int(n[0] + n[1] + n[2] + n[3])


def bits_are_span(set: ByteBits, k: Int) -> Bool:
    """Comptime: are the `k` bytes of `set` a range?"""
    var first = Int(few_bytes(set)[0])
    return (
        first + k <= 256
        and set.eq(bits_between(first, first + k - 1)).reduce_and()
    )


comptime _BIT16 = SIMD[DType.uint16, 16](1) << ramp[DType.uint16, 16]()


def class_masks(
    set: ByteBits,
) -> Tuple[AccelKind, _NibbleTable, _NibbleTable]:
    """Comptime: a byte set as (kind, t0, t1) for `find_in_class`: shufti,
    a bucket bit per high nibble that occurs, when these are at most eight, or
    the same of the other bytes when theirs are, else truffle, the 16x16
    bitmap with the rows of high nibbles 0-7 in t0 and 8-15 in t1.

    `b in set <=> t0[b & 0xF] & t1[b >> 4] != 0` is exact because each entry
    of shufti's t1 has one bucket bit."""
    # Rows of the grid = high nibbles, 16 bits each (bit = low nibble).
    var rows = SIMD[DType.uint16, 16](0)
    var nrows = 0
    var full = 0
    for hi in range(16):
        var bits = (set[hi >> 2] >> UInt64(16 * (hi & 3))) & 0xFFFF
        if bits != 0:
            rows[hi] = UInt16(bits)
            nrows += 1
            full += Int(bits == 0xFFFF)
    var kind = AccelKind.shufti if nrows <= 8 else AccelKind.truffle
    if nrows > 8 and full >= 8:
        kind = AccelKind.outside
        rows = ~rows
        nrows = 16 - full
    var t0 = _NibbleTable(0)
    var t1 = _NibbleTable(0)
    var next_bucket = 0
    for hi in range(16):
        var bits = rows[hi]
        if bits == 0:
            continue
        var row = (SIMD[DType.uint16, 16](bits) & _BIT16).ne(0)
        if nrows <= 8:
            var bucket = UInt8(1) << UInt8(next_bucket)
            next_bucket += 1
            t0 |= row.select(_NibbleTable(bucket), _NibbleTable(0))
            t1[hi] = bucket
        else:
            var bit = _NibbleTable(UInt8(1) << UInt8(hi & 7))
            if hi < 8:
                t0 |= row.select(bit, _NibbleTable(0))
            else:
                t1 |= row.select(bit, _NibbleTable(0))
    return (kind, t0, t1)


def build_class_masks(
    stop_bytes: List[Int],
) -> Tuple[AccelKind, _NibbleTable, _NibbleTable]:
    """Comptime: `class_masks` of a byte list."""
    return class_masks(bits_of(stop_bytes))


struct AccelSet(Copyable, Movable):
    """Comptime acceleration data of a table: states that self-loop on all
    but an exit-byte set, which the walkers SIMD-scan to the next exit
    byte instead of stepping the table. <= 2 exit bytes (e.g. the `.*`
    state of `.*x`) use direct compares; larger sets (e.g. the `\\w+`
    self-loop) are nibble-encoded (`class_masks`), only on targets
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

    def add_lanes(mut self, s: Int, exit_lanes: SIMD[DType.bool, 256]):
        """Comptime: `add` of the bytes whose lane is set."""
        self.add(s, pack_bits[dtype=DType.uint64, width=4](exit_lanes))

    def add(mut self, s: Int, words: ByteBits):
        """Comptime: accelerate state `s`, which stays where it is on every
        byte outside the set `words`. Nothing for one that never leaves or
        never stays, and for more than two exits off shuffle targets."""
        var w0 = words[0]
        var w1 = words[1]
        var w2 = words[2]
        var w3 = words[3]
        if (w0 | w1 | w2 | w3) == 0 or (w0 & w1 & w2 & w3) == ~UInt64(0):
            return  # never exits, or never self-loops: nothing to skip
        if bits_count(words) <= 2:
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
        var masks = class_masks(words)
        self.nib_kind.append(masks[0])
        self.nib_states.append(s)
        comptime assert NIBBLE_TABLE_SIZE == 16
        var at = len(self.nib_t0)
        self.nib_t0.resize(unsafe_uninit_length=at + 16)
        self.nib_t1.resize(unsafe_uninit_length=at + 16)
        self.nib_t0.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[
            Int64
        ]().unsafe_store(masks[1].cast[DType.int64]())
        self.nib_t1.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[
            Int64
        ]().unsafe_store(masks[2].cast[DType.int64]())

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
        case .outside:
            return (nibble_lookup(t0, lo) & nibble_lookup(t1, hi)).eq(0)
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
    var out = String(unsafe_uninit_length=256)
    var p = out.unsafe_ptr_mut()
    for hi in range(16):
        var row: _NibbleTable
        match kind:
            case .shufti:
                row = t0 & _NibbleTable(t1[hi])
            case .outside:
                row = (
                    (t0 & _NibbleTable(t1[hi]))
                    .eq(0)
                    .select(_NibbleTable(1), _NibbleTable(0))
                )
            case .truffle:
                row = (t0 if hi < 8 else t1) & _NibbleTable(
                    UInt8(1) << UInt8(hi & 7)
                )
        Pointer(to=p[unsafe_offset=16 * hi]).unsafe_store(
            row.ne(0).select(_NibbleTable(1), _NibbleTable(0))
        )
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
    comptime if SHORT_PAIR:
        # Shorter than a native chunk — tested for last, unlike in
        # simd_scan.mojo's scans: this one is inlined into loops of near
        # hits, and with the short arm first the clamp below was computed on
        # the LONG path (98 -> 108 instructions for a hit in the first chunk,
        # findall of `\\w+` over 200 bytes +12-20 % in four layouts). A few
        # bytes one at a time first: a class scan is usually for a pattern's
        # first byte, and on a line with a match every few bytes (`\\s+` over
        # words) the next one is closer than a vector test costs.
        var near = min(pos + NARROW_NEAR, input_len)
        while pos < near:
            if _class_contains[kind, t0, t1](input.unsafe_get(pos)):
                return pos
            pos += 1
        if input_len - pos >= SHORT_MIN:
            var c = load_short(ptr.unsafe_offset(pos), input_len - pos)
            var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](c[0]))
            if bits == 0:
                return input_len
            return pos + first_lane_index(
                short_bits(bits, input_len - pos, c[1])
            )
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
