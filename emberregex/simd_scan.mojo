"""SIMD-accelerated byte scanning.

Uses SIMD vector operations to scan simd_width_of[DType.uint8]() bytes at a
time for finding literal prefix positions in input strings.

The core primitive is `lane_bits`: a portable movemask turning a per-lane
bool mask into a scalar bitmask. One computation serves both the per-chunk
"any hit?" test and the hit-index extraction, so scan loops pay exactly one
vector->scalar transfer per chunk. Per target:

- NEON (W == 16): the shrn narrowing trick — view the 0x00/0xFF compare
  result as 8 uint16 lanes, shift right 4 and truncate to bytes, yielding a
  64-bit mask with one nibble per lane (first lane = ctz >> 2). LLVM has no
  native movemask here and would otherwise emit a multi-instruction
  reduction chain.
- elsewhere: pack_bits (pmovmskb on x86; one bit per lane).

`LANE_BIT_SHIFT` is the log2 of bits-per-lane for converting a ctz of the
bitmask into a lane index.
"""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.builtin.globals import global_constant
from std.collections import Array
from std.math import iota
from std.memory import bitcast, pack_bits
from std.sys import simd_width_of
from std.sys.info import CompilationTarget

from .raw import range, span_cut

comptime _NIBBLE_MASK = (
    CompilationTarget.has_neon() and simd_width_of[DType.uint8]() == 16
)
comptime LANE_BIT_SHIFT = 2 if _NIBBLE_MASK else 0

comptime _NATIVE_W = simd_width_of[DType.uint8]()

# Is what is left of an input that is shorter than a chunk read as two loads
# (`load_short`)? x86 with 32- or 64-byte vectors: most lines of source code
# or of a log are shorter than a chunk there, and a byte loop over 40 bytes
# took three times as long as a scan of 100. A 16-lane target (NEON) keeps its
# byte loop for the 15 bytes at most that it would save, not measured.
#
# Below SHORT_MIN bytes the byte loop is faster on x86 too: with two loads of
# 4 bytes `needle` in a 12-byte String took 7.5 ns instead of 6.3, `ab` in one
# of 6 bytes 5.1 instead of 3.6.
#
# Each scan asks for a short input FIRST, in an arm that returns before any
# chunk code. Tested last, after the chunk loops and the tail, the arm sat on a
# path the long scan reaches, and the long scan's loop index became a phi (see
# `simd_find_byte`).
comptime SHORT_PAIR = _NATIVE_W > 16
comptime SHORT_MIN = 8
# Bytes `find_in_class` still tests one at a time on such an input before it
# asks for a vector.
comptime NARROW_NEAR = 8


@always_inline
def load_short[
    o: Origin, //
](p: Pointer[UInt8, o], n: Int) -> Tuple[SIMD[DType.uint8, _NATIVE_W], Int]:
    """The `n` bytes at `p`, SHORT_MIN <= n < a native chunk, as two loads of
    the widest H with H <= n: the first H bytes in the lanes [0, H), the last
    H in [H, 2 * H), and copies of these in the lanes behind. Returns (chunk,
    H); `short_bits` turns lanes into positions.

    No byte outside the `n` is read, and none beside them waited for: a load
    waits for every store in flight that it overlaps, and a short String lies
    inline between its caller's locals. One masked load of a whole chunk made
    a search in such a String 2-4 times slower than the byte loop. The two
    loads are also how such a String was written, if it was copied just now.
    """
    comptime W = _NATIVE_W
    comptime assert SHORT_PAIR, "short inputs are walked on this target"
    assert SHORT_MIN <= n < W, "not a short input"
    comptime if W == 64:
        if n >= 32:
            var a = p.unsafe_load[width=32]()
            var b = p.unsafe_offset(n - 32).unsafe_load[width=32]()
            return (rebind[SIMD[DType.uint8, W]](a.join(b)), 32)
    if n >= 16:
        var a = p.unsafe_load[width=16]()
        var b = p.unsafe_offset(n - 16).unsafe_load[width=16]()
        return (_repeated[32](a.join(b)), 16)
    var a = p.unsafe_load[width=8]()
    var b = p.unsafe_offset(n - 8).unsafe_load[width=8]()
    return (_repeated[16](a.join(b)), 8)


@always_inline
def _repeated[V: Int](v: SIMD[DType.uint8, V]) -> SIMD[DType.uint8, _NATIVE_W]:
    """`v` over and over."""
    comptime if V == _NATIVE_W:
        return rebind[SIMD[DType.uint8, _NATIVE_W]](v)
    else:
        return _repeated[2 * V](v.join(v))


@always_inline
def short_bits(bits: UInt64, n: Int, h: Int) -> UInt64:
    """`lane_bits` of a chunk that `load_short` made of `n` bytes, one bit
    per byte."""
    var low = (UInt64(1) << UInt64(h)) - 1
    return (bits & low) | (((bits >> UInt64(h)) & low) << UInt64(n - h))


@always_inline
def lane_bits[W: Int, //](mask: SIMD[DType.bool, W]) -> UInt64:
    """Scalar bitmask of set lanes; 0 means no lane set.

    First set lane = first_lane_index(bits). Comptime assert keeps the
    64-bit result sound for any platform width.
    """
    comptime assert W << LANE_BIT_SHIFT <= 64, "lane mask exceeds 64 bits"
    # first_lane_index/clear_first_lane assume 4 bits per lane whenever the
    # nibble-mask path exists; a non-16-lane mask on such targets would take
    # the pack_bits branch (1 bit per lane) and silently mis-index.
    comptime assert (
        LANE_BIT_SHIFT == 0 or W == 16
    ), "nibble-mask targets require 16-lane masks"
    comptime if _NIBBLE_MASK and W == 16:
        var bytes = mask.select(
            SIMD[DType.uint8, W](0xFF), SIMD[DType.uint8, W](0)
        )
        var nibbles = (bitcast[DType.uint16, W // 2](bytes) >> 4).cast[
            DType.uint8
        ]()
        return UInt64(bitcast[DType.uint64, 1](nibbles))
    else:
        return UInt64(pack_bits(mask))


@always_inline
def first_lane_index(bits: UInt64) -> Int:
    """Lane index of the lowest set bit. Precondition: bits != 0."""
    return Int(count_trailing_zeros(bits)) >> LANE_BIT_SHIFT


@always_inline
def last_lane_index(bits: UInt64) -> Int:
    """Lane index of the highest set bit (for backward scans).
    Precondition: bits != 0."""
    return (63 - Int(count_leading_zeros(bits))) >> LANE_BIT_SHIFT


@always_inline
def clear_first_lane(bits: UInt64) -> UInt64:
    """Clear every bit belonging to the lowest set lane, for iterating
    candidate lanes. Precondition: bits != 0."""
    comptime lane_field = (UInt64(1) << UInt64(1 << LANE_BIT_SHIFT)) - 1
    var t = count_trailing_zeros(bits)
    var base = (t >> UInt64(LANE_BIT_SHIFT)) << UInt64(LANE_BIT_SHIFT)
    return bits & ~(lane_field << base)


@always_inline
def any_zero_lane[W: Int, //](v: SIMD[DType.uint8, W]) -> Bool:
    """Is some lane of `v` zero? The miss test of a byte scan, where `v`
    is `chunk ^ target` (or the lane-wise min of several): a zero lane is
    a hit.

    NEON keeps the min-reduce: one `uminv`, which measured faster there
    than a compare feeding a mask. Every other target compares and
    or-reduces the mask instead (`vptestnmb` + `kortest` with AVX-512,
    `pcmpeqb` + `pmovmskb` below it), because `SIMD.reduce_min()` is only
    cheap where the backend folds it back into one instruction. Since
    Mojo 1.3 it is a rotate-and-min tree over the FULL vector (1.1 halved
    the vector at each level): AArch64 still turns that into `uminv`, x86
    emits it as written — six cross-lane shuffles per test at 64 lanes
    (`vshufi64x2` twice, `valignq`, `valignd`, `vpermw`, `vpermb`), all on
    the one port that shuffles a zmm register. Measured on the 2 KB email
    search row, whose pivot scan runs 12 such tests: 20-24 ns of a
    97-119 ns search, in every code layout tried (Mojo 1.1 built the row
    at 86-88). `reduce_max()` has the same shape.
    """
    comptime if CompilationTarget.has_neon():
        return v.reduce_min() == 0
    else:
        return v.eq(0).reduce_or()


@always_inline
def any_nonzero_lane[W: Int, //](v: SIMD[DType.uint8, W]) -> Bool:
    """Is some lane of `v` non-zero? `any_zero_lane`'s counterpart for a
    candidate vector, split by target for the same reason: on x86
    `reduce_max()` is the same six-shuffle rotate tree, where a compare
    and an or-reduce is one mask test + `kortest`. Measured on the set
    Teddy skip loop (one test per four chunks, `set_teddy8_sparse_16k`):
    755-768 -> 674-681 ns per 16 KB scan over four code layouts (Mojo 1.1
    built it at 724-732). NEON keeps `reduce_max()`."""
    comptime if CompilationTarget.has_neon():
        return v.reduce_max() != 0
    else:
        return v.ne(0).reduce_or()


@always_inline
def find_byte_short[
    origin: Origin, //
](input: Span[Byte, origin], byte_val: UInt8, start: Int) -> Int:
    """`simd_find_byte` for an input shorter than a chunk."""
    var length = len(input)
    var i = start
    var ptr = Pointer(input.unsafe_ptr())
    comptime if SHORT_PAIR:
        if length - i >= SHORT_MIN:
            var c = load_short(ptr.unsafe_offset(i), length - i)
            var bits = lane_bits(c[0].eq(byte_val))
            if bits == 0:
                return -1
            return i + first_lane_index(short_bits(bits, length - i, c[1]))
    while i < length:
        if ptr[unsafe_offset=i] == byte_val:
            return i
        i += 1
    return -1


def simd_find_byte[
    origin: Origin, //
](input: Span[Byte, origin], byte_val: UInt8, start: Int) -> Int:
    """Find the first occurrence of byte_val in input starting from start.

    Uses SIMD to scan simd_width_of[DType.uint8]() bytes at a time; the
    tail is one more chunk overlapping the last. An input shorter than a
    chunk is read as two loads (`load_short`), or byte by byte.
    """
    comptime W = simd_width_of[DType.uint8]()
    var length = len(input)
    var i = start
    var ptr = Pointer(input.unsafe_ptr())

    var target = SIMD[DType.uint8, W](byte_val)

    # An input shorter than a chunk leaves first, before any chunk code:
    # at the end of the scan instead (first chunk, loops, tail, then
    # this), the short scan was on a path the long scan reaches,
    # and `i` entered the loops as a phi the optimizer computes as
    # `(length >= W) << 6` — every load address of a long scan then
    # waited on that flag and, through `setge`, on whatever last wrote
    # the flag's register: in a loop of searches, the previous search's
    # result (13.3 -> 16.3 ns to find the '-' of a date in 410 bytes).
    if length < W:
        return find_byte_short(input, byte_val, start)

    # SIMD scan W bytes at a time. The miss check (xor + `any_zero_lane`,
    # a min-reduce on NEON) is deliberately separate from the hit-index
    # extraction: it measures faster than deriving both from one movemask
    # on NEON, and the extraction then runs at most once per call. One
    # chunk first (a near hit pays nothing extra), then four per miss
    # test, memchr-style.
    if i + W <= length:
        var chunk = ptr.unsafe_offset(i).unsafe_load[width=W]()
        if any_zero_lane(chunk ^ target):
            return i + first_lane_index(lane_bits(chunk.eq(target)))
        i += W
        # A long scan reads whole cache lines.
        if length - i >= 8 * W:
            i -= Int(ptr.unsafe_offset(i)) & (W - 1)
        while i + 4 * W <= length:
            var x0 = ptr.unsafe_offset(i).unsafe_load[width=W]() ^ target
            var x1 = ptr.unsafe_offset(i + W).unsafe_load[width=W]() ^ target
            var x2 = (
                ptr.unsafe_offset(i + 2 * W).unsafe_load[width=W]() ^ target
            )
            var x3 = (
                ptr.unsafe_offset(i + 3 * W).unsafe_load[width=W]() ^ target
            )
            if any_zero_lane(min(min(x0, x1), min(x2, x3))):
                break
            i += 4 * W
        while i + W <= length:
            var c = ptr.unsafe_offset(i).unsafe_load[width=W]()
            if any_zero_lane(c ^ target):
                return i + first_lane_index(lane_bits(c.eq(target)))
            i += W
    if i >= length:
        return -1
    # Less than a chunk left: the chunk that ends at the input's end, the
    # lanes before `i` masked off.
    var base = length - W
    var m = ptr.unsafe_offset(base).unsafe_load[width=W]().eq(target) & iota[
        DType.uint8, W
    ]().ge(UInt8(i - base))
    var bits = lane_bits(m)
    return base + first_lane_index(bits) if bits != 0 else -1


def simd_find_then[
    origin: Origin,
    //,
    first: UInt8,
    n: Int,
    nexts: SIMD[DType.uint8, 4],
](input: Span[Byte, origin], start: Int) -> Int:
    """First position >= `start` of the byte `first` with one of the first
    `n` (1-4) `nexts` right behind it, or -1. Two loads per vector and no
    verification, so an input full of `first` costs what any other does.
    An input too short for that takes 16-byte vectors, and one below 17
    bytes is walked."""
    comptime W = simd_width_of[DType.uint8]()
    if len(input) - start > W:
        return _find_then_wide[W, first=first, n=n, nexts=nexts](input, start)
    comptime if W > 16:
        if len(input) - start > 16:
            return _find_then_wide[16, first=first, n=n, nexts=nexts](
                input, start
            )
    for i in range(start, len(input) - 1):
        if input.unsafe_get(i) == first:
            var b = input.unsafe_get(i + 1)
            comptime for k in range(n):
                if b == nexts[k]:
                    return i
    return -1


@always_inline
def _find_then_wide[
    origin: Origin,
    //,
    W: Int,
    first: UInt8,
    n: Int,
    nexts: SIMD[DType.uint8, 4],
](input: Span[Byte, origin], start: Int) -> Int:
    """`simd_find_then` by vectors of `W` lanes, for at least W + 1 bytes
    behind `start`."""
    comptime V = SIMD[DType.uint8, W]
    var length = len(input)
    var ptr = Pointer(input.unsafe_ptr())
    var i = start
    while True:
        # The last vector ends one byte in front of the input's end, and
        # may overlap the one before it: what that saw holds no pair.
        i = min(i, length - W - 1)
        var here = ptr.unsafe_offset(i).unsafe_load[width=W]()
        var behind = ptr.unsafe_offset(i + 1).unsafe_load[width=W]()
        var m = behind.eq(V(nexts[0]))
        comptime for k in range(1, n):
            m = m | behind.eq(V(nexts[k]))
        var bits = lane_bits(m & here.eq(V(first)))
        if bits != 0:
            return i + first_lane_index(bits)
        i += W
        if i >= length - 1:
            return -1


def simd_find_any[
    origin: Origin, //, n: Int, targets: SIMD[DType.uint8, 4]
](input: Span[Byte, origin], start: Int) -> Int:
    """First position >= `start` whose byte is one of the first `n` (1-4)
    `targets`, or -1: memchr2/3-style, four vectors per iteration with one
    combined miss test; an input shorter than a chunk as in
    `simd_find_byte`."""
    comptime W = simd_width_of[DType.uint8]()
    comptime V = SIMD[DType.uint8, W]
    var length = len(input)
    var i = start
    var ptr = Pointer(input.unsafe_ptr())

    @always_inline
    def hits(chunk: V) -> SIMD[DType.bool, W]:
        var m = chunk.eq(V(targets[0]))
        comptime for k in range(1, n):
            m = m | chunk.eq(V(targets[k]))
        return m

    if length < W:
        # Shorter than a chunk (see `simd_find_byte`).
        comptime if SHORT_PAIR:
            if length - i >= SHORT_MIN:
                var c = load_short(ptr.unsafe_offset(i), length - i)
                var bits = lane_bits(hits(c[0]))
                if bits == 0:
                    return -1
                return i + first_lane_index(short_bits(bits, length - i, c[1]))
        while i < length:
            var c = UInt8(ptr[unsafe_offset=i])
            comptime for k in range(n):
                if c == targets[k]:
                    return i
            i += 1
        return -1
    while i + 4 * W <= length:
        var a = hits(ptr.unsafe_offset(i).unsafe_load[width=W]())
        var b = hits(ptr.unsafe_offset(i + W).unsafe_load[width=W]())
        var c = hits(ptr.unsafe_offset(i + 2 * W).unsafe_load[width=W]())
        var d = hits(ptr.unsafe_offset(i + 3 * W).unsafe_load[width=W]())
        if ((a | b) | (c | d)).reduce_or():
            var ba = lane_bits(a)
            if ba != 0:
                return i + first_lane_index(ba)
            var bb = lane_bits(b)
            if bb != 0:
                return i + W + first_lane_index(bb)
            var bc = lane_bits(c)
            if bc != 0:
                return i + 2 * W + first_lane_index(bc)
            return i + 3 * W + first_lane_index(lane_bits(d))
        i += 4 * W
    while i + W <= length:
        var a = hits(ptr.unsafe_offset(i).unsafe_load[width=W]())
        var ba = lane_bits(a)
        if ba != 0:
            return i + first_lane_index(ba)
        i += W
    if i >= length:
        return -1
    # The tail as one chunk ending at the input's end, overlapping the
    # last with the lanes before `i` masked off: short inputs (grep's
    # per-line calls) end on a vector compare, not a byte loop.
    var base = length - W
    var a = hits(ptr.unsafe_offset(base).unsafe_load[width=W]()) & iota[
        DType.uint8, W
    ]().ge(UInt8(i - base))
    var ba = lane_bits(a)
    return base + first_lane_index(ba) if ba != 0 else -1


@always_inline
def probe_eq[
    W: Int, //, caseless: Bool, target: UInt8
](v: SIMD[DType.uint8, W]) -> SIMD[DType.bool, W]:
    """Chunk compare for one probe position. Caseless positions fold via
    |0x20 — valid because their targets are lowercase ASCII letters,
    whose only |0x20 preimages are the two cases."""
    comptime if caseless:
        return (v | 0x20).eq(target)
    else:
        return v.eq(target)


@always_inline
def probe_eq1[caseless: Bool, target: UInt8](b: Byte) -> Bool:
    """Scalar companion of probe_eq."""
    comptime if caseless:
        return (b | 0x20) == target
    else:
        return b == target


# Literal length from which `_lit_verify_rest` compares vector chunks
# instead of one byte at a time. x86 from 4 bytes: one 4-lane compare
# against two byte compares measured 1-5 % on 5- and 6-byte literals
# ("world" in 11 bytes, "needle" in 100) in every layout tried, and
# nothing on the 1 KB rows. NEON was not measured: it starts at a full
# 16-byte register, where one compare replaces at least 14.
comptime LIT_VERIFY_VEC_MIN = 16 if CompilationTarget.has_neon() else 4


def _lit_chunk_width(n: Int) -> Int:
    """Comptime: the widest power of two that is <= `n` and <= the
    target's byte-vector width."""
    var v = 1
    while 2 * v <= n and 2 * v <= simd_width_of[DType.uint8]():
        v *= 2
    return v


def _lit_chunk[
    n: Int, //, V: Int
](lit: Array[UInt8, n], off: Int) -> SIMD[DType.uint8, V]:
    """Comptime: literal bytes [off, off + V) as a vector constant."""
    var v = SIMD[DType.uint8, V](0)
    for i in range(V):
        v[i] = lit[off + i]
    return v


def _lit_fold_chunk[
    n: Int, //, V: Int
](cl: Array[Bool, n], off: Int) -> SIMD[DType.uint8, V]:
    """Comptime: 0x20 in the caseless lanes of [off, off + V), 0 elsewhere
    — OR-ed into the input chunk, it folds those bytes to the lowercase
    letter the literal stores (see `probe_eq`)."""
    var v = SIMD[DType.uint8, V](0)
    for i in range(V):
        if cl[off + i]:
            v[i] = 0x20
    return v


@always_inline
def _lit_verify_rest[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
](input: Span[Byte, origin], pos: Int) -> Bool:
    """Verify the literal bytes the probe masks didn't check (every
    offset except the two probe offsets).

    A literal of LIT_VERIFY_VEC_MIN bytes or more is compared in vector
    chunks instead (the probe bytes included, which costs nothing): V
    bytes per compare, V the widest power of two the literal and the
    target hold, the last chunk overlapping the one before it. The byte
    chain is one compare-and-branch per literal byte on a TRUE candidate —
    62 of them for a 64-byte literal, which was most of a 2 KB search for
    it."""
    var ptr = Pointer(input.unsafe_ptr())
    var ok = True
    comptime if n >= LIT_VERIFY_VEC_MIN:
        comptime V = _lit_chunk_width(n)
        comptime for c in range((n + V - 1) // V):
            comptime off = min(c * V, n - V)
            comptime lv = _lit_chunk[V](lit, off)
            comptime fold = _lit_fold_chunk[V](cl, off)
            if ok:
                var v = ptr.unsafe_offset(pos + off).unsafe_load[width=V]()
                comptime if fold.ne(0).reduce_or():
                    v = v | fold
                ok = not v.ne(lv).reduce_or()
        return ok
    else:
        comptime for k in range(n):
            comptime if k != off_a and k != off_b:
                comptime pb = lit[k]
                comptime pc = cl[k]
                if ok:
                    ok = probe_eq1[caseless=pc, target=pb](
                        ptr[unsafe_offset=pos + k]
                    )
        return ok


@always_inline
def _lit_first_verified_lane[
    origin: Origin,
    n: Int,
    W: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
](input: Span[Byte, origin], base: Int, m: SIMD[DType.bool, W]) -> Int:
    """First lane of the candidate mask that passes full literal
    verification, as an absolute input position, or -1."""
    var bits = lane_bits(m)
    while bits != 0:
        var j = first_lane_index(bits)
        if _lit_verify_rest[lit=lit, cl=cl, off_a=off_a, off_b=off_b](
            input, base + j
        ):
            return base + j
        bits = clear_first_lane(bits)
    return -1


@always_inline
def simd_find_literal_rare[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
    alt: Int = -1,
](input: Span[Byte, origin], start: Int) -> Int:
    """Find the first position >= `start` where the `n`-byte literal
    matches (exact bytes; caseless positions store the lowercase letter
    and accept either case via the |0x20 fold). Returns the position or
    -1.

    Mula's vectorized memmem with rarest-position probes: a 4x-unrolled
    two-byte SIMD filter probing offsets `off_a` (the gate) and `off_b`
    (pick them with select_probe_offsets so the gate is the rarest
    literal position and `off_b` the second rarest). Each iteration
    processes 4*W bytes, loading 4 chunks at the gate offset and
    OR-combining their equality masks for a single early-out; when any
    chunk has a candidate, the second probe's chunks combine
    branch-free and surviving lanes are verified across the whole
    literal. Lifted out of the engine's filter-prefix scanner so the
    inner-literal strategy shares one kernel.

    The ranks are a static guess: `[`/`]` are rare in prose and on
    every line of a log, and a CJK lead byte ranked rare shows up every
    few dozen bytes of Chinese. When more than a quarter of the blocks
    so far raised a gate candidate that did not verify, the scan
    re-enters PAIRED — every chunk tests two bytes and branches only on
    a joint hit (memchr's packed pair) — on `alt` (a literal byte that
    is neither probe byte) and the gate, or on both probes when there is
    no `alt`. The switch leaves the scan as a sentinel and re-enters
    here, so the scan stays a leaf.

    When joint hits that do not verify come that often too, the text
    repeats most of the literal (`code 17` in a log full of `code 18`),
    and no guess made ahead helps: `_learned_scan` probes the byte the
    failures themselves failed at.
    """
    var r = _rare_scan[
        lit=lit, cl=cl, off_a=off_a, off_b=off_b, adapt=True, paired=False
    ](input, start)
    if r >= -1:
        return r
    return _rare_scan_dense[
        lit=lit,
        cl=cl,
        off_a=off_a,
        off_b=off_b,
        alt=alt,
    ](input, -2 - r)


# How close by the first gate byte that is not the literal's says that it is a
# common one.
comptime LONE_NEAR = 256
# With more bytes than this to go, one gate byte at the head of the text says
# nothing about the rest: the scan that changes over when candidates fail finds
# out about a gate byte that is not there again in half the time (`id=7`, then
# 256 KB of prose without a `=`).
comptime LONE_DENSE = 2048


@always_inline
def simd_find_literal_lone[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
    alt: Int = -1,
](input: Span[Byte, origin], start: Int) -> Int:
    """`simd_find_literal_rare` for a literal that is probably not there, or
    close by: the gate byte is looked for by itself first. Most texts without
    the literal have none, which one memchr says, and the first one there is
    is very often the literal's. Then, out of line, the scan for both."""
    var from_ = start
    comptime if SHORT_PAIR:
        if (
            len(input) < simd_width_of[DType.uint8]() + n - 1
            and len(input) - start >= SHORT_MIN + n - 1
        ):
            return _rare_scan_near[lit=lit, cl=cl, off_a=off_a, off_b=off_b](
                input, start
            )
    comptime if not cl[off_a]:
        comptime gate = lit[off_a]
        from_ = simd_find_byte(input, gate, start + off_a) - off_a
        if from_ < start:
            return -1
        if from_ + n <= len(input) and _lit_verify_rest[
            lit=lit, cl=cl, off_a=off_a, off_b=-1
        ](input, from_):
            return from_
        from_ += 1
        if from_ - start < LONE_NEAR and len(input) - from_ < LONE_DENSE:
            # The gate is common here: both probes, from the next one on.
            return _rare_scan_dense[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b, alt=alt
            ](input, from_)
    return _rare_scan_far[lit=lit, cl=cl, off_a=off_a, off_b=off_b, alt=alt](
        input, from_
    )


@no_inline
def _rare_scan_far[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
    alt: Int,
](input: Span[Byte, origin], start: Int) -> Int:
    """`simd_find_literal_rare` out of line."""
    return simd_find_literal_rare[
        lit=lit, cl=cl, off_a=off_a, off_b=off_b, alt=alt
    ](input, start)


@no_inline
def _rare_scan_dense[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
    alt: Int,
](input: Span[Byte, origin], start: Int) -> Int:
    """What `simd_find_literal_rare` goes on with from `start`, where the
    gate byte proved to be common."""
    comptime pa = alt if alt >= 0 else off_b
    comptime if n == 2:
        # Both bytes are probed already.
        return _rare_scan[
            lit=lit, cl=cl, off_a=pa, off_b=off_a, adapt=False, paired=True
        ](input, start)
    else:
        var r = _rare_scan[
            lit=lit, cl=cl, off_a=pa, off_b=off_a, adapt=True, paired=True
        ](input, start)
        if r >= -1:
            return r
        comptime folds = _fold_bytes(cl)
        return _learned_scan(
            input,
            -2 - r,
            global_constant[lit]().unsafe_ptr(),
            global_constant[folds]().unsafe_ptr(),
            n,
            off_a,
        )


def _fold_bytes[n: Int, //](cl: Array[Bool, n]) -> Array[UInt8, n]:
    """Comptime: what each position's byte is OR-ed with before it is
    compared."""
    var out = Array[UInt8, n](fill=0)
    for i in range(n):
        if cl[i]:
            out[i] = 0x20
    return out^


def _learned_scan[
    origin: Origin, lo: Origin, fo: Origin, //
](
    input: Span[Byte, origin],
    start: Int,
    lit: Pointer[UInt8, lo],
    folds: Pointer[UInt8, fo],
    n: Int,
    first_probe: Int,
) -> Int:
    """The literal's first occurrence from `start` on, with two probes
    chosen by the text: a candidate that fails names the first byte where
    it differs from the literal, and every eighth such failure makes that
    byte a probe in place of the older of the two, from its next occurrence
    on, unless that was close by twice. One body for all literals: it only
    runs where the scans above got nowhere."""
    var pos = start
    var probes = (first_probe, 0 if first_probe != 0 else n - 1)
    var looks = 2
    while True:
        var r = _learned_pair(input, pos, lit, folds, n, probes, looks > 0)
        if r[0] > -2:
            return r[0]
        # The new probe may be nowhere near: alone it finds out faster.
        pos = -2 - r[0]
        probes = (r[1], r[2])
        var at = simd_find_byte(input, lit[unsafe_offset=r[2]], pos + r[2])
        if at < 0:
            return -1
        comptime W = simd_width_of[DType.uint8]()
        if at - r[2] - pos < 4 * W:
            looks -= 1
        # Some bytes back, so that this probe's loads are aligned: loads that
        # all cross a cache line are 1.2x slower.
        var over = (Int(input.unsafe_ptr()) + at) & (W - 1)
        pos = max(pos, at - r[2] - over)


@no_inline
def _learned_pair[
    origin: Origin, lo: Origin, fo: Origin, //
](
    input: Span[Byte, origin],
    start: Int,
    lit: Pointer[UInt8, lo],
    folds: Pointer[UInt8, fo],
    n: Int,
    probes: Tuple[Int, Int],
    look: Bool,
) -> Tuple[Int, Int, Int]:
    """`_learned_scan` from `start` on with these two probes. `look`: it stops
    at a new one, with (-2 - pos, probe, probe), the new one last."""
    comptime W = simd_width_of[DType.uint8]()
    comptime V = SIMD[DType.uint8, W]
    var ptr = Pointer(input.unsafe_ptr())
    var stop = len(input) - n
    var pos = start
    var off_a = probes[0]
    var off_b = probes[1]
    var failed = 0
    while pos <= stop:
        var a = V(lit[unsafe_offset=off_a])
        var fa = V(folds[unsafe_offset=off_a])
        var b = V(lit[unsafe_offset=off_b])
        var fb = V(folds[unsafe_offset=off_b])
        var learned = off_b

        @always_inline
        def hits(
            at: Int,
        ) {imm ptr, imm off_a, imm off_b, imm a, imm b, imm fa, imm fb} -> SIMD[
            DType.bool, W
        ]:
            return (
                ptr.unsafe_offset(at + off_a).unsafe_load[width=W]() | fa
            ).eq(a) & (
                ptr.unsafe_offset(at + off_b).unsafe_load[width=W]() | fb
            ).eq(
                b
            )

        while pos + W - 1 <= stop:
            var hit = SIMD[DType.bool, W](fill=False)
            while pos + 4 * W - 1 <= stop:
                hit = hits(pos)
                var hit1 = hits(pos + W)
                var hit2 = hits(pos + 2 * W)
                var hit3 = hits(pos + 3 * W)
                if ((hit | hit1) | (hit2 | hit3)).reduce_or():
                    # On to the first of the four that has one.
                    if not hit.reduce_or():
                        hit = hit1
                        pos += W
                        if not hit.reduce_or():
                            hit = hit2
                            pos += W
                            if not hit.reduce_or():
                                hit = hit3
                                pos += W
                    break
                pos += 4 * W
            if pos + 4 * W - 1 > stop:
                # (Behind the last four, or a hit close to them: again.)
                if pos + W - 1 > stop:
                    break
                hit = hits(pos)
            var bits = lane_bits(hit)
            while bits != 0:
                var at = pos + first_lane_index(bits)
                var d = _lit_differs(ptr.unsafe_offset(at), lit, folds, n)
                if d < 0:
                    return (at, 0, 0)
                failed += 1
                learned = d
                bits = clear_first_lane(bits)
            pos += W
            if failed >= 8:
                failed = 0
                if learned != off_a and learned != off_b:
                    off_a = off_b
                    off_b = learned
                    if look and folds[unsafe_offset=learned] == 0:
                        return (-2 - pos, off_a, off_b)
                    break
        if pos + W - 1 > stop:
            while pos <= stop:
                if _lit_differs(ptr.unsafe_offset(pos), lit, folds, n) < 0:
                    return (pos, 0, 0)
                pos += 1
    return (-1, 0, 0)


@always_inline
def _lit_differs[
    to: Origin, lo: Origin, fo: Origin, //
](
    text: Pointer[UInt8, to],
    lit: Pointer[UInt8, lo],
    folds: Pointer[UInt8, fo],
    n: Int,
) -> Int:
    """The first of `n` offsets where the text is not the literal, or -1."""
    for i in range(n):
        if (text[unsafe_offset=i] | folds[unsafe_offset=i]) != lit[
            unsafe_offset=i
        ]:
            return i
    return -1


@always_inline
def _rare_scan_short[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
](input: Span[Byte, origin], pos: Int) -> Int:
    """The literal's first occurrence from `pos` on where SHORT_MIN places are
    left, and fewer than a vector of them: both probes in one look."""
    var left = len(input) - (n - 1) - pos
    var at = Pointer(input.unsafe_ptr()).unsafe_offset(pos)
    var va = load_short(at.unsafe_offset(off_a), left)
    var vb = load_short(at.unsafe_offset(off_b), left)
    var bits = lane_bits(
        probe_eq[caseless=cl[off_a], target=lit[off_a]](va[0])
        & probe_eq[caseless=cl[off_b], target=lit[off_b]](vb[0])
    )
    if bits == 0:
        return -1
    bits = short_bits(bits, left, va[1])
    while bits != 0:
        var j = pos + first_lane_index(bits)
        if _lit_verify_rest[lit=lit, cl=cl, off_a=off_a, off_b=off_b](input, j):
            return j
        bits = clear_first_lane(bits)
    return -1


@no_inline
def _rare_scan_near[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
](input: Span[Byte, origin], pos: Int) -> Int:
    """`_rare_scan_short` where it is not the whole of a search: in line there
    it is 2 to 4 ns faster."""
    return _rare_scan_short[lit=lit, cl=cl, off_a=off_a, off_b=off_b](
        input, pos
    )


def _rare_scan[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
    off_a: Int,
    off_b: Int,
    adapt: Bool,
    paired: Bool,
](input: Span[Byte, origin], start: Int) -> Int:
    """simd_find_literal_rare's scan. With `adapt`, returns `-2 - pos`
    when the gate proved dense: `pos` is where the scan stopped, every
    candidate before it rejected. `paired` tests both probes in the
    unrolled body instead of gating on `off_a` alone."""
    comptime assert n >= 2, "simd_find_literal_rare needs a >= 2 byte literal"
    comptime assert (
        0 <= off_a < n and 0 <= off_b < n and off_a != off_b
    ), "probe offsets out of range"
    comptime W = simd_width_of[DType.uint8]()
    comptime byte_a = lit[off_a]
    comptime byte_b = lit[off_b]
    comptime ca = cl[off_a]
    comptime cb = cl[off_b]
    # Loop guards use the full literal extent, not off_b: a candidate in
    # the last lane is verified across all n bytes.
    comptime last_off = n - 1
    var input_len = len(input)
    var ptr = Pointer(input.unsafe_ptr())
    var pos = start
    comptime if SHORT_PAIR:
        # Shorter than a native chunk of candidates: leave before any
        # chunk code (see `simd_find_byte`).
        if input_len < W + last_off:
            if input_len - last_off - pos < SHORT_MIN:
                return _rare_scan_hop[lit=lit, cl=cl](input, pos)
            return _rare_scan_short[lit=lit, cl=cl, off_a=off_a, off_b=off_b](
                input, pos
            )
    # A gate byte that misses costs a second load; a joint hit that fails,
    # and the scan that learns from it, are dear only where most blocks have
    # one.
    comptime per_block = 3 if paired else 1
    var gate_misses = 0
    var e0 = SIMD[DType.bool, W](fill=False)
    var e1 = e0
    var e2 = e0
    var e3 = e0

    # 4x-unrolled SIMD body: 4*W bytes per iter. Blocks without a gate
    # candidate stay in the inner loop, which carries nothing but `pos`:
    # with the hit path in the same loop, LLVM if-converted the
    # `gate_misses` update into the latch of every block (+28% on 1 MB
    # without a single gate hit).
    if input_len - pos >= 16 * W + last_off:
        # A long scan reads whole cache lines, at the gate. One chunk comes
        # first, so that there is something to go back over.
        var m = probe_eq[caseless=ca, target=byte_a](
            ptr.unsafe_offset(pos + off_a).unsafe_load[width=W]()
        ) & probe_eq[caseless=cb, target=byte_b](
            ptr.unsafe_offset(pos + off_b).unsafe_load[width=W]()
        )
        if m.reduce_or():
            var r = _lit_first_verified_lane[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b
            ](input, pos, m)
            if r >= 0:
                return r
        pos += W
        pos -= Int(ptr.unsafe_offset(pos + off_a)) & (W - 1)
    while True:
        while pos + 4 * W + last_off <= input_len:
            # The two loads of a vector side by side: with the four of the
            # rarer byte first, 256 KB in the second cache took 1.3 times as
            # long (AVX-512, the same instructions).
            e0 = probe_eq[caseless=ca, target=byte_a](
                ptr.unsafe_offset(pos + off_a).unsafe_load[width=W]()
            )
            comptime if paired:
                e0 = e0 & probe_eq[caseless=cb, target=byte_b](
                    ptr.unsafe_offset(pos + off_b).unsafe_load[width=W]()
                )
            e1 = probe_eq[caseless=ca, target=byte_a](
                ptr.unsafe_offset(pos + W + off_a).unsafe_load[width=W]()
            )
            comptime if paired:
                e1 = e1 & probe_eq[caseless=cb, target=byte_b](
                    ptr.unsafe_offset(pos + W + off_b).unsafe_load[width=W]()
                )
            e2 = probe_eq[caseless=ca, target=byte_a](
                ptr.unsafe_offset(pos + 2 * W + off_a).unsafe_load[width=W]()
            )
            comptime if paired:
                e2 = e2 & probe_eq[caseless=cb, target=byte_b](
                    ptr.unsafe_offset(pos + 2 * W + off_b).unsafe_load[
                        width=W
                    ]()
                )
            e3 = probe_eq[caseless=ca, target=byte_a](
                ptr.unsafe_offset(pos + 3 * W + off_a).unsafe_load[width=W]()
            )
            comptime if paired:
                e3 = e3 & probe_eq[caseless=cb, target=byte_b](
                    ptr.unsafe_offset(pos + 3 * W + off_b).unsafe_load[
                        width=W
                    ]()
                )
            if (e0 | e1 | e2 | e3).reduce_or():
                break
            pos += 4 * W
        if pos + 4 * W + last_off > input_len:
            break
        var m0 = e0
        var m1 = e1
        var m2 = e2
        var m3 = e3
        comptime if not paired:
            var l0 = ptr.unsafe_offset(pos + off_b).unsafe_load[width=W]()
            var l1 = ptr.unsafe_offset(pos + W + off_b).unsafe_load[width=W]()
            var l2 = ptr.unsafe_offset(pos + 2 * W + off_b).unsafe_load[
                width=W
            ]()
            var l3 = ptr.unsafe_offset(pos + 3 * W + off_b).unsafe_load[
                width=W
            ]()
            m0 = e0 & probe_eq[caseless=cb, target=byte_b](l0)
            m1 = e1 & probe_eq[caseless=cb, target=byte_b](l1)
            m2 = e2 & probe_eq[caseless=cb, target=byte_b](l2)
            m3 = e3 & probe_eq[caseless=cb, target=byte_b](l3)
        if (m0 | m1 | m2 | m3).reduce_or():
            var r = _lit_first_verified_lane[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b
            ](input, pos, m0)
            if r >= 0:
                return r
            r = _lit_first_verified_lane[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b
            ](input, pos + W, m1)
            if r >= 0:
                return r
            r = _lit_first_verified_lane[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b
            ](input, pos + 2 * W, m2)
            if r >= 0:
                return r
            r = _lit_first_verified_lane[
                lit=lit, cl=cl, off_a=off_a, off_b=off_b
            ](input, pos + 3 * W, m3)
            if r >= 0:
                return r
        comptime if adapt:
            gate_misses += 1
            if gate_misses >= 8 and 4 * gate_misses > per_block * (
                (pos - start) // (4 * W)
            ):
                return -2 - (pos + 4 * W)
        pos += 4 * W

    # Single-chunk SIMD body for the bytes between the unrolled body and
    # the tail
    while pos + W + last_off <= input_len:
        var block_a = ptr.unsafe_offset(pos + off_a).unsafe_load[width=W]()
        var mask_a = probe_eq[caseless=ca, target=byte_a](block_a)
        if mask_a.reduce_or():
            var block_b = ptr.unsafe_offset(pos + off_b).unsafe_load[width=W]()
            var mask = mask_a & probe_eq[caseless=cb, target=byte_b](block_b)
            if mask.reduce_or():
                var r = _lit_first_verified_lane[
                    lit=lit, cl=cl, off_a=off_a, off_b=off_b
                ](input, pos, mask)
                if r >= 0:
                    return r
        pos += W

    comptime if not SHORT_PAIR:
        # Too short for a chunk (the targets that left above aside).
        if input_len < W + last_off:
            return _rare_scan_hop[lit=lit, cl=cl](input, pos)

    # Tail (< W remaining candidates): one more chunk, overlapping the
    # last one and ending at the input's end, with the lanes before
    # `pos` masked off (they were already scanned).
    if pos + last_off >= input_len:
        return -1
    var base = input_len - last_off - W
    var block_a = ptr.unsafe_offset(base + off_a).unsafe_load[width=W]()
    var block_b = ptr.unsafe_offset(base + off_b).unsafe_load[width=W]()
    var mask = (
        probe_eq[caseless=ca, target=byte_a](block_a)
        & probe_eq[caseless=cb, target=byte_b](block_b)
        & iota[DType.uint8, W]().ge(UInt8(pos - base))
    )
    if not mask.reduce_or():
        return -1
    return _lit_first_verified_lane[lit=lit, cl=cl, off_a=off_a, off_b=off_b](
        input, base, mask
    )


@always_inline
def _rare_scan_hop[
    origin: Origin,
    n: Int,
    //,
    lit: Array[UInt8, n],
    cl: Array[Bool, n],
](input: Span[Byte, origin], start: Int) -> Int:
    """The literal's first occurrence at or after `start` without the
    probe filter, for inputs too short for one chunk of it. With an exact
    first byte, hop between its occurrences via simd_find_byte (a scalar
    per-position verify measured 1.9x slower on 100B-input searches,
    where the tail dominates); a caseless first byte falls back to the
    per-position verify."""
    var last = len(input) - n
    var pos = start
    comptime c0 = cl[0]
    # An exact first byte is already verified by the hop.
    comptime j0 = -1 if c0 else 0
    while pos <= last:
        comptime if not c0:
            comptime fb = lit[0]
            pos = simd_find_byte(span_cut(input, 0, last + 1), fb, pos)
            if pos < 0:
                return -1
        if _lit_verify_rest[lit=lit, cl=cl, off_a=j0, off_b=-1](input, pos):
            return pos
        pos += 1
    return -1


def simd_find_literal[
    origin: Origin, //
](input: Span[Byte, origin], lit: SIMD, start: Int) -> Int:
    """Find the first occurrence of the `lit.size`-byte literal in input.

    SIMD-scans W bytes at a time for first-byte candidates, then verifies
    each candidate with a single `lit.size`-wide load+compare. Advancing a
    whole SIMD chunk per iteration instead of one byte keeps the common
    (no-candidate) path vectorized.
    """
    var input_len = len(input)
    var last_start = input_len - lit.length
    var pos = start
    var ptr = Pointer(input.unsafe_ptr()).unsafe_bitcast[Scalar[lit.dtype]]()
    var first_byte = lit[0].cast[DType.uint8]()

    while pos <= last_start:
        var candidate = simd_find_byte(input, first_byte, pos)
        if candidate < 0 or candidate > last_start:
            return -1
        var chunk = ptr.unsafe_offset(candidate).unsafe_load[width=lit.length]()
        if chunk == lit:
            return candidate
        pos = candidate + 1

    return -1
