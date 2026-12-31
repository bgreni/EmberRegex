"""The fingerprint prefilter: candidate starts from the byte sets of
several positions of the match at once.

Every match of `[0-9a-f]{8}-[0-9a-f]{4}-...` has a hex digit at offsets
0-7 and a `-` at offset 8 and at offset 13. The NFA gives that set for
each offset up to the shortest match (`build_fingerprint`: the states
alive after exactly j bytes), the background byte frequencies say which
few offsets together let the fewest positions through, and one vector
loop tests those offsets of W starts at a time (`fingerprint_find`). It
needs no literal: `[A-Z][0-9][A-Z]`, `\\d{4}-\\d\\d-` and
`agg[act]taaa|ttta[agt]cct` all have one.

Everything is data: a `Fingerprint` holds the sets as two nibble tables, in
which a set is up to eight products of low and high nibbles (`\\w` is four of
them, a digit one) and an offset asks for the bits of its own, and one walker
serves every pattern of a program. The rarest offset alone decides whether a
stretch of text is looked at, by the cheapest compare that knows its set.
Where the pattern begins with branches that together say little (`int`, `float`,
`str`, `bool`: one of `ifsb` and then one of `nlto`), the others are tested
branch by branch, up to eight groups of them, a bit each (`_fill_buckets`).

What passes is then checked against the sets of ALL of the first
offsets, up to 32, in one compare (`_fp_check`): text made of near
misses (`2025-10-31 12:00` for a pattern with a `T`) stays in the scan.
A candidate is a position where the pattern may match; the engine that
asked decides.
"""

from std.bit import pop_count
from std.builtin.globals import global_constant
from std.math import iota
from std.memory import bitcast
from std.sys import simd_width_of

from .raw import Raw, max, min, range, span_cut
from .constants import is_word_byte
from .nfa import NFA, NFAStateKind
from .optimize import LiteralAlt, RANK_SHARES, loop_body_bitmap
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    _NibbleTable,
    _class_hit,
    ByteBits,
    WORD_BITS,
    bits_are_span,
    bits_between,
    bits_count,
    class_masks,
    few_bytes,
    nibble_lookup,
)
from .teddy import _alt_rare_plan
from .simd_scan import (
    SHORT_MIN,
    SHORT_PAIR,
    simd_find_byte,
    clear_first_lane,
    first_lane_index,
    lane_bits,
    load_short,
    short_bits,
)

# Leading branches followed one by one; more are taken as one branch.
comptime FP_MAX_BRANCHES = 128
# Offsets followed: of several branches, and of a single one, whose
# rarest set may be far in (`[a-q][^u-z]{80}x`).
comptime FP_SPAN = 16
comptime FP_SPAN_SINGLE = 96
# States stepped before the walk settles for the offsets it has.
comptime FP_VISITS = 6000
# Estimated candidates per byte: enough offsets are taken when they are
# below FP_ENOUGH, and with more than FP_MAX_DENSITY there is no
# fingerprint.
comptime FP_ENOUGH = 0.0005
comptime FP_MAX_DENSITY = 0.01
# ...where the branches are tested apart, which is asked for only if one test
# for all of them lets more than FP_APART through (`\\bcat\\b|\\bdog\\b`, 0.0007,
# took 1.8 times as long apart). Their groups, and the offsets.
comptime FP_MAX_BUCKETS = 0.02
comptime FP_APART = 0.005
comptime FP_BUCKETS = 8
comptime FP_BUCKET_OFFSETS = 3
# One of few offsets that says enough with the check of all the others behind
# it, at a fifth of what an attempt costs (`(?:[A-Z][a-z]+\s*){10}`).
comptime FP_MAX_CHECKED = 0.025
comptime FP_CHECK_DENSITY = 0.04
comptime FP_CHECK_LEN = 5
comptime FP_CHECK_COST = 0.2
# ...but in the few bytes ahead of an anchor one that is no filter by itself
# still names the starts worth an attempt (`Regex._gap_candidate`).
comptime FP_WEAK_DENSITY = 0.3
comptime FP_MAX_OFFSETS = 4
# Offsets the scan adds when its candidates keep failing the check.
comptime FP_MORE_OFFSETS = 2
# `alt_fingerprint`: a candidate that fails, in the vector operations of 64
# bytes (some 10 ns, at 0.12 ns for one), and the share of Teddy's cost from
# which on the fingerprint is worth it.
comptime FP_FALSE_COST = 5000.0
comptime FP_ALT_GAIN = 0.75
# ...and of a Teddy that looks for one rare byte of each literal, which does
# better than it is estimated: `Sher[a-z]+|Hol[a-z]+` at 0.41 lost a quarter,
# `Huck[a-z]+|Saw[a-z]+` at 0.35 won a half.
comptime FP_ALT_GAIN_RARE = 0.4
# Blocks that are not asked for the first tested offset alone, behind one that
# had it.
comptime FP_LEAD_REST = 7
# How far ahead `_fp_far` looks for a byte before it takes it to be rare.
comptime FP_FAR = 1024
# Offsets one block of the candidate check covers.
comptime FP_VERIFY = 32
# Branches of a leading alternation it asks one by one, over that block: text
# made of the branches' bytes (`agg[act]taaa|ttta[agt]cct` in a genome) passes
# the sets of all of them together.
comptime FP_VERIFY_BRANCHES = 4
# Failed candidates before the scan asks whether they come too often.
comptime FP_PROBATION = 8
# ...and with nothing left to add, before it asks whether it is a scan at
# all: more than one of FP_CONCEDE bytes is not.
comptime FP_CONCEDE_AFTER = 64
comptime FP_CONCEDE = 4

# The share of each byte in text: `RANK_SHARES` over its sum for the bytes of
# ASCII text.
comptime BYTE_PROBS = RANK_SHARES / SIMD[DType.float64, 256](7.5)
# What all bytes from 0x80 up come to in text that is mostly ASCII.
comptime FP_HIGH_SHARE = 0.01


def bits_prob(set: ByteBits, script: Bool = False) -> Float64:
    """Comptime: the estimated share of the set's bytes in text. A set of
    bytes from 0x80 up alone is looked for in text of a script that has them:
    half of the bytes are trail bytes, evenly, and a script has few lead bytes
    (Russian 0.30 and 0.13, Chinese 0.03 to 0.08 each). One that has ASCII
    bytes too (`[^a-z]`, `[x\\xE0-\\xFF]`) is taken to meet ASCII, unless what
    stands beside it says that the text is of such a `script`."""
    var trail = Float64(Int(pop_count(set[2])))
    var two = Float64(Int(pop_count(set[3] & 0xFFFFFFFF)))
    var more = Float64(Int(pop_count(set[3] >> 32)))
    var t = trail / 128.0 + two * 0.2 + more * 0.06
    if (set[0] | set[1]) == 0:
        return min(t, 1.0)
    var probs = BYTE_PROBS
    if not script:
        t = (trail + two + more) * (FP_HIGH_SHARE / 128.0)
    for j in range(2):
        var w = set[j]
        var b = 64 * j
        while w != 0:
            if w & 1 != 0:
                t += probs[b]
            w >>= 1
            b += 1
    return min(t, 1.0)


# The share of the bytes that are not in a word.
comptime NOT_IN_WORD = 1.0 - bits_prob(WORD_BITS)


@fieldwise_init
struct Fingerprint(Copyable, Movable, TrivialRegisterPassable):
    """The plan `fingerprint_find` runs, free of pointers: what reads it
    does not pay for the NFA it came from."""

    var valid: Bool
    var density: Float64
    """Estimated candidates per byte of text."""
    var checked: Float64
    """And how many of them pass the check."""
    var full: Float64
    """...with the `more` offsets too."""
    var min_len: Int
    """Offsets with a set: no match is shorter."""
    var n: Int
    """Offsets tested: `off[0 .. n)`."""
    var more: Int
    """...and behind them those tested as well on text full of near
    misses."""
    var off: SIMD[DType.int32, 8]
    var word_start: Bool
    """A match also begins where a word does: the caller's analysis."""
    var lo: _NibbleTable
    """`lo[low] & hi[high]` is the byte's membership in up to eight products..."""
    var hi: _NibbleTable
    var need: SIMD[DType.uint8, 8]
    """...of which the byte at `off[k]` must be in one that this names."""
    var plain: Int
    """A bit per tested offset whose set is `(byte | mask) - low <= width`: a
    byte, a letter in either case, digits. The others go through the tables."""
    var few: Int
    """A bit per one that has two or three other bytes: `low`, `width` and
    `mask`."""
    var mask: SIMD[DType.uint8, 8]
    var low: SIMD[DType.uint8, 8]
    var width: SIMD[DType.uint8, 8]
    var only: SIMD[DType.int16, 8]
    """The byte of a tested offset that has but one, or -1."""
    var buckets: Int
    """0, or how many offsets are tested for each group of branches by itself,
    in place of `off[0 .. n)`: a bit per group."""
    var b_off: SIMD[DType.int32, 4]
    var b_lo: SIMD[DType.uint8, 64]
    """Per such offset, the groups by low nibble..."""
    var b_hi: SIMD[DType.uint8, 64]
    """...and by high nibble."""
    var branches: Int
    var check: SIMD[DType.uint8, 8 * FP_VERIFY]
    """The candidate check: a block like `need` per branch, 0 where the byte
    may be any; behind FP_VERIFY_BRANCHES of them one for the last offsets of a
    match that is longer than a block."""

    def __init__(out self):
        self = Self(
            valid=False,
            density=1.0,
            full=1.0,
            checked=1.0,
            min_len=0,
            n=0,
            more=0,
            off=0,
            word_start=False,
            lo=0,
            hi=0,
            need=0,
            plain=0,
            few=0,
            mask=0,
            low=0,
            width=0,
            only=-1,
            buckets=0,
            b_off=0,
            b_lo=0,
            b_hi=0,
            branches=1,
            check=0,
        )

    def last(self) -> Int:
        """The largest of the offsets tested at first."""
        var m = 0
        for k in range(self.n):
            m = max(m, Int(self.off[k]))
        for k in range(self.buckets):
            m = max(m, Int(self.b_off[k]))
        return m


comptime _W = simd_width_of[DType.uint8]()
comptime _V = SIMD[DType.uint8, _W]


def _state_set(nfa: NFA, s: Int) -> ByteBits:
    """Comptime: the bytes a consuming state accepts."""
    return bitcast[DType.uint64, 4](loop_body_bitmap(nfa, s))


struct _Offsets(Movable):
    """The byte sets per branch and offset, and the scratch of the walk
    that fills them."""

    var ok: Bool
    var branches: Int
    var length: Int
    """Offsets every branch has a set for."""
    var span: Int
    var sets: List[ByteBits]  # [branch * span + offset]

    def __init__(out self):
        self.ok = False
        self.branches = 0
        self.length = 0
        self.span = 0
        self.sets = List[ByteBits]()


def _consuming_from[
    o1: MutOrigin, o2: MutOrigin, o3: MutOrigin, //
](
    nfa: NFA,
    frm: Int,
    mark: Int,
    stamp: Raw[Int, o1],
    stack: Raw[Int, o2],
    into: Raw[Int, o3],
    mut count: Int,
) -> Bool:
    """Comptime: appends the consuming states that `frm` reaches without a
    byte to `into`, which holds `count`, those stamped `mark` left out;
    False when a match can end here, or the walk cannot tell."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var top = 1
    stack[unsafe_offset=0] = frm
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s < 0 or s >= n or stamp[unsafe_offset=s] == mark:
            continue
        stamp[unsafe_offset=s] = mark
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset | .any:
                into[unsafe_offset=count] = s
                count += 1
            case .split:
                # `out1` on top: the branches in pattern order.
                stack[unsafe_offset=top] = st.out2
                stack[unsafe_offset=top + 1] = st.out1
                top += 2
            case .match | .backref:
                return False
            case _:
                stack[unsafe_offset=top] = st.out1
                top += 1
    return True


def _collect_offsets(
    nfa: NFA, start: Int, before: ByteBits, max_span: Int, out res: _Offsets
):
    """Comptime: follow the pattern from state `start`, one branch of the
    leading alternation at a time, and record which bytes can be at each
    offset. Zero-width states are passed through whatever they ask for,
    which only makes the sets larger; a branch ends at the first offset
    a match need not reach, and at a backreference. A `before` that is not
    empty is the set of the byte ahead of `start`: it takes offset 0 of
    every branch."""
    res = _Offsets()
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var stamp_l = List[Int](unsafe_uninit_length=n + 1)
    var stamp = Raw(stamp_l.unsafe_ptr())
    for i in range(n):
        stamp[unsafe_offset=i] = 0
    # A state is expanded once per closure and pushes at most two.
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 4)
    var stack = Raw(stack_l.unsafe_ptr())
    # The states alive at one offset and at the next, by turns.
    var both_l = List[Int](unsafe_uninit_length=2 * n + 1)
    var both = Raw(both_l.unsafe_ptr())
    var heads_l = List[Int](unsafe_uninit_length=n + 1)
    var heads = Raw(heads_l.unsafe_ptr())
    var num_heads = 0
    var mark = 1

    if (
        not _consuming_from(nfa, start, mark, stamp, stack, heads, num_heads)
        or num_heads == 0
    ):
        return
    var ahead = before.ne(0).reduce_or()
    var single = num_heads == 1 or num_heads > FP_MAX_BRANCHES
    res.branches = 1 if single else num_heads
    res.span = min(FP_SPAN_SINGLE if single else FP_SPAN, max_span)
    res.length = res.span
    res.sets = List[ByteBits](unsafe_uninit_length=res.branches * res.span + 1)
    var sets = Raw(res.sets.unsafe_ptr())
    var visits = 0
    for b in range(res.branches):
        var cur = 0
        var nxt = n
        var count: Int
        if single:
            for i in range(num_heads):
                both[unsafe_offset=cur + i] = heads[unsafe_offset=i]
            count = num_heads
        else:
            both[unsafe_offset=cur] = heads[unsafe_offset=b]
            count = 1
        var j = 0
        if ahead:
            sets[unsafe_offset=b * res.span] = before
            j = 1
        while j < res.length:
            var v = ByteBits(0)
            for i in range(count):
                v |= _state_set(nfa, both[unsafe_offset=cur + i])
            sets[unsafe_offset=b * res.span + j] = v
            j += 1
            if j == res.length:
                break
            mark += 1
            visits += count
            var more = 0
            var alive = visits <= FP_VISITS
            for i in range(count):
                if not alive:
                    break
                alive = _consuming_from(
                    nfa,
                    sp[unsafe_offset=both[unsafe_offset=cur + i]].out1,
                    mark,
                    stamp,
                    stack,
                    both.unsafe_offset(nxt),
                    more,
                )
            if not alive:
                break
            count = more
            swap(cur, nxt)
        res.length = min(res.length, j)
    res.ok = True


def _nibbles_prob(nibbles: Int) -> Float64:
    """Comptime: the share of the bytes whose low nibble is in the lower 16
    bits of the set `nibbles` and whose high nibble is in the upper ones."""
    var probs = BYTE_PROBS
    var t = 0.0
    for h in range(16):
        if (nibbles >> (16 + h)) & 1 != 0:
            for l in range(16):
                if (nibbles >> l) & 1 != 0:
                    t += probs[16 * h + l]
    return min(t, 1.0)


def _fill_buckets(mut fp: Fingerprint, offs: _Offsets, share: Float64):
    """Comptime: the test that keeps the branches apart, in at most
    FP_BUCKETS groups, where it lets less than half of what `fp` does through.
    Sorted by their nibbles, neighbours are merged while there are too many,
    those first whose merger adds the fewest bytes. `share`: of the positions
    that are looked at."""
    comptime S = FP_BUCKET_OFFSETS
    var B = offs.branches
    var sets = Raw(offs.sets.unsafe_ptr())
    # The offsets, taken greedily: over the branches, the sum of the products
    # of the sets' shares.
    var probs_l = List[Float64](unsafe_uninit_length=B * offs.length)
    var probs = Raw(probs_l.unsafe_ptr())
    var so_far_l = List[Float64](fill=share, length=B)
    var so_far = Raw(so_far_l.unsafe_ptr())
    for b in range(B):
        for j in range(offs.length):
            probs[unsafe_offset=b * offs.length + j] = bits_prob(
                sets[unsafe_offset=b * offs.span + j]
            )
    var n = 0
    var taken = SIMD[DType.int32, 4](-1)
    var density = 1.0
    while n < min(S, offs.length) and density >= FP_ENOUGH:
        var best = -1
        var least = 1e30
        for j in range(offs.length):
            if taken.eq(Int32(j)).reduce_or():
                continue
            var d = 0.0
            for b in range(B):
                d += (
                    so_far[unsafe_offset=b]
                    * probs[unsafe_offset=b * offs.length + j]
                )
            if d < least:
                least = d
                best = j
        # An offset costs every vector a load and a test.
        if n > 0 and least > 0.7 * density:
            break
        taken[n] = Int32(best)
        n += 1
        density = least
        for b in range(B):
            so_far[unsafe_offset=b] = (
                so_far[unsafe_offset=b]
                * probs[unsafe_offset=b * offs.length + best]
            )
    if density >= 0.5 * fp.density:
        return

    # Per group and offset: low nibbles | high nibbles << 16.
    var g_l = List[Int](unsafe_uninit_length=B * S)
    var g = Raw(g_l.unsafe_ptr())
    var keys_l = List[Int](unsafe_uninit_length=B)
    var keys = Raw(keys_l.unsafe_ptr())
    for b in range(B):
        var now = SIMD[DType.int64, 4](0)
        for k in range(n):
            var rows = bitcast[DType.uint16, 16](
                sets[unsafe_offset=b * offs.span + Int(taken[k])]
            )
            var v = 0
            for h in range(16):
                if rows[h] != 0:
                    v |= Int(rows[h]) | (1 << (16 + h))
            now[k] = Int64(v)
        var key = (Int(now[0]) << 31) | (Int(now[1]) >> 1)
        # Insertion sort.
        var i = b
        while i > 0 and keys[unsafe_offset=i - 1] > key:
            keys[unsafe_offset=i] = keys[unsafe_offset=i - 1]
            for k in range(n):
                g[unsafe_offset=i * S + k] = g[unsafe_offset=(i - 1) * S + k]
            i -= 1
        keys[unsafe_offset=i] = key
        for k in range(n):
            g[unsafe_offset=i * S + k] = Int(now[k])

    def of(a: Int, b: Int) {imm g, imm n} -> Float64:
        """The density of groups `a` and `b` as one."""
        var d = 1.0
        for k in range(n):
            d *= _nibbles_prob(
                g[unsafe_offset=a * S + k] | g[unsafe_offset=b * S + k]
            )
        return d

    # Of each group, and of each with the next one.
    var cost_l = List[Float64](unsafe_uninit_length=B)
    var cost = Raw(cost_l.unsafe_ptr())
    var joint_l = List[Float64](unsafe_uninit_length=B)
    var joint = Raw(joint_l.unsafe_ptr())
    for i in range(B):
        cost[unsafe_offset=i] = of(i, i)
        if B > FP_BUCKETS and i + 1 < B:
            joint[unsafe_offset=i] = of(i, i + 1)
    var m = B
    while m > FP_BUCKETS:
        var best = 0
        var least = 1e30
        for i in range(m - 1):
            var d = (
                joint[unsafe_offset=i]
                - cost[unsafe_offset=i]
                - cost[unsafe_offset=i + 1]
            )
            if d < least:
                least = d
                best = i
        cost[unsafe_offset=best] = joint[unsafe_offset=best]
        for k in range(n):
            g[unsafe_offset=best * S + k] = (
                g[unsafe_offset=best * S + k]
                | g[unsafe_offset=(best + 1) * S + k]
            )
        m -= 1
        for i in range(best + 1, m):
            for k in range(n):
                g[unsafe_offset=i * S + k] = g[unsafe_offset=(i + 1) * S + k]
            cost[unsafe_offset=i] = cost[unsafe_offset=i + 1]
            joint[unsafe_offset=i] = joint[unsafe_offset=i + 1]
        for i in range(max(0, best - 1), min(best + 1, m - 1)):
            joint[unsafe_offset=i] = of(i, i + 1)

    density = 0.0
    for i in range(m):
        density += share * cost[unsafe_offset=i]
    if density >= 0.5 * fp.density:
        return
    fp.density = density
    fp.full = density
    fp.more = 0
    fp.buckets = n
    fp.b_off = taken
    for i in range(m):
        for k in range(n):
            var v = g[unsafe_offset=i * S + k]
            for x in range(16):
                fp.b_lo[16 * k + x] |= UInt8((v >> x) & 1) << UInt8(i)
                fp.b_hi[16 * k + x] |= UInt8((v >> (16 + x)) & 1) << UInt8(i)


def _fill_classes(mut fp: Fingerprint, offs: _Offsets, joined: List[ByteBits]):
    """Comptime: the tables from the set of each offset. Equal products share
    one of the eight bits. The tested offsets that no compare knows come first;
    one that finds no room is taken for the least product that holds it, or is
    not tested. The check leaves out what does not fit. The other tested offsets
    have bits for `_fp_short`, if there are any left."""
    var p = Raw(joined.unsafe_ptr())
    var lows = SIMD[DType.int32, 8](0)
    var highs = SIMD[DType.int32, 8](0)
    var used = 0

    def bits_of(
        set: ByteBits, must: Bool
    ) {mut lows, mut highs, mut used} -> UInt8:
        """The bits of a set, or 0."""
        if set.eq(~UInt64(0)).reduce_and():
            return 0
        var words = bitcast[DType.uint16, 16](set)
        for whole in range(2):
            var before = used
            var need = UInt8(0)
            var done = 0  # high nibbles already in a product
            for h in range(16):
                var row = Int(words[h])
                if row == 0 or (done >> h) & 1 != 0:
                    continue
                var his = 0
                if whole == 0:
                    for k in range(h, 16):
                        his |= Int(Int(words[k]) == row) << k
                else:
                    for k in range(h, 16):
                        his |= Int(words[k] != 0) << k
                        row |= Int(words[k])
                done |= his
                var bit = 0
                while bit < used and (
                    Int(lows[bit]) != row or Int(highs[bit]) != his
                ):
                    bit += 1
                if bit == 8:
                    need = 0
                    used = before
                    break
                if bit == used:
                    lows[bit] = Int32(row)
                    highs[bit] = Int32(his)
                    used += 1
                need |= UInt8(1) << UInt8(bit)
            if need != 0 or not must:
                return need
        return 0

    var kept = 0
    var tested = fp.n
    for k in range(fp.n + fp.more):
        var set = p[unsafe_offset=Int(fp.off[k])]
        fp.off[kept] = fp.off[k]
        if not _pick_test(fp, kept, set):
            fp.need[kept] = bits_of(set, True)
            if fp.need[kept] == 0:
                if k < tested:
                    fp.n -= 1
                else:
                    fp.more -= 1
                continue
        fp.only[kept] = Int16(few_bytes(set)[0]) if bits_count(set) == 1 else -1
        kept += 1
    var L = fp.min_len
    if offs.branches <= FP_VERIFY_BRANCHES and L <= FP_VERIFY:
        fp.branches = offs.branches
    for b in range(fp.branches):
        for j in range(min(L, FP_VERIFY)):
            fp.check[b * FP_VERIFY + j] = bits_of(
                p[unsafe_offset=j] if fp.branches
                == 1 else Raw(offs.sets.unsafe_ptr())[
                    unsafe_offset=b * offs.span + j
                ],
                False,
            )
    for j in range(fp.branches * FP_VERIFY, FP_VERIFY_BRANCHES * FP_VERIFY):
        fp.check[j] = fp.check[j & (FP_VERIFY - 1)]
    if L > FP_VERIFY:
        for j in range(FP_VERIFY):
            fp.check[FP_VERIFY_BRANCHES * FP_VERIFY + j] = bits_of(
                p[unsafe_offset=L - FP_VERIFY + j], False
            )
    for k in range(fp.n):
        if fp.need[k] == 0:
            fp.need[k] = bits_of(p[unsafe_offset=Int(fp.off[k])], True)
    for i in range(used):
        var bit = UInt8(1) << UInt8(i)
        for k in range(16):
            if (Int(lows[i]) >> k) & 1 != 0:
                fp.lo[k] |= bit
            if (Int(highs[i]) >> k) & 1 != 0:
                fp.hi[k] |= bit


def _pick_test(mut fp: Fingerprint, k: Int, set: ByteBits) -> Bool:
    """Comptime: the compare that knows the `k`-th tested offset's set, if one
    does: with one bit of the byte set at most, a range, or up to three bytes.
    """
    var n = bits_count(set)
    var low = Int(few_bytes(set)[0])
    for i in range(8, -1, -1):
        var mask = (1 << i) & 0xFF
        # The values as they are behind the mask: all of them have its bit, and
        # both of a pair are in the set.
        var width = (n >> Int(mask != 0)) - 1
        var first = low | mask
        if width < 0 or first + width > 255:
            continue
        var span = bits_between(first, first + width)
        if mask != 0:
            var all_have = True
            for x in range(first, first + width + 1):
                all_have = all_have and x & mask != 0
            if not all_have:
                continue
            span |= bits_between(first - mask, first + width - mask)
        if set.eq(span).reduce_and():
            fp.plain |= 1 << k
            fp.mask[k] = UInt8(mask)
            fp.low[k] = UInt8(first)
            fp.width[k] = UInt8(width)
            return True
    if n == 2 or n == 3:
        fp.few |= 1 << k
        fp.low[k] = few_bytes(set)[0]
        fp.width[k] = few_bytes(set)[1]
        fp.mask[k] = few_bytes(set)[n - 1]
        return True
    return False


def build_fingerprint(
    nfa: NFA, word_start: Bool = False, enabled: Bool = True
) -> Fingerprint:
    """Comptime: the pattern's fingerprint, or an invalid one: when a match
    can be shorter than two bytes, and when no few offsets keep the
    estimated density under FP_WEAK_DENSITY; as a plan of its own it is asked
    under FP_MAX_DENSITY only (`Regex._fp_ok`). `word_start`: every match
    begins at the start of a word (`Regex._use_word_start`'s test)."""
    if not enabled or not HAS_FAST_BYTE_SHUFFLE:
        return Fingerprint()
    return _fingerprint_of(
        _collect_offsets(nfa, nfa.start, ByteBits(0), FP_SPAN_SINGLE),
        word_start,
        2,
        FP_WEAK_DENSITY,
    )


def _fingerprint_of(
    offs: _Offsets, word_start: Bool, min_len: Int, max_density: Float64
) -> Fingerprint:
    """Comptime: the plan for these sets, or an invalid one."""
    var fp = Fingerprint()
    if not offs.ok or offs.length < min_len:
        return fp
    var length = offs.length
    # The branches as one: the union of their sets. (A charset's estimate is
    # wanted at every offset it stands at.)
    var joined_l = List[ByteBits](unsafe_uninit_length=length)
    var joined = Raw(joined_l.unsafe_ptr())
    var prob = SIMD[DType.float64, 128](1.0)
    fp.checked = NOT_IN_WORD if word_start else 1.0
    var last_set = ByteBits(0)
    var last_prob = 0.0
    var script = False
    for j in range(length):
        var v = ByteBits(0)
        for b in range(offs.branches):
            v |= Raw(offs.sets.unsafe_ptr())[unsafe_offset=b * offs.span + j]
        joined[unsafe_offset=j] = v
        script = script or (v[0] | v[1]) == 0
    for j in range(length):
        var v = joined[unsafe_offset=j]
        if v.ne(last_set).reduce_or():
            last_set = v
            last_prob = bits_prob(v, script)
        prob[j] = last_prob
        if j < FP_VERIFY:
            fp.checked *= last_prob
    fp.min_len = length
    fp.word_start = word_start
    fp.off = -1
    # The offsets that say most, as long as each says enough: one costs every
    # vector a load and a test. (Where no word goes on: `_fp_run` looks at the
    # byte before.) Behind them the `more` ones.
    fp.density = NOT_IN_WORD if word_start else 1.0
    fp.full = 1.0
    while fp.n + fp.more < length and fp.more < FP_MORE_OFFSETS:
        var best = 0
        for j in range(1, length):
            if prob[j] < prob[best]:
                best = j
        var p = prob[best]
        if (
            fp.n < FP_MAX_OFFSETS
            and fp.more == 0
            and (fp.n == 0 or (p <= 0.7 and fp.density >= FP_ENOUGH))
        ):
            fp.n += 1
            fp.density *= p
            fp.full = fp.density
        elif fp.more > 0 and p > 0.5:
            break
        else:
            fp.more += 1
            fp.full *= p
        fp.off[fp.n + fp.more - 1] = Int32(best)
        prob[best] = 2.0
    if fp.density > FP_APART and offs.branches > 1:
        _fill_buckets(fp, offs, NOT_IN_WORD if word_start else 1.0)
    if fp.density > max_density:
        return Fingerprint()
    _fill_classes(fp, offs, joined_l)
    fp.valid = True
    return fp


def fingerprint_cost(fp: Fingerprint) -> Float64:
    """Comptime: attempts per byte that a plan with it comes to, or 1 when it
    is no plan."""
    if not fp.valid:
        return 1.0
    if fp.density <= (FP_MAX_BUCKETS if fp.buckets > 0 else FP_MAX_DENSITY):
        return fp.density
    if (
        fp.min_len >= FP_CHECK_LEN
        and fp.density <= FP_CHECK_DENSITY
        and fp.checked <= FP_MAX_CHECKED
    ):
        return FP_CHECK_COST * fp.density + fp.checked
    return 1.0


def alt_fingerprint(
    nfa: NFA, alt: LiteralAlt, enabled: Bool = True
) -> Fingerprint:
    """Comptime: the fingerprint of a pattern that begins with one of the
    literals `alt`, where it finds the candidates for clearly less than
    Teddy: it knows the bytes behind the literals too (`(?:Mon|Tue), \\d`),
    does not look at three offsets where two say enough, and does not verify
    a literal at every `S` of `Huck\\w|Saw\\w`."""
    if not enabled:
        return Fingerprint()
    var fp = build_fingerprint(nfa)
    if not fp.valid or fp.buckets > 0:
        # (Branches tested apart are what Teddy does.)
        return Fingerprint()
    var plan = _alt_rare_plan(alt)
    var teddy = 5.0 * Float64(min(3, alt.min_len)) + 2.0
    if plan.valid:
        if (fp.plain | fp.few) & 1 == 0:
            # Its first test alone costs more than that scan does.
            return Fingerprint()
        teddy = Float64(1 + plan.n)
        for k in range(plan.n):
            var prob = BYTE_PROBS[Int(plan.bytes[k])]
            if plan.bytes[k] >= 0x80:
                # Rare, but not in the text that has the others: one of 64 in
                # the second place of a two-byte character.
                prob = max(prob, 1.0 / 256)
            teddy += FP_FALSE_COST * prob
    # In operations: a load and a compare or two, or two shuffles and what goes
    # with them.
    var mine = FP_FALSE_COST * fp.density
    for k in range(fp.n):
        if (fp.plain >> k) & 1 != 0:
            mine += 2.0
        else:
            mine += 3.5 if (fp.few >> k) & 1 != 0 else 5.0
    var most = (FP_ALT_GAIN_RARE if plan.valid else FP_ALT_GAIN) * teddy
    return fp if mine < most else Fingerprint()


# --- The scan ---------------------------------------------------------------


@always_inline
def fingerprint_find[
    origin: Origin, //, fp: Fingerprint, concede: Bool = False
](input: Span[Byte, origin], start: Int) -> Int:
    """The first position >= `start` where a match may begin, or -1 when
    there is none.

    The offsets are picked by a static guess of what is rare. Where more
    than one candidate in four vectors fails the check, two more offsets
    are tested along with them: `2025-10-31 12:00:59` has every `:` and `-`
    of `\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d`, and no `T` (`_fp_far`). `concede`: `-2 - pos` when
    they still fail as often as that, with everything before `pos` ruled
    out."""
    ref data = global_constant[fp]()
    # Behind this no match has room.
    var stop = len(input) - fp.min_len + 1
    var pos = start
    comptime if fp.word_start:
        if pos == 0:
            # No byte before it to look at.
            if stop > 0 and fingerprint_holds[fp](input, 0):
                return 0
            pos = 1
    if stop - pos < _W:
        return _fp_short(input, pos, stop, Pointer(to=data))
    # One chunk here: the next match is often close.
    var one = Array[_Hits, 1](fill=_Hits(fill=True))
    var at = Pointer(input.unsafe_ptr()).unsafe_offset(pos)
    _fp_test[1, fp, 0](at, one)
    _fp_rest[1, fp](at, False, one)
    var bits = lane_bits(one.unsafe_get(0))
    while bits != 0:
        var c = pos + first_lane_index(bits)
        if fingerprint_holds[fp](input, c):
            return c
        bits = clear_first_lane(bits)
    return _fp_run[fp, concede](input, pos + _W)


@always_inline
def fingerprint_holds[fp: Fingerprint](input: Span[Byte, _], at: Int) -> Bool:
    """The candidate check at `at` alone."""
    ref f = global_constant[fp]()
    return _fp_check[fp.branches](input, at, Pointer(to=f))


@always_inline
def _in_class[
    W: Int, //
](v: SIMD[DType.uint8, W], lo: _NibbleTable, hi: _NibbleTable) -> SIMD[
    DType.uint8, W
]:
    """The products that a lane's byte is in."""
    return nibble_lookup(lo, v & 0x0F) & nibble_lookup(hi, v >> 4)


def _table_of(all: SIMD[DType.uint8, 64], k: Int) -> _NibbleTable:
    """Comptime: the `k`-th table."""
    var out = _NibbleTable(0)
    for i in range(16):
        out[i] = all[16 * k + i]
    return out


comptime _Hits = SIMD[DType.bool, _W]


@always_inline
def _fp_test[
    C: Int, fp: Fingerprint, k: Int
](at: Pointer[UInt8, _], mut hits: Array[_Hits, C]):
    """Leaves in `hits`, a lane per start in the C chunks from `at` on, those
    that the `k`-th tested offset allows. (No offset by itself is worth a look
    where the branches are tested apart: `_fp_rest`.)"""
    comptime guard fp.buckets == 0 or k > 0 else:
        return
    comptime mask = fp.mask[k]
    comptime low = fp.low[k]
    comptime width = fp.width[k]
    comptime need = fp.need[k]
    var p = at.unsafe_offset(Int(fp.off[k]))
    comptime for i in range(C):
        var v = p.unsafe_offset(i * _W).unsafe_load[width=_W]()
        ref h = hits.unsafe_get(i)
        comptime if (fp.few >> k) & 1 != 0:
            h &= (v.eq(low) | v.eq(width)) | v.eq(mask)
        elif (fp.plain >> k) & 1 == 0:
            h &= (_in_class[W=_W](v, fp.lo, fp.hi) & need).ne(0)
        elif width == 0:
            h &= (v | mask).eq(low)
        else:
            h &= ((v | mask) - low).le(width)


@always_inline
def _fp_rest[
    C: Int, fp: Fingerprint
](at: Pointer[UInt8, _], further: Bool, mut hits: Array[_Hits, C]):
    """All tested offsets but the first; `further`: the additional ones too."""
    comptime if fp.buckets > 0:
        comptime for i in range(C):
            var groups = SIMD[DType.uint8, _W](0xFF)
            comptime for k in range(fp.buckets):
                comptime lo = _table_of(fp.b_lo, k)
                comptime hi = _table_of(fp.b_hi, k)
                groups &= _in_class[W=_W](
                    at.unsafe_offset(i * _W + Int(fp.b_off[k])).unsafe_load[
                        width=_W
                    ](),
                    lo,
                    hi,
                )
            hits.unsafe_get(i) &= groups.ne(0)
    else:
        comptime for k in range(1, fp.n):
            _fp_test[C, fp, k](at, hits)
    comptime if fp.more > 0:
        if further:
            comptime for k in range(fp.n, fp.n + fp.more):
                _fp_test[C, fp, k](at, hits)
    comptime if fp.word_start:
        comptime wm = class_masks(~WORD_BITS)
        comptime for i in range(C):
            hits.unsafe_get(i) &= _class_hit[
                W=_W, kind=wm[0], t0=wm[1], t1=wm[2]
            ](at.unsafe_offset(i * _W - 1).unsafe_load[width=_W]())


def fp_lead_in[fp: Fingerprint](input: Span[Byte, _], start: Int) -> Bool:
    """Is there a byte from `start` on that the scan for `fp` stops at, its
    last chunk aside?"""
    var p = Pointer(input.unsafe_ptr())
    for i in range(start, len(input) - _W - Int(fp.off[0]) + 1, _W):
        var one = Array[_Hits, 1](fill=_Hits(fill=True))
        _fp_test[1, fp, 0](p.unsafe_offset(i), one)
        if one.unsafe_get(0).reduce_or():
            return True
    return False


@always_inline
def _any_hit(hits: Array[_Hits, 4]) -> Bool:
    return (
        (hits.unsafe_get(0) | hits.unsafe_get(1))
        | (hits.unsafe_get(2) | hits.unsafe_get(3))
    ).reduce_or()


@no_inline
def _fp_run[
    f: Fingerprint, concede: Bool
](input: Span[Byte, _], start: Int) -> Int:
    """`fingerprint_find` behind a chunk of starts that hold no candidate."""
    ref data = global_constant[f]()
    var fp = Pointer(to=data)
    var p = Pointer(input.unsafe_ptr())
    var stop = len(input) - f.min_len + 1
    var pos = start
    var further = False
    var failed = 0
    var begin = pos

    @always_inline
    def first_of(hits: _Hits, at: Int) {imm input, imm fp, mut failed} -> Int:
        """The first start of a chunk that passes the check, or -1."""
        var bits = lane_bits(hits)
        while bits != 0:
            var c = at + first_lane_index(bits)
            if _fp_check[f.branches](input, c, fp):
                return c
            failed += 1
            bits = clear_first_lane(bits)
        return -1

    if stop - pos >= 8 * _W:
        # A long scan reads whole cache lines. (The bytes it goes back over
        # hold no candidate.)
        pos -= Int(p.unsafe_offset(pos + Int(f.off[0]))) & (_W - 1)
    var unasked = 0
    while pos + 4 * _W <= stop:
        var at = p.unsafe_offset(pos)
        var four = Array[_Hits, 4](fill=_Hits(fill=True))
        _fp_test[4, f, 0](at, four)
        # The rarest offset alone, and the others only in a block that has it.
        # Where one has, the next ones are not asked: a set like `[bf]` is in
        # every block of prose and in none of some logs. (Asking for one byte
        # is free: its compare is the first of the test.)
        if unasked > 0:
            unasked -= 1
        elif not _any_hit(four):
            pos += 4 * _W
            continue
        elif f.plain & 1 == 0:
            unasked = FP_LEAD_REST
        _fp_rest[4, f](at, further, four)
        if not _any_hit(four):
            pos += 4 * _W
            continue
        comptime for i in range(4):
            var c = first_of(four.unsafe_get(i), pos + i * _W)
            if c >= 0:
                return c
        pos += 4 * _W
        if failed < FP_PROBATION:
            continue
        if not further and f.more > 0:
            if failed * 4 * _W > pos - begin:
                pos = _fp_far(input, pos, fp)
                if pos < 0:
                    return -1
                further = True
                failed = 0
                begin = pos
        elif concede and failed >= FP_CONCEDE_AFTER:
            if failed * FP_CONCEDE > pos - begin:
                return -2 - pos
    var one = Array[_Hits, 1](fill=_Hits(fill=True))
    while pos < stop:
        one.unsafe_get(0) = _Hits(fill=True)
        if pos + _W > stop:
            # The tail as one chunk overlapping the last, its starts before
            # `pos` left out.
            one.unsafe_get(0) = iota[DType.uint8, _W]().ge(
                UInt8(pos - (stop - _W))
            )
            pos = stop - _W
        _fp_test[1, f, 0](p.unsafe_offset(pos), one)
        _fp_rest[1, f](p.unsafe_offset(pos), further, one)
        var c = first_of(one.unsafe_get(0), pos)
        if c >= 0:
            return c
        pos += _W
    return -1


@always_inline
def _fp_lacks[
    V: Int, ways: Int
](p: Pointer[UInt8, _], block: Int, fp: Pointer[Fingerprint, _]) -> Bool:
    """Does each of `ways` blocks of `Fingerprint.check` from `block` on ask
    for a product that the byte in its place, of the V at `p`, is not in?"""
    var has = _in_class[W=V](p.unsafe_load[width=V](), fp[].lo, fp[].hi)
    var needs = (
        Pointer(to=fp[].check)
        .unsafe_bitcast[UInt8]()
        .unsafe_offset(block * FP_VERIFY)
    )
    var all = True
    comptime for b in range(ways):
        var need = needs.unsafe_offset(b * FP_VERIFY).unsafe_load[width=V]()
        all &= ((has & need).eq(0) & need.ne(0)).reduce_or()
    return all


@always_inline
def _fp_check[
    ways: Int = FP_VERIFY_BRANCHES
](input: Span[Byte, _], at: Int, fp: Pointer[Fingerprint, _]) -> Bool:
    """The candidate check, over the first offsets of a match. Close to the
    input's end it is left to the engine. `ways`: the branches, if their number
    is known; the blocks behind the last one are copies."""
    ref f = fp[]
    if f.word_start and at > 0 and is_word_byte(input.unsafe_get(at - 1)):
        return False
    var p = Pointer(input.unsafe_ptr()).unsafe_offset(at)
    if at + max(FP_VERIFY, f.min_len) > len(input):
        return _fp_check_end(input, at, fp)
    if _fp_lacks[FP_VERIFY, ways](p, 0, fp):
        return False
    return f.min_len <= FP_VERIFY or not _fp_lacks[FP_VERIFY, 1](
        p.unsafe_offset(f.min_len - FP_VERIFY), FP_VERIFY_BRANCHES, fp
    )


@no_inline
def _fp_check_end(
    input: Span[Byte, _], at: Int, fp: Pointer[Fingerprint, _]
) -> Bool:
    """`_fp_check` with less than a block left."""
    ref f = fp[]
    if f.min_len <= 16 and at + 16 <= len(input):
        return not _fp_lacks[16, FP_VERIFY_BRANCHES](
            Pointer(input.unsafe_ptr()).unsafe_offset(at), 0, fp
        )
    return at + f.min_len <= len(input)


@no_inline
def _fp_short(
    input: Span[Byte, _], start: Int, stop: Int, fp: Pointer[Fingerprint, _]
) -> Int:
    """`_fp_run` over less than a chunk of starts."""
    ref f = fp[]
    var p = Pointer(input.unsafe_ptr())
    var left = stop - start
    if left <= 0:
        return -1
    var bits = UInt64.max
    comptime if SHORT_PAIR:
        if left >= SHORT_MIN:
            var half = 0
            for k in range(f.n):
                var x = load_short(p.unsafe_offset(start + Int(f.off[k])), left)
                half = x[1]
                if f.need[k] != 0:
                    bits &= lane_bits(
                        (_in_class[W=_W](x[0], f.lo, f.hi) & f.need[k]).ne(0)
                    )
            bits = short_bits(bits, left, half)
            while bits != 0:
                var c = start + first_lane_index(bits)
                if _fp_check(input, c, fp):
                    return c
                bits = clear_first_lane(bits)
            return -1
    for c in range(start, stop):
        var passes = True
        for k in range(f.n):
            var b = Int(p[unsafe_offset=c + Int(f.off[k])])
            var has = (
                Pointer(to=f.lo).unsafe_bitcast[UInt8]()[unsafe_offset=b & 15]
                & Pointer(to=f.hi).unsafe_bitcast[UInt8]()[unsafe_offset=b >> 4]
            )
            passes = passes and (f.need[k] == 0 or has & f.need[k] != 0)
        if passes and _fp_check(input, c, fp):
            return c
    return -1


@no_inline
def _fp_far(input: Span[Byte, _], pos: Int, fp: Pointer[Fingerprint, _]) -> Int:
    """The first start >= `pos` that every tested offset with a single byte
    leaves open, one after the other, or -1. The text decides which of them is
    rare; each is looked for near by, and the one that is not there in the
    rest of the input."""
    ref f = fp[]
    var n = len(input)
    var near = min(n, pos + FP_FAR)
    var best = pos
    for k in range(f.n + f.more):
        if f.only[k] < 0:
            continue
        var c = UInt8(f.only[k])
        var off = Int(f.off[k])
        if best + off < near:
            var at = simd_find_byte(span_cut(input, 0, near), c, best + off)
            if at < 0:
                at = simd_find_byte(input, c, near)
                if at < 0:
                    return -1
            best = max(best, at - off)
        elif best + off >= n:
            return -1
    return best
