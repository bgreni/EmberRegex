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

Two encodings of the test:

- `exact`: one set per chosen offset, each tested exactly by the cheapest
  compare that decides it (`_set_hit`), the results AND-ed.
- buckets, when the branches of a leading alternation are far apart
  (`select|insert|...`, whose first letters say little on their own): up
  to eight groups of branches, one bit each, and per offset two nibble
  tables that hold the groups' sets (Teddy's masks, over classes instead
  of literal bytes). A lane whose bits survive the AND over the offsets
  is a candidate.

What passes is then checked against the sets of ALL of the first
offsets, up to 32, in one compare (`_fp_verify`): text made of near
misses (`2025-10-31 12:00` for a pattern with a `T`) stays in the scan.
A candidate is a position where the pattern may match; the engine that
asked decides.
"""

from std.bit import pop_count
from std.math import exp, iota
from std.memory import bitcast
from std.sys import simd_width_of

from .raw import Raw
from .constants import is_word_byte
from .nfa import NFA, NFAStateKind
from .optimize import LiteralAlt, PROBE_RANKS
from .simd_kernels import (
    AccelKind,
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
    simd_find_byte,
    any_zero_lane,
    clear_first_lane,
    first_lane_index,
    lane_bits,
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
comptime FP_MAX_BUCKETS = 0.02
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
# Offsets an `exact` scan adds when its candidates keep failing the check.
comptime FP_MORE_OFFSETS = 2
comptime _FP_CELLS = FP_MAX_OFFSETS + FP_MORE_OFFSETS
comptime FP_BUCKETS = 8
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
# had it. (For one byte the question is free: its compares are the first ones
# of the whole test.)
comptime FP_LEAD_REST = 7
# How far ahead `_fp_far` looks for a byte before it takes it to be rare.
comptime FP_FAR = 1024
# Offsets one block of the candidate check covers.
comptime FP_VERIFY = 32
# Branches of a leading alternation it asks one by one, over that block: text
# made of the branches' bytes (`agg[act]taaa|ttta[agt]cct` in a genome) passes
# the sets of all of them together.
comptime FP_VERIFY_BRANCHES = 4
# Vector widths below the native one (halves of it, down to 16 lanes) for an
# input without a native chunk of starts (`_fp_find_narrow`). On a target of 16
# lanes there are none.
comptime NARROW_STEPS = 2 if simd_width_of[DType.uint8]() == 64 else (
    1 if simd_width_of[DType.uint8]() == 32 else 0
)
# Failed candidates before the scan asks whether they come too often.
comptime FP_PROBATION = 8
# ...and with nothing left to add, before it asks whether it is a scan at
# all: more than one of FP_CONCEDE bytes is not.
comptime FP_CONCEDE_AFTER = 64
comptime FP_CONCEDE = 4

# A set of bytes.


def _byte_probs() -> SIMD[DType.float64, 256]:
    """Comptime: the share of each byte in text, from PROBE_RANKS by the
    estimate Teddy's rare-byte plan uses, exp((rank - 255) / 25), over its
    sum for the bytes of ASCII text."""
    comptime V = SIMD[DType.float64, 256]
    return exp((PROBE_RANKS.cast[DType.float64]() - V(255.0)) / V(25.0)) / V(
        7.5
    )


comptime BYTE_PROBS = _byte_probs()
# What all bytes from 0x80 up come to in text that is mostly ASCII.
comptime FP_HIGH_SHARE = 0.01


def bits_prob(set: ByteBits) -> Float64:
    """Comptime: the estimated share of the set's bytes in text. The ranks
    of the bytes from 0x80 up are those of a text in the script that has
    them. A set of such bytes alone is looked for in such texts; one that
    has ASCII bytes too (`[^a-z]`, `[x\\xE0-\\xFF]`) is taken to meet ASCII."""
    var probs = BYTE_PROBS
    var t = 0.0
    var ascii = (set[0] | set[1]) != 0
    for j in range(2 if ascii else 4):
        var w = set[j]
        var b = 64 * j
        while w != 0:
            if w & 1 != 0:
                t += probs[b]
            w >>= 1
            b += 1
    if ascii:
        t += (
            Float64(Int(pop_count(set[2]) + pop_count(set[3])))
            * FP_HIGH_SHARE
            / 128.0
        )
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
    """And how many of them pass the check of an `exact` one."""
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
    var exact: Bool
    var sets: SIMD[DType.uint64, 32]
    """`exact`: the byte set of each of these offsets."""
    var lo: SIMD[DType.uint8, 16 * FP_MAX_OFFSETS]
    """Buckets: per tested offset, the buckets by low nibble..."""
    var hi: SIMD[DType.uint8, 16 * FP_MAX_OFFSETS]
    """...and by high nibble."""
    var v_lo: _NibbleTable
    """The candidate check: `v_lo[low] & v_hi[high]` is the byte's
    membership in up to eight sets, of which the byte at offset j must be
    in one that `v_need[j]` names; `v_free[j]` where it need not."""
    var v_hi: _NibbleTable
    var v_need: SIMD[DType.uint8, 2 * FP_VERIFY]
    """One block for the first offsets, one for the last (`tail_block`)."""
    var v_free: SIMD[DType.uint8, 2 * FP_VERIFY]
    var branches: Int
    """0, or how many branches `v_each` has a block of `v_need` for, with 0
    where the byte need not be in a set; the other two are not used then."""
    var v_each: SIMD[DType.uint8, FP_VERIFY_BRANCHES * FP_VERIFY]
    var word_start: Bool
    """A match also begins where a word does: the caller's analysis."""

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
            exact=False,
            sets=0,
            lo=0,
            hi=0,
            v_lo=0,
            v_hi=0,
            v_need=0,
            v_free=0xFF,
            branches=0,
            v_each=0,
            word_start=False,
        )

    def last(self, count: Int) -> Int:
        """The largest of the first `count` tested offsets."""
        var m = 0
        for k in range(count):
            m = max(m, Int(self.off[k]))
        return m

    def tail_block(self) -> Int:
        """Where the check's second block begins, or -1 without one: it
        ends with the offsets."""
        return -1 if self.min_len <= FP_VERIFY else self.min_len - FP_VERIFY


def _state_set(nfa: NFA, s: Int) -> ByteBits:
    """Comptime: the bytes a consuming state accepts."""
    var sp = Raw(nfa.states.unsafe_ptr())
    ref st = sp[unsafe_offset=s]
    match st.kind:
        case .char:
            var c = Int(st.char_value)
            var v = ByteBits(0)
            if c < 256:
                v[c >> 6] = UInt64(1) << UInt64(c & 63)
            return v
        case .charset:
            ref cs = Raw(nfa.charsets.unsafe_ptr())[
                unsafe_offset=st.charset_index
            ]
            var v = bitcast[DType.uint64, 4](cs.bitmap)
            return ~v if cs.negated else v
        case .any:
            var v = ByteBits(~UInt64(0))
            v[0] = ~(UInt64(1) << 10)
            return v
        case _:
            return ByteBits(0)


struct _Offsets(Movable):
    """The byte sets per branch and offset, and the scratch of the walk
    that fills them."""

    var ok: Bool
    var branches: Int
    var length: Int
    """Offsets every branch has a set for."""
    var span: Int
    var sets: List[ByteBits]  # [branch * span + offset]
    var probs: List[Float64]

    def __init__(out self):
        self.ok = False
        self.branches = 0
        self.length = 0
        self.span = 0
        self.sets = List[ByteBits]()
        self.probs = List[Float64]()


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
    if n == 0:
        return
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
    res.probs = List[Float64](unsafe_uninit_length=res.branches * res.span + 1)
    var sets = Raw(res.sets.unsafe_ptr())
    var probs = Raw(res.probs.unsafe_ptr())
    # A charset's estimate is wanted at every offset it stands at.
    var last_set = ByteBits(0)
    var last_prob = 0.0
    var ahead_prob = bits_prob(before) if ahead else 0.0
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
            probs[unsafe_offset=b * res.span] = ahead_prob
            j = 1
        while j < res.length:
            var v = ByteBits(0)
            for i in range(count):
                v |= _state_set(nfa, both[unsafe_offset=cur + i])
            if v.ne(last_set).reduce_or():
                last_set = v
                last_prob = bits_prob(v)
            sets[unsafe_offset=b * res.span + j] = v
            probs[unsafe_offset=b * res.span + j] = last_prob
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


def _pick_offsets(
    probs: List[Float64],
    branches: Int,
    span: Int,
    length: Int,
    cap: Int,
    share: Float64,
) -> Tuple[Int, SIMD[DType.int32, 8], Float64]:
    """Comptime: up to `cap` offsets that together let the
    fewest positions through, taken greedily, and their estimated density:
    over the branches, the sum of the products of the sets' shares, times
    the `share` of the positions that are looked at."""
    var p = Raw(probs.unsafe_ptr())
    var so_far_l = List[Float64](fill=share, length=branches)
    var so_far = Raw(so_far_l.unsafe_ptr())
    var taken = SIMD[DType.int32, 8](-1)
    var n = 0
    var density = 1.0
    while n < min(cap, length):
        var best = -1
        var best_d = 1e30
        for j in range(length):
            if taken.eq(Int32(j)).reduce_or():
                continue
            var d = 0.0
            for b in range(branches):
                d += so_far[unsafe_offset=b] * p[unsafe_offset=b * span + j]
            if d < best_d:
                best_d = d
                best = j
        # An offset costs every vector a load and a test.
        if n > 0 and best_d > 0.7 * density:
            break
        taken[n] = Int32(best)
        n += 1
        density = best_d
        for b in range(branches):
            so_far[unsafe_offset=b] = (
                so_far[unsafe_offset=b] * p[unsafe_offset=b * span + best]
            )
        if density < FP_ENOUGH:
            break
    return (n, taken, density)


def _nibbles_prob(lo: Int, hi: Int) -> Float64:
    """Comptime: the share of the bytes whose low nibble is in the bit set
    `lo` and whose high nibble is in `hi`: what a bucket lets through."""
    var probs = BYTE_PROBS
    var t = 0.0
    var h = hi
    var row = 0
    while h != 0:
        if h & 1 != 0:
            var l = lo
            var b = row
            while l != 0:
                if l & 1 != 0:
                    t += probs[b]
                l >>= 1
                b += 1
        h >>= 1
        row += 16
    return min(t, 1.0)


def _nibble_sets(set: ByteBits) -> Tuple[Int, Int]:
    """Comptime: the low and the high nibbles that occur in `set`."""
    var lo = 0
    var hi = 0
    for j in range(4):
        var w = set[j]
        if w == 0:
            continue
        for k in range(4):
            var row = Int((w >> UInt64(16 * k)) & 0xFFFF)
            if row != 0:
                lo |= row
                hi |= 1 << (4 * j + k)
    return (lo, hi)


def _fill_buckets(mut fp: Fingerprint, offs: _Offsets):
    """Comptime: the branches in at most FP_BUCKETS groups. Sorted by the
    nibbles at the tested offsets, neighbours are merged while there are
    too many, those first whose merger lets the fewest bytes through."""
    var B = offs.branches
    var sets = Raw(offs.sets.unsafe_ptr())
    # Per group and tested offset: low nibbles | high nibbles << 16.
    var g_l = List[Int](unsafe_uninit_length=B * FP_MAX_OFFSETS + 1)
    var g = Raw(g_l.unsafe_ptr())
    var order_l = List[Int](unsafe_uninit_length=B + 1)
    var order = Raw(order_l.unsafe_ptr())
    var raw_l = List[Int](unsafe_uninit_length=B * FP_MAX_OFFSETS + 1)
    var raw = Raw(raw_l.unsafe_ptr())
    var key_l = List[Int](unsafe_uninit_length=B + 1)
    var key = Raw(key_l.unsafe_ptr())
    for b in range(B):
        var k = 0
        for j in range(fp.n):
            var s = _nibble_sets(
                sets[unsafe_offset=b * offs.span + Int(fp.off[j])]
            )
            raw[unsafe_offset=b * FP_MAX_OFFSETS + j] = s[0] | (s[1] << 16)
            if j < 2:
                k = (k << 31) | (s[1] << 15) | (s[0] >> 1)
        key[unsafe_offset=b] = k
        # Insertion sort.
        var i = b
        while i > 0 and key[unsafe_offset=order[unsafe_offset=i - 1]] > k:
            order[unsafe_offset=i] = order[unsafe_offset=i - 1]
            i -= 1
        order[unsafe_offset=i] = b
    for i in range(B):
        for j in range(fp.n):
            g[unsafe_offset=i * FP_MAX_OFFSETS + j] = raw[
                unsafe_offset=order[unsafe_offset=i] * FP_MAX_OFFSETS + j
            ]

    var cost_l = List[Float64](unsafe_uninit_length=B + 1)
    var cost = Raw(cost_l.unsafe_ptr())
    var joint_l = List[Float64](unsafe_uninit_length=B + 1)
    var joint = Raw(joint_l.unsafe_ptr())

    def of(a: Int, b: Int) {imm g, imm fp} -> Float64:
        """The density of groups `a` and `b` as one."""
        var d = 1.0
        for j in range(fp.n):
            var m = (
                g[unsafe_offset=a * FP_MAX_OFFSETS + j]
                | g[unsafe_offset=b * FP_MAX_OFFSETS + j]
            )
            d *= _nibbles_prob(m & 0xFFFF, m >> 16)
        return d

    for i in range(B):
        cost[unsafe_offset=i] = of(i, i)
    for i in range(B - 1):
        joint[unsafe_offset=i] = of(i, i + 1)
    var m = B
    while m > FP_BUCKETS:
        var best = 0
        var best_d = 1e30
        for i in range(m - 1):
            var d = (
                joint[unsafe_offset=i]
                - cost[unsafe_offset=i]
                - cost[unsafe_offset=i + 1]
            )
            if d < best_d:
                best_d = d
                best = i
        for j in range(fp.n):
            g[unsafe_offset=best * FP_MAX_OFFSETS + j] = (
                g[unsafe_offset=best * FP_MAX_OFFSETS + j]
                | g[unsafe_offset=(best + 1) * FP_MAX_OFFSETS + j]
            )
        cost[unsafe_offset=best] = joint[unsafe_offset=best]
        m -= 1
        for i in range(best + 1, m):
            for j in range(fp.n):
                g[unsafe_offset=i * FP_MAX_OFFSETS + j] = g[
                    unsafe_offset=(i + 1) * FP_MAX_OFFSETS + j
                ]
            cost[unsafe_offset=i] = cost[unsafe_offset=i + 1]
            joint[unsafe_offset=i] = joint[unsafe_offset=i + 1]
        if best > 0:
            joint[unsafe_offset=best - 1] = of(best - 1, best)
        if best < m - 1:
            joint[unsafe_offset=best] = of(best, best + 1)

    fp.density = 0.0
    for i in range(m):
        fp.density += cost[unsafe_offset=i]
        var bit = UInt8(1) << UInt8(i)
        for j in range(fp.n):
            var v = g[unsafe_offset=i * FP_MAX_OFFSETS + j]
            for k in range(16):
                if (v >> k) & 1 != 0:
                    fp.lo[16 * j + k] |= bit
                if (v >> (16 + k)) & 1 != 0:
                    fp.hi[16 * j + k] |= bit


def _fill_verify(
    mut fp: Fingerprint, offs: _Offsets, joined: List[ByteBits], each: Bool
):
    """Comptime: the tables of the candidate check from the set of each
    offset, or of each branch and offset. A set is split into products of low
    and high nibbles (`\\w` is four of them, a digit one); equal products share
    one of the eight bits, and an offset that finds none left is not
    checked. With one of those the branches are not asked apart (`each`)."""
    var p = Raw(joined.unsafe_ptr())
    if each:
        fp.branches = offs.branches
    var lows = SIMD[DType.int32, 8](0)
    var highs = SIMD[DType.int32, 8](0)
    var used = 0
    var tail = fp.tail_block()
    var cells = 2 * FP_VERIFY if tail >= 0 else fp.min_len
    for at in range(cells * offs.branches if each else cells):
        var set: ByteBits
        if each:
            set = Raw(offs.sets.unsafe_ptr())[
                unsafe_offset=at // cells * offs.span + at % cells
            ]
        else:
            set = p[
                unsafe_offset=at if at < FP_VERIFY else tail + at - FP_VERIFY
            ]
        if not set.ne(~UInt64(0)).reduce_or():
            continue
        var before = used
        var need = UInt8(0)
        var done = 0  # high nibbles already in a product
        var fits = True
        for h in range(16):
            var row = Int((set[h >> 2] >> UInt64(16 * (h & 3))) & 0xFFFF)
            if row == 0 or (done >> h) & 1 != 0:
                continue
            var his = 0
            for k in range(h, 16):
                if Int((set[k >> 2] >> UInt64(16 * (k & 3))) & 0xFFFF) == row:
                    his |= 1 << k
            done |= his
            var bit = -1
            for i in range(used):
                if Int(lows[i]) == row and Int(highs[i]) == his:
                    bit = i
            if bit < 0:
                if used == 8:
                    fits = False
                    break
                bit = used
                lows[bit] = Int32(row)
                highs[bit] = Int32(his)
                used += 1
            need |= UInt8(1) << UInt8(bit)
        if not fits:
            if each:
                fp.branches = 0
                fp.v_each = 0
                _fill_verify(fp, offs, joined, False)
                return
            used = before
            continue
        if each:
            fp.v_each[at // cells * FP_VERIFY + at % cells] = need
            continue
        fp.v_need[at] = need
        fp.v_free[at] = 0
    for i in range(used):
        var bit = UInt8(1) << UInt8(i)
        for k in range(16):
            if (Int(lows[i]) >> k) & 1 != 0:
                fp.v_lo[k] |= bit
            if (Int(highs[i]) >> k) & 1 != 0:
                fp.v_hi[k] |= bit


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
    # The branches as one: the union of their sets.
    var joined = List[ByteBits](unsafe_uninit_length=length)
    var joined_p = List[Float64](unsafe_uninit_length=length)
    if offs.branches == 1:
        for j in range(length):
            Raw(joined.unsafe_ptr())[unsafe_offset=j] = Raw(
                offs.sets.unsafe_ptr()
            )[unsafe_offset=j]
            Raw(joined_p.unsafe_ptr())[unsafe_offset=j] = Raw(
                offs.probs.unsafe_ptr()
            )[unsafe_offset=j]
    else:
        for j in range(length):
            var v = ByteBits(0)
            for b in range(offs.branches):
                v |= Raw(offs.sets.unsafe_ptr())[
                    unsafe_offset=b * offs.span + j
                ]
            Raw(joined.unsafe_ptr())[unsafe_offset=j] = v
            Raw(joined_p.unsafe_ptr())[unsafe_offset=j] = bits_prob(v)
    # Where no word goes on: `_fp_rest` looks at the byte before.
    var share = NOT_IN_WORD if word_start else 1.0
    var as_one = _pick_offsets(
        joined_p, 1, length, length, FP_MAX_OFFSETS, share
    )
    fp.min_len = length
    fp.word_start = word_start
    fp.exact = True
    fp.n = as_one[0]
    fp.off = as_one[1]
    fp.density = as_one[2]
    if offs.branches > 1 and as_one[2] > FP_ENOUGH:
        var apart = _pick_offsets(
            offs.probs, offs.branches, offs.span, length, 3, share
        )
        if apart[2] < 0.5 * as_one[2]:
            var many = fp.copy()
            many.exact = False
            many.n = apart[0]
            many.off = apart[1]
            _fill_buckets(many, offs)
            many.density *= share
            if many.density < 0.5 * fp.density:
                fp = many
    if fp.density > max_density:
        return Fingerprint()
    fp.full = fp.density
    fp.checked = share
    for j in range(min(length, FP_VERIFY)):
        fp.checked *= Raw(joined_p.unsafe_ptr())[unsafe_offset=j]
    if fp.exact:
        # The next most telling offsets.
        while fp.more < FP_MORE_OFFSETS and fp.n + fp.more < length:
            var best = -1
            for j in range(length):
                if fp.off.eq(Int32(j)).reduce_or():
                    continue
                if (
                    best < 0
                    or Raw(joined_p.unsafe_ptr())[unsafe_offset=j]
                    < Raw(joined_p.unsafe_ptr())[unsafe_offset=best]
                ):
                    best = j
            if (
                fp.more > 0
                and Raw(joined_p.unsafe_ptr())[unsafe_offset=best] > 0.5
            ):
                break
            fp.full *= Raw(joined_p.unsafe_ptr())[unsafe_offset=best]
            fp.off[fp.n + fp.more] = Int32(best)
            fp.more += 1
        for k in range(fp.n + fp.more):
            var v = Raw(joined.unsafe_ptr())[unsafe_offset=Int(fp.off[k])]
            for i in range(4):
                fp.sets[4 * k + i] = v[i]
    _fill_verify(
        fp,
        offs,
        joined,
        offs.branches > 1
        and offs.branches <= FP_VERIFY_BRANCHES
        and length <= FP_VERIFY,
    )
    fp.valid = True
    return fp


def fingerprint_cost(fp: Fingerprint) -> Float64:
    """Comptime: attempts per byte that a plan with it comes to, or 1 when it
    is no plan."""
    if not fp.valid:
        return 1.0
    if fp.density <= (FP_MAX_DENSITY if fp.exact else FP_MAX_BUCKETS):
        return fp.density
    if (
        fp.exact
        and fp.min_len >= FP_CHECK_LEN
        and fp.density <= FP_CHECK_DENSITY
        and fp.checked <= FP_MAX_CHECKED
    ):
        return FP_CHECK_COST * fp.density + fp.checked
    return 1.0


def _test_cost(set: ByteBits) -> Float64:
    """Comptime: what the test of one offset costs a vector, in operations:
    the load, and the compares, or the two shuffles and what goes with
    them."""
    var p = _set_plan(set)
    if p.test == _SetTest.shuffle:
        return 5.0
    return Float64(1 + p.n)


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
    if not fp.valid or not fp.exact:
        return Fingerprint()
    var plan = _alt_rare_plan(alt)
    var teddy = 5.0 * Float64(min(3, alt.min_len)) + 2.0
    if plan.valid:
        if _test_cost(_slice4(fp.sets, 0)) > 3.0:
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
    var mine = FP_FALSE_COST * fp.density
    for k in range(fp.n):
        mine += _test_cost(_slice4(fp.sets, k))
    var most = (FP_ALT_GAIN_RARE if plan.valid else FP_ALT_GAIN) * teddy
    return fp if mine < most else Fingerprint()


# --- The scan ---------------------------------------------------------------


enum _SetTest:
    """The compare that decides membership in a byte set."""

    case bytes
    """Equality with one to three bytes."""
    case folded
    """Equality with a letter, bit 0x20 set in the input."""
    case range
    """One contiguous run of values."""
    case folded_range
    """A run of letters in both cases."""
    case shuffle
    """Nibble tables."""


@fieldwise_init
struct _SetPlan(Copyable, Movable, TrivialRegisterPassable):
    var test: _SetTest
    var n: Int
    var b: SIMD[DType.uint8, 4]
    """The bytes; for a range its first value and its length - 1."""


def _set_plan(set: ByteBits) -> _SetPlan:
    """Comptime: the cheapest test for `set`."""
    var n = bits_count(set)
    var few = few_bytes(set)
    var first = Int(few[0])
    var b = SIMD[DType.uint8, 4](0)
    if n == 0:
        return _SetPlan(_SetTest.shuffle, 0, b)
    if n == 2 and few[1] - few[0] == 32 and first >= 65 and few[1] <= 122:
        b[0] = few[1]
        return _SetPlan(_SetTest.folded, 1, b)
    if n > 1 and bits_are_span(set, n):
        b[0] = few[0]
        b[1] = UInt8(n - 1)
        return _SetPlan(_SetTest.range, 1, b)
    if n <= 3:
        return _SetPlan(_SetTest.bytes, n, few)
    # The same letters in both cases.
    var last = first + n // 2 - 1
    if (
        n & 1 == 0
        and first >= 65
        and last <= 90
        and set.eq(
            bits_between(first, last) | bits_between(first + 32, last + 32)
        ).reduce_and()
    ):
        b[0] = few[0] + 32
        b[1] = UInt8(n // 2 - 1)
        return _SetPlan(_SetTest.folded_range, 1, b)
    return _SetPlan(_SetTest.shuffle, n, b)


@always_inline
def _set_hit[
    W: Int, //, set: ByteBits
](v: SIMD[DType.uint8, W]) -> SIMD[DType.bool, W]:
    """The lanes of `v` in `set`."""
    comptime p = _set_plan(set)
    comptime V = SIMD[DType.uint8, W]
    comptime match p.test:
        case .bytes:
            var m = v.eq(V(p.b[0]))
            comptime for k in range(1, p.n):
                m = m | v.eq(V(p.b[k]))
            return m
        case .folded:
            return (v | 0x20).eq(V(p.b[0]))
        case .range:
            return (v - V(p.b[0])).le(V(p.b[1]))
        case .folded_range:
            return ((v | 0x20) - V(p.b[0])).le(V(p.b[1]))
        case .shuffle:
            comptime km = class_masks(set)
            return _class_hit[kind=km[0], t0=km[1], t1=km[2]](v)


@always_inline
def _set_rank[
    W: Int, //, set: ByteBits
](v: SIMD[DType.uint8, W]) -> SIMD[DType.uint8, W]:
    """For every plan but `shuffle`: a number per lane that is at most
    `_set_bound` in the lanes of `set` and larger elsewhere, so that the
    least of several vectors answers for all of them with one compare."""
    comptime p = _set_plan(set)
    comptime V = SIMD[DType.uint8, W]
    comptime match p.test:
        case .bytes:
            var m = v ^ V(p.b[0])
            comptime for k in range(1, p.n):
                m = min(m, v ^ V(p.b[k]))
            return m
        case .folded:
            return (v | 0x20) ^ V(p.b[0])
        case .range:
            return v - V(p.b[0])
        case .folded_range:
            return (v | 0x20) - V(p.b[0])
        case .shuffle:
            return V(0)


def _set_bound(set: ByteBits) -> UInt8:
    var p = _set_plan(set)
    if p.test == _SetTest.range or p.test == _SetTest.folded_range:
        return p.b[1]
    return 0


def _slice4(sets: SIMD[DType.uint64, 32], k: Int) -> ByteBits:
    return ByteBits(
        sets[4 * k], sets[4 * k + 1], sets[4 * k + 2], sets[4 * k + 3]
    )


def _nibbles_at(
    t: SIMD[DType.uint8, 16 * FP_MAX_OFFSETS], k: Int
) -> _NibbleTable:
    var out = _NibbleTable(0)
    for i in range(16):
        out[i] = t[16 * k + i]
    return out


@always_inline
def _fp_hits[
    origin: Origin, //, W: Int, fp: Fingerprint, count: Int
](input: Span[Byte, origin], at: Int) -> SIMD[DType.bool, W]:
    """Which of the W starts from `at` on pass the first `count` tested
    offsets."""
    return _fp_rest[fp=fp, count=count](
        input, at, _fp_lead[W=W, fp=fp](input, at)
    )


@always_inline
def _fp_lead[
    origin: Origin, //, W: Int, fp: Fingerprint
](input: Span[Byte, origin], at: Int) -> SIMD[DType.bool, W]:
    """Which of the W starts from `at` on pass the first tested offset, the
    rarest."""
    comptime o0 = Int(fp.off[0])
    var v = (
        Pointer(input.unsafe_ptr())
        .unsafe_offset(at + o0)
        .unsafe_load[width=W]()
    )
    comptime if fp.exact:
        comptime s0 = _slice4(fp.sets, 0)
        return _set_hit[set=s0](v)
    else:
        comptime l0 = _nibbles_at(fp.lo, 0)
        comptime h0 = _nibbles_at(fp.hi, 0)
        return (nibble_lookup(l0, v & 0x0F) & nibble_lookup(h0, v >> 4)).ne(0)


@always_inline
def _fp_lead_any[
    origin: Origin, //, W: Int, fp: Fingerprint
](input: Span[Byte, origin], at: Int) -> Bool:
    """Does any of the 4 * W starts from `at` on pass the first tested
    offset?"""
    comptime s0 = _slice4(fp.sets, 0)
    comptime if fp.exact and _set_plan(s0).test != _SetTest.shuffle:
        comptime o0 = Int(fp.off[0])
        var ptr = Pointer(input.unsafe_ptr()).unsafe_offset(at + o0)
        var r0 = _set_rank[set=s0](ptr.unsafe_load[width=W]())
        var r1 = _set_rank[set=s0](ptr.unsafe_offset(W).unsafe_load[width=W]())
        var r2 = _set_rank[set=s0](
            ptr.unsafe_offset(2 * W).unsafe_load[width=W]()
        )
        var r3 = _set_rank[set=s0](
            ptr.unsafe_offset(3 * W).unsafe_load[width=W]()
        )
        var r = min(min(r0, r1), min(r2, r3))
        comptime bound = _set_bound(s0)
        comptime if bound == 0:
            return any_zero_lane(r)
        else:
            return r.le(bound).reduce_or()
    else:
        return (
            (
                _fp_lead[W=W, fp=fp](input, at)
                | _fp_lead[W=W, fp=fp](input, at + W)
            )
            | (
                _fp_lead[W=W, fp=fp](input, at + 2 * W)
                | _fp_lead[W=W, fp=fp](input, at + 3 * W)
            )
        ).reduce_or()


@always_inline
def _fp_rest[
    origin: Origin, W: Int, //, fp: Fingerprint, count: Int
](input: Span[Byte, origin], at: Int, lead: SIMD[DType.bool, W]) -> SIMD[
    DType.bool, W
]:
    """`_fp_lead`'s answer narrowed to the starts that pass the other
    offsets too, and the look at the byte before (`word_start`, for which
    `at` is not 0)."""
    var ptr = Pointer(input.unsafe_ptr())
    var first = lead
    comptime if fp.word_start:
        comptime word = WORD_BITS
        first = first & ~_set_hit[set=word](
            ptr.unsafe_offset(at - 1).unsafe_load[width=W]()
        )
    comptime if fp.exact:
        var m = first
        comptime for k in range(1, count):
            comptime ok = Int(fp.off[k])
            comptime sk = _slice4(fp.sets, k)
            m = m & _set_hit[set=sk](
                ptr.unsafe_offset(at + ok).unsafe_load[width=W]()
            )
        return m
    else:
        var acc = SIMD[DType.uint8, W](0xFF)
        comptime for k in range(fp.n):
            comptime ok = Int(fp.off[k])
            comptime lk = _nibbles_at(fp.lo, k)
            comptime hk = _nibbles_at(fp.hi, k)
            var v = ptr.unsafe_offset(at + ok).unsafe_load[width=W]()
            acc = acc & nibble_lookup(lk, v & 0x0F) & nibble_lookup(hk, v >> 4)
        return first & acc.ne(0)


@always_inline
def _fp_verify[
    origin: Origin, //, fp: Fingerprint
](input: Span[Byte, origin], at: Int) -> Bool:
    """The candidate check, over the first offsets of a match. Close to the
    input's end it is left to the engine."""
    comptime if fp.word_start:
        if at > 0 and is_word_byte(input.unsafe_get(at - 1)):
            return False
    comptime tail = fp.tail_block()
    comptime V = 16 if fp.min_len <= 16 else 32
    if at + max(V, fp.min_len) > len(input):
        return at + fp.min_len <= len(input)
    comptime n0 = fp.v_need.slice[V, offset=0]()
    comptime f0 = fp.v_free.slice[V, offset=0]()
    var ptr = Pointer(input.unsafe_ptr()).unsafe_offset(at)
    comptime if fp.branches > 0:
        var v = ptr.unsafe_load[width=V]()
        var has = nibble_lookup(fp.v_lo, v & 0x0F) & nibble_lookup(
            fp.v_hi, v >> 4
        )
        comptime for b in range(fp.branches):
            comptime need = fp.v_each.slice[V, offset=b * FP_VERIFY]()
            comptime free = _free_lanes(need)
            if not ((has & need) | free).eq(0).reduce_or():
                return True
        return False
    if not _fp_block[need=n0, free=f0, lo=fp.v_lo, hi=fp.v_hi](
        ptr.unsafe_load[width=V]()
    ):
        return False
    comptime if tail >= 0:
        comptime n1 = fp.v_need.slice[V, offset=FP_VERIFY]()
        comptime f1 = fp.v_free.slice[V, offset=FP_VERIFY]()
        return _fp_block[need=n1, free=f1, lo=fp.v_lo, hi=fp.v_hi](
            ptr.unsafe_offset(tail).unsafe_load[width=V]()
        )
    else:
        return True


def _free_lanes[V: Int, //](need: SIMD[DType.uint8, V]) -> SIMD[DType.uint8, V]:
    """Comptime: 0xFF where nothing is needed."""
    return need.eq(0).select(SIMD[DType.uint8, V](0xFF), 0)


@always_inline
def _fp_block[
    V: Int,
    //,
    need: SIMD[DType.uint8, V],
    free: SIMD[DType.uint8, V],
    lo: _NibbleTable,
    hi: _NibbleTable,
](v: SIMD[DType.uint8, V]) -> Bool:
    """Is every byte of the block in a set its offset allows?"""
    var has = nibble_lookup(lo, v & 0x0F) & nibble_lookup(hi, v >> 4)
    return not ((has & need) | free).eq(0).reduce_or()


@always_inline
def _fp_first[
    origin: Origin, W: Int, //, fp: Fingerprint
](
    input: Span[Byte, origin],
    base: Int,
    m: SIMD[DType.bool, W],
    mut failed: Int,
) -> Int:
    """The first start of a chunk's mask that passes the check, or -1;
    `failed` counts those that do not."""
    var bits = lane_bits(m)
    while bits != 0:
        var at = base + first_lane_index(bits)
        if _fp_verify[fp=fp](input, at):
            return at
        failed += 1
        bits = clear_first_lane(bits)
    return -1


@always_inline
def _fp_passes[
    origin: Origin, //, fp: Fingerprint
](input: Span[Byte, origin], pos: Int) -> Bool:
    """The test at one position, a byte at a time: the scan of an input
    too short for a vector."""
    comptime if fp.exact:
        comptime for k in range(fp.n):
            comptime set = _slice4(fp.sets, k)
            var b = Int(input.unsafe_get(pos + Int(fp.off[k])))
            var w = set[0]
            comptime for j in range(1, 4):
                comptime wj = set[j]
                if b >> 6 == j:
                    w = wj
            if (w >> UInt64(b & 63)) & 1 == 0:
                return False
        return True
    else:
        var acc = UInt8(0xFF)
        comptime for k in range(fp.n):
            comptime lo = fp.lo.slice[16, offset=16 * k]()
            comptime hi = fp.hi.slice[16, offset=16 * k]()
            var b = Int(input.unsafe_get(pos + Int(fp.off[k])))
            acc &= lo[b & 15] & hi[b >> 4]
        return acc != 0


@always_inline
def fingerprint_find[
    origin: Origin,
    //,
    fp: Fingerprint,
    concede: Bool = False,
    least: Int = 0,
](input: Span[Byte, origin], start: Int) -> Int:
    """The first position >= `start` where a match may begin, or -1 when
    there is none.

    The offsets are picked by a static guess of what is rare. Where more
    than one candidate in four vectors fails the check, two more offsets
    are tested along with them: `2025-10-31 12:00:59` has every `:` and `-`
    of `\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d`, and no `T` (`_fp_far`). `concede`: `-2 - pos` when
    they still fail as often as that, with everything before `pos` ruled
    out. `least`: the input has at least so many bytes, so that a scan of
    long texts does without the code for short ones."""
    comptime adapt = fp.exact and fp.more > 0
    var r = _fp_scan[
        fp=fp, count=fp.n, adapt=adapt, concede=concede, least=least
    ](input, start)
    comptime if adapt:
        if r < -1:
            var pos = _fp_far[fp=fp](input, -2 - r)
            if pos < 0:
                return -1
            return _fp_scan[
                fp=fp,
                count=fp.n + fp.more,
                adapt=False,
                concede=concede,
                least=least,
            ](input, pos)
    return r


@no_inline
def _fp_far[
    origin: Origin, //, fp: Fingerprint
](input: Span[Byte, origin], pos: Int) -> Int:
    """The first start >= `pos` that every tested offset with a single byte
    leaves open, one after the other, or -1. The text decides which of them is
    rare; each is looked for near by, and the one that is not there in the
    rest of the input."""
    var n = len(input)
    var near = min(n, pos + FP_FAR)
    var best = pos
    comptime for k in range(fp.n + fp.more):
        comptime p = _set_plan(_slice4(fp.sets, k))
        comptime if p.test == _SetTest.bytes and p.n == 1:
            comptime off = Int(fp.off[k])
            if best + off < near:
                var at = simd_find_byte(input[:near], p.b[0], best + off)
                if at < 0:
                    at = simd_find_byte(input, p.b[0], near)
                    if at < 0:
                        return -1
                best = max(best, at - off)
            elif best + off >= n:
                return -1
    return best


@always_inline
def _fp_scan[
    origin: Origin,
    //,
    fp: Fingerprint,
    count: Int,
    adapt: Bool,
    concede: Bool,
    least: Int,
](input: Span[Byte, origin], start: Int) -> Int:
    """`fingerprint_find`'s scan on the first `count` offsets. With `adapt`,
    `-2 - pos` when its candidates kept failing: everything before `pos` is
    ruled out. Without it, `concede` (`fingerprint_find`)."""
    comptime W = simd_width_of[DType.uint8]()
    comptime last = fp.last(count)
    var n = len(input)
    var pos = start
    var failed = 0
    var unasked = 0
    comptime if fp.word_start:
        # No byte before it to look at.
        if pos == 0:
            if n >= fp.min_len and _fp_verify[fp=fp](input, 0):
                return 0
            pos = 1
    # (`word_start` also reads the byte ahead of a chunk of starts, and the
    # tail's chunk begins `n - last - W` in.)
    comptime if least < W + last + Int(fp.word_start):
        if n < W + last + Int(fp.word_start):
            return _fp_find_narrow[fp=fp, count=count](input, pos)
    # One chunk first: the next match is often close. Then four per test.
    if pos + W + last <= n:
        var m = _fp_hits[W=W, fp=fp, count=count](input, pos)
        if m.reduce_or():
            var r = _fp_first[fp=fp](input, pos, m, failed)
            if r >= 0:
                return r
        pos += W
        # A long scan reads whole cache lines. (The bytes it goes back over
        # hold no candidate, or one that failed.)
        if n - pos >= 8 * W:
            comptime o0 = Int(fp.off[0])
            pos -= Int(input.unsafe_ptr().unsafe_offset(pos + o0)) & (W - 1)
    while True:
        var m0 = SIMD[DType.bool, W](fill=False)
        var m1 = m0
        var m2 = m0
        var m3 = m0
        while pos + 4 * W + last <= n:
            # The rarest offset alone, and the others only in a block that
            # has it. Where one has, the next ones are not asked: a set like
            # `[bf]` is in every block of prose and in none of some logs.
            var led = unasked > 0
            if led:
                unasked -= 1
            elif _fp_lead_any[W=W, fp=fp](input, pos):
                led = True
                comptime if fp.n > 1 and not (
                    fp.exact and _set_plan(_slice4(fp.sets, 0)).n == 1
                ):
                    unasked = FP_LEAD_REST
            if led:
                m0 = _fp_hits[W=W, fp=fp, count=count](input, pos)
                m1 = _fp_hits[W=W, fp=fp, count=count](input, pos + W)
                m2 = _fp_hits[W=W, fp=fp, count=count](input, pos + 2 * W)
                m3 = _fp_hits[W=W, fp=fp, count=count](input, pos + 3 * W)
                comptime if fp.n == 1 and not fp.word_start:
                    break
                if ((m0 | m1) | (m2 | m3)).reduce_or():
                    break
            pos += 4 * W
        if pos + 4 * W + last > n:
            break
        comptime for k in range(4):
            var mk = m0
            comptime if k == 1:
                mk = m1
            elif k == 2:
                mk = m2
            elif k == 3:
                mk = m3
            var r = _fp_first[fp=fp](input, pos + k * W, mk, failed)
            if r >= 0:
                return r
        pos += 4 * W
        comptime if adapt:
            if failed >= FP_PROBATION and failed * 4 * W > pos - start:
                return -2 - pos
        elif concede:
            if failed >= FP_CONCEDE_AFTER and failed * FP_CONCEDE > pos - start:
                return -2 - pos
    return _fp_tail[fp=fp, least=least](input, pos)


@no_inline
def _fp_tail[
    origin: Origin, //, fp: Fingerprint, least: Int
](input: Span[Byte, origin], start: Int) -> Int:
    """The end of `_fp_scan`, less than four vectors of starts from `start`
    on. Once per scan, and with every offset there is, so that one copy
    serves both."""
    comptime W = simd_width_of[DType.uint8]()
    comptime count = fp.n + fp.more
    comptime last = fp.last(count)
    var n = len(input)
    var pos = start
    var failed = 0
    comptime if least < W + last + Int(fp.word_start):
        if n < W + last + Int(fp.word_start):
            return _fp_find_narrow[fp=fp, count=count](input, pos)
    while pos + W + last <= n:
        var m = _fp_hits[W=W, fp=fp, count=count](input, pos)
        if m.reduce_or():
            var r = _fp_first[fp=fp](input, pos, m, failed)
            if r >= 0:
                return r
        pos += W
    if pos + last >= n:
        return -1
    # The tail as one chunk overlapping the last, starts before `pos`
    # masked off.
    var base = n - last - W
    var m = _fp_hits[W=W, fp=fp, count=count](input, base) & iota[
        DType.uint8, W
    ]().ge(UInt8(pos - base))
    return _fp_first[fp=fp](input, base, m, failed)


@always_inline
def _fp_find_narrow[
    origin: Origin, //, fp: Fingerprint, count: Int
](input: Span[Byte, origin], start: Int) -> Int:
    """`_fp_scan` for an input without a native chunk of starts:
    the widest narrower vector that fits (NARROW_STEPS), or a byte at a
    time."""
    comptime W = simd_width_of[DType.uint8]()
    comptime last = fp.last(count)
    var n = len(input)
    var pos = start
    var failed = 0
    comptime for s in range(NARROW_STEPS):
        comptime V = W >> (s + 1)
        if n >= V + last + Int(fp.word_start):
            while pos + V + last <= n:
                var r = _fp_first[fp=fp](
                    input,
                    pos,
                    _fp_hits[W=V, fp=fp, count=count](input, pos),
                    failed,
                )
                if r >= 0:
                    return r
                pos += V
            if pos + last >= n:
                return -1
            var base = n - last - V
            var m = _fp_hits[W=V, fp=fp, count=count](input, base) & iota[
                DType.uint8, V
            ]().ge(UInt8(pos - base))
            return _fp_first[fp=fp](input, base, m, failed)
    while pos + fp.min_len <= n:
        if _fp_passes[fp=fp](input, pos) and _fp_verify[fp=fp](input, pos):
            return pos
        pos += 1
    return -1
