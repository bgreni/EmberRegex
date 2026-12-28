"""A list of strings: the search verbs of `there|which|about|...`, `(?i)` or
not, options and small sets included, a group around it or none.

`words.mojo` has the lists that stand between two `\\b`. Without them a match
may begin at every byte, and one string may begin another, so what is asked at
a place is: which is the first of the pattern's strings that stands here?

**The filter** says where that is worth asking, a vector of positions at once,
or a few at a step. Which of the two is an estimate from byte frequencies
(`_plan_masks`, `_plan_grams`):

- *Masks* (Teddy): the bytes at two to four offsets, eight buckets. The strings
  are dealt out so that a bucket's look alike.
- *Grams*, for long strings: the hash of a few bytes at every `step`-th
  position names the offsets, below `step`, at which some string has them. Every
  string is long enough to have such bytes at one of the positions looked at,
  whatever its alignment.

Both name the places where a match may BEGIN, in order, so the first that holds
is the leftmost match.

**The answer** at a place is one hash and one compare: the first bytes, as many
as the shortest string has, name a slice of the list, in the pattern's order,
and eight of its strings are compared at a time.

Everything is data in one string literal; the walkers know its numbers
(`ListPlan`) and none of the strings.
"""

from std.bit import count_trailing_zeros, pop_count

from .fingerprint import Fingerprint, fingerprint_find
from .gap import GAP_NOT_BEGUN, GapAt
from .nfa import NFA, NFAStateKind
from .raw import Raw, filled
from .set_index import BYTE_FREQ, _cell_freq
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    HAS_TABLE_64,
    nibble_lookup,
    table_lookup_64,
)
from .simd_scan import (
    LANE_BIT_SHIFT,
    any_nonzero_lane,
    SHORT_MIN,
    SHORT_PAIR,
    clear_first_lane,
    first_lane_index,
    lane_bits,
    load_short,
    short_bits,
)
from .static_bytes import filled_string
from .words import WORDS_MAX_LEN, _expand, _load8

from std.math import iota, max, min
from std.sys import simd_width_of

# Fewer strings than this are left to the lanes that know them one by one.
comptime LIST_MIN = 9
comptime LIST_MAX = 8192
comptime LIST_SPLITS = 4
comptime LIST_KINDS = NFAStateKind.save.code()
# Strings that share their first bytes, at most: all are compared at once.
comptime LIST_CHAIN = 64
# Offsets looked at for the masks, and the most strings they are asked for.
comptime _OFFSETS = 16
comptime _MASKS_MAX = 512
# The most positions a step takes, one bit each.
comptime _STEP_MAX = 8
# Estimated ns: a byte for each of the mask offsets, a gram looked up, and a
# place asked in vain. A list that comes to more than `_NS_MOST` a byte stays
# where it was.
comptime _NS_MASK = 0.012
comptime _NS_GRAM = 0.55
comptime _NS_ASK = 8.0
comptime _NS_MOST = 0.9
comptime _MUL = UInt64(0x9E3779B97F4A7C15)
comptime _FOLD8 = UInt64(0x2020202020202020)

# Bytes of the table of an offset: a bit for the low six bits of a byte, or two
# nibbles.
comptime _ROW = 64 if HAS_TABLE_64 else 32
comptime _F8 = SIMD[DType.float64, 8]
# How often the strings are dealt out into the buckets.
comptime _DEALS = 3
comptime _BIT = SIMD[DType.uint8, 8](1, 2, 4, 8, 16, 32, 64, 128)

# After so many chunks without a place, four are looked at together.
comptime _IDLE = 4
# So many bytes without a place are left to the scan for the bytes that every
# string begins with (fingerprint.mojo), where at most so many of a text's bytes
# pass it: one or two compares a byte, and no table.
comptime _FAR = 1024
comptime LIST_FP_BAR = 0.0001

comptime _W = simd_width_of[DType.uint8]()
comptime _V = SIMD[DType.uint8, _W]


struct ListPlan(Copyable, Movable, TrivialRegisterPassable):
    """The numbers of a list. No pointers inside."""

    var valid: Bool
    var n: Int
    var least: Int
    """Bytes of the shortest string."""
    var most: Int
    """And of the longest."""
    var key: Int
    """How many first bytes are hashed."""
    var fold: Bool
    """Some letter may be of either case."""
    var k: Int
    """Offsets of the masks, or 0: the grams are asked."""
    var offs: SIMD[DType.int32, 4]
    """Those offsets, ascending."""
    var gram: Int
    var step: Int
    var bits: Int
    """The gram table has `1 << bits` bytes."""
    var shift: Int
    """The hash of a key is the top 64 - shift bits of a product."""
    var blocks: Int
    """The longest slice, in eights."""
    var room: Int
    """Strings the table has room for: a slice is read `blocks` long."""
    var slots: Int
    """Where the parts of the table begin: slots, compares, sizes, pool."""
    var wants: Int
    var infos: Int
    var pool: Int

    def __init__(out self):
        self.valid = False
        self.n = 0
        self.least = 0
        self.most = 0
        self.key = 0
        self.fold = False
        self.k = 0
        self.offs = SIMD[DType.int32, 4](0)
        self.gram = 0
        self.step = 0
        self.bits = 0
        self.shift = 0
        self.blocks = 0
        self.room = 0
        self.slots = 0
        self.wants = 0
        self.infos = 0
        self.pool = 0


struct LiteralList(Movable):
    """Comptime: the list of a pattern, or an invalid one."""

    var plan: ListPlan
    var tables: String
    """The masks (two nibble tables an offset, or one of 64 cells) or the gram
    table; 16 bits for every hash, where its strings begin; every string's
    first eight bytes, then the bits of those that count; four words a string:
    its size, the same two for the eight bytes behind those (or the last eight,
    if they are fewer), and where these stand with (<< 8) its place in the
    pool; and the pool: the same two for every further eight."""

    def __init__(out self, nfa: NFA, masks: Bool = HAS_FAST_BYTE_SHUFFLE):
        self.plan = ListPlan()
        self.tables = String()
        var has = splits_and_last_kind(nfa)
        if has[0] < LIST_SPLITS or has[1] > LIST_KINDS:
            return
        var e = _expand(nfa, bare=True, limit=LIST_MAX)
        if not e.ok or e.n < LIST_MIN:
            return
        var n = e.n
        ref plan = self.plan
        plan.n = n
        var bp = Raw(e.bytes.unsafe_ptr())
        var fp = Raw(e.fold.unsafe_ptr())
        var at = Raw(e.at.unsafe_ptr())
        plan.least = WORDS_MAX_LEN
        var tails = 0
        for i in range(n):
            var size = at[unsafe_offset=i + 1] - at[unsafe_offset=i]
            plan.least = min(plan.least, size)
            plan.most = max(plan.most, size)
            tails += max(0, (size - 9) // 8)
        for i in range(at[unsafe_offset=n]):
            if fp[unsafe_offset=i] != 0:
                plan.fold = True
                break
        if _one_class(bp, at, n, plan.least, plan.most):
            return
        plan.key = min(plan.least, 8)

        # --- The slices of the list, by hash ---
        var sb = 5
        while (1 << sb) < 4 * n:
            sb += 1
        plan.shift = 64 - sb
        var hash_l = List[Int](unsafe_uninit_length=n)
        var hash = Raw(hash_l.unsafe_ptr())
        var count_l = List[Int](fill=0, length=(1 << sb) + 1)
        var count = Raw(count_l.unsafe_ptr())
        for i in range(n):
            var h = Int(
                (
                    _cells_key(bp, at[unsafe_offset=i], plan.key, plan.fold)
                    * _MUL
                )
                >> UInt64(plan.shift)
            )
            hash[unsafe_offset=i] = h
            count[unsafe_offset=h + 1] += 1
        for h in range(1 << sb):
            var here = count[unsafe_offset=h + 1]
            if here > LIST_CHAIN:
                return
            plan.blocks = max(plan.blocks, (here + 7) // 8)
            count[unsafe_offset=h + 1] += count[unsafe_offset=h]

        # --- The filter ---
        var most = _NS_MOST
        var rows = List[UInt8]()
        if n <= _MASKS_MAX and masks and plan.least > 1:
            _plan_masks(bp, fp, at, n, plan, rows, most)
        _plan_grams(bp, fp, at, n, plan, most)
        if plan.k == 0 and plan.step == 0:
            return
        plan.slots = _ROW * plan.k if plan.k > 0 else 1 << plan.bits
        plan.wants = (plan.slots + (2 << sb) + 63) & ~63
        plan.room = n + 8 * plan.blocks
        plan.infos = plan.wants + 16 * plan.room
        plan.pool = plan.infos + 32 * n
        self.tables = filled_string(plan.pool + 16 * tails + 8, 0)
        var out = self.tables.unsafe_ptr_mut()
        if plan.k > 0:
            for i in range(plan.slots):
                out[unsafe_offset=i] = rows.unsafe_get(i)
        else:
            for i in range(n):
                for j in range(plan.step):
                    var h = Int(
                        (
                            _cells_key(
                                bp,
                                at[unsafe_offset=i] + j,
                                plan.gram,
                                plan.fold,
                            )
                            * _MUL
                        )
                        >> UInt64(64 - plan.bits)
                    )
                    out[unsafe_offset=h] |= UInt8(1) << UInt8(j)
        var slot = out.unsafe_offset(plan.slots).unsafe_bitcast[UInt16]()
        for h in range(1 << sb):
            slot[unsafe_offset=h] = UInt16(count[unsafe_offset=h])
        # (All ones where no bit counts: equal to nothing.)
        var want = out.unsafe_offset(plan.wants).unsafe_bitcast[UInt64]()
        for r in range(n, plan.room):
            want[unsafe_offset=r] = UInt64.max
        var mask = want.unsafe_offset(plan.room)
        var info = out.unsafe_offset(plan.infos).unsafe_bitcast[UInt64]()
        var pool = out.unsafe_offset(plan.pool).unsafe_bitcast[UInt64]()
        var t = 0
        for i in range(n):
            var h = hash[unsafe_offset=i]
            var r = count[unsafe_offset=h]
            count[unsafe_offset=h] = r + 1
            var from_ = at[unsafe_offset=i]
            var size = at[unsafe_offset=i + 1] - from_
            var m = UInt64(0)
            want[unsafe_offset=r] = _eight(bp, fp, from_, min(size, 8), m)
            mask[unsafe_offset=r] = m
            info[unsafe_offset=4 * r] = UInt64(size)
            info[unsafe_offset=4 * r + 3] = UInt64(t) << 8
            if size > 8:
                var second = min(8, size - 8)
                info[unsafe_offset=4 * r + 1] = _eight(
                    bp, fp, from_ + second, 8, m
                )
                info[unsafe_offset=4 * r + 2] = m
                info[unsafe_offset=4 * r + 3] |= UInt64(second)
            var done = 16
            while done < size:
                var from8 = from_ + min(done, size - 8)
                pool[unsafe_offset=2 * t] = _eight(bp, fp, from8, 8, m)
                pool[unsafe_offset=2 * t + 1] = m
                t += 1
                done += 8
        plan.valid = True


def splits_and_last_kind(nfa: NFA) -> SIMD[DType.int, 2]:
    """Comptime: how many SPLITs the pattern has, and the highest
    `NFAStateKind.code()`. What a list of LIST_MIN strings has at least and at
    most is LIST_SPLITS and LIST_KINDS: asked in front of `LiteralList`, which
    a program pays for as soon as it is named."""
    var st = Raw(nfa.states.unsafe_ptr())
    var res = SIMD[DType.int, 2](0)
    for i in range(len(nfa.states)):
        var kind = st[unsafe_offset=i].kind.code()
        res[0] += Int(kind == NFAStateKind.split.code())
        res[1] = max(Int(res[1]), kind)
    return res


def _one_class(
    bytes: Raw[Int, _], at: Raw[Int, _], n: Int, least: Int, most: Int
) -> Bool:
    """Comptime: the strings differ at one place only, a class with literals
    beside it (`é|è|ê`). The start plans find that with fewer tests, and its
    DFA is tiny."""
    if least != most:
        return False
    var places = 0
    for j in range(least):
        for i in range(1, n):
            if bytes[unsafe_offset=i * least + j] != bytes[unsafe_offset=j]:
                places += 1
                break
    return places < 2


def _cells_key(bytes: Raw[Int, _], at: Int, size: Int, fold: Bool) -> UInt64:
    """Comptime: `_key` of the text from `at` on."""
    var v = UInt64(0)
    for j in range(size):
        v |= UInt64(bytes[unsafe_offset=at + j]) << UInt64(8 * j)
    return _key(v, size, fold)


@always_inline
def _key(raw: UInt64, size: Int, fold: Bool) -> UInt64:
    """What of a loaded word is hashed: the first `size` bytes, both cases of
    a letter as one. (Shifted up, not masked: the product mixes upwards.)"""
    var v = raw
    if fold:
        v |= _FOLD8
    v = v << UInt64(64 - 8 * size)
    return v ^ (v >> 32)


def _eight(
    bytes: Raw[Int, _], fold: Raw[Int, _], at: Int, size: Int, mut mask: UInt64
) -> UInt64:
    """Comptime: `size` bytes as a word, and the bits that count."""
    var want = UInt64(0)
    mask = 0
    for j in range(size):
        var m = 0xFF & ~fold[unsafe_offset=at + j]
        want |= UInt64(bytes[unsafe_offset=at + j] & m) << UInt64(8 * j)
        mask |= UInt64(m) << UInt64(8 * j)
    return want


def _plan_masks(
    bytes: Raw[Int, _],
    fold: Raw[Int, _],
    at: Raw[Int, _],
    n: Int,
    mut plan: ListPlan,
    mut masks: List[UInt8],
    mut most: Float64,
):
    """Comptime: the offsets with the rarest bytes, two to four of them, and
    their tables of `_ROW` bytes, if that costs less than `most`."""
    var freq = BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    # How common the bytes of an offset are, every byte once.
    var seen_l = filled(512 * _OFFSETS, 0)
    var seen = Raw(seen_l.unsafe_ptr())
    var bucket = List[Int](fill=0, length=n)
    var offsets = min(plan.least, _OFFSETS)
    var weight = SIMD[DType.float64, _OFFSETS](1.0e30)
    for j in range(offsets):
        var w = 0.0
        for i in range(n):
            var c = at[unsafe_offset=i] + j
            var cell = bytes[unsafe_offset=c]
            if fold[unsafe_offset=c] != 0:
                cell += 256
            if seen[unsafe_offset=512 * j + cell] == 0:
                seen[unsafe_offset=512 * j + cell] = 1
                w += _cell_freq(fp, cell)
        weight[j] = w
    var order = SIMD[DType.int32, 4](Int32.max)
    for k in range(1, min(4, offsets) + 1):
        var best = 0
        for j in range(1, offsets):
            if weight[j] < weight[best]:
                best = j
        weight[best] = 1.0e31
        # (Kept in ascending order.)
        var r = k - 1
        while r > 0 and Int(order[r - 1]) > best:
            order[r] = order[r - 1]
            r -= 1
        order[r] = Int32(best)
        if k == 1:
            continue
        # The strings are dealt out one after the other, each into the bucket
        # where it adds the least to what is let through, and then again, each
        # taken out before. Eight lanes, one a bucket: per offset the share of
        # a text's bytes that it lets by, and per cell of an offset how many of
        # its strings have it.
        var share_l = List[Float64](fill=0.0, length=8 * k)
        var share = share_l.unsafe_ptr()
        var count_l = filled(8 * 512 * k, 0)
        var count = count_l.unsafe_ptr().unsafe_bitcast[Int64]()
        for x in range(_DEALS * n):
            var i = x % n
            var without = _F8(1.0)
            var with_it = _F8(1.0)
            var free = _F8(0.0)
            if x >= n:
                free[bucket.unsafe_get(i)] = 1.0
            for put in range(2):
                for j in range(k):
                    var c = at[unsafe_offset=i] + Int(order[j])
                    var cell = bytes[unsafe_offset=c]
                    if fold[unsafe_offset=c] != 0:
                        cell += 256
                    var f = _F8(_cell_freq(fp, cell))
                    var h = count.unsafe_offset(8 * (512 * j + cell))
                    var has = h.unsafe_load[width=8]()
                    var s = share.unsafe_offset(8 * j).unsafe_load[width=8]()
                    if put == 0:
                        # Out of the bucket it is in.
                        has -= free.cast[DType.int64]()
                        s -= has.eq(0).select(f * free, _F8(0.0))
                        without *= s
                        with_it *= s + has.eq(0).select(f, _F8(0.0))
                    else:
                        s += has.eq(0).select(f * free, _F8(0.0))
                        has += free.cast[DType.int64]()
                    h.unsafe_store(has)
                    share.unsafe_offset(8 * j).unsafe_store(s)
                if put == 0:
                    with_it -= without
                    var into = 0
                    for b in range(1, 8):
                        if with_it[b] < with_it[into]:
                            into = b
                    free = _F8(0.0)
                    free[into] = 1.0
                    bucket.unsafe_get(i) = into
        # The tables, and what they let through.
        var out_l = List[UInt8](fill=0, length=_ROW * k)
        var out = Raw(out_l.unsafe_ptr())
        for i in range(n):
            var bit = UInt8(1) << UInt8(bucket.unsafe_get(i))
            for j in range(k):
                var c = at[unsafe_offset=i] + Int(order[j])
                for both in range(2 if fold[unsafe_offset=c] != 0 else 1):
                    var v = bytes[unsafe_offset=c] - 32 * both
                    comptime if _ROW == 64:
                        out[unsafe_offset=64 * j + (v & 63)] |= bit
                    else:
                        out[unsafe_offset=32 * j + (v & 15)] |= bit
                        out[unsafe_offset=32 * j + 16 + (v >> 4)] |= bit
        var passes = _F8(1.0)
        for j in range(k):
            var sums = _F8(0.0)
            for v in range(256):
                var bits: UInt8
                comptime if _ROW == 64:
                    bits = out[unsafe_offset=64 * j + (v & 63)]
                else:
                    bits = (
                        out[unsafe_offset=32 * j + (v & 15)]
                        & out[unsafe_offset=32 * j + 16 + (v >> 4)]
                    )
                if bits != 0:
                    sums += (
                        (SIMD[DType.uint8, 8](bits) & _BIT)
                        .ne(0)
                        .select(_F8(fp[unsafe_offset=v]), _F8(0.0))
                    )
            passes *= sums
        var rate = passes.reduce_add() * _NS_ASK
        var cost = _NS_MASK * Float64(k) + rate
        if cost < most:
            most = cost
            masks = out_l^
            plan.k = k
            plan.offs = order
        if rate < _NS_MASK:
            break


def _plan_grams(
    bytes: Raw[Int, _],
    fold: Raw[Int, _],
    at: Raw[Int, _],
    n: Int,
    mut plan: ListPlan,
    mut most: Float64,
):
    """Comptime: the length of the grams and of the step, if there is one that
    costs less than `most`."""
    var freq = BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    if plan.least < 5:
        return
    # Four bytes a gram, and as many more as leave the longest step.
    var gram = min(8, max(4, plan.least + 1 - _STEP_MAX))
    var step = min(_STEP_MAX, plan.least + 1 - gram)
    var rate = 0.0
    for i in range(n):
        for j in range(step):
            var p = 1.0
            for x in range(
                at[unsafe_offset=i] + j, at[unsafe_offset=i] + j + gram
            ):
                var c = bytes[unsafe_offset=x]
                if fold[unsafe_offset=x] != 0:
                    c += 256
                p *= _cell_freq(fp, c)
            rate += p
    # What stands in a text is no accident: a gram of four letters is seen
    # some ten times as often as its letters say.
    rate *= 10.0
    var bits = 12
    while (1 << bits) < 6 * n * step and bits < 18:
        bits += 1
    rate += Float64(n * step) / Float64(1 << bits)
    var cost = (_NS_GRAM + rate * _NS_ASK) / Float64(step)
    if cost < most:
        most = cost
        plan.k = 0
        plan.gram = gram
        plan.step = step
        plan.bits = bits


# --- Runtime ---


@always_inline
def list_at[
    P: ListPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int) -> Int:
    """The end of the match at `at` < len(input), or -1: the first string of
    the list that stands there."""
    var raw = _load8(input, at)
    var h = Int((_key(raw, P.key, P.fold) * _MUL) >> UInt64(P.shift))
    var r = Int(
        tables.unsafe_offset(P.slots).unsafe_bitcast[UInt16]()[unsafe_offset=h]
    )
    var want = (
        tables.unsafe_offset(P.wants).unsafe_bitcast[UInt64]().unsafe_offset(r)
    )
    # As many strings as the longest slice has, whichever this one is: one
    # branch, for all of them. Those of the next slice begin with other bytes,
    # so none of them is equal.
    var same = Array[SIMD[DType.bool, 8], 8](uninitialized=True)
    var any = SIMD[DType.bool, 8](fill=False)
    comptime for b in range(P.blocks):
        same.unsafe_get(b) = (
            want.unsafe_offset(P.room + 8 * b).unsafe_load[width=8]()
            & SIMD[DType.uint64, 8](raw)
        ).eq(want.unsafe_offset(8 * b).unsafe_load[width=8]())
        any = any | same.unsafe_get(b)
    if not any.reduce_or():
        return -1
    var hits = UInt64(0)
    comptime for b in range(P.blocks):
        hits |= _eight_bits(same.unsafe_get(b)) << UInt64(8 * b)
    var left = len(input) - at
    var p = Pointer(input.unsafe_ptr()).unsafe_offset(at)
    while hits != 0:
        var x = r + Int(count_trailing_zeros(hits))
        var info = tables.unsafe_offset(P.infos + 32 * x).unsafe_bitcast[
            UInt64
        ]()
        var size = Int(info[unsafe_offset=0])
        if size <= left:
            comptime if P.most <= 8:
                return at + size
            elif P.most > 16:
                if size > 16 and not _tail_holds(
                    p,
                    tables.unsafe_offset(P.pool).unsafe_bitcast[UInt64](),
                    size,
                    Int(info[unsafe_offset=3]) >> 8,
                ):
                    hits &= hits - 1
                    continue
            # The next eight bytes, those that there are: not asked first
            # whether, that is a branch as good as random.
            var next = UInt64(0)
            if left >= 16:
                next = (
                    p.unsafe_offset(Int(info[unsafe_offset=3] & 255))
                    .unsafe_bitcast[UInt64]()
                    .unsafe_load[width=1]()
                )
            elif size > 8:
                next = (
                    p.unsafe_offset(size - 8)
                    .unsafe_bitcast[UInt64]()
                    .unsafe_load[width=1]()
                )
            if next & info[unsafe_offset=2] == info[unsafe_offset=1]:
                return at + size
        hits &= hits - 1
    return -1


@always_inline
def _eight_bits(m: SIMD[DType.bool, 8]) -> UInt64:
    comptime if _W == 16:
        # Two lanes a register: add up one bit each.
        comptime BITS = SIMD[DType.uint64, 8](1, 2, 4, 8, 16, 32, 64, 128)
        return m.select(BITS, SIMD[DType.uint64, 8](0)).reduce_add()
    else:
        return lane_bits[W=8](m)


@always_inline
def _tail_holds(
    p: Pointer[UInt8, _], pool: Pointer[UInt64, _], size: Int, first: Int
) -> Bool:
    """The bytes behind the first 16."""
    var t = 2 * first
    var done = 16
    while done < size:
        var v = (
            p.unsafe_offset(min(done, size - 8))
            .unsafe_bitcast[UInt64]()
            .unsafe_load[width=1]()
        )
        if v & pool[unsafe_offset=t + 1] != pool[unsafe_offset=t]:
            return False
        t += 2
        done += 8
    return True


@always_inline
def list_find[
    P: ListPlan, fp: Fingerprint = Fingerprint()
](
    input: Span[Byte, _],
    tables: Pointer[UInt8, _],
    start: Int,
    mut at: GapAt,
) -> Tuple[Int, Int]:
    """The first match from `start` on, or (-1, -1). `at` belongs to the verb,
    whose positions only grow."""
    comptime if P.k > 0:
        return _by_masks[P, fp](input, tables, start, at)
    else:
        return _by_grams[P](input, tables, start)


@always_inline
def _bucket_at[j: Int](tables: Pointer[UInt8, _], v: _V) -> _V:
    """The buckets with a string that has the lane's byte at offset `j`."""
    comptime if _ROW == 64:
        return rebind[_V](
            table_lookup_64(
                tables.unsafe_offset(64 * j).unsafe_load[width=64](),
                rebind[SIMD[DType.uint8, 64]](v),
            )
        )
    else:
        var lo = tables.unsafe_offset(32 * j).unsafe_load[width=16]()
        var hi = tables.unsafe_offset(32 * j + 16).unsafe_load[width=16]()
        return nibble_lookup(lo, v & 15) & nibble_lookup(hi, v >> 4)


@always_inline
def _places_at[
    P: ListPlan
](p: Pointer[UInt8, _], tables: Pointer[UInt8, _]) -> _V:
    """The buckets whose strings may begin at a lane."""
    var c = _V(255)
    comptime for j in range(P.k):
        c &= _bucket_at[j](
            tables, p.unsafe_offset(Int(P.offs[j])).unsafe_load[width=_W]()
        )
    return c


@always_inline
def _by_masks[
    P: ListPlan, fp: Fingerprint
](
    input: Span[Byte, _],
    tables: Pointer[UInt8, _],
    start: Int,
    mut at: GapAt,
) -> Tuple[Int, Int]:
    comptime last = Int(P.offs[P.k - 1])
    var ptr = Pointer(input.unsafe_ptr())
    # Behind this no string has room for its last offset.
    var stop = len(input) - last

    # A chunk, and its places that have not been asked. The one that the match
    # before was in is kept: matches lie closer than a chunk is long.
    var base = start - _W
    var bits = UInt64(0)
    var idle = 0
    if at.credit != GAP_NOT_BEGUN and at.anchor >= 0 and start - at.anchor < _W:
        base = at.anchor
        bits = UInt64(at.lo) & (
            UInt64.max << UInt64((start - base) << LANE_BIT_SHIFT)
        )
    elif stop - start < _W:
        # (First, before any chunk code: `simd_find_byte`.)
        base = start
        bits = _short_places[P](ptr.unsafe_offset(start), tables, stop - start)
    while True:
        while bits != 0:
            var p = base + first_lane_index(bits)
            bits = clear_first_lane(bits)
            var end = list_at[P](input, tables, p)
            if end >= 0:
                at.credit = 0
                at.anchor = base
                at.lo = Int(bits)
                return (p, end)
        base += _W
        if idle >= _IDLE:
            comptime if fp.valid and fp.density <= LIST_FP_BAR:
                base = _skip_far[P, fp](input, tables, base, stop)
            else:
                base = _skip_chunks[P](ptr, tables, base, stop)
            idle = 0
        var c: _V
        if base + _W <= stop:
            c = _places_at[P](ptr.unsafe_offset(base), tables)
        elif base >= stop:
            return (-1, -1)
        else:
            # The last chunk there is; the lanes in front have been seen.
            var seen = UInt8(base + _W - stop)
            base = stop - _W
            c = (
                iota[DType.uint8, _W]()
                .lt(seen)
                .select(_V(0), _places_at[P](ptr.unsafe_offset(base), tables))
            )
        bits = lane_bits[W=_W](c.ne(0))
        idle = idle + 1 if bits == 0 else 0


@no_inline
def _skip_chunks[
    P: ListPlan
](
    ptr: Pointer[UInt8, _], tables: Pointer[UInt8, _], start: Int, stop: Int
) -> Int:
    """The first chunk from `start` on, four at a time, that may have a place
    or that is near the end. In a text with a place every few chunks that costs
    more than it saves."""
    var base = start
    while base + 4 * _W <= stop:
        var c = _V(0)
        comptime for i in range(4):
            c |= _places_at[P](ptr.unsafe_offset(base + i * _W), tables)
        if any_nonzero_lane[W=_W](c):
            break
        base += 4 * _W
    return base


@no_inline
def _skip_far[
    P: ListPlan, fp: Fingerprint
](
    input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int, stop: Int
) -> Int:
    """`_skip_chunks`, and past `_FAR` bytes without a place the next one where
    the bytes are that every string begins with."""
    var far = start + _FAR
    var base = _skip_chunks[P](
        Pointer(input.unsafe_ptr()), tables, start, min(stop, far)
    )
    if base < far - 4 * _W or stop - far < _FAR:
        return base
    base = fingerprint_find[fp=fp](input, base)
    return base if base >= 0 else stop


@no_inline
def _short_places[
    P: ListPlan
](p: Pointer[UInt8, _], tables: Pointer[UInt8, _], n: Int) -> UInt64:
    """The places among the first `n` < a chunk, as `lane_bits` has them."""
    if n <= 0:
        return 0
    comptime if SHORT_PAIR:
        if n >= SHORT_MIN:
            var c = _V(255)
            var half = 0
            comptime for j in range(P.k):
                var x = load_short(p.unsafe_offset(Int(P.offs[j])), n)
                half = x[1]
                c &= _bucket_at[j](tables, x[0])
            return short_bits(lane_bits[W=_W](c.ne(0)), n, half)
    # So few that each is asked.
    return UInt64.max >> UInt64(64 - (n << LANE_BIT_SHIFT))


@always_inline
def _by_grams[
    P: ListPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int) -> Tuple[
    Int, Int
]:
    comptime S = P.step
    var ptr = Pointer(input.unsafe_ptr())
    var n = len(input)
    # The gram at `q` speaks for the strings that begin in (q - S, q].
    var q = start + S - 1

    @always_inline
    def look(at: Int) {imm ptr, imm tables} -> UInt8:
        var v = (
            ptr.unsafe_offset(at)
            .unsafe_bitcast[UInt64]()
            .unsafe_load[width=1]()
        )
        return tables[
            unsafe_offset=Int(
                (_key(v, P.gram, P.fold) * _MUL) >> UInt64(64 - P.bits)
            )
        ]

    while q + P.gram <= n:
        while q + 7 * S + 8 <= n:
            var any = look(q)
            comptime for i in range(1, 8):
                any |= look(q + i * S)
            if any != 0:
                break
            q += 8 * S
        # Up to eight one by one: one of them has something, or the text ends.
        for _ in range(8):
            if q + P.gram > n:
                break
            var cell = tables[
                unsafe_offset=Int(
                    (_key(_load8(input, q), P.gram, P.fold) * _MUL)
                    >> UInt64(64 - P.bits)
                )
            ]
            # The bits are offsets: the highest is the first place.
            while cell != 0:
                var j = 7 - Int(_leading(cell))
                var end = list_at[P](input, tables, q - j)
                if end >= 0:
                    return (q - j, end)
                cell &= ~(UInt8(1) << UInt8(j))
            q += S
    return (-1, -1)


@always_inline
def _leading(v: UInt8) -> UInt8:
    from std.bit import count_leading_zeros

    return count_leading_zeros(v)
