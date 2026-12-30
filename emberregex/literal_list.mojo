"""A list of strings: the search verbs of `there|which|about|...` and of
`\\b(?:break|case|continue|...)\\b`, `(?i)` or not, options and small sets
included, a group around it or none.

The list is what the pattern can match (`_expand`): `colou?r` and `[Gg]rey` are
two entries each. A match may begin at every byte, or between two `\\b` at every
word, and one string may begin another, so what is asked at a place is: which is
the first of the pattern's strings that stands here? No automaton is stepped
for it, and what it costs does not depend on how many strings there are.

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

A list of words hashes the text's word instead, or its first eight bytes, and
its filter leaves only the places where a word begins; the string has to end
where a word does.

Everything is data in one string literal; the walkers know its numbers
(`ListPlan`) and none of the strings.
"""

from std.bit import count_trailing_zeros, pop_count

from .fingerprint import (
    Fingerprint,
    NOT_IN_WORD,
    _state_set,
    fingerprint_find,
)
from .gap import GAP_NOT_BEGUN, GapAt
from .constants import is_word_byte
from .nfa import NFA, NFAStateKind
from .raw import Raw, filled
from .set_index import BYTE_FREQ, _cell_freq
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    HAS_TABLE_64,
    WORD_BITS,
    _class_hit,
    class_masks,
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

from std.math import iota, max, min
from std.memory import bitcast
from std.sys import simd_width_of

# Fewer strings than this are left to the lanes that know them one by one.
comptime LIST_MIN = 9
comptime LIST_MIN_WORDS = 8
comptime LIST_MAX = 8192
comptime LIST_SPLITS = 4
comptime LIST_KINDS = NFAStateKind.anchor.code()
# Bytes of one string, and how many a set of bytes in it may stand for.
comptime LIST_MAX_LEN = 64
comptime LIST_SET_MAX = 10
# Strings that share their first bytes, at most: all are compared at once.
comptime LIST_CHAIN = 64
# Offsets looked at for the masks, and the most strings they are asked for.
comptime _OFFSETS = 16
comptime _MASKS_MAX = 2048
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
# A cell of the list: a byte, and this if it is a letter of either case.
comptime _EITHER = 256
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
# pass it: one or two compares a byte, and no table (`Fingerprint.buckets`).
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
    var words: Bool
    """Between two `\\b`."""
    var key: Int
    """How many first bytes are hashed; of a list of words as many as the first
    one of a string has, 8 at most."""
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
        self.words = False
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
        if has[0] < least_splits(nfa) or has[1] > LIST_KINDS:
            return
        var e = _expand(nfa)
        var n = e.n
        if not e.ok or n < (LIST_MIN_WORDS if e.words else LIST_MIN):
            return
        ref plan = self.plan
        plan.n = n
        plan.words = e.words
        var cp = Raw(e.cells.unsafe_ptr())
        var at = Raw(e.at.unsafe_ptr())
        plan.least = LIST_MAX_LEN
        var tails = 0
        for i in range(n):
            var size = at[unsafe_offset=i + 1] - at[unsafe_offset=i]
            plan.least = min(plan.least, size)
            plan.most = max(plan.most, size)
            tails += max(0, (size - 9) // 8)
        for i in range(at[unsafe_offset=n]):
            if cp[unsafe_offset=i] >= _EITHER:
                plan.fold = True
                break
        if not e.words and _one_class(cp, at, n, plan.least, plan.most):
            return
        plan.key = 8 if e.words else min(plan.least, 8)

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
            var from_ = at[unsafe_offset=i]
            var size = plan.key
            if e.words:
                size = 1
                while size < min(
                    8, at[unsafe_offset=i + 1] - from_
                ) and is_word_byte(UInt8(cp[unsafe_offset=from_ + size] & 255)):
                    size += 1
            var h = Int(
                (_cells_key(cp, from_, size, plan.fold) * _MUL)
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
        if e.words:
            # What it would be left to steps through as many states as the
            # words have prefixes.
            most = 1.0e9
        if n <= _MASKS_MAX and masks and (plan.least > 1 or e.words):
            _plan_masks(cp, at, n, plan, rows, most)
        _plan_grams(cp, at, n, plan, most)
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
                                cp,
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
            want[unsafe_offset=r] = _eight(cp, from_, min(size, 8), m)
            mask[unsafe_offset=r] = m
            info[unsafe_offset=4 * r] = UInt64(size)
            info[unsafe_offset=4 * r + 3] = UInt64(t) << 8
            if size > 8:
                var second = min(8, size - 8)
                info[unsafe_offset=4 * r + 1] = _eight(cp, from_ + second, 8, m)
                info[unsafe_offset=4 * r + 2] = m
                info[unsafe_offset=4 * r + 3] |= UInt64(second)
            var done = 16
            while done < size:
                var from8 = from_ + min(done, size - 8)
                pool[unsafe_offset=2 * t] = _eight(cp, from8, 8, m)
                pool[unsafe_offset=2 * t + 1] = m
                t += 1
                done += 8
        plan.valid = True


struct _Entries(Movable):
    """The strings a pattern matches, in order."""

    var ok: Bool
    var words: Bool
    """They stand between two `\\b`, and begin and end with a word byte."""
    var n: Int
    var at: List[Int]
    """Where each begins in `cells`, and where the last ends."""
    var cells: List[Int]
    """A byte each; the small letter and `_EITHER` for one that may be of
    either case."""

    def __init__(out self):
        self.ok = False
        self.words = False
        self.n = 0
        self.at = [0]
        self.cells = List[Int](unsafe_uninit_length=1024)


def _past_saves(nfa: NFA, frm: Int, side: Int) -> Int:
    """Comptime: the first state from `frm` on that is not a SAVE where a group
    begins (`side` 0) or ends (1). A group that begins and ends on the same
    side of the list holds nothing, not the match."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = frm
    while True:
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .save if st.save_slot & 1 == side:
                pass
            case .split if st.out2 < 0:
                pass
            case _:
                return s
        s = st.out1


def _expand(nfa: NFA) -> _Entries:
    """Comptime. Refuses whatever is not a list of strings, none of them empty,
    or a word's edge, a list of strings that begin and end with a word byte, and
    a word's edge; and one that is long (LIST_MAX) or has long strings
    (LIST_MAX_LEN), a loop's too."""
    var res = _Entries()
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = _past_saves(nfa, nfa.start, 0)
    if sp[unsafe_offset=s].kind == NFAStateKind.anchor:
        match sp[unsafe_offset=s].anchor_type:
            case .word_boundary | .word_start | .word_start_half:
                res.words = True
                s = _past_saves(nfa, sp[unsafe_offset=s].out1, 0)
            case _:
                return res^
    # Depth first, a string at a time: the states still to try, each with the
    # length of the string that leads to it and the cell in front of it.
    var room = 6 * n + 64
    var todo_l = List[Int](unsafe_uninit_length=room)
    var todo = Raw(todo_l.unsafe_ptr())
    var top = 3
    todo[unsafe_offset=0] = s
    todo[unsafe_offset=1] = 0
    var text = Array[Int, LIST_MAX_LEN + 1](fill=0)
    var steps = 16 * n + 1024
    var used = 0
    while top > 0:
        top -= 3
        steps -= 1
        if steps < 0 or top + 3 * (2 * LIST_SET_MAX + 1) > room:
            return res^
        s = todo[unsafe_offset=top]
        var got = todo[unsafe_offset=top + 1]
        text.unsafe_get(got) = todo[unsafe_offset=top + 2]
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                if st.out2 >= 0:
                    todo[unsafe_offset=top] = st.out2
                    todo[unsafe_offset=top + 1] = got
                    todo[unsafe_offset=top + 2] = text.unsafe_get(got)
                    top += 3
                todo[unsafe_offset=top] = st.out1
                todo[unsafe_offset=top + 1] = got
                todo[unsafe_offset=top + 2] = text.unsafe_get(got)
                top += 3
            case .char | .charset:
                var set = _state_set(nfa, s)
                var ways = 0
                for j in range(4):
                    var w = set[j]
                    while w != 0:
                        var b = 64 * j + Int(count_trailing_zeros(w))
                        w &= w - 1
                        if j == 1:
                            # A letter in both cases is one way, the small one.
                            if b >= 97 and b <= 122:
                                if (set[1] >> UInt64(b - 96)) & 1 != 0:
                                    continue
                            elif b >= 65 and b <= 90:
                                if (set[1] >> UInt64(b - 32)) & 1 != 0:
                                    b += 32 + _EITHER
                        ways += 1
                        if ways > LIST_SET_MAX or got >= LIST_MAX_LEN:
                            return res^
                        todo[unsafe_offset=top] = st.out1
                        todo[unsafe_offset=top + 1] = got + 1
                        todo[unsafe_offset=top + 2] = b
                        top += 3
            case _:
                # The end of the list: a word's edge, a group that holds the
                # whole match, and nothing else.
                s = _past_saves(nfa, s, 1)
                if res.words:
                    ref edge = sp[unsafe_offset=s]
                    if edge.kind != NFAStateKind.anchor:
                        return res^
                    match edge.anchor_type:
                        case .word_boundary | .word_end | .word_end_half:
                            pass
                        case _:
                            return res^
                    if not (
                        is_word_byte(UInt8(text.unsafe_get(1) & 255))
                        and is_word_byte(UInt8(text.unsafe_get(got) & 255))
                    ):
                        return res^
                    s = _past_saves(nfa, edge.out1, 1)
                if (
                    sp[unsafe_offset=s].kind != NFAStateKind.`match`
                    or got == 0
                    or res.n == LIST_MAX
                ):
                    return res^
                if used + got > len(res.cells):
                    res.cells.resize(unsafe_uninit_length=4 * len(res.cells))
                var out = Raw(res.cells.unsafe_ptr()).unsafe_offset(used)
                for k in range(got):
                    out[unsafe_offset=k] = text.unsafe_get(k + 1)
                used += got
                res.at.append(used)
                res.n += 1
    res.ok = True
    return res^


def least_splits(nfa: NFA) -> Int:
    """Comptime: `(?:foo|bar)[123x]` between two `\\b` is a list of words with
    one SPLIT."""
    return 1 if nfa.has_word_boundary else LIST_SPLITS


def splits_and_last_kind(nfa: NFA) -> SIMD[DType.int, 2]:
    """Comptime: how many SPLITs the pattern has, and the highest
    `NFAStateKind.code()`. What a list of LIST_MIN strings has at least and at
    most is `least_splits` and LIST_KINDS: asked in front of `LiteralList`,
    which a program pays for as soon as it is named."""
    var st = Raw(nfa.states.unsafe_ptr())
    var res = SIMD[DType.int, 2](0)
    for i in range(len(nfa.states)):
        var kind = st[unsafe_offset=i].kind.code()
        res[0] += Int(kind == NFAStateKind.split.code())
        res[1] = max(Int(res[1]), kind)
    return res


def _one_class(
    cells: Raw[Int, _], at: Raw[Int, _], n: Int, least: Int, most: Int
) -> Bool:
    """Comptime: the strings differ at one place only, a class with literals
    beside it (`é|è|ê`). The start plans find that with fewer tests, and its
    DFA is tiny."""
    if least != most:
        return False
    var places = 0
    for j in range(least):
        for i in range(1, n):
            if cells[unsafe_offset=i * least + j] != cells[unsafe_offset=j]:
                places += 1
                break
    return places < 2


def _cells_key(cells: Raw[Int, _], at: Int, size: Int, fold: Bool) -> UInt64:
    """Comptime: `_key` of the text from `at` on."""
    var v = UInt64(0)
    for j in range(size):
        v |= UInt64(cells[unsafe_offset=at + j] & 255) << UInt64(8 * j)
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


def _eight(cells: Raw[Int, _], at: Int, size: Int, mut mask: UInt64) -> UInt64:
    """Comptime: `size` bytes as a word, and the bits that count."""
    var want = UInt64(0)
    mask = 0
    for j in range(size):
        var c = cells[unsafe_offset=at + j]
        var m = 0xDF if c >= _EITHER else 0xFF
        want |= UInt64(c & m) << UInt64(8 * j)
        mask |= UInt64(m) << UInt64(8 * j)
    return want


def _plan_masks(
    cells: Raw[Int, _],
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
            var cell = cells[unsafe_offset=at[unsafe_offset=i] + j]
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
        if k == 1 and offsets > 1:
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
                    var cell = cells[
                        unsafe_offset=at[unsafe_offset=i] + Int(order[j])
                    ]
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
                var cell = cells[
                    unsafe_offset=at[unsafe_offset=i] + Int(order[j])
                ]
                for both in range(1 + cell // _EITHER):
                    var v = (cell & 255) - 32 * both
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
        if plan.words:
            rate *= NOT_IN_WORD
        var cost = _NS_MASK * Float64(k) + rate
        if cost < most:
            most = cost
            masks = out_l^
            plan.k = k
            plan.offs = order
        if rate < _NS_MASK:
            break


def _plan_grams(
    cells: Raw[Int, _],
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
                p *= _cell_freq(fp, cells[unsafe_offset=x])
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
def _load8(input: Span[Byte, _], at: Int) -> UInt64:
    """The eight bytes from `at` < len(input) on, 0 for those behind the
    end."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    if at + 8 <= n:
        return (
            p.unsafe_offset(at).unsafe_bitcast[UInt64]().unsafe_load[width=1]()
        )
    if n >= 8:
        return p.unsafe_offset(n - 8).unsafe_bitcast[UInt64]().unsafe_load[
            width=1
        ]() >> UInt64(8 * (at + 8 - n))
    var v = UInt64(0)
    for k in range(at, n):
        v |= UInt64(input.unsafe_get(k)) << UInt64(8 * (k - at))
    return v


@always_inline
def _word_size(raw: UInt64) -> Int:
    """How many of the eight bytes, from the first on, are in one word."""
    comptime wm = class_masks(WORD_BITS)
    var hit = _class_hit[W=8, kind=wm[0], t0=wm[1], t1=wm[2]](
        bitcast[DType.uint8, 8](raw)
    )
    var out = hit.select(SIMD[DType.uint8, 8](0), SIMD[DType.uint8, 8](0xFF))
    return Int(count_trailing_zeros(bitcast[DType.uint64, 1](out))) >> 3


@always_inline
def list_at[
    P: ListPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int) -> Int:
    """The end of the match at `at` < len(input), or -1: the first string of
    the list that stands there."""
    var raw = _load8(input, at)
    var size0 = P.key
    comptime if P.words:
        if at > 0 and is_word_byte(input.unsafe_get(at - 1)):
            return -1
        size0 = _word_size(raw)
        if size0 == 0:
            return -1
    var h = Int((_key(raw, size0, P.fold) * _MUL) >> UInt64(P.shift))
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
        var fits = size <= left
        comptime if P.words:
            fits = fits and (
                size == left or not is_word_byte(input.unsafe_get(at + size))
            )
        if fits:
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
    P: ListPlan, edge: Bool = P.words
](ptr: Pointer[UInt8, _], tables: Pointer[UInt8, _], base: Int) -> _V:
    """The buckets whose strings may begin at a lane of the chunk at `base`."""
    var p = ptr.unsafe_offset(base)
    var c = _V(255)
    comptime for j in range(P.k):
        c &= _bucket_at[j](
            tables, p.unsafe_offset(Int(P.offs[j])).unsafe_load[width=_W]()
        )
    comptime if edge:
        # (Of the first byte of a text `list_at` asks this.)
        if base > 0:
            comptime wm = class_masks(~WORD_BITS)
            c = _class_hit[kind=wm[0], t0=wm[1], t1=wm[2]](
                p.unsafe_offset(-1).unsafe_load[width=_W]()
            ).select(c, 0)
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
            comptime if fp.buckets == 0 and fp.density <= LIST_FP_BAR:
                base = _skip_far[P, fp](input, tables, base, stop)
            else:
                base = _skip_chunks[P](ptr, tables, base, stop)
            idle = 0
        var c: _V
        if base + _W <= stop:
            c = _places_at[P](ptr, tables, base)
        elif base >= stop:
            return (-1, -1)
        else:
            # The last chunk there is; the lanes in front have been seen.
            var seen = UInt8(base + _W - stop)
            base = stop - _W
            c = (
                iota[DType.uint8, _W]()
                .lt(seen)
                .select(_V(0), _places_at[P](ptr, tables, base))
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
            c |= _places_at[P, edge=False](ptr, tables, base + i * _W)
        if any_nonzero_lane[W=_W](c):
            comptime if not P.words:
                break
            # Whether a word begins there costs as much as the strings did.
            c = 0
            comptime for i in range(4):
                c |= _places_at[P](ptr, tables, base + i * _W)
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
