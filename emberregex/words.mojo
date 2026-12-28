"""Whole words out of a list: the search verbs of
`\\b(?:break|case|continue|...)\\b`, with `(?i)` or without, a group around
the list or none.

With `\\b` on both sides a match is a run of word bytes that is on the list
as a whole, so the text need not go through an automaton with a state per
prefix: 64 bytes become a mask of word bytes, the start and the length of each
word are two bit scans, and one hash of a word's first eight bytes finds the
literal it can be, which one compare confirms. What that costs does not depend
on how many words there are, nor on how the text's words resemble them; the
automaton steps every byte, and overflows at some ninety states.

The list is what the pattern can match (`_expand`): `colou?r`, `(?:cat|dog)s?`
and `[Gg]rey` are two, four and two entries. An entry may be more than one
word (`order by`): it is found by its first one, and the rest is compared.
Entries of one first word are tried in the pattern's order, which is what
leftmost-first asks for, all other words being different matches.

Where words of the list are rare, a scan for their first few bytes passes the
text faster than a look at every word; `Regex._words_next` goes from one to
the other.
"""

from std.bit import count_trailing_zeros

from .ast import AnchorKind
from .class_runs import ByteSet, _block_bits
from .constants import is_word_byte
from .fingerprint import _state_set
from .nfa import NFA, NFAStateKind
from .raw import Raw
from .simd_kernels import ByteBits, WORD_BITS, bits_count
from .static_bytes import filled_string

# Fewer entries than this are left to the literal scans.
comptime WORDS_MIN = 8
comptime WORDS_MAX = 1024
# Bytes of one entry, and entries a set of bytes in it may stand for.
comptime WORDS_MAX_LEN = 64
comptime WORDS_SET_MAX = 4
# Multipliers tried for the hash.
comptime WORDS_TRIES = 12
# (`_expand`: added to the length of a string that a word's edge ended.)
comptime _EDGE = 1 << 16
comptime _FOLD8 = UInt64(0x2020202020202020)
comptime _WORD = ByteSet(WORD_BITS, 255)
# Bytes of a row of the table: see `Words.tables`.
comptime _ROW = 32


struct WordPlan(Copyable, Movable, TrivialRegisterPassable):
    """The numbers of a word list. No pointers inside."""

    var valid: Bool
    var n: Int
    var shift: Int
    """The hash is the top 64 - shift bits of a product with..."""
    var mul: UInt64
    var lens: UInt64
    """Bit L: a first word has L bytes."""
    var most: Int
    """The longest first word."""
    var least: Int
    """The shortest."""
    var rows: Int
    """Where the rows begin, behind the hash table."""
    var pool: Int
    """Where the bytes of the entries longer than eight begin."""

    def __init__(out self):
        self.valid = False
        self.n = 0
        self.shift = 63
        self.mul = 0
        self.lens = 0
        self.most = 0
        self.least = 0
        self.rows = 0
        self.pool = 0


struct Words(Movable):
    """Comptime: the word list of a pattern, or an invalid one."""

    var plan: WordPlan
    var tables: String
    """`1 << (64 - plan.shift)` cells of 16 bits, the row plus one or 0;
    then a row per entry, four words of 64 bits: the first word's first eight
    bytes; 0x20 at those of them that may be of either case; its length, the
    entry's (<< 8), the next row plus one with the same hash (<< 16) and the
    place in the pool (<< 32); 0. Then the pool: an entry's bytes, and as many
    with its 0x20s."""

    def __init__(out self, nfa: NFA, enabled: Bool = True):
        self.plan = WordPlan()
        self.tables = String()
        if not enabled:
            return
        var e = _expand(nfa)
        if not e.ok or e.n < WORDS_MIN:
            return
        var n = e.n
        ref plan = self.plan
        plan.n = n
        plan.least = WORDS_MAX_LEN
        var bp = Raw(e.bytes.unsafe_ptr())
        var fp = Raw(e.fold.unsafe_ptr())
        var at = Raw(e.at.unsafe_ptr())
        # Each entry's key, and how long its first word is.
        var keys_l = List[UInt64](unsafe_uninit_length=n)
        var keys = Raw(keys_l.unsafe_ptr())
        var firsts_l = List[Int](unsafe_uninit_length=n)
        var firsts = Raw(firsts_l.unsafe_ptr())
        var long_bytes = 0
        for i in range(n):
            var from_ = at[unsafe_offset=i]
            var size = at[unsafe_offset=i + 1] - from_
            var w = 0
            while w < size and is_word_byte(UInt8(bp[unsafe_offset=from_ + w])):
                w += 1
            var key = UInt64(0)
            for k in range(min(w, 8)):
                key |= UInt64(bp[unsafe_offset=from_ + k] | 0x20) << UInt64(
                    8 * k
                )
            keys[unsafe_offset=i] = key
            firsts[unsafe_offset=i] = w
            plan.lens |= UInt64(1) << UInt64(w & 63)
            plan.most = max(plan.most, w)
            plan.least = min(plan.least, w)
            if size > 8 or w < size:
                long_bytes += 2 * size
        var bits = 5
        while (1 << bits) < 4 * n:
            bits += 1
        plan.shift = 64 - bits
        # The multiplier with the fewest entries that share a cell.
        var cells_l = List[Int](fill=0, length=1 << bits)
        var cells = Raw(cells_l.unsafe_ptr())
        var mul = UInt64(0x9E3779B97F4A7C15)
        var fewest = n + 1
        for t in range(1, WORDS_TRIES + 1):
            var shared = 0
            for i in range(n):
                var h = Int((keys[unsafe_offset=i] * mul) >> UInt64(plan.shift))
                if cells[unsafe_offset=h] == t:
                    shared += 1
                cells[unsafe_offset=h] = t
            if shared < fewest:
                fewest = shared
                plan.mul = mul
            if shared == 0:
                break
            mul = mul * 6364136223846793005 + 1442695040888963407 | 1
        plan.rows = 2 << bits
        plan.pool = plan.rows + n * _ROW
        self.tables = filled_string(plan.pool + long_bytes + 8, 0)
        var out = self.tables.unsafe_ptr_mut()
        var row_at = out.unsafe_offset(plan.rows).unsafe_bitcast[UInt64]()
        var cell = out.unsafe_bitcast[UInt16]()
        var pool = plan.pool
        # From the back: a chain is then in the pattern's order.
        for j in range(n):
            var i = n - 1 - j
            var from_ = at[unsafe_offset=i]
            var size = at[unsafe_offset=i + 1] - from_
            var w = firsts[unsafe_offset=i]
            var lit = UInt64(0)
            var fold = UInt64(0)
            for k in range(min(w, 8)):
                var s = UInt64(8 * k)
                lit |= UInt64(bp[unsafe_offset=from_ + k]) << s
                fold |= UInt64(fp[unsafe_offset=from_ + k]) << s
            var h = Int(
                (keys[unsafe_offset=i] * plan.mul) >> UInt64(plan.shift)
            )
            var info = (
                UInt64(w)
                | (UInt64(size) << 8)
                | (UInt64(cell[unsafe_offset=h]) << 16)
            )
            if size > 8 or w < size:
                info |= UInt64(pool - plan.pool) << 32
                for k in range(size):
                    out[unsafe_offset=pool + k] = UInt8(
                        bp[unsafe_offset=from_ + k]
                    )
                    out[unsafe_offset=pool + size + k] = UInt8(
                        fp[unsafe_offset=from_ + k]
                    )
                pool += 2 * size
            cell[unsafe_offset=h] = UInt16(i + 1)
            row_at[unsafe_offset=4 * i] = lit
            row_at[unsafe_offset=4 * i + 1] = fold
            row_at[unsafe_offset=4 * i + 2] = info
        plan.valid = True


struct _Entries(Movable):
    """The strings a pattern matches between its two `\\b`, in order."""

    var ok: Bool
    var n: Int
    var at: List[Int]
    """Where each begins in `bytes`, and where the last ends."""
    var bytes: List[Int]
    """A byte that may be of either case is the small one..."""
    var fold: List[Int]
    """...with 0x20 here."""

    def __init__(out self):
        self.ok = False
        self.n = 0
        self.at = List[Int]()
        self.bytes = List[Int]()
        self.fold = List[Int]()


def _past_saves(nfa: NFA, frm: Int, side: Int) -> Int:
    """Comptime: the first state from `frm` on that is not a SAVE where a group
    begins (`side` 0) or ends (1). A group that begins and ends on the same
    side of the list holds nothing, not the match."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = frm
    for _ in range(n):
        if s < 0 or s >= n:
            break
        match sp[unsafe_offset=s].kind:
            case .save if sp[unsafe_offset=s].save_slot & 1 == side:
                s = sp[unsafe_offset=s].out1
            case .split if sp[unsafe_offset=s].out2 < 0:
                s = sp[unsafe_offset=s].out1
            case _:
                break
    return s


def _is_last(nfa: NFA, frm: Int) -> Bool:
    """Comptime: all that can follow is a word's edge and the match."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = _past_saves(nfa, frm, 1)
    if s >= 0 and s < n and sp[unsafe_offset=s].kind == NFAStateKind.anchor:
        s = _past_saves(nfa, sp[unsafe_offset=s].out1, 1)
    return s >= 0 and s < n and sp[unsafe_offset=s].kind == NFAStateKind.`match`


def _expand(nfa: NFA, bare: Bool = False, limit: Int = WORDS_MAX) -> _Entries:
    """Comptime. Refuses whatever is not a word's edge, a list of strings
    that begin and end with a word byte, and a word's edge; and one that is
    long (`limit`) or has long strings (WORDS_MAX_LEN), a loop's too. `bare`:
    a list of any strings but the empty one, and nothing around it
    (literal_list.mojo)."""
    var res = _Entries()
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = _past_saves(nfa, nfa.start, 0)
    if s < 0 or s >= n:
        return res^
    match sp[unsafe_offset=s].kind:
        case .anchor:
            match sp[unsafe_offset=s].anchor_type:
                case .word_boundary | .word_start | .word_start_half if (
                    not bare
                ):
                    s = _past_saves(nfa, sp[unsafe_offset=s].out1, 0)
                case _:
                    return res^
        case _:
            if not bare:
                return res^
    # Depth first, a string at a time: the states still to try, each with the
    # length of the string that leads to it.
    var todo_l = List[Int](unsafe_uninit_length=4 * n + 64)
    var todo = Raw(todo_l.unsafe_ptr())
    var room = (4 * n + 64) // 2 - 3 - WORDS_SET_MAX
    var top = 1
    todo[unsafe_offset=0] = s
    todo[unsafe_offset=1] = 0
    var text_l = List[Int](unsafe_uninit_length=WORDS_MAX_LEN + 1)
    var text = Raw(text_l.unsafe_ptr())
    var fold_l = List[Int](unsafe_uninit_length=WORDS_MAX_LEN + 1)
    var fold = Raw(fold_l.unsafe_ptr())
    var steps = 16 * n + 1024
    res.at.append(0)
    var used = 0
    var room_text = 1024
    res.bytes = List[Int](unsafe_uninit_length=room_text)
    res.fold = List[Int](unsafe_uninit_length=room_text)
    while top > 0:
        top -= 1
        steps -= 1
        if steps < 0 or top > room:
            return res^
        s = todo[unsafe_offset=2 * top]
        var got = todo[unsafe_offset=2 * top + 1]
        if s < 0:
            # A byte of a set, handed on by its state.
            var code = -1 - s
            text[unsafe_offset=got] = (code >> 1) & 255
            fold[unsafe_offset=got] = 0x20 if code & 1 != 0 else 0
            s = code >> 9
            got += 1
        if s >= n:
            return res^
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                todo[unsafe_offset=2 * top] = st.out2
                todo[unsafe_offset=2 * top + 1] = got
                todo[unsafe_offset=2 * top + 2] = st.out1
                todo[unsafe_offset=2 * top + 3] = got
                top += 2
                # (A SPLIT may have one way only.)
                if st.out2 < 0:
                    todo[unsafe_offset=2 * top - 4] = st.out1
                    top -= 1
            case .save:
                # A group holds the whole match, or the pattern is not one of
                # these: opened before the list, or closed behind it.
                if st.save_slot & 1 == 0 or not _is_last(nfa, st.out1):
                    return res^
                todo[unsafe_offset=2 * top] = st.out1
                todo[unsafe_offset=2 * top + 1] = got
                top += 1
            case .char:
                if got >= WORDS_MAX_LEN:
                    return res^
                text[unsafe_offset=got] = Int(st.char_value)
                fold[unsafe_offset=got] = 0
                todo[unsafe_offset=2 * top] = st.out1
                todo[unsafe_offset=2 * top + 1] = got + 1
                top += 1
            case .charset:
                if got >= WORDS_MAX_LEN:
                    return res^
                var set = _state_set(nfa, s)
                var count = bits_count(set)
                if count == 0 or count > 2 * WORDS_SET_MAX:
                    return res^
                # The bytes from the top down, so the lowest is tried first:
                # they are different matches, in whatever order.
                var b = 255
                var ways = 0
                while b >= 0:
                    var w = (set[b >> 6] >> UInt64(b & 63)) & 1
                    if w != 0:
                        var both = (
                            b >= 97
                            and b <= 122
                            and (set[1] >> UInt64(b - 32 - 64)) & 1 != 0
                        )
                        var pair_of = (
                            b >= 65
                            and b <= 90
                            and (set[1] >> UInt64(b + 32 - 64)) & 1 != 0
                        )
                        if not pair_of:
                            ways += 1
                            if ways > WORDS_SET_MAX:
                                return res^
                            todo[unsafe_offset=2 * top] = -1 - (
                                (st.out1 << 9) | (b << 1) | Int(both)
                            )
                            todo[unsafe_offset=2 * top + 1] = got
                            top += 1
                    b -= 1
            case .anchor:
                match st.anchor_type:
                    case .word_boundary | .word_end | .word_end_half:
                        pass
                    case _:
                        return res^
                var e = _past_saves(nfa, st.out1, 1)
                if (
                    bare
                    or e < 0
                    or e >= n
                    or sp[unsafe_offset=e].kind != NFAStateKind.`match`
                    or got == 0
                    or not is_word_byte(UInt8(text[unsafe_offset=0]))
                    or not is_word_byte(UInt8(text[unsafe_offset=got - 1]))
                ):
                    return res^
                todo[unsafe_offset=2 * top] = e
                todo[unsafe_offset=2 * top + 1] = got + _EDGE
                top += 1
            case .`match`:
                # Reached through a word's edge, or no string has one.
                if (got >= _EDGE) == bare or got == 0 or res.n == limit:
                    return res^
                got &= _EDGE - 1
                if used + got > room_text:
                    room_text = 4 * room_text
                    res.bytes.resize(unsafe_uninit_length=room_text)
                    res.fold.resize(unsafe_uninit_length=room_text)
                var bp = Raw(res.bytes.unsafe_ptr()).unsafe_offset(used)
                var fp = Raw(res.fold.unsafe_ptr()).unsafe_offset(used)
                for k in range(got):
                    bp[unsafe_offset=k] = text[unsafe_offset=k]
                    fp[unsafe_offset=k] = fold[unsafe_offset=k]
                used += got
                res.at.append(used)
                res.n += 1
            case _:
                return res^
    res.ok = True
    return res^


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
def word_at[
    P: WordPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int, size: Int) -> Int:
    """The end of the match at the word of `size` bytes at `at`, or -1."""
    var raw = _load8(input, at)
    if size < 8:
        raw &= (UInt64(1) << UInt64(8 * size)) - 1
    # (Every byte left of the word stays 0 in both.)
    var low = _FOLD8
    if size < 8:
        low >>= UInt64(64 - 8 * size)
    var key = raw | low
    var h = Int((key * P.mul) >> UInt64(P.shift))
    var row = Int(tables.unsafe_bitcast[UInt16]()[unsafe_offset=h])
    if row == 0:
        return -1
    return _word_rows[P](input, tables, at, size, raw, row)


@always_inline
def _word_rows[
    P: WordPlan
](
    input: Span[Byte, _],
    tables: Pointer[UInt8, _],
    at: Int,
    size: Int,
    raw: UInt64,
    first: Int,
) -> Int:
    var rows = tables.unsafe_offset(P.rows).unsafe_bitcast[UInt64]()
    var row = first
    while True:
        var r = rows.unsafe_offset(4 * (row - 1))
        var info = r[unsafe_offset=2]
        if (raw | r[unsafe_offset=1]) == r[unsafe_offset=0] and Int(
            info & 255
        ) == size:
            var all = Int((info >> 8) & 255)
            if all <= 8 and all == size:
                return at + all
            if _rest_holds[P](input, tables, at, all, Int(info >> 32)):
                return at + all
        row = Int((info >> 16) & 0xFFFF)
        if row == 0:
            return -1


@no_inline
def _rest_holds[
    P: WordPlan
](
    input: Span[Byte, _],
    tables: Pointer[UInt8, _],
    at: Int,
    all: Int,
    pool: Int,
) -> Bool:
    """The entry of `all` bytes at `pool` stands at `at`, and a word ends
    behind it."""
    var end = at + all
    if end > len(input):
        return False
    var lit = tables.unsafe_offset(P.pool + pool)
    for k in range(all):
        if input.unsafe_get(at + k) | lit[unsafe_offset=all + k] != (
            lit[unsafe_offset=k]
        ):
            return False
    return end == len(input) or not is_word_byte(input.unsafe_get(end))


@always_inline
def words_find[
    P: WordPlan
](
    input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int, upto: Int
) -> Tuple[Int, Int]:
    """The first match that begins in `[start, upto)`, or (-1, q): none
    does, nor before q."""
    var n = len(input)
    var base = start
    var inside = UInt64(
        start > 0 and start <= n and is_word_byte(input.unsafe_get(start - 1))
    )
    while base < n and base < upto:
        var word = _block_bits[_WORD](input, base)[0]
        var starts = word & ~((word << 1) | inside)
        comptime if P.least >= 3:
            starts &= (word >> 1) | (UInt64(1) << 63)
            starts &= (word >> 2) | (UInt64(3) << 62)
        while starts != 0:
            var s = Int(count_trailing_zeros(starts))
            starts &= starts - 1
            var at = base + s
            var size = Int(count_trailing_zeros(~(word >> UInt64(s))))
            if s + size == 64:
                # It goes on in the next block; no further than it can match.
                while (
                    at + size < n
                    and size <= P.most
                    and is_word_byte(input.unsafe_get(at + size))
                ):
                    size += 1
            if size <= P.most and (P.lens >> UInt64(size & 63)) & 1 != 0:
                var end = word_at[P](input, tables, at, size)
                if end >= 0:
                    return (at, end)
        inside = word >> 63
        base += 64
    return (-1, base)


@always_inline
def word_from[
    P: WordPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int) -> Int:
    """The end of the match that begins at `at`, or -1."""
    var n = len(input)
    if at >= n or (at > 0 and is_word_byte(input.unsafe_get(at - 1))):
        return -1
    var size = 0
    while (
        size <= P.most
        and at + size < n
        and is_word_byte(input.unsafe_get(at + size))
    ):
        size += 1
    if size > P.most or (P.lens >> UInt64(size & 63)) & 1 == 0:
        return -1
    return word_at[P](input, tables, at, size)
