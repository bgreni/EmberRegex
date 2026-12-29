"""UTF-8 mode: codepoint ranges compiled to byte-sequence automata.

Every engine in this library is byte-oriented, which is what makes the
DFA tables and the SIMD kernels work at all. UTF-8 mode does not change
that — it changes what the *compiler* emits. A codepoint range becomes an
alternation of byte-range SEQUENCES, so `[α-ω]` is one automaton over
bytes rather than a byte class that would happily match a lone
continuation byte.

    [α-ω]  ->  CE B1-BF          (U+03B1 .. U+03BF)
            |  CF 80-89          (U+03C0 .. U+03C9)

The splitter is the standard one (as in Rust's `utf8-ranges`): recurse
until the range's encoded length is fixed and every trailing byte spans
its full `80-BF`, then emit one sequence of byte ranges per piece.

Without this, `[α]` compiles to "either UTF-8 byte of α", which matches a
lone continuation byte mid-character. With it, `(?u)`
patterns are codepoint-correct while the engines stay byte-level.
"""

from .raw import Raw, span_cut
from .case_tables import (
    CASE_CHAR0,
    CASE_CPS,
    CASE_FOLD_KEYS,
    CASE_FOLD_VALS,
    CASE_NCPS,
    CASE_NFOLD,
    CASE_NORBITS,
    CASE_ORBIT_MEMBERS,
    CASE_ORBIT_OF,
    CASE_ORBIT_START,
    CASE_W,
)
from .constants import is_word_byte
from .result import byte_char, string_of
from .static_bytes import filled_string, static_bytes, table_bytes

# Largest codepoint encodable in n bytes.
comptime _MAX1 = 0x7F
comptime _MAX2 = 0x7FF
comptime _MAX3 = 0xFFFF
comptime _MAX4 = 0x10FFFF


def utf8_encoded_len(cp: Int) -> Int:
    if cp <= _MAX1:
        return 1
    if cp <= _MAX2:
        return 2
    if cp <= _MAX3:
        return 3
    return 4


def utf8_encode(cp: Int) -> List[Int]:
    """The UTF-8 bytes of one codepoint."""
    var out = List[Int]()
    if cp <= _MAX1:
        out.append(cp)
    elif cp <= _MAX2:
        out.append(0xC0 | (cp >> 6))
        out.append(0x80 | (cp & 0x3F))
    elif cp <= _MAX3:
        out.append(0xE0 | (cp >> 12))
        out.append(0x80 | ((cp >> 6) & 0x3F))
        out.append(0x80 | (cp & 0x3F))
    else:
        out.append(0xF0 | (cp >> 18))
        out.append(0x80 | ((cp >> 12) & 0x3F))
        out.append(0x80 | ((cp >> 6) & 0x3F))
        out.append(0x80 | (cp & 0x3F))
    return out^


comptime _SURROGATE_LO = 0xD800
comptime _SURROGATE_HI = 0xDFFF


comptime UTF8_SEQ_WORDS = 2
"""Ints per sequence in a `Utf8SeqTable`: 4 byte positions, 2 per word."""

comptime UTF8_SEQ_LEN_SHIFT = 32
"""Bit offset of the sequence length inside EITHER of its words."""


struct Utf8SeqTable(Movable):
    """Byte-range sequences for a whole set of codepoint ranges, packed
    two Ints per sequence.

    Sequence `i` owns `words[2*i]` and `words[2*i + 1]`. Byte position
    `p` lives in `words[2*i + (p >> 1)]` at bit `16 * (p & 1)`: the
    position's low byte in the low 8 bits of that half, its high byte in
    the next 8. Bits 32-34 of BOTH words carry the sequence's byte length
    (1-4), so a single load answers both "what byte range applies here"
    and "does the sequence continue past here".

    Packed rather than a byte array plus an offset table because a
    comptime List element access costs ~60 us against ~1 us for a shift,
    and the trie builder reads a sequence's byte range at a position once
    per worklist task — this makes that ONE load instead of three
    (offset, low byte, high byte).
    """

    var words: List[Int]
    var count: Int

    def __init__(out self, var words: List[Int], count: Int):
        self.words = words^
        self.count = count


def utf8_seq_table(ranges: List[Int]) -> Utf8SeqTable:
    """Byte-range sequences covering flat codepoint range pairs `ranges`.

    Sequences are emitted in ascending codepoint (and therefore byte)
    order, which the trie builder's run-bucketing fast path relies on.

    The splitter recurses until the range's encoded length is fixed and
    every trailing byte spans its full `80-BF`, then emits one sequence
    per piece. Run ITERATIVELY with an explicit worklist, over ALL the
    ranges in one call, writing bytes straight into the flat buffers:
    the recursive form threaded the growing output list through every
    call, and the comptime interpreter copies aggregate arguments per
    call — over the ~700 ranges of a `\\p{L}` that cost seconds of compile
    time. Emitting a per-sequence `List` and returning a
    `List[List[Int]]` per range (the previous shape) cost the same bytes
    five separate List touches apiece; here a whole sequence is two
    appends.
    """
    var words = List[Int]()
    var nseq = 0

    # Pending ranges, processed LIFO; children push right-half first so
    # the left half is handled next (in-order emission). The stack is
    # empty again at the end of every range, so one allocation serves all
    # of them.
    var stk_lo = List[Int]()
    var stk_hi = List[Int]()

    for ri in range(len(ranges) // 2):
        var a = ranges[2 * ri]
        var b = ranges[2 * ri + 1]
        if a < 0:
            a = 0
        if b > _MAX4:
            b = _MAX4
        if a > b:
            continue

        # Surrogates are not Unicode scalar values and have no UTF-8
        # encoding. Emitting them anyway would build an automaton
        # accepting ED A0 80 and friends — ill-formed UTF-8 that no valid
        # input contains. Ranges that straddle the surrogate block
        # (`\\p{Any}`, `\\p{C}`, `.` under DOTALL) get the block cut out.
        if a <= _SURROGATE_HI and b >= _SURROGATE_LO:
            if b > _SURROGATE_HI:
                stk_lo.append(_SURROGATE_HI + 1)
                stk_hi.append(b)
            if a < _SURROGATE_LO:
                stk_lo.append(a)
                stk_hi.append(_SURROGATE_LO - 1)
        else:
            stk_lo.append(a)
            stk_hi.append(b)

        while len(stk_lo) > 0:
            var l = stk_lo.pop()
            var h = stk_hi.pop()
            assert l <= h, "a split that leaves nothing"
            # 1. Split where the encoded length changes. Written out
            # rather than looped over a `[_MAX1, _MAX2, _MAX3]` literal:
            # the comptime interpreter rebuilds that list on every
            # iteration of this loop, and it runs ~1000 times for a
            # `\\p{L}`.
            var did_split = False
            if l <= _MAX1 and _MAX1 < h:
                stk_lo.append(_MAX1 + 1)
                stk_hi.append(h)
                stk_lo.append(l)
                stk_hi.append(_MAX1)
                did_split = True
            elif l <= _MAX2 and _MAX2 < h:
                stk_lo.append(_MAX2 + 1)
                stk_hi.append(h)
                stk_lo.append(l)
                stk_hi.append(_MAX2)
                did_split = True
            elif l <= _MAX3 and _MAX3 < h:
                stk_lo.append(_MAX3 + 1)
                stk_hi.append(h)
                stk_lo.append(l)
                stk_hi.append(_MAX3)
                did_split = True
            if did_split:
                continue
            # 2. Same length: split until every trailing 6-bit group
            # spans fully.
            var n = utf8_encoded_len(l)
            for i in range(1, n):
                var mask = (1 << (6 * i)) - 1
                if (l & ~mask) != (h & ~mask):
                    if (l & mask) != 0:
                        stk_lo.append((l | mask) + 1)
                        stk_hi.append(h)
                        stk_lo.append(l)
                        stk_hi.append(l | mask)
                        did_split = True
                        break
                    if (h & mask) != mask:
                        stk_lo.append(h & ~mask)
                        stk_hi.append(h)
                        stk_lo.append(l)
                        stk_hi.append((h & ~mask) - 1)
                        did_split = True
                        break
            if did_split:
                continue
            # 3. Emit one sequence for a range whose ends encode to the
            # same length and align on every trailing byte. The bytes are
            # the same ones `utf8_encode` produces, interleaved
            # (lo0, hi0, lo1, hi1, …) — computed inline and packed
            # straight into the two words, so no per-piece List is built
            # just to be read back once.
            var tag = n << UTF8_SEQ_LEN_SHIFT
            if n == 1:
                words.append(tag | l | (h << 8))
                words.append(tag)
            elif n == 2:
                words.append(
                    tag
                    | (0xC0 | (l >> 6))
                    | ((0xC0 | (h >> 6)) << 8)
                    | ((0x80 | (l & 0x3F)) << 16)
                    | ((0x80 | (h & 0x3F)) << 24)
                )
                words.append(tag)
            elif n == 3:
                words.append(
                    tag
                    | (0xE0 | (l >> 12))
                    | ((0xE0 | (h >> 12)) << 8)
                    | ((0x80 | ((l >> 6) & 0x3F)) << 16)
                    | ((0x80 | ((h >> 6) & 0x3F)) << 24)
                )
                words.append(
                    tag | (0x80 | (l & 0x3F)) | ((0x80 | (h & 0x3F)) << 8)
                )
            else:
                words.append(
                    tag
                    | (0xF0 | (l >> 18))
                    | ((0xF0 | (h >> 18)) << 8)
                    | ((0x80 | ((l >> 12) & 0x3F)) << 16)
                    | ((0x80 | ((h >> 12) & 0x3F)) << 24)
                )
                words.append(
                    tag
                    | (0x80 | ((l >> 6) & 0x3F))
                    | ((0x80 | ((h >> 6) & 0x3F)) << 8)
                    | ((0x80 | (l & 0x3F)) << 16)
                    | ((0x80 | (h & 0x3F)) << 24)
                )
            nseq += 1

    return Utf8SeqTable(words^, nseq)


def utf8_ranges(lo: Int, hi: Int) -> List[List[Int]]:
    """Byte-range sequences covering the codepoint range `[lo, hi]`.

    Each entry is `[b0_lo, b0_hi, b1_lo, b1_hi, …]` — one byte-range pair
    per position, all positions of one entry having the same length.

    The nested-list shape a caller reads once; `utf8_seq_table` is the
    flat form the NFA builder uses.
    """
    var one = List[Int]()
    one.append(lo)
    one.append(hi)
    var tbl = utf8_seq_table(one)
    var out = List[List[Int]]()
    for i in range(tbl.count):
        var n = (tbl.words[UTF8_SEQ_WORDS * i] >> UTF8_SEQ_LEN_SHIFT) & 7
        var seq = List[Int]()
        for p in range(n):
            var w = tbl.words[UTF8_SEQ_WORDS * i + (p >> 1)]
            var sh = 16 * (p & 1)
            seq.append((w >> sh) & 0xFF)
            seq.append((w >> (sh + 8)) & 0xFF)
        out.append(seq^)
    return out^


# --- Unicode properties ------------------------------------------------------
#
# The range data lives in the generated `unicode_tables` module (see
# tools/gen_unicode_tables.py). It used to be a hand-written table, which
# was wrong in the worst way: `\\p{Lu}` listed 12 of Unicode's 655 ranges,
# so it silently failed to match most uppercase letters instead of
# reporting that it could not.
#
# The module is two string literals — a sorted name index and the encoded
# tables — read here through raw pointers and decoded one table at a time.
# As `comptime List[Int]` tables (their previous form) all 84 were
# evaluated by every build that reached the parser, ~0.2 s whether or not
# the pattern named a property; a literal costs nothing until it is read.

from .unicode_tables import UNICODE_DATA, UNICODE_NAMES


def _loose_name(b: Span[Byte, _], lo: Int, hi: Int) -> String:
    """Loose form of the property name `b[lo:hi]` (UAX #44 LM3, the rule
    UTS #18 asks for): ASCII lowercase, with spaces, hyphens and
    underscores dropped — `Lowercase_Letter`, `lowercase letter` and
    `LOWERCASELETTER` are one name."""
    var out = String("")
    for i in range(lo, hi):
        var c = Int(b[i])
        if c == 0x20 or c == 0x2D or c == 0x5F or (c >= 0x09 and c <= 0x0D):
            continue
        if c >= 0x41 and c <= 0x5A:
            c += 32
        out += byte_char(Byte(c))
    return out^


def _unicode_hex(p: Raw[Byte, _], mut at: Int) -> Int:
    """The hex number at `p[at]`; `at` ends on the byte after it."""
    var v = 0
    while True:
        var c = Int(p[unsafe_offset=at])
        if c >= 0x30 and c <= 0x39:
            v = v * 16 + c - 0x30
        elif c >= 0x61 and c <= 0x66:
            v = v * 16 + c - 0x61 + 10
        else:
            return v
        at += 1


def _unicode_table(ns: String, name: String, mut ok: Bool) -> List[Int]:
    """Ranges of the table named `ns + name` in `UNICODE_NAMES`: `ns` is
    the namespace letter (g General_Category, s Script, x
    Script_Extensions, b Block, p binary property or shorthand, z a set
    that no property name reaches), `name` a loose name. `ok` says whether
    there is one.

    A binary search over the sorted `<key>=<offset>,<ranges>` lines by
    byte position (a probe backs up to its line start), then one pass
    over the table's base-32 varints: two per range, the gap from the
    previous range's end and the range's length - 1."""
    var names = UNICODE_NAMES
    var np = Raw(names.unsafe_ptr())
    var key = ns + name
    var kp = Raw(key.unsafe_ptr())
    var klen = key.byte_length()
    var lo = 0
    var hi = names.byte_length()
    ok = False
    while lo < hi:
        var s = (lo + hi) // 2
        while s > lo and Int(np[unsafe_offset=s - 1]) != 0x0A:
            s -= 1
        # Compare `key` with the line's key, which ends at its '='.
        var i = 0
        var order = -1  # a proper prefix of the line's key sorts first
        while True:
            var c = Int(np[unsafe_offset=s + i])
            if c == 0x3D:
                order = 0 if i == klen else 1
                break
            if i == klen:
                break
            var k = Int(kp[unsafe_offset=i])
            if k != c:
                order = -1 if k < c else 1
                break
            i += 1
        if order < 0:
            hi = s
        elif order > 0:
            var e = s + i
            while Int(np[unsafe_offset=e]) != 0x0A:
                e += 1
            lo = e + 1
        else:
            var at = s + i + 1
            var off = _unicode_hex(np, at)
            at += 1  # ','
            var count = _unicode_hex(np, at)
            ok = True
            var out = List[Int](unsafe_uninit_length=2 * count)
            var po = Raw(out.unsafe_ptr())
            var data = UNICODE_DATA
            var dp = Raw(data.unsafe_ptr())
            var end = -1
            for j in range(2 * count):
                var v = 0
                var shift = 0
                while True:
                    var d = Int(dp[unsafe_offset=off]) - 0x3F
                    off += 1
                    v |= (d & 31) << shift
                    if d < 32:
                        break
                    shift += 5
                # Even: gap to this range's start. Odd: its length - 1.
                end += v + 1 - (j & 1)
                po[unsafe_offset=j] = end
            return out^
    return List[Int]()


def unicode_property_names() -> List[String]:
    """Every name in the tables as a `\\p{...}` body that resolves to it
    alone: `gc=lu`, `sc=greek`, `scx=greek`, `blk=basiclatin`,
    `alphabetic=y`. Names are loose (lower case, no separators); aliases
    are listed beside the names they alias."""
    var out = List[String]()
    var names = String(UNICODE_NAMES)
    for line in names.split("\n"):
        var b = line.as_bytes()
        if len(b) == 0:
            continue
        var eq = 1
        while b[eq] != 0x3D:
            eq += 1
        var name = string_of(span_cut(b, 1, eq))
        var ns = Int(b[0])
        if ns == 0x67:
            out.append("gc=" + name)
        elif ns == 0x73:
            out.append("sc=" + name)
        elif ns == 0x78:
            out.append("scx=" + name)
        elif ns == 0x62:
            out.append("blk=" + name)
        elif ns == 0x70:
            out.append(name + "=y")
    return out^


def _property_unqualified(
    value: String, blocks: Bool, mut ok: Bool
) -> List[Int]:
    """A name with no key: a general category, else a script, else a binary
    property or shorthand, else (when `blocks`) a block — so `Greek` is the
    script and `InGreek` the block, and `VS` and `IDC`, which name a
    property and a block both, are the properties, as in Rust."""
    var out = _unicode_table("g", value, ok)
    if not ok:
        out = _unicode_table("s", value, ok)
    if not ok:
        out = _unicode_table("p", value, ok)
    if not ok and blocks:
        out = _unicode_table("b", value, ok)
    return out^


def _property_value(key: String, value: String, mut ok: Bool) -> List[Int]:
    """Ranges for loose `value` of the property loose `key` names."""
    if key == "gc" or key == "generalcategory":
        return _unicode_table("g", value, ok)
    if key == "sc" or key == "script":
        return _unicode_table("s", value, ok)
    if key == "scx" or key == "scriptextensions":
        return _unicode_table("x", value, ok)
    if key == "blk" or key == "block":
        return _unicode_table("b", value, ok)
    # A binary property, with the value saying which side is meant.
    var yes = value == "yes" or value == "y" or value == "true" or value == "t"
    var no = value == "no" or value == "n" or value == "false" or value == "f"
    if not yes and not no:
        ok = False
        return List[Int]()
    var out = _unicode_table("p", key, ok)
    if ok and no:
        out = negate_ranges(out)
    return out^


def unicode_property(name: String, mut ok: Bool) -> List[Int]:
    """Comptime: codepoint ranges (flat lo,hi pairs) for `\\p{name}`.

        name := ['^'] [key ('=' | ':')] value

    Names match loosely (`_loose_name`). Without a key, `value` is tried
    as a General_Category value (short code, long name or alias: `L`,
    `Letter`, `Lowercase_Letter`, `LC` / `L&`, `Assigned`), then a script
    (`Greek`, `Grek`, `Common`), then a binary property (`Alphabetic`
    or `Alpha`, `Emoji`, `XID_Start`, ...) or one of this library's
    shorthands (`Alnum Word`), then a block (`Basic_Latin`). A name
    unknown that way is retried without a
    leading `Is` (category, script, binary property) and then without a
    leading `In` (block). With a key the lookup is that property's alone:
    `gc` / `General_Category`, `sc` / `Script`, `scx` /
    `Script_Extensions`, `blk` / `Block`, or a binary property with the
    value `Yes` / `No` (`Y N True T False F`). A leading `^` complements
    the result. `ok` is False for an unknown name.

    `Cn` (unassigned) is available and IS part of `C`, which is how
    Unicode defines it — leaving it out would make `\\P{C}` match every
    unassigned codepoint.
    """
    var b = name.as_bytes()
    var start = 0
    var n = len(b)
    while start < n and b[start] == 0x20:
        start += 1
    var negate = start < n and b[start] == 0x5E  # '^'
    if negate:
        start += 1
    var sep = -1
    for i in range(start, n):
        if b[i] == 0x3D or b[i] == 0x3A:  # '=' ':'
            sep = i
            break
    var out = List[Int]()
    if sep >= 0:
        var key = _loose_name(b, start, sep)
        var value = _loose_name(b, sep + 1, n)
        ok = False
        if key != "" and value != "":
            out = _property_value(key, value, ok)
    else:
        var value = _loose_name(b, start, n)
        out = _property_unqualified(value, True, ok)
        if not ok and value.startswith("is"):
            out = _property_unqualified(
                string_of(value.as_bytes()[2:]), False, ok
            )
        if not ok and value.startswith("in"):
            out = _unicode_table("b", string_of(value.as_bytes()[2:]), ok)
    if ok and negate:
        out = negate_ranges(out)
    return out^


def negate_ranges(ranges: List[Int]) -> List[Int]:
    """Complement a sorted-by-construction range list over the whole
    codepoint space. Input pairs may overlap; they are normalised first.
    """
    # Normalise: collect, sort by lo, merge.
    var n = len(ranges) // 2
    var los = List[Int]()
    var his = List[Int]()
    for i in range(n):
        los.append(ranges[2 * i])
        his.append(ranges[2 * i + 1])
    # Insertion sort, with the already-in-order case costing ONE comptime
    # element access instead of five. The property tables are sorted and
    # disjoint by construction (test_unicode_tables pins that for all 84),
    # so every `\p{...}` takes the skip on every element; the original
    # wrote `kl`/`kh` straight back over themselves 683 times for a
    # `\p{L}`, and a comptime access is ~61 us. `prev` stays valid across
    # an insertion: los[0..i] ends sorted, and `cur < prev` means its new
    # maximum is still `prev`.
    var prev = los[0] if n > 0 else 0
    for i in range(1, n):
        var cur = los[i]
        if cur >= prev:
            prev = cur
            continue
        var kh = his[i]
        var j = i - 1
        while j >= 0 and los[j] > cur:
            los[j + 1] = los[j]
            his[j + 1] = his[j]
            j -= 1
        los[j + 1] = cur
        his[j + 1] = kh
    var out = List[Int]()
    var cursor = 0
    for i in range(n):
        if los[i] > cursor:
            out.append(cursor)
            out.append(los[i] - 1)
        if his[i] + 1 > cursor:
            cursor = his[i] + 1
    if cursor <= 0x10FFFF:
        out.append(cursor)
        out.append(0x10FFFF)
    return out^


comptime RANGES_UNION = 0b1110
comptime RANGES_INTERSECT = 0b1000
comptime RANGES_SUBTRACT = 0b0010
comptime RANGES_SYMDIFF = 0b0110
"""Truth tables for `ranges_combine`: bit `in_a | in_b << 1` says whether a
codepoint with that membership is in the result."""


@no_inline
def ranges_combine(a: List[Int], b: List[Int], op: Int) -> List[Int]:
    """One set operation (`RANGES_*`) on two range lists, each flat
    (lo, hi) pairs sorted and disjoint; so is the result, with touching
    ranges merged.

    One sweep over the boundaries of both lists, through raw pointers:
    the comptime interpreter charges ~0.5 us for a pointer read and
    35-70 us for a List element, and a class that unites `\\p{L}` with
    anything walks 1400 of them. (Concatenating and sorting instead
    shifts the whole list once per out-of-order pair.)"""
    var na = len(a)
    var nb = len(b)
    # Every output bound is an input bound, so `na + nb` slots hold it.
    var out = List[Int](unsafe_uninit_length=na + nb)
    var po = Raw(out.unsafe_ptr())
    var pa = Raw(a.unsafe_ptr())
    var pb = Raw(b.unsafe_ptr())
    var n = 0
    var ia = 0
    var ib = 0
    # Boundary `i` of a list is the start `lo` (even i) or the
    # one-past-the-end `hi + 1` (odd i), so an odd index means "inside".
    comptime DONE = 0x110001
    var xa = pa[unsafe_offset=0] if na > 0 else DONE
    var xb = pb[unsafe_offset=0] if nb > 0 else DONE
    var inside = False
    while ia < na or ib < nb:
        var x = xa if xa < xb else xb
        while xa == x:
            ia += 1
            xa = pa[unsafe_offset=ia] + (ia & 1) if ia < na else DONE
        while xb == x:
            ib += 1
            xb = pb[unsafe_offset=ib] + (ib & 1) if ib < nb else DONE
        var now = ((op >> ((ia & 1) | ((ib & 1) << 1))) & 1) != 0
        if now != inside:
            po[unsafe_offset=n] = x if now else x - 1
            n += 1
            inside = now
    out.shrink(n)
    return out^


def _case_vec(t: StringSpan[_]) -> SIMD[DType.int32, CASE_W]:
    """A case table (three planes of 6 bits per entry, see
    tools/gen_case_tables.py) as one vector."""
    var p = Raw(t.unsafe_ptr())
    var v = SIMD[DType.int32, CASE_W](0)
    for plane in range(3):
        var bits = Pointer(to=p[unsafe_offset=plane * CASE_W]).unsafe_load[
            width=CASE_W
        ]()
        v = (v << 6) | (bits - CASE_CHAR0).cast[DType.int32]()
    return v


def _case_bytes(t: StringSpan[_], n: Int) -> String:
    """The first `n` entries of a case table as little-endian Int32 bytes,
    for the binary search the backreference walkers run on static data."""
    var v = _case_vec(t)
    var out = filled_string(n * 4, 0)
    var p = out.unsafe_ptr_mut().unsafe_bitcast[Int32]()
    for i in range(n):
        p[unsafe_offset=i] = v[i]
    return out^


struct _CaseTable(TrivialRegisterPassable):
    """A case table read entry by entry out of its literal. As a vector in a
    module-level `comptime` it would be evaluated for every program that has a
    pattern at all, `(?iu)` or not."""

    var planes: Raw[UInt8, ImmStaticOrigin]

    @always_inline
    def __init__(out self, t: StaticString):
        self.planes = Raw(t.unsafe_ptr())

    @always_inline
    def __getitem__(self, i: Int) -> Int:
        var a = Int(self.planes[unsafe_offset=i])
        var b = Int(self.planes[unsafe_offset=CASE_W + i])
        var c = Int(self.planes[unsafe_offset=2 * CASE_W + i])
        return (a << 12) + (b << 6) + c - CASE_CHAR0 * 4161


def _case_index(cps: _CaseTable, cp: Int, start: Int) -> Int:
    """First index `>= start` of the ascending case codepoints whose value
    is `>= cp` (`CASE_NCPS` when there is none)."""
    var lo = start
    var hi = CASE_NCPS
    while lo < hi:
        var mid = (lo + hi) // 2
        if cps[mid] < cp:
            lo = mid + 1
        else:
            hi = mid
    return lo


@no_inline
def case_orbit(cp: Int) -> List[Int]:
    """Comptime: the codepoints `(?iu)` matches for literal `cp`, ascending —
    those with its simple case folding, as in Rust's regex
    (case_tables.mojo), or `[cp]` when `cp` is uncased."""
    var cps = _CaseTable(CASE_CPS)
    var i = _case_index(cps, cp, 0)
    if i == CASE_NCPS or cps[i] != cp:
        return [cp]
    var starts = _CaseTable(CASE_ORBIT_START)
    var members = _CaseTable(CASE_ORBIT_MEMBERS)
    var oid = _CaseTable(CASE_ORBIT_OF)[i]
    var out = List[Int]()
    for k in range(starts[oid], starts[oid + 1]):
        out.append(members[k])
    return out^


@no_inline
def normalize_ranges(ranges: List[Int]) -> List[Int]:
    """Flat (lo, hi) pairs sorted by `lo`, overlapping and adjacent pairs
    merged. Already-sorted input (every property table) costs one element
    access per pair on the sort, and a list that is normal already (those
    tables are) only a look at it."""
    var n = len(ranges) // 2
    var rp = Raw(ranges.unsafe_ptr())
    var normal = True
    for i in range(2, 2 * n, 2):
        if rp[unsafe_offset=i] <= rp[unsafe_offset=i - 1] + 1:
            normal = False
            break
    if normal:
        return ranges.copy()
    var los = List[Int]()
    var his = List[Int]()
    for i in range(n):
        los.append(ranges[2 * i])
        his.append(ranges[2 * i + 1])
    var prev = los[0] if n > 0 else 0
    for i in range(1, n):
        var cur = los[i]
        if cur >= prev:
            prev = cur
            continue
        var kh = his[i]
        var j = i - 1
        while j >= 0 and los[j] > cur:
            los[j + 1] = los[j]
            his[j + 1] = his[j]
            j -= 1
        los[j + 1] = cur
        his[j + 1] = kh
    var out = List[Int]()
    for i in range(n):
        if len(out) > 0 and los[i] <= out[len(out) - 1] + 1:
            if his[i] > out[len(out) - 1]:
                out[len(out) - 1] = his[i]
        else:
            out.append(los[i])
            out.append(his[i])
    return out^


@no_inline
def case_fold_ranges(ranges: List[Int]) -> List[Int]:
    """Comptime: `ranges` closed under simple case folding (`case_orbit`),
    sorted and merged — what a `(?iu)` class matches before negation.

    Two linear passes instead of a sort: pass 1 walks the (ascending)
    orbit codepoints that fall in the class and marks their orbits; pass 2
    lists the marked orbits' members in ascending order — by gathering
    them when few orbits were hit, by one walk of the table otherwise.
    """
    var norm = normalize_ranges(ranges)
    var cps = _CaseTable(CASE_CPS)
    var orbit_of = _CaseTable(CASE_ORBIT_OF)
    var hit = List[Bool](length=CASE_NORBITS, fill=False)
    var hit_ids = List[Int]()
    var i = 0
    for r in range(len(norm) // 2):
        i = _case_index(cps, norm[2 * r], i)
        var hi = norm[2 * r + 1]
        while i < CASE_NCPS and cps[i] <= hi:
            var o = orbit_of[i]
            if not hit[o]:
                hit[o] = True
                hit_ids.append(o)
            i += 1
    if len(hit_ids) == 0:
        return norm^

    var added = List[Int]()
    if len(hit_ids) <= 32:
        var starts = _CaseTable(CASE_ORBIT_START)
        var members = _CaseTable(CASE_ORBIT_MEMBERS)
        for o in hit_ids:
            for k in range(starts[o], starts[o + 1]):
                var v = members[k]
                var j = len(added)
                added.append(v)
                while j > 0 and added[j - 1] > v:
                    added[j] = added[j - 1]
                    j -= 1
                added[j] = v
    else:
        for j in range(CASE_NCPS):
            if hit[orbit_of[j]]:
                added.append(cps[j])

    # Merge the class ranges with the (ascending) orbit members.
    var both = List[Int]()
    var a = 0
    var b = 0
    while a < len(norm) or b < len(added):
        var lo: Int
        var hi: Int
        if b == len(added) or (a < len(norm) and norm[a] <= added[b]):
            lo = norm[a]
            hi = norm[a + 1]
            a += 2
        else:
            lo = added[b]
            hi = lo
            b += 1
        if len(both) > 0 and lo <= both[len(both) - 1] + 1:
            if hi > both[len(both) - 1]:
                both[len(both) - 1] = hi
        else:
            both.append(lo)
            both.append(hi)
    return both^


# --- runtime: `(?iu)` backreferences ----------------------------------------

comptime _FOLD_KEYS_S = _case_bytes(CASE_FOLD_KEYS, CASE_NFOLD)
comptime _FOLD_VALS_S = _case_bytes(CASE_FOLD_VALS, CASE_NFOLD)


def _simple_fold(cp: Int) -> Int:
    """The simple case folding of `cp`: one and the same codepoint for all
    of `case_orbit(cp)`."""
    if cp < 0x80:
        return cp + 32 if cp >= 0x41 and cp <= 0x5A else cp
    var keys = static_bytes[_FOLD_KEYS_S]().ptr().unsafe_bitcast[Int32]()
    # The last key not above `cp`, without a branch on what is found: the
    # way through the table differs from letter to letter.
    var at = 0
    var n = CASE_NFOLD
    while n > 1:
        var half = n // 2
        at += half if Int(keys[unsafe_offset=at + half]) <= cp else 0
        n -= half
    if Int(keys[unsafe_offset=at]) == cp:
        return Int(
            static_bytes[_FOLD_VALS_S]()
            .ptr()
            .unsafe_bitcast[Int32]()[unsafe_offset=at]
        )
    return cp


def _utf8_decode_at(
    input: Span[Byte, _], pos: Int, end: Int, mut cp: Int
) -> Int:
    """Byte length of the UTF-8 sequence at `pos` (< `end`), its codepoint
    in `cp`; 0 when no well-formed one starts there (a lone continuation or
    lead byte, a sequence cut off at `end`, an overlong form, a surrogate,
    anything above U+10FFFF). A malformed byte is not the codepoint of the
    same number: E9 is not U+00E9."""
    var b0 = Int(input.unsafe_get(pos))
    if b0 < 0x80:
        cp = b0
        return 1
    if b0 < 0xC2 or b0 > 0xF4:
        return 0
    var n = 2 if b0 < 0xE0 else (3 if b0 < 0xF0 else 4)
    if pos + n > end:
        return 0
    var v = b0 & (0x7F >> n)
    for k in range(1, n):
        var c = Int(input.unsafe_get(pos + k))
        if c & 0xC0 != 0x80:
            return 0
        v = (v << 6) | (c & 0x3F)
    if n == 3 and (v < 0x800 or (v >= 0xD800 and v < 0xE000)):
        return 0
    if n == 4 and (v < 0x10000 or v > 0x10FFFF):
        return 0
    cp = v
    return n


# --- Positions inside a character -------------------------------------------
#
# In UTF-8 mode an empty match is reported between characters only. A
# character is a WELL-FORMED sequence (`_utf8_decode_at`), and a position is
# inside one when it lies strictly between its first and its last byte. A
# byte that belongs to no well-formed sequence - a stray continuation byte,
# a lead byte without its followers, each byte of a truncated or overlong
# sequence or of an encoded surrogate - stands for itself: C3 A9 A9 is é and
# one stray byte, and position 2 between them is a boundary. A sequence that
# the end of the input (or `endpos`) cuts off is truncated.


@always_inline
def _sequence_end(input: Span[Byte, _], pos: Int) -> Int:
    """The end of the well-formed sequence that begins at `pos`, or
    `pos + 1`. `input[pos + 1]` is a continuation byte."""
    var p = pos + 1
    var lead = Int(input.unsafe_get(pos))
    if lead < 0xE0:
        return p + 1 if lead >= 0xC2 else p
    if pos + 2 >= len(input) or (input.unsafe_get(pos + 2) & 0xC0) != 0x80:
        return p
    # The first two bytes rule out what is overlong, a surrogate, or past
    # U+10FFFF.
    var two = lead << 8 | Int(input.unsafe_get(p))
    if lead < 0xF0:
        return pos + 3 if two >= 0xE0A0 and (two & 0xFFE0) != 0xEDA0 else p
    if (
        two < 0xF090
        or two > 0xF48F
        or pos + 3 >= len(input)
        or (input.unsafe_get(pos + 3) & 0xC0) != 0x80
    ):
        return p
    return pos + 4


@always_inline
def next_boundary(input: Span[Byte, _], pos: Int) -> Int:
    """The first position after `pos` that is not inside a character. Costs
    a look at one byte in ASCII text."""
    var p = pos + 1
    if p >= len(input) or (input.unsafe_get(p) & 0xC0) != 0x80:
        return p
    # Count the continuation bytes, then see whether the lead byte asks for
    # as many. What does not fit at once is left to the exact answer.
    var lead = input.unsafe_get(pos)
    p += 1
    if p >= len(input) or (input.unsafe_get(p) & 0xC0) != 0x80:
        if lead - 0xC2 < 0xE0 - 0xC2:
            return p
        return _char_end_from(input, pos + 1)
    p += 1
    if p >= len(input) or (input.unsafe_get(p) & 0xC0) != 0x80:
        # E0 needs A0 or more behind it, ED less than that.
        if lead - 0xE1 < 0xF0 - 0xE1 and lead != 0xED:
            return p
        if (input.unsafe_get(pos + 1) < 0xA0) == (lead == 0xED) and (
            lead - 0xE0 < 0x10
        ):
            return p
        return _char_end_from(input, pos + 1)
    p += 1
    if p >= len(input) or (input.unsafe_get(p) & 0xC0) != 0x80:
        var two = Int(lead) << 8 | Int(input.unsafe_get(pos + 1))
        if two >= 0xF090 and two <= 0xF48F:
            return p
    return _char_end_from(input, pos + 1)


@always_inline
def char_end(input: Span[Byte, _], pos: Int) -> Int:
    """The end of the character that `pos` is inside of, or `pos` when it is
    inside none. Costs a look at one byte unless that one is a continuation
    byte."""
    if pos <= 0 or pos >= len(input) or (input.unsafe_get(pos) & 0xC0) != 0x80:
        return pos
    return _char_end_from(input, pos)


@no_inline
def _char_end_from(input: Span[Byte, _], pos: Int) -> Int:
    """`char_end` for a continuation byte with a byte before it."""
    var q = pos - 1
    while q > 0 and pos - q < 3 and (input.unsafe_get(q) & 0xC0) == 0x80:
        q -= 1
    return max(pos, _sequence_end(input, q))


@always_inline
def inside_char(input: Span[Byte, _], pos: Int) -> Bool:
    """Is `pos` between two bytes of one character?"""
    return char_end(input, pos) != pos


def backref_icase_unicode(
    input: Span[Byte, _], gs: Int, ge: Int, pos: Int
) -> Int:
    """End of a `(?iu)` backreference to `input[gs:ge]` matched at `pos`, or
    -1. Codepoint by codepoint, equal under simple case folding: what a
    literal of the group's text would match, as in Rust's fancy-regex. The
    two sides may differ in byte length (`ſ` is 2 bytes and the Kelvin sign
    3, `s` and `k` one), so the END is the answer, never the group's
    length. A byte of the group that is not part of a well-formed sequence
    equals that same byte only."""
    var p = gs
    var q = pos
    var n = len(input)
    while p < ge:
        if q >= n:
            return -1
        var a = Int(input.unsafe_get(p))
        var b = Int(input.unsafe_get(q))
        if a < 0x80 and b < 0x80:
            if a != b and _simple_fold(a) != _simple_fold(b):
                return -1
            p += 1
            q += 1
            continue
        var ca = 0
        var cb = 0
        var la = _utf8_decode_at(input, p, ge, ca)
        if la == 0:
            if a != b:
                return -1
            p += 1
            q += 1
            continue
        var lb = _utf8_decode_at(input, q, n, cb)
        if lb == 0:
            return -1
        p += la
        q += lb
        if ca != cb and _simple_fold(ca) != _simple_fold(cb):
            return -1
    return q


# --- The Unicode word boundary (`\b`, `\B` under UCP) ----------------------


def ucp_word_ranges() -> List[Int]:
    """The word characters of UCP as flat (lo, hi) pairs in order: what
    `\\w` matches there and what `\\b` tests, so that the two cannot
    disagree. Rust's set, which is UTS #18's: Alphabetic | M | Nd | Pc |
    Join_Control. A table of its own, which `\\p{Word}` (another set) does
    not reach."""
    var ok = True
    return _unicode_table("z", "word", ok)


comptime _UCP_WORD_CELLS = len(ucp_word_ranges())
comptime _UCP_WORD_S = table_bytes[DType.int32](
    ucp_word_ranges(), _UCP_WORD_CELLS
)


@no_inline
def unicode_word_sides(input: Span[Byte, _], input_len: Int, pos: Int) -> Int:
    """What is on the two sides of `pos`, as an index into
    `AnchorKind.word_table`, on the static table. For the specialized
    backtracker, whose code for a word anchor under UCP names it; an
    engine every pattern links reads the word set of the NFA instead
    (`word_sides_in`), or all of them would carry the table."""
    return _word_sides_in(
        static_bytes[_UCP_WORD_S]().ptr().unsafe_bitcast[Int32](),
        _UCP_WORD_CELLS // 2,
        input,
        input_len,
        pos,
    )


@no_inline
def word_sides_in(
    words: Pointer[Int32, _],
    num: Int,
    input: Span[Byte, _],
    input_len: Int,
    pos: Int,
) -> Int:
    """`unicode_word_sides` on `words`, `num` sorted (lo, hi) pairs: for the
    engines that read the word set of an NFA."""
    return _word_sides_in(words, num, input, input_len, pos)


@always_inline
def _word_sides_in(
    words: Pointer[Int32, _],
    num: Int,
    input: Span[Byte, _],
    input_len: Int,
    pos: Int,
) -> Int:
    """2 if the character on the left of `pos` is in `words`, `num` sorted
    (lo, hi) pairs, plus 1 if the one on the right is. The character on the
    left is the well-formed UTF-8 sequence that ends at `pos`, the one on the
    right the one that starts there. Where there is input but no character
    (malformed bytes, or `pos` inside a sequence), 8 for the left and 4 for
    the right instead."""
    var sides = 0
    if pos > 0:
        var q = pos - 1
        while q > 0 and pos - q < 4 and Int(input.unsafe_get(q)) & 0xC0 == 0x80:
            q -= 1
        var cp = 0
        if _utf8_decode_at(input, q, pos, cp) != pos - q:
            sides = 8
        elif _in_ranges(words, num, cp):
            sides = 2
    if pos < input_len:
        var cp = 0
        if _utf8_decode_at(input, pos, input_len, cp) <= 0:
            sides |= 4
        elif _in_ranges(words, num, cp):
            sides |= 1
    return sides


@always_inline
def _in_ranges(ranges: Pointer[Int32, _], num: Int, cp: Int) -> Bool:
    """Is the codepoint in one of the `num` sorted (lo, hi) pairs? ASCII is
    answered without the table: this is about word characters."""
    if cp < 0x80:
        return is_word_byte(UInt8(cp))
    var lo = 0
    var hi = num
    while lo < hi:
        var mid = (lo + hi) // 2
        if Int(ranges[unsafe_offset=2 * mid + 1]) < cp:
            lo = mid + 1
        else:
            hi = mid
    return lo < num and Int(ranges[unsafe_offset=2 * lo]) <= cp
