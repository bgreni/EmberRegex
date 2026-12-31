"""The verb surface of `Regex`: input types, windows, limits.

One pattern per search lane, each pinned below, so that a verb feature is
checked on every engine that has to honour it. Expected values are
CPython's (`re` 3.13) unless a line says otherwise; for empty matches they
are those of Rust's crates.
"""

from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)
from emberregex import Regex
from emberregex.backtrack import sbt_memo_rows_of, split_cycle_flags
from emberregex.engine import _exists_plan
from emberregex.nfa import build_nfa
from emberregex.parser import parse
from emberregex.result import string_of, text_of
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE

comptime LIT = "ab"
comptime TEDDY = "foo|foobar"
comptime LF = "a|ab|[0-9]+"
comptime LATER = "abc[de]|b"
comptime SPAN = "(\\w+)@(\\w+)"
comptime BT = "(?<=a)b|b(?=c)"
comptime ALT = "(,)|(;)(?=c)"
comptime BACKREF = "(\\w)\\1"
# match() lanes and pre-checks of their own.
comptime ONE_WALK = "(?:(x)|y)+"
comptime EMPTY = "x*"
comptime OPT = "x?"
comptime EDGE = "\\b|x"
comptime PAIRS = "(\\w)\\1|"
comptime SANDWICH = "^(?s:.*)x"
comptime PRECHECK = "([a-z]+[0-9]+)+x"


def test_lane_pins() raises:
    # What the patterns above stand for; a pattern that drifts to another
    # lane silently stops testing the one it was picked for.
    assert_true(Regex[LIT]._strategy.use_simd_literal)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(Regex[TEDDY]._strategy.use_teddy)
        assert_false(Regex[TEDDY]._use_lf_lane)
    assert_true(Regex[LF]._use_lf_dfa)
    assert_true(Regex[LATER]._use_lf_dfa)
    assert_true(Regex[SPAN]._use_dfa_span)
    assert_false(Regex[BT]._use_lf_lane or Regex[BT]._strategy.use_dfa)
    assert_false(Regex[ALT]._use_lf_lane)
    # Few ways: nobody behind the walk, in the list verbs neither.
    assert_true(Regex[ALT]._never_raises)
    assert_false(Regex["(?:\\w?){16}\\w{16}-"]._never_raises)
    assert_true(Regex[BACKREF]._has_backref)
    assert_false(Regex[EMPTY]._use_lf_lane or Regex[EMPTY]._strategy.use_dfa)
    assert_true(Regex[OPT]._use_lf_dfa)
    assert_true(Regex[PAIRS]._has_backref)
    assert_true(Regex[ONE_WALK]._one_walk)
    assert_true(Regex[SANDWICH]._strategy.use_sandwich_match)
    assert_true(Regex[PRECHECK]._match_dfa_precheck)
    assert_equal(comptime (len(Regex[PRECHECK]._match_suffix)), 1)


def _check_span[p: String](text: String, matches: Int) raises:
    """Every verb over `text` as a byte span cut out of a larger buffer
    answers what it answers over the String. The neighbours ("ab1fooa@b")
    would extend, or add, a match of every pattern here."""
    var re = Regex[p]()
    var buf = "ab1fooa@b" + text + "ab1fooa@b"
    var sp = buf.as_bytes()[9 : 9 + text.byte_length()]
    assert_equal(len(re.finditer(sp)), matches, p)
    assert_equal(String(re.match(sp)), String(re.match(text)), p)
    assert_equal(String(re.search(sp)), String(re.search(text)), p)
    assert_equal(String(re.search(sp, 2)), String(re.search(text, 2)), p)
    var a = re.finditer(sp)
    var b = re.finditer(text)
    var spans = re.spans(sp)
    assert_equal(len(a), len(b), p)
    assert_equal(len(spans), len(b), p)
    for i in range(len(a)):
        assert_equal(a[i].span(), b[i].span(), p)
        assert_equal(spans[i], b[i].span(), p)
        for g in range(1, a[i].group_count + 1):
            assert_equal(a[i].group_span(g), b[i].group_span(g), p)
    assert_equal(re.findall(sp), re.findall(text), p)
    assert_equal(re.is_match(sp), matches > 0, p)
    assert_equal(re.count(sp), matches, p)
    assert_equal(re.replace(sp, "<\\0>"), re.replace(text, "<\\0>"), p)
    assert_equal(re.split(sp), re.split(text), p)


def test_span_input() raises:
    _check_span[LIT]("xab-abb", 2)
    _check_span[TEDDY]("a foo foobar", 2)
    _check_span[LF]("ab 12 b", 2)
    _check_span[SPAN]("a@b c@d", 2)
    _check_span[BT]("ab bc", 2)
    _check_span[BACKREF]("aab cc", 2)
    # Nothing between the neighbours.
    _check_span[LIT]("", 0)
    _check_span[LF]("", 0)
    _check_span[SPAN]("", 0)
    _check_span[BT]("", 0)


def test_input_types() raises:
    # Overload resolution: literals and StaticString take the String verb,
    # List[Byte] and Span the byte one.
    var re = Regex[BT]()
    var bytes: List[Byte] = [0x78, 0x62, 0x63, 0xFF]  # xbc\xff
    var text: StaticString = "xbc"
    assert_equal(re.search(bytes).span(), (1, 2))
    assert_equal(re.search(text).span(), (1, 2))
    assert_equal(re.search("xbc").span(), (1, 2))
    assert_equal(re.replace(bytes[:3], "-"), "x-c")
    assert_equal(re.split(bytes[:3]), ["x", "c"])
    # A piece of an earlier result: as it is where text comes back, and as
    # the replacement. (Of a String: a view of a literal turns into one by
    # itself.)
    var lines = String("xbc:-:xbd")
    var piece = lines.split(":")
    assert_equal(re.findall(piece[0]), ["b"])
    assert_equal(re.split(piece[0]), ["x", "c"])
    assert_equal(re.search(piece[0].as_bytes()).group_str(piece[0], 0), "b")
    assert_equal(re.replace(text, piece[1]), "x-c")
    assert_equal(re.subn(bytes[:3], piece[1])[0], "x-c")


def _window[p: String](text: String, i: Int, j: Int, want: String) raises:
    """`want` is the span of `match(text, i, j)` and those of `spans`, "-"
    for none; the other verbs of the window must agree with them."""
    var re = Regex[p]()
    var m = re.match(text, i, j)
    var got = String(m.span()) if m else "-"
    var spans = re.spans(text, i, j)
    got += " -" if len(spans) == 0 else " "
    for sp in spans:
        got += String(sp)
    assert_equal(got, want, String(p, " ", i, " ", j))
    var first = re.search(text, i, j)
    assert_equal(first.span(), spans[0] if len(spans) > 0 else (-1, -1))
    assert_equal(re.is_match(text, i, j), len(spans) > 0)
    assert_equal(re.count(text, i, j), len(spans))
    var stepped = 0
    for m in re.iter(text, i, j):
        assert_equal(m.span(), spans[stepped])
        stepped += 1
    assert_equal(stepped, len(spans))
    stepped = 0
    for m in re.iter[captures=False](text, i, j):
        assert_equal(m.span(), spans[stepped])
        assert_equal(m.group_count, 0)
        stepped += 1
    assert_equal(stepped, len(spans))
    var all = re.finditer(text, i, j)
    var texts = re.findall(text, i, j)
    assert_equal(len(all), len(spans))
    assert_equal(len(texts), len(spans))
    var bytes = text.as_bytes()
    var replaced = String()
    var parts = List[StringSpan[ImmOrigin(type_of(bytes).origin)]]()
    var prev = 0
    for k in range(len(all)):
        ref a = all[k]
        assert_equal(a.span(), spans[k])
        assert_equal(texts[k], a.group_str(text, min(1, a.group_count)))
        replaced += string_of(bytes[prev : a.start]) + "."
        parts.append(text_of(bytes[max(prev, i) : a.start]))
        prev = a.end
    parts.append(text_of(bytes[max(prev, i) : max(j, i)]))
    assert_equal(
        re.replace(text, ".", pos=i, endpos=j),
        replaced + string_of(bytes[prev:]),
    )
    assert_equal(re.split(text, pos=i, endpos=j), parts)
    stepped = 0
    for piece in re.split_iter(text, pos=i, endpos=j):
        assert_equal(piece, parts[stepped])
        stepped += 1
    assert_equal(stepped, len(parts))


def test_text_is_a_view_of_the_input() raises:
    # Text cut out of the input is not copied: each piece points at its own
    # bytes, inline (short) and heap (long) Strings alike. A group that did
    # not participate is empty and still a pointer.
    comptime R = Regex["(?P<sep>,)|(;)(?=c)"]
    var alt = R()
    var pair = Regex[SPAN]()
    for pad in [0, 40]:
        var text = String("a,b") + "x" * pad + ";c"
        var base = Int(text.unsafe_ptr())
        var at = 3 + pad

        def offset(s: StringSpan[_]) {imm base} -> Int:
            return Int(s.unsafe_ptr()) - base

        var parts = alt.split(text, keep_groups=True)
        assert_equal(parts[2], "")
        assert_equal(offset(parts[0]), 0)
        assert_equal(offset(parts[1]), 1)
        assert_equal(offset(parts[3]), 2)
        assert_equal(offset(parts[5]), at)
        assert_equal(offset(parts[6]), at + 1)
        assert_equal(offset(alt.split(text.as_bytes(), pos=2)[1]), at + 1)
        # No match in the window: the one piece is the window.
        assert_equal(offset(alt.split(text.as_bytes(), pos=at + 1)[0]), at + 1)
        assert_equal(offset(pair.split(text)[0]), 0)
        var rows = alt.findall_groups(text)
        assert_equal(offset(rows[1][1]), at)
        assert_true(Int(rows[1][0].unsafe_ptr()) != 0)
        assert_equal(offset(alt.findall(text)[0]), 1)
        assert_equal(offset(alt.findall(text.as_bytes(), 1)[0]), 1)
        var m = alt.search(text)
        assert_equal(offset(m.group_str(text, 0)), 1)
        assert_equal(offset(m.group_str(text, 1)), 1)
        assert_true(Int(m.group_str(text, 2).unsafe_ptr()) != 0)
        assert_equal(offset(R.group_str["sep"](m, text)), 1)
        assert_equal(offset(R.groupdict(m, text)["sep"]), 1)


@no_inline
def _overwrite(n: Int) -> Int:
    """Takes and fills the blocks and stack slots a freed String of about
    `n` bytes leaves behind."""
    var total = 0
    for i in range(16):
        var s = String("#") * (n + i)
        total += s.byte_length()
    return total


def test_views_keep_a_temporary_input_alive() raises:
    # The input is a String nobody holds: 0-23 bytes are stored inside the
    # String itself, more on the heap. (Changing or moving an input that
    # has a name is a compile error: compile_fail/view_after_change.)
    var alt = Regex["(?P<sep>,)|(;)(?=c)"]()
    var lf = Regex[LF]()
    for n in [0, 1, 19, 20, 21, 54, 200]:
        var parts = alt.split("ab," + "x" * n)
        var bytes_parts = alt.split(("ab," + "x" * n).as_bytes())
        var found = lf.findall("ab," + "1" * n)
        var rows = lf.findall_groups("ab," + "1" * n)
        var m = lf.search("ab")
        var piece = m.group_str("ab," + "1" * n, 0)
        assert_true(_overwrite(n) > 0)
        assert_equal(parts[0], "ab")
        assert_equal(parts[1], "x" * n)
        assert_equal(bytes_parts, parts)
        assert_equal(len(found), 2 if n else 1)
        assert_equal(found[0], "a")
        assert_equal(found[len(found) - 1], "1" * n if n else "a")
        assert_equal(rows[len(rows) - 1][0], "1" * n if n else "a")
        assert_equal(piece, "a")


def test_windows() raises:
    # CPython's fullmatch / finditer (text, pos, endpos): the input ends
    # at endpos, the bytes before pos are context.
    _window[LIT]("xabab", 1, 3, "(1, 3) (1, 3)")
    _window[LIT]("xabab", 2, 5, "- (3, 5)")
    _window[LIT]("xabab", 1, 4, "- (1, 3)")
    _window[LIT]("xabab", 2, 4, "- -")
    _window[LIT]("xabab", 3, 2, "- -")
    _window[TEDDY]("xfoobar", 1, 7, "(1, 7) (1, 4)")
    _window[TEDDY]("xfoobar", 1, 4, "(1, 4) (1, 4)")
    _window[TEDDY]("xfoobar", 1, 6, "- (1, 4)")
    _window[TEDDY]("xfoobar", 2, 7, "- -")
    _window[LF]("xab12", 1, 3, "(1, 3) (1, 2)")
    _window[LF]("xab12", 1, 2, "(1, 2) (1, 2)")
    _window[LF]("xab12", 2, 4, "- (3, 4)")
    _window[LF]("xab12", 3, 5, "(3, 5) (3, 5)")
    _window[SPAN]("a@b c@d", 4, 7, "(4, 7) (4, 7)")
    _window[SPAN]("a@b c@d", 0, 3, "(0, 3) (0, 3)")
    _window[SPAN]("a@b c@d", 1, 7, "- (4, 7)")
    _window[SPAN]("a@b c@d", 4, 6, "- -")
    _window[BT]("abbc", 1, 3, "- (1, 2)")
    _window[BT]("abbc", 1, 4, "- (1, 2)(2, 3)")
    _window[BT]("abbc", 1, 2, "(1, 2) (1, 2)")
    _window[BT]("abbc", 2, 4, "- (2, 3)")
    _window[BACKREF]("xaab", 1, 3, "(1, 3) (1, 3)")
    _window[BACKREF]("xaab", 1, 2, "- -")
    _window[BACKREF]("xaab", 2, 4, "- -")
    _window[ONE_WALK]("zxyx", 1, 4, "(1, 4) (1, 4)")
    _window[ONE_WALK]("zxyx", 1, 3, "(1, 3) (1, 3)")
    _window[ONE_WALK]("zxyx", 2, 3, "(2, 3) (2, 3)")
    _window[ONE_WALK]("zxyx", 0, 4, "- (1, 4)")
    _window[SANDWICH]("xabx", 0, 4, "(0, 4) (0, 4)")
    _window[SANDWICH]("xabx", 1, 4, "- -")
    _window[SANDWICH]("xabx", 0, 3, "- (0, 1)")
    # One match at most, and groups that the capture-free iterator leaves out.
    _window["^(a)b*"]("abba", 0, 3, "(0, 3) (0, 3)")
    _window["^(a)b*"]("abba", 0, 4, "- (0, 3)")
    _window["^(a)b*"]("aba", 2, 3, "- -")


def test_ranged_match_prechecks() raises:
    # match() on a long input asks three cheap questions first, each of
    # which used to assume it starts at 0: the literal suffix, the forward
    # probe of the first bytes, the reverse walk back to the start.
    var re = Regex[PRECHECK]()
    var body = String("ab12") * 20 + "x"  # 81 bytes
    var text = "-" + body + "-"
    assert_equal(re.match(text, 1, 82).span(), (1, 82))
    assert_equal(re.match(text, 1, 82).group_span(1), (77, 81))
    assert_equal(re.match(text, 2, 82).span(), (2, 82))  # b12ab12...
    assert_false(re.match(text, 3, 82).matched)  # 12ab12...: dead in the probe
    assert_false(re.match(text, 0, 82).matched)
    assert_false(re.match(text, 1, 81).matched)  # no "x" at the cut
    assert_false(re.match(text, 1).matched)
    # The suffix is there, and so is the whole tail up to a hole.
    var hole = String("ab12") * 10 + "--" + body
    assert_false(re.match("-" + hole, 1).matched)
    # Shorter than the suffix alone.
    assert_false(re.match("x", 1).matched)


def _prefix[p: String](text: String, pos: Int, want: Tuple[Int, Int]) raises:
    var re = Regex[p]()
    assert_equal(re.match_prefix(text, pos).span(), want, p)
    assert_equal(re.match_prefix(text.as_bytes(), pos).span(), want, p)


def test_match_prefix() raises:
    # Python's Pattern.match(text, pos): the leftmost-first end, and only
    # a match that starts at pos.
    _prefix[LIT]("abx", 0, (0, 2))
    _prefix[LIT]("xab", 0, (-1, -1))
    _prefix[LIT]("xab", 1, (1, 3))
    _prefix[LIT]("xa", 1, (-1, -1))
    _prefix[TEDDY]("foobar", 0, (0, 3))
    _prefix[TEDDY]("xfoo", 0, (-1, -1))
    # `a|ab`: the classic table alone would say (0, 2).
    _prefix[LF]("ab", 0, (0, 1))
    _prefix[LF]("x12y", 1, (1, 3))
    _prefix[LF]("x12y", 0, (-1, -1))
    # A later match must not be taken for one at pos ("abcx" has "b").
    _prefix[LATER]("abcx", 0, (-1, -1))
    _prefix[LATER]("abcx", 1, (1, 2))
    _prefix[LATER]("abcdb", 0, (0, 4))
    _prefix[SPAN]("a@b c@d", 0, (0, 3))
    _prefix[SPAN](" c@d", 0, (-1, -1))
    _prefix[BT]("ab", 1, (1, 2))
    _prefix[BT]("bb", 0, (-1, -1))
    _prefix[BACKREF]("xaab", 1, (1, 3))
    _prefix[SANDWICH]("axbx", 0, (0, 4))
    _prefix[SANDWICH]("axbx", 1, (-1, -1))
    _prefix[EMPTY]("ab", 1, (1, 1))
    var re = Regex[SPAN]()
    var m = re.match_prefix("ab@cd ef", 1, 4)
    assert_equal(m.span(), (1, 4))
    assert_equal(m.group_str("ab@cd ef", 1), "b")
    assert_equal(m.group_str("ab@cd ef", 2), "c")


def test_replace_count_and_subn() raises:
    # CPython's sub / subn. An empty match counts against the limit too,
    # and one that is dropped (right behind a match) does not.
    var lit = Regex[LIT]()
    assert_equal(lit.replace("ababab", "-", 2), "--ab")
    assert_equal(lit.replace("ababab", "-", 0), "---")
    assert_equal(lit.replace("ababab", "-", -1), "ababab")
    assert_equal(lit.replace("ababab", "-", 1, pos=1), "ab-ab")
    var one = lit.subn("ababab", "-", 1)
    assert_equal(one[0], "-abab")
    assert_equal(one[1], 1)
    # Nothing replaced: the input comes back, from every overload.
    assert_equal(lit.subn("xyz", "-"), ("xyz", 0))
    assert_equal(lit.subn("xyz".as_bytes(), "-"), ("xyz", 0))
    assert_equal(lit.replace["-"]("xyz"), "xyz")
    assert_equal(lit.replace["-"]("xyz".as_bytes()), "xyz")
    assert_equal(lit.subn["-"]("xyz"), ("xyz", 0))
    # The limit on a lane whose loop ends early for it.
    var teddy = Regex[TEDDY]()
    assert_equal(teddy.replace("foofoofoo", "-", 2), "--foo")
    var empty = Regex[EMPTY]()
    var two = empty.subn("abc".as_bytes(), "-", 2)
    assert_equal(two[0], "-a-bc")
    assert_equal(two[1], 2)
    assert_equal(empty.subn("bxxc", "-"), ("-b-c-", 3))
    assert_equal(empty.subn("bxxc", "-", 3), ("-b-c-", 3))
    assert_equal(empty.split("bxxc", 2), ["", "b", "c"])
    var bt = Regex[BT]()
    assert_equal(bt.replace("ab ab ab", "-", 2), "a- a- ab")


def test_split_limit_and_groups() raises:
    # CPython's split(maxsplit), with its group texts on request ("" where
    # Python has None).
    var lit = Regex[LIT]()
    assert_equal(lit.split("1ab2ab3", 1), ["1", "2ab3"])
    assert_equal(lit.split("1ab2ab3", -1), ["1ab2ab3"])
    assert_equal(lit.split("1ab2", keep_groups=True), ["1", "2"])
    var empty = Regex[EMPTY]()
    assert_equal(empty.split("abc", 2), ["", "a", "bc"])
    # Groups off (the default) and on, on the DFA span lane, whose slots
    # exist only when asked for...
    var span = Regex[SPAN]()
    assert_equal(span.split("1 a@b 2"), ["1 ", " 2"])
    assert_equal(
        span.split("1 a@b 2 c@d", keep_groups=True),
        ["1 ", "a", "b", " 2 ", "c", "d", ""],
    )
    # ... and on the backtracker, with a group that did not participate.
    var alt = Regex[ALT]()
    assert_equal(
        alt.split("a,bb;c", keep_groups=True),
        ["a", ",", "", "bb", "", ";", "c"],
    )
    assert_equal(
        alt.split("a,bb;c", 1, keep_groups=True), ["a", ",", "", "bb;c"]
    )


def test_findall_groups() raises:
    # Python: [("a", "b"), ("c", "d")]; [(",", ""), ("", ";")]; ["ab"].
    var span = Regex[SPAN]()
    var rows = span.findall_groups("a@b c@d")
    assert_equal(len(rows), 2)
    assert_equal(rows[0], ["a", "b"])
    assert_equal(rows[1], ["c", "d"])
    var alt = Regex[ALT]()
    rows = alt.findall_groups("a,b;c".as_bytes())
    assert_equal(len(rows), 2)
    assert_equal(rows[0], [",", ""])
    assert_equal(rows[1], ["", ";"])
    var lit = Regex[LIT]()
    rows = lit.findall_groups("xab", 1)
    assert_equal(len(rows), 1)
    assert_equal(rows[0], ["ab"])


def test_iter() raises:
    # The sequence is finditer()'s (`_window` compares them lane by lane).
    var re = Regex[SPAN]()
    var text = String("a@b c@d e@f")
    var it = re.iter(text)
    var first = next(it)
    assert_equal(first.span(), (0, 3))
    assert_equal(first.group_str(text, 2), "b")
    # Another walk of the same Regex between two steps.
    assert_equal(re.count("x@y x@y"), 2)
    # The iterator moves (into a List here) and goes on where it was.
    var box = List[type_of(it)]()
    box.append(it^)
    assert_equal(next(box[0]).span(), (4, 7))
    assert_equal(next(box[0]).group_span(1), (8, 9))
    # The end is the end, however often it is asked for.
    for _ in range(2):
        with assert_raises():
            _ = next(box[0])
    # A temporary String and a byte span as the input; leaving early.
    var seen = List[Int]()
    for m in re.iter("p@q " * 3):
        seen.append(m.start)
        if m.start == 4:
            break
    assert_equal(seen, [0, 4])
    for m in re.iter(text.as_bytes(), 5):
        assert_equal(m.span(), (8, 11))


def test_split_iter() raises:
    # `_window` compares it with split() lane by lane; here the limit.
    var re = Regex[SPAN]()
    var text = String("p a@b q c@d r")
    for limit in range(-1, 4):
        var parts = re.split(text, limit)
        var i = 0
        for piece in re.split_iter(text, limit):
            assert_equal(piece, parts[i])
            i += 1
        assert_equal(i, len(parts))
    var it = re.split_iter(text.as_bytes())
    assert_equal(next(it), "p ")
    assert_equal(re.count("x@y x@y"), 2)
    assert_equal(next(it), " q ")
    assert_equal(next(it), " r")
    for _ in range(2):
        with assert_raises():
            _ = next(it)


def test_replace_with_a_function() raises:
    comptime R = Regex[SPAN]
    var re = R()
    var text = String("a@b c@d")

    # CPython: re.subn(r"(\\w+)@(\\w+)", swap, "a@b c@d").
    def swap(m: R.Match) {imm text} -> String:
        return m.group_str(text, 2) + "@" + m.group_str(text, 1)

    assert_equal(re.replace(text, swap), "b@a d@c")
    assert_equal(re.replace(text, swap, 1), "b@a c@d")
    assert_equal(re.replace(text, swap, pos=1), "a@b d@c")
    var pair = re.subn(text.as_bytes(), swap)
    assert_equal(pair[0], "b@a d@c")
    assert_equal(pair[1], 2)
    assert_equal(re.replace("none", swap), "none")
    assert_equal(re.replace(text, swap, -1), text)
    assert_equal(re.subn("none".as_bytes(), swap), ("none", 0))

    # Called once per match in order; the result is not a template.
    var order = List[Int]()

    def note(m: R.Match) {mut order} -> String:
        order.append(m.start)
        return "\\1"

    assert_equal(re.replace(text, note), "\\1 \\1")
    assert_equal(order, [0, 4])

    # An error of the function's is the call's.
    var calls = 0

    def refuse(m: R.Match) raises {mut calls} -> String:
        calls += 1
        if calls == 2:
            raise Error("no more")
        return "x"

    with assert_raises(contains="no more"):
        _ = re.replace(text, refuse)
    assert_equal(calls, 2)
    # Empty matches, on another lane.
    var empty = Regex[EMPTY]()
    assert_equal(empty.replace("axb", lambda m: String(m.start)), "0a1b3")
    assert_equal(empty.replace["-"]("axb"), "-a-b-")


def test_is_match_window() raises:
    # On the backtracker is_match() gives an attempt the bytes that decide
    # it, no more: (a trailing loop to leave out, how many bytes), -1 where
    # a loop before it, or a look at the bytes themselves, has no bound.
    def plan(p: String) raises -> Tuple[Bool, Int]:
        var ast = parse(p)
        var flags = ast.flags
        var nfa = build_nfa(ast^, flags)
        return _exists_plan(nfa, split_cycle_flags(nfa))

    assert_equal(plan("ERROR.*"), (True, 5))
    assert_equal(plan("(\\d+)"), (True, 1))
    assert_equal(plan("(?:a|bcd)x(?:y|z)*"), (True, 4))
    assert_equal(plan("a{2,5}b{3,}"), (True, 8))
    assert_equal(plan("(?u)é+"), (True, 2))
    # The longer way in, whichever arm it is on.
    assert_equal(plan("a??bc*"), (True, 2))
    assert_equal(plan("(?:a|a?b|abc)d*"), (True, 3))
    # The byte after a `\\b` or a `$` counts: it decides them.
    assert_equal(plan("ab\\b.*"), (True, 3))
    assert_equal(plan("^ab.*"), (True, 2))
    assert_equal(plan("a*b.*"), (True, -1))
    assert_equal(plan("(?=ab)a.*"), (True, -1))
    assert_equal(plan("(a)\\1.*"), (True, -1))
    # An anchor that looks further than one byte: a whole character.
    assert_equal(plan("(*UCP)(*UTF8)a\\bb.*"), (True, -1))
    # `$` after the loop: all of it is needed.
    assert_equal(plan("a.*$"), (False, -1))
    assert_equal(plan("abc"), (False, -1))
    # ... and with the window one byte short, `\\b` holds inside "abc".
    comptime R = Regex["ab\\b.*"]
    assert_false(R._use_lf_lane or R._strategy.use_dfa)
    assert_equal(R._im_plan, (True, 3))
    var re = R()
    assert_false(re.is_match("abc xab_"))
    assert_true(re.is_match("abc xab-" + "y" * 100))
    assert_true(re.is_match("abc ab"))
    assert_false(re.is_match("abc ab", 5))
    # In front of a start plan: the match at the first position is found
    # without it, one that a longer walk would find is not missed.
    comptime L = Regex["\\S+@\\S+"]
    comptime assert L._use_lf_lane and L._im_plan[0]
    var lane = L()
    for n in [0, 95, 96, 200, 5000]:
        assert_true(lane.is_match("me@x" + " y" * n))
        assert_true(lane.is_match("m" * n + "me@x"))
        assert_true(lane.is_match("y " * n + "@ me@x"))
        assert_false(lane.is_match("me@ x" + " y" * n))
        assert_false(lane.is_match(" y" * n + " @x"))
    # The one attempt of a `^` pattern is given no more.
    comptime B = Regex["^foo.*"]
    assert_true(B._bol_walk)
    assert_equal(B._im_plan, (True, 3))
    var bol = B()
    assert_true(bol.is_match("foo"))
    assert_true(bol.is_match("foo" + "y" * 100))
    assert_false(bol.is_match("fo"))
    assert_false(bol.is_match("xfoo", 1))
    # An attempt that ran its budget out inside its window (2^16 ways to
    # deal 15 letters out) needed the memo: the rest of the input is then
    # searched like search() does it, one memo for all attempts. (`$\\n`
    # keeps the pattern off the tables, and a loop that the next byte
    # decides, `(?:,;)*`, needs no memo.)
    comptime W = Regex["(?m)(?:-$\\n)?(?:\\w?){16}\\w{16}(?:,;|,)*"]
    assert_false(W._use_lf_lane or W._strategy.use_dfa)
    assert_equal(W._im_plan, (True, 35))
    assert_true(comptime (sbt_memo_rows_of(W.nfa)) > 0)
    var wide = W()
    assert_false(wide.is_match("a" * 15))
    assert_false(wide.is_match("-,;"))
    assert_true(wide.is_match("a" * 15 + "-" + "a" * 16))
    assert_false(wide.is_match("a" * 15 + "-" + "a" * 15))


def test_window_clamping() raises:
    # Offsets out of range clamp to the input, but a start beyond the cut
    # is not moved back to it: Python's compile("").search("abc", 2, 1) is
    # None where (2, 2) matches.
    var re = Regex[EMPTY]()
    assert_equal(re.search("ab", 99).span(), (2, 2))
    assert_equal(re.search("ab", -5, -1).span(), (0, 0))
    assert_equal(re.search("abc", 2, 2).span(), (2, 2))
    assert_false(re.search("abc", 2, 1).matched)
    assert_false(re.match("abc", 2, 1).matched)
    assert_false(re.match_prefix("abc", 2, 1).matched)
    assert_equal(len(re.spans("abc", 2, 1)), 0)
    assert_equal(re.split("abc", pos=2, endpos=1), [""])
    assert_equal(re.replace("abc", "-", pos=2, endpos=1), "abc")
    # Empty matches inside a window: none right behind a match, but one
    # where the window begins.
    assert_equal(re.spans("axb", 1), [(1, 2), (3, 3)])
    assert_equal(re.spans("axb", 2), [(2, 2), (3, 3)])
    assert_equal(re.replace("axb", "-", pos=1, endpos=2), "a-b")


def test_empty_matches() raises:
    # Two rules, both of the crates' iterators: an empty match where the
    # last match ended is not one, and the search goes on one position
    # later after every empty match, so that the match of lower priority
    # at its place is never found (`x` at 0 below).
    _window[EMPTY]("axxb", 0, 4, "- (0, 0)(1, 3)(4, 4)")
    _window[OPT]("axxb", 0, 4, "- (0, 0)(1, 2)(2, 3)(4, 4)")
    _window[EDGE]("xx x", 0, 4, "- (0, 0)(1, 2)(3, 3)(4, 4)")
    _window[PAIRS]("aabccdd", 0, 7, "- (0, 2)(3, 5)(5, 7)")
    # Under a step limit.
    var pairs = Regex[PAIRS]()
    var all = pairs.try_finditer("aab", max_steps=1000)
    assert_equal(len(all), 2)
    assert_equal(all[1].span(), (3, 3))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
