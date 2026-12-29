"""Tests for anchor assertions: BOL and EOL."""

from emberregex import Regex
from emberregex.ast import AnchorKind
from std.testing import assert_true, assert_false, assert_equal, TestSuite


def test_anchor_bol() raises:
    var re = Regex["^abc"]()
    var result = re.search("abcdef")
    assert_true(result.matched)
    assert_equal(result.start, 0)


def test_anchor_eol() raises:
    var re = Regex["abc$"]()
    var result = re.search("xyzabc")
    assert_true(result.matched)
    assert_equal(result.end, 6)


def test_anchor_both() raises:
    var re = Regex["^abc$"]()
    assert_true(re.match("abc").matched)
    assert_false(re.match("abcd").matched)
    assert_false(re.match("xabc").matched)


def test_anchor_empty_bol_eol() raises:
    var re = Regex["^$"]()
    assert_true(re.match("").matched)
    assert_false(re.match("a").matched)


def test_anchor_bol_no_match_midstring() raises:
    var re = Regex["^hello"]()
    # One walk at the input's start, in every verb.
    assert_true(type_of(re)._bol_walk)
    assert_true(re.search("hello world").matched)
    assert_false(re.search("say hello").matched)
    assert_false(re.search("say hello", 4).matched)
    assert_false(re.search("hell").matched)
    assert_false(re.search("").matched)


def test_word_boundary_basic() raises:
    var re = Regex["\\bfoo\\b"]()
    assert_true(re.search("foo bar").matched)
    assert_false(re.search("foobar").matched)
    assert_false(re.search("barfoo").matched)


def test_word_boundary_at_start() raises:
    var re = Regex["\\bfoo"]()
    assert_true(re.search("foo bar").matched)
    assert_true(re.search("foo").matched)


def test_word_boundary_at_end() raises:
    var re = Regex["foo\\b"]()
    assert_true(re.search("bar foo").matched)
    assert_false(re.search("foobar").matched)


def test_word_boundary_digits() raises:
    var re = Regex["\\b\\d+\\b"]()
    var result = re.search("abc 123 def")
    assert_true(result.matched)
    assert_equal(result.start, 4)
    assert_equal(result.end, 7)


def test_not_word_boundary() raises:
    var re = Regex["\\Boo\\B"]()
    assert_true(re.search("foobar").matched)
    assert_false(re.search("foo bar").matched)


def test_word_boundary_empty_string() raises:
    var re = Regex["\\b"]()
    assert_false(re.search("").matched)


# Half-anchored alternations: an anchor on only one arm must not restrict
# where the other arms can match (regression for start_anchor detection
# walking through alternation SPLITs). Expected values are CPython outputs.


def test_half_anchored_alternation_search() raises:
    var re = Regex["(^a|b)c"]()
    var r = re.search("xxxxxbc")
    assert_true(r.matched)
    assert_equal(r.start, 5)
    assert_equal(r.end, 7)


def test_half_anchored_alternation_findall() raises:
    var re = Regex["^a|b"]()
    var all = re.findall("xbxb")
    assert_equal(len(all), 2)
    assert_equal(all[0], "b")
    assert_equal(all[1], "b")


def test_half_anchored_alternation_multiline() raises:
    var re = Regex["(?m)(^a|b)c"]()
    var r = re.search("xx bc xx")
    assert_true(r.matched)
    assert_equal(r.start, 3)
    assert_equal(r.end, 5)


def test_group_opened_before_multiline_bol_keeps_its_start() raises:
    # The group opens BEFORE the leading `(?m)^`. `search` checks the line
    # start itself and may enter the walk past the anchor, but not past a
    # SAVE in front of it: group 1 came back as (-1, 3), and where the
    # backreference has to read that slot there was no match at all.
    comptime R = Regex["(?m)(^a)\\1?b"]
    assert_equal(R._strategy.start_anchor, AnchorKind.bol_multiline)
    assert_false(R._use_lf_lane)
    var re = R()
    var r = re.search("x\nab")
    assert_true(r.matched)
    assert_equal(r.start, 2)
    assert_equal(r.end, 4)
    assert_equal(r.group_span(1)[0], 2)
    assert_equal(r.group_span(1)[1], 3)
    var rr = re.search("x\naab")
    assert_true(rr.matched)
    assert_equal(rr.start, 2)
    assert_equal(rr.end, 5)
    assert_equal(rr.group_span(1)[0], 2)
    assert_equal(rr.group_span(1)[1], 3)
    # The cause: no post-anchor entry state when a SAVE precedes the anchor.
    assert_equal(R._strategy.post_leading_anchor_start, -1)


def _span_list[p: String](s: String) raises -> String:
    var re = Regex[p]()
    var out = String()
    for m in re.spans(s):
        out += String(m[0], "-", m[1], " ")
    return out^


def test_crlf_lines() raises:
    # (?R): `\r\n`, `\n` and `\r` each end a line, and nothing holds
    # between the two bytes of a `\r\n`. No table models the anchors, so
    # the pattern runs on the backtracker.
    comptime P = "(?mR)^[a-z]*$"
    comptime R = Regex[P]
    assert_equal(R._strategy.start_anchor, AnchorKind.bol_crlf)
    assert_false(R._strategy.use_dfa)
    assert_true("start anchor: (?mR)^\n" in R.explain())
    var re = R()
    assert_equal(_span_list[P]("foo\r\nfo\nf\rfoo"), "0-3 5-7 8-9 10-13 ")
    assert_equal(_span_list[P]("\r\n\n\r"), "0-0 2-2 3-3 4-4 ")
    assert_equal(_span_list[P]("1a\r\nb2\rc"), "7-8 ")
    assert_equal(re.search("-\ra").start, 2)
    assert_false(re.search("a-\r\n-").matched)


def _spans_agree_with_pike[p: String](s: String) raises:
    var re = Regex[p]()
    var got = re.spans(s)
    var want = re._pike_finditer(s)
    assert_equal(len(got), len(want), repr(s))
    for i in range(len(want)):
        assert_equal(got[i], want[i].span(), repr(s))


def test_crlf_search_hops_from_line_to_line() raises:
    # The search verbs attempt line starts only, in both modes. Every text
    # of up to six bytes over a letter, another byte and the two line ends,
    # for a pattern that can be empty and one with a first-byte class.
    comptime P = "(?mR)^[a-z]*$"
    comptime Q = "(?mR)^[a-z]+"
    assert_true(Regex[P]._bt_by_line and Regex[Q]._bt_by_line)
    assert_true("prefilter: line starts\n" in Regex[Q].explain())
    var all = List[String]()
    all.append("")
    var i = 0
    while len(all) < 1 + 4 + 16 + 64 + 256 + 1024 + 4096:
        for c in ["a", "-", "\r", "\n"]:
            all.append(all[i] + c)
        i += 1
    for s in all:
        _spans_agree_with_pike[P](s)
        _spans_agree_with_pike[Q](s)
    # Line ends either side of a vector's edge.
    for n in range(56, 72):
        for e in ["\r\n", "\r", "\n"]:
            _spans_agree_with_pike[Q]("-" * n + e + "ab" + e + e + "a")


def test_crlf_dot_keeps_the_dfa_lane() raises:
    comptime R = Regex["(?R)a.*b"]
    assert_true(R._use_lf_dfa)
    var re = R()
    assert_equal(re.search("a\rb a-b\nb").span(), (4, 7))


def test_half_anchored_alternation_dfa_search() raises:
    # No capture group: takes the DFA lane and its anchor fast paths.
    var re = Regex["^a|b"]()
    var r = re.search("xxb")
    assert_true(r.matched)
    assert_equal(r.start, 2)
    assert_equal(r.end, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
