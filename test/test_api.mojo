"""Tests for the Regex API: search, findall, replace, split."""

from emberregex import Regex
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)


def test_search_middle() raises:
    var re = Regex["\\d+"]()
    var result = re.search("abc123def")
    assert_true(result.matched)
    assert_equal(result.start, 3)
    assert_equal(result.end, 6)


def test_search_no_match() raises:
    var re = Regex["\\d+"]()
    assert_false(re.search("abcdef").matched)


def test_literal_search() raises:
    var re = Regex["abc"]()
    var result = re.search("xyzabcdef")
    assert_true(result.matched)
    assert_equal(result.start, 3)
    assert_equal(result.end, 6)


def test_findall() raises:
    var re = Regex["\\d+"]()
    var results = re.findall("a1b22c333")
    assert_equal(len(results), 3)
    assert_equal(results[0], "1")
    assert_equal(results[1], "22")
    assert_equal(results[2], "333")


def test_replace() raises:
    var re = Regex["\\d+"]()
    assert_equal(re.replace("a1b22c333", "X"), "aXbXcX")


def test_replace_backreference() raises:
    var re = Regex["(\\w+)"]()
    assert_equal(re.replace("hello world", "[\\1]"), "[hello] [world]")


def test_split() raises:
    var re = Regex["\\s+"]()
    var parts = re.split("hello world foo")
    assert_equal(len(parts), 3)
    assert_equal(parts[0], "hello")
    assert_equal(parts[1], "world")
    assert_equal(parts[2], "foo")


def test_findall_empty_input() raises:
    var re = Regex["\\w+"]()
    assert_equal(len(re.findall("")), 0)


def test_findall_single_char_pattern() raises:
    var re = Regex["a"]()
    assert_equal(len(re.findall("banana")), 3)


def test_findall_adjacent_matches() raises:
    var re = Regex["[a-z]+"]()
    var results = re.findall("abc def ghi")
    assert_equal(len(results), 3)
    assert_equal(results[0], "abc")


def test_findall_with_capture_group() raises:
    var re = Regex["(\\w+)@(\\w+)"]()
    var results = re.findall("foo@bar baz@qux")
    assert_equal(len(results), 2)
    assert_equal(results[0], "foo")
    assert_equal(results[1], "baz")


def _assert_strings(got: List[String], want: List[String]) raises:
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i], want[i])


def test_findall_group_that_did_not_participate() raises:
    """Python's rule: a match in which group 1 did not participate
    contributes "" — not the whole match, which is what this returned
    before. Both patterns are the backtracker's; the capture lane's twin
    is in test_dfa_span_captures."""
    comptime ALT = Regex["(a)|b"]
    assert_false(ALT._use_dfa_span)
    var alt = ALT()
    _assert_strings(alt.findall("ab"), ["a", ""])
    _assert_strings(alt._pike_findall("ab"), ["a", ""])
    comptime OPT = Regex["(a)?b"]
    assert_false(OPT._use_dfa_span)
    var opt = OPT()
    _assert_strings(opt.findall("xaxbx"), [""])
    _assert_strings(opt._pike_findall("xaxbx"), [""])
    _assert_strings(opt.findall("ab b"), ["a", ""])


def test_findall_no_match() raises:
    var re = Regex["\\d+"]()
    assert_equal(len(re.findall("no numbers here")), 0)


def test_replace_empty_replacement() raises:
    var re = Regex["\\d+"]()
    assert_equal(re.replace("abc123def456", ""), "abcdef")


def test_replace_no_match() raises:
    var re = Regex["\\d+"]()
    assert_equal(re.replace("no digits", "X"), "no digits")


def test_replace_named_group_numeric_backref() raises:
    comptime R = Regex["(?P<first>\\w+) (?P<last>\\w+)"]
    var re = R()
    assert_equal(re.replace("John Doe", "\\2, \\1"), "Doe, John")
    # No space at all: replace() and split() open with the required-byte
    # fast-fail the other search verbs have, and hand the input back
    # whole.
    assert_equal(R._strategy.required_byte, 32)
    assert_equal(re.replace("JohnDoe", "\\2, \\1"), "JohnDoe")
    var parts = re.split("JohnDoe")
    assert_equal(len(parts), 1)
    assert_equal(parts[0], "JohnDoe")


def test_replace_g_references() raises:
    # README "Replace": `\g<name>` and `\g<N>` template references.
    # Before this they were copied through as literal text.
    var re = Regex["(?P<first>\\w+) (?P<last>\\w+)"]()
    assert_equal(re.replace("Jane Doe", "\\g<last>, \\g<first>"), "Doe, Jane")
    # By number, 0 being the whole match (Python's `\g<0>`).
    assert_equal(
        re.replace("Jane Doe", "\\g<2>/\\g<1>/\\g<0>"), "Doe/Jane/Jane Doe"
    )
    # A reference that names no group of the pattern (unknown name, number
    # past the last group, unterminated, empty) is not an error here: it
    # stays as written.
    assert_equal(
        re.replace("Jane Doe", "\\g<nope>\\g<3>\\g<last\\g<>"),
        "\\g<nope>\\g<3>\\g<last\\g<>",
    )
    # The short spelling of a group the pattern does not have obeys the
    # same rule (`\3` used to expand to nothing beside a literal `\g<3>`).
    assert_equal(re.replace("Jane Doe", "\\3|\\g<3>|\\2"), "\\3|\\g<3>|Doe")
    # Whole-match reference on a pattern without groups.
    var digits = Regex["\\d+"]()
    assert_equal(digits.replace("a1b22", "<\\g<0>>"), "a<1>b<22>")
    # A group that did not participate expands to nothing.
    var wide = Regex["(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(?P<k>k)(l)?"]()
    assert_equal(
        wide.replace("abcdefghijk", "\\g<10>\\g<11>\\g<k>[\\g<12>]"),
        "jkk[]",
    )
    # `\N` takes two digits when there are two (Python): `\10` is group
    # 10, and a group with fewer is a bad reference, not group 1 and "0".
    assert_equal(
        wide.replace("abcdefghijk", "\\10\\11|\\118|\\1x|\\g<1>0"),
        "jk|k8|ax|a0",
    )
    assert_equal(re.replace("Jane Doe", "\\10|\\1\\2"), "\\10|JaneDoe")
    # Three octal digits are an octal escape before they are a group
    # (Python writes the character; here they stay as written), so no
    # part of `\100` or `\012` is taken for one.
    assert_equal(
        wide.replace("abcdefghijk", "\\100|\\012|\\0|\\128"),
        "\\100|\\012|\\0|8",
    )


def test_checked_templates() raises:
    # The compile-time template gives what the run-time one gives; one
    # with a mistake does not compile (test/compile_fail/template_*).
    var re = Regex["(?P<first>\\w+) (?P<last>\\w+)"]()
    var text = "Jane Doe, John Roe"
    assert_equal(
        re.replace["\\g<last> \\1\\\\"](text),
        re.replace(text, "\\g<last> \\1\\\\"),
    )
    assert_equal(re.replace["\\2-\\g<0>"](text, 1), "Doe-Jane Doe, John Roe")
    assert_equal(re.replace["x"](text.as_bytes(), pos=9), "Jane Doe, x")
    var pair = re.subn["<\\2>"](text)
    assert_equal(pair[0], "<Doe>, <Roe>")
    assert_equal(pair[1], 2)
    # check_template() reports at run time what the strict form rejects.
    comptime R = Regex["(?P<first>\\w+) (?P<last>\\w+)"]
    R.check_template("\\2, \\g<first>\\g<0>\\\\\\n")
    var bad: List[Tuple[String, String]] = [
        ("a\\3", "\\3 at byte 1: the pattern has 2 group(s)"),
        ("\\g<lats>", "no group of that name"),
        ("\\g<last", "missing >"),
        ("\\glast", "must follow \\g"),
        ("\\101", "octal"),
        ("\\q", "unknown escape"),
        ("x\\", "lone backslash"),
    ]
    for case_ in bad:
        with assert_raises(contains=case_[1]):
            R.check_template(case_[0])


def test_groups_by_name() raises:
    """Names live on the Regex type — MatchResult only knows how many
    groups there are. README "Named Groups"."""
    comptime R = Regex["(?P<first>\\w+) (?P<last>\\w+)"]
    assert_equal(R.group_count, 2)
    # A compile-time name is a constant (an unknown one does not compile:
    # test/compile_fail/unknown_group_name.mojo).
    comptime LAST = R.group_index["last"]()
    assert_equal(LAST, 2)
    assert_equal(R.group_index["first"](), 1)
    # A run-time name gives -1 when the pattern has no such group — an
    # index every MatchResult accessor already answers for. A group
    # NUMBER is not a name.
    assert_equal(R.group_index(String("last")), 2)
    assert_equal(R.group_index("nope"), -1)
    assert_equal(R.group_index("1"), -1)
    var re = R()
    var input = ". Jane Doe"
    var m = re.search(input)
    assert_equal(m.group_str(input, R.group_index("nope")), "")
    # By-name accessors, through the type or an instance, String or span.
    assert_equal(R.group_str["last"](m, input), "Doe")
    assert_equal(re.group_str["first"](m, input.as_bytes()), "Jane")
    assert_equal(re.group_span["last"](m), (7, 10))
    assert_true(re.group_matched["first"](m))
    # group_names() is indexed by group number; 0 is the whole match.
    _assert_strings(R.group_names(), ["", "first", "last"])
    var d = R.groupdict(m, input)
    assert_equal(len(d), 2)
    assert_equal(d["first"], "Jane")
    assert_equal(d["last"], "Doe")
    assert_equal(len(R.groupdict(re.search("zz"), "zz")), 0)


def test_groups_by_name_mixed_and_unmatched() raises:
    # Unnamed groups have the name "", whatever their position.
    comptime W = Regex["(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(?P<k>k)(l)?"]
    assert_equal(W.group_count, 12)
    assert_equal(W.group_index["k"](), 11)
    var names = W.group_names()
    assert_equal(len(names), 13)
    for i in range(13):
        assert_equal(names[i], "k" if i == 11 else "")
    # The PCRE spellings feed the same table. A named group that did not
    # participate reads "" in groupdict() (Python: None) and False from
    # group_matched.
    comptime KV = Regex["(?<key>\\w+)(?:=(?'value'\\w*))?"]
    assert_equal(KV.group_index["value"](), 2)
    var kv = KV()
    var input = "a= b"
    var all = kv.finditer(input)
    assert_equal(len(all), 2)
    var first = KV.groupdict(all[0], input)
    assert_equal(first["key"], "a")
    assert_equal(first["value"], "")
    assert_true(KV.group_matched["value"](all[0]))
    assert_equal(KV.group_span["value"](all[0]), (2, 2))
    var second = KV.groupdict(all[1], input)
    assert_equal(second["key"], "b")
    assert_equal(second["value"], "")
    assert_false(KV.group_matched["value"](all[1]))
    assert_equal(KV.group_span["value"](all[1]), (-1, -1))
    # A pattern without names: an all-"" list, an empty dict.
    _assert_strings(Regex["(\\w+)"].group_names(), ["", ""])
    var plain = Regex["(\\w+)"]()
    assert_equal(len(plain.groupdict(plain.search("ab"), "ab")), 0)


def test_replace_escaped_backslash() raises:
    var re = Regex["a"]()
    assert_equal(re.replace("a", "\\\\"), "\\")
    # Text before the escape is flushed with it:
    # Python re.sub('a', r'x\\y', 'a') == 'x\\y'.
    assert_equal(re.replace("a", "x\\\\y"), "x\\y")


def test_split_delimiter_at_start() raises:
    var re = Regex[","]()
    var parts = re.split(",abc")
    assert_equal(len(parts), 2)
    assert_equal(parts[0], "")
    assert_equal(parts[1], "abc")


def test_split_delimiter_at_end() raises:
    var re = Regex[","]()
    var parts = re.split("abc,")
    assert_equal(len(parts), 2)
    assert_equal(parts[0], "abc")
    assert_equal(parts[1], "")


def test_split_consecutive_delimiters() raises:
    var re = Regex[","]()
    var parts = re.split("a,,b")
    assert_equal(len(parts), 3)
    assert_equal(parts[0], "a")
    assert_equal(parts[1], "")
    assert_equal(parts[2], "b")


def test_split_no_match() raises:
    var re = Regex[","]()
    var parts = re.split("abc")
    assert_equal(len(parts), 1)
    assert_equal(parts[0], "abc")


def test_split_regex_delimiter() raises:
    var re = Regex["\\s*,\\s*"]()
    var parts = re.split("a , b , c")
    assert_equal(len(parts), 3)
    assert_equal(parts[0], "a")
    assert_equal(parts[1], "b")
    assert_equal(parts[2], "c")


# Empty-match replace/split regressions: an empty match must not swallow
# the following byte. Expected values are CPython outputs.


def test_replace_empty_match_optional() raises:
    var re = Regex["a?"]()
    # Python: re.sub('a?', '-', 'xyz') == '-x-y-z-'
    assert_equal(re.replace("xyz", "-"), "-x-y-z-")


def test_replace_empty_match_star() raises:
    var re = Regex["\\d*"]()
    # Python: re.sub(r'\d*', '<>', 'ab1cd') == '<>a<>b<><>c<>d<>'
    assert_equal(re.replace("ab1cd", "<>"), "<>a<>b<><>c<>d<>")


def test_replace_empty_adjacent_nonempty() raises:
    var re = Regex["x*"]()
    # Python: re.sub('x*', '-', 'xaxbx') == '--a--b--'
    assert_equal(re.replace("xaxbx", "-"), "--a--b--")


def test_split_empty_match_star() raises:
    var re = Regex["x*"]()
    # Python: re.split('x*', 'axb') == ['', 'a', '', 'b', '']
    var parts = re.split("axb")
    assert_equal(len(parts), 5)
    assert_equal(parts[0], "")
    assert_equal(parts[1], "a")
    assert_equal(parts[2], "")
    assert_equal(parts[3], "b")
    assert_equal(parts[4], "")


def test_split_empty_match_dfa_lane() raises:
    # `x?` takes the DFA lane (non-cyclic SPLIT counts as alternation).
    var re = Regex["x?"]()
    # Python: re.split('x?', 'axb') == ['', 'a', '', 'b', '']
    var parts = re.split("axb")
    assert_equal(len(parts), 5)
    assert_equal(parts[0], "")
    assert_equal(parts[1], "a")
    assert_equal(parts[2], "")
    assert_equal(parts[3], "b")
    assert_equal(parts[4], "")


def test_replace_dfa_lane_teddy() raises:
    # Pure literal alternation: replace() runs the Teddy engine.
    var re = Regex["cat|dog"]()
    assert_equal(re.replace("a cat and a dog", "pet"), "a pet and a pet")


def test_replace_dfa_lane_alternation() raises:
    # DFA lane via search_forward (no literal prefix).
    var re = Regex["(?:a|b)+x"]()
    assert_equal(re.replace("zaabxq bxw", "-"), "z-q -w")


def test_replace_dfa_lane_classes() raises:
    var re = Regex["\\d+[a-f]+"]()
    assert_equal(re.replace("z12ab 9fq 33cd", "#"), "z# #q #")


def test_finditer_spans() raises:
    # Python: [m.span() for m in re.finditer(r'\d+', 'a1b22c333')]
    #         == [(1, 2), (3, 5), (6, 9)]
    var re = Regex["\\d+"]()
    var matches = re.finditer("a1b22c333")
    assert_equal(len(matches), 3)
    assert_equal(matches[0].start, 1)
    assert_equal(matches[0].end, 2)
    assert_equal(matches[1].start, 3)
    assert_equal(matches[1].end, 5)
    assert_equal(matches[2].start, 6)
    assert_equal(matches[2].end, 9)


def test_spans_is_finditer_without_slots() raises:
    # `spans` reports what finditer would, minus the capture slots: the
    # plain lane, the capture lane (slots never computed there) and
    # empty matches. Python: [m.span() for m in re.finditer(...)].
    var re = Regex["\\d+"]()
    var sp = re.spans("a1b22c333")
    assert_equal(len(sp), 3)
    assert_equal(sp[1][0], 3)
    assert_equal(sp[1][1], 5)
    var cap = Regex["(\\w+)@(\\w+)"]()
    var sp2 = cap.spans("mail bob@host now x@y")
    assert_equal(len(sp2), 2)
    assert_equal(sp2[0][0], 5)
    assert_equal(sp2[0][1], 13)
    assert_equal(sp2[1][0], 18)
    assert_equal(sp2[1][1], 21)
    var empty = Regex["x*"]()
    var sp3 = empty.spans("axb")
    assert_equal(len(sp3), 4)
    assert_equal(sp3[1][0], 1)
    assert_equal(sp3[1][1], 2)
    assert_equal(sp3[3][0], 3)


def test_search_from_pos() raises:
    # Python's Pattern.search(string, pos): the search starts at `pos`,
    # the input before it is still context.
    var re = Regex["\\d+"]()
    var a = re.search("a1b22c333", 2)
    assert_equal(a.start, 3)
    assert_equal(a.end, 5)
    assert_false(re.search("a1b22c333", 9).matched)
    var cap = Regex["(\\w+)@(\\w+)"]()
    var input = "mail bob@host now"
    var b = cap.search(input, 6)
    assert_equal(b.start, 6)
    assert_equal(b.end, 13)
    assert_equal(b.group_str(input, 1), "ob")
    var empty = Regex["x*"]()
    var c = empty.search("axb", 2)
    assert_equal(c.start, 2)
    assert_equal(c.end, 2)


def test_finditer_groups() raises:
    # Python: re.search(r'(\w+)@(\w+)', 'mail bob@host now')
    #         span (5, 13), groups ('bob', 'host')
    var re = Regex["(\\w+)@(\\w+)"]()
    var input = "mail bob@host now"
    var matches = re.finditer(input)
    assert_equal(len(matches), 1)
    assert_equal(matches[0].start, 5)
    assert_equal(matches[0].end, 13)
    assert_equal(matches[0].group_str(input, 1), "bob")
    assert_equal(matches[0].group_str(input, 2), "host")


def test_finditer_empty_matches() raises:
    # Python: [m.span() for m in re.finditer(r'x*', 'axb')]
    #         == [(0, 0), (1, 2), (2, 2), (3, 3)]
    var re = Regex["x*"]()
    var matches = re.finditer("axb")
    assert_equal(len(matches), 4)
    assert_equal(matches[0].start, 0)
    assert_equal(matches[0].end, 0)
    assert_equal(matches[1].start, 1)
    assert_equal(matches[1].end, 2)
    assert_equal(matches[2].start, 2)
    assert_equal(matches[2].end, 2)
    assert_equal(matches[3].start, 3)
    assert_equal(matches[3].end, 3)


def test_split_empty_and_nonempty_matches() raises:
    var re = Regex["x*"]()
    # Python: re.split('x*', 'xaxbx') == ['', '', 'a', '', 'b', '', '']
    var parts = re.split("xaxbx")
    assert_equal(len(parts), 7)
    assert_equal(parts[0], "")
    assert_equal(parts[1], "")
    assert_equal(parts[2], "a")
    assert_equal(parts[3], "")
    assert_equal(parts[4], "b")
    assert_equal(parts[5], "")
    assert_equal(parts[6], "")


def test_unicode_zero_width_advance() raises:
    # CPython (byte offsets): [m.span() for m in re.finditer(r'A*', 'AABģBAA')]
    # -> [(0,2),(2,2),(3,3),(5,5),(6,8),(8,8)]. NO engine (Python, PCRE2,
    # Perl, Ruby, JS, Rust regex) ever reports an empty match inside the
    # two-byte ģ — the zero-width bump must advance a whole codepoint.
    comptime S = Regex["(?u)A*"]
    assert_false(S._use_lf_lane)  # vacuous A* resolves to the backtracker
    assert_false(S._strategy.use_teddy)
    assert_false(S._use_lazy_dfa)
    var re = Regex["(?u)A*"]()
    var input = "AABģBAA"
    var ms = re.finditer(input)
    assert_equal(len(ms), 6)
    assert_equal(ms[0].start, 0)
    assert_equal(ms[0].end, 2)
    assert_equal(ms[1].start, 2)
    assert_equal(ms[1].end, 2)
    assert_equal(ms[2].start, 3)
    assert_equal(ms[2].end, 3)
    assert_equal(ms[3].start, 5)
    assert_equal(ms[3].end, 5)
    assert_equal(ms[4].start, 6)
    assert_equal(ms[4].end, 8)
    assert_equal(ms[5].start, 8)
    assert_equal(ms[5].end, 8)
    # Same rule through replace and split.
    # Python: re.sub(r'A*','-','AABģBAA') == '--B-ģ-B--'
    assert_equal(re.replace(input, "-"), "--B-ģ-B--")
    # Python: re.split(r'A*','AABģBAA') == ['', '', 'B', 'ģ', 'B', '', '']
    var parts = re.split(input)
    assert_equal(len(parts), 7)
    assert_equal(parts[2], "B")
    assert_equal(parts[3], "ģ")
    assert_equal(parts[4], "B")


def test_unicode_zero_width_advance_backtracker() raises:
    # The lookahead forces the backtracker lane (lookaround clears
    # can_use_dfa); byte spans must be identical to the plain A* run
    # above (CPython agrees).
    comptime S = Regex["(?u)A*(?=B?)"]
    assert_false(S._use_lf_lane)
    var re = Regex["(?u)A*(?=B?)"]()
    var ms = re.finditer("AABģBAA")
    assert_equal(len(ms), 6)
    assert_equal(ms[2].start, 3)
    assert_equal(ms[2].end, 3)
    assert_equal(ms[3].start, 5)
    assert_equal(ms[3].end, 5)


def test_unicode_zero_width_advance_lf_lane() raises:
    # A? rides the leftmost-first DFA lane — its finditer loop has its own
    # empty-match bump. CPython byte spans for A? on 'AABģBAA':
    # [(0,1),(1,2),(2,2),(3,3),(5,5),(6,7),(7,8),(8,8)] — nothing at byte 4.
    comptime S = Regex["(?u)A?"]
    assert_true(S._use_lf_lane)
    var re = Regex["(?u)A?"]()
    var input = "AABģBAA"
    var ms = re.finditer(input)
    assert_equal(len(ms), 8)
    assert_equal(ms[3].start, 3)
    assert_equal(ms[3].end, 3)
    assert_equal(ms[4].start, 5)
    assert_equal(ms[4].end, 5)
    # Python: re.sub(r'A?','-','AABģBAA') == '---B-ģ-B---'
    assert_equal(re.replace(input, "-"), "---B-ģ-B---")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
