"""(*UCP): Unicode `\\d \\w \\s` and POSIX classes, end to end.

The sets themselves are pinned at no build cost in test_parser_runtime
(`test_parse_ucp_classes`); these are the few `Regex[...]` instantiations
that show them on the engines each pattern resolves to and on the Pike
VM. A file of its own because `\\w` is L | N — as heavy an elaboration as
`\\p{L}` (see test_utf8.mojo on why the property patterns are sharded).
"""

from emberregex import Regex, RegexFlags
from std.testing import assert_equal, assert_true, TestSuite


def test_ucp_digits_and_spaces() raises:
    var digits = Regex["(*UCP)(*UTF8)\\d+"]()
    # ARABIC-INDIC THREE FOUR, then ASCII.
    var m = digits.search("n=\u0663\u066412 x")
    assert_equal(m.span(), (2, 8))
    assert_equal(digits._pike_search("n=\u0663\u066412 x").span(), (2, 8))
    assert_true(not digits.match("\u00b2").matched)  # SUPERSCRIPT TWO: No
    # The RegexFlags spelling, and the complement: \\S stops at NO-BREAK
    # SPACE and at U+001F, which only Python's \\s holds.
    var word = Regex["(?u)\\S+", RegexFlags(RegexFlags.UCP)]()
    assert_equal(word.search("\u00e9t\u00e9\u00a0x").span(), (0, 5))
    assert_equal(word._pike_search("\u00e9t\u00e9\u00a0x").span(), (0, 5))
    assert_equal(word.search("ab\x1fc").span(), (0, 2))
    # Without (*UCP) the same text is one run: ASCII \\S.
    var ascii = Regex["(?u)\\S+"]()
    assert_equal(ascii.search("\u00e9t\u00e9\u00a0x").span(), (0, 8))


def test_ucp_words() raises:
    # README "Unicode \\d \\w \\s" example: a pattern ported from Python
    # that used to stop at the first non-ASCII letter.
    var words = Regex["(*UCP)(*UTF8)\\w+"]()
    var all = words.findall("na\u00efve caf\u00e9, \u65e5\u672c\u8a9e_1!")
    assert_equal(len(all), 3)
    assert_equal(all[0], "na\u00efve")
    assert_equal(all[1], "caf\u00e9")
    assert_equal(all[2], "\u65e5\u672c\u8a9e_1")
    assert_equal(words._pike_search("-\u00e9t\u00e9-").span(), (1, 6))
    # Python's \\w has no marks: a combining acute ends the word.
    assert_equal(words.search("e\u0301a").span(), (0, 1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
