"""(*UCP): Unicode `\\d \\w \\s` and POSIX classes, end to end.

The sets themselves are pinned at no build cost in test_parser_runtime
(`test_parse_ucp_classes`); these are the few `Regex[...]` instantiations
that show them on the engines each pattern resolves to and on the Pike
VM. A file of its own because `\\w` is Alphabetic and more — a heavier
elaboration than `\\p{L}` (see test_utf8.mojo on why the property patterns
are sharded).
"""

from emberregex import Regex, RegexFlags, RegexSet
from emberregex.set_nfa import build_union_nfa
from emberregex.ast import AnchorKind
from emberregex.utf8 import unicode_word_sides
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)


def is_unicode_word_boundary(b: Span[Byte, _], n: Int, pos: Int) -> Bool:
    var table = AnchorKind.word_boundary_u.word_table()
    return (table >> unicode_word_sides(b, n, pos)) & 1 != 0


def test_anchor_kinds_and_their_ucp_forms() raises:
    # The same table under either name; what is no word anchor has neither.
    for kind in [
        AnchorKind.word_boundary,
        AnchorKind.not_word_boundary,
        AnchorKind.word_start,
        AnchorKind.word_end,
        AnchorKind.word_start_half,
        AnchorKind.word_end_half,
    ]:
        assert_true(kind.under_ucp() != kind)
        assert_equal(kind.under_ucp().word_table(), kind.word_table())
        assert_true(kind.word_table() != 0)
    for kind in [AnchorKind.none, AnchorKind.bol, AnchorKind.eol_crlf]:
        assert_true(kind.under_ucp() == kind)
        assert_equal(kind.word_table(), 0)


def test_ucp_digits_and_spaces() raises:
    var digits = Regex["(*UCP)(*UTF8)\\d+"]()
    # ARABIC-INDIC THREE FOUR, then ASCII.
    var m = digits.search("n=\u0663\u066412 x")
    assert_equal(m.span(), (2, 8))
    assert_equal(digits._pike_search("n=\u0663\u066412 x").span(), (2, 8))
    assert_true(not digits.match("\u00b2").matched)  # SUPERSCRIPT TWO: No
    # The RegexFlags spelling, and the complement: \\S stops at NO-BREAK
    # SPACE, not at U+001F, which is only Python's \\s.
    var word = Regex["(?u)\\S+", RegexFlags(RegexFlags.UCP)]()
    assert_equal(word.search("\u00e9t\u00e9\u00a0x").span(), (0, 5))
    assert_equal(word._pike_search("\u00e9t\u00e9\u00a0x").span(), (0, 5))
    assert_equal(word.search("ab\x1fc").span(), (0, 4))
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
    # Rust's \\w has the marks (Python's stops at the combining acute) and
    # the undertie, not SUPERSCRIPT TWO.
    assert_equal(words.search("e\u0301a\u203fb\u00b2").span(), (0, 8))


def test_unicode_word_boundary_at_every_kind_of_edge() raises:
    # `is_unicode_word_boundary` itself: `|` marks where it must hold.
    # Letters of two, three and four bytes, digits and combining marks are
    # word characters (Rust's `\w`); SUPERSCRIPT TWO is not, nor is
    # anything malformed.
    def check(parts: List[List[Byte]], edges: List[Int]) raises:
        var b = List[Byte]()
        for p in parts:
            b.extend(Span(p))
        for pos in range(len(b) + 1):
            assert_equal(
                is_unicode_word_boundary(Span(b), len(b), pos), pos in edges
            )

    def utf(s: String) -> List[Byte]:
        return List[Byte](s.as_bytes())

    check([utf("")], List[Int]())
    check([utf("a-b_1")], [0, 1, 2, 5])
    check([utf("n\u00e9e, \u65e5\u672c")], [0, 4, 6, 12])
    check([utf("\U00010400\u00b2\u0663-")], [0, 4, 6, 8])
    check([utf("e\u0301x \u0301")], [0, 4, 5, 7])
    check([utf("\u20ac\U0001f600")], List[Int]())
    # A lone continuation byte, a cut-off sequence, an overlong `a`, a lone
    # E9 (not U+00E9), and an `\u00e9` followed by a stray byte.
    check([utf("a"), [0xA9], utf("a")], [0, 1, 2, 3])
    check([utf("a"), [0xC3]], [0, 1])
    check([[0xE6, 0x97], utf("a")], [2, 3])
    check([[0xC1, 0xA1]], List[Int]())
    check([[0xE9]], List[Int]())
    check([utf("\u00e9"), [0xA9]], [0, 2])
    check([[0xA9, 0xA9, 0xA9, 0xA9, 0xA9], utf("a")], [5, 6])
    # The end of the window is the end of the input.
    var cut = utf("a\u00e9")
    assert_true(is_unicode_word_boundary(Span(cut), 1, 1))
    assert_false(is_unicode_word_boundary(Span(cut), 3, 1))


def test_ucp_word_boundary() raises:
    # Offsets are CPython's for the str pattern, in bytes. No table models
    # the anchor: backtracker, then the Pike VM. (Without the `xx` it is a loop
    # and one walk.)
    comptime R = Regex["(*UCP)(*UTF8)\\b(\u00e9|x+|xx)+\\b"]
    assert_false(R._strategy.use_dfa or R._use_dfa_span or R._one_walk)
    var re = R()
    var out = String()
    for m in re.spans("\u00e9 \u00e9a a\u00e9 x\u00e9, \u65e5x x"):
        out += String(m[0], "-", m[1], " ")
    assert_equal(out, "0-2 11-14 21-22 ")
    # The Pike VM reads the word set of the NFA, not the static table.
    out = String()
    for m in re._pike_finditer("\u00e9 \u00e9a a\u00e9 x\u00e9, \u65e5x x"):
        out += String(m.start, "-", m.end, " ")
    assert_equal(out, "0-2 11-14 21-22 ")
    # `(x+)+` is what runs a budget out.
    var long = "x" * 40
    assert_false(re.search(long + "\u65e5").matched)
    assert_true(re.search(long + "\u20ac").matched)


def test_ucp_word_boundary_in_a_set() raises:
    # Left out of the automaton and confirmed; the ASCII one is refused by
    # the table lanes, so this set runs on a faster lane than its `(?u)`
    # twin.
    comptime S = RegexSet[["(*UCP)(*UTF8)\\b\u00e9\\b", "b"]]
    comptime ids = S._confirm_ids
    assert_equal(materialize[ids](), [0])
    var db = S()
    var out = String()
    for m in db.scan("\u00e9 \u00e9b a\u00e9 \u00e9"):
        out += String(m.id, "@", m.end, " ")
    assert_equal(out, "0@2 1@6 0@13 ")
    with assert_raises(contains="without its \\b or \\B under (*UCP), which"):
        _ = build_union_nfa(["(*UCP)(*UTF8)\\B"])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
