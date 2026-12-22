"""UTF-8 property tests: script properties (shard of test_utf8.mojo —
see its docstring for why the property patterns are spread across
files).
"""

from emberregex import Regex
from std.testing import assert_equal, assert_true, TestSuite


def _m[p: String](s: String) raises -> Bool:
    var re = Regex[p]()
    return re.search(s).matched


def _span[p: String](s: String) raises -> Tuple[Int, Int]:
    var re = Regex[p]()
    var r = re.search(s)
    return (r.start, r.end)


def test_property_scripts() raises:
    var greek = _span["(?u)\\p{Greek}+"]("ab αβγ")
    assert_equal(greek[0], 3)
    assert_equal(greek[1], 9)
    var han = _span["(?u)\\p{Han}+"]("ab 漢字 cd")
    assert_equal(han[0], 3)
    assert_equal(han[1], 9)
    assert_true(_m["(?u)\\p{Cyrillic}"]("да"))
    assert_true(_m["(?u)\\p{Hiragana}"]("ひ"))


def test_property_in_class() raises:
    """`\\p` as a bracket-class member, its short and keyed spellings: the
    class is the union, on every engine the pattern resolves to and on
    the Pike VM."""
    var mixed = Regex["(?u)[\\p{Greek}\\d_]+"]()
    var m = mixed.search("ab αβ1_γ2 cd")
    assert_equal(m.start, 3)
    assert_equal(m.end, 12)
    var pk = mixed._pike_search("ab αβ1_γ2 cd")
    assert_equal(pk.start, 3)
    assert_equal(pk.end, 12)
    assert_true(mixed.match("αβγ_42").matched)
    assert_true(mixed._pike_match("αβγ_42").matched)
    assert_true(not mixed.match("αβγ-42").matched)
    assert_true(not mixed._pike_match("αβγ-42").matched)
    # Negated: neither a Greek letter nor whitespace.
    var neg = Regex["(?u)[^\\p{Greek}\\s]+"]()
    var n = neg.search("αβ дa1 γ")
    assert_equal(n.start, 5)
    assert_equal(n.end, 9)
    var npk = neg._pike_search("αβ дa1 γ")
    assert_equal(npk.start, 5)
    assert_equal(npk.end, 9)
    # One-letter form and a keyed loose name, outside a class.
    var z = _span["(?u)\\pZ+"]("a \u2003\u3000b")
    assert_equal(z[0], 1)
    assert_equal(z[1], 8)
    var keyed = _span["(?u)\\p{script=greek}+"]("ab αβγ")
    assert_equal(keyed[0], 3)
    assert_equal(keyed[1], 9)


def test_property_binary_and_block() raises:
    """A binary property and a block from the wider tables, end to end."""
    var emoji = Regex["(?u)\\p{Emoji_Presentation}+"]()
    var m = emoji.search("ab 😀😁 #1")
    assert_equal(m.start, 3)
    assert_equal(m.end, 11)
    var pk = emoji._pike_search("ab 😀😁 #1")
    assert_equal(pk.start, 3)
    assert_equal(pk.end, 11)
    # The block has the unassigned U+0378 that the script does not.
    assert_true(_m["(?u)\\p{InGreek}"]("\u0378"))
    assert_true(not _m["(?u)\\p{Greek}+"]("\u0378"))


def test_property_set_operations() raises:
    """(?V1) set operators over properties: lowercase Greek only."""
    var lower = Regex["(?V1u)[\\p{Greek}--\\p{Lu}]+"]()
    var m = lower.search("ΑΒγδΕ")
    assert_equal(m.start, 4)
    assert_equal(m.end, 8)
    var pk = lower._pike_search("ΑΒγδΕ")
    assert_equal(pk.start, 4)
    assert_equal(pk.end, 8)
    assert_true(lower.match("αβγ").matched)
    assert_true(not lower.match("αΒγ").matched)
    assert_true(not lower._pike_match("αΒγ").matched)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
