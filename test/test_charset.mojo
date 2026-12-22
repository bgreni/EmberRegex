"""Tests for character class edge cases."""

from emberregex import Regex, RegexFlags
from emberregex.charset import CharRange, CharSet
from std.testing import assert_true, assert_false, assert_equal, TestSuite


def test_charset_negated() raises:
    var re = Regex["[^abc]"]()
    assert_false(re.match("a").matched)
    assert_false(re.match("b").matched)
    assert_true(re.match("d").matched)
    assert_true(re.match("1").matched)


def test_charset_negated_range() raises:
    var re = Regex["[^a-z]+"]()
    assert_true(re.match("123!@#").matched)
    assert_false(re.match("abc").matched)
    assert_true(re.match("ABC").matched)


def test_charset_negated_multiple_ranges() raises:
    var re = Regex["[^a-zA-Z]+"]()
    assert_true(re.match("123!@#").matched)
    assert_false(re.match("abc").matched)
    assert_false(re.match("ABC").matched)


def test_charset_empty_class_never_matches() raises:
    # `[^\\s\\S]` holds no byte, so the pattern's first-byte set is empty.
    # The backtracker lanes' candidate scan (`_next_candidate_pos`) read
    # element 0 of that empty set at comptime and the pattern did not
    # compile at all; the pins are the conditions that route there.
    comptime S = Regex["[^\\s\\S]"]
    assert_true(S._strategy.first_byte_useful)
    assert_false(S._use_lf_lane)
    assert_false(S._use_scan_filter)
    assert_false(S._use_bt_window)
    assert_false(S._use_word_start)
    var re = S()
    assert_false(re.match("a").matched)
    assert_false(re.match("").matched)
    assert_false(re.search("a b\n").matched)
    assert_equal(len(re.finditer("a b\n")), 0)
    assert_equal(len(re.findall("a b\n")), 0)
    assert_equal(re.replace("a b\n", "-"), "a b\n")
    var parts = re.split("a b\n")
    assert_equal(len(parts), 1)
    assert_equal(parts[0], "a b\n")


def test_charset_v1_set_operations() raises:
    # (?V1): nested sets and set operators, lowered to one plain class —
    # the verbs and the Pike VM agree, and without the flag the same text
    # keeps Python `re`'s reading.
    var re = Regex["(?V1)[a-z&&[^aeiou]]+"]()
    assert_equal(re.search("xyz hello").span(), (0, 3))
    assert_equal(re._pike_search("xyz hello").span(), (0, 3))
    var words = re.findall("xyz hello")
    assert_equal(len(words), 3)
    assert_equal(words[1], "h")
    assert_equal(words[2], "ll")
    assert_true(re.match("rhythm").matched)
    assert_true(not re.match("rhyme").matched)
    assert_true(not re._pike_match("rhyme").matched)
    var plain = Regex["[a-z&&[^aeiou]]+"]()
    assert_true(not plain.search("xyz hello").matched)
    assert_equal(plain.search("&]]").span(), (0, 3))
    # The flag as a RegexFlags bit, with a difference and a nested set.
    var hex = Regex["[[:xdigit:]--[a-f]]+", RegexFlags(RegexFlags.VERSION1)]()
    assert_equal(hex.search("abcDEF09g").span(), (3, 8))
    assert_equal(hex._pike_search("abcDEF09g").span(), (3, 8))


def test_charset_hyphen_first() raises:
    var re = Regex["[-abc]+"]()
    assert_true(re.match("-ab").matched)
    assert_true(re.match("a-b").matched)
    assert_false(re.match("xyz").matched)


def test_charset_hyphen_last() raises:
    var re = Regex["[abc-]+"]()
    assert_true(re.match("a-c").matched)
    assert_false(re.match("xyz").matched)


def test_charset_dot_is_literal() raises:
    var re = Regex["[.]"]()
    assert_true(re.match(".").matched)
    assert_false(re.match("a").matched)


def test_charset_caret_not_first() raises:
    var re = Regex["[a^b]"]()
    assert_true(re.match("a").matched)
    assert_true(re.match("^").matched)
    assert_true(re.match("b").matched)
    assert_false(re.match("c").matched)


def test_charset_shorthand_d_in_class() raises:
    var re = Regex["[\\da-f]+"]()
    assert_true(re.match("0123456789abcdef").matched)
    assert_false(re.match("g").matched)


def test_charset_shorthand_w_in_class() raises:
    var re = Regex["[\\w.]+"]()
    assert_true(re.match("hello.world_123").matched)
    assert_false(re.match(" ").matched)


def test_charset_D_in_class() raises:
    var re = Regex["[\\Da-f]+"]()
    assert_true(re.match("abc").matched)
    assert_true(re.match("a b").matched)
    assert_false(re.match("123").matched)


def test_charset_W_in_class() raises:
    var re = Regex["[\\W]+"]()
    assert_true(re.match("!@# ").matched)
    assert_false(re.match("abc").matched)


def test_charset_S_in_class() raises:
    var re = Regex["[\\S]+"]()
    assert_true(re.match("abc123").matched)
    assert_false(re.match(" \t").matched)


def test_charset_combined() raises:
    var re = Regex["[a-zA-Z0-9_]+"]()
    assert_true(re.match("hello_World123").matched)
    assert_false(re.match("hello world").matched)


def test_class_control_escapes() raises:
    # Python/PCRE2/Perl/Ruby/JS all agree: [\b] is backspace \x08, [\f] is
    # form feed \x0c, [\a] is bell \x07 — NOT the literal letters (which is
    # what an unknown-escape literal fallthrough would give).
    var re = Regex["[\\b\\f\\a]+"]()
    var ctl = chr(8) + chr(12) + chr(7)
    var m = re.match(ctl)
    assert_true(m.matched)
    assert_equal(m.end, 3)
    assert_false(re.search("bfa").matched)


def test_atom_control_escapes() raises:
    # Python: \f (form feed) and \a (bell) are valid escapes at atom level.
    var re = Regex["\\f\\a"]()
    assert_true(re.match(chr(12) + chr(7)).matched)
    assert_false(re.search("fa").matched)


def test_charset_contains_range_fallback() raises:
    # `contains` reads the bitmap only for ch < 256 AND after
    # build_bitmap(); before that, and for any codepoint above the
    # bitmap, it walks the range list (built at runtime: no comptime).
    assert_true(CharRange(1, 5).contains(1))
    assert_true(CharRange(1, 5).contains(5))
    assert_false(CharRange(1, 5).contains(0))
    assert_false(CharRange(1, 5).contains(6))
    var cs = CharSet.from_range(0x100, 0x200)
    cs.add_range(65, 90)  # A-Z spans four bitmap bytes
    cs.add_range(97, 99)  # a-c sits inside one bitmap byte
    assert_false(cs.bitmap_valid)
    assert_true(cs.contains(0x150))
    assert_true(cs.contains(65))  # < 256 but no bitmap yet: range walk
    assert_true(cs.contains(90))
    assert_true(cs.contains(98))
    assert_false(cs.contains(64))
    assert_false(cs.contains(91))
    assert_false(cs.contains(100))
    cs.build_bitmap()
    assert_true(cs.bitmap_valid)
    assert_true(cs.contains(65))  # bitmap
    assert_true(cs.contains(77))
    assert_true(cs.contains(90))
    assert_true(cs.contains(97))
    assert_true(cs.contains(99))
    assert_false(cs.contains(64))
    assert_false(cs.contains(91))
    assert_false(cs.contains(96))
    assert_false(cs.contains(100))
    assert_true(cs.contains(0x100))  # above the bitmap: range walk
    assert_true(cs.contains(0x200))
    assert_false(cs.contains(0x201))
    assert_false(cs.contains(0xFF))  # bitmap: the >255 range is clamped away
    cs.negate()
    assert_false(cs.bitmap_valid)  # negate invalidates the bitmap
    assert_false(cs.contains(65))
    assert_true(cs.contains(91))
    assert_false(cs.contains(0x150))
    assert_true(cs.contains(0x201))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
