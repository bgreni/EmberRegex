"""The verb surface of `Regex`: input types, windows, limits.

One pattern per search lane, each pinned below, so that a verb feature is
checked on every engine that has to honour it. Expected values are
CPython's (`re` 3.13) unless a line says otherwise.
"""

from std.testing import assert_equal, assert_false, assert_true, TestSuite
from emberregex import Regex
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE

comptime LIT = "ab"
comptime TEDDY = "foo|foobar"
comptime LF = "a|ab|[0-9]+"
comptime SPAN = "(\\w+)@(\\w+)"
comptime BT = "(?<=a)b|b(?=c)"
comptime BACKREF = "(\\w)\\1"


def test_lane_pins() raises:
    # What the patterns above stand for; a pattern that drifts to another
    # lane silently stops testing the one it was picked for.
    assert_true(Regex[LIT]._strategy.use_simd_literal)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(Regex[TEDDY]._strategy.use_teddy)
        assert_false(Regex[TEDDY]._use_lf_lane)
    assert_true(Regex[LF]._use_lf_dfa)
    assert_true(Regex[SPAN]._use_dfa_span)
    assert_false(Regex[BT]._use_lf_lane or Regex[BT]._strategy.use_dfa)
    assert_true(Regex[BACKREF]._has_backref)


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
