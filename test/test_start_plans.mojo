"""The start plans in their lanes: candidates that fail one after another,
matches close together, texts too long to ask first whether what every match
contains is there. Every pattern against the Pike VM, over texts of its own
pieces (see test_lane_edges, which has the lanes without a plan).
"""

from emberregex import Regex
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _agree[p: String](text: String, seed: Int) raises:
    var re = Regex[p]()
    var n = text.byte_length()
    var what = String(p, " on ", seed, ": ", text if n < 80 else String(n))
    var want = re._pike_finditer(text)
    var spans = re.spans(text)
    assert_equal(len(spans), len(want), what)
    assert_equal(re.count(text), len(want), what)
    var all = re.finditer(text)
    var i = 0
    for m in re.iter(text):
        assert_true(i < len(want), what)
        assert_equal(m.start, want[i].start, what)
        assert_equal(m.end, want[i].end, what)
        assert_equal(spans[i][0], m.start, what)
        assert_equal(spans[i][1], m.end, what)
        for k in range(len(m.slots)):
            assert_equal(m.slots[k], want[i].slots[k], what)
            assert_equal(all[i].slots[k], want[i].slots[k], what)
        i += 1
    assert_equal(i, len(want), what)
    assert_equal(re.replace(text, "<>"), re._pike_replace(text, "<>"), what)
    assert_equal(re.match(text).matched, re._pike_match(text).matched, what)
    # From the places where something begins or ends.
    var at: List[Int] = [0, 1, n // 2, n]
    if len(want) > 0:
        at.append(want[0].end)
        at.append(want[len(want) - 1].start + 1)
    for pos in at:
        if pos > n:
            continue
        var one = re._pike_search(text, pos)
        var got = re.search(text, pos)
        assert_equal(got.start, one.start, what)
        assert_equal(got.end, one.end, what)
        for k in range(len(got.slots)):
            assert_equal(got.slots[k], one.slots[k], what)
        assert_equal(re.is_match(text, pos), one.matched, what)


def _sweep[p: String](pieces: List[String]) raises:
    var seed = UInt64(20261226)
    _agree[p]("", 0)
    for round in range(60):
        var text = String()
        var count = _next(seed) % 12 if round < 48 else 200
        # Now and then the same piece again and again.
        var same = _next(seed) % len(pieces) if round % 6 == 5 else -1
        for k in range(count):
            var piece = _next(seed) % len(pieces)
            text += pieces[same if same >= 0 and k % 40 != 39 else piece]
        _agree[p](text, round)


def _long[p: String](fillers: List[String], hit: String) raises:
    """Texts of some thousand bytes, over which the start plans and the budgets
    decide: one filler all over, and a match before it, behind it, or both."""
    for f in fillers:
        var fill = f * (2600 // f.byte_length())
        _agree[p](fill, -1)
        _agree[p](String(fill, " ", hit), -2)
        _agree[p](String(hit, " ", fill, "\n", hit, " ", hit, fill), -3)


def test_start_plans() raises:
    # Only targets with a fast byte shuffle have them.
    comptime L = Regex["(?m)^\\s*#.*?kod"]
    assert_true(L._use_lf_dfa and L._use_rev_literal)
    assert_equal(L._use_plan, HAS_FAST_BYTE_SHUFFLE)
    comptime C = Regex["([a-z]+)[=:](\\d+)"]
    assert_true(C._use_dfa_span)
    assert_equal(C._use_plan, HAS_FAST_BYTE_SHUFFLE)
    comptime F = Regex["[0-9][0-9]:[0-9][0-9][a-z]*[!;]"]
    assert_true(F._use_lf_dfa)
    assert_equal(F._fp_attempts, HAS_FAST_BYTE_SHUFFLE)
    _sweep["((\\w+)(-(\\w+))*)@(\\w+)"](["ab", "-", "@", " ", "x-y@z", "; "])
    _sweep["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"](
        ["K1A 0C9", "K1A", " ", "0C9", "M5V3L9", "x"]
    )
    _sweep["[a-z]+=\\d+"](["ab", "=", "12", " ", "x=", "c=4"])
    # From line start to line start, a blank line among them.
    _sweep["(?m)^\\s*#.*?kod"](["# a kod", "\n", "#", " ", "kod", "xy", "\n#"])
    _long["(?m)^\\s*#.*?kod"](
        ["ab ", "  x\n", "#", "# a\n", "\n", " ", "#kod x", "x #kod\n"], "# kod"
    )
    # The plan's anchor is one of two bytes: there is no required one.
    _sweep["([a-z]+)[=:](\\d+)"](["ab", "=", ":", "12", " ", "c=4", "d:"])
    _long["([a-z]+)[=:](\\d+)"](["ab ", "a", "=", "ab=", "1 ", "a=1 "], "ab:12")
    _long["[a-z]+=\\d+"](["ab ", "a", "=", "ab=", "1 ", "a=1 "], "ab=12")
    _long["((\\w+)(-(\\w+))*)@(\\w+)"](["ab-", "a", "-", "@", "a@ "], "x-y@z")
    # Matches so close that the plan is left, and far apart again.
    comptime W = Regex["[a-z]+\\d+"]
    assert_true(W._lf_anchored_classic)
    assert_equal(W._use_gap, HAS_FAST_BYTE_SHUFFLE)
    _long["[a-z]+\\d+"](["a1 ", "ab", "-- ", "7 a1b2 "], "xyz9")
    # A fingerprint, and candidates that go on for longer than an attempt.
    _long["[0-9][0-9]:[0-9][0-9][a-z]*[!;]"](
        ["12:34 ", "12:34" + "a" * 200, "1", ":", "12:34a;"], "12:34ab!"
    )


def test_line_starts_with_a_literal() raises:
    """From the first line on by its literal, until that stands elsewhere."""
    comptime L = Regex["(?m)^\\[(\\w+)\\]$"]
    assert_true(L._near_ok and L._use_scan_filter and not L._tries_here)
    _sweep["(?m)^\\[(\\w+)\\]$"](["[ab]", "\n", "[", "a", "]", " ", "x [a]\n"])


def test_attempts_behind_a_match() raises:
    """They are made on credit, which failures and long ones use up."""
    comptime T = Regex["(?:[a-z][0-9]){1,9}"]
    assert_true(T._lf_sbt_first)
    _sweep["(?:[a-z][0-9]){1,9}"](
        ["a1", "b2c3", "d", "4", " ", "a1" * 20, "xyzw "]
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
