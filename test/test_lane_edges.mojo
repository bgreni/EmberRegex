"""Ways through the search lanes that take a text of a certain making: an
attempt that gives up half way, the second match where the first one ends, an
empty window. The lanes with a start plan are in test_start_plans.

Every pattern runs over texts put together from its own pieces, short ones and
some of a few KB, against the Pike VM. What a pattern is here for is pinned
beside it.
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


def test_class_runs() raises:
    comptime R = Regex["(?m)^\\w"]
    assert_equal(R._use_runs, HAS_FAST_BYTE_SHUFFLE)
    _sweep["(?m)^\\w"](["a", "\n", "-", "ab c", "\nx"])
    _no_window["(?m)^\\w"]("ab\nc")


def _no_window[p: String](text: String) raises:
    """A window that ends before it begins has nothing in it."""
    var re = Regex[p]()
    for pos in range(text.byte_length()):
        assert_false(re.is_match(text, pos + 1, pos))
        assert_equal(re.count(text, pos + 1, pos), 0)
        assert_false(re.search(text, pos + 1, pos).matched)
        assert_false(re.match(text, pos + 1, pos).matched)


def test_repeated_byte() raises:
    comptime R = Regex["(\\w)\\1"]
    assert_equal(R._leading_repeat, 2)
    # (No Pike VM for a backreference.) Runs that no match starts with.
    var re = R()
    for n in range(80):
        var blank = String(" ") * n
        var text = String("a", blank, "ba.", blank, "bb", blank, "--")
        var m = re.search(text)
        assert_equal(m.start, 2 * n + 4)
        assert_equal(m.end, 2 * n + 6)
        assert_equal(re.count(text), 1)
        assert_false(re.is_match(text, 2 * n + 5))


def test_end_of_line() raises:
    comptime R = Regex["(?s)^.*x$"]
    assert_true(R._whole_input and R._use_lf_dfa)
    _sweep["(?s)^.*x$"](["x", "a", "\n", "xx"])
    _sweep["(?m)(?:\\s[^a-c].*|a{0,2}c)$"]([" ", "c", "a", "\n", "xy", "aac"])
    comptime E = Regex["(?m)[a-c]{0,2}?$"]
    assert_true(E._use_lf_dfa and E._can_be_empty and E._lf_anchored_sbt)
    _sweep["(?m)[a-c]{0,2}?$"](["a", "bc", "x", "\n", "abc"])
    _no_window["(?m)[a-c]{0,2}?$"]("ab\nxc")


def test_lazy_loops() raises:
    # One whose loop is no single class, so nothing is tried in front of the
    # table; and one with a literal prefix, whose attempts are the
    # backtracker's.
    comptime G = Regex["(?m)(?:c{1}|[#:]|a|\\.)+?\\.a"]
    assert_true(G._use_lf_dfa and not G._lf_anchored_sbt)
    comptime L = Regex["(?m)ab[ab]+?ba"]
    assert_true(L._use_lf_dfa and L._lf_anchored_sbt and L._use_scan_filter)
    _sweep["(?m)(?:c{1}|[#:]|a|\\.)+?\\.a"]([".", "a", "c", "#:", " ", ".a"])
    _sweep["(?m)ab[ab]+?ba"](["ab", "ba", "a", "b", " ", "aab"])


def test_capture_lane() raises:
    comptime K = Regex["([A-Za-z_]\\w*): (\\d+)"]
    assert_true(K._use_dfa_span and K._use_rev_inner)
    comptime W = Regex["(?m)^(\\w+) (\\w+)"]
    assert_true(W._use_dfa_span and W._line_attempts)
    comptime O = Regex["(?:(x)|y)+"]
    assert_true(O._use_dfa_span and O._one_walk)
    _sweep["([A-Za-z_]\\w*): (\\d+)"](
        ["a", "b1", ": ", "12", " ", ":", "9_: 1"]
    )
    _sweep["(?m)^(\\w+) (\\w+)"](
        ["a", " ", "\n", "-", "\n-\n-\n-\n-\n-a", "bc d"]
    )
    _sweep["(?:(x)|y)+"](["x", "y", " ", "xy", "--"])
    _sweep["^(?:(a)|b)+c"](["a", "b", "c", "ab", "x"])
    # An empty match in UTF-8 mode: the lane makes the attempt at 0 itself.
    comptime B = Regex["(?u)^(?:(a)|b)*\\b"]
    assert_true(B._use_dfa_span and not B._near_ok)
    _sweep["(?u)^(?:(a)|b)*\\b"](["a", "b", "-", "ab"])
    for text in ["ab" * 1300, "ab" * 1300 + "-", "é" * 1300]:
        _agree["(?u)^(?:(a)|b)*\\b"](text, -1)


def test_from_the_end() raises:
    comptime E = Regex["([a-z]+) *$"]
    assert_equal(E._use_end, HAS_FAST_BYTE_SHUFFLE)
    _sweep["([a-z]+) *$"](["ab", " ", "-", "c d", "   "])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
