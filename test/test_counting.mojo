"""The counting automaton of counting.mojo: what has one, its tally against the
heap walk's, and `count()` going over to it and back."""

from emberregex import Regex
from emberregex.counting import COUNT_STRETCH, build_count_plan, count_walk
from emberregex.executor import heapbt_match
from emberregex.nfa import _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_lfdfa import build_lf_dfa
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _text(mut seed: UInt64, pieces: List[String], n: Int) -> List[Byte]:
    var text = List[Byte](capacity=n)
    while len(text) < n:
        for b in pieces[_next(seed) % len(pieces)].as_bytes():
            if len(text) < n:
                text.append(b)
    return text^


def test_count_walk() raises:
    """Match by match as the heap walk finds them, at every length, from a few
    starts, with a match open at the end or not, and over whole stretches."""
    var patterns: List[String] = [
        "[0-9]+-[A-Z]{2}",
        "(\\w+)=(\\w+)",
        "<[a-z]+ .*?>",
        "ab|a",
        "a+?b*",
        "[^a]|aa+",
    ]
    var pieces: List[String] = ["12-AB", "a", "b", "=", "<a b>", " ", "-", "\n"]
    var seed = UInt64(20261226)
    for pattern in patterns:
        var nfa = _build_static_nfa(pattern)
        var plan = build_count_plan(build_lf_dfa(nfa, True), True)
        assert_true(plan.valid, pattern)
        var total = 0
        for k in range(150):
            var n = k if k < 144 else (k - 141) * COUNT_STRETCH // 2 + k % 3
            var text = _text(seed, pieces, n)
            var pos = 0 if n == 0 else _next(seed) % min(n, 9)
            var got = count_walk(
                Span(text),
                pos,
                plan.masks.unsafe_ptr(),
                plan.start,
                plan.mark,
                plan.open,
                1 << 40 if k % 2 == 0 else 0,
            )
            # (All of them are within reach of a stretch.)
            assert_true(got[1] == n or k % 2 == 1)
            var want = 0
            var p = pos
            while p < got[1]:
                var slots = Array[Int, 4](fill=-1)
                var end = heapbt_match(nfa, Span(text), nfa.start, p, slots)
                if end > 0:
                    want += 1
                p = max(end, p + 1)
            assert_equal(got[0], want, String(pattern, " ", n))
            total += want
        assert_true(total > 100)


def test_what_has_no_plan() raises:
    """A match that may still grow behind bytes that do not belong to it, an
    empty one, anchors, and too many states."""
    var patterns: List[String] = [
        "\\d+(?:\\.\\d+)?",
        "a*",
        "^a+b",
        "a+b$",
        "\\bfo+",
        "[a-c]x{16,20}y",
    ]
    for pattern in patterns:
        var dfa = build_lf_dfa(_build_static_nfa(pattern), True)
        assert_false(build_count_plan(dfa, True).valid, pattern)


def test_count_goes_over_and_back() raises:
    """Matches far apart, dense, and far apart again; and in a window."""
    comptime R = Regex["[0-9]+-[A-Z]{2}"]
    assert_equal(R._count_plan.valid, HAS_FAST_BYTE_SHUFFLE)
    var re = R()
    var seed = UInt64(5)
    var dense: List[String] = ["12-AB ", "2025-10-31 ", "x-Y ", "7-Zz "]
    var text = String()
    for part in range(5):
        for _ in range(900):
            text += dense[_next(seed) % 4]
            if part % 2 == 0:
                text += "no numbers in these words, " * (1 + _next(seed) % 4)
    var n = text.byte_length()
    for k in range(40):
        var pos = _next(seed) % n if k > 0 else 0
        var endpos = pos + _next(seed) % (n - pos + 1) if k > 0 else n
        assert_equal(
            re.count(text, pos, endpos), len(re.finditer(text, pos, endpos))
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
