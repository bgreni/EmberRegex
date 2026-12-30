"""The counting automaton of counting.mojo: what has one, its tally against the
heap walk's, and `count()` going over to it and back. And the count of
ahead.mojo, whose walks stop where the last one has been."""

from emberregex import Regex
from emberregex.ahead import (
    AHEAD_FIRST,
    AHEAD_LATER,
    Ahead,
    AheadTable,
    looks_ahead,
)
from emberregex.counting import COUNT_STRETCH, build_count_plan, count_walk
from emberregex.executor import heapbt_match
from emberregex.nfa import _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_bytes import table_bytes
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


def test_ahead() raises:
    """The walks that remember what leads nowhere, against the heap walk's
    matches: with anchors, empty matches and states that differ behind a
    word."""
    var patterns: List[String] = [
        ".*[^A-Z]|[A-Z]",
        "[^;]*;|\\S+",
        "(a[a-z ]*=|b[a-z]*!)?[a-z]|=",
        "[a-z]+@[a-z.]+z|[a-z]",
        "(?:[^*]|[*]+[^*/])*[*]+/;|.",
        "(?:([a-z]+):)*(\\d*)",
        "\\ba.*!|\\w\\b|(?m:^)[^=]*=|c$",
        "(?:a*b)?(?m:$)|[a-z]",
    ]
    var pieces: List[String] = [
        "A", "BCD", "a", "b", '"', " ", "=", "@", "xyz", "/*", "*", "\n",
        "abcabcabcabcabcabcabcabc", "/", "!", "HHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH",
    ]  # fmt: skip
    var seed = UInt64(20261230)
    for pattern in patterns:
        var nfa = _build_static_nfa(pattern)
        var d = build_lf_dfa(nfa, True)
        assert_true(looks_ahead(d), pattern)
        var table = table_bytes[DType.int8](d.table, len(d.table))
        var flags = List[UInt8]()
        for f in d.flags:
            flags.append(UInt8(f))
        # Last a text that every walk reads to its end, some thousand matches.
        for k in range(61):
            var text = _text(seed, pieces, k)
            if k == 60:
                text = List[Byte](length=30000, fill=Byte(ord("A")))
                if "[a-z" in pattern:
                    text = List[Byte](length=30000, fill=Byte(ord("a")))
                elif "\\S" in pattern or "\\b" in pattern:
                    for i in range(30000):
                        text[i] = Byte(ord("a" if i % 2 else " "))
            var far = Ahead[DType.uint128](AHEAD_FIRST)
            if 0 < k % 4:
                # Marks from the first match on.
                far.read = 1 << 20
            var pos = 0
            var matches = 0
            while pos <= len(text):
                var end = far.walk[False](
                    Span(text),
                    pos,
                    table.unsafe_ptr(),
                    flags.unsafe_ptr(),
                    AheadTable(d),
                )[1]
                if k < 60:
                    var want = -1
                    var p = pos
                    while want < 0 and p <= len(text):
                        var slots = Array[Int, 4](fill=-1)
                        want = heapbt_match(
                            nfa, Span(text), nfa.start, p, slots
                        )
                        p += 1
                    assert_equal(end, want, String(pattern, " from ", pos))
                    # (An empty match: one position on.)
                    pos = p - 1
                if end < 0:
                    break
                matches += 1
                pos = max(end, pos + 1)
            if k == 60:
                assert_true(far.room != 0, pattern)
                assert_true(matches >= 9000, pattern)
    # The first walks go no further for a match than what they have waited for
    # pays; each that comes to nothing lets the next one go twice as far.
    var d = build_lf_dfa(_build_static_nfa("a.*!|a"), True)
    var table = table_bytes[DType.int8](d.table, len(d.table))
    var flags = List[UInt8](length=d.num_states, fill=0)
    var text = List[Byte](length=700, fill=Byte(ord(" ")))
    text.append(Byte(ord("a")))
    text.resize(20701, Byte(ord(" ")))
    var far = Ahead[DType.uint8](AHEAD_FIRST)
    var later = 0
    while True:
        var r = far.walk[False](
            Span(text),
            0,
            table.unsafe_ptr(),
            flags.unsafe_ptr(),
            AheadTable(d),
        )
        if r[1] != AHEAD_LATER:
            assert_equal(r[1], 701)
            break
        later += 1
    assert_equal(later, 4)
    # That one read to the end, and so do the next ones no more: a byte per
    # place is little enough for all that is left.
    assert_equal(far.room, 20701)
    for pattern in [
        "[a-z]+",
        "\\d+(?:\\.\\d+)?",
        "ab?c?d?e?|x",
        "a*",
        "\\bab\\b|\\bc\\b",
    ]:
        var nfa = _build_static_nfa(String(pattern))
        assert_false(looks_ahead(build_lf_dfa(nfa, True)), pattern)


def test_verbs_look_ahead() raises:
    """The list verbs go over to that walk and back: against a search from the
    end of each match, which does not have it."""
    comptime R = Regex['[^"]*"|(\\S)\\S*']
    comptime assert R._ahead
    comptime assert not R._count_plan.valid
    var re = R()
    var seed = UInt64(7)
    for n in [3, 100, 700, 9000]:
        var pieces: List[String] = ["ab ", "c", " ", "d e f g h i j k "]
        if n > 1000:
            pieces.append(String("x" * 900, " "))
        var text = _text(seed, pieces, n)
        for _ in range(2):
            var want = List[Tuple[Int, Int, Int]]()
            var m = re.search(Span(text))
            while m.matched:
                want.append((m.start, m.end, m.group_span(1)[0]))
                m = re.search(Span(text), m.end)
            assert_equal(re.count(Span(text)), len(want))
            var spans = re.spans(Span(text))
            assert_equal(len(spans), len(want))
            var i = 0
            for got in re.iter(Span(text)):
                assert_true(
                    want[i] == (got.start, got.end, got.group_span(1)[0])
                )
                assert_true(spans[i] == (got.start, got.end))
                i += 1
            assert_equal(i, len(want))
            text[n // 2] = Byte(ord('"'))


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
