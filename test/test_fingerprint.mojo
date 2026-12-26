"""The start scans of fingerprint.mojo and gap.mojo: neither passes a start
the pattern matches at, or answers "none" ahead of one; and the verbs that
run on them."""

from emberregex import Regex
from emberregex.executor import heapbt_match
from emberregex.fingerprint import (
    build_fingerprint,
    fingerprint_find,
)
from emberregex.gap import GapAt, build_gap_plan, gap_part_absent, gap_seek
from emberregex.nfa import _build_static_nfa, split_cycle_flags
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _sweep[
    pattern: String,
    gap: Bool,
    word_start: Bool,
    exact: Bool,
](alphabet: StaticString, planted: List[String]) raises:
    """Every length 0..190, starts across it, against the heap walk at each
    position the scan passed over."""
    comptime nfa_c = _build_static_nfa(pattern)
    comptime fp = build_fingerprint(nfa_c, word_start, not gap)
    comptime plan = build_gap_plan(nfa_c, split_cycle_flags(nfa_c), gap)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(plan.valid if gap else fp.valid, pattern)
        assert_true(gap or fp.exact == exact, pattern)
        var nfa = materialize[nfa_c]()
        var ab = alphabet.as_bytes()
        var seed = UInt64(20261225)
        var found = 0
        for n in range(191):
            for _ in range(4):
                # Exactly `n` bytes on the heap.
                var text = List[Byte](capacity=n)
                for _ in range(n):
                    text.append(ab[_next(seed) % len(ab)])
                if n > 0:
                    for _ in range(_next(seed) % 3):
                        var w = planted[_next(seed) % len(planted)].as_bytes()
                        var at = _next(seed) % n
                        for i in range(len(w)):
                            if at + i < n:
                                text[at + i] = w[i]
                var input = Span(text)
                var start = 0 if n == 0 else _next(seed) % min(n, 9)
                var state = GapAt()
                while start <= n:
                    var r: Int
                    comptime if gap:
                        r = gap_seek[plan=plan](input, start, state)
                        var fresh = GapAt()
                        if gap_part_absent[plan=plan](input, start, fresh):
                            assert_true(r < 0)
                    else:
                        r = fingerprint_find[fp=fp](input, start)
                    var stop = n + 1 if r < 0 else r
                    var slots = Array[Int, 0](uninitialized=True)
                    for q in range(start, stop):
                        assert_true(
                            heapbt_match(nfa, input, nfa.start, q, slots) < 0,
                            String(pattern, ": passed the match at ", q),
                        )
                    if r < 0:
                        break
                    assert_true(r >= start and r + fp.min_len <= n)
                    found += 1
                    start = r + 1
        assert_true(found > 80, String(pattern, ": ", found, " candidates"))


def test_exact_offsets() raises:
    _sweep["[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}", False, False, True](
        "0a-9f-3 g", ["01234567-89ab-cdef", "0123456-789ab-cdef"]
    )
    # Near misses: the scan falls back to more offsets.
    _sweep["\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d", False, False, True](
        "0123456789", ["2025-12-17T22:00", "2025-12-17 22:00", "2025-12-17"]
    )
    # The rarest set is 40 offsets in; the check has two blocks.
    _sweep["[a-q][^u-z]{40}#[0-9]", False, False, True](
        "abcuqz", ["a", "abcabcabcabcabcabcabcabcabcabcabcabcabcabc#1", "#1"]
    )


def test_word_start() raises:
    _sweep["\\b[A-Z][0-9][A-Z]\\b", False, True, True](
        "A1B x", ["A1B", " A1B ", "xA1B"]
    )


def test_buckets() raises:
    _sweep[
        "(?:select|insert|update|delete|from|where|join|order|[0-9]{3}x)",
        False,
        False,
        False,
    ]("selctfromwhi 12x", ["select", "from", "join", "123x", "order", "upd"])


def test_gaps() raises:
    # The word before a literal, a line before one, a bounded gap, and a
    # class instead of a literal.
    _sweep["[a-c]+xyz", True, False, False]("abcx .", ["abxyz", "xyz", "cxyz"])
    _sweep["(?m)^[ ]*#.*?kod[:=]", True, False, False](
        "# k\n:", ["#kod:", "\n # x kod=", "kod:"]
    )
    _sweep["[a-d ]{2,9}Q[0-9]", True, False, False](
        "abcd Q", ["Q1", "ab Q7", "aQ3"]
    )
    _sweep["\\b[a-z]+[0-9]\\b", True, False, False](
        "abcdefghij .-", ["a1", "7", "zz9", "a1b"]
    )
    # Two ways to the anchor, of 1 and of 4 bytes, one of them a loop's.
    _sweep["(?:[ab]+|c...)~(?:x|yy)", True, False, False](
        "abc.~", ["ab~x", "c...~yy", "~x"]
    )


def test_concedes() raises:
    """A scan whose candidates keep failing its own check stops, with
    everything before that position ruled out."""
    comptime fp = build_fingerprint(_build_static_nfa("[0-9]{12}[a-z][0-9]{3}"))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var text = "7" * 3000 + "123456789012a345"
        var conceded = 0
        var start = 0
        while True:
            var r = fingerprint_find[fp=fp, concede=True](
                text.as_bytes(), start
            )
            var want = fingerprint_find[fp=fp](text.as_bytes(), start)
            if r >= -1:
                assert_equal(r, want)
                break
            conceded += 1
            assert_true(-2 - r > start and want >= -2 - r)
            start = -2 - r
        assert_true(conceded > 0)
        # Not where a candidate in a while fails.
        assert_equal(
            fingerprint_find[fp=fp, concede=True](
                (("a" * 100 + "1234567890123") * 90).as_bytes(), 0
            ),
            -1,
        )


def test_second_anchor() raises:
    """Lines that all have the first anchor, and none the second: the scan
    asks for that one when the first has stopped paying."""
    comptime P = "(?m)^(\\w+) \\d\\d:\\d\\d ([a-z]+): (.*)$"
    comptime nfa = _build_static_nfa(P)
    comptime plan = build_gap_plan(nfa, split_cycle_flags(nfa), True)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(plan.valid)
        assert_true(plan.other.valid)
        assert_true(Regex[P]._use_gap)
        var re = Regex[P]()
        var text = "Jan 12:34 cron started\n" * 200
        assert_false(re.is_match(text))
        assert_equal(re.count(text), 0)
        text += "Feb 12:35 cron: done\n"
        assert_equal(re.count(text), 1)
        var m = re.search(text)
        assert_equal(m.start, 4600)
        assert_equal(m.group_str(text, 3), "done")


def test_credit() raises:
    """What `GapAt.credit` allows: spent it stays spent."""
    var at = GapAt()
    for _ in range(100):
        at.earn(1000, 32)
    var left = at.credit
    while at.credit >= 0:
        at.earn(1, 33)
    assert_true(left > 1000 and left < 10000)
    at.earn(10000, 0)
    assert_true(at.credit < 0)


def test_near() raises:
    """`GapAt.near`: one look per match, and fewer matches that get one
    while it finds nothing."""
    var at = GapAt()
    var looks = 0
    for _ in range(1000):
        if at.near_now():
            looks += 1
            at.near = 1
            # That candidate failed.
            assert_false(at.near_now())
        assert_false(at.near_now())
        at.matched()
    assert_true(looks > 10 and looks < 40)
    looks = 0
    for _ in range(1000):
        if at.near_now():
            looks += 1
            at.near = 1
        at.matched()
    assert_true(looks > 800)


def test_no_fingerprint() raises:
    # A match of one byte, sets that are everywhere, a start that is
    # nothing but lookahead text.
    comptime one = build_fingerprint(_build_static_nfa("[a-f]x?"))
    comptime wide = build_fingerprint(_build_static_nfa("[a-z ]{8}"))
    assert_false(one.valid)
    assert_false(wide.valid)


def test_lane() raises:
    """The lanes the prefilter serves, and those that keep their own."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        # Capture-free: attempts on the classic table.
        assert_true(Regex["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"]._fp_attempts)
        # A pivot byte at an unknown distance is not a fingerprint.
        assert_false(Regex["[a-z.]+@[a-z.]+"]._use_fp)
        # A literal prefix keeps its scanner.
        assert_false(Regex["ab[0-9]-[0-9]"]._use_fp)


def test_attempts() raises:
    """`_plan_next_match`: matches behind failed candidates, dense ones, one
    whose leftmost-first end is not the longest, and none."""
    comptime R = Regex["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"]
    var re = R()
    var text = String()
    for _ in range(300):
        text += "K1A 0C "
    text += "K1A 0C9 M5V3L9M5V 3L9"
    var got = re.findall(text)
    assert_equal(len(got), 3)
    assert_equal(got[0], "K1A 0C9")
    assert_equal(got[1], "M5V3L9")
    assert_equal(got[2], "M5V 3L9")
    assert_equal(re.search(text).start, 2100)
    assert_true(re.is_match(text))
    assert_false(re.is_match(text.as_bytes()[:2100]))


def test_plan_scan() raises:
    """`_plan_scan`. Behind the dot of `b.9@` it is back in its start state
    with the match still alive, and the plan's next candidate is not where
    that one begins."""
    comptime R = Regex["\\w+(?:\\.\\w+)*@[a-z]+\\.(?:com|org)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap and R._plan_stops[0] >= 0)
    var re = R()
    for n in range(100):
        # On either side of the length from which the plan is asked.
        var text = "rg@b.9@x.com, a@b" + " " * (2 * n)
        var m = re.search(text)
        assert_equal(m.start, 3)
        assert_equal(m.end, 12)
        assert_equal(re.count(text), 1)
        assert_true(re.is_match(text))


def test_lane_makes_the_attempt() raises:
    """`_plan_lane` on a lane whose attempts are the backtracker's: the one
    close by, what follows when it fails, and a match that the plan found."""
    comptime R = Regex["((\\w+)(-(\\w+))*)@(\\w+)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap and R._lf_anchored_sbt)
        assert_true(R._plan_min_rest < 130)
    var re = R()
    var pieces: List[String] = ["ab", "-", " ", "x-y@z", "@", "; ", "one two "]
    var seed = UInt64(5)
    for n in range(130, 420, 7):
        var text = String()
        while text.byte_length() < n:
            text += pieces[_next(seed) % len(pieces)]
        var at = 0
        while True:
            var want = re._pike_search(text, at)
            var got = re.search(text, at)
            assert_equal(got.matched, want.matched)
            if not want.matched:
                break
            assert_equal(got.start, want.start)
            assert_equal(got.end, want.end)
            for k in range(1, 6):
                assert_equal(got.group_str(text, k), want.group_str(text, k))
            at = want.end


def test_blank_line_is_a_start() raises:
    """`_plan_near` under `(?m)^`: a match that begins at a blank line, right
    where the search does."""
    comptime R = Regex["(?m)^\\s*#.*?kod"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap)
    var re = R()
    var text = "xx\n\n\n\n# a kod" + "abc " * 600
    for at in range(3, 7):
        assert_equal(re.search(text, at).start, at)
    assert_equal(re.search(text).start, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
