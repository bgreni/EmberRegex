"""Start plans that are asked late, behind the attempts of the lane's own scan, and
those of short texts. Every pattern against the Pike VM, over texts of its own
pieces (see test_start_plans).
"""

from emberregex import Regex
from emberregex.gap import GapAt
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_true, TestSuite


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


def test_plan_behind_the_scan_for_one_byte() raises:
    """The lane makes a few attempts where its byte stands, and the plan takes
    over from them: an anchor on every line, and the one that they lack."""
    comptime Q = Regex['"([a-z]+) (\\S+) at/[\\d.]+" 50([234]) ']
    assert_true(Q._use_dfa_span)
    assert_equal(Q._plan_late, HAS_FAST_BYTE_SHUFFLE)
    assert_equal(Q._gap_turns, HAS_FAST_BYTE_SHUFFLE)
    _sweep['"([a-z]+) (\\S+) at/[\\d.]+" 50([234]) '](
        ['"ab c', ' at/1.2"', " 503 ", ' 200 "x" ', '"', '"a / at/2" 502 ']
    )
    _long['"([a-z]+) (\\S+) at/[\\d.]+" 50([234]) '](
        ['"ab /c at/1.1" 200 -\n', '"x" 503 '],
        '"get /x at/1.1" 503 ',
    )
    # A text without the anchor looked for first is not read for the other one,
    # one that has it is, once.
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var re = Q()
        for unit in ['"ab /c at/1.1" 200 - ', '"ab /c" 503 - ']:
            var text = unit * 200
            var gap = GapAt(True)
            gap.begin()
            assert_equal(re._plan_candidate(text.as_bytes(), 0, gap, 32), -1)
            assert_equal(gap.asked, "50" in unit)
    # Without groups, over text whose every other byte is the first one.
    comptime I = Regex["(?u)[А-ЯЁ][а-яё]+ [А-ЯЁ]\\."]
    assert_equal(I._plan_late, HAS_FAST_BYTE_SHUFFLE)
    _long["(?u)[А-ЯЁ][а-яё]+ [А-ЯЁ]\\."](["Иван Б ", "А. "], "Петров В.")


def test_plan_on_a_line() raises:
    """Where many bytes can begin a match the plan is asked on a short text,
    too, from the first of them on."""
    comptime Q = Regex["(?i)\\b(?:union\\s+all|drop\\s+it|or\\s+1)\\b"]
    assert_true(Q._use_lf_dfa and Q._plan_stops_often)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(Q._use_fp and Q._plan_min_rest == 64)
    _sweep["(?i)\\b(?:union\\s+all|drop\\s+it|or\\s+1)\\b"](
        ["order ", "union ", "all", "DROP it", " or", " 1", "- - - - ", "for 1"]
    )
    comptime D = Regex["(\\d+)-(\\d+)-(\\d+)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(64 <= D._plan_min_rest < 96)
    _sweep["(\\d+)-(\\d+)-(\\d+)"](["12", "-", "1-2-3", "x", " ab cd ef "])
    # A first byte that no text is taken to have.
    comptime Z = Regex["[\\x01\\x02](?:ab|cd)x?"]
    assert_true(Z._plan_stops_often)
    var z = Z()
    assert_equal(z.search("ab \x02cdx").end, 7)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
