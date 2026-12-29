"""The token lane of the list verbs (tokens.mojo): matches read out of masks
over a window of 63 bytes.

`_sweep` runs the list verbs over texts of the pattern's own pieces, against
the Pike VM: dense, broken, at every length around a window, and with a match
longer than one now and then."""

from emberregex import Regex
from emberregex.engine import TOK_FAR, TOK_GAP, _NearGate
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _agree[p: String, by_search: Bool = False](text: String) raises -> Int:
    var re = Regex[p]()
    var want = re._pike_finditer(text)
    comptime if by_search:
        # The Pike VM knows no references. (No match here is empty.)
        want.clear()
        var pos = 0
        while True:
            var m = re.search(text, pos=pos)
            if not m.matched:
                break
            pos = m.end
            want.append(m^)
    var what = String(p, " on ", text)
    assert_equal(re.count(text), len(want), what)
    var all = re.finditer(text)
    assert_equal(len(all), len(want), what)
    var i = 0
    for m in re.iter(text):
        assert_true(i < len(want), what)
        assert_equal(m.start, want[i].start, what)
        assert_equal(m.end, want[i].end, what)
        assert_equal(all[i].start, want[i].start, what)
        assert_equal(all[i].end, want[i].end, what)
        for k in range(len(m.slots)):
            assert_equal(m.slots[k], want[i].slots[k], what)
            assert_equal(all[i].slots[k], want[i].slots[k], what)
        i += 1
    assert_equal(i, len(want), what)
    return i


def _sweep[p: String, by_search: Bool = False](pieces: List[String]) raises:
    assert_equal(Regex[p]._TOK.ok, HAS_FAST_BYTE_SHUFFLE)
    var seed = UInt64(20261228)
    var found = 0
    for round in range(160):
        var text = String()
        # Every length up to 154 bytes; some texts of 2 KB.
        var n = round if round < 155 else 2000
        while text.byte_length() < n:
            # Now and then the first piece in a run longer than a window.
            if _next(seed) % 40 == 0:
                for _ in range(58 + _next(seed) % 16):
                    text += pieces[0]
            text += pieces[_next(seed) % len(pieces)]
        found += _agree[p, by_search](text)
    assert_true(found > 160, p)


def test_captures_and_arms() raises:
    """Slots of the arm that was not taken, or of an attempt that failed
    behind the place where the arms meet, stay empty."""
    _sweep['(?m)(?:^|,)(?:"([^"\\n]*)"|([^,"\\n]*))'](
        ["ab", ",", '"', '"c,d"', "\n", ",x", "é"]
    )
    _sweep["((?:(\\s)=|[0-9a-f]{2}&))([0-9a-f]+)<"](
        [" =", "a1&", "b2", "<", "\t=c3<", "d4&e5<", "x"]
    )
    # With a reference the slots are written on the way in.
    _sweep["(?:(\\d)=|\\d[a-c]*;)\\1?,", True](["1", "1;", "1=", "1,", ","])


def test_arms_of_no_width() raises:
    """`^` lets the walk through where only the comma leads to a match, and
    `$` a candidate at the end of the text, where there is no byte to take for
    granted."""
    _sweep["\\w+|$"](["ab", " ", "=", "\n", "é"])
    _sweep["(?:^|,)(\\d+)[-+ ]?"](["1", ",2", ",", "+", ",3-", "x"])


def test_no_choice_to_come_back_to() raises:
    """Loops, lazy ones too; a look at one byte on either side."""
    _sweep["\\b([a-c]\\w+?)=([^\\s;]+)(?=;)"](
        ["b", "abc=", "=", "x1", "ca12", " ", "ab=1", ";"]
    )
    _sweep["(?<=[a-c])\\d*(?=[A-C])"](["a", "b1C", "Ab", " ", "c", "AAAA"])


def test_runs_past_the_window() raises:
    """What fails where the window ends says nothing: a `$` behind a line of
    70 bytes."""
    _sweep["(?m)^[ \\t]*#(.*)$"](["x", "#", " ", "\n", " # x", "\t#"])


def test_a_word_edge_behind_a_loop() raises:
    """`\\b` does not hold between two bytes of a `\\w+`, but behind each pass
    of `\\w+ `: the last one may have to be given back."""
    _sweep["(?:[a-c]+ )+\\b[a-c]"](["ab ", "c", " ", "a ", ";"])
    # No pass at all: ` ` and the edge in front of the letters.
    assert_false(Regex[" [a-c]*\\b[a-c]{2}"]._TOK.ok)


def test_loops_and_references() raises:
    """General loops, `(?!\\1).` read out of a mask, whole passes of a counted
    body in a lookahead."""
    _sweep["([\"'])(?:(?!\\1).)*\\1", True](["ab", '"', '\\"', "\n", "c"])
    comptime BIG = "\\d(?=(?:\\d{3})+(?!\\d))"
    assert_equal(Regex[BIG]._TOK.whole_n, 3)
    assert_equal(Regex[BIG]._TOK.whole_at, 1)
    _sweep[BIG](["2", "134", " ", "5678", "x"])


def test_what_the_mask_of_starts_knows() raises:
    """The lookbehind in front of a match, and a lookahead for whole passes
    of a counted body: no attempt where they do not hold."""
    comptime P = "(?<![a-c])(?=(\\d{2})+(?!\\d))"
    assert_true(Regex[P]._TOK.prior >= 0)
    assert_equal(Regex[P]._TOK.whole_n, 2)
    assert_equal(Regex[P]._TOK.whole_at, 0)
    _sweep[P](["1", "a", "27", " ", "345", "é"])
    # The mask answers for the first pass of a loop only.
    comptime LOOP = "((?<=a)\\w)+,"
    assert_true(Regex[LOOP]._TOK.prior >= 0)
    _sweep[LOOP](["ab", "a", "aa,", ",", "aaaa", " "])
    # A body that is not whole passes of one class, or that need not end
    # where the run does.
    assert_equal(Regex["(?=(?:\\d{2})+)x*"]._TOK.whole, -1)
    assert_equal(Regex["(?=(?:\\d\\w)+(?!\\w))x*"]._TOK.whole, -1)


def _empty_sweep[p: String](pieces: List[String]) raises:
    assert_true(Regex[p]._EMPTY_RUN[0])
    var seed = UInt64(7)
    var found = 0
    for n in range(100):
        var text = String()
        while text.byte_length() < n:
            # Runs from one byte to more than QUIET_STEP.
            for _ in range(_next(seed) % 20):
                text += pieces[0]
            text += pieces[_next(seed) % len(pieces)]
        found += _agree[p](text)
    assert_true(found > 1000, p)
    # One walk to the end for each of these took 13 s.
    var re = Regex[p]()
    assert_equal(re.count("a" * 100_000), 100_001)


def test_empty_matches_of_a_run() raises:
    """Not tokens, but the same loops: an empty match at one letter of a word
    says the same of the rest of it (`_lane_empty_run`)."""
    _empty_sweep["(?:([a-z]+)=(\\d+);)*"](["a", "b=1;", "=", "é", "z=23;"])
    _empty_sweep["a*b|c?"](["a", "b", "c", "x", "cc"])


def test_which_patterns() raises:
    """A loop that may have to give back what the way on asks for, or a
    character of several bytes that a match may be empty inside of: not here."""
    comptime R = Regex
    assert_false(R["(\\w+)(\\d);"]._TOK.ok)
    assert_false(R["(?u)[a-é]*"]._TOK.ok)
    # Nor what another lane has a quicker way to: a byte that repeats, and
    # matches without a loop (the second took 160 times as long).
    assert_false(R["(\\w)\\1"]._TOK.ok)
    assert_false(R["[a-q][^u-z]{13}x"]._TOK.ok)
    # Attempts may fail one after the other only where nothing else is left.
    assert_equal(R["\\b(\\w+)\\s+\\1\\b"]._tok_patient, True)
    assert_false(R["(\\d+)(\\w*);"]._tok_patient)
    # But the bytes the second loop would take too may go to the first.
    assert_equal(R["(\\d+)(\\w*);"]._TOK.ok, HAS_FAST_BYTE_SHUFFLE)


def test_matches_far_apart() raises:
    """A match far on is no success for a pattern whose search lane scans for
    one byte and walks one loop, unless it is a long one."""
    comptime R = Regex
    comptime GAP = R[",\\s*"]._tok_gap
    assert_equal(GAP, TOK_GAP)
    assert_true(R["<(\\w+)[^>]*>"]._tok_gap > TOK_GAP)
    for m in [(20, 22, True), (21, 23, False), (40, 60, True), (-1, -1, False)]:
        var gate = _NearGate()
        gate.token((m[0], m[1]), 0, GAP, TOK_FAR)
        assert_equal(gate.asked(), m[2])
    # Nor is its turn in the last few bytes of a text, and the gate is not
    # charged for that.
    var gate = _NearGate()
    assert_false(R[",\\s*"]._tok_turn(TOK_GAP, gate))
    assert_equal(gate.skip, 0)
    assert_true(R[",\\s*"]._tok_turn(TOK_GAP + 1, gate))
    assert_true(R["<(\\w+)[^>]*>"]._tok_turn(1, gate))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
