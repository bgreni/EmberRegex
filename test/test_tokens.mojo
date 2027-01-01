"""The token lane of the list verbs (tokens.mojo): matches read out of masks
over a window of 63 bytes.

`_sweep` runs the list verbs over texts of the pattern's own pieces, against
the Pike VM: dense, broken, at every length around a window, and with a match
longer than one now and then."""

from emberregex import Regex
from emberregex.engine import _lane_tok_least
from emberregex.flags import RegexFlags
from emberregex.tokens import TOK_NEAR, TokWindow, _NearGate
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
    _sweep["(?:(?:^)|,)(\\d+)[-+ ]?"](["1", ",2", ",", "+", ",3-", "x"])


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
    _sweep["(?m)^,(?:[0-9a-f]\\t)*(?:(\\s*);)?"](
        [",", "0\t", " ", "\n", ";", "x"]
    )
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


def test_a_loop_that_gives_back() raises:
    """Where one byte says whether the loop can be left, it is left at the last
    such place; in a run that ends with the window that is not known."""
    comptime LOOK = "[A-Z]+(?![a-z])|[A-Z]?[a-z]+"
    assert_true(Regex[LOOK]._TOK.gives.reduce_or() != 0)
    _sweep[LOOK](["AB", "c", "Def", " ", "GHi", "_", "K"])
    _sweep["([;:!]\\w*)\\d"]([";a", "1", "b", ";2", " ", "é"])
    # A lower bound that no window holds.
    _sweep["[a-c]{70,}|\\d"](["a", "bc", "1", " ", "abcabcab"])
    # The group of a loop over one class is its last byte.
    _sweep["=(\\w)*;"](["=", "ab", ";", "1", " ", "=c;"])


def test_runs_in_front_of_nothing() raises:
    """`TokPlan.then`: after the first attempt that failed, only the runs with
    the byte behind them that a match needs."""
    comptime KEY = "(\\w+)=([^&\\s]*)"
    assert_true(Regex[KEY]._TOK.then >= 0 and not Regex[KEY]._TOK.then_first)
    _sweep[KEY](["ab", " ", "=", "c=d", "&", "é", "x1 "])
    assert_true(Regex["\\s*,\\s*"]._TOK.then_first)
    _sweep["\\s*,\\s*"]([" ", "a", ",", "  ,", "\t, ", "b "])
    # An iterator that finds its matches in the search lane, one after the
    # other, whatever that keeps from match to match.
    var text = String()
    for i in range(20):
        text += String("k", i, "=v") + " x" * (100 + 7 * i)
        assert_equal(_agree[KEY](text), i + 1)


def test_the_count_that_looks_ahead() raises:
    """It takes over between two matches of a window (`TokWindow.leave`)."""
    _sweep['"[^"]*"|\\w+'](["ab", '"', " ", '"c d"', "é", "e, f"])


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
    """A window with a match or two is no success for a pattern whose search
    lane scans for one byte and walks one loop; the gate hears of it once per
    window."""
    comptime R = Regex
    comptime C = R[",\\s*"]
    comptime assert C._tok_scans and not R["<(\\w+)[^>]*>"]._tok_scans
    var re = C()
    for m in [("a, b, c, d,", 0), ("a, b, c", 1)]:
        var text = String(m[0]) + "-" * 70
        var gate = _NearGate()
        var w = TokWindow(text.byte_length())
        var pos = 0
        var slots = Array[Int, C._num_slots](fill=-1)
        var rng = re._tok_next(text.as_bytes(), pos, w, gate, slots)
        assert_equal(rng[0], 1)
        assert_equal(gate.skip, m[1])
        # The rest of the window, whatever the gate says.
        while w.starts != 0:
            rng = re._tok_next(text.as_bytes(), pos, w, gate, slots)
            assert_true(rng[0] > 1)
        assert_equal(gate.skip, m[1])
        # Then it is asked.
        rng = re._tok_next(text.as_bytes(), pos, w, gate, slots)
        assert_equal(rng[0], -1)
        assert_equal(gate.skip, 1 - m[1])
    assert_equal(C._near_gate(62, 0).skip, 1)
    # Windows full of places that begin no match are no success either.
    comptime AT = R["@\\w\\d*"]
    var none = "@ " * 200
    var strict = _NearGate()
    var v = TokWindow(none.byte_length())
    var free = Array[Int, AT._num_slots](fill=-1)
    var since = 0
    for backoff in [1, 1, 3]:
        _ = AT()._tok_next(none.as_bytes(), since, v, strict, free)
        assert_equal(strict.backoff, backoff)
    # Two loops behind one byte take their time in the walk: a window with one
    # match is no failure there (tags 36 bytes apart: 1.6 times as long).
    comptime LEAST = _lane_tok_least[",\\s*", RegexFlags()]()
    assert_true(LEAST[0] == TOK_NEAR and LEAST[1])
    comptime TAGS = _lane_tok_least["<(\\w+)[^>]*>", RegexFlags()]()
    assert_true(TAGS[0] == 2 and not TAGS[1])
    # Side by side they stay this lane's from window to window.
    var dense = "ab, " * 50
    var gate = _NearGate()
    var w = TokWindow(dense.byte_length())
    var pos = 0
    var slots = Array[Int, C._num_slots](fill=-1)
    for i in range(50):
        pos = re._tok_next(dense.as_bytes(), pos, w, gate, slots)[1]
        assert_equal(pos, 4 * i + 4)
    assert_equal(re._tok_next(dense.as_bytes(), pos, w, gate, slots)[1], -1)
    assert_true(pos > dense.byte_length())
    # Another pattern's first match is this lane's in a text of two windows.
    comptime K = R["(\\w+)=([^&\\s]*)"]
    assert_equal(K._near_gate(128, 0).skip, 0)
    assert_equal(K._near_gate(129, 0).skip, 1)


def test_a_short_text_without_the_literal() raises:
    """A list verb asks a short text for the whole literal that every match
    contains, not for its rarest byte alone."""
    comptime P = "(\\d+)\\.(\\d+)ms"
    var re = Regex[P]()
    for m in [
        ("1.5 more", True),
        ("v1.2, s", True),
        ("", True),
        ("m", True),
        ("1.5 ms", False),
        ("1.5ms", False),
    ]:
        var text = String(m[0])
        for n in [0, 50]:
            var all = "-" * n + text
            var start = 0
            var at = -1
            assert_equal(re._listed_absent(all.as_bytes(), start, at), m[1])
    _sweep[P](["1", "23", ".", "ms", "m", "s", " ", "4.5ms"])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
