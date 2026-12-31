"""`(?:^|/)x`: a pattern that begins with a group of which one arm is `^`. One
attempt at the start of the text, and behind it the search for the pattern
without that arm (`Regex._mid`). Every pattern against the Pike VM, over texts
of its own pieces.
"""

from emberregex import Regex
from emberregex.nfa import _build_static_nfa, nfa_pack
from std.collections import Array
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


def test_an_arm_for_the_start_of_the_text() raises:
    """`(?:^|/)x`: one attempt at the start, and behind it the search for the
    pattern without that arm."""
    comptime P = "(?:^|/)\\.[^/.]"
    assert_equal(comptime (Regex[P]._mid), "(*-^)" + P)
    assert_true(Regex[P]._each_mid)
    _sweep[P]([".a", "/", ".", "/.b", "x"])
    # An arm in front of `^` comes first at 0 as well, the group's slots are
    # the pattern's own, and an empty match at 0 is followed from 1 on.
    _sweep["(,|a|^)(b?)"]([",", "a", "b", "ab", "x"])
    # Matches that can be empty behind the start: the list verbs stay.
    comptime E = "(a?|^)(b?)"
    assert_true(Regex[E]._mid.byte_length() > 0 and not Regex[E]._each_mid)
    _sweep[E](["a", "b", "x", " "])
    # The arm hides nothing from a search that begins at a literal inside or
    # at the end of the text, and a start plan is better than a common byte.
    assert_equal(comptime (Regex["(?:^|[^a-z])if(?:[^a-z]|$)"]._mid), "")
    assert_equal(comptime (Regex["(^|/)([^/]+)$"]._mid), "")
    # No attempt at the start before the `=` was seen: with one load in a
    # short text, in a long one because the attempt may walk far.
    comptime C = "(?:^|;)\\s*(\\w+)="
    assert_equal(comptime (Regex[C]._mid), "")
    var re = Regex[C]()
    var slots = Array[Int, Regex[C]._num_slots](fill=-1)
    var far = " " * 100
    for t in ["nothing", far]:
        assert_equal(re._at_text_start(t.as_bytes(), slots), -2)
    far += "a="
    assert_equal(re._at_text_start(far.as_bytes(), slots), 102)


def test_patterns_without_their_start_arm() raises:
    def cut(p: String, want: String) raises:
        assert_true(_build_static_nfa(p, 0).start_arm, p)
        ref nfa = _build_static_nfa("(*-^)" + p, 0)
        assert_false(nfa.start_arm, p)
        assert_equal(nfa_pack(nfa), nfa_pack(_build_static_nfa(want, 0)), p)

    cut("(?:^|/)x", "(?:/)x")
    cut("(?is)([^]|)a]|\\A|(?:b|\\)))x", "(?is)([^]|)a]|(?:b|\\)))x")
    cut("(?P<n>a|^|b)x", "(?P<n>a|b)x")
    cut("(?:(?:^|[[:alpha:]])x)", "[[:alpha:]]x")
    cut("(?:^|/)[a-z]+", "/[a-z]+")
    for p in [
        "(?:^)x",
        "(?:^|^)x",
        "(?:^|a)x|y",
        "(?:^a|b)x",
        "(?:a|b)^|c",
        "(?m)(?:^|a)x",
        "(?i:^|a)x",
        "(?:\\b|a)x",
        "(?=^|a)x",
        "a(?:^|b)x",
        "(?:^|a)*x",
    ]:
        assert_false(_build_static_nfa(p, 0).start_arm, p)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
