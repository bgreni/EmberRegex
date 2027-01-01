"""`search` and `is_match` look for the first match in windows of 63 bytes
before they enter a lane (`Regex._first_match`): every length and every start
around the windows' edges against the Pike VM."""

from emberregex import Regex
from emberregex.choices import lead_run, most_bytes
from emberregex.executor import heapbt_match
from emberregex.nfa import _build_static_nfa, split_cycle_flags
from emberregex.optimize import (
    extract_first_byte_bitmap,
    extract_required_byte,
)
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE, ByteBits, bits_of
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _text(mut seed: UInt64, pieces: List[String], n: Int) -> String:
    var text = String()
    while text.byte_length() < n:
        text += pieces[_next(seed) % len(pieces)]
    return String(StringSpan(unsafe_from_utf8=text.as_bytes()[:n]))


def _agree[p: String](text: String, pos: Int) raises -> Bool:
    var re = Regex[p]()
    var what = String(p, " from ", pos, " on ", text)
    var want = re._pike_search(text, pos)
    var got = re.search(text, pos)
    assert_equal(got.start, want.start, what)
    assert_equal(got.end, want.end, what)
    for k in range(len(got.slots)):
        assert_equal(got.slots[k], want.slots[k], what)
    assert_equal(re.is_match(text, pos), want.matched, what)
    return want.matched


def _sweep[p: String](pieces: List[String], hit: String) raises:
    """`pieces` seldom make a match by themselves, `hit` is one."""
    assert_true(Regex[p]._by_window, p)
    var seed = UInt64(20261231)
    var hits = 0
    for n in range(330):
        var text = _text(seed, pieces, n)
        hits += Int(_agree[p](text, 0))
        hits += Int(_agree[p](text + hit, _next(seed) % (n + 1)))
        hits += Int(_agree[p](text + "\n" + hit + text, 0))
    assert_true(hits > 330, p)


def test_windows() raises:
    # One walk without a budget: a loop that is walked once, a literal and a
    # run that has to end in it.
    comptime Mail = "(\\w+)@(\\w+)\\.com"
    assert_true(Regex[Mail]._window_must.there())
    _sweep[Mail](["ab", "@", ".com", " ", "-", "a@b "], "x@yz.com")
    # Only where words begin, on the backtracker lane.
    comptime Size = "\\b(\\d+)(?:\\.\\d+)?\\s?[KM]B(?!x)"
    assert_true(Regex[Size]._use_word_start and not Regex[Size]._use_lf_lane)
    _sweep[Size](["1", "23", "a", " ", "K", ".5", "KB", "7KBx "], " 1.5 MB")
    # Most bytes can begin a match, and nothing says which: behind the attempt
    # at the start the lane goes on.
    comptime Any = "([a-n][a-z]x|[e-t]z|zz)"
    assert_true(Regex[Any]._window_blind)
    _sweep[Any](["no", "tab", " ", "e", "b", "-"], " qz")
    # A match begins one to three bytes in front of a literal.
    comptime Tight = "([a-c]{1,3})::(\\d)"
    assert_equal(Regex[Tight]._window_must.low, 1)
    assert_equal(Regex[Tight]._window_must.high, 3)
    _sweep[Tight](["a", "bc", ":", "::", " ", "1", "-"], "c::7")
    # Every match begins with a literal.
    comptime Head = "ver(\\d+)\\.(\\d+)"
    _sweep[Head](
        ["ver", "ve", "er", "1", ".", " ", "ver12", "ver1.x"], "ver3.10"
    )
    # Two bytes of it at their places are no place to try.
    var more = UInt64(0)
    var parts = "- vxr1.2 vex1.2 xer1.2"
    var p = Regex[Head]()._window_next(parts.as_bytes(), 0, 126, False, more)
    assert_equal(p, -1)
    # Nearly every byte can begin a match, and the walk needs no budget.
    comptime Most = "\\\\[a-c]|[^\\\\]x"
    assert_false(Regex[Most]._strategy.first_byte_useful)
    _sweep[Most](["a", "\\", "\\d", "- ", "\n"], "-x")


def test_windows_with_a_budget() raises:
    # From line start to line start.
    comptime Line = "(?m)^(\\w+): (\\d+)$"
    _sweep[Line](["ab", ": ", "\n", "x: 1y\n", "12"], "k: 80")
    # More than one way at most bytes: the attempts have a budget, and the
    # lane goes on where one has spent it.
    comptime Amb = "((?:\\w+\\.?)+)@"
    assert_false(Regex[Amb]._never_raises)
    _sweep[Amb](
        ["ab", ".", " ", "a.b.c", "abcabcabcabcabcabcabcabcabc"], "a.b@"
    )
    # One attempt.
    comptime One = "^((?:\\w+\\.?)+)@"
    assert_true(Regex[One]._one_match)
    for text in ["a.b@", "-a.b@", "", "abcabcabcabcabcabcabcabcabcabcabcabc.a"]:
        _ = _agree[One](text, 0)
        _ = _agree[One](text, min(1, text.byte_length()))


def _first[p: String](text: String) raises -> Tuple[Int, Int]:
    """What `_first_match` says, and where the lane is to go on."""
    var re = Regex[p]()
    var pos = 0
    var at = -1
    var speculate = True
    var slots = Array[Int, Regex[p]._num_slots](fill=-1)
    var end = re._first_match(text.as_bytes(), pos, at, speculate, slots)
    return (end, pos)


def test_when_the_lane_goes_on() raises:
    # It goes from literal to literal: one attempt that failed is enough.
    comptime Mail = "(\\w+)@(\\w+)\\.com"
    assert_true(Regex[Mail]._use_rev_inner)
    assert_equal(_first[Mail]("ab@cd-ab@cd-@.com"), (-2, 1))
    # (Not the word at the start, whose end is none of a match's.)
    assert_equal(_first[Mail]("mail bo@ex.com now"), (14, 5))
    # But where the literal leaves one or two places, they are tried first.
    comptime Http = "([ (])(https?)://(\\S+)"
    assert_true(Regex[Http]._use_rev_inner)
    assert_equal(_first[Http]("see (http://a.b/c) or so"), (18, 4))
    _sweep[Http](["ht", "http", "tp", "s", "://", " ", "(", "x"], " http://x")
    # From line to line, past the two windows.
    comptime Key = "(?m)^(\\w)(\\w*) (\\w)"
    assert_false(Regex[Key]._use_plan)
    assert_equal(_first[Key]("a-line\n" * 30 + "ab c"), (214, 210))
    _sweep[Key](["ab", "a", "\n", "x-y\n", " "], "k l")
    # Not past them where the lane has a plan, and no look at the lines behind
    # them either: none of these begins with a digit.
    comptime Row = "(?m)^(\\d+),(\\w+)"
    assert_equal(Regex[Row]._use_plan, HAS_FAST_BYTE_SHUFFLE)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(_first[Row]("some, words\n" * 99), (-2, 127))
    _sweep[Row](["1", ",", "\n", "x, y\n", "\n2,", "a" * 50], "\n3,x")
    # An attempt that has to go over a long text is the lane's.
    assert_equal(_first[Mail]("a" * 2000 + ".com"), (-2, 0))
    # A run that goes on behind the window is passed over whole.
    comptime Run = "([a-c])([a-z ]*)X"
    assert_true(Regex[Run]._lead_loop[0])
    assert_equal(_first[Run]("a" * 900 + "-X"), (-1, 0))
    _sweep[Run](["ab", "z", " ", "a" * 70, "-", "X"], "aX")


def _pattern(mut seed: UInt64, depth: Int) -> String:
    var k = _next(seed) % (11 if depth > 0 else 5)
    var atoms: List[String] = [
        "a", "[ab]", ":", "[^a]", "\\w", "\\b", "(?=a)", "(?:a|:)",
        "(?=\\w*:)"
    ]  # fmt: skip
    if k < 5:
        return atoms[_next(seed) % len(atoms)]
    var x = _pattern(seed, depth - 1)
    if k < 8:
        return x + _pattern(seed, depth - 1)
    if k == 8:
        return String("(?:", x, "|", _pattern(seed, depth - 1), ")")
    if k == 9:
        return String("(?:", x, ")", "*" if _next(seed) % 2 == 0 else "+")
    return String("(?:", x, ")??")


def test_the_run_a_match_begins_with() raises:
    """`lead_run`: over random patterns every match begins with a run of the
    one set, and a byte of the other stands behind that."""
    var seed = UInt64(20261231)
    var said = 0
    for _ in range(4000):
        var pattern = _pattern(seed, 4)
        var nfa = _build_static_nfa(pattern)
        var first = bitcast[DType.uint64, 4](extract_first_byte_bitmap(nfa))
        var r = lead_run(nfa, first)
        if r[1].reduce_or() == 0:
            continue
        said += 1
        for _ in range(12):
            var n = _next(seed) % 9
            var text = _text(seed, ["a", "b", ":", " "], n)
            var input = text.as_bytes()
            for q in range(n + 1):
                var slots = Array[Int, 2](fill=-1)
                if heapbt_match(nfa, input, nfa.start, q, slots) < 0:
                    continue
                var end = q
                while end < n and _in(r[0], input[end]):
                    end += 1
                var what = String(pattern, " at ", q, " of ", text)
                assert_true(end > q and end < n, what)
                assert_true(_in(r[1], input[end]), what)
    assert_true(said > 100, String(said))


def test_the_bytes_before_a_required_one() raises:
    """`most_bytes`: over random patterns no match has its first `:` further
    in, where every match has one. The search starts no earlier than that. A
    lookahead may ask for one that the match does not take."""
    var seed = UInt64(20261230)
    var said = 0
    for _ in range(6000):
        var nfa_pattern = _pattern(seed, 4)
        var nfa = _build_static_nfa(nfa_pattern)
        if extract_required_byte(nfa) != ord(":"):
            continue
        var most = most_bytes(nfa, split_cycle_flags(nfa), ord(":"))
        if most < 0:
            continue
        said += 1
        for _ in range(12):
            var n = _next(seed) % 9
            var text = _text(seed, ["a", "b", ":", " "], n)
            var input = text.as_bytes()
            for q in range(n + 1):
                var slots = Array[Int, 2](fill=-1)
                if heapbt_match(nfa, input, nfa.start, q, slots) < 0:
                    continue
                var what = String(nfa_pattern, " at ", q, " of ", text)
                var seen = False
                for i in range(q, min(n, q + most + 1)):
                    seen = seen or input[i] == 58
                assert_true(seen, what)
    assert_true(said > 100, String(said))


def _in(set: ByteBits, b: Byte) -> Bool:
    return (set & bits_of([Int(b)])).reduce_or() != 0


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
