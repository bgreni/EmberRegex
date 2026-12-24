"""The `try_` verbs of `RegexSet`: a step limit on the work behind the scan
of a set with patterns to confirm."""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from emberregex import MatchLimitExceeded, RegexSet, SetMatch, SetSpan
from emberregex.fallback import SbtFallback
from emberregex.nfa import _build_static_nfa, build_nfa, sbt_fallback
from emberregex.parser import parse
from emberregex.set_prefilter import _right_reach

# Backreferences: no engine behind the backtracker bounds itself. The last
# one also recurses once per iteration, until its stack guard trips.
comptime REFS: List[String] = ["(a+)\\1", "foo", "(x|y)(?:ab|c)+\\1"]
# The confirm's other two fallbacks: the Pike VM and the memoized heap walk.
# The last two have to see what is behind the end asked for.
comptime NESTED = "(a+)+(?!y)[xy]"
comptime ATOMIC = "(?>a|ab)(?:a|aa)+[bc]"
comptime BOUNDED: List[String] = [
    NESTED,
    ATOMIC,
    "(?<=a)a(?=(?:a|aa)+z)",
    "(?>(?:abcab)+)",
    "a(?!aaz)a",
    "(?!z)(?:k\\d|\\d+)",
]
# No reverse DFA; a `min_length` and a combination on top.
comptime WORDS: List[String] = ["(\\w+) \\1\\b", "\\bab\\b", "q{2,4}"]
# `min_length` 4 for the first, 3 for the last.
comptime MIN_4: List[Int] = [
    -1,
    -1,
    4,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    -1,
    3,
    -1,
    -1,
]

comptime VERBS = 6


def _show(reports: List[SetMatch]) -> String:
    var s = String()
    for m in reports:
        s += String(m.id, ",", m.end, ";")
    return s


def _show(spans: List[SetSpan]) -> String:
    var s = String()
    for m in spans:
        s += String(m.id, ",", m.start, ",", m.end, ";")
    return s


struct _Set[
    patterns: List[String],
    ext: List[Int] = List[Int](),
    combos: List[String] = List[String](),
]:
    """The six verbs of a set behind an index, their reports as text."""

    comptime D = RegexSet[Self.patterns, ext=Self.ext, combos=Self.combos]
    var db: Self.D

    def __init__(out self):
        self.db = Self.D()

    def plain(
        self, verb: Int, s: String, pos: Int = 0, end: Int = Int.max
    ) -> String:
        if verb == 0:
            return _show(self.db.scan(s, pos, end))
        if verb == 1:
            return _show(self.db.scan_som(s, pos, end))
        if verb == 2:
            return _show(self.db.scan_spans(s, pos, end))
        if verb == 3:
            return _show(self.db.scan_combined(s, pos, end))
        if verb == 4:
            return String(self.db.matched_ids(s, pos, end))
        return String(self.db.is_match(s, pos, end))

    def tried(
        self, verb: Int, s: String, limit: Int, pos: Int = 0, end: Int = Int.max
    ) raises MatchLimitExceeded -> String:
        if verb == 0:
            return _show(self.db.try_scan(s, pos, end, max_steps=limit))
        if verb == 1:
            return _show(self.db.try_scan_som(s, pos, end, max_steps=limit))
        if verb == 2:
            return _show(self.db.try_scan_spans(s, pos, end, max_steps=limit))
        if verb == 3:
            return _show(
                self.db.try_scan_combined(s, pos, end, max_steps=limit)
            )
        if verb == 4:
            return String(self.db.try_matched_ids(s, pos, end, max_steps=limit))
        return String(self.db.try_is_match(s, pos, end, max_steps=limit))

    def needed(
        self, verb: Int, s: String, pos: Int = 0, end: Int = Int.max
    ) raises -> Int:
        """The least limit the call gets its answer on. On the way there
        every answer has to be the plain verb's."""
        var want = self.plain(verb, s, pos, end)
        var lo = 0  # raises
        var hi = 1 << 30  # answers
        assert_equal(self.tried(verb, s, hi, pos, end), want)
        while hi - lo > 1:
            var mid = (lo + hi) // 2
            try:
                assert_equal(self.tried(verb, s, mid, pos, end), want, s)
                hi = mid
            except err:
                # An assertion is an `Error`, a give-up is not.
                assert_true(
                    String(err) == "MatchLimitExceeded.steps", String(err)
                )
                lo = mid
        return hi


comptime Refs = _Set[REFS]
comptime Bounded = _Set[BOUNDED]
comptime Words = _Set[WORDS, MIN_4, ["0 & 1", "!0"]]


def test_a_limit_raises_or_agrees() raises:
    assert_true(comptime (Refs.D._use_rdfa and Bounded.D._use_rdfa))
    assert_true(comptime (not Words.D._use_rdfa))
    var refs = Refs()
    var bounded = Bounded()
    var words = Words()
    for verb in range(VERBS):
        _ = refs.needed(verb, "aaaaa foo xabcx yaby")
        _ = refs.needed(verb, "aaaaaaaaxabcx", 2, 11)
        _ = bounded.needed(verb, "aaaax aab aaaz ay abcababcab")
        _ = words.needed(verb, "ab ab, abab ab ab abc")
        _ = words.needed(verb, "ab ab ab ab", 1, 10)
        # A window that ends before it starts has no match, not even at 1 step.
        assert_equal(refs.needed(verb, "foo foo", 5, 3), 1)
        # Behind the span 0-4 only two bytes are left, and three are asked for.
        _ = words.needed(verb, "qqqqqq")
    assert_equal(words.plain(2, "qqqqqq"), "2,0,4;")
    assert_equal(words.plain(2, "qqqqqqq"), "2,0,4;2,4,7;")


def test_abandoned_walks() raises:
    # The first walk gives up on its own budget (200,000 steps) where the
    # plain verbs go on with the Pike VM or the memoized heap walk, and on
    # its stack where they go on with the heap walk.
    comptime nested = _build_static_nfa(NESTED)
    comptime atomic = _build_static_nfa(ATOMIC)
    assert_true(comptime (sbt_fallback(nested) == SbtFallback.pike))
    assert_true(comptime (sbt_fallback(atomic) == SbtFallback.heap_memo))
    var bounded = Bounded()
    var runs = "a" * 60 + "y" + "a" * 60 + "b" + "a" * 60 + "x"
    var spans = bounded.tried(1, runs, 1 << 30)
    assert_true("1,61,122;" in spans and "0,122,183;" in spans, spans)
    for verb in range(VERBS):
        assert_equal(
            bounded.tried(verb, runs, 1 << 30),
            bounded.plain(verb, runs),
        )
    assert_true(bounded.needed(0, runs) > 200_000)
    var refs = Refs()
    var deep = "x" + "ab" * 60_000 + "x"
    assert_equal(refs.tried(1, deep, 1 << 30), "2,0,120002;")


def test_a_hostile_input_ends() raises:
    # The plain verbs are cubic here: minutes for 64 KB.
    var db = Refs()
    var first = db.needed(5, "a" * 16)
    for n in [4096, 65536]:
        var text = "a" * n
        for verb in range(4):
            with assert_raises[MatchLimitExceeded]():
                _ = db.tried(verb, text, 200_000)
        # `is_match` stops at the first match, whatever is behind it.
        assert_equal(db.tried(5, text, first), "True")
        with assert_raises[MatchLimitExceeded]():
            _ = db.tried(5, text, first - 1)
    # The set holds no trace of a call that ran out.
    assert_equal(db.tried(1, "aa foo", 200), "0,0,2;1,3,6;")
    # No steps is no attempt, not no limit.
    with assert_raises[MatchLimitExceeded]():
        _ = db.db.try_scan("", max_steps=0)


def test_all_work_behind_the_scan_counts() raises:
    # Ends that their last condition rules out: no walk starts from them.
    var bounded = Bounded()
    assert_true(bounded.needed(0, "a-" * 8) >= 16)
    # The bytes read back for a pattern with nothing to confirm.
    var refs = Refs()
    assert_true(refs.needed(0, "foo") >= 3)
    assert_true(refs.needed(5, "foo") >= 3)
    # What `scan_spans` asks for past a span it took: 45 bytes, 9 starts.
    var digits = "k1" + "2" * 9
    assert_true(bounded.needed(2, digits) - bounded.needed(1, digits) >= 45 + 9)


def test_how_far_behind_an_end_the_confirm_looks() raises:
    def reach(p: String) raises -> Int:
        var ast = parse(p)
        var flags = ast.flags
        return _right_reach(build_nfa(ast^, flags))

    assert_equal(reach("(a+)\\1$"), 4)
    assert_equal(reach("a(?!bcd$)a"), 7)
    assert_equal(reach("a(?=b(?!cd))"), 7)
    assert_equal(reach("a(?=b*c)"), -1)
    assert_equal(reach("a(?=(?:bc)*d)"), -1)
    assert_equal(reach("(a)(?=\\1)"), -1)
    assert_equal(reach("(?>a|ab)b"), -1)


def test_the_patterns_share_one_limit() raises:
    var db = Refs()
    for verb in range(3):
        var one = db.needed(verb, "aaaaaaaa")
        var other = db.needed(verb, "xabccabx")
        assert_equal(db.needed(verb, "aaaaaaaa.xabccabx"), one + other)


def test_a_set_without_a_confirm_never_raises() raises:
    var db = _Set[["a+b", "foo"], combos=["0 & 1"]]()
    comptime assert not type_of(db).D._needs_confirm
    for verb in range(VERBS):
        assert_equal(
            db.tried(verb, "xaab foo", 0),
            db.plain(verb, "xaab foo"),
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
