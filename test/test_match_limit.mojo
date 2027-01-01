"""`try_match` / `try_search` / `try_finditer`: a step limit for the
patterns that can run away (no Pike VM behind them)."""

from std.testing import assert_equal, assert_raises, assert_true, TestSuite
from emberregex import MatchLimitExceeded, MatchResult, Regex
from emberregex.fallback import SbtFallback
from emberregex.nfa import sbt_fallback

# Exponential: every way to cut the run of `a`s is tried before `\\1b`.
comptime NESTED = "(a*)*\\1b"
# A line start, a group, and a general loop that recurses per iteration.
comptime LINES = "(?m)^(?:(a)b|cd)+\\1x"
comptime ATOMIC = "(?>a|ab)(?:a|aa)+[bc]"
# The walk may find its match with the last step spent: the second walk is not
# to see what that wrote into group 2 (`\\2` of a group that has no text yet).
comptime UNSET = "(?:(a)|([ab]))x\\2"
comptime LIMITED = [NESTED, LINES, ATOMIC, UNSET]


def _key[n: Int](m: MatchResult[n]) -> String:
    var s = String(m.start, "-", m.end)
    for i in range(n):
        s += String(" ", m.slots[i])
    return s


def _keys[n: Int](ms: List[MatchResult[n]]) -> String:
    var s = String()
    for m in ms:
        s += _key(m) + ";"
    return s


def _agree[p: String](text: String, pos: Int = 0, endpos: Int = Int.max) raises:
    """Whatever the limit, a `try_` verb raises or gives the plain verb's
    answer. One step is never enough for these inputs, 4M always are."""
    var re = Regex[p]()
    var want = [
        _key(re.match(text, pos, endpos)),
        _key(re.search(text, pos, endpos)),
        _keys(re.finditer(text, pos, endpos)),
    ]
    for verb in range(3):
        var limit = 1
        var raised = 0
        while True:
            try:
                var got: String
                if verb == 0:
                    got = _key(re.try_match(text, pos, endpos, max_steps=limit))
                elif verb == 1:
                    got = _key(
                        re.try_search(text, pos, endpos, max_steps=limit)
                    )
                else:
                    # The Span overload.
                    got = _keys(
                        re.try_finditer(
                            text.as_bytes(), pos, endpos, max_steps=limit
                        )
                    )
                assert_equal(got, want[verb], String(p, " ", limit))
                if limit >= 1 << 22:
                    break
            except e:
                # An assertion is an `Error`, a give-up is not.
                assert_true(String(e) == "MatchLimitExceeded.steps", String(e))
                raised += 1
                assert_true(limit < 1 << 22)
            limit += 1 if limit < 16 else 3 * limit
        assert_true(raised > 0, String(p, " verb ", verb))


def test_a_limit_raises_or_agrees() raises:
    comptime for p in LIMITED:
        assert_true(comptime (sbt_fallback(Regex[p].nfa) != SbtFallback.pike))
    assert_true(
        comptime (sbt_fallback(Regex[ATOMIC].nfa) == SbtFallback.heap_memo)
    )
    _agree[NESTED]("aaaaa-b aab", 0)
    _agree[NESTED]("xaaaab-b", 1, 6)
    _agree[LINES]("ababax\ncdabax\nabx", 0)
    _agree[UNSET]("axa", 0)
    # The memo decides what the first walk runs out on (200 starts).
    _agree[ATOMIC]("a" * 200 + "-aac", 0)


def test_a_limit_ends_an_exponential_call() raises:
    var re = Regex[NESTED]()
    # Python needs 0.4 s for 22 `a`s and four times that for each two more.
    var text = "a" * 60 + "-b"
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_match(text, max_steps=10_000)
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_search(text, max_steps=10_000)
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_finditer(text, max_steps=10_000)
    # No steps is no attempt, not no limit.
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_search("b", max_steps=0)


def test_the_limit_is_for_the_whole_call() raises:
    # Each start needs a handful of steps, a thousand starts do not fit.
    var re = Regex[NESTED]()
    assert_equal(re.try_search("a-b", max_steps=100).span()[0], 2)
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_search("a-" * 1000 + "b", max_steps=100)


def test_the_whole_input() raises:
    # `^...$`: every verb is one match, and has the limit too.
    comptime R = Regex["^(\\w+)\\1$"]
    assert_true(R._whole_input)
    var re = R()
    var all = re.try_finditer("abab", max_steps=100)
    assert_equal(len(all), 1)
    assert_equal(all[0].span(), (0, 4))
    assert_equal(all[0].slots[1], 2)
    assert_equal(len(re.try_finditer("abac", max_steps=100)), 0)
    assert_equal(len(re.try_finditer("abab", 1, max_steps=100)), 0)
    with assert_raises[MatchLimitExceeded]():
        _ = re.try_finditer("ab" * 40 + "x", max_steps=100)


def test_a_higher_limit_never_loses_an_answer() raises:
    # Both walks count in visited states. When the heap walk counted
    # SPLITs, it answered on a limit the first walk had run out of, and a
    # limit in between, spent by the first match, raised at the second.
    var re = Regex[LINES]()
    var text = "ababax\ncdabax\ncdcdabax"
    var answered = False
    for limit in range(1, 400):
        try:
            assert_equal(len(re.try_finditer(text, max_steps=limit)), 3)
            answered = True
        except e:
            assert_true(String(e) == "MatchLimitExceeded.steps", String(e))
            assert_true(not answered, String(limit))
    assert_true(answered)


def test_out_of_stack_is_not_out_of_steps() raises:
    # One frame per iteration: the walk's stack guard trips and the heap
    # walk redoes the attempt, captures included.
    var re = Regex[LINES]()
    var text = "ab" * 60_000 + "ax"
    var m = re.try_search(text, max_steps=10_000_000)
    assert_equal(_key(m), "0-120002 119998 119999")
    assert_equal(_key(m), _key(re.search(text)))
    # A window that ends before it starts holds no match to look for.
    assert_true(not re.try_match(text, 3, 1, max_steps=1).matched)


def test_a_bounded_pattern_never_raises() raises:
    var re = Regex["a+b"]()
    assert_equal(re.try_search("xaab", max_steps=1).span()[1], 4)
    assert_true(re.try_match("xaab", 1, max_steps=0).matched)
    assert_equal(len(re.try_finditer("ab aab", 1, max_steps=0)), 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
