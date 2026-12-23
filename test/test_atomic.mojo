"""Atomic groups `(?>...)` and possessive quantifiers `X*+` in the
engines. Spans and groups are CPython 3.13's.

What the parser accepts is in test_parser_runtime, which groups the builder
drops and the states it emits for the rest in test_nfa_runtime, sets in
test_set_phase7."""

from emberregex import Regex
from emberregex.executor import hbt_memo_words, heapbt_match
from emberregex.fallback import SbtFallback
from emberregex.nfa import _build_static_nfa, sbt_fallback
from std.collections import Array
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def test_the_first_way_through_is_kept() raises:
    comptime R = Regex["(?>a|ab)c"]
    assert_false(R._strategy.use_dfa)
    comptime fallback = sbt_fallback(R.nfa)
    assert_equal(String(fallback), String(SbtFallback.heap_memo))
    var re = R()
    assert_false(re.search("abc").matched)
    assert_equal(re.search("abac").start, 2)
    assert_true(re.match("ac").matched)
    assert_false(re.match("abc").matched)
    assert_equal(len(re.finditer("ac abc ac")), 2)
    assert_equal(re.replace("ac abc ac", "-"), "- abc -")

    # Longest first, and the body ends where its first success does: the
    # byte behind the CUT must not steer the loop's giveback, nor the
    # choice of an arm.
    var greedy = Regex["(?>[ab]*)b"]()
    assert_false(greedy.search("aab").matched)
    # Nor may what the body remembers of a long run, for the attempts that
    # start further in.
    assert_false(greedy.search(String("ab") * 100).matched)
    var empty_arm = Regex["(?>|a)b"]()
    assert_equal(empty_arm.search("ab").start, 1)


def test_dropped_groups_keep_their_lane() raises:
    # The next byte decides every step of the body, so the pattern is the
    # plain one, on the plain one's lane.
    comptime R = Regex["\\d++[a-z]"]
    assert_true(R._use_lf_dfa)
    assert_true(Regex["\\d+[a-z]"]._use_lf_dfa)
    var re = R()
    assert_equal(re.search("..123a").start, 2)
    assert_false(re.search("123").matched)


def test_captures_of_the_body() raises:
    # Kept while the continuation runs, undone when it fails: the second
    # alternative must not see the first one's group 1.
    var re = Regex["(?:(?>(a)b?)c|(a)bd)"]()
    var m = re.match("abc")
    assert_true(m.matched)
    assert_equal(m.group_span(1), (0, 1))
    assert_false(m.group_matched(2))
    m = re.match("abd")
    assert_true(m.matched)
    assert_false(m.group_matched(1))
    assert_equal(m.group_span(2), (0, 1))

    # The empty last iteration ends the loop and is what group 1 reports;
    # nested, the inner loop's own test stays with it.
    var loop = Regex["(?:(?:(?>(a*)))*)*b"]()
    var l = loop.match("aab")
    assert_true(l.matched)
    assert_equal(l.group_span(1), (2, 2))
    assert_false(loop.match("aac").matched)


def test_failing_search_stays_linear() raises:
    # The walk gives up on the overlapping loop behind the group; the heap
    # walk then keeps a bit per (SPLIT, position) that failed, and later
    # starts read them. Plain backtracking would never finish this one.
    comptime R = Regex["(?>(a)|ab)(?:a|aa)+[bc]"]
    assert_true(R._has_backref)  # "the fallback is not the Pike VM"
    var re = R()
    var text = String("a") * 600
    assert_false(re.search(text + "d").matched)
    assert_false(re.match(text + "d").matched)
    var hit = re.search(text + "b")
    assert_equal(hit.start, 0)
    assert_equal(hit.end, 601)
    # Deeper than the stack: the walk trips its guard and continues there.
    assert_equal(re.search(String("a") * 60000 + "c").end, 60001)
    # Attempts that fail within their budget add up, and the search goes on
    # with the memo of the walk: that one trips the guard at the long run.
    # An input too long for its table goes to the heap walk's at once.
    var runs = (String("a") * 20 + "d") * 14
    assert_equal(
        re.spans(runs + "a" * 60000 + "c ab aac"),
        [(294, 60295), (60299, 60302)],
    )
    # The retry starts where the walk did: group 1 is its first byte.
    var retried = re.search(runs + "a" * 60000 + "c")
    assert_equal(retried.group_span(1), (294, 295))
    assert_equal(
        re.spans(runs + "x" * 2200000 + "a" * 600 + "baab"),
        [(2200294, 2200895), (2200895, 2200898)],
    )

    # The same walk, driven directly, with and without the bits.
    var nfa = _build_static_nfa("(?>a|ab)(?:(a)|aa)+c")
    for s in ["aaaac", "abaac", "aaaaaa", "aacaaac"]:
        var input = String(s)
        var bytes = input.as_bytes()
        var memo = List[UInt64](
            length=hbt_memo_words(len(nfa.states), len(bytes)), fill=0
        )
        for start in range(len(bytes)):
            var plain = Array[Int, 2](fill=-1)
            var memoized = Array[Int, 2](fill=-1)
            var e0 = heapbt_match[num_slots=2](
                nfa, bytes, nfa.start, start, plain
            )
            var e1 = heapbt_match[num_slots=2](
                nfa,
                bytes,
                nfa.start,
                start,
                memoized,
                memo_addr=Int(memo.unsafe_ptr()),
            )
            assert_equal(e0, e1, input)
            assert_equal(plain[0], memoized[0], input)
            assert_equal(plain[1], memoized[1], input)
        assert_true(len(memo) > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
