"""Engine paths the lane tests leave dark.

Two kinds of test live here, grouped by cost:

- Runtime-built NFAs driven straight into an engine (`heapbt_match`, the
  Pike VM, the leftmost-first end analyses): no comptime instantiation,
  no lane pin needed — the engine is named, not selected.
- A handful of `Regex[...]` verbs whose shape steers a lane into a branch
  no other file's patterns take: the budget raise and every `_pike_*`
  fallback of the backtracker lane, the multiline BOL skip and empty-match
  bumps of the backtracker's search verbs, the `^`-anchored capture lane,
  and the pinned-end loop exit before a multiline `$`. Each is a small,
  cheap pattern kept out of the heavy files on purpose.
"""

from emberregex import Regex
from emberregex.ast import AnchorKind
from emberregex.backtrack import (
    sbt_backref_bounded,
    sbt_depth_plan,
    sbt_memo_rows_of,
)
from emberregex.engine import (
    _build_static_nfa,
    _lead_loop_class,
    _lf_end_deterministic,
    _lf_end_single_loop,
)
from emberregex.executor import (
    PikeVM,
    _VMBuffers,
    heapbt_match,
    heapbt_match_limited,
)
from emberregex.fallback import SbtFallback
from emberregex.nfa import NFA, NFAState, sbt_fallback, split_cycle_flags
from emberregex.result import MatchResult
from std.collections import Array
from std.testing import assert_true, assert_false, assert_equal, TestSuite


# --- Heap-stack backtracker, driven directly --------------------------------


def _hbt[
    n: Int, reads: Bool = False
](
    p: String,
    input: String,
    mut slots: Array[Int, n],
    start: Int = 0,
    anchored_end: Bool = False,
    end_at: Int = -1,
) -> Int:
    """`heapbt_match` over a runtime-built NFA from `start`."""
    var nfa = _build_static_nfa(p)
    return heapbt_match[num_slots=n, reads=reads](
        nfa, input.as_bytes(), nfa.start, start, slots, anchored_end, end_at
    )


def test_heapbt_consuming_kinds() raises:
    # ANY refuses a newline, CHARSET tests membership, and an empty loop
    # iteration leaves its loop, with a backreference in the body too
    # (`\1` here is the empty group).
    var s0 = Array[Int, 0](fill=-1)
    assert_equal(_hbt[0]("a.c", "abc", s0), 3)
    assert_equal(_hbt[0]("a.c", "a\nc", s0), -1)
    assert_equal(_hbt[0]("a[b-d]x", "acx", s0), 3)
    assert_equal(_hbt[0]("a[b-d]x", "aex", s0), -1)
    var s2 = Array[Int, 2](fill=-1)
    assert_equal(_hbt[2]("()(?:\\1|a)*b", "aab", s2), 3)
    assert_equal(_hbt[2]("()(?:\\1|a)*b", "aac", s2), -1)
    assert_equal(_hbt[0]("(?:a*)*b", "aab", s0), 3)
    assert_equal(_hbt[0]("(?:a*)*b", "aac", s0), -1)
    # The builder leaves no cycle that consumes nothing; one built by hand
    # must not hang the walk (100 steps are plenty).
    var empty_loop = NFA()
    _ = empty_loop.add_state(NFAState.split_state(1, 2))
    _ = empty_loop.add_state(NFAState.split_state(0, -1))
    _ = empty_loop.add_state(NFAState.char_state(98))
    _ = empty_loop.add_state(NFAState.match_state())
    empty_loop.states[2].out1 = 3
    empty_loop.start = 0
    var steps = 100
    var end = heapbt_match_limited[num_slots=0](
        empty_loop, "b".as_bytes(), 0, 0, s0, steps
    )
    assert_equal(end, 1)
    # An atomic body in a loop: the way on depends on whether it consumed.
    # The empty last iteration is what group 1 reports.
    assert_equal(_hbt[2]("(?:(?>(a*))c?)*b", "acaab", s2), 5)
    assert_equal(s2[0], 4)
    assert_equal(s2[1], 4)
    assert_equal(_hbt[2]("(?:(?>(a*))c?)*b", "acaad", s2), -1)


def test_heapbt_anchored_end_and_word_anchors() raises:
    # With `anchored_end`, MATCH accepts only at `end_at`: `a` (end 1) and
    # `aaa` (end 3) fail that path and `aa` wins.
    var s0 = Array[Int, 0](fill=-1)
    assert_equal(_hbt[0]("a|aa|aaa", "aaa", s0, anchored_end=True, end_at=2), 2)
    assert_equal(_hbt[0]("a|aa", "aaa", s0, anchored_end=True, end_at=3), -1)
    # `\B` holds between two word bytes and fails at a word/space edge.
    assert_equal(_hbt[0]("a\\Bb", "ab", s0), 2)
    assert_equal(_hbt[0]("a\\B", "a b", s0), -1)
    assert_equal(_hbt[0]("a\\B", "ab", s0), 1)


def test_ucp_word_anchors_on_the_fallback_engines() raises:
    # `\\b` under UCP asks whole characters. `é` is two bytes, a word
    # character here and two non-word bytes to the ASCII anchors.
    # Python: re.search(r'\\bé+\\b', 'aéb éé-é').span() is (4, 6), bytes 5..9.
    comptime UCP = "(*UCP)(*UTF8)"
    var text = String("aéb éé-é")
    var both = _pike_search[0](UCP + "\\bé+\\b", text)
    assert_true(both.matched)
    assert_equal(both.start, 5)
    assert_equal(both.end, 9)
    var inside = _pike_search[0](UCP + "\\Bé\\B", text)
    assert_equal(inside.start, 1)
    assert_equal(inside.end, 3)
    var ascii = _pike_search[0]("(*UTF8)\\bé", text)
    assert_equal(ascii.start, 1)
    var s0 = Array[Int, 0](fill=-1)
    assert_equal(_hbt[0](UCP + "\\bé+\\b", text, s0, start=1), -1)
    assert_equal(_hbt[0](UCP + "\\bé+\\b", text, s0, start=5), 9)
    assert_equal(_hbt[0](UCP + "\\Bé\\B", text, s0, start=1), 3)
    assert_equal(_hbt[0](UCP + "\\Bé", text, s0, start=5), -1)


def test_heapbt_lookaround() raises:
    # Positive/negative lookahead and lookbehind on the heap walk, including
    # a lookbehind that cannot fit before its position.
    var s0 = Array[Int, 0](fill=-1)
    assert_equal(_hbt[0]("a(?=b)b", "ab", s0), 2)
    assert_equal(_hbt[0]("a(?=b)b", "ac", s0), -1)
    assert_equal(_hbt[0]("a(?!c)b", "ab", s0), 2)
    assert_equal(_hbt[0]("a(?!c)b", "ac", s0), -1)
    assert_equal(_hbt[0]("a(?<=a)b", "ab", s0), 2)
    assert_equal(_hbt[0]("(?<=x)a", "a", s0), -1)
    assert_equal(_hbt[0]("(?<!x)a", "xa", s0, start=1), -1)
    assert_equal(_hbt[0]("(?<!x)a", "ya", s0, start=1), 2)
    # A reference to a group of variable width inside the body.
    var s2 = Array[Int, 2](fill=-1)
    assert_equal(_hbt[2]("(a|bc)..(?<=\\1)x", "bcbcx", s2), 5)
    assert_equal(_hbt[2]("(a|bc)..(?<=\\1)x", "ababx", s2), -1)
    # A scoped (?u:...) body looks back over its bytes, not its characters.
    assert_equal(_hbt[0]("(?<=(?u:\u00e9))x", "\u00e9x", s0, start=2), 3)
    assert_equal(_hbt[0]("(?<!(?u:\u00e9))x", "\u00e9x", s0, start=2), -1)


def test_heapbt_kept_lookaround_captures_are_snapshotted() raises:
    # A positive lookaround keeps its capture writes for the continuation;
    # when that continuation fails the snapshot frame puts the OLD slots
    # back before the next alternative runs. Without the restore group 1
    # would leak (0, 1) into the `a(c)` arm's answer.
    # Python: re.match(r'(?:(?=(a))ab|a(c))', 'ac').groups() -> (None, 'c')
    var s = Array[Int, 4](fill=-1)
    assert_equal(_hbt[4]("(?:(?=(a))ab|a(c))", "ac", s), 2)
    assert_equal(s[0], -1)
    assert_equal(s[1], -1)
    assert_equal(s[2], 1)
    assert_equal(s[3], 2)
    # And the kept writes are visible when the continuation succeeds.
    var t = Array[Int, 4](fill=-1)
    assert_equal(_hbt[4]("(?:(?=(a))ab|a(c))", "ab", t), 2)
    assert_equal(t[0], 0)
    assert_equal(t[1], 1)
    assert_equal(t[2], -1)


def test_heapbt_backreferences() raises:
    # Caseless comparison, an unset group (Python: the backreference fails),
    # and a group outside the walk's slot range (the guard, not an abort).
    var s2 = Array[Int, 2](fill=-1)
    assert_equal(_hbt[2]("(?i)(a)\\1", "aA", s2), 2)
    assert_equal(_hbt[2]("(?i)(a)\\1", "Ab", s2), -1)
    # (?iu): codepoint-wise simple case folding; the Kelvin sign is 3
    # bytes and U+017F is 2, on either side.
    assert_equal(_hbt[2]("(?iu)(k)\\1", "k\u212a", s2), 4)
    assert_equal(_hbt[2]("(?iu)(s)\\1", "s\u017f", s2), 3)
    assert_equal(_hbt[2]("(?iu)(s)\\1", "\u017fs", s2), 3)
    assert_equal(_hbt[2]("(?iu)(i)\\1", "i\u0131", s2), -1)
    assert_equal(_hbt[2]("(?:(a)|x)\\1", "x", s2), -1)
    assert_equal(_hbt[2]("(?:(a)|x)\\1", "aa", s2), 2)
    var s0 = Array[Int, 0](fill=-1)
    assert_equal(_hbt[0]("(a)\\1", "aa", s0), -1)


def test_backreference_inside_its_own_group() raises:
    # A reference to a group that is still open reads the group's last
    # COMPLETED capture (PCRE2, Rust's fancy-regex and Perl agree on these
    # rows; Python refuses the patterns). The open start used to be paired
    # with the previous end: a negative length walked the match backwards,
    # `(?:(a|bc\\1)c)+` gave (0, 4) and `(?:(x?\\1*)y)+` on "yy" never
    # ended.
    var s = Array[Int, 2](fill=-1)
    assert_equal(_hbt[2]("(?:(a|bc\\1)c)+", "acbc", s), 2)
    assert_equal(s[0], 0)
    assert_equal(s[1], 1)
    assert_equal(_hbt[2]("(?:(a|b\\1))+", "aba", s), 3)
    assert_equal(s[0], 1)
    assert_equal(s[1], 3)
    s = Array[Int, 2](fill=-1)
    assert_equal(_hbt[2]("(?:(x?\\1*)y)+", "yy", s), 2)
    s = Array[Int, 2](fill=-1)
    # Never completed: the reference fails, as for any unset group, and
    # the failed attempt leaves the slots alone.
    assert_equal(_hbt[2]("(a\\1)", "aa", s), -1)
    assert_equal(s[0], -1)
    assert_equal(s[1], -1)

    # The specialized walk, then the same input long enough to finish on
    # the heap walk.
    var re = Regex["(?i)(?:(a|b\\1)c)+"]()
    assert_true(re._has_backref)
    var r = re.search("acBAc")
    assert_equal(r.start, 0)
    assert_equal(r.end, 5)
    assert_equal(r.slots[0], 2)
    assert_equal(r.slots[1], 4)
    var long = String("ac") * 40000 + "bac"
    r = re.search(long)
    assert_equal(r.start, 0)
    assert_equal(r.end, 80003)
    assert_equal(r.slots[0], 80000)
    assert_equal(r.slots[1], 80002)
    assert_false(re.match("acbbc").matched)
    # The second pass closes its group and finds no `c`.
    r = re.search("xacbax")
    assert_equal(r.end, 3)
    assert_equal(r.slots[0], 1)
    assert_equal(r.slots[1], 2)


def test_heap_backtracker_remembers_with_the_captures() raises:
    """What failed is written down with the captures that a reference reads:
    the same place fails behind one quote and leads on behind the other."""
    var s = Array[Int, 2](fill=-1)
    var many = String("\\") * 3001
    # An open quote: the ways through the backslashes are beyond counting.
    var p = "(?:(\")|')*(?:\\\\.|(?!\\1).)*(?:\\1y|\\\\x)"
    assert_equal(_hbt[2, True](p, String('"', many, "z"), s), -1)
    assert_equal(s[0], -1)
    assert_equal(_hbt[2, True](p, String('"', many, "x"), s), 3003)
    assert_equal(s[0], 0)
    # Every way behind group 1 = `a` fails; the same places behind `aa` do not.
    p = "(a|aa)(?:a|aa)*b\\1c"
    assert_equal(_hbt[2, True](p, String("a") * 40 + "baac", s), 44)
    assert_equal(s[1], 2)
    # `a+` in group 1 decides what follows; every length of it is another key.
    var text = String("a") * 60
    p = "(a+)(?:b|a|aa)*x|(a+)\\2\\2a{12}"
    var t = Array[Int, 4](fill=-1)
    assert_equal(_hbt[4, True](p, text, t, anchored_end=True), 60)
    assert_equal(t[3], 16)


def test_which_backreference_walk_needs_a_budget() raises:
    """Any with a loop around a choice, in a lookahead too, or with many
    choices in a row. The others pay for none."""
    var bounded: List[String] = ["(\\w)\\1", "\\b(\\w+)\\s+\\1\\b"]
    var explode: List[String] = [
        "([\"'])(?:\\\\.|(?!\\1).)*\\1",
        "(a)(?=(?:a|aa)*b)\\1",
        "(a)\\1(?:a|aa){25}b",
    ]
    for p in bounded.copy() + explode.copy():
        var nfa = _build_static_nfa(p)
        var plan = sbt_depth_plan(nfa, split_cycle_flags(nfa))
        assert_equal(
            sbt_backref_bounded(nfa, plan.general_loop), p in bounded, p
        )


# --- Pike VM, driven directly -----------------------------------------------


def _pike_search[n: Int](p: String, input: String) -> MatchResult[n]:
    var nfa = _build_static_nfa(p)
    var num_states = len(nfa.states)
    var vm = PikeVM[n](nfa^)
    var bufs = _VMBuffers(num_states, n)
    return vm.search_with_bufs(input, bufs)


def test_pike_lookaround_arms() raises:
    # Positive lookbehind keeps its captures through the thread; negative
    # lookbehind/lookahead only gate the continuation; a lookbehind too
    # long for its position simply fails.
    var pb = _pike_search[2]("(?<=a)(b)", "ab")
    assert_true(pb.matched)
    assert_equal(pb.start, 1)
    assert_equal(pb.end, 2)
    assert_equal(pb.group_str("ab", 1), "b")
    var nb = _pike_search[0]("(?<!a)b", "ab b")
    assert_true(nb.matched)
    assert_equal(nb.start, 3)
    var na = _pike_search[0]("a(?!b)", "ab ac")
    assert_true(na.matched)
    assert_equal(na.start, 3)
    assert_equal(na.end, 4)
    assert_false(_pike_search[0]("(?<=x)a", "a").matched)


def test_pike_unanchored_starts_at_character_boundaries() raises:
    # UTF-8 mode: the unanchored pass seeds a start thread per CHARACTER,
    # like the verbs' own scans. `\B` holds between the two bytes of "é"
    # (neither is an ASCII word byte), and the fallback used to report
    # the empty match there, at 2, where the lanes and Python say 3.
    var b = _pike_search[0]("(?u)\\B", "a\u00e9")
    assert_equal(b.start, 3)
    assert_equal(b.end, 3)
    # Same for a lookahead that fails at the character and holds inside it.
    var n = _pike_search[0]("(?u)(?!\u00e9)", "\u00e9a")
    assert_equal(n.start, 2)
    # Byte mode keeps every offset.
    var raw = _pike_search[0]("\\B", "a\u00e9")
    assert_equal(raw.start, 2)


def test_pike_unicode_ignorecase_leaves_shorthands_alone() raises:
    # (?iu) folds the characters and ranges a class LISTS over their case
    # orbits (s ~ ſ, k ~ the Kelvin sign); a shorthand is the fixed ASCII
    # set it is for `\b`. Folding it gave `[\W]` — which holds ſ and the
    # Kelvin sign — the letters s and k: `(?iu)[\W]+` matched "skis".
    assert_false(_pike_search[0]("(?iu)[\\W]", "skis").matched)
    assert_false(_pike_search[0]("(?iu)\\w", "\u017f\u212a").matched)
    var nw = _pike_search[0]("(?iu)\\W+", "s\u017f\u212ak")
    assert_equal(nw.start, 1)
    assert_equal(nw.end, 6)
    # A listed range beside the shorthand still folds: `[a-z]` takes ſ.
    var mixed = _pike_search[0]("(?iu)[\\da-z]+", "1\u017fS\u212a!")
    assert_equal(mixed.start, 0)
    assert_equal(mixed.end, 7)
    # A property in the same class folds (é through É) and moves the
    # ranges of the shorthand beside it, which still must not.
    var prop = _pike_search[0]("(?iu)[\\W\\p{Lu}]+", "_\u00e9_")
    assert_equal(prop.start, 1)
    assert_equal(prop.end, 3)
    assert_false(_pike_search[0]("(?iu)[\\W\\p{Sc}]", "skis").matched)
    # (*UCP) sets and (?V1) operands: U+0345 folds to the iotas, which
    # are letters, and must not make them non-word characters.
    for p in ["(*UCP)(*UTF8)(?i)[\\W]", "(?iuV1)[\\W--[é]]"]:
        assert_false(_pike_search[0](String(p), "sk").matched)
    assert_false(_pike_search[0]("(*UCP)(*UTF8)(?i)[\\W]", "\u03b9").matched)


def test_pike_nullable_loop_iterations() raises:
    # A loop iteration that matches empty ends the loop, at the priority
    # its body gave the empty way through, and its SAVEs run: Python's
    # spans and groups (`_wrap_nullable_loop`). The one-SPLIT loop killed
    # the empty pass instead (the SPLIT was already in the closure), which
    # left the body's next choice ahead of the exit.
    var a = _pike_search[2]("(a*)*", "aa")
    assert_equal(a.end, 2)
    assert_equal(a.slots[0], 2)  # the last, empty iteration (was 0, 2)
    assert_equal(a.slots[1], 2)
    var b = _pike_search[2]("(a*?)*", "aa")
    assert_equal(b.end, 0)  # was 1: the lazy body took an `a` first
    assert_equal(b.slots[0], 0)
    assert_equal(b.slots[1], 0)
    var c = _pike_search[2]("(|a)+", "a")
    assert_equal(c.end, 0)
    assert_equal(c.slots[0], 0)
    # Past the first iteration too: after each lazy pass the empty next
    # one exits to `b` before a longer pass is tried (was 0, 5).
    var d = _pike_search[0]("(?:.{0,2}?)*b", "C\tb-b")
    assert_equal(d.start, 0)
    assert_equal(d.end, 3)
    # `{n,}`: required copies, then the same star.
    var e = _pike_search[2]("(a?){2,}b", "ab")
    assert_equal(e.end, 2)
    assert_equal(e.slots[0], 1)
    assert_equal(e.slots[1], 1)
    # `{n,m}`: an OPTIONAL copy that matches empty ends the repetition.
    var f = _pike_search[2]("(b{0,2}?){0,3}b$", "bbb")
    assert_equal(f.start, 0)
    assert_equal(f.end, 3)
    assert_equal(f.slots[0], 2)  # was (0, 2): the third copy took "bb"
    assert_equal(f.slots[1], 2)
    # A group inside the body keeps the span of its last participation.
    var g = _pike_search[4]("((a)|b?)+", "ab")
    assert_equal(g.end, 2)
    assert_equal(g.slots[0], 2)
    assert_equal(g.slots[1], 2)
    assert_equal(g.slots[2], 0)
    assert_equal(g.slots[3], 1)
    # A lookaround in the body is zero-width like any other empty way
    # through: the second iteration's `(?<=a)` ends the loop (was (0, 2)
    # with group (1, 2) while such a body kept RE2's one-copy lowering).
    var h = _pike_search[2]("((?<=a)|a)*", "aa")
    assert_equal(h.start, 0)
    assert_equal(h.end, 1)
    assert_equal(h.slots[0], 1)
    assert_equal(h.slots[1], 1)


def test_pike_ignores_saves_beyond_its_slots() raises:
    # A VM sized for zero slots still walks a pattern with groups: the
    # SAVE states become plain epsilons.
    var m = _pike_search[0]("(a)b", "xab")
    assert_true(m.matched)
    assert_equal(m.start, 1)
    assert_equal(m.end, 3)


def test_pike_epsilon_chain_stays_off_the_native_stack() raises:
    # `_add_state` used to recurse on every SPLIT's first arm and on every
    # SAVE, so the fallback engine's native depth was the pattern's
    # longest epsilon chain — and it is the engine the backtracker
    # concedes to when the stack is what ran out. Reproduced under
    # `-D ASSERT=all` on a 128 KiB stack with `(?:x|xy)*(?:a??){150}c`
    # (150 lazy SPLITs in a row, > 800 B a frame). The walk keeps its own
    # stack now. 12000 lazy SPLITs here (~10 MB of frames at that size)
    # and 3000 nested SAVE pairs would not fit the 8 MiB default either
    # way. Runtime-built NFAs: no comptime instantiation, no lane pin.
    var lazy = _pike_search[0]("(?:a??){12000}c", "xaac")
    assert_true(lazy.matched)
    assert_equal(lazy.start, 1)
    assert_equal(lazy.end, 4)
    # Each `(a?)` copy is SAVE, SPLIT, SAVE: skipping all of them is one
    # chain of 6000 SAVE undos, and the slots must come back as they were
    # for the thread that does consume the `a`.
    var saves = _pike_search[2]("(a?){3000}b", "ab")
    assert_true(saves.matched)
    assert_equal(saves.start, 0)
    assert_equal(saves.end, 2)
    assert_equal(saves.group_span(1)[0], 1)
    assert_equal(saves.group_span(1)[1], 1)


# --- Leftmost-first end analyses at runtime ---------------------------------


def _single_loop(p: String) -> Bool:
    var nfa = _build_static_nfa(p)
    var cyclic = split_cycle_flags(nfa)
    return _lf_end_single_loop(nfa, cyclic)


def _deterministic(p: String) -> Bool:
    return _lf_end_deterministic(_build_static_nfa(p))


def test_lf_end_single_loop() raises:
    assert_true(_single_loop("ab"))  # branch-free
    assert_true(_single_loop("a+b"))
    assert_true(_single_loop("a+()"))  # empty group: single-armed SPLIT
    assert_false(_single_loop("a*?b"))  # lazy loop
    assert_false(_single_loop("a+b+"))  # two loops
    assert_false(_single_loop("a+(?=b)"))  # assertion in the suffix
    assert_false(_single_loop("a+(b{1}|c)"))  # alternation in the suffix
    assert_false(_single_loop("a+(?>b|bc)"))  # atomic group in the suffix


def test_lf_end_deterministic() raises:
    assert_true(_deterministic("a{1}|b"))
    assert_false(_deterministic("(a)\\1|b"))  # no table runs a backreference
    assert_false(_deterministic("a|."))  # ANY overlaps every first byte
    assert_false(
        _deterministic("(?=a)a|b")
    )  # assertion arm may end via epsilon
    assert_false(_deterministic("(?:a*|b)"))  # greedy arm can end via epsilon
    assert_false(_deterministic("a*?|b"))  # lazy SPLIT
    assert_false(_deterministic("[^a]|b"))  # what a set leaves out
    assert_true(_deterministic("[^a]|a"))
    assert_false(_deterministic("(?>ab|a)|b"))  # atomic arm: not looked into


# --- Backtracker lane: budget raise and the Pike fallbacks ------------------


def test_lookaround_pattern_exhausts_to_pike_on_every_verb() raises:
    # Lookaround keeps the pattern off every DFA lane AND off the memo, so
    # the nested quantifier's exponential miss at position 0 has one exit:
    # the budget raise, caught by each verb and re-run on the Pike VM
    # (whose lookaround arms this also exercises).
    # Python: re.search(r'(a+)+(?<=a)(?!a)b', 'a'*30+' aab') -> (31, 34),
    # group(1) == 'aa'.
    comptime P = "(a+)+(?<=a)(?!a)b"
    comptime R = Regex[P]
    assert_false(R._strategy.use_dfa)
    assert_false(R._use_dfa_span)
    assert_true(R._use_scan_filter)
    assert_equal(comptime (sbt_memo_rows_of(R.nfa)), 0)
    var re = R()
    var run = String("a") * 30
    assert_false(re.match(run).matched)
    var text = run + " aab"
    var m = re.search(text)
    assert_true(m.matched)
    assert_equal(m.start, 31)
    assert_equal(m.end, 34)
    assert_equal(m.group_str(text, 1), "aa")
    # No candidate byte at all: the scan filter answers before any walk.
    assert_false(re.search("xyz").matched)
    assert_true(re.is_match(text))
    assert_false(re.is_match(run))
    assert_false(re.match_prefix(text).matched)
    assert_equal(re.match_prefix(text, 31).span(), (31, 34))
    # ...where the arm behind the exponential one matches.
    comptime Q = Regex["(?:a|aa)+(?=b)|a"]
    assert_true(comptime (sbt_fallback(Q.nfa) == SbtFallback.pike))
    var late = Q()
    assert_equal(late.match_prefix(run).span(), (0, 1))
    assert_equal(late.match_prefix("b" + run, 1).span(), (1, 2))
    # Attempts that end within their budget add up: 40 runs of 14.
    var runs = (String("a") * 14 + " ") * 40
    assert_false(re.search(runs).matched)
    assert_equal(re.search(runs + "aab").span(), (600, 603))
    var two = run + " aab aab"
    var all = re.findall(two)
    assert_equal(len(all), 2)
    assert_equal(all[0], "aa")
    assert_equal(all[1], "aa")
    var it = re.finditer(two)
    assert_equal(len(it), 2)
    assert_equal(it[0].start, 31)
    assert_equal(it[1].start, 35)
    assert_equal(it[1].end, 38)
    assert_equal(re.replace(two, "X"), run + " X X")
    assert_equal(re.replace(two, "X", 1), run + " X aab")
    # The iterator hands over the same way, or finds no candidate left.
    var starts = List[Int]()
    for i in re.iter(two):
        starts.append(i.start)
    assert_equal(starts, [31, 35])
    starts.clear()
    for i in re.iter("aab xyz"):
        starts.append(i.start)
    assert_equal(starts, [0])
    # Handed over right behind a match, where the VM's first answer is the
    # empty match that Rust does not count.
    comptime E = Regex["(a+)+(?<=a)(?!a)b|"]
    assert_true(comptime (sbt_fallback(E.nfa) == SbtFallback.pike))
    assert_equal(comptime (sbt_memo_rows_of(E.nfa)), 0)
    var opt = E()
    var behind = "aab" + run
    var ends = opt.spans(behind)
    assert_equal(len(ends), 31)
    assert_equal(ends[0], (0, 3))
    assert_equal(ends[1], (4, 4))
    var i = 0
    for m in opt.iter(behind):
        assert_equal(m.span(), ends[i])
        i += 1
    assert_equal(i, 31)
    var parts = re.split(two)
    assert_equal(len(parts), 3)
    assert_equal(parts[0], run + " ")
    assert_equal(parts[1], " ")
    assert_equal(parts[2], "")


def test_positive_lookbehind_restores_slots_when_continuation_fails() raises:
    # `(?<=a)b` at the `c` of "ac": the assertion holds, the continuation
    # fails, and the walk must hand the slots back before moving on.
    comptime R = Regex["(?<=a)b"]
    assert_false(R._strategy.use_dfa)
    assert_false(R._use_dfa_span)
    var re = R()
    var m = re.search("ac ab")
    assert_true(m.matched)
    assert_equal(m.start, 4)
    assert_equal(m.end, 5)


# --- Backtracker lane: multiline BOL search verbs ---------------------------


def test_multiline_backref_search_skips_to_next_bol() raises:
    # A scan-filter candidate that is not at a line start makes the search
    # jump to the next newline; a match ending right after a newline is
    # already at a BOL, so finditer must not skip past it.
    comptime R = Regex["(?m)^(a)\\1\\n?"]
    assert_true(R._has_backref)
    assert_true(R._use_scan_filter)
    assert_equal(R._strategy.start_anchor, AnchorKind.bol_multiline)
    var re = R()
    var m = re.search("xa\naa")
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.end, 5)
    var it = re.finditer("aa\naa")
    assert_equal(len(it), 2)
    assert_equal(it[0].start, 0)
    assert_equal(it[0].end, 3)
    assert_equal(it[1].start, 3)
    assert_equal(it[1].end, 5)
    assert_false(re.search("xaa").matched)
    assert_false(re.search("x\nyy\n").matched)  # no `a` to begin with


def test_multiline_backref_empty_matches_bump() raises:
    # Empty matches at a BOL advance by one byte and then re-anchor.
    # Rust (fancy-regex): find_iter("\nb\n") -> [(0, 1), (3, 3)], the empty
    # match at 1 being right behind the first.
    comptime R = Regex["(?m)^(a?)\\1\\n?"]
    assert_true(R._has_backref)
    assert_false(R._use_scan_filter)
    assert_equal(R._strategy.start_anchor, AnchorKind.bol_multiline)
    var re = R()
    var it = re.finditer("\nb\n")
    assert_equal(len(it), 2)
    assert_equal(it[0].span(), (0, 1))
    assert_equal(it[1].span(), (3, 3))
    assert_equal(re.findall("\nb\n"), ["", ""])


# --- Capture lane: `^`-anchored patterns and the pinned-end loop exit -------


def test_bol_anchored_capture_lane_fills_slots() raises:
    # A `^`-anchored capture pattern has no restart threads: the scan from
    # 0 is the anchored attempt, and the slots are filled on that span.
    comptime R = Regex["^(?:(\\d+)-(\\d+)|(\\d+)+x|(\\d+)y)"]
    assert_true(R._use_dfa_span)
    assert_equal(R._strategy.start_anchor, AnchorKind.bol)
    var re = R()
    var text = "12-34 56-78"
    var it = re.finditer(text)
    assert_equal(len(it), 1)
    assert_equal(it[0].start, 0)
    assert_equal(it[0].end, 5)
    assert_equal(it[0].group_str(text, 1), "12")
    assert_equal(it[0].group_str(text, 2), "34")
    var all = re.findall(text)
    assert_equal(len(all), 1)
    assert_equal(all[0], "12")
    assert_false(re.search("x12-34").matched)
    # One attempt on the backtracker comes first. 20 digits are more than
    # it can split up in its budget: the table then has the end.
    var run = String("1") * 20
    assert_false(re.search(run).matched)
    var m = re.search(run + "y")
    assert_equal(m.span(), (0, 21))
    assert_equal(m.group_span(4), (0, 20))
    assert_false(m.group_matched(1) or m.group_matched(3))


def test_span_confirm_concedes_to_pike_when_the_backtracker_gives_up() raises:
    # The DFA finds the span outright; the backtracker's confirm on it
    # first burns SBT_BUDGET in the `c` arm (no `c` anywhere), and the
    # memo retry cannot collapse the inner `a+` giveback, so it concedes.
    # The lane must then take the slots from the Pike VM on that span
    # rather than answer without them. Hand-derived (CPython explodes on
    # the first arm): match (0, 601), group 1 unset, group 2 == 'a'*600.
    comptime R = Regex["(a+)+c|(a+)+b"]
    assert_true(R._use_dfa_span)
    assert_false(R._one_walk)
    var re = R()
    var text = String("a") * 600 + "b"
    var m = re.search(text)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 601)
    assert_false(m.group_matched(1))
    assert_equal(m.slots[2], 0)
    assert_equal(m.slots[3], 600)
    var it = re.finditer(text + " " + text)
    assert_equal(len(it), 2)
    assert_equal(it[1].start, 602)
    assert_equal(it[1].slots[3], 1202)


def test_loop_before_multiline_eol_with_pinned_end() raises:
    # The span confirm runs the backtracker pinned to the DFA's end: a
    # greedy loop whose exit is a multiline `$` then MATCH reduces to
    # "the loop reaches the pin and a newline follows it". The capture
    # lane's cheap anchored attempt would fill the slots itself, so the
    # first candidate is a run of `x` on which the `(?:x|xx)+y` arm burns
    # the attempt budget: the lane stops speculating and confirms spans.
    # Python: [(m.span(), m.group(1)) for m in re.finditer(
    #   r'(?m)(a)b*$|(?:x|xx)+y', 'x'*30 + ' ab\nxy')]
    #   -> [((31, 33), 'a'), ((34, 36), None)]
    comptime R = Regex["(?m)(a)b*$|(?:x|xx)+y"]
    assert_true(R._use_dfa_span)
    assert_false(R._one_walk)
    assert_true(R._sbt_general_loop)
    var re = R()
    var text = String("x") * 30 + " ab\nxy"
    var it = re.finditer(text)
    assert_equal(len(it), 2)
    assert_equal(it[0].start, 31)
    assert_equal(it[0].end, 33)
    assert_equal(it[0].group_str(text, 1), "a")
    assert_equal(it[1].start, 34)
    assert_equal(it[1].end, 36)
    assert_false(it[1].group_matched(1))
    assert_false(re.search("ab c").matched)
    # The pin at the end of the input: no byte behind it to look at.
    it = re.finditer(String("x") * 30 + " ab")
    assert_equal(len(it), 1)
    assert_equal(it[0].start, 31)
    assert_equal(it[0].end, 33)
    # match() pins the walk to the end of the input, where `$` holds too.
    var whole = re.match("abb")
    assert_true(whole.matched)
    assert_equal(whole.group_str("abb", 1), "a")
    assert_false(re.match("ab\n").matched)


def test_lazy_any_loop_stops_at_newline_when_stepping() raises:
    # `.` as the exit covers every body byte, so the lazy loop cannot
    # skip to candidate exits and steps byte by byte -- and must stop at
    # the newline the body cannot consume. The lane's anchored attempt at
    # the first `a` is that walk; the scan then finds the second `a`.
    # Python: re.search(r'a(.*?).b', 'a\nzb') is None;
    #         re.search(r'a(.*?).b', 'a\nazb').span() == (2, 5), g1 == ''
    comptime R = Regex["a(.*?).b"]
    assert_true(R._use_dfa_span)
    assert_true(R._lf_anchored_sbt)
    var re = R()
    assert_false(re.search("a\nzb").matched)
    # ... and at the end of input when no exit ever comes.
    assert_false(re.search("azzz").matched)
    var text = String("a\nazb")
    var m = re.search(text)
    assert_true(m.matched)
    assert_equal(m.start, 2)
    assert_equal(m.end, 5)
    assert_equal(m.group_str(text, 1), "")


def test_backtracker_skips_a_failed_leading_run() raises:
    # `\\w+(?=,)` leads with a greedy loop and has no backreference: after
    # the attempt at a word's first letter fails, every later start in
    # that word fails too (each reaches a subset of the lookahead's
    # positions), so the loops resume past the run. Lookaround keeps it on
    # the backtracker. Python: [(3, 5), (10, 12)].
    comptime R = Regex["\\w+(?=,)"]
    comptime lead = _lead_loop_class(R.nfa)
    assert_true(lead[0])
    assert_false(R._use_lf_dfa)
    var re = R()
    var ms = re.finditer("ab cd, ef gh, ij kl")
    assert_equal(len(ms), 2)
    assert_equal(ms[0].start, 3)
    assert_equal(ms[0].end, 5)
    assert_equal(ms[1].start, 10)
    assert_equal(ms[1].end, 12)
    var mid = re.search("ab cd, ef", 4)
    assert_equal(mid.start, 4)
    assert_equal(mid.end, 5)


def test_match_prefix_past_an_exhausted_attempt() raises:
    # A lazy pattern's match_prefix() is one budgeted backtracker attempt;
    # when 40 `x`s run it out (the first arm can deal them out to its 20
    # loops in C(40, 20) ways), the tables decide, and the classic table's
    # longest end, the last `z`, is not the answer. Python (on 10 `x`s, for
    # the time it takes): the match ends at the first `z`.
    comptime R = Regex["(?:.*?x){20}y|x.*?z|!"]
    assert_true(R._use_lf_dfa and R._lf_anchored_sbt)
    var re = R()
    var run = String("x") * 40
    var late = run + "zz"
    assert_equal(re._sbt_match_at(late.as_bytes(), 0), -2)
    assert_equal(re.match_prefix(late).span(), (0, 41))
    assert_false(re.match_prefix(run).matched)
    # is_match() asks the same way, and has no candidate past the end.
    assert_true(re.is_match(late))
    assert_false(re.is_match(run))
    assert_false(re.is_match("xx"))
    assert_false(re.is_match("xx", 2))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
