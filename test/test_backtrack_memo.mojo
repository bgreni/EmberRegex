"""Tests for (state, pos) memoization in the specialized backtracker.

The memo caches "this general SPLIT, at this position, was fully explored
and failed" so the exponential re-exploration that ReDoS shapes like
`(?:a|aa)+b` depend on collapses to O(splits x positions). Only failures
that ran to completion are recorded, so a memoized run returns exactly
what the unmemoized one would — these tests pin both halves: the shapes
that used to exhaust SBT_BUDGET now finish inside the backtracker, and
every result still agrees with the Pike VM.
"""

from emberregex import Regex
from emberregex.backtrack import (
    SBT_BUDGET,
    SBT_MEMO_BUDGET_FACTOR,
    SBT_LOOP_ROWS,
    SBT_TEXT_WAYS,
    SBT_MEMO_BUDGET_MIN,
    SbtLoopMemo,
    sbt_look_rows,
    sbt_look_skip,
    _SbtSt,
    _sbt_loop_remembers,
    _sbt_nested_states,
    _sbt_single_byte,
    _sbt_try_match,
    sbt_memo_budget,
    sbt_memo_rows_of,
    sbt_saves_eagerly,
)
from emberregex.choices import CH_LOOP, sbt_choices
from emberregex.fallback import SbtMemo
from emberregex.engine import _sbt_memo_words, _sbt_run
from emberregex.nfa import (
    NFAStateKind,
    _build_static_nfa,
    split_cycle_flags,
)
from emberregex.set_prefilter import (
    confirm_end_holds,
    confirm_guarded,
    confirm_span,
)
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.collections import Array
from std.sys import is_defined
from std.testing import assert_true, assert_false, assert_equal, TestSuite


# Bytes the memo tests walk. `run_coverage.py` compiles at -O0, where a frame
# takes 20 KB and 1500 bytes do not fit the walk's stack budget; without the
# memo 100 bytes are out of reach just as well.
comptime LONG = 100 if is_defined["COVERAGE"]() else 1500


def _sbt_end[p: String](input: String, pos: Int = 0) raises -> Int:
    """End offset the backtracker reaches from `pos`, or a raise when it
    gave up (budget/depth) — i.e. when the caller would fall back to the
    Pike VM. Tests call this instead of `search` precisely so the fallback
    is visible instead of being papered over."""
    comptime R = Regex[p]
    var slots = Array[Int, R._num_slots](fill=-1)
    var memo = SbtMemo()
    return _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](input.as_bytes(), pos, slots, memo)


def test_ambiguous_alternation_plus_stays_in_backtracker() raises:
    # `(?:a|aa)+` splits every run of `a`s into Fibonacci-many paths; with
    # no `b` to find, an unmemoized walk explores all of them and burns
    # SBT_BUDGET. Before the memo this call raised — that raise IS the
    # Pike fallback, so a plain -1 is the thing being asserted.
    #
    # The size is bounded by SBT_STACK_BUDGET, not by the memo: this
    # shape recurses ~3 frames per input byte and concedes past n=1898
    # under `-D ASSERT=all` (frames are ~12x smaller without it). It
    # used to read 2000, which wanted ~7.4 MB — it "fit" only because
    # the guard of the day counted calls and let the walk run to within
    # a few hundred KB of the 8 MiB main-thread stack, and the same
    # shape with `a{2,}` for the second arm SIGSEGV'd. What the memo has
    # to make true is unchanged and still asserted: without it this walk
    # cannot finish at any of these sizes.
    comptime P = "(?:a|aa)+b"
    var text = String("a") * LONG + "c"
    assert_equal(_sbt_end[P](text), -1)


def test_nested_quantifier_matches_pike() raises:
    comptime P = "(a+)+b"
    var text = String("a") * 30
    assert_equal(_sbt_end[P](text), -1)
    var re = Regex[P]()
    assert_false(re.search(text).matched)
    assert_false(re._pike_search(text).matched)


def test_nested_quantifier_positive_matches_pike() raises:
    comptime P = "(a+)+b"
    var text = String("a") * 30 + "b"
    var re = Regex[P]()
    var got = re.search(text)
    var want = re._pike_search(text)
    assert_true(got.matched)
    assert_equal(got.start, want.start)
    assert_equal(got.end, want.end)
    assert_equal(got.group_str(text, 1), want.group_str(text, 1))


def test_captures_unchanged() raises:
    comptime P = "(a|ab)(c|bcd)(d*)"
    var re = Regex[P]()
    var text = String("abcd")
    var got = re.search(text)
    var want = re._pike_search(text)
    assert_true(got.matched)
    assert_equal(got.start, want.start)
    assert_equal(got.end, want.end)
    for g in range(1, 4):
        assert_equal(got.group_str(text, g), want.group_str(text, g))


def test_memo_unsound_for_backreferences() raises:
    # A BACKREF reads capture slots, so a subtree's outcome is no longer a
    # function of (state, pos) and the memo must stay off.
    comptime R = Regex[r"(a+)\1b"]
    assert_false(R._sbt_memo_ok)
    comptime ROWS = sbt_memo_rows_of(R.nfa)
    assert_equal(ROWS, 0)


def test_memo_unsound_for_lookaround() raises:
    # Lookaround re-enters the same states with anchored_end forced False,
    # so bits set by the outer walk would be read by a walk whose MATCH
    # accepts anywhere.
    comptime R = Regex["(?:a|aa)+(?=b)b"]
    assert_false(R._sbt_memo_ok)
    comptime ROWS = sbt_memo_rows_of(R.nfa)
    assert_equal(ROWS, 0)
    comptime L = Regex["(?:a|aa)+(?<=aa)b"]
    assert_false(L._sbt_memo_ok)


def test_memo_only_for_general_cyclic_splits() raises:
    # Sound, but nothing to memoize: `\w+` and `a+` are simple loops the
    # backtracker runs as iteration, and a leading alternation is acyclic.
    comptime SIMPLE = Regex["a+b"]
    assert_true(SIMPLE._sbt_memo_ok)
    comptime SIMPLE_ROWS = sbt_memo_rows_of(SIMPLE.nfa)
    assert_equal(SIMPLE_ROWS, 0)
    comptime ALT = Regex["(cat|dog)food"]
    comptime ALT_ROWS = sbt_memo_rows_of(ALT.nfa)
    assert_equal(ALT_ROWS, 0)
    # The loop over an alternation is the shape that re-explores.
    comptime AMBIG = Regex["(a|aa)+b"]
    assert_true(AMBIG._sbt_memo_ok)
    comptime AMBIG_ROWS = sbt_memo_rows_of(AMBIG.nfa)
    # One row per state, so the memo covers the whole NFA once the pattern
    # has a general cyclic SPLIT at all.
    assert_true(AMBIG_ROWS > 0)
    comptime AMBIG_STATES = len(AMBIG.nfa.states)
    assert_equal(AMBIG_ROWS, AMBIG_STATES)


def test_search_agrees_with_pike_on_ambiguous_loop() raises:
    # The memo is built at the first candidate position and reused by every
    # later one, so a wrong bit would show up as a missed or moved match.
    comptime P = "(a|aa)+b"
    var re = Regex[P]()
    var texts = [
        String("a") * 600 + "c",
        String("a") * 600 + "c" + String("a") * 5 + "b",
        String("a") * 300 + "b" + String("a") * 300 + "b",
        String("aab"),
        String("b"),
        String(""),
    ]
    for i in range(len(texts)):
        ref text = texts[i]
        var got = re.search(text)
        var want = re._pike_search(text)
        assert_equal(got.matched, want.matched)
        if want.matched:
            assert_equal(got.start, want.start)
            assert_equal(got.end, want.end)
            assert_equal(got.group_str(text, 1), want.group_str(text, 1))


def test_findall_agrees_with_pike_on_ambiguous_loop() raises:
    # findall keeps one memo across every attempt in the walk; each match
    # must still be the leftmost-first one the Pike VM reports.
    comptime P = "(a|aa)+b"
    var re = Regex[P]()
    var text = (
        String("a") * 400
        + "c"
        + String("a") * 3
        + "b"
        + String("a") * 200
        + "c"
        + String("aab")
    )
    var found = re.findall(text)
    # findall reports group 1 (Python-flavored), so the ground truth walks
    # the Pike VM the same way and reads the same group.
    var want = List[String]()
    var pos = 0
    while pos <= text.byte_length():
        var rest = String(unsafe_from_utf8=text.as_bytes()[pos:])
        var m = re._pike_search(rest)
        if not m.matched:
            break
        want.append(String(m.group_str(rest, 1)))
        pos += m.end if m.end > m.start else m.start + 1
    assert_equal(len(found), len(want))
    for i in range(len(found)):
        assert_equal(found[i], want[i])


def test_replace_and_split_carry_the_memo() raises:
    # Every verb owns its own memo buffer; these two walk their own loops,
    # so a mis-scoped buffer would show up here as a wrong result rather
    # than only as lost sharing.
    comptime P = "(a|aa)+b"
    var re = Regex[P]()
    var text = String("a") * 300 + "c" + String("aab") + String("a") * 300 + "c"
    assert_equal(
        re.replace(text, "X"),
        String("a") * 300 + "cX" + String("a") * 300 + "c",
    )
    var parts = re.split(text)
    assert_equal(len(parts), 2)
    assert_equal(parts[0], String("a") * 300 + "c")
    assert_equal(parts[1], String("a") * 300 + "c")


def test_aborted_attempt_leaves_no_poisoned_bits() raises:
    # A memoized attempt that runs out of budget or depth marks every
    # general SPLIT it unwinds through, and those subtrees were cut off,
    # not refuted. The buffer has to be discarded rather than handed to the
    # next attempt, which would read them as refutations. Both inputs are
    # the same length on purpose, so the stale-size check in `_sbt_run`
    # cannot be what saves the second one — without the discard this
    # returns -1 on an input that plainly matches.
    #
    # The memo keeps the work linear, so what the attempt runs out of is
    # stack, and the bytes a frame costs are the compiler's: Mojo 1.0.0
    # conceded at 2200 a's under -D ASSERT=all, 1.1.0rc0 not before 14000.
    # Find a conceding length by doubling instead of pinning one.
    comptime P = "(a|aa)+b"
    comptime R = Regex[P]
    var memo = SbtMemo()
    var n = 2200
    var raised = False
    while not raised:
        assert_true(n <= 1 << 20, "no input length exhausts the backtracker")
        memo = SbtMemo()
        var aborts = String("a") * n + "c"
        var slots = Array[Int, R._num_slots](fill=-1)
        try:
            _ = _sbt_run[
                pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
            ](aborts.as_bytes(), 0, slots, memo)
        except:
            raised = True
        if not raised:
            n *= 2
    assert_equal(len(memo), 0, "an aborted attempt's bits are discarded")
    var matches = String("aab") + String("a") * (n - 2)
    assert_equal(matches.byte_length(), n + 1)
    var slots2 = Array[Int, R._num_slots](fill=-1)
    var end = _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](matches.as_bytes(), 0, slots2, memo)
    assert_equal(end, 3)
    # And through the public verb, which is what would silently miss.
    var re = Regex[P]()
    var got = re.search(matches)
    var want = re._pike_search(matches)
    assert_true(got.matched)
    assert_equal(got.start, want.start)
    assert_equal(got.end, want.end)


def _sbt_concedes[p: String](input: String) raises -> Bool:
    """True when the backtracker gives up on `input` and the caller falls
    back to the Pike VM."""
    try:
        _ = _sbt_end[p](input)
        return False
    except:
        return True


def test_memo_budget_is_table_proportional() raises:
    # The memo lane is a retry of a walk that already spent SBT_BUDGET,
    # and the engine it is trying to avoid (the Pike VM) costs one pass
    # over the same rows x positions table. So the allowance is a small
    # multiple of that table, clamped at both ends.
    assert_equal(sbt_memo_budget(8, 1000), SBT_MEMO_BUDGET_FACTOR * 8 * 1001)
    # Short inputs fall to the floor, not to a handful of units.
    assert_equal(sbt_memo_budget(4, 3), SBT_MEMO_BUDGET_MIN)
    # And it never exceeds the budget the first attempt already blew.
    assert_equal(sbt_memo_budget(64, 1_000_000), SBT_BUDGET)


def test_memo_concedes_when_it_cannot_collapse_the_search() raises:
    # `(a+|ab)+c` re-explores through a general SPLIT, so it gets a memo —
    # but its blow-up is the *iterative* giveback of the inner `a+`, which
    # the memo cannot collapse: every memoized visit still hands back one
    # byte at a time, so the memoized walk is O(n^2) where the Pike VM is
    # O(states x n). Finishing it lost: `search` on 600 `a`s measured
    # 833us memoized against 137us for conceding. The budget in
    # `sbt_memo_budget` exists to make the walk concede here, and this
    # test is what pins that (before it, this returned -1 without ever
    # raising, and the whole search stayed in the backtracker).
    # (`(a+)+b` is a loop: what its `a+` gives back only `a+` would take.)
    comptime P = "(a+|ab)+c"
    assert_true(_sbt_concedes[P](String("a") * 600))
    # The concession is not a wrong answer: the fallback still agrees.
    var re = Regex[P]()
    var texts = [
        String("a") * 600,
        String("a") * 600 + "b",
        String("a") * 300 + "b" + String("a") * 300,
        String("aab"),
        String("b"),
        String(""),
    ]
    for i in range(len(texts)):
        ref text = texts[i]
        var got = re.search(text)
        var want = re._pike_search(text)
        assert_equal(got.matched, want.matched)
        if want.matched:
            assert_equal(got.start, want.start)
            assert_equal(got.end, want.end)
            assert_equal(got.group_str(text, 1), want.group_str(text, 1))


def test_giving_up_half_way_keeps_the_matches_so_far() raises:
    # The list verbs hand the REST of the input to the Pike VM: "aab" is
    # the backtracker's match, the run of 600 is where it gives up, and
    # everything after comes from the VM. The lookahead keeps the pattern
    # off the DFA lanes, whose search verbs never use this fallback.
    comptime P = "(a+)+(?=b)b"
    assert_false(Regex[P]._use_lf_lane)
    var text = "aab-" + String("a") * 600 + "-ab-aaab"
    assert_true(_sbt_concedes[P](String("a") * 600))
    var re = Regex[P]()
    var got = re.finditer(text)
    var want = re._pike_finditer(text)
    assert_equal(len(got), 3)
    assert_equal(len(want), 3)
    for i in range(3):
        assert_equal(got[i].span(), want[i].span())
        assert_equal(got[i].group_span(1), want[i].group_span(1))
    assert_equal(got[1].span(), (605, 607))
    # iter() keeps the VM it handed over to for the steps that follow.
    var i = 0
    for m in re.iter(text):
        assert_equal(m.span(), want[i].span())
        assert_equal(m.group_span(1), want[i].group_span(1))
        i += 1
    assert_equal(i, 3)
    assert_equal(re.replace(text, "<\\1>"), re._pike_replace(text, "<\\1>"))


def test_memo_still_collapses_the_shape_it_is_for() raises:
    # The other side of the same boundary: `(a|aa)+b` has no simple loop
    # inside its cycle, so one visit per (SPLIT, position) is all it needs
    # and it finishes well inside the table-proportional budget. If a
    # future tightening of `sbt_memo_budget` starves this, the row
    # `memo_ambiguous_plus_miss_1500` loses its ~2x and this fails first.
    #
    # 1500 is also inside SBT_STACK_BUDGET for this shape, which concedes
    # past n=1858 under `-D ASSERT=all` — a 19% margin here, and ~9x in
    # the release build the bench row is measured in.
    comptime P = "(a|aa)+b"
    assert_false(_sbt_concedes[P](String("a") * LONG + "c"))
    assert_equal(_sbt_end[P](String("a") * LONG + "c"), -1)


def test_search_reuses_the_memo_across_candidates() raises:
    # A consuming continuation after a multiline `$` keeps the pattern off
    # every DFA lane, so `search` walks the backtracker from each
    # candidate with ONE memo: the attempt at position 0 exhausts
    # SBT_BUDGET and builds it, every later candidate starts on the
    # memoized walker straight away, and the match at the end is found
    # by that walker rather than by a fresh budgeted attempt.
    # Hand-derived (CPython explodes on this input):
    #   re.search(r'(?m)(a|aa)+b$\n', 'a'*600 + 'c\naab\n') -> (602, 606),
    #   group(1) == 'a'.
    comptime P = "(?m)(a|aa)+b$\\n"
    comptime R = Regex[P]
    assert_false(R._strategy.use_dfa)
    assert_false(R._use_dfa_span)
    assert_true(comptime (sbt_memo_rows_of(R.nfa)) > 0)
    var re = R()
    var text = String("a") * 600 + "c\naab\n"
    var m = re.search(text)
    assert_true(m.matched)
    assert_equal(m.start, 602)
    assert_equal(m.end, 606)
    assert_equal(m.group_str(text, 1), "a")
    assert_false(re.search(String("a") * 600 + "c\naab").matched)


def test_memo_reused_for_same_length_dropped_for_another() raises:
    # `_sbt_run` keeps the memo an earlier attempt of the walk built (a
    # later attempt on the same input starts memoized), and drops a
    # buffer sized for a different input length as stale.
    comptime P = "(a|aa)+b"
    comptime R = Regex[P]
    var memo = SbtMemo()
    var text = String("a") * 300 + "c" + "aab"
    var slots = Array[Int, R._num_slots](fill=-1)
    var end0 = _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](text.as_bytes(), 0, slots, memo)
    assert_equal(end0, -1)
    var words = len(memo)
    assert_true(words > 0, "the exhausted attempt built the memo")
    var slots2 = Array[Int, R._num_slots](fill=-1)
    var end1 = _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](text.as_bytes(), 301, slots2, memo)
    assert_equal(end1, 304)
    assert_equal(slots2[0], 302)
    assert_equal(slots2[1], 303)
    assert_equal(len(memo), words)
    # A different length: stale buffer dropped; the fresh attempt fits
    # the budget, so no memo is rebuilt.
    var other = String("aab")
    var slots3 = Array[Int, R._num_slots](fill=-1)
    var end2 = _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](other.as_bytes(), 0, slots3, memo)
    assert_equal(end2, 3)
    assert_equal(len(memo), 0)


def _marks_its_failures[
    P: StaticString
](leads: List[String], round: String, tails: List[String]) raises:
    comptime R = Regex[P]
    comptime ROWS = sbt_memo_rows_of(R.nfa)
    assert_true(ROWS > 0)
    var marked = 0
    var found = 0
    for lead in leads:
        for passes in range(4):
            for tail in tails:
                var text = lead + round * passes + tail
                var b = text.as_bytes()
                var memo = SbtMemo(_sbt_memo_words(ROWS, len(b)))
                for pos in range(len(b) + 1):
                    var with_memo = Array[Int, R._num_slots](fill=-1)
                    var without = Array[Int, R._num_slots](fill=-1)
                    var none = SbtMemo()
                    var end = _sbt_run[
                        pattern=R.pattern,
                        state_idx=R._start,
                        num_slots=R._num_slots,
                    ](b, pos, with_memo, memo)
                    assert_equal(
                        end,
                        _sbt_run[
                            pattern=R.pattern,
                            state_idx=R._start,
                            num_slots=R._num_slots,
                        ](b, pos, without, none),
                        text,
                    )
                    assert_equal(len(none), 0)
                    found += Int(end >= 0)
                    assert_equal(with_memo[0], without[0], text)
                    assert_equal(with_memo[1], without[1], text)
                for k in range(len(memo)):
                    marked += Int(memo.word(k) != 0)
    assert_true(found > 100, String(found))
    assert_true(marked > 100, String(marked))


def test_loops_and_joins_mark_their_failures() raises:
    # A loop that is walked as one and an alternation walked up to where its
    # arms meet have no walk of their own per pass, so they mark by hand
    # what failed. With a memo from the start, every attempt has to end as it
    # does without: `\\w?\\w` comes back to the places `\\w` failed from.
    _marks_its_failures["(?:\\w|\\w?\\w)(?:(ab|cd)x)*c"](
        ["", "x", "xa", "ab"],
        "abxcdx",
        ["", "c", "a", "ab", "abc", "cd", "abd", "cdxc", "-"],
    )
    # Here the second loop is the one walked as one (`CH_LOOP`).
    comptime L = "(?:a|ab)*(?:(\\d)x)*;"
    comptime R = Regex[L]
    var loops = 0
    var nfa = materialize[R.nfa]()
    var choices = sbt_choices(nfa, split_cycle_flags(nfa))
    for f in choices.flags:
        loops += Int(f & CH_LOOP != 0)
    assert_equal(loops, 1)
    _marks_its_failures[L](
        ["", "a", "ab", "aab", "-ab"],
        "1x2x",
        ["", ";", "1", "1x;", "x-", "a;", "3x"],
    )


def test_backreference_gives_back_when_the_reference_overruns() raises:
    # `(a+)\1b` on "aab": the greedy group takes both `a`s and the
    # reference would run past the end of input, so the loop gives one
    # back before `\1` and `b` can match.
    var re = Regex[r"(a+)\1b"]()
    var text = String("aab")
    var m = re.match(text)
    assert_true(m.matched)
    assert_equal(m.end, 3)
    assert_equal(m.group_str(text, 1), "a")
    assert_false(re.match("aaab").matched)


def test_exit_that_starts_at_the_end_or_at_a_byte() raises:
    # The end is not a byte to test the way on by: it is tried there first.
    var re = Regex["(\\d+)(?:5x)?"]()
    var m = re.match("1255")
    assert_true(m.matched)
    assert_equal(m.slots[1], 4)
    m = re.match("12555x")
    assert_equal(m.slots[1], 4)
    assert_false(re.match("1255x5").matched)


def _sbt_slots[p: String](input: String) raises -> List[Int]:
    """[end, slot 0, slot 1, ...] of the backtracker's attempt at 0."""
    comptime R = Regex[p]
    var slots = Array[Int, R._num_slots](fill=-1)
    var memo = SbtMemo()
    var end = _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](input.as_bytes(), 0, slots, memo)
    var out = List[Int]()
    out.append(end)
    for k in range(R._num_slots):
        out.append(slots[k])
    return out^


def _assert_ints(got: List[Int], want: List[Int], label: String) raises:
    assert_equal(len(got), len(want), label)
    for i in range(len(want)):
        assert_equal(got[i], want[i], String(label, " [", i, "]"))


def test_slots_written_through_an_address() raises:
    # The walk reaches the slots through their address and, without a
    # BACKREF or a lookaround, writes them in one of two ways.
    assert_false(comptime (sbt_saves_eagerly(Regex["(a)x|ab"].nfa)))
    assert_true(comptime (sbt_saves_eagerly(Regex["(a|b)\\1"].nfa)))
    assert_true(comptime (sbt_saves_eagerly(Regex["(?=(a))a"].nfa)))
    # A group's only SAVE, on no cycle: written on the way in, reset when
    # its arm fails — the failed first arm leaves nothing behind.
    _assert_ints(_sbt_slots["(a)x|ab"]("ab"), [2, -1, -1], "(a)x|ab")
    _assert_ints(_sbt_slots["(a)x|ab"]("ax"), [2, 0, 1], "(a)x|ab on ax")
    _assert_ints(_sbt_slots["(a)x|ab"]("ac"), [-1, -1, -1], "(a)x|ab miss")
    # Groups under a quantifier: written on the way out, the LAST
    # iteration that set a group wins and an earlier group is kept.
    _assert_ints(
        _sbt_slots["(?:(a)|(b))*c"]("abac"), [4, 2, 3, 1, 2], "last a, kept b"
    )
    _assert_ints(
        _sbt_slots["(?:(a)|(b))*c"]("aab"), [-1, -1, -1, -1, -1], "loop miss"
    )
    # A counted repetition copies the group: several SAVE states for one
    # slot, the last copy's position is the answer.
    _assert_ints(_sbt_slots["(a){3}"]("aaa"), [3, 2, 3], "(a){3}")
    # Written on the way in (a lookaround reads slots mid-walk): the
    # assertion's capture is kept, the failed arm's is undone.
    _assert_ints(
        _sbt_slots["(?=(a))(?:(a)x|ab)"]("ab"), [2, 0, 1, -1, -1], "lookahead"
    )


def test_split_arms_filtered_by_first_byte() raises:
    comptime P = "(if)|(else)|(x+)"
    comptime R = Regex[P]
    # The first arm must start with 'i', and only with it.
    comptime first = _SbtSt[P, R.nfa.states[R._start].out1].info
    comptime single = _sbt_single_byte(first.search)
    assert_equal(single, ord("i"))
    # An arm that can match the empty string is never filtered.
    comptime E = Regex["(a*)|b"]
    comptime e1 = _SbtSt["(a*)|b", E.nfa.states[E._start].out1].info.search
    assert_equal(e1.reduce_and(), 0xFF)
    # Same answers as without the filter...
    assert_equal(_sbt_end[P]("if"), 2)
    assert_equal(_sbt_end[P]("else"), 4)
    assert_equal(_sbt_end[P]("xxx"), 3)
    assert_equal(_sbt_end[P]("ix"), -1)
    assert_equal(_sbt_end[P](""), -1)
    assert_equal(_sbt_end["(a*)|b"]("b"), 0)
    # ...for a fraction of the work: on a byte no arm starts with, only the
    # two SPLITs of the chain and the head of the last arm run (three arms
    # entered and failed cost a unit per state they reached).
    var slots = Array[Int, R._num_slots](fill=-1)
    var budget = SBT_BUDGET
    var end = _sbt_try_match[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ]("zzz".as_bytes(), 0, slots, budget, 0, 0, -1)
    assert_equal(end, -1)
    assert_true(SBT_BUDGET - budget <= 4)


def _loop_memo_steps[p: String](text: String, shared: Bool) raises -> Int:
    """The steps of one attempt per position of `text`, all with one
    `SbtLoopMemo` or each without; every answer is checked against the
    walk without a memo."""
    comptime R = Regex[p]
    var bytes = text.as_bytes()
    var loops = SbtLoopMemo()
    var steps = 0
    for pos in range(len(bytes) + 1):
        var plain = Array[Int, R._num_slots](fill=-1)
        var slots = Array[Int, R._num_slots](fill=-1)
        var b0 = SBT_BUDGET
        var b1 = SBT_BUDGET
        var e0 = _sbt_try_match[
            pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
        ](bytes, pos, plain, b0, 0, 0, -1)
        var e1 = _sbt_try_match[
            pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
        ](bytes, pos, slots, b1, loops.addr(), 0, -1)
        loops.alive()
        assert_equal(e0, e1, String(p, " at ", pos))
        for i in range(R._num_slots):
            assert_equal(plain[i], slots[i], String(p, " at ", pos))
        steps += SBT_BUDGET - (b1 if shared else b0)
    return steps


def test_loop_memo_answers_once_per_run() raises:
    # A loop entered again inside a run it has been through starts from what
    # it learned there: one attempt per position is linear together.
    # (The exit's second byte is one of many: `1x` would be looked for whole.)
    comptime LOOK = "(?=(\\w*1)[^a])a"
    comptime NEST = "(a.*)b.*cd"
    var text = String("a1") * 400 + "a a1x" + String("a1") * 20 + "x"
    assert_true(_loop_memo_steps[LOOK](text, shared=False) > 100_000)
    var words = String("abcz") * 200 + "\nabcd" + String("bcad") * 9
    assert_true(_loop_memo_steps[NEST](words, shared=False) > 100_000)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(_loop_memo_steps[LOOK](text, shared=True) < 20_000)
        assert_true(_loop_memo_steps[NEST](words, shared=True) < 20_000)

    # A lazy loop likewise, whether the run has an exit that leads on or
    # none: the text has a line of each kind.
    comptime LAZY = "(?=.*?1x)a"
    var lines = String("a1") * 200 + "\n" + String("a1") * 200 + "xa1"
    assert_true(_loop_memo_steps[LAZY](lines, shared=False) > 50_000)
    assert_true(_loop_memo_steps[LAZY](lines, shared=True) < 5_000)

    # A loop in front of a reference has a row for each of a few texts of the
    # group: a closed tag, open ones, and one that is closed further on.
    comptime TAG = "<(\\w+)>.*?</\\1>"
    comptime LAST = "<(\\w+)>[^\\n]*</\\1>"
    var tags = (
        String("<b><i>x</b><br>") * 40
        + "\n"
        + String("<b><i></u><br><p>y") * 40
        + "</p><b></i>"
    )
    assert_true(_loop_memo_steps[TAG](tags, shared=False) > 20_000)
    assert_true(_loop_memo_steps[TAG](tags, shared=True) < 10_000)
    assert_true(_loop_memo_steps[LAST](tags, shared=False) > 20_000)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(_loop_memo_steps[LAST](tags, shared=True) < 10_000)
    assert_equal(comptime (_loop_rows[TAG]()), 2 * SBT_TEXT_WAYS)

    # Which loops get a row: not one whose way on reads a capture, or
    # cannot fail; not a bounded one; a lazy one whose exit is a byte and
    # MATCH only inside a lookaround.
    assert_equal(comptime (_loop_rows["(\\w+)-\\1"]()), 0)
    assert_equal(comptime (_loop_rows["([\"']).*?\\1"]()), 0)
    # (One exit, and no attempt from inside the run.)
    assert_equal(comptime (_loop_rows["<(\\w+)>[^<]*</\\1>"]()), 0)
    assert_equal(comptime (_loop_rows["(.)(.).*\\1\\2"]()), 0)
    assert_equal(comptime (_loop_rows["(.)(?:.*,(.))+\\2"]()), 0)
    assert_equal(comptime (_loop_rows["(\\w+)"]()), 0)
    assert_equal(comptime (_loop_rows["\\w{2,9}-"]()), 0)
    assert_true(comptime (_loop_rows["\\w{2,}-"]()) > 0)
    assert_equal(comptime (_loop_rows["<.*?>"]()), 0)
    assert_equal(comptime (_loop_rows["(?=.*?>)<"]()), 1)
    # A pattern past the rows leaves the last loops without one.
    assert_equal(
        comptime (_loop_rows["a*b" * (SBT_LOOP_ROWS + 1)]()), SBT_LOOP_ROWS
    )


def test_which_loops_have_rows_for_the_texts_of_a_group() raises:
    """1 + g: the rows of a loop hold for one text of group g each."""

    def most(p: String) raises -> Int:
        var nfa = _build_static_nfa(p)
        var nested = _sbt_nested_states(nfa)
        var out = 0
        for s in range(len(nfa.states)):
            ref st = nfa.states[s]
            if st.kind != NFAStateKind.split or not split_cycle_flags(nfa)[s]:
                continue
            var exit = st.out2 if st.greedy else st.out1
            out = max(
                out, _sbt_loop_remembers(nfa, s, exit, st.greedy, nested[s])
            )
        return out

    assert_equal(most("(?i)<(\\w+)>.*?</\\1>"), 2)
    assert_equal(most("(a)(\\w+):.*x\\2"), 3)
    # The reference stands right behind the loop, the loop is narrow, or one of
    # two wide ones, or the group is written again behind it.
    assert_equal(most("([\"']).*?\\1"), 0)
    assert_equal(most("(a)b\\w*-\\1"), 0)
    assert_equal(most("(\\w)-.*x.*y\\1"), 2)
    assert_equal(most("(.)(?:.*,(.))+\\2"), 0)
    # Two groups are read; the loop has one exit, and no match begins in it.
    assert_equal(most("(.)(.).*x\\1\\2"), 0)
    assert_equal(most("<(\\w+)>[^<]*</\\1>"), 0)
    assert_equal(most("a*b"), 1)


def test_failed_lookahead_rules_out_its_run() raises:
    # `(?=.*x)a`: the first attempt at a line without an x answers for every
    # start in the line, which no attempt is made at then.
    comptime LOOK = "(?=(\\w*1)x)a"
    comptime R = Regex[LOOK]
    comptime ROWS = sbt_look_rows[LOOK]()
    assert_equal(ROWS[0], 0)
    assert_equal(ROWS[1], 0)
    assert_equal(ROWS[2], -1)
    var text = String("a1") * 40 + "x" + String("a1") * 40 + " a1x"
    var bytes = text.as_bytes()
    var loops = R._Loops()
    var slots = Array[Int, R._num_slots](fill=-1)
    # No memo, no news.
    var skip = sbt_look_skip[ROWS[0], ROWS[1]](loops.addr(), 5)
    loops.alive()
    assert_equal(skip, 5)
    for s in [81, 0, 1]:
        var budget = SBT_BUDGET
        var end = _sbt_try_match[
            pattern=LOOK, state_idx=R._start, num_slots=R._num_slots
        ](bytes, s, slots, budget, loops.addr(), 0, -1)
        skip = sbt_look_skip[ROWS[0], ROWS[1]](loops.addr(), s)
        loops.alive()
        # Behind the x nothing leads on up to the blank. In front of it the
        # run from 0 has an exit that does, so the start at 1 is asked too.
        assert_equal(end, 1 if s == 0 else -1)
        assert_equal(skip, 161 if s == 81 else s)
    var re = R()
    assert_equal(re.search(text).start, 0)
    assert_equal(re.search(text, 80).start, 162)
    # What the lookahead takes in front of its loop counts, a negated one
    # and a bounded loop say nothing, and the walk stops at the first byte
    # the match takes.
    comptime FAR = sbt_look_rows["^(?!\\w*3)(?=ab\\w*1x)(?=.{2,}y)a(?=.*z)"]()
    assert_equal(FAR[1], 2)
    assert_true(FAR[0] >= 0 and FAR[2] >= 0)
    assert_equal(FAR[3], 2)
    assert_equal(FAR[4], -1)
    # An x is not looked for from every a: linear in the line's length.
    var line = Regex["(?=.*x)a"]()
    for n in [20, 100, 5000]:
        assert_false(line.is_match(String("a") * n + "\nx"))


def _loop_rows[p: String]() -> Int:
    return _SbtSt[p, 0].info.loop_rows


def test_every_loop_has_its_row() raises:
    """A pattern whose match() has a table and whose searches do not: the walk
    wrote its loops' rows behind a memo that had been given none, and iter()
    read them before anything was written."""
    comptime R = Regex["b(?:\\B\\d*){2,}c"]
    assert_true(R._strategy.use_dfa and not R._use_lf_lane)
    assert_equal(R._loop_rows, _SbtSt[R._pat, R._start].info.loop_rows, "rows")
    assert_true(R._loop_rows > 0 and R._bt_loops)
    var re = R()
    var text = (
        String("b01991119901001119901c\nb0123456789012345678901 b9c ") * 9
    )
    var want = re._pike_finditer(text)
    assert_equal(len(want), 18)
    var i = 0
    for m in re.iter(text):
        assert_equal((m.start, m.end), (want[i].start, want[i].end))
        i += 1
    assert_equal(i, len(want))
    assert_equal(re.count(text), len(want))


def test_attempts_that_give_up_share_one_credit() raises:
    # A line with an open quote and 32 pairs is 2 ** 32 ways. The first one
    # that gives up leaves the later ones 32 steps a byte in all; a second
    # that gives up has spent them, or each line costs a pass over the text.
    comptime P = "([\"'])(?:\\\\.|(?!\\1).)*\\1"
    comptime R = Regex[P]
    var line = '"' + "\\a" * 32 + "\n"
    var text = line * 3
    var memo = SbtMemo()
    for k in range(3):
        var slots = Array[Int, R._num_slots](fill=-1)
        var end = _sbt_run[
            pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
        ](text.as_bytes(), k * line.byte_length(), slots, memo)
        assert_equal(end, -1)
        assert_equal(memo.word(0), 0 if k > 0 else 32 * text.byte_length())


def test_failing_attempts_add_up() raises:
    # No attempt of this search spends its budget, but each is a pass over
    # the words in front of it. The walk counts them together, and goes on
    # with the memo: the attempts behind that are cheap.
    comptime P = "(?:\\w++\\s?)+!"
    comptime R = Regex[P]
    comptime WORDS = 400 if is_defined["COVERAGE"]() else 1000
    comptime FIRST = 3 * WORDS + 1
    var text = String("ab ") * WORDS + "-ab ab!"
    var bytes = text.as_bytes()
    var memo = SbtMemo()
    var loops = SbtLoopMemo()
    var built_at = -1
    for pos in range(len(bytes)):
        var slots = Array[Int, R._num_slots](fill=-1)
        var end = _sbt_run[
            pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
        ](bytes, pos, slots, memo, loops_addr=loops.addr())
        loops.alive()
        var fits = pos in [FIRST, FIRST + 1, FIRST + 3, FIRST + 4]
        assert_equal(end, len(bytes) if fits else -1, String(pos))
        if len(memo) > 0 and built_at < 0:
            built_at = pos
    assert_true(built_at > 0 and built_at < 300)
    var re = R()
    var m = re.search(text)
    assert_equal(m.start, FIRST)
    assert_equal(m.end, len(bytes))


def test_linear_search_stays_off_the_pike_vm() raises:
    # Each failing attempt walks at most the rest of its 40-word sentence.
    # That is linear, and there is no memo here (lookaround), only the Pike
    # VM, which takes twice as long: the attempts' shared allowance has to
    # leave this search alone.
    comptime P = "(?:(\\w+) )+(?!\\.)(?=[A-Z])"
    comptime R = Regex[P]
    var text = (String("ab ") * 40 + ". ") * 100
    var bytes = text.as_bytes()
    var memo = SbtMemo()
    var loops = SbtLoopMemo()
    for pos in range(len(bytes)):
        var slots = Array[Int, R._num_slots](fill=-1)
        var end = _sbt_run[
            pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
        ](bytes, pos, slots, memo, loops_addr=loops.addr())
        loops.alive()
        assert_equal(end, -1)
    # Where every attempt walks to the end of the text, it has to stop. (Not
    # a longer text: at 1000 words the coverage build, which is -O0, runs out
    # of stack in the first attempt.)
    text = String("ab ") * 200
    memo = SbtMemo()
    loops = SbtLoopMemo()
    var stopped = -1
    for k in range(2000):
        var pos = 3 * (k % 200)
        var slots = Array[Int, R._num_slots](fill=-1)
        try:
            _ = _sbt_run[
                pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
            ](text.as_bytes(), pos, slots, memo, loops_addr=loops.addr())
        except:
            stopped = k
            break
        loops.alive()
    assert_true(stopped > 200)


def test_set_confirm_starts_share_the_loop_memo() raises:
    # `confirm_span` tries every start in front of one end, pinned there.
    comptime P = "a+(?!a)b?"
    assert_true(comptime (_SbtSt[P, 1].info.loop_again))
    assert_false(comptime (_SbtSt["a+b", 1].info.loop_again))
    # No reason for `match()` to set up a memo.
    assert_equal(comptime (_SbtSt[P, 1].info.loops_again), 0)
    var text = String("a") * 40 + "b" + String("a") * 25 + "cab"
    var bytes = text.as_bytes()
    var lo = 0
    var hi = 0
    var asking = 200_000
    for end in range(len(bytes) + 1):
        var want = -1
        if end == 40 or end == 41:
            want = 0
        elif end == 66:
            want = 41
        elif end == 68 or end == 69:
            want = 67
        assert_equal(confirm_span[pattern=P](bytes, 0, end), want, String(end))
        # What stands last decides an end without a start: `(?!a)` does
        # not here, `b?` can follow it.
        assert_true(confirm_end_holds[pattern=P](bytes, end, lo, hi, asking))
    assert_equal(hi, 0)
    # A lookaround at the end is asked for a pattern that recurses, too,
    # with the thread's stack range at hand. It was not: every end of
    # "ab ab ab ..." got an attempt from every start, 5 s at 24 KB.
    comptime Q = "(?:(\\w+) )+(?!\\.)(?=[A-Z])"
    assert_true(comptime (confirm_guarded[Q]()))
    var words = String("ab ab Ab")
    for end in range(words.byte_length() + 1):
        assert_equal(
            confirm_end_holds[pattern=Q](words.as_bytes(), end, lo, hi, asking),
            end == 6,
        )
    assert_true(hi > lo and lo > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
