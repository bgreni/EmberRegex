"""Tests for the DFA-bounded capture lane (`Regex._use_dfa_span`).

`(a)|(b)` and `(a)?b|(c)` are on the backtracker, not this lane — they are
kept as the control that unmatched-group slots read the same either way,
and are pinned `assert_false(_use_dfa_span)` so that stays deliberate.

A capture pattern whose NFA is otherwise DFA-representable (no lookaround,
no backreferences) runs its search-family verbs as: leftmost-first DFA scan
for the END, reverse DFA for the START, then the specialized backtracker
anchored at the start and pinned to the end to fill the capture slots
(the Pike VM on that same span when the backtracker gives up). Every slot
must equal the capture-exact Pike VM's, slot for slot: the backtracker's
first success on the exact span is Python's capture assignment because the
span IS the leftmost-first match, and the backtracker explores in priority
order (see `Regex._span_fill_slots`).
"""

from emberregex import Regex
from emberregex.backtrack import _SbtSt
from emberregex.engine import (
    NEAR_BYTES,
    PLAN_ASKS_FIRST,
    _Ask,
    _LFWalk,
    _NearGate,
    _attempts_linear,
    _empty_run_class,
    _lead_loop_class,
    _steps_to_split,
)
from emberregex.nfa import NFA, build_nfa
from emberregex.optimize import extract_first_byte_bitmap
from emberregex.parser import parse
from emberregex.result import MatchResult
from std.collections import Array
from std.memory import Pointer
from std.testing import assert_true, assert_false, assert_equal, TestSuite
from std.time import perf_counter_ns


# --- Engine selection --------------------------------------------------------


def test_span_lane_selection() raises:
    assert_true(Regex["(\\d+)-(\\d+)"]._use_dfa_span)
    assert_true(Regex["(\\w+)@(\\w+)\\.com"]._use_dfa_span)
    assert_true(Regex["(a|ab)(c|bcd)(d*)"]._use_dfa_span)
    assert_true(Regex["<(.*?)>"]._use_dfa_span)
    assert_true(Regex["(?P<user>\\w+)@(?P<host>\\w+)"]._use_dfa_span)
    # Backreferences and lookaround never ride a DFA table (the second
    # backref pattern has the admitted shape — only the BACKREF keeps it
    # off; `can_use_dfa` alone does not say).
    assert_false(Regex["(\\d+)\\1"]._use_dfa_span)
    assert_false(Regex["<([a-z]+)>[^<]*</\\1>"]._use_dfa_span)
    assert_false(Regex["<([a-z]+)>[^<]*</\\1>"]._dfa_shape_ok)
    assert_false(Regex["(?=a)(b)"]._use_dfa_span)
    assert_false(Regex["(a)(?<=a)"]._use_dfa_span)
    # Capture-free patterns keep the capture-free leftmost-first lane.
    assert_false(Regex["\\d+-\\d+"]._use_dfa_span)
    assert_true(Regex["\\d+-\\d+"]._use_lf_dfa)
    assert_false(Regex["(\\d+)-(\\d+)"]._use_lf_dfa)
    # match() (fullmatch with captures) is unchanged: no DFA engine.
    assert_false(Regex["(\\d+)-(\\d+)"]._strategy.use_dfa)
    assert_false(Regex["(\\d+)-(\\d+)"]._use_lazy_dfa)
    # The shape heuristic is the classic lane's: a lone loop with nothing
    # after it, or an anchor-only suffix, stays on the backtracker (one
    # pass there beats three on the lane); an alternation arm admits it.
    assert_true(Regex["(?:(a)|b)+"]._use_dfa_span)
    assert_false(Regex["((a)(b))+"]._use_dfa_span)  # C1's lone-loop rule
    assert_true(Regex["((a)(b))+|q"]._use_dfa_span)
    assert_false(Regex["(?m)^(\\w+)$"]._use_dfa_span)
    assert_true(Regex["(?m)^(\\w+)$|q"]._use_dfa_span)
    assert_false(Regex["\\b(\\w+)\\b"]._use_dfa_span)
    assert_true(Regex["\\b(\\w+)\\b|q"]._use_dfa_span)


# --- Hand-picked capture semantics -------------------------------------------


def _assert_groups[
    n: Int
](got: MatchResult[n], exp: MatchResult[n], label: String) raises:
    assert_equal(got.matched, exp.matched, String(label, " matched"))
    if not exp.matched:
        return
    assert_equal(got.start, exp.start, String(label, " start"))
    assert_equal(got.end, exp.end, String(label, " end"))
    for s in range(n):
        assert_equal(
            got.slots[s], exp.slots[s], String(label, " slot[", s, "]")
        )


def test_priority_order_captures() raises:
    # The priority-order proof case: `(a|ab)(c|bcd)(d*)` on "abcd" is
    # group 1 = "a", group 2 = "bcd", group 3 = "" (the first arm wins
    # and still reaches the end). The assignment "ab", "c", "d" has the
    # SAME span [2, 6) and lower priority — a span-pinned confirm that
    # did not explore in priority order could return it.
    comptime S_re = Regex["(a|ab)(c|bcd)(d*)"]
    assert_true(S_re._use_dfa_span)
    var re = S_re()
    var r = re.search("xxabcdxx")
    assert_true(r.matched)
    assert_equal(r.start, 2)
    assert_equal(r.end, 6)
    assert_equal(r.group_str("xxabcdxx", 1), "a")
    assert_equal(r.group_str("xxabcdxx", 2), "bcd")
    assert_equal(r.group_str("xxabcdxx", 3), "")
    assert_equal(r.slots[4], 6)
    _assert_groups(r, re._pike_search("xxabcdxx"), "abcd")


def test_digits_pair() raises:
    comptime S_re = Regex["(\\d+)-(\\d+)"]
    assert_true(S_re._use_dfa_span)
    var re = S_re()
    var input = "tel 123-4567 and 89-0"
    var r = re.search(input)
    assert_equal(r.group_str(input, 1), "123")
    assert_equal(r.group_str(input, 2), "4567")
    var all = re.finditer(input)
    assert_equal(len(all), 2)
    assert_equal(all[1].group_str(input, 1), "89")
    assert_equal(all[1].group_str(input, 2), "0")
    assert_equal(re.replace(input, "\\2-\\1"), "tel 4567-123 and 0-89")
    var parts = re.findall(input)
    assert_equal(len(parts), 2)
    assert_equal(parts[0], "123")


def test_unmatched_group_is_minus_one() raises:
    comptime S_re = Regex["(a)|(b)"]
    assert_false(S_re._use_dfa_span)
    var re = S_re()
    var r = re.search("zzb")
    assert_true(r.matched)
    assert_equal(r.slots[0], -1)
    assert_equal(r.slots[1], -1)
    assert_equal(r.slots[2], 2)
    assert_equal(r.slots[3], 3)
    var r2 = re.search("zza")
    assert_equal(r2.slots[0], 2)
    assert_equal(r2.slots[2], -1)
    comptime S_opt = Regex["(a)?b|(c)"]
    assert_false(S_opt._use_dfa_span)
    var opt = S_opt()
    var r3 = opt.search("xb")
    assert_true(r3.matched)
    assert_equal(r3.slots[0], -1)
    assert_equal(r3.slots[2], -1)


def test_last_iteration_capture() raises:
    # Python keeps the LAST iteration's capture: `(?:(x)|y)+` on "xyx"
    # has group 1 = the final x.
    var re = Regex["(?:(x)|y)+"]()
    var r = re.search("xyx")
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 3)
    assert_equal(r.slots[0], 2)
    assert_equal(r.slots[1], 3)
    _assert_groups(r, re._pike_search("xyx"), "xyx")
    # ...and "xyy": the x of iteration one survives the y iterations.
    var r2 = re.search("xyy")
    assert_equal(r2.slots[0], 0)
    _assert_groups(r2, re._pike_search("xyy"), "xyy")
    comptime S_nested = Regex["((a)(b))+|q"]
    assert_true(S_nested._use_dfa_span)
    var nested = S_nested()
    var r3 = nested.search("zababab")
    assert_equal(r3.start, 1)
    assert_equal(r3.end, 7)
    assert_equal(r3.slots[0], 5)
    assert_equal(r3.slots[1], 7)
    assert_equal(r3.slots[2], 5)
    assert_equal(r3.slots[4], 6)
    _assert_groups(r3, nested._pike_search("zababab"), "nested")


def test_empty_loop_captures() raises:
    comptime S_re = Regex["(a*)*b"]
    assert_true(S_re._use_dfa_span)
    var re = S_re()
    var r = re.search("xaaab")
    assert_true(r.matched)
    assert_equal(r.start, 1)
    assert_equal(r.end, 5)
    _assert_groups(r, re._pike_search("xaaab"), "(a*)*b")
    # Python's group: the last iteration is the empty one before `b`
    # (`_wrap_nullable_loop`; the one-SPLIT loop reported (1, 4)).
    assert_equal(r.slots[0], 4)
    assert_equal(r.slots[1], 4)
    comptime S_two = Regex["(a*)(a*)"]
    assert_true(S_two._use_dfa_span)
    var two = S_two()
    var r2 = two.search("aaa")
    assert_equal(r2.slots[0], 0)
    assert_equal(r2.slots[1], 3)
    assert_equal(r2.slots[2], 3)
    assert_equal(r2.slots[3], 3)


def test_anchors_see_the_real_neighbours() raises:
    # `$` and `\b` resolve against the real input, not a slice ending at
    # the span — on both the backtracker and the Pike-on-span fallback.
    comptime S_eol = Regex["(?m)^(\\w+)$|q"]
    assert_true(S_eol._use_dfa_span)
    var eol = S_eol()
    var input = "one\ntwo three\nfour"
    var all = eol.finditer(input)
    assert_equal(len(all), 2)
    assert_equal(all[0].group_str(input, 1), "one")
    assert_equal(all[1].group_str(input, 1), "four")
    # findall reports group 1, and "" for the match the `q` arm makes
    # without it (Python) — the capture lane's slot fill and the Pike VM
    # agree on which matches those are.
    var mixed = eol.findall("one\n q")
    assert_equal(len(mixed), 2)
    assert_equal(mixed[0], "one")
    assert_equal(mixed[1], "")
    var mixed_pike = eol._pike_findall("one\n q")
    assert_equal(len(mixed_pike), 2)
    assert_equal(mixed_pike[1], "")
    comptime S_wb = Regex["\\b(\\w+)\\b|q"]
    assert_true(S_wb._use_dfa_span)
    var wb = S_wb()
    var words = wb.findall("ab cd\nef")
    assert_equal(len(words), 3)
    assert_equal(words[2], "ef")
    # A span-pinned confirm must not let `$` hold at the pin: the
    # leftmost-first match of `(a)$|(a)` on "ab" is the second arm.
    comptime S_pin = Regex["(a)$|(a)"]
    assert_true(S_pin._use_dfa_span)
    var pin = S_pin()
    var r = pin.search("ab")
    assert_true(r.matched)
    assert_equal(r.slots[0], -1)
    assert_equal(r.slots[2], 0)
    var pin_wb = Regex["(a)\\b|(a)"]()
    var r2 = pin_wb.search("ab")
    assert_equal(r2.slots[0], -1)
    assert_equal(r2.slots[2], 0)


def test_anchored_first_attempt_paths() raises:
    # The capture lane tries its first candidate anchored on the
    # backtracker before scanning (one pass when it succeeds). Pin the
    # flag, then each outcome of the attempt:
    assert_true(Regex["(\\d+)-(\\d+)"]._lf_anchored_sbt)
    assert_true(Regex["(\\w+)@(\\w+)\\.com"]._lf_anchored_sbt)
    assert_false(Regex["(\\w+)@(\\w+)\\.com"]._lf_anchored_classic)
    var re = Regex["(\\w+)@(\\w+)\\.com"]()
    # Success at the first candidate (the pivot's word start).
    var hit = "ab@cd.com x"
    var r = re.search(hit)
    assert_equal(r.start, 0)
    assert_equal(r.group_str(hit, 2), "cd")
    # -1 at the first candidate (`.org`), the scan + reverse walk +
    # confirm recover the later match with its slots.
    var late = "ab@cd.org x@yz.com"
    var r2 = re.search(late)
    assert_equal(r2.start, 10)
    assert_equal(r2.end, 18)
    assert_equal(r2.group_str(late, 1), "x")
    assert_equal(r2.group_str(late, 2), "yz")
    _assert_groups(r2, re._pike_search(late), "late")
    # -2 (LF_SBT_ATTEMPT_BUDGET spent): `(a|aa)+c|a+b` on 3000 `a`s then
    # `b` — the attempt cannot refute the first arm in 2048 steps, the
    # scan finds the span and the pinned confirm (with its memo) fills
    # group 1 = unset. The flag says the attempt was made.
    var amb = Regex["(a|aa)+c|a+b"]()
    assert_true(Regex["(a|aa)+c|a+b"]._lf_anchored_sbt)
    var input = String("a") * 3000 + "b"
    assert_equal(amb._sbt_match_at(input.as_bytes(), 0), -2)
    var r3 = amb.search(input)
    assert_true(r3.matched)
    assert_equal(r3.end, 3001)
    assert_equal(r3.slots[0], -1)
    _assert_groups(r3, amb._pike_search(input), "ambiguous")
    # No literal prefilter: the first-byte class scan places the
    # candidate (`(a|ab)(c|bcd)(d*)` starts with `a`).
    var fb = Regex["(a|ab)(c|bcd)(d*)"]()
    var text = "zzzz abcd"
    var r4 = fb.search(text)
    assert_equal(r4.start, 5)
    assert_equal(r4.group_str(text, 2), "bcd")
    # Pivot prefilter on a short input (<= LF_SHORT_INPUT bytes): the
    # candidate is `pos` itself when its byte can start a match, the
    # hop otherwise; exactly 16 bytes, a match ending at the end, and a
    # trailing candidate at `input_len` (the probe must not read it).
    var kv = Regex["(\\w+)=(\\w+)"]()
    assert_true(Regex["(\\w+)=(\\w+)"]._lf_pivot[0] >= 0)
    var short = "ab=cd  ef=gh  ij"
    assert_equal(short.byte_length(), 16)
    var all = kv.finditer(short)
    assert_equal(len(all), 2)
    assert_equal(all[1].start, 7)
    assert_equal(all[1].group_str(short, 2), "gh")
    var tail = "x ab=cd ef=ghijk"
    assert_equal(tail.byte_length(), 16)
    assert_equal(kv.replace(tail, "<\\2>"), "x <cd> <ghijk>")
    assert_equal(len(kv.findall("abcdefghijklmnop")), 0)


def _near[
    p: StaticString, first: Bool = False
](input: String, mut pos: Int, mut speculate: Bool) -> Int:
    """The start `_near_match` finds from `pos`, or -1."""
    var re = Regex[p]()
    var slots = Array[Int, Regex[p]._num_slots](fill=-1)
    var loops = Regex[p]._Loops(Regex[p]._lf_loops)
    var at = -1
    return re._near_match[first=first](
        input.as_bytes(), pos, slots, loops, speculate, at
    )[0]


def test_near_match() raises:
    # The verbs try the first NEAR_BYTES positions in place. What it hands
    # back is a match, or the first position it has not ruled out.
    comptime R = "(\\w+)@(\\w+)\\.com"
    comptime Amb = "(a|aa)+c|a+b"
    assert_true(Regex[R]._near_ok)
    assert_true(Regex[Amb]._near_ok)
    var on = True
    var pos = 0
    assert_equal(_near[R]("- ab@cd.com", pos, on), 2)
    # A miss close by, and nothing behind it: no match at all.
    pos = 0
    var miss: String = "- a@b -"
    assert_equal(_near[R](miss, pos, on), -1)
    assert_true(pos > miss.byte_length())
    # Past the bound: the lane goes on from where this stopped.
    pos = 0
    assert_equal(_near[R]("-" * 40 + "ab@cd.com", pos, on), -1)
    assert_equal(pos, NEAR_BYTES)
    # search() has one call to make, but where a literal that every match
    # contains is some way off, the lane starts from that.
    pos = 0
    assert_equal(_near[R, True]("-" * 40 + "ab@cd.com", pos, on), -1)
    assert_true(pos <= 40)
    # search() and is_match() ask whether it is there at all, a list verb has
    # done so before.
    pos = 0
    var words = "no at sign in it " * 5
    assert_equal(_near[R, True](words, pos, on), -1)
    assert_true(pos > words.byte_length())
    pos = 0
    assert_equal(_near[R](words, pos, on), -1)
    assert_true(pos <= NEAR_BYTES)
    # In a short text whose first byte says something the attempt comes
    # first, and the question behind it.
    comptime Rare = "([A-Z]\\w*)@(\\w+)"
    assert_true(Regex[Rare]._near_eager)
    var rare = Regex[Rare]()
    assert_equal(rare.search("Ab@cd").span(), (0, 5))
    assert_equal(rare.search("Ab, Cd@e").span(), (4, 8))
    assert_false(rare.search("Ab, cd").matched)
    assert_false(rare.search("Ab @ cd").matched)
    # The same where it goes over the text once, whatever that begins with,
    # if the byte is there at all.
    assert_true(Regex[R]._near_eager and Regex[R]._short_asks)
    assert_true(Regex[R]._tries_here and not Regex[Amb]._tries_here)
    assert_false(Regex[Rare]._short_asks)
    assert_true(_SbtSt[R, Regex[R]._start].info.free_search)
    assert_false(_SbtSt[Amb, Regex[Amb]._start].info.free_search)
    # Every verb begins at the run that leads to the pivot byte, wherever
    # that is.
    comptime Index = "\\w+\\[\\w+\\]"
    assert_true(Regex[Index]._ask_kind == _Ask.pivot)
    assert_true(Regex[R]._ask_kind == _Ask.literal)
    var index = Regex[Index]()
    for n in [0, 63, 64, 65, 500, PLAN_ASKS_FIRST]:
        var far = "word " * (n // 5) + "x" * (n % 5) + "ab[c] [d] e[f]"
        assert_equal(index.count(far), 2)
        assert_equal(index.search(far).end, n + 5)
        assert_equal(index.count(far.as_bytes()[: n + 2]), 0)
    # An attempt that spends its budget decides nothing, and is the last.
    assert_true(on)
    pos = 0
    assert_equal(_near[Amb]("a" * 60 + "b", pos, on), -1)
    assert_equal(pos, 0)
    assert_false(on)
    # `(?m)^`: from line start to line start, however far they are.
    comptime Line = "(?m)^[^#=\\n]+=.*$"
    assert_true(Regex[Line]._near_ok and Regex[Line]._short_walk)
    # The list verbs do it as well, but not where captures make the lane's
    # attempts the same ones.
    assert_true(Regex[R]._near_list and Regex[Line]._near_list)
    assert_false(Regex["(?m)^(\\w+) (\\w+)"]._near_list)
    # The lane's scan for the literals finds the first match as soon.
    assert_false(Regex["(?:GET|POST|PUT) (\\S+)"]._near_list)
    on = True
    pos = 0
    var ini = String("# a=") + "-" * 60 + "\n\n#ope\nk = v\nx=1"
    assert_equal(_near[Line](ini, pos, on), 71)
    pos = 72
    assert_equal(_near[Line](ini, pos, on), 77)
    pos = 78
    assert_equal(_near[Line](ini, pos, on), -1)
    assert_true(pos > ini.byte_length())
    # A leading `\\b`: at the starts of words only.
    comptime Word = "\\b(?:(\\w{6})|(\\w{5}))\\b"
    assert_true(Regex[Word]._near_ok and Regex[Word]._use_word_start)
    pos = 0
    assert_equal(_near[Word]("a apple", pos, on), 2)
    # Without such a literal search() hops to a candidate far away.
    pos = 0
    assert_equal(_near[Word, True]("-" * 40 + "apple", pos, on), 40)
    var six = Regex[Word]()
    assert_equal(len(six.spans("sherlock holmes, " * 9 + "watson")), 10)
    # An attempt that fails outside the leading loop says nothing about the
    # run behind it.
    comptime Opt = "([A-Z]*)(cb)"
    pos = 0
    assert_equal(_near[Opt]("cZcb", pos, on), 1)
    pos = 0
    assert_equal(_near[Opt, True]("cZcb", pos, on), 1)
    # Behind the last byte an attempt that fails has no run to step over: a
    # look for one reads past the input, which `-D ASSERT=all` refuses.
    comptime Null = "(a*)(b*)\\b{start}"
    assert_true(Regex[Null]._near_ok and Regex[Null]._lead_loop[0])
    for text in ["", "ab "]:
        comptime for first in [False, True]:
            pos = text.byte_length()
            assert_equal(_near[Null, first](text, pos, on), -1)
            assert_true(pos > text.byte_length())
    # Where matches lie apart, each miss doubles the matches sat out.
    var gate = _NearGate()
    var asked = 0
    for _ in range(100):
        if gate.asked():
            asked += 1
            gate.answer(False)
    assert_equal(asked, 6)  # 0, 2, 6, 14, 30, 62


def test_no_match_has_no_span() raises:
    # Start and end are -1, also when the attempt at the end of the input is
    # the one that failed past the pattern's first alternative.
    var re = Regex["(a|ab)*?\\b"]()
    assert_true(re._near_ok)
    for text in ["", "-"]:
        var none = re.search(text)
        assert_false(none.matched)
        assert_equal(none.start, -1)
        assert_equal(none.end, -1)


def _nfa(pattern: String) raises -> NFA:
    var ast = parse(pattern)
    var flags = ast.flags
    return build_nfa(ast^, flags)


def _linear(pattern: String) raises -> Bool:
    var nfa = _nfa(pattern)
    return _attempts_linear(
        nfa, _lead_loop_class(nfa), extract_first_byte_bitmap(nfa)
    )


def test_empty_matches_come_in_runs() raises:
    """Patterns whose empty match at one byte of a run says the same of the
    rest of it, and those where a later byte can do better, or worse."""
    for p in [
        "(?:([a-z]+)=(\\d+);)*",
        "(?:a*b)?",
        "(?:[a-z]+=){0,3}",
        "a*b|c?",
        "a*b|c*?d??",
    ]:
        assert_true(_empty_run_class(_nfa(p), False)[0], p)
    for p in [
        "(?:[a-z]\\w*=)?",  # `1a=`: fails at the 1
        "(?:a+b)*?",
        "a*b|a?",  # takes the `a`
        "a*b|\\b",
        "a*b|(c?)",  # has a slot to fill
        "a*b|cd",
        "(?:ab)*",
        "(?:a+b|c)*",
        "(?:a*b)?c?a?",
        "(?:(a+)b\\1)?",
        "(?:a*?(?:ab)?)?",  # empty, but takes the last `a` with the `b`
        "a*",  # its body does not fail
    ]:
        assert_false(_empty_run_class(_nfa(p), False)[0], p)
    assert_true(_empty_run_class(_nfa("(?:[^,]*,)?"), False)[0])
    # A match is empty between characters only.
    assert_false(_empty_run_class(_nfa("(?:[^,]*,)?"), True)[0])


def test_failed_attempts_cost_their_run_once() raises:
    # `(\\w+)=(\\d+);` on a long word that is no match re-tried the word at
    # each of its letters. What a failed attempt rules out, by shape:
    # (has a leading loop, the first byte has the loop's class).
    def lead(pattern: String) raises -> Tuple[Bool, Bool]:
        var l = _lead_loop_class(_nfa(pattern))
        return (l[0], l[2])

    assert_equal(lead("(\\w+)=(\\d+)"), (True, True))
    assert_equal(lead("(\\w*?)=x"), (True, True))
    assert_equal(lead("(\\w{3,})=x"), (True, True))
    assert_equal(lead("([a-z]\\w*)=x"), (True, False))
    assert_equal(lead("<(.*?)>"), (True, False))
    # A newline is no first byte of `.`, but in the loop's class: an attempt
    # that failed at one says nothing about the run behind it.
    assert_equal(lead("(.[\\s\\S]*)=x"), (True, True))
    var dot = Regex["(.[\\s\\S]*)x"]()
    assert_equal(dot.search("\nabx").span(), (1, 4))
    # The second byte is narrower than the loop too: a later start can
    # pass where this one failed (`aa1=`).
    assert_equal(lead("([a-z][0-9]\\w*)=x"), (False, False))
    assert_equal(lead("(\\w{1,3})=x"), (False, False))
    assert_equal(lead("([^a]\\w*)=x"), (False, False))
    assert_equal(lead("\\b(\\w+)=x"), (False, False))
    # A backreference makes the attempt depend on where it started
    # (`ab=b;` holds from the `b` alone), and a chain before the loop is
    # followed for 32 states, the loop among them.
    assert_equal(lead("(\\w+)=\\1;"), (False, False))
    assert_equal(lead("\\w{31,}=x"), (True, True))
    assert_equal(lead("\\w{32,}=x"), (False, False))
    # Whether the attempts of one call add up to linear time.
    for p in [
        "(\\w+)=(\\d+);",
        "(\\w+)\\s+(\\w+)",
        '"([^"]*)": (\\d+)',
        "<(.*?)>",
        "(\\d{4})-(\\d{2})",
        "(?m)^(\\w+) (\\w+)",  # one attempt per line
        "(?:a|b|c|d|e|f|g)-(\\d+)",  # six ways to branch, no more
        "(x+)(?:yx|!)",
        "-{251}(\\d+)",  # 256 states, no more
    ]:
        assert_true(_linear(p), p)
    for p in [
        "(\\w+)=(.*);",  # every attempt walks the rest of the line
        "(\\w*)a(b|c)",  # one attempt gives the run back byte by byte
        "b-(\\w+)=",  # a candidate can lie inside the run
        "(\\s*)(\\d+)x",  # ...as any digit can start this one
        "(?m)^(\\s+)(\\w+)",  # a run of \\s can hold line starts
        "(?:a|b|c|d|e|f|g|h)-(\\d+)",
        "(x+)(?:xy|!)",  # the way on can take the loop's bytes back
        "-{252}(\\d+)",
    ]:
        assert_false(_linear(p), p)
    # Steps that cannot have entered a loop yet.
    assert_equal(_steps_to_split(_nfa("<(\\w+)[^>]*>")), 3)
    assert_equal(_steps_to_split(_nfa("<\\w{3,}>")), 2)
    assert_equal(_steps_to_split(_nfa("<()\\w+>")), 5)
    assert_equal(_steps_to_split(_nfa("ab" * 20)), 32)
    # The candidate after a failed attempt: past the word, scalar and
    # vector arm, and one byte on from a byte outside the class.
    var kv = Regex["(\\w+)=(\\w+)"]()
    var text = String("k") * 9 + "=; " + "k" * 90 + "=;x=y"
    assert_equal(kv._lf_retry_candidate(text.as_bytes(), 0), 12)
    assert_equal(kv._lf_retry_candidate(text.as_bytes(), 12), 104)
    assert_equal(kv._bt_fail_next(text.as_bytes(), 9), 10)
    # Past a narrower first byte only when the attempt got by it.
    comptime Id = Regex["([a-z]\\w*)=(\\d+)"]
    assert_true(Id._use_dfa_span and Id._lead_loop[0])
    var id = Id()
    assert_equal(id._bt_fail_next("1ab=x".as_bytes(), 0), 1)
    assert_equal(id._bt_fail_next("1ab=x".as_bytes(), 1), 3)
    _assert_pike_agreement["([a-z]\\w*)=(\\d+)"]("1a=2 9_b1= 77c=;zz=1", "id")


def _spans_by_attempt[p: StaticString](input: String) raises -> Bool:
    """Runs one `fill=False` walk over `input` (what spans() does), checks
    every span against finditer's, and says whether the backtracker's
    attempt found them all: only it writes a slot in such a walk."""
    var re = Regex[p]()
    var want = re.finditer(input)
    var pike = Regex[p]._Pike()
    var walk = _LFWalk(Pointer(to=pike))
    var pos = 0
    var by_attempt = True
    for i in range(len(want)):
        var slots = Array[Int, Regex[p]._num_slots](fill=-1)
        var rng = re._lf_next_match(
            input.as_bytes(), pos, walk, slots, fill=False
        )
        assert_equal(rng[0], want[i].start, String(p, " start ", i))
        assert_equal(rng[1], want[i].end, String(p, " end ", i))
        by_attempt = by_attempt and slots[0] >= 0
        pos = rng[1]
    return by_attempt


def test_slot_free_verbs_take_the_attempt() raises:
    # spans / split / literal replace want no slots: they make the
    # anchored attempt where a failed one is cheap (`_attempts_linear`)...
    assert_true(_spans_by_attempt["(\\d+)-(\\d+)"]("12-34 5-x 1- 5-6"))
    # ...at line starts only for `(?m)^`, and then at all of them...
    comptime L = Regex["(?m)^(\\w+) (\\w+)"]
    assert_true(L._line_attempts)
    var lines = "a b c\nd\n\n" + String("e-f g\n") * 40 + "h i"
    assert_equal(
        L()._lf_candidate(lines.as_bytes(), len(lines.as_bytes()), 3), 6
    )
    # ...past those whose byte cannot start a match: a few one by one, then
    # to the next byte that can, wherever it stands in its line,
    for s in ["-", "-\n", "-\n-a", "-\n--\n"]:
        assert_equal(L()._lf_candidate(s.as_bytes(), len(s.as_bytes()), 0), -1)
    var dash = String("-\n") * 6
    for tail in [("a b", 12), ("-a\nb c", 15), ("-a", -1), ("", -1)]:
        var s = dash + tail[0]
        assert_equal(
            L()._lf_candidate(s.as_bytes(), len(s.as_bytes()), 0), tail[1]
        )
    assert_true(_spans_by_attempt["(?m)^(\\w+) (\\w+)"](lines))
    _assert_pike_agreement["(?m)^(\\w+) (\\w+)"](lines, "lines")
    # ...take the two table walks where it is not, whatever finditer does,
    assert_false(_spans_by_attempt["(a|aa)+c|a+b"]("aac aab"))
    # ...and give up on a call whose failures used the allowance.
    assert_false(
        _spans_by_attempt["(\\d+)-(\\d+)"](String("1-x ") * 40 + "1-2")
    )


def test_reverse_inner_start_is_the_attempt_candidate() raises:
    # With a required inner literal the capture lane has the prefix's
    # leftmost start from the reverse walk; the attempt runs there
    # directly. A hit; a start the `\\b` after the literal refuses, which
    # resumes at the next occurrence; an occurrence with no start at all;
    # an occurrence whose reverse walk is still alive at the one before
    # it (`.comx.com`), which hands the call to the ordinary candidates.
    comptime R = Regex["(\\w+)@(\\w+)\\.com\\b"]
    assert_true(R._ri_attempt)
    assert_true(Regex["(\\w+)@(\\w+)\\.com"]._ri_attempt)
    assert_true(
        _spans_by_attempt["(\\w+)@(\\w+)\\.com\\b"](
            ".com a@b.comx @.com c@d.com e@f.comy zz@y.com"
        )
    )
    # Starts the literal gives that keep failing use up the allowance too.
    assert_false(
        _spans_by_attempt["(\\w+)@(\\w+)\\.com\\b"](
            String("a@b.comx ") * 40 + "zz@y.com"
        )
    )
    _assert_pike_agreement["(\\w+)@(\\w+)\\.com\\b"](
        ".com a@b.comx @.com c@d.com e@f.comy zz@y.com.com", "inner start"
    )
    _assert_pike_agreement["(\\w+)@(\\w+)\\.com\\b"](
        "a@b.comx.com q@r.com", "alive at the floor"
    )
    # is_match() counts such failures as well, and leaves the start where
    # it stops counting to the scan.
    var re = R()
    for n in range(13, 20):
        var dense = String("a@b.comx ") * n
        assert_false(re.is_match(dense))
        assert_true(re.is_match(dense + "zz@y.com"))
    # Not where an attempt may walk its runs again.
    assert_false(Regex["(\\S+)://(\\S+)!"]._ri_attempt)


def test_lazy_group() raises:
    # (Without the {1} the class-run lane takes it.)
    comptime S_re = Regex["<(.*?)>{1}"]
    assert_true(S_re._use_dfa_span)
    assert_false(S_re._use_runs)
    var re = S_re()
    var input = "x<a><bb> <c\n<dd>"
    var all = re.findall(input)
    assert_equal(len(all), 3)
    assert_equal(all[0], "a")
    assert_equal(all[1], "bb")
    assert_equal(all[2], "dd")
    # The lane's anchored backtracker attempt at the first `<` walks the
    # lazy `.*?` up to the newline it cannot cross and gives up there; the
    # scan then finds the match on the next line.
    var nl = String("<a\nb<c>")
    var m = re.search(nl)
    assert_true(m.matched)
    assert_equal(m.start, 4)
    assert_equal(m.end, 7)
    assert_equal(m.group_str(nl, 1), "c")


def test_pike_on_span_fallback() raises:
    # `(a|aa)+b` on 4000 `a`s then `b`: the DFA span is the whole input,
    # and the backtracker's confirm runs out of SBT_STACK_BUDGET on it,
    # so the slots come from the Pike VM run on exactly that span
    # (whole-input Pike would give the same answer; this pins that the
    # lane still answers, with Python's last-iteration capture).
    #
    # WHICH bound trips is build-flag dependent — a frame is ~12x bigger
    # under `-D ASSERT=all` than in a release build, so a release build
    # may get all the way through on work budget instead. The assertion
    # below is deliberately on the ANSWER, not on the lane.
    var re = Regex["(a|aa)+b"]()
    assert_true(Regex["(a|aa)+b"]._use_dfa_span)
    var input = String("a") * 4000 + "b"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 4001)
    _assert_groups(r, re._pike_search(input), "deep confirm")
    # Two spans in one walk: the second is confirmed after the first
    # give-up, so it takes the latched path (`pike[].sbt_ok` off, the
    # Pike VM built once for the walk).
    var all = re.finditer(input + "x" + input)
    assert_equal(len(all), 2)
    assert_equal(all[1].start, 4002)
    assert_equal(all[1].slots[0], 4002 + 3999)


def test_miss_is_dfa_fast() raises:
    # 100 KB with `@` in every token but no `.com`: the backtracker lane
    # re-runs `(\w+)@(\w+)\.com` from every word byte, the span lane is
    # one DFA scan that reports no end. `_search_impl` is the
    # backtracker lane's entry point past the required-byte prescan.
    comptime S = Regex["(\\w+)@(\\w+)\\.com"]
    assert_true(S._use_dfa_span)
    var re = S()
    var input = String("user@example.org ") * (100 * 1024 // 17)
    assert_false(re.search(input).matched)
    var t_span = 1 << 62
    var t_sbt = 1 << 62
    for _ in range(5):
        var t0 = perf_counter_ns()
        var a = re.search(input)
        var t1 = perf_counter_ns()
        var b = re._search_impl(input.as_bytes(), 0, -1)
        var t2 = perf_counter_ns()
        assert_false(a.matched or b.matched)
        t_span = min(t_span, t1 - t0)
        t_sbt = min(t_sbt, t2 - t1)
    assert_true(
        5 * t_span <= t_sbt,
        String("span ", t_span, " ns vs backtracker ", t_sbt, " ns"),
    )


# --- Differential vs the Pike VM reference ---------------------------------


def _lcg_text(seed: Int, n: Int, alphabet: List[String]) -> String:
    """LCG-driven pseudo-random text of exactly `n` bytes, symbols off
    the HIGH bits; multi-byte symbols keep the text valid UTF-8 (the
    first symbol must be a single byte: it pads the tail)."""
    var out = List[Byte]()
    var x = seed
    while len(out) < n:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        var i = (x >> 16) % len(alphabet)
        if len(out) + alphabet[i].byte_length() > n:
            i = 0
        for b in alphabet[i].as_bytes():
            out.append(b)
    return String(unsafe_from_utf8=Span(out))


def _assert_pike_agreement[
    p: StaticString
](input: String, label: String) raises:
    var re = Regex[p]()
    _assert_groups(re.search(input), re._pike_search(input), label + " search")

    var got_f = re.finditer(input)
    var exp_f = re._pike_finditer(input)
    assert_equal(len(got_f), len(exp_f), String(label, " finditer len"))
    var any_empty = False
    for i in range(len(got_f)):
        _assert_groups(got_f[i], exp_f[i], String(label, " finditer[", i, "]"))
        if exp_f[i].end == exp_f[i].start:
            any_empty = True

    # The same lane without slots.
    var got_s = re.spans(input)
    assert_equal(len(got_s), len(exp_f), String(label, " spans len"))
    for i in range(len(got_s)):
        assert_equal(got_s[i][0], exp_f[i].start, String(label, " spans ", i))
        assert_equal(got_s[i][1], exp_f[i].end, String(label, " spans ", i))

    var got_a = re.findall(input)
    var exp_a = re._pike_findall(input)
    assert_equal(len(got_a), len(exp_a), String(label, " findall len"))
    for i in range(len(got_a)):
        assert_equal(got_a[i], exp_a[i], String(label, " findall[", i, "]"))

    # An empty match inside a multi-byte character makes replace/split
    # slice mid-character — the same bytes on every lane, but not a
    # String under -D ASSERT=all.
    if any_empty:
        return

    assert_equal(
        re.replace(input, "<\\1|\\2>"),
        re._pike_replace(input, "<\\1|\\2>"),
        String(label, " replace"),
    )
    assert_equal(
        re.replace(input, "-"), re._pike_replace(input, "-"), label + " lit"
    )

    var got_p = re.split(input)
    var exp_p = re._pike_split(input)
    assert_equal(len(got_p), len(exp_p), String(label, " split len"))
    for i in range(len(got_p)):
        assert_equal(got_p[i], exp_p[i], String(label, " split[", i, "]"))


def _differential[
    p: StaticString
](alphabet: List[String], label: String) raises:
    """3 seeds x 11 lengths = 33 inputs against one pattern."""
    for seed in [1, 7, 4242]:
        for n in [15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000]:
            var data = _lcg_text(seed, n, alphabet)
            _assert_pike_agreement[p](
                data, String(label, " seed=", seed, " n=", n)
            )


# Newline and bytes >= 0x80 (2- and 3-byte UTF-8) in every alphabet so the
# scans cross high bytes in every SIMD chunk; multi-character symbols make
# full matches frequent in random text.
def _alpha_digits() -> List[String]:
    return ["1", "2", "3", "-", "45", "-6", "x", " ", "\n", "é", "€"]


def _alpha_email() -> List[String]:
    return [
        "a",
        "b",
        "@",
        ".com",
        "a@b.com",
        "ab@cd.co",
        ".",
        " ",
        "\n",
        "é",
        "€",
    ]


def _alpha_abcd() -> List[String]:
    return ["a", "b", "c", "d", "ab", "bcd", "abcd", " ", "\n", "é", "€"]


def _alpha_ab() -> List[String]:
    return ["a", "b", "ab", "x", " ", "\n", "é", "€"]


def _alpha_xy() -> List[String]:
    return ["x", "y", "xy", " ", "\n", "é", "€"]


def _alpha_words() -> List[String]:
    return ["a", "b", "ab", "q", " ", "\n", ".", "é", "€"]


def _alpha_tags() -> List[String]:
    return ["<", ">", "a", "<a>", "<>", " ", "\n", "é", "€"]


def test_differential_digit_pairs() raises:
    _differential["(\\d+)-(\\d+)"](_alpha_digits(), "(\\d+)-(\\d+)")
    _differential["(\\d{1,2})-(\\d)"](_alpha_digits(), "(\\d{1,2})-(\\d)")


def test_differential_email() raises:
    _differential["(\\w+)@(\\w+)\\.com"](_alpha_email(), "email")
    _differential["(?P<user>\\w+)@(?P<host>\\w+)"](_alpha_email(), "named")


def test_differential_priority() raises:
    _differential["(a|ab)(c|bcd)(d*)"](_alpha_abcd(), "(a|ab)(c|bcd)(d*)")
    _differential["(a)|(b)"](_alpha_ab(), "(a)|(b)")
    _differential["(a)?b|(c)"](_alpha_abcd(), "(a)?b|(c)")


def test_differential_two_empty_loops() raises:
    _differential["(a*)(a*)"](_alpha_ab(), "(a*)(a*)")


def test_differential_empty_outer_loop() raises:
    _differential["(a*)*b"](_alpha_ab(), "(a*)*b")


def test_differential_nested_groups_loop() raises:
    _differential["((a)(b))+"](_alpha_ab(), "((a)(b))+")
    _differential["((a)(b))+|q"](_alpha_ab(), "((a)(b))+|q")


def test_differential_last_iteration() raises:
    _differential["(?:(x)|y)+"](_alpha_xy(), "(?:(x)|y)+")


def test_differential_ambiguous_plus() raises:
    _differential["(a|aa)+b"](_alpha_ab(), "(a|aa)+b")


def test_differential_anchors() raises:
    _differential["(?m)^(\\w+)$"](_alpha_words(), "(?m)^(\\w+)$")
    _differential["(?m)^(\\w+)$|q"](_alpha_words(), "(?m)^(\\w+)$|q")
    _differential["\\b(\\w+)\\b"](_alpha_words(), "\\b(\\w+)\\b")
    _differential["\\b(\\w+)\\b|q"](_alpha_words(), "\\b(\\w+)\\b|q")
    _differential["^(a|ab)(b*)"](_alpha_ab(), "^(a|ab)(b*)")
    _differential["(a|ab)(b*)$"](_alpha_ab(), "(a|ab)(b*)$")
    _differential["(a)$|(a)"](_alpha_ab(), "(a)$|(a)")
    _differential["(a)\\b|(a)"](_alpha_ab(), "(a)\\b|(a)")


def test_differential_lazy() raises:
    _differential["<(.*?)>{1}"](_alpha_tags(), "<(.*?)>")
    _differential["<([^>]*?)>{1}"](_alpha_tags(), "<([^>]*?)>")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
