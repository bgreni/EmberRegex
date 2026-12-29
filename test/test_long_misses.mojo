"""Long texts that lack what every match contains, or whose candidates fail.

An attempt at a match may walk a long run, or spend its whole budget on one,
before it misses a byte that is nowhere in the text. So the search verbs ask
for that byte first, close by or in all of the text, and leave attempts that
keep failing to the start plan.
Every engine gives the right answer here whatever it asks first: what these
tests hold down is the work, against one scan for a byte over the same text.
"""
from std.testing import assert_equal, assert_false, assert_true, TestSuite
from std.time import perf_counter_ns
from emberregex import Regex
from emberregex.engine import ASK_FAR, _Ask
from emberregex.gap import GapAt
from emberregex.simd_scan import simd_find_byte
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_dfa import PIVOT_SPAN, pivot_first_run

comptime SIZE = 128 * 1024
# In scans for one byte. The verbs take 1 to 3, and took 25 at the least
# where they did not ask.
comptime MOST = 14


def _asks_first[pattern: String](unit: String) raises:
    """search(), is_match() and count() on SIZE bytes of `unit`, without a
    match."""
    comptime if not HAS_FAST_BYTE_SHUFFLE:
        return  # No pattern has a start plan there.
    var re = Regex[pattern]()
    var text = unit * (SIZE // unit.byte_length())
    var input = text.as_bytes()
    var best = [1 << 62, 1 << 62, 1 << 62, 1 << 62]
    for _ in range(9):
        var t0 = perf_counter_ns()
        assert_equal(simd_find_byte(input, 0, 0), -1)
        var t1 = perf_counter_ns()
        assert_false(re.search(input).matched)
        var t2 = perf_counter_ns()
        assert_false(re.is_match(input))
        var t3 = perf_counter_ns()
        assert_equal(re.count(input), 0)
        var t4 = perf_counter_ns()
        best[0] = min(best[0], Int(t1 - t0))
        best[1] = min(best[1], Int(t2 - t1))
        best[2] = min(best[2], Int(t3 - t2))
        best[3] = min(best[3], Int(t4 - t3))
    for k in range(1, 4):
        assert_true(
            best[k] < MOST * best[0],
            String(
                pattern,
                [" ", " search ", " is_match ", " count "][k],
                best[k],
                " ns, one scan ",
                best[0],
                " ns",
            ),
        )


def test_required_byte_before_the_first_attempt() raises:
    # The backtracker behind a start plan: the attempt at the first position
    # spends its budget on the run (4 ms).
    comptime Loop = Regex["(?:\\w|-)+ (?!q)\\d#"]
    assert_equal(Loop._use_plan, HAS_FAST_BYTE_SHUFFLE)
    assert_false(Loop._use_lf_lane)
    _asks_first["(?:\\w|-)+ (?!q)\\d#"]("ab")
    # The attempt that search() makes before it enters the table lane.
    comptime Line = Regex["(?m)^(\\d+),(\\w+)"]
    assert_true(Line._near_ok)
    assert_equal(Line._use_plan, HAS_FAST_BYTE_SHUFFLE)
    _asks_first["(?m)^(\\d+),(\\w+)"]("1")


def test_line_starts_are_left_to_the_plan() raises:
    # Every line start fails at once; the plan hops from comma to comma.
    _asks_first["(?m)^(\\d+),(\\w+)"]("some words, and more of them\n")


def test_a_plan_of_lines_gives_way_where_every_line_has_its_byte() raises:
    # The comma of each line is behind the start of its own line and in front
    # of the next one's: the plan passes line after line and names none, for
    # more than the lane pays, which goes from line to line itself.
    comptime R = Regex["(?m)^(\\d+),(\\w+)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap)
        assert_false(R._plan_walks_on)
        var re = R()
        for unit in [
            "item 12,and more\n",
            "a log line (a,b),200,30 ms\n",
        ]:
            var text = unit * 400
            var gap = GapAt(True)
            gap.begin()
            var p = re._plan_candidate(text.as_bytes(), 0, gap, 32)
            assert_true(gap.credit < 0)
            assert_true(0 < p < 40 * unit.byte_length(), String(p))
            assert_equal(p % unit.byte_length(), 0)
        # A skipped byte earns what the lane pays for one: next to nothing
        # where an attempt fails at once on long lines, a table step where it
        # walks the line. Near the end nobody measures.
        for k in [0, 1, 7]:
            var pad = "x" * k + "\n"
            var far = re._line_rate(
                (pad + ("a" * 199 + "\n") * 9).as_bytes(), k + 1
            )
            assert_equal(far, 3)
            var all = re._line_rate(
                (pad + ("1" * 31 + "\n") * 9).as_bytes(), k + 1
            )
            assert_equal(all, 0)
            var few = re._line_rate(
                (pad + ("a" * 199 + "\n") * 6).as_bytes(), k + 1
            )
            assert_equal(few, R._plan_hop_shift)
        # An attempt that its budget ends has walked that far.
        var long = re._line_rate(("\n" + ("1" * 2000 + "\n") * 9).as_bytes(), 1)
        assert_equal(long, 3)


def test_is_match_asks_for_the_second_part() raises:
    # Every `foo` keeps the walk alive to the end, for a `bar` that is not
    # there. The required byte is its `b`, with an `a` behind it, which is.
    comptime Tail = Regex["(?s)foo.*bar"]
    assert_equal(Tail._part.valid, HAS_FAST_BYTE_SHUFFLE)
    assert_equal(Tail._asks_part, HAS_FAST_BYTE_SHUFFLE)
    _asks_first["(?s)foo.*bar"]("foo ba ")
    # In a text too short for the plan the verb asks for all of it.
    var tail = Tail()
    var some = String("foo ba ") * 57
    assert_true(tail._required_byte_absent(some.as_bytes(), 0))
    assert_false(tail._required_byte_absent((some + "bar").as_bytes(), 0))


def test_one_question() raises:
    # Where a search begins, and where the thing is that every match has: the
    # rarer of a prefix and what is behind it goes first, and one scan is all
    # that a text without a match pays.
    comptime R = Regex["https?://[^\\s/]+"]
    comptime assert R._ask_kind == _Ask.byte
    var re = R()
    var text = String("at 12:30 http ") * 200
    assert_equal(re._ask(text.as_bytes(), 0)[0], -1)
    assert_equal(re.count(text), 0)
    assert_equal(re._ask((text + "http://a.b/").as_bytes(), 5)[1], 2804)
    assert_equal(re.search(text + "http://a.b/").span(), (2800, 2810))
    comptime Tail = Regex["(?s)zip.*bar"]
    comptime assert Tail._ask_kind == _Ask.prefix
    var tail = Tail()
    var some = "bar " + String("zip ba ") * 9
    assert_equal(tail._ask(some.as_bytes(), 0)[0], -1)
    assert_equal(tail._ask((some + "bar").as_bytes(), 0)[0], 4)
    # In front of a plan only the next bytes of a long text are looked at.
    var long = some + String("zip ba ") * 1200
    var q = tail._ask(long.as_bytes(), 0)
    assert_equal(q[0], 4 if Tail._use_plan else -1)
    assert_equal(q[1], ASK_FAR if Tail._use_plan else -1)
    assert_equal(tail.count(long), 0)


def test_a_part_of_the_literal_moves_no_start() raises:
    # `xy` is found before `zxy` would be: the match begins 9 bytes and that
    # one in front of it.
    comptime R = Regex["(?:abc){2,3}?z(?:xy)+(?=(?:xz)*(?!\\d))"]
    comptime assert R._must_back == 9
    var re = R()
    assert_equal(re.search(" abcabcabczxy").span(), (1, 13))
    assert_equal(re.count("abcabczxy abcabcabczxyxz"), 2)


def test_the_question_of_a_text_full_of_the_plans_byte() raises:
    # The next bytes have digits, which the plan looks for first, and no `]`:
    # that is asked for to the end. Without a digit there the plan goes on.
    comptime R = Regex["\\d+P\\w+\\]"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime assert R._use_fp and R._ask_kind == _Ask.byte
        var re = R()
        var digits = String("12 ab ") * 2000
        assert_equal(re._ask(digits.as_bytes(), 0)[0], -1)
        assert_equal(re._ask((digits + "7P_]").as_bytes(), 0)[1], 12003)
        assert_equal(re.search(digits + "7P_]").span(), (12000, 12004))
        for begin in ["", "ab " * 400]:
            var none = begin + "ab " * 3000 + "12"
            assert_equal(re._ask(none.as_bytes(), 0)[1], ASK_FAR)
            assert_equal(re.count(none), 0)


def test_the_part_is_not_the_literal_again() raises:
    # The search lane has looked for all of `://` when it would ask.
    comptime Url = Regex["[a-z]+://\\w+"]
    assert_equal(Url._part.valid, HAS_FAST_BYTE_SHUFFLE)
    assert_true(Url._use_rev_literal)
    assert_false(Url._asks_part)


def test_the_question_of_an_anchored_pattern() raises:
    # `^` has one attempt, which says no at the first byte or in the first
    # line: a question that reads the whole text would cost what that never
    # does.
    comptime assert Regex["^\\s*import:\\s*"]._ask_kind == _Ask.nothing
    comptime R = Regex["^\\w+ .*level=(\\w)"]
    comptime assert R._ask_kind == _Ask.literal
    var re = R()
    var text = "a line\n" * 2000
    assert_equal(re._ask(text.as_bytes(), 0)[0], 0)
    assert_equal(re._ask(text.as_bytes(), 0)[1], ASK_FAR)
    assert_equal(re._ask(text.as_bytes()[:900], 0)[0], -1)
    assert_equal(re._ask((" " + text + "level=1").as_bytes(), 0)[0], -1)
    assert_equal(re.search("a" + " " * 2000 + "level=1").end, 2008)
    # And `(?m)^` goes from line to line, although the `#` is far away, where
    # the lane would step its table over all of a long line.
    comptime Note = Regex["(?m)^\\s*#.*$"]
    comptime assert Note._near_ahead == ASK_FAR
    var note = Note()
    var long = "x y " * 5000 + "\n  # z"
    assert_equal(note.search(long).span(), (20001, 20006))
    # So do the list verbs, where the token lane leaves off.
    comptime assert not HAS_FAST_BYTE_SHUFFLE or Note._TOK.ok
    comptime assert Note._near_walks
    assert_equal(note.count(long + "\n" + long), 2)


def test_plan_gives_way_to_a_scan_that_hops() raises:
    # Without its plan this pattern goes from `=` to `=`, so the bytes that
    # the plan skips earn it less than where a table steps through them: it
    # gives up on a text with a candidate every 72 bytes, which a plan in
    # front of a table is for.
    comptime R = Regex["[a-z]+=\\d+"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap)
        assert_true(R._lf_pivot_direct)
        var re = R()
        var text = (
            String(
                "2024-01-02 12:00:01 ERROR db timeout, table=users id=7 host"
                " web-1 of 12\n"
            )
            * 800
        )
        var input = text.as_bytes()
        var gap = GapAt(True)
        gap.begin()
        var p = 0
        var asked = 0
        while gap.credit >= 0:
            p = re._plan_candidate(input, p, gap, 32) + 1
            assert_true(p > 0)
            asked += 1
        assert_true(asked < 100, String(asked))
        # On 2 to 8 KB the verb asks for the byte, and if it is there the plan
        # still goes before the lane (`\\d+\\.\\d+` over prose, full of dots,
        # takes 5 times as long without).
        assert_false(re._plan_first(input[:2000], 0))
        for n in [2048, 8191, 8192]:
            assert_true(re._plan_first(input[:n], 0))
        # It goes on to the run in front of the byte, however many have none,
        # not to the byte alone, and begins there.
        for k in range(1, 12):
            var last = String(" 12" * 1000 + "=" * k + " ab=12")
            assert_equal(re._ask(last.as_bytes(), 0)[0], 3001 + k)
        for n in [2048, 8191, 8192]:
            var none = " 12" * 2731
            assert_equal(
                re._ask(none.as_bytes()[:n], 0)[0], -1 if n < 8192 else 0
            )
            # search() begins with that question too, and makes the attempt.
            assert_false(re.search(none.as_bytes()[:n]).matched)
            for hit in ["ab=12", "ab=x cd=12"]:
                var m = re.search(
                    (none[byte = : n - 11] + " " + hit).as_bytes()
                )
                assert_equal(m.end, n - 10 + hit.byte_length())


def test_a_verb_leaves_the_pivot_after_a_few() raises:
    # Runs that lead to the byte and not on from it: PIVOT_HOPS of them, then
    # the verb begins behind the last one.
    comptime R = Regex["[a-z]+=(?:ab|ac)\\d"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime assert R._ask_kind == _Ask.pivot
        var re = R()
        for k in range(6, 11):
            var text = String("ab=xy " * k + "abcd=ab2 " + "zz " * 800)
            var begin = re._ask(text.as_bytes(), 0)[0]
            assert_equal(begin, 6 * k if k < 8 else 45)
            assert_equal(re.search(text).start, 6 * k)
            assert_equal(re.count(text), 1)


def test_pivots_a_span_apart() raises:
    # Behind two close pivots without a run the next ones are looked for with
    # the run in front of them, PIVOT_SPAN bytes at a time.
    comptime R = Regex["[a-z]+=\\d+"]
    for gap in range(PIVOT_SPAN - 6, PIVOT_SPAN + 4):
        for more in ["", " =", " =" + " " * 600 + "="]:
            var text = String("==") + " " * gap + "abc=1" + more
            var got = pivot_first_run[d=R._edfa](text.as_bytes(), 0)
            assert_equal(got[0], gap + 2)
            assert_equal(got[1], gap + 5)
            text = String("==") + " " * gap + "=" + more
            assert_equal(pivot_first_run[d=R._edfa](text.as_bytes(), 0)[0], -1)


def _first_run[p: StaticString, direct: Bool]() raises:
    """The run that the verb found in front of its pivot is where the lane
    begins, once, though it may lead nowhere."""
    comptime R = Regex[p]
    comptime assert R._ask_kind == _Ask.pivot and not R._near_ok
    comptime assert R._lf_pivot_direct == direct
    var re = R()
    for lead in ["", "@ ", "a@ ", "a@b ", "a@. b@ c d@", "a@b@"]:
        for tail in ["", " x@y.zz", " " * 80 + "@"]:
            var m = re.search(lead + "me@here.org" + tail)
            assert_equal(m.start, lead.byte_length(), lead)
            assert_equal(m.end, lead.byte_length() + 11, lead)
            assert_false(re.search(lead + "@" + tail.replace("x", "@")).matched)


def test_the_first_run_is_looked_for_once() raises:
    _first_run["[a-z]+@[a-z]+(?:\\.[a-z]+)+", True]()
    _first_run["[a-z]+@[a-z.]+\\.[a-z]{2,}", False]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
