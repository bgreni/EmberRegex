"""Phase-7 tests: the semantic surface (set_semantics.mojo).

Per-pattern compile flags, extended parameters, and expression info.
Everything here is a post-filter over the report stream, so the tests
check it against the UNFILTERED stream of the same set — that is the
property that matters (the filter must only ever remove reports, never
change or reorder the survivors).
"""

from emberregex import SetFlags, SetMatch, SetSpan, RegexSet
from emberregex.flags import RegexFlags
from emberregex.nfa import build_nfa
from emberregex.parser import parse
from emberregex.set_nfa import build_union_nfa
from emberregex.set_pike import set_pike_som_scan
from emberregex.set_prefilter import _confirmed_anchors, _end_state
from emberregex.set_semantics import expression_info
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)


def assert_reports(
    got: List[SetMatch], expected: List[SetMatch], label: String
) raises:
    var ok = len(got) == len(expected)
    if ok:
        for i in range(len(got)):
            if got[i] != expected[i]:
                ok = False
                break
    if not ok:
        var msg = String(label, ": got [")
        for i in range(len(got)):
            msg.write(got[i], " ")
        msg.write("] expected [")
        for i in range(len(expected)):
            msg.write(expected[i], " ")
        msg.write("]")
        assert_true(False, msg)


comptime P: List[String] = ["a+", "b"]
comptime INPUT = "aab b aa"


def test_no_flags_costs_nothing() raises:
    # The whole post-pass folds away when nothing is configured.
    comptime S = RegexSet[P]
    comptime has_sem = S._has_sem
    assert_false(has_sem)
    var db = RegexSet[P]()
    assert_reports(
        db.scan(INPUT),
        [
            SetMatch(0, 1),
            SetMatch(0, 2),
            SetMatch(1, 3),
            SetMatch(1, 5),
            SetMatch(0, 7),
            SetMatch(0, 8),
        ],
        "unfiltered baseline",
    )


def test_singlematch() raises:
    comptime F: List[Int] = [SetFlags.SINGLEMATCH, SetFlags.NONE]
    var db = RegexSet[P, False, F]()
    # id 0 reports only its earliest end; id 1 is unflagged.
    assert_reports(
        db.scan(INPUT),
        [SetMatch(0, 1), SetMatch(1, 3), SetMatch(1, 5)],
        "singlematch",
    )


def test_singlematch_is_per_scan() raises:
    comptime F: List[Int] = [SetFlags.SINGLEMATCH, SetFlags.NONE]
    var db = RegexSet[P, False, F]()
    _ = db.scan(INPUT)
    # A second scan starts fresh — the bitset is per scan, not per db.
    assert_reports(
        db.scan(INPUT),
        [SetMatch(0, 1), SetMatch(1, 3), SetMatch(1, 5)],
        "second scan unaffected",
    )


def test_quiet() raises:
    comptime F: List[Int] = [SetFlags.NONE, SetFlags.QUIET]
    var db = RegexSet[P, False, F]()
    assert_reports(
        db.scan(INPUT),
        [SetMatch(0, 1), SetMatch(0, 2), SetMatch(0, 7), SetMatch(0, 8)],
        "quiet id 1",
    )


def test_min_offset() raises:
    comptime E: List[Int] = [4, -1, -1, -1, -1, -1, -1, -1, -1, -1]
    var db = RegexSet[P, False, List[Int](), E]()
    # Only id 0 is constrained; id 1 keeps its early reports.
    assert_reports(
        db.scan(INPUT),
        [SetMatch(1, 3), SetMatch(1, 5), SetMatch(0, 7), SetMatch(0, 8)],
        "min_offset 4 on id 0",
    )


def test_max_offset() raises:
    comptime E: List[Int] = [-1, 2, -1, -1, -1, -1, -1, -1, -1, -1]
    var db = RegexSet[P, False, List[Int](), E]()
    assert_reports(
        db.scan(INPUT),
        [SetMatch(0, 1), SetMatch(0, 2), SetMatch(1, 3), SetMatch(1, 5)],
        "max_offset 2 on id 0",
    )


def test_min_length_uses_som() raises:
    comptime E: List[Int] = [-1, -1, 2, -1, -1, -1, -1, -1, -1, -1]
    comptime S = RegexSet[P, False, List[Int](), E]
    comptime needs = S._sem_needs_som
    assert_true(needs)  # min_length constrains WIDTH, so starts are needed
    var db = RegexSet[P, False, List[Int](), E]()
    # `a+` must be >= 2 bytes: the single 'a' runs drop out.
    assert_reports(
        db.scan(INPUT),
        [SetMatch(0, 2), SetMatch(1, 3), SetMatch(1, 5), SetMatch(0, 8)],
        "min_length 2 on id 0",
    )
    # From an offset the width counts from there: "a" at 1, not "aa" at 0.
    assert_reports(
        db.scan(INPUT, 1),
        [SetMatch(1, 3), SetMatch(1, 5), SetMatch(0, 8)],
        "min_length 2 from 1",
    )


def test_flags_compose() raises:
    comptime F: List[Int] = [SetFlags.SINGLEMATCH, SetFlags.QUIET]
    comptime E: List[Int] = [2, -1, -1, -1, -1, -1, -1, -1, -1, -1]
    var db = RegexSet[P, False, F, E]()
    # id 1 is silenced; id 0 must end at >= 2 and reports once.
    assert_reports(db.scan(INPUT), [SetMatch(0, 2)], "composed")


def test_filter_applies_to_som_too() raises:
    comptime F: List[Int] = [SetFlags.NONE, SetFlags.QUIET]
    var db = RegexSet[P, False, F]()
    var spans = db.scan_som(INPUT)
    for s in spans:
        assert_true(s.id != 1, "quiet id absent from scan_som")
    assert_equal(len(spans), 4)


def test_keyword_parameter_construction() raises:
    # Pins the README's keyword spelling of per-pattern semantics —
    # every other in-repo construction spells the fillers positionally.
    var db = RegexSet[
        ["a+", "b"], flags=[SetFlags.NONE, SetFlags.SINGLEMATCH]
    ]()
    assert_reports(
        db.scan("aa b b"),
        [SetMatch(0, 1), SetMatch(0, 2), SetMatch(1, 4)],
        "keyword flags= form",
    )


# --- Exact backreferences and lookaround (the Hyperscan differentiator) -----
#
# Expectations come from tools/set_oracle.py::sweep_ctx, the
# CONTEXT-PRESERVING all-ends sweep. A region-bounded sweep is unsound for
# the same reason a first cut of the engine was wrong: bounding the region
# hides the right-hand text a lookahead asserts about.


def test_backref_is_exact_not_a_superset() raises:
    comptime S = RegexSet[["(\\w)\\1"]]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 1)
    var db = RegexSet[["(\\w)\\1"]]()
    # The widened superset `(\w)(?:\w)` also matches "ab"; confirmation
    # must remove it.
    assert_reports(
        db.scan("aa ab bb"), [SetMatch(0, 2), SetMatch(0, 8)], "(\\w)\\1"
    )


def test_backref_confirm_is_exact_past_the_stack_bound() raises:
    # The widened superset `(x|y)(?:ab|c)+(?:x|y)` matches "x(ab)^n y";
    # the exact pattern does not (`\1` is "x"). Confirming the candidate
    # walks `(?:ab|c)+` — a general loop, one frame per iteration — over
    # 100k iterations, past SBT_STACK_BUDGET in any build. The confirm
    # used to KEEP the candidate on exhaustion (superset semantics: a
    # false report). A backreference confirm is now exact, like the
    # single-pattern lane: unbudgeted, and continued on the heap-stack
    # backtracker when the stack guard trips. (A lookaround-only confirm
    # is finished by the Pike VM instead: the next test.)
    comptime S = RegexSet[["(x|y)(?:ab|c)+\\1"]]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 1)
    var db = RegexSet[["(x|y)(?:ab|c)+\\1"]]()
    var body = String("ab") * 100000
    assert_equal(len(db.scan(String("x") + body + "y")), 0)
    var hit = db.scan(String("x") + body + "x")
    assert_equal(len(hit), 1)
    assert_equal(hit[0].id, 0)
    assert_equal(hit[0].end, 200002)


def test_lookaround_confirm_is_exact_past_the_budget() raises:
    # `(?!c)c` never matches, so the exact pattern has no match at all;
    # the widened superset `(?:a+)+c` reports every `c` after a run of
    # `a`. Confirming that candidate walks `(a+)+` — exponential in the
    # run length, unmemoized — and a lookaround-only confirm runs
    # BUDGETED. A run long enough to exhaust SBT_BUDGET used to KEEP the
    # candidate (superset semantics): a report of a pattern that cannot
    # match. The Pike VM now finishes the confirm, lookaround bodies and
    # all, so the answer stays exact.
    comptime S = RegexSet[["(a+)+(?!c)c", "(a+)+(?<!aaa)b|(?<=aa)a+b"]]
    comptime needs = S._needs_confirm
    assert_true(needs)
    var db = RegexSet[["(a+)+(?!c)c", "(a+)+(?<!aaa)b|(?<=aa)a+b"]]()
    assert_reports(db.scan("aaac"), List[SetMatch](), "rejected exactly")
    assert_reports(
        db.scan(String("a") * 30 + "c"),
        List[SetMatch](),
        "rejected past the budget too",
    )
    # Below that, no start gives up by itself but together they spend as
    # much, and the Pike VM takes over between two of them.
    for n in range(12, 24):
        assert_equal(len(db.scan(String("a") * n + "c")), 0)
        var one = db.scan_som(String("a") * n + "b")
        assert_equal(len(one), 1)
        assert_true(one[0] == SetSpan(1, 2, n + 1), String(n))
    # And a real match the Pike VM has to find after the walk gave up at
    # start 0: the first alternative fails every way ("aaa" is always
    # behind the "b"), the second one matches from 2. The kept
    # candidate carried the superset's start, 0.
    var som = db.scan_som(String("a") * 30 + "b")
    assert_equal(len(som), 1, "one report")
    assert_true(som[0] == SetSpan(1, 2, 31), "start found past the budget")


def test_a_walk_past_its_pinned_end_stays_failed() raises:
    # The confirm of an end at 4 or 5 takes "aob" and `\\1`, which ends at 6.
    # The lazy loop behind it set such a walk back to the pin and accepted.
    comptime S = RegexSet[["(a\\w*)\\1c*?", "(a\\w*)\\1c{0,3}?"]]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 2)
    var want = List[SetMatch]()
    for end in range(6, 9):
        want.append(SetMatch(0, end))
        want.append(SetMatch(1, end))
    assert_reports(S().scan("aobaobcc"), want, "ends past the reference")


def test_backref_multi_byte_group() raises:
    var db = RegexSet[["(ab)\\1", "xy"]]()
    assert_reports(
        db.scan("ababxy abxy"),
        [SetMatch(0, 4), SetMatch(1, 6), SetMatch(1, 11)],
        "(ab)\\1 with a plain pattern alongside",
    )


def test_backref_with_a_literal() raises:
    # Both are found by their literals. The engine runs the widened form of
    # `foo(\\d)\\1`, in which the backreference is any digit, and the
    # candidate is then confirmed.
    comptime RB: List[String] = ["foo(\\d)\\1", "bar[0-9]"]
    comptime S = RegexSet[RB]
    comptime rose = S._use_rose
    comptime rest = len(S._rest)
    assert_true(rose)
    assert_equal(rest, 0)
    var db = RegexSet[RB]()
    var spans = db.scan_som("foo11 foo12 bar7 foo22")
    assert_equal(len(spans), 3)
    assert_true(spans[0] == SetSpan(0, 0, 5), "foo11")
    assert_true(spans[1] == SetSpan(1, 12, 16), "bar7")
    assert_true(spans[2] == SetSpan(0, 17, 22), "foo22")


def _candidate(pattern: String, input: String) raises -> Int:
    """Where the widened pattern's candidate that ends with `input` starts,
    -1 for none. The tagged Pike over the runtime-built union: no comptime
    elaboration."""
    var nfa = build_union_nfa([pattern])
    assert_equal(nfa.confirm_ids, [0], pattern)
    var n = input.byte_length()
    for m in set_pike_som_scan(nfa, input.as_bytes()):
        if m.end == n:
            return m.start
    return -1


def test_backref_widening_covers_what_the_group_captured() raises:
    # A widened pattern must accept every string the exact one matches, all
    # of it: a start further on loses the match as well.
    # The copy of the group's body used to compile under the flags at the
    # REFERENCE: `(?i:(a))\\1` needed a lowercase second "a".
    var hold: List[Tuple[String, String]] = [
        ("(?i:(a))\\1", "AA"),
        ("(?s:(.))\\1", "\n\n"),
        ("(?u:(\u00e9))\\1", "\u00e9\u00e9"),
        ("(?i:(?-i:(a))b)\\1", "aBa"),
        # The reference folds case and the group does not: "A" is in
        # [^a], and "a" is equal to it but not in it.
        ("(a)(?i:\\1)", "aA"),
        ("([^a])(?i:\\1)", "Aa"),
        ("((?-i:[^a])b)(?i:\\1)", "AbaB"),
        # Simple case folding: the Kelvin sign equals "k", three bytes
        # against one, and is in no ASCII shorthand.
        ("(?iu)(\\w)\\1", "k\u212a"),
        ("(k)(?iu:\\1)", "k\u212a"),
        # The group's anchors held where it captured, not at the copy.
        ("(^a)\\1", "aa"),
        ("(\\bfoo\\b)-\\1x", "foo-foox"),
        # A group captured inside a lookahead, which the widening drops.
        ("(?=(ab))\\1", "ab"),
        # A reference inside its own group is the last completed capture.
        ("(?:(a|bb\\1)c)+", "acbbac"),
        ("(?:(a|b(?i:\\1))c)+", "acbAc"),
        ("(?:(a|(b|c\\1))d)+\\2", "adcadca"),
        # Such a reference stands for a run of the group's leaves,
        # whatever they are in and whether or not the walk was there: a
        # second class, an atomic group, a conditional, none at all.
        ("(?:([ab]\\1?|[cd])e)+", "ceace"),
        ("(?:(\\1?(?>a))c)+", "acaac"),
        ("(?:(\\1?(?(2)b|c))(a)?d)+", "cadcbd"),
        ("x(\\1?)", "x"),
        # The folded class already holds both cases.
        ("(?i:([ab])\\1)", "bB"),
        # Either branch: the condition may have been set in a lookaround.
        ("(a)?(?(1)b|c)\\1", "aba"),
        ("(?=(a))?(?(1)a|c)", "a"),
    ]
    for h in hold:
        assert_equal(_candidate(h[0], h[1]), 0, h[0])
    # Still far from "any bytes".
    assert_equal(_candidate("(?i:(a))\\1", "ab"), -1)
    assert_equal(_candidate("([^a])\\1", "ba"), -1)
    assert_equal(_candidate("(?:(a|bb\\1)c)+", "acbbxc"), -1)
    assert_equal(_candidate("(?:([ab]\\1?)c)+", "acxc"), -1)


def test_backref_to_a_group_under_scoped_flags() raises:
    var db = RegexSet[["(?i:(a))\\1", "(?s:([\\n!]))\\1"]]()
    var spans = db.scan_som("AA aA aa !!\n\n")
    assert_equal(len(spans), 4)
    assert_true(spans[0] == SetSpan(0, 0, 2), "AA")
    assert_true(spans[1] == SetSpan(0, 6, 8), "aa, not aA")
    assert_true(spans[2] == SetSpan(1, 9, 11), "!!")
    assert_true(spans[3] == SetSpan(1, 11, 13), "newlines")


def test_backref_quantified_group_all_ends() raises:
    # `(a+)\1` on "aaaa" ends at 2, 3 AND 4 — the all-ends contract, and
    # a case where one start yields several ends.
    var db = RegexSet[["(a+)\\1"]]()
    assert_reports(
        db.scan("aaaa"),
        [SetMatch(0, 2), SetMatch(0, 3), SetMatch(0, 4)],
        "(a+)\\1 all ends",
    )


def test_positive_lookahead() raises:
    var db = RegexSet[["foo(?=bar)"]]()
    assert_reports(db.scan("foobar fooqux"), [SetMatch(0, 3)], "(?=bar)")


def test_negative_lookahead() raises:
    var db = RegexSet[["foo(?!bar)"]]()
    assert_reports(db.scan("foobar fooqux"), [SetMatch(0, 10)], "(?!bar)")


def test_lookbehind() raises:
    var db = RegexSet[["(?<=a)b+"]]()
    assert_reports(
        db.scan("ab abb xb"),
        [SetMatch(0, 2), SetMatch(0, 5), SetMatch(0, 6)],
        "(?<=a)b+",
    )
    # The byte before the window is still there to look at.
    assert_reports(db.scan("ab xb", 1), [SetMatch(0, 2)], "(?<=a)b+ from 1")
    # Alternatives of different widths, dropped and confirmed the same way.
    var db2 = RegexSet[["(?<=ab|c)e", "(?<!a|bc)d"]]()
    assert_reports(
        db2.scan("abe be ce ad cd"),
        [SetMatch(0, 3), SetMatch(0, 9), SetMatch(1, 15)],
        "(?<=ab|c)e, (?<!a|bc)d",
    )


def test_crlf_line_anchors() raises:
    # No set automaton models `^` and `$` in CRLF mode, so they are left
    # out and confirmed. `.` is a plain class there: no confirm.
    comptime P: List[String] = ["(?mR)^fo+$", "(?R)b.c", "(?mR)(?-R:$)x|o\\r$"]
    comptime S = RegexSet[P]
    comptime ids = S._confirm_ids
    assert_equal(materialize[ids](), [0, 2])
    var db = S()
    assert_reports(
        db.scan("foo\r\nfo\rfooo-\nfoo b\rcb-c"),
        [SetMatch(0, 3), SetMatch(0, 7), SetMatch(1, 24)],
        "crlf anchors",
    )
    # Which anchors are left out goes by the flags where they stand, and
    # `\\A` and `\\z` never are.
    var causes: List[Tuple[String, Int]] = [
        ("(?mR:^a)", RegexFlags.CRLF),
        ("(?mR:a)^", 0),
        ("(?mR)(?-m:^)a(?-R:$)", 0),
        ("(?mR)\\Aa\\z", 0),
        ("(*UTF8)(*UCP)\\ba", RegexFlags.UCP),
        ("(*UTF8)(*UCP)(?mR:\\Ba$)", RegexFlags.UCP | RegexFlags.CRLF),
        ("(*UTF8)(*UCP)a(?-u:\\b)", 0),
    ]
    for c in causes:
        assert_equal(_confirmed_anchors(parse(c[0])), c[1], c[0])
    # A pattern of such anchors alone has nothing left to scan for, and
    # one of lookaround alone neither: the error names what was left out.
    with assert_raises(
        contains="without its ^ or $ in CRLF mode ((?mR), (*ANYCRLF)), which"
    ):
        _ = build_union_nfa(["a", "(?mR)^$"])
    with assert_raises(contains="pattern 0 matches the empty buffer (set"):
        _ = build_union_nfa(["(?m)^$"])
    with assert_raises(contains="without its lookaround and atomic groups,"):
        _ = build_union_nfa(["(?=a)(?>a|)"])


def test_last_condition_is_asked_before_the_starts() raises:
    # `_end_state`: the one zero-width state in front of MATCH, or -1.
    def last(pattern: String) raises -> String:
        var nfa = build_nfa(parse(pattern))
        var s = _end_state(nfa)
        return String(nfa.states[s].kind) if s >= 0 else String("-")

    assert_equal(last("(?mR)^a+$"), "NFAStateKind.anchor")
    assert_equal(last("(a+(?!a))"), "NFAStateKind.lookahead")
    assert_equal(last("a+(?<!b)"), "NFAStateKind.lookbehind")
    # A byte or a second condition can stand last, and `(?!\\1)` reads more
    # than the end.
    for p in ["a+(?!a)b?", "a$|b\\b", "a$|b(?!c)", "(a+)(?!\\1)", "a*", "a"]:
        assert_equal(last(p), "-", p)
    # A state nothing leads to does not count: a match that is at its end
    # from the start passes no condition.
    var done = build_nfa(parse("a$"))
    done.start = done.states[_end_state(done)].out1
    assert_equal(_end_state(done), -1)

    # Every `a` is an end of the widened `a+`. A walk back from each made
    # this scan quadratic, minutes at this size.
    var text = String("a") * 100_000 + "b"
    var db = RegexSet[["a+(?!a)", "b"]]()
    assert_reports(
        db.scan(text), [SetMatch(0, 100_000), SetMatch(1, 100_001)], "a run"
    )
    assert_true(db.is_match(text))


def test_reference_inside_its_own_group() raises:
    # Each capture may contain the one before it (a, ba, bba), so no copy
    # of the body covers the reference: this report was lost.
    var db = RegexSet[["x(?:(a|b\\1)c)+d"]]()
    assert_reports(
        db.scan("xacbacbbacd xacbad"), [SetMatch(0, 11)], "open reference"
    )


def test_atomic_group() raises:
    # Widened to the plain group and confirmed at every end: `a++` ends
    # where the run does, not at each `a`.
    comptime P: List[String] = ["(?>a|ab)c", "x++", "\\d++z"]
    comptime S = RegexSet[P]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 3)
    var db = RegexSet[P]()
    assert_reports(
        db.scan("abc ac xxx 12z"),
        [SetMatch(0, 6), SetMatch(1, 10), SetMatch(2, 14)],
        "(?>a|ab)c, x++, \\d++z",
    )
    # Exact past the budget, of one start or of all of them: the walk goes
    # on on the heap, with a memo of what failed. The first alternative
    # fails every way ("aaa" is always behind the "b"). In the second
    # pattern it is the lookahead that never ends, asked at every "ab"; the
    # scan stops asking, and the ends after that are still decided.
    var deep = RegexSet[
        [
            "(?:a|(?>aa?))+(?<!aaa)b|(?<=aa)a+b",
            "(?<=!)(?:ab)+(?=(?:a|b|ab)*c)",
        ]
    ]()
    for n in range(12, 36):
        var one = deep.scan_som(String("a") * n + "b")
        assert_equal(len(one), 1)
        assert_true(one[0] == SetSpan(0, 2, n + 1), String(n))
    var never = String("!") + String("ab") * 40 + "x"
    assert_equal(len(deep.scan(never)), 40)  # id 0 at every b
    assert_reports(
        [m for m in deep.scan(never + "!ababc") if m.id == 1],
        [SetMatch(1, 85), SetMatch(1, 87)],
        "after the last question",
    )


def test_conditional() raises:
    # Compiled away, not widened: no confirm, and a reference copied out
    # of its group allows both branches (group 1 is set by then).
    comptime S = RegexSet[["(a)?(?(1)b|c)", "(x)?y(?(1)z)"]]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 0)
    var db = RegexSet[["(a)?(?(1)b|c)", "(x)?y(?(1)z)"]]()
    assert_reports(
        db.scan("ab ac b xyz"),
        [SetMatch(0, 2), SetMatch(0, 5), SetMatch(1, 10), SetMatch(1, 11)],
        "(a)?(?(1)b|c), (x)?y(?(1)z)",
    )
    var db2 = RegexSet[["(?:((?(2)b|c))(a)?)+\\1d"]]()
    assert_reports(
        db2.scan("cabcd cacd cabbd"),
        [SetMatch(0, 10), SetMatch(0, 16)],
        "copy",
    )


def test_confirm_mixes_with_plain_patterns() raises:
    comptime P2: List[String] = ["(\\w)\\1", "ERROR", "\\d+"]
    comptime S = RegexSet[P2]
    comptime n_confirm = len(S._confirm_ids)
    assert_equal(n_confirm, 1)  # only id 0 needs the exact engine
    var db = RegexSet[P2]()
    assert_reports(
        db.scan("aa ERROR 12 bb"),
        [
            SetMatch(0, 2),
            SetMatch(0, 6),
            SetMatch(1, 8),
            SetMatch(2, 10),
            SetMatch(2, 11),
            SetMatch(0, 14),
        ],
        "confirmed and plain ids interleaved",
    )


def test_confirm_carries_start_of_match() raises:
    var db = RegexSet[["(\\w)\\1"]]()
    var spans = db.scan_som("aa ab bb")
    assert_equal(len(spans), 2)
    assert_true(spans[0] == SetSpan(0, 0, 2), "first span")
    assert_true(spans[1] == SetSpan(0, 6, 8), "second span")
    # The start is the EXACT pattern's, not the widened superset's.
    # `(a+)\1` scans as `a+a+`, whose match ending at 3 in "aaa" starts at
    # 0; the real one ending there is "aa" at 1 (three a's are not a
    # doubled string). scan_som used to report (0, 0, 3).
    var db2 = RegexSet[["(a+)\\1"]]()
    var doubled = db2.scan_som("aaa")
    assert_equal(len(doubled), 2)
    assert_true(doubled[0] == SetSpan(0, 0, 2), "aa at 0")
    assert_true(doubled[1] == SetSpan(0, 1, 3), "aa at 1, not aaa at 0")
    # From an offset the confirm never looks left of it: "aaaa" doubles
    # from 0, and from 1 on only "aa" does.
    var from1 = db2.scan_som("aaaa", 1)
    assert_equal(len(from1), 2)
    assert_true(from1[0] == SetSpan(0, 1, 3), "aa at 1")
    assert_true(from1[1] == SetSpan(0, 2, 4), "aa at 2, not aaaa at 0")
    assert_equal(len(db2.scan("aaaa", 3)), 0)
    assert_equal(len(db2.scan("aaaa", 0, 1)), 0)


def test_no_confirm_costs_nothing() raises:
    comptime S = RegexSet[["abc", "\\d+"]]
    comptime needs = S._needs_confirm
    assert_false(needs)


# --- Logical combinations ---------------------------------------------------


comptime CP: List[String] = ["ERROR", "timeout", "healthy"]


def test_combination_and() raises:
    comptime C: List[String] = ["0 & 1"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    # Fires where the condition first becomes true — when `timeout` lands.
    assert_reports(
        db.scan_combined("x ERROR y timeout z"), [SetMatch(0, 17)], "0 & 1"
    )
    assert_reports(
        db.scan_combined("x ERROR y"), List[SetMatch](), "0 & 1 unsatisfied"
    )


def test_combination_or() raises:
    comptime C: List[String] = ["0 | 1"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(db.scan_combined("a timeout"), [SetMatch(0, 9)], "0 | 1")


def test_combination_not_latches_at_zero() raises:
    # A purely negative expression is already true before anything has
    # matched, so it latches at offset 0. Documented, not accidental.
    comptime C: List[String] = ["!2"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(db.scan_combined("all healthy"), [SetMatch(0, 0)], "!2")
    # From an offset it holds where the scan starts.
    assert_reports(
        db.scan_combined("all healthy", 2), [SetMatch(0, 2)], "!2 from 2"
    )


def test_combination_precedence() raises:
    # `!` > `&` > `|`: "0 | 1 & 2" is "0 | (1 & 2)", so ERROR alone fires.
    comptime C: List[String] = ["0 | 1 & 2"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(db.scan_combined("x ERROR"), [SetMatch(0, 7)], "precedence")


def test_combination_parentheses() raises:
    # Parenthesised, the same tokens mean "(0 | 1) & 2" — ERROR alone is
    # no longer enough.
    comptime C: List[String] = ["(0 | 1) & 2"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(
        db.scan_combined("x ERROR"), List[SetMatch](), "parens change meaning"
    )
    assert_reports(
        db.scan_combined("x ERROR healthy"), [SetMatch(0, 15)], "both needed"
    )


def test_combination_latches_once() raises:
    comptime C: List[String] = ["0"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(
        db.scan_combined("ERROR ERROR ERROR"),
        [SetMatch(0, 5)],
        "reports once, at the first satisfaction",
    )


def test_combination_with_quiet_patterns() raises:
    # The intended pairing: contributors are silenced, only the
    # combination is visible.
    comptime F: List[Int] = [SetFlags.QUIET, SetFlags.QUIET, SetFlags.QUIET]
    comptime C: List[String] = ["0 & 1"]
    var db = RegexSet[CP, False, F, List[Int](), C]()
    assert_equal(len(db.scan("x ERROR y timeout")), 0)
    # ...but the combination still sees them: QUIET suppresses OUTPUT,
    # which is exactly what makes it useful here.
    assert_reports(
        db.scan_combined("x ERROR y timeout"),
        [SetMatch(0, 17)],
        "quiet contributors still feed the combination",
    )


def test_combination_operands_obey_their_constraints() raises:
    # A pattern's min_offset / max_offset / min_length say whether it
    # matched at an end at all, so scan() and a combination naming the
    # pattern must agree. The combination stream used to skip the whole
    # semantic filter to get past QUIET, and the constraints with it.
    # max_offset 5 on ERROR (and QUIET, which must still not hide it from
    # the combination):
    comptime F: List[Int] = [SetFlags.QUIET, SetFlags.NONE, SetFlags.NONE]
    comptime E: List[Int] = [
        -1,
        5,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
        -1,
    ]
    comptime C: List[String] = ["0 & 1", "0"]
    var db = RegexSet[CP, False, F, E, C]()
    assert_reports(
        db.scan_combined("ERROR x timeout"),
        [SetMatch(1, 5), SetMatch(0, 15)],
        "ERROR ends at 5: an operand",
    )
    # ERROR ends at 7, past its max_offset: not a match, so neither
    # combination fires (both used to, at 7 and 17).
    assert_reports(
        db.scan_combined("x ERROR y timeout"),
        List[SetMatch](),
        "ERROR past max_offset is not an operand",
    )
    # min_length, which routes the combination stream through
    # start-of-match: `a+` needs two bytes.
    comptime E2: List[Int] = [-1, -1, 2, -1, -1, -1, -1, -1, -1, -1]
    comptime C2: List[String] = ["0"]
    var wide = RegexSet[P, False, List[Int](), E2, C2]()
    assert_reports(wide.scan_combined("ab"), List[SetMatch](), "a is short")
    assert_reports(wide.scan_combined("baab"), [SetMatch(0, 3)], "aa counts")


def test_multiple_combinations() raises:
    comptime C: List[String] = ["0 & 1", "!2", "0 | 2"]
    var db = RegexSet[CP, False, List[Int](), List[Int](), C]()
    assert_reports(
        db.scan_combined("x ERROR y timeout z"),
        [SetMatch(1, 0), SetMatch(2, 7), SetMatch(0, 17)],
        "three combinations",
    )
    # An empty window has the `!2` at its start; an inverted one has none.
    assert_reports(
        db.scan_combined("x ERROR y", 3, 3), [SetMatch(1, 3)], "empty window"
    )
    assert_equal(len(db.scan_combined("x ERROR y", 4, 3)), 0)


# --- Expression info --------------------------------------------------------


def test_expression_info_widths() raises:
    comptime A = RegexSet[["a+"]].info[0]()
    assert_equal(A.min_width, 1)
    assert_equal(A.max_width, -1)  # unbounded

    comptime B = RegexSet[["ab(c|de)"]].info[0]()
    assert_equal(B.min_width, 3)
    assert_equal(B.max_width, 4)

    comptime C = RegexSet[["abc"]].info[0]()
    assert_equal(C.min_width, 3)
    assert_equal(C.max_width, 3)

    comptime D = RegexSet[["a{2,5}"]].info[0]()
    assert_equal(D.min_width, 2)
    assert_equal(D.max_width, 5)


def test_expression_info_per_id() raises:
    comptime S = RegexSet[["ab", "c+d"]]
    comptime I0 = S.info[0]()
    comptime I1 = S.info[1]()
    assert_equal(I0.min_width, 2)
    assert_equal(I0.max_width, 2)
    assert_equal(I1.min_width, 2)
    assert_equal(I1.max_width, -1)


def test_expression_info_eod() raises:
    comptime A = RegexSet[["xy$"]].info[0]()
    assert_true(A.matches_at_eod)
    comptime B = RegexSet[["xy"]].info[0]()
    assert_false(B.matches_at_eod)
    # `(?m)$` also holds before a newline, so the pattern matches
    # mid-input; `\\z` never does, whatever the flags.
    var nfa = build_union_nfa(["(?m)xy$", "(?m)xy\\z", "(?m:xy$)|a$"])
    assert_false(expression_info(nfa, 0).matches_at_eod)
    assert_true(expression_info(nfa, 1).matches_at_eod)
    assert_false(expression_info(nfa, 2).matches_at_eod)


def test_expression_info_of_an_approximate_pattern() raises:
    # One MATCH state per layer: the widths used to be layer 0's, 3 to 3.
    var nfa = build_union_nfa(["abc"], False, [-1, -1, -1, 1, -1])
    var info = expression_info(nfa, 0)
    assert_equal(info.min_width, 2)
    assert_equal(info.max_width, 4)


def test_expression_info_is_comptime() raises:
    # The point of computing this at build time: it can gate code.
    comptime S = RegexSet[["abc"]]
    comptime fixed_width = S.info[0]().min_width == S.info[0]().max_width
    comptime assert fixed_width, "abc is fixed width"
    assert_true(fixed_width)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
