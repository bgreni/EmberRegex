"""The bitset builder of the reverse automaton must be byte-identical to
its List-based reference.

`build_reverse_dfa` is written around SIMD bitsets for comptime speed;
`_build_reverse_dfa_list` keeps the original algorithm as the over-capacity
fallback. The contract is exact equality: same discovery order, same state
numbering, same tables, pools and slices. This test holds the two to it on
one representative set per engine lane plus the shapes that exercise
anchors, EOL slices, negation, and unicode tries, and the proof that a
union has too many states (`_needs_more_sets`) to what a determinization
that ran found, in both directions.
"""

from emberregex.set_nfa import build_union_subset_nfa
from emberregex.nfa import NFA
from emberregex.set_dfa import _needs_more_sets, build_set_dfa
from emberregex.set_reverse import (
    build_reverse_dfa,
    _build_reverse_dfa_list,
    ReverseDFA,
)
from emberregex.static_dfa import EDFA_NFA_CAP
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def check_lists(a: List[Int], b: List[Int], what: String) raises:
    assert_equal(len(a), len(b), what + " length")
    for i in range(len(a)):
        assert_equal(a[i], b[i], what + " element")


def check(pats: List[String]) raises:
    var sel = List[Int]()
    for i in range(len(pats)):
        sel.append(i)
    var nfa = build_union_subset_nfa(pats, sel)

    var ra = _build_reverse_dfa_list(nfa)
    var rb = build_reverse_dfa(nfa, True)
    if not nfa.can_use_dfa or len(nfa.pattern_starts) == 0:
        # The public builder gates these before building; the reference
        # does not, so mirror the gate.
        ra = ReverseDFA()
    assert_equal(ra.valid, rb.valid, "rdfa valid")
    assert_equal(ra.num_states, rb.num_states, "rdfa num_states")
    assert_equal(ra.seed_at_end, rb.seed_at_end, "rdfa seed_end")
    assert_equal(ra.seed_at_nl, rb.seed_at_nl, "rdfa seed_nl")
    assert_equal(ra.seed_other, rb.seed_other, "rdfa seed_other")
    check_lists(ra.table, rb.table, "rdfa table")
    check_lists(ra.pool, rb.pool, "rdfa pool")
    check_lists(ra.norm_off, rb.norm_off, "rdfa norm_off")
    check_lists(ra.norm_len, rb.norm_len, "rdfa norm_len")
    check_lists(ra.bol0_off, rb.bol0_off, "rdfa bol0_off")
    check_lists(ra.bol0_len, rb.bol0_len, "rdfa bol0_len")
    check_lists(ra.bolnl_off, rb.bolnl_off, "rdfa bolnl_off")
    check_lists(ra.bolnl_len, rb.bolnl_len, "rdfa bolnl_len")

    # The early exit for unions past the state cap must be a proof: it may
    # never claim more sets than a determinization that ran found.
    var fwd = build_set_dfa(nfa, sel, len(pats), 1000, 1 << 18)
    if fwd.valid:
        assert_true(fwd.num_states >= surely_needed(nfa, False), "dfa bound")
    if ra.valid:
        assert_true(ra.num_states >= surely_needed(nfa, True), "rdfa bound")


def surely_needed(nfa: NFA, reverse: Bool) raises -> Int:
    """The number of state sets `_needs_more_sets` is certain of."""
    var sure = 0
    while _needs_more_sets(nfa, reverse, sure):
        sure += 1
    return sure


def test_parity_teddy_literals() raises:
    check(["cat", "dog", "bird", "fish", "snake", "mouse"])


def test_parity_rose_log() raises:
    check(
        [
            "ERROR",
            "WARN",
            "timeout",
            "\\d+ms",
            "conn=\\d+",
            "retry",
            "fatal",
            "GET /[a-z]+",
        ]
    )


def test_parity_mdfa_mixed() raises:
    check(
        [
            "[a-z]+x1",
            "foo2|bar2",
            "(?i)case3",
            "\\d+ms4",
            "[0-9]{3}-5",
            "a[ab]{4}6",
            "x[yz]+7",
            "q(?:ab|cd)8",
        ]
    )


def test_many_patterns_are_not_a_blowup() raises:
    # Every state set of an unanchored union holds the first states of all
    # its patterns, so the work grows with their number: a flat budget took
    # the tables from sets like this one.
    var many = List[String]()
    for i in range(120):
        many.append(String("[a-z]{1,3}k", i, "[0-9a-f]"))
    var nfa = build_union_subset_nfa(many, List[Int](fill=0, length=120), True)
    assert_true(build_reverse_dfa(nfa, True).valid)


def test_parity_capped_blowup() raises:
    check(["a[ab]{10}", "timeout", "\\d+ms"])


def test_counted_ladders_are_known_to_blow_the_cap() raises:
    # The sets a ladder needs, counted without building one: determinizing
    # a{1,2000}b up to the 512-state cap took the comptime interpreter 7 s
    # forwards and 67 s in reverse, for a table that is then thrown away.
    var ladders: List[Tuple[String, Int, Int]] = [
        # pattern, sets needed forwards and in reverse
        ("a{1,40}b", 40, 42),
        ("^a{40}$", 40, 41),
        ("x*a{40}.*b", 41, 43),
        # Not a proof through an anchor that need not hold.
        ("(?m)a{5}$\\na{40}", 5, 42),
        # Every rung in one byte from either end.
        ("(?:a?){40}", 1, 41),
        # Nothing is behind a class no byte is in, from either side.
        ("a{20}[^\\x00-\\xff]b{10}", 21, 11),
    ]
    for l in ladders:
        var nfa = build_union_subset_nfa([l[0]], [0], True)
        assert_equal(surely_needed(nfa, False), l[1], l[0])
        assert_equal(surely_needed(nfa, True), l[2], l[0] + " reversed")
    check(["a{1,40}b", "x*a{40}.*b"])
    check(["a{20}[^\\x00-\\xff]b{10}", "ab"])
    var long = build_union_subset_nfa(["a{1,2000}b"], [0])
    assert_true(_needs_more_sets(long, False, 1000))
    assert_false(build_reverse_dfa(long, True).valid)


def test_parity_anchors() raises:
    check(["^start", "end$", "(?m)^line$", "mid\\b"])
    check(["a$", "(?m)b$", "c"])


def test_parity_classes_and_dot() raises:
    check(["(?s)a.b", "x.y"])
    check(["[^a-z]+", "[\\x00-\\xff]", "\\w+\\s\\d"])
    check(["a\\nb", "x[\\n]y"])


def test_parity_unicode_trie() raises:
    check(["(?u)\\p{Greek}+", "ERROR"])


def test_parity_small_shapes() raises:
    check(["justone"])
    check(["ab?", "c+d"])


def test_parity_anchor_chains() raises:
    # Zero-width chains: nested and doubled BOL/EOL anchors, anchors
    # between consumers, a
    # duplicated alternative, and a set whose `\n`-consuming member
    # steps into a `(?m)^` context.
    check(["a$(?:b?)?", "a$$"])
    check(["(?m)a$(?:b?)?", "(?m)a$$"])
    check(["(?m)a$^b", "(?m:a$)$"])
    check(["^^a", "(?m)^^a", "(?:^|^)a"])
    check(["ab|ab", "a^"])
    check(["(?m)^ab", "[^a]+"])
    # A mid-pattern `(?m)^` reached through a SPLIT or another anchor:
    # the reverse step on '\n' continues from everything that reaches
    # the anchor without consuming, in both builders.
    check(["a\\n+(?m:^)b", "(?m)\\n^^b", "[a\\n](?:(?m:^)|b)c"])
    # Through an epsilon cycle, too.
    check(["(?m)\\n(?:b*)*^c"])


def test_parity_over_capacity_fallbacks() raises:
    # Past EDFA_NFA_CAP states the public builder dispatches to the List
    # form, which has to give what the bitsets give for an equal language;
    # a blowup declines identically on both forms.
    var few = build_union_subset_nfa(["ab", "(?m)^b$"], [0, 1])
    var many = build_union_subset_nfa(
        [String("ab|") * 1400 + "ab", "(?m)^b$"], [0, 1]
    )
    assert_true(len(many.states) > EDFA_NFA_CAP)
    var rf = build_reverse_dfa(few, True)
    var rg = build_reverse_dfa(many, True)
    assert_true(rg.valid)
    check_lists(rf.table, rg.table, "rdfa table past the capacity")
    check_lists(rf.pool, rg.pool, "rdfa pool past the capacity")
    check_lists(rf.bolnl_len, rg.bolnl_len, "rdfa bolnl past the capacity")
    check(["(?:x{20}|y){210}"])
    check(["[ab]{10}a[ab]*"])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
