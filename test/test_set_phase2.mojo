"""Phase-2 tests: the automata of a set (set_dfa.mojo).

Lane pins plus differential verification against the tagged Pike
reference across pseudo-random inputs: newlines and word bytes for the
anchors, lazy quantifiers (semantics-free under all-match reporting), long
inputs that are walked at four places at once and that cross the class
scans of states that loop.

Scans run through `_dfa_scan` (the engine directly, its tables built at run
time) rather than through `RegexSet` selection, which may hand a set to the
Rose lane instead.
"""

from emberregex import SetMatch, RegexSet
from emberregex.nfa import NFA
from emberregex.set_dfa import (
    DFAScan,
    SET_DFA_MOST,
    build_set_dfa,
    build_set_dfas,
    dfas_scan_until,
)
from emberregex.set_nfa import build_union_nfa
from emberregex.set_pike import (
    KeepScanning,
    ReportGate,
    order_reports,
    set_pike_scan,
)
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.os import abort
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _all(n: Int) -> List[Int]:
    var ids = List[Int]()
    for i in range(n):
        ids.append(i)
    return ids^


struct _Dfa(Movable):
    """The automaton or automata of a set, built at run time."""

    var nfa: NFA
    var blob: String
    var count: Int
    var states: Int
    var rest: List[Int]

    def __init__(
        out self,
        patterns: List[String],
        allow_empty: Bool = False,
        most: Int = 1000,
        split: Bool = False,
    ) raises:
        self.nfa = build_union_nfa(patterns, allow_empty)
        var d = build_set_dfas(
            self.nfa,
            _all(len(patterns)),
            len(patterns),
            True,
            most,
            1 << 20,
            split,
        )
        self.blob = d.blob
        self.count = d.count
        self.states = d.states
        self.rest = d.rest.copy()

    def scan(self, input: Span[Byte, _]) -> List[SetMatch]:
        """As the engine does it, and again in turns, as for a verb that may
        stop, with a gate that never does."""
        # Alive as long as `self`.
        var p = rebind[Pointer[Byte, ImmStaticOrigin]](
            self.blob.as_bytes().unsafe_ptr()
        )
        comptime for count in range(1, SET_DFA_MOST + 1):
            if self.count == count:
                var gate = KeepScanning()
                var out = dfas_scan_until[count](p, input, gate)
                for least in [1, 40, 300]:
                    var ear = _Ear()
                    var turns = List[SetMatch]()
                    var scan = DFAScan[count](p)
                    var limit = least
                    while not scan.over:
                        scan.advance(input, limit, ear, turns)
                        limit += least + limit // 3
                    order_reports(turns)
                    if turns != out:
                        abort(String("in turns of ", least))
                self._stops[count](p, input, out)
                return out^
        return List[SetMatch]()

    def _stops[
        count: Int
    ](
        self,
        p: Pointer[Byte, ImmStaticOrigin],
        input: Span[Byte, _],
        want: List[SetMatch],
    ):
        """A verb that is content with one pattern, or with all of those that
        match, hears of them, and has them from the start of the input."""
        var n = len(self.nfa.pattern_starts)
        var first = List[Int](fill=-1, length=n)
        var last = -1
        var ids = 0
        for m in want:
            if first[m.id] < 0:
                first[m.id] = m.end
                last = m.end
                ids += 1
        for most in [1, max(ids, 1)]:
            var gate = _First(n, most)
            var rest = dfas_scan_until[count](p, input, gate)
            _ = gate.enough(rest)
            var got = 0
            for id in range(n):
                got += Int(gate.ends[id] >= 0)
                if gate.ends[id] >= 0 and gate.ends[id] != first[id]:
                    abort(String("pattern ", id, " at ", gate.ends[id]))
            if got < min(ids, most):
                abort(String(got, " patterns of ", ids))


struct _First(Movable, ReportGate):
    """Wants the first report of each pattern, and stops after `left`."""

    comptime EARLY = True
    var ends: List[Int]
    var left: Int

    def __init__(out self, patterns: Int, left: Int):
        self.ends = List[Int](fill=-1, length=patterns)
        self.left = left

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        for m in out:
            if self.ends[m.id] < 0:
                self.ends[m.id] = m.end
                self.left -= 1
        out.clear()
        return self.left <= 0

    def wants(self, id: Int) -> Bool:
        return self.ends[id] < 0

    def offer(mut self, m: SetMatch) -> Bool:
        return False

    def only_until(mut self, end: Int):
        pass


struct _Ear(ReportGate, TrivialRegisterPassable):
    """Hears of every report and never has enough."""

    comptime EARLY = True

    def __init__(out self):
        pass

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        return False

    def wants(self, id: Int) -> Bool:
        return True

    def offer(mut self, m: SetMatch) -> Bool:
        return False

    def only_until(mut self, end: Int):
        pass


def _dfa_scan(
    patterns: List[String], input: Span[Byte, _]
) raises -> List[SetMatch]:
    """Scan on one automaton, bypassing engine selection."""
    var d = _Dfa(patterns)
    assert_equal(d.count, 1)
    return d.scan(input)


def _dfa_builds(patterns: List[String]) raises -> Bool:
    return _Dfa(patterns).count == 1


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


# --- Lane selection ---------------------------------------------------------


def test_mdfa_lane_builds() raises:
    var a_mdfa = _dfa_builds(["ERROR", "WARN", "timeout", "\\d+ms"])
    comptime A = RegexSet[["ERROR", "WARN", "timeout", "\\d+ms"]]
    comptime a_lit = A._use_index
    assert_true(a_mdfa)
    assert_false(a_lit)
    # Lazy quantifiers are semantics-free for all-match reporting.
    var b_mdfa = _dfa_builds(["a+?b", "c"])
    comptime B = RegexSet[["a+?b", "c"]]
    comptime b_selected = B._use_whole
    assert_true(b_mdfa)
    assert_true(b_selected)
    var c_mdfa = _dfa_builds(["(?m)^ab", "cd$"])
    assert_true(c_mdfa)


def test_word_boundaries_are_decided_in_the_automaton() raises:
    # At a transition the bytes on both sides are known, so `\\b` costs a
    # state per kind of byte before it and no more.
    comptime S = RegexSet[["\\b\\d+\\b", "[a-c]+"]]
    comptime s_whole = S._use_whole
    comptime s_pike = S._use_pike
    assert_true(s_whole)
    assert_false(s_pike)
    var db = S()
    assert_reports(
        db.scan("a1 22 3b 44"),
        [
            SetMatch(1, 1),
            SetMatch(0, 5),
            SetMatch(1, 8),
            SetMatch(0, 11),
        ],
        "word boundaries",
    )


def test_an_anchor_between_two_consumed_bytes() raises:
    # `(?m)a$\\nb` goes on behind the anchor; `a$b` never matches.
    assert_reports(
        _dfa_scan(["(?m)a$\\nb", "(?m)b$\\n^a"], "a\nb\na".as_bytes()),
        [SetMatch(0, 3), SetMatch(1, 5)],
        "eol continuation",
    )
    assert_reports(
        _dfa_scan(["a$b", "cd"], "a cd ab".as_bytes()),
        [SetMatch(1, 4)],
        "a$b never matches",
    )


def test_strict_vs_multiline_eol_at_trailing_newline() raises:
    # Strict $ holds only at end-of-input (no PCRE before-trailing-
    # newline match); (?m)$ also holds before every '\n'.
    var s_mdfa = _dfa_builds(["ab$", "(?m)ab$"])
    assert_true(s_mdfa)
    assert_reports(
        _dfa_scan(["ab$", "(?m)ab$"], "ab\nab\n".as_bytes()),
        [SetMatch(1, 2), SetMatch(1, 5)],
        "strict vs multiline $",
    )


def test_same_id_in_norm_and_eol_slices_dedups() raises:
    # `(?m)ab|b$` puts id 0 in BOTH the norm slice and the nl/end slice
    # at one position; the merged emit must collapse it.
    comptime S = RegexSet[["(?m)ab|b$"]]
    comptime s_mdfa = S._use_whole
    assert_true(s_mdfa)
    var db = RegexSet[["(?m)ab|b$"]]()
    assert_reports(
        db.scan("ab\nab"),
        [SetMatch(0, 2), SetMatch(0, 5)],
        "norm/eol same-id dedup",
    )


def test_mdfa_duplicate_patterns_distinct_ids() raises:
    var db = RegexSet[["a+", "a+"]]()
    assert_reports(
        db.scan("aa"),
        [SetMatch(0, 1), SetMatch(1, 1), SetMatch(0, 2), SetMatch(1, 2)],
        "mdfa duplicates",
    )


def test_caseless_charclass_and_scoped_flags() raises:
    # (?i) on a char class exercises the fold-at-use-site path against
    # the spliced union charset pool (MDFA lane: quantifier).
    var db = RegexSet[["(?i)[ab]+x", "y"]]()
    assert_reports(db.scan("ABx"), [SetMatch(0, 3)], "(?i)[ab]+x")
    # Scoped (?i:...) — the SCOPED_FLAGS node's repurposed charset_index
    # must survive the union pool remap; leading 'a' stays cased.
    var sdb = RegexSet[["a(?i:bc)", "z"]]()
    assert_reports(sdb.scan("aBC"), [SetMatch(0, 3)], "a(?i:bc) hit")
    assert_reports(sdb.scan("Abc"), List[SetMatch](), "a(?i:bc) miss")


def test_mdfa_high_bytes() raises:
    comptime HIGH_PATS: List[String] = ["[\\x80-\\xff]+", "a.b"]
    comptime S = RegexSet[HIGH_PATS]
    comptime s_mdfa = S._use_whole
    assert_true(s_mdfa)
    var db = RegexSet[HIGH_PATS]()
    var data: List[Byte] = [0x80, 0xFF]
    assert_reports(
        db.scan(Span(data)),
        [SetMatch(0, 1), SetMatch(0, 2)],
        "high-byte class",
    )
    var alphabet: List[Byte] = [97, 98, 0x80, 0xC3, 0xFF]
    for seed in [19, 47]:
        for n in [0, 8, 16, 17, 64, 130]:
            var rnd = _lcg_bytes(seed, n, alphabet)
            _assert_matches_pike[HIGH_PATS](
                rnd, String("mdfa high seed=", seed, " n=", n)
            )


def test_state_cap_overflow_leaves_only_the_member() raises:
    # `a[^b]{10}` needs ~2^10 states of its own and has no literal. It goes to
    # the bit-parallel NFA, and nothing else does (the digits are there for
    # their number: all of a set that is one word of that engine goes to it).
    comptime S = RegexSet[["a[^b]{10}", "[cd]+e", "[0-9]{60}[ce]"]]
    comptime s_whole = S._use_whole
    comptime s_parts = S._parts.count
    comptime s_res = S._use_res_bitnfa
    assert_false(s_whole)
    assert_equal(s_parts, 1)
    assert_true(s_res)
    var db = S()
    assert_reports(
        db.scan("cdeaccaccacca"),
        [SetMatch(1, 3)],
        "one byte short",
    )
    assert_reports(
        db.scan("cdeaccaccaccad"),
        [SetMatch(1, 3), SetMatch(0, 14)],
        "cap_overflow",
    )


def test_a_union_that_blows_up_is_split() raises:
    # Two members that double each other's states: apart they fit.
    var pats: List[String] = [
        "x[^y]*a[^y]{5}b",
        "p[^q]*c[^q]{4}[bd]",
        "[ab]b\\b",
        "\\d+",
        "[ab ]+$",
    ]
    # The first two and the others end at the same places, too.
    var one = _Dfa(pats, most=200)
    assert_equal(one.count, 0)
    var d = _Dfa(pats, most=200, split=True)
    assert_true(d.count > 1)
    assert_equal(len(d.rest), 0)
    var alphabet: List[Byte] = [120, 97, 98, 112, 99, 100, 32, 49]
    var quiet: List[Byte] = [46, 45]
    # Short inputs go through all automata side by side, in blocks of 128
    # bytes; the slice shows a read past the end.
    var lengths = [i for i in range(140)]
    lengths += [255, 256, 257, 300, 383, 384, 385, 700]
    for n in lengths:
        var text = _lcg_bytes(n + 3, n + 9, alphabet)
        if n >= 20:
            # Two of them at once.
            var both = "xpac1111b ".as_bytes()
            for i in range(10):
                text[9 + i] = both[i]
        if n % 3 == 0:
            # Next to nothing in the middle.
            var calm = _lcg_bytes(n, n + 9, quiet)
            for i in range(n // 4, n - n // 4):
                text[i] = calm[i]
        var data = List[Byte](Span(text)[9 - n % 9 : 9 - n % 9 + n])
        assert_reports(
            d.scan(data),
            set_pike_scan(d.nfa, Span(data)),
            String("split n=", n),
        )
    # Those that are too large alone do not keep the others from fitting.
    pats.append("a[^b]{12}")
    pats.append("[cd]+x")
    var some = _Dfa(pats, most=200, split=True)
    assert_equal(some.count, d.count)
    assert_equal(some.rest, [5])
    var none = _Dfa(["a[^b]{12}", "b[^c]{12}"], most=200, split=True)
    assert_equal(none.count, 0)
    assert_equal(len(none.rest), 2)


# --- Differential vs the tagged Pike reference ------------------------------


def _lcg_bytes(seed: Int, n: Int, alphabet: List[Byte]) -> List[Byte]:
    var out = List[Byte]()
    var x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(alphabet[x % len(alphabet)])
    return out^


def _assert_matches_pike[
    patterns: List[String]
](data: List[Byte], label: String) raises:
    var db = RegexSet[patterns]()
    var got = db.scan(Span(data))
    # The database already holds the materialized union NFA: rebuilding
    # it here elaborated the runtime parser + union builder into every
    # instantiation of this helper.
    ref unfa = db._nfa
    var expected = set_pike_scan(unfa, Span(data))
    assert_reports(got, expected, label)


def test_every_length_and_offset() raises:
    # Sets with every anchor, among them one whose walk can end (all `^`),
    # one that no guess of a lane meets again (three bytes at a time, and the
    # lanes start a multiple of eight apart), one with states
    # that skip, and one with the states a conditional leaves. Lengths around the first lanes and the vector widths, then
    # some of many rounds. The walk gets a slice, so that a read
    # past the end sees other bytes than it should.
    var sets: List[List[String]] = [
        ["\\b[ab]+\\b", "\\Ba", "\\b{start}b", "b\\b{end}", "(?m)^a", "(?m)a$"],
        ["^ab*", "^b+$", "^(?:a|b )*a$"],
        ["^(?:...)*b", "a$", "\\n"],
        ["\\db", "b\\d", "\\d$"],
        ["a*", "\\b", "$", "(?m)^"],
        ["(a)?b(?(1)1|_)", "[ab]+_"],
    ]
    var alphabet: List[Byte] = [97, 98, 32, 97, 98, 10, 95, 49, 200]
    var quiet: List[Byte] = [120, 121, 122, 32]
    for k in range(len(sets)):
        var d = _Dfa(sets[k], allow_empty=True)
        assert_equal(d.count, 1)
        var data = _lcg_bytes(77 + k, 9000, alphabet)
        # Every other stretch of 256 has only bytes that no pattern wants.
        var calm = _lcg_bytes(5 + k, 9000, quiet)
        for i in range(9000):
            if (i >> 8) & 1 != 0 or k == 2 and data[i] == 10:
                data[i] = calm[i]
        for n in range(131):
            for at in [0, 1, 250]:
                var part = Span(data)[at : at + n]
                assert_reports(
                    d.scan(part),
                    set_pike_scan(d.nfa, part),
                    String(k, " n=", n, " at=", at),
                )
        for n in [191, 192, 500, 1024, 4095, 4096, 4097, 5000, 8999]:
            var part = Span(data)[1 : 1 + n]
            assert_reports(
                d.scan(part),
                set_pike_scan(d.nfa, part),
                String(k, " n=", n),
            )


def test_differential_quantifiers_classes() raises:
    comptime PATS: List[String] = ["[a-c]+x", "ab{2,3}", "c.d", "x+"]
    var alphabet: List[Byte] = [97, 98, 99, 100, 120]  # a b c d x
    for seed in [1, 13, 77]:
        for n in [0, 1, 7, 15, 16, 17, 33, 64, 65, 250]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_matches_pike[PATS](
                data, String("quant seed=", seed, " n=", n)
            )


def test_differential_multiline_anchors() raises:
    comptime PATS: List[String] = ["(?m)^ab", "(?m)b$", "a$", "^a"]
    # a b newline
    var alphabet: List[Byte] = [97, 98, 10]
    for seed in [3, 29]:
        for n in [0, 1, 2, 8, 15, 16, 17, 40, 64, 65, 200]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_matches_pike[PATS](
                data, String("anchors seed=", seed, " n=", n)
            )


def test_differential_lazy_and_nested() raises:
    comptime PATS: List[String] = ["a+?b", "a(b|cd)e", "(?:ab)+"]
    var alphabet: List[Byte] = [97, 98, 99, 100, 101]
    for seed in [7, 51]:
        for n in [0, 5, 16, 17, 48, 64, 120]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_matches_pike[PATS](
                data, String("lazy seed=", seed, " n=", n)
            )


def test_differential_dotall_mixed() raises:
    comptime PATS: List[String] = ["(?s)a.b", "a.b", "\\d+"]
    var alphabet: List[Byte] = [97, 98, 10, 49, 50]  # a b \n 1 2
    for seed in [17]:
        for n in [0, 9, 16, 33, 64, 150]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_matches_pike[PATS](
                data, String("dotall seed=", seed, " n=", n)
            )


def test_states_that_skip() raises:
    # Sparse hits over long filler: the state between them loops on nearly
    # all bytes and is left by a class scan.
    var pats: List[String] = ["needle\\d", "wa+ldo"]
    var nfa = build_union_nfa(pats)
    var one = build_set_dfa(nfa, [0, 1], 2, 1000, 1 << 20)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(one.num_skips > 0)
    var d = _Dfa(pats)
    for n in [100, 1000, 4096]:
        var data = List[Byte](length=n, fill=122)
        # (The long one is empty for so long that a skip is broken off when
        # the scan may stop early.)
        for hit in range(7, n, 97 if n < 4096 else 3900):
            var word = "needle7 " if hit & 1 else "waaldo n"
            for j in range(min(8, n - hit)):
                data[hit + j] = word.as_bytes()[j]
        assert_reports(
            d.scan(data), set_pike_scan(nfa, Span(data)), String("n=", n)
        )


def test_differential_allow_empty_vacuous() raises:
    # Vacuous patterns report at every position on both lanes.
    comptime S = RegexSet[["a*b", "a*"], True]
    comptime s_mdfa = S._use_whole
    assert_true(s_mdfa)
    var db = RegexSet[["a*b", "a*"], True]()
    var unfa = build_union_nfa(["a*b", "a*"], True)
    var data: List[Byte] = [97, 97, 98, 99, 97]  # "aabca"
    assert_reports(
        db.scan(Span(data)),
        set_pike_scan(unfa, Span(data)),
        "allow_empty diff",
    )
    # Empty input: only the vacuous id reports, at position 0.
    assert_reports(db.scan(""), [SetMatch(1, 0)], "allow_empty empty input")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
