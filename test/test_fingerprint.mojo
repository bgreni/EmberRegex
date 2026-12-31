"""The start scans of fingerprint.mojo and gap.mojo: neither passes a start
the pattern matches at, or answers "none" ahead of one; and the verbs that
run on them and on the reverse walk of end_anchor.mojo."""

from emberregex import Regex
from emberregex.engine import _has_wide_loop, PREFIX_NEAR
from emberregex.end_anchor import build_end_plan
from emberregex.executor import heapbt_match
from emberregex.fingerprint import (
    _fp_check,
    _fp_far,
    _fp_short,
    _pick_test,
    FP_MAX_DENSITY,
    Fingerprint,
    alt_fingerprint,
    build_fingerprint,
    fingerprint_cost,
    fingerprint_find,
)
from emberregex.gap import (
    GapAt,
    GapPlan,
    build_gap_plan,
    build_gap_plans,
    gap_part_absent,
    gap_seek,
)
from emberregex.nfa import _build_static_nfa, split_cycle_flags
from emberregex.optimize import extract_alt_prefix
from emberregex.simd_kernels import (
    ByteBits,
    HAS_FAST_BYTE_SHUFFLE,
    bits_between,
    bits_of,
)
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _sweep[
    pattern: String,
    gap: Bool,
    word_start: Bool,
](alphabet: StaticString, planted: List[String]) raises:
    """Every length 0..190 and some of several blocks, starts across it,
    against the heap walk at each position the scan passed over."""
    comptime nfa_c = _build_static_nfa(pattern)
    comptime fp = build_fingerprint(nfa_c, word_start, not gap)
    comptime plan = build_gap_plan(nfa_c, split_cycle_flags(nfa_c), gap)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(plan.valid if gap else fp.valid, pattern)
        var nfa = materialize[nfa_c]()
        var ab = alphabet.as_bytes()
        var seed = UInt64(20261225)
        var found = 0
        for k in range(200):
            var n = k if k < 191 else 90 * (k - 188) + k % 7
            for _ in range(4):
                # Exactly `n` bytes on the heap.
                var text = List[Byte](capacity=n)
                for _ in range(n):
                    text.append(ab[_next(seed) % len(ab)])
                if n > 0:
                    for _ in range(_next(seed) % 3):
                        var w = planted[_next(seed) % len(planted)].as_bytes()
                        var at = _next(seed) % n
                        for i in range(len(w)):
                            if at + i < n:
                                text[at + i] = w[i]
                var input = Span(text)
                var start = 0 if n == 0 else _next(seed) % min(n, 9)
                var state = GapAt()
                while start <= n:
                    var r: Int
                    comptime if gap:
                        r = gap_seek[plan=plan](input, start, state)
                        var fresh = GapAt()
                        if gap_part_absent[plan=plan](input, start, fresh):
                            # (It may know better than a candidate.) No
                            # match from here on, then.
                            r = -1
                    else:
                        r = fingerprint_find[fp=fp](input, start)
                    var stop = n + 1 if r < 0 else r
                    var slots = Array[Int, 0](uninitialized=True)
                    for q in range(start, stop):
                        assert_true(
                            heapbt_match(nfa, input, nfa.start, q, slots) < 0,
                            String(pattern, ": passed the match at ", q),
                        )
                    if r < 0:
                        break
                    assert_true(r >= start and r + fp.min_len <= n)
                    found += 1
                    start = r + 1
        assert_true(found > 80, String(pattern, ": ", found, " candidates"))


def test_exact_offsets() raises:
    _sweep["[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}", False, False](
        "0a-9f-3 g", ["01234567-89ab-cdef", "0123456-789ab-cdef"]
    )
    # Near misses: the scan falls back to more offsets.
    _sweep["\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d", False, False](
        "0123456789", ["2025-12-17T22:00", "2025-12-17 22:00", "2025-12-17"]
    )
    # The rarest set is 40 offsets in; the check has two blocks.
    _sweep["[a-q][^u-z]{40}#[0-9]", False, False](
        "abcuqz", ["a", "abcabcabcabcabcabcabcabcabcabcabcabcabcabc#1", "#1"]
    )


def test_far_byte() raises:
    """Text full of near misses: `_fp_far` goes to the byte that they lack,
    or finds that there is none."""
    comptime P = "\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d"
    comptime fp = build_fingerprint(_build_static_nfa(P))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var seed = UInt64(9)
        for n in range(1, 260, 3):
            var text = "2025-12-17 22:00 " * (n // 2)
            assert_equal(fingerprint_find[fp=fp](text.as_bytes(), 0), -1)
            var want = List[Int]()
            # (More misses than one look near by covers, or a few.)
            for _ in range(1 + _next(seed) % 3):
                want.append(text.byte_length())
                text += "2025-12-17T22:00 T, T " + "2025-12-17 22:00 " * (
                    _next(seed) % (4 * n)
                )
            var at = -1
            for w in want:
                at = fingerprint_find[fp=fp](text.as_bytes(), at + 1)
                assert_equal(at, w)
            assert_equal(fingerprint_find[fp=fp](text.as_bytes(), at + 1), -1)

        # (That one tests the `T` from the start. Here it is one of the
        # offsets that the scan changes over to.)
        comptime late = build_fingerprint(
            _build_static_nfa("\\d{4}-\\d\\d-\\d\\dT\\d\\d:\\d\\d:\\d\\d")
        )
        var late_v = materialize[late]()
        var late_p = Pointer(to=late_v)
        for n in range(1, 260, 3):
            var text = "2025-12-17 22:00:11 " * (n // 2)
            assert_equal(_fp_far(text.as_bytes(), 0, late_p), -1)
            var want = List[Int]()
            for _ in range(1 + _next(seed) % 3):
                want.append(text.byte_length())
                text += "2025-12-17T22:00:11 " + "2025-12-17 22:00:11 " * (
                    _next(seed) % (4 * n)
                )
            var at = -1
            for w in want:
                at = _fp_far(text.as_bytes(), at + 1, late_p)
                assert_equal(at, w)
            assert_equal(_fp_far(text.as_bytes(), at + 1, late_p), -1)


def test_checked_plan() raises:
    """An offset that is not rare is a plan where the check behind it says
    enough (`fingerprint_cost`), and gives way to an anchor that says more."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var takes: List[Tuple[String, Bool]] = [
            ("(?:[A-Z][a-z]+\\s*){10,100}", True),
            ("(?:[A-Z][a-z]+ ){5,}", True),
            # Of two bytes, or of any but one: the check decides nothing.
            ("[A-Z]+[a-z]", False),
            ("[A-Z][^.]{30,}\\.", False),
        ]
        for pattern, want in takes:
            var fp = build_fingerprint(_build_static_nfa(pattern))
            assert_true(fp.density > FP_MAX_DENSITY, pattern)
            assert_equal(fingerprint_cost(fp) < 1.0, want, pattern)
    comptime L = Regex["(?:[A-Z][a-z]+\\s*){10,100}"]
    comptime G = Regex["[A-Z][a-z]+(?: [A-Z][a-z]+){3}"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(L._use_lazy_lf and L._use_fp)
        assert_true(G._use_gap and not G._use_fp)
    var re = L()
    var pieces: List[String] = ["Ab", "Bcd ", "One Two ", " ", "x", "Q", "1"]
    var seed = UInt64(3)
    for n in range(1, 700, 11):
        var t = String()
        while t.byte_length() < n:
            t += pieces[_next(seed) % (7 if n % 3 == 0 else 5)]
        var got = re.search(t)
        var want = re._pike_search(t, 0)
        assert_equal(got.matched, want.matched)
        assert_equal(got.start, want.start)
        assert_equal(got.end, want.end)


def test_branches() raises:
    """The candidate check asks a leading alternation's branches apart: a
    mixture of them passes the sets of all of them together."""
    comptime P = "agg[act]taaa|ttta[agt]cct"
    comptime fp = build_fingerprint(_build_static_nfa(P))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(fp.branches, 2)
        assert_equal(
            fingerprint_find[fp=fp](
                "cc tggcgcca agga  aagtactaa".as_bytes(), 0
            ),
            -1,
        )
    _sweep[P, False, False](
        "acgt", ["aggataaa", "tttagcct", "aggagcct", "tttataaa"]
    )
    # More of them, and each of a few letters: `one of otfsen, then one of
    # nwhoie` is every tenth byte of a text. The scan tests them apart, nine
    # in eight groups; there the plan is one, and with a single test for all it
    # is not.
    comptime N = "\\B(?:one|two|three|four|five|six|seven|eight|nine)\\B"
    comptime many = build_fingerprint(_build_static_nfa(N))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(many.buckets > 1 and many.density < 0.002)
        assert_true(Regex[N]._use_fp)
        assert_true(Regex["\\bfor\\b|\\bif\\b|\\breturn\\b"]._use_fp)
        # What says enough as one keeps the cheaper test.
        assert_equal(Regex["\\bcat\\b|\\bdog\\b"]._fp.buckets, 0)
    _sweep[N, False, False](
        "onetwhrfuivsxg ", ["xonex", "sixty", "atwos", "xseveni", "enines"]
    )


def test_in_place_of_teddy() raises:
    """The patterns whose literals are looked for by a fingerprint, and the
    seam: Teddy has the first bytes ahead, and a literal lies across it."""
    var takes: List[Tuple[String, Bool]] = [
        ("agg[act]taaa|ttta[agt]cct", True),
        ("Huck[a-zA-Z]+|Saw[a-zA-Z]+", True),
        # Not enough to gain over a scan for one byte of each.
        ("Sher[a-z]+|Hol[a-z]+", False),
        # A rare byte that is not one in the text that has it.
        ("(?iu)Шерлок Холмс", True),
        # One byte that is rarer than any two sets.
        ("(?:GET|POST|PUT|HEAD) /\\S*", False),
        # Nothing more is known than the literals.
        ("(?:the|was|before) (\\w+)", False),
    ]
    for pattern, want in takes:
        var nfa = _build_static_nfa(pattern)
        var fp = alt_fingerprint(nfa, extract_alt_prefix(nfa))
        assert_equal(fp.valid, want and HAS_FAST_BYTE_SHUFFLE, pattern)
    comptime R = Regex["agg[act]taaa|ttta[agt]cct"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._prefix_fp.valid)
    var re = R()
    for at in range(PREFIX_NEAR - 12, PREFIX_NEAR + 4):
        var text = "c" * at
        text += "tttagcct" + "agggtaaa ggttta" * 200
        var m = re.search(text)
        assert_equal(m.start, at)
        assert_equal(re.count(text), 1)
        assert_equal(re.search(text, at).start, at)
        assert_false(re.search(text, at + 1).matched)
        # A literal in Teddy's part that the check turns down.
        assert_equal(re.search("agggcccc" + text).start, at + 8)


def test_wide_loops() raises:
    """Whose matches are long: those keep the lane's own first attempt."""
    for p, want in [
        (">[^\\n]*\\n|\\n", True),
        ("[-+]?\\d+(?:\\.\\d+)?%?", False),
        ("[^,]x|a", False),
    ]:
        var nfa = _build_static_nfa(p)
        assert_equal(_has_wide_loop(nfa, split_cycle_flags(nfa)), want, p)


def test_word_start() raises:
    _sweep["\\b[A-Z][0-9][A-Z]\\b", False, True](
        "A1B x", ["A1B", " A1B ", "xA1B"]
    )


def test_gaps() raises:
    # The word before a literal, a line before one, a bounded gap, and a
    # class instead of a literal.
    _sweep["[a-c]+xyz", True, False]("abcx .", ["abxyz", "xyz", "cxyz"])
    _sweep["(?m)^[ ]*#.*?kod[:=]", True, False](
        "# k\n:", ["#kod:", "\n # x kod=", "kod:"]
    )
    _sweep["[a-d ]{2,9}Q[0-9]", True, False]("abcd Q", ["Q1", "ab Q7", "aQ3"])
    _sweep["\\b[a-z]+[0-9]\\b", True, False](
        "abcdefghij .-", ["a1", "7", "zz9", "a1b"]
    )
    # Two ways to the anchor, of 1 and of 4 bytes, one of them a loop's.
    _sweep["(?:[ab]+|c...)~(?:x|yy)", True, False](
        "abc.~", ["ab~x", "c...~yy", "~x"]
    )


def _holds(fp: Fingerprint, k: Int, b: UInt8) -> Bool:
    """The compare of the `k`-th tested offset."""
    if (fp.few >> k) & 1 != 0:
        return b == fp.low[k] or b == fp.width[k] or b == fp.mask[k]
    if (fp.plain >> k) & 1 != 0:
        return (b | fp.mask[k]) - fp.low[k] <= fp.width[k]
    return True


def test_set_tests() raises:
    """The compares that know a set, on all 256 bytes, and the sets that have
    none."""
    comptime letters = bits_between(65, 90) | bits_between(97, 122)
    var sets: List[Tuple[ByteBits, Bool]] = [
        (bits_of([45]), True),
        (bits_of([45, 120, 200]), True),
        (bits_of([98, 103]), True),
        (bits_of([75, 107]), True),
        (bits_between(48, 57), True),
        (bits_between(250, 255), True),
        (bits_between(0, 255), True),
        (letters, True),
        # Not letters, although 32 apart.
        (bits_between(60, 70) | bits_between(92, 102), False),
        (letters | bits_of([95]), False),
        (bits_of([0, 32, 64, 96, 97]), False),
    ]
    var seed = UInt64(5)
    for _ in range(300):
        var a = _next(seed) % 256
        var b = _next(seed) % 256
        sets.append((bits_of([a, b, _next(seed) % 256]), True))
        var mask = 1 << (_next(seed) % 8)
        var last = min(255, a + b % 9)
        sets.append(
            (
                bits_between(a, last) | bits_between(a ^ mask, last ^ mask),
                False,
            ) if a
            ^ mask
            <= last ^ mask else (bits_between(min(a, b), max(a, b)), True)
        )
    for set, want in sets:
        var fp = Fingerprint()
        var got = _pick_test(fp, 1, set)
        assert_true(got or not want)
        for b in range(256 if got else 0):
            assert_equal(_holds(fp, 1, UInt8(b)), _in(set, UInt8(b)))


def test_what_a_plan_starts_from() raises:
    """Anchors behind an optional part, more of them than are kept, plans
    for a pattern that has the start from another scan, and none at all."""

    def show(p: String, absent: Bool = False, on: Bool = True) raises -> String:
        var nfa = _build_static_nfa(p)
        var cyc = split_cycle_flags(nfa)
        var plans = build_gap_plans(nfa, cyc, on, absent=absent)
        var plan = plans.first
        if not plan.valid:
            return "no"
        var out = String(plan.min_off, "..", plan.max_off)
        if plans.other.valid:
            out += String(" and ", plans.other.min_off)
        return out^

    comptime if HAS_FAST_BYTE_SHUFFLE:
        # A loop ahead of the anchor: no longest way to it. The second one
        # is behind twenty `a` at the least.
        assert_equal(show("(a+){20}[xy]"), "2..-1 and 20")
        assert_equal(show("\\wq+z"), "1..1")
        # Of the ways ahead of it the longest counts, while it is short.
        assert_equal(show("(a|b|ab){1,4}x"), "1..8")
        assert_equal(show("(a|b|ab){1,40}x"), "1..-1")
        assert_equal(show("\\>ab(?=c)z"), "1..1")
        # One byte is left to the search for the required byte.
        assert_equal(show("(?m)\\S[=B]", True), "no")
        assert_equal(show("(?m)\\S[=B]c", True), "1..1")
        assert_equal(show("[a-c]+xyz", False, False), "no")
    # What is no plan costs an attempt at every byte.
    assert_equal(fingerprint_cost(Fingerprint()), 1.0)
    # An empty match: no byte to look for.
    for p in ["(?m)^$", "(?:b|\\w|)(?=ab)$"]:
        assert_false(build_fingerprint(_build_static_nfa(p)).valid, p)
    assert_false(
        build_fingerprint(_build_static_nfa("a-b"), False, False).valid
    )


def test_gap_in_stretches() raises:
    """A word and then blanks: the way back from the anchor goes over the
    blanks and stops where the word begins, unless a loop leads from the
    blanks back to the words."""

    def _plan(p: String) raises -> GapPlan:
        var nfa = _build_static_nfa(p)
        return build_gap_plan(nfa, split_cycle_flags(nfa), True)

    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime nfa = _build_static_nfa("[a-z]+ +xyz")
        comptime plan = build_gap_plan(nfa, split_cycle_flags(nfa), True)
        var at = GapAt()
        assert_equal(gap_seek[plan=plan]("aa bb  xyz".as_bytes(), 0, at), 3)
        assert_true(plan.near.ne(0).reduce_or())
        var loops = _plan("(?:[a-z]+ +)+xyz")
        assert_true(loops.valid)
        assert_false(loops.near.ne(0).reduce_or())
        # The blank leaves the start in the word but is everywhere: not the
        # anchor. What it leaves open is still a sign that nothing matches.
        assert_true(_plan("(\\w)\\w* \\1\\w*mes").valid)
        # One loop ahead of the anchor bounds the start, unless there is a way
        # round it: that one began 40 bytes ahead, not 3.
        var one = _plan("(?s).{1,3}\\s+.{0,2}foo")
        assert_equal((one.ahead, one.behind), (3, 2))
        for p in ["(?s)(?:.{1,3}\\s+|.{40})foo", "(?s).{1,3}(?:.\\s*)?.foo"]:
            assert_true(_plan(p).valid and _plan(p).behind < 0, p)
    _sweep["(?<!-)[a-c]+ +[0-9]?xyz", True, False](
        "abc- x", ["abc xyz", "-a  1xyz", "xyz", " xyz"]
    )
    _sweep["(?:[a-c]+ +)+xyz", True, False](
        "abc x", ["abc xyz", "a  xyz", "xyz", " xyz"]
    )


def test_concedes() raises:
    """A scan whose candidates keep failing its own check stops, with
    everything before that position ruled out."""
    comptime fp = build_fingerprint(_build_static_nfa("[0-9]{12}[a-z][0-9]{3}"))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var text = "7" * 3000 + "123456789012a345"
        var conceded = 0
        var start = 0
        while True:
            var r = fingerprint_find[fp=fp, concede=True](
                text.as_bytes(), start
            )
            var want = fingerprint_find[fp=fp](text.as_bytes(), start)
            if r >= -1:
                assert_equal(r, want)
                break
            conceded += 1
            assert_true(-2 - r > start and want >= -2 - r)
            start = -2 - r
        assert_true(conceded > 0)
        # Not where a candidate in a while fails.
        assert_equal(
            fingerprint_find[fp=fp, concede=True](
                (("a" * 100 + "1234567890123") * 90).as_bytes(), 0
            ),
            -1,
        )
        # Nor does a gap plan's scan go on with such a one, and it is not
        # asked whether the part is there.
        comptime nfa = _build_static_nfa("[a-z ]*[0-9]{12}[a-z][0-9]{3}")
        comptime plan = build_gap_plan(nfa, split_cycle_flags(nfa), True)
        var at = GapAt()
        assert_equal(gap_seek[plan=plan](text.as_bytes(), 0, at), -2)
        assert_true(at.credit < 0)
        at = GapAt()
        assert_false(gap_part_absent[plan=plan](text.as_bytes(), 0, at))
        assert_equal(at.lo, Int.max)


def test_second_anchor() raises:
    """Lines that all have the first anchor, and none the second: the scan
    asks for that one when the first has stopped paying."""
    comptime P = "(?m)^(\\w+) \\d\\d:\\d\\d ([a-z]+): (.*)$"
    comptime nfa = _build_static_nfa(P)
    comptime plans = build_gap_plans(nfa, split_cycle_flags(nfa), True)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(plans.first.valid)
        assert_true(plans.other.valid)
        assert_true(Regex[P]._use_gap)
        var re = Regex[P]()
        var text = "Jan 12:34 cron started\n" * 200
        assert_false(re.is_match(text))
        assert_equal(re.count(text), 0)
        text += "Feb 12:35 cron: done\n"
        assert_equal(re.count(text), 1)
        var m = re.search(text)
        assert_equal(m.start, 4600)
        assert_equal(m.group_str(text, 3), "done")


def test_credit() raises:
    """What `GapAt.credit` allows: spent it stays spent, but where the lane
    asks again further on, each time twice as far."""
    var at = GapAt()
    for _ in range(100):
        at.earn(1000, 32)
    var left = at.credit
    while at.credit >= 0:
        at.earn(1, 33)
    assert_true(left > 1000 and left < 10000)
    at.earn(10000, 0)
    assert_true(at.credit < 0)
    var asked = 0
    var pos = 0
    at.pause(0)
    while pos < 1 << 20:
        if at.on(pos):
            asked += 1
            at.pause(pos)
        pos += 1
    assert_true(5 < asked < 12)


def test_window_on_the_lazy_lane() raises:
    """`_llf_try`: the backtracker at the plan's candidates, the automaton
    where they stand too close, and the backtracker again behind that."""
    comptime R = Regex["[A-Za-z]{4}\\s+[^z]{0,60}Yield[^z]{0,50}\\s[A-Z][a-z]"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_lazy_lf and R._use_plan and R._llf_tries)
        assert_true(R._gap.behind >= 0)
    var re = R()
    var near = "word Yield 1 2 3 z "  # a candidate that fails
    var far = "z nothing here but some prose " * 40
    var text = (
        near * 300 + far * 8 + "z abcd one Yield of  Xy z" + far + near * 9
    )
    var hit = 300 * near.byte_length() + 8 * far.byte_length() + 2
    var m = re.search(text)
    assert_equal(m.start, hit)
    assert_equal(m.end, hit + 21)
    assert_equal(re.count(text), 1)
    assert_true(re.is_match(text))
    assert_false(re.is_match(text.as_bytes()[: hit + 20]))
    # Its credit is spent and earned again.
    var gap = GapAt()
    var walk_from = re._llf_next(text.as_bytes(), text.byte_length(), 0, gap)
    assert_equal(walk_from, 0)
    var seed = UInt64(77)
    var pieces: List[String] = ["Yield", " ab", "cd ", " Xy", "z", " Q", "e  "]
    for n in range(100, 700, 9):
        var t = String()
        while t.byte_length() < n:
            t += pieces[_next(seed) % len(pieces)]
        var at = 0
        while True:
            var want = re._pike_search(t, at)
            var got = re.search(t, at)
            assert_equal(got.matched, want.matched)
            assert_equal(re.is_match(t, at), want.matched)
            if not want.matched:
                break
            assert_equal(got.start, want.start)
            assert_equal(got.end, want.end)
            at = want.end


def test_near() raises:
    """`GapAt.near`: one look per match, and fewer matches that get one
    while it finds nothing."""
    var at = GapAt()
    var looks = 0
    for _ in range(1000):
        if at.near_now():
            looks += 1
            at.near = 1
            # That candidate failed.
            assert_false(at.near_now())
        assert_false(at.near_now())
        at.matched()
    assert_true(looks > 10 and looks < 40)
    looks = 0
    for _ in range(1000):
        if at.near_now():
            looks += 1
            at.near = 1
        at.matched()
    assert_true(looks > 800)


def _hit(fp: Fingerprint, text: List[Byte], at: Int) -> Bool:
    """Whether the plan lets a candidate at `at` through: the compares, and then
    the tables and the check."""
    if at < 0 or at + fp.min_len > len(text):
        return False
    for k in range(fp.n + fp.more):
        if not _holds(fp, k, text[at + Int(fp.off[k])]):
            return False
    var groups = UInt8(0xFF)
    for k in range(fp.buckets):
        var b = Int(text[at + Int(fp.b_off[k])])
        groups &= fp.b_lo[16 * k + (b & 15)] & fp.b_hi[16 * k + (b >> 4)]
    if groups == 0:
        return False
    return _fp_short(Span(text), at, at + 1, Pointer(to=fp)) == at


def test_plans_hold_for_every_match() raises:
    # The builders over many patterns, at run time: a match has the
    # fingerprint at its start, and the gap plan's part as far on as the plan
    # says, with none but the plan's bytes on the way.
    var cases = [
        # More branches than the check asks apart, of several lengths and
        # shapes.
        (
            "(?:alpha|bravo|carbon|delta9|echo|fox|golf|hotel|indigo|jul1et)",
            "alpha bravo carbon delta9 echo fox golf hotel indigo jul1et",
        ),
        (
            "(?:[Jj]an|[Ff]eb|[Mm]ar|[Aa]pr|May|Jun|Jul|Aug|Sep|Oct) [0-9]",
            "jan 1 Feb 2 mar 3 Apr 4 May 5 Oct 9 oct 1",
        ),
        ("(?:ab?c|[x-z]{2,3})[0-9][^a-z]", "ac1- abc2= xy3. zzz4\n xyz5A"),
        ("(?i:needle|thread)[a-f]", "NEEDLEa ThReAdF needlez"),
        ("(?:[^a-z][0-9]|..)(?:Q|\\d{3})[-+]", "a1Q- xy123+ .9Q+"),
        ("[0-9]{4}-[0-9]{2}(?:-[0-9]{2})?#", "2025-12-26# 1999-01#"),
        # Gaps: bounded ones of every kind of state, loops, two stretches.
        ("[a-z]{1,6}(?:=|:=)[0-9]", "abc=1 a:=2 abcdef=3 abcdefgh:=4"),
        ("(?:a|bc?d|[e-g]{3})@(?:x|\\S\\S)", "a@x bd@yy bcd@x efg@zz ef@x"),
        ("([a-c]+) ?\\1#", "ab ab# aa# cc#"),
        ("\\w+\\s+Holmes", "Mr  Holmes Sherlock\n Holmes"),
        ("\\b[a-z]+(?:-[a-z]+)*%$", "ab-cd% x% a-b-c%"),
        ("(?m)^[^\\n]*?[A-Z]{2}~", "\nabc AB~ XY~\nQZ~"),
        # Anchored at an alternation, one with a branch that starts there...
        (
            "(?:Tom|Huck).{1,4}(?:saw|row)|(?:saw|row).{1,4}(?:Tom|Huck)",
            "Tom saw Huck row Tom Huck saw",
        ),
        # ...and one loop in the gap, with bytes on either side of it.
        (
            "[A-Za-z]{2,4}\\s+[^z]{0,5}Yield[^z]{0,4}\\s+[A-Z][a-z]",
            "abcde   uv Yield w  Xy ab Yieldx Az",
        ),
        # A lazy one; a loop of two bytes, and two loops, which bound nothing.
        ("[A-Z][a-z]+?[0-9]{0,3}@@x", "Ab12@@x Cd@@x Qe1@@x"),
        ("(?:ab)+.{0,5}@@x", "ababz@@x ab@@x aab-@@x"),
        # Longer than the block that the check reads: it asks for the last
        # bytes too.
        ("#[ab]{33}[x-z]=", "#" + "ab" * 16 + "ay= #" + "b" * 33 + "z= "),
        # More sets than the nibble tables have room for.
        (
            "[a2Z~][bx3!][c=4Q][dR5-][eS6,][f<U7]",
            "abcdef 2x=RSU ~!Q-,< Z345e7",
        ),
        ("[a-z]+[0-9]+.{0,3}@@x", "ab12-@@x c3@@x d44==@@x"),
    ]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var seed = UInt64(20261226)
        for case_ in cases:
            var pattern = String(case_[0])
            var words = String(case_[1])
            var nfa = _build_static_nfa(pattern)
            var fp = build_fingerprint(nfa)
            var gap = build_gap_plan(nfa, split_cycle_flags(nfa), True)
            assert_true(fp.valid or gap.valid, pattern)
            assert_true(fp.buckets > 0 or "alpha" not in pattern, pattern)
            var pool = words.as_bytes()
            var matches = 0
            for _ in range(150):
                # Pieces of the words, some with a byte replaced.
                var text = List[Byte]()
                while len(text) < 100:
                    var from_ = _next(seed) % len(pool)
                    for i in range(from_, min(len(pool), from_ + 80)):
                        text.append(pool[i])
                    if _next(seed) % 3 == 0:
                        text[len(text) - 1] = pool[_next(seed) % len(pool)]
                var slots = Array[Int, 2](fill=-1)
                for q in range(len(text)):
                    if heapbt_match(nfa, Span(text), nfa.start, q, slots) < 0:
                        continue
                    matches += 1
                    var at = String(pattern, " at ", q)
                    assert_true(not fp.valid or _hit(fp, text, q), at)
                    var plan = Pointer(to=fp)
                    assert_true(
                        not fp.valid or _fp_check(Span(text), q, plan), at
                    )
                    if not gap.valid:
                        continue
                    var ok = False
                    var p = q
                    while not ok and p < len(text):
                        var off = p - q
                        ok = (
                            off >= gap.min_off
                            and (gap.max_off < 0 or off <= gap.max_off)
                            and _hit(gap.fp, text, p - 1)
                        )
                        if ok and gap.behind >= 0:
                            # The loop's run ends close to the anchor, and
                            # begins at most `ahead` behind the start.
                            var e = max(p - 1 - gap.behind, 0)
                            while e > 0 and _in(gap.run, text[e - 1]):
                                e -= 1
                            ok = q >= e - gap.ahead
                        var b = Int(text[p])
                        var set = gap.inside | gap.near
                        p += 1
                        if (set[b >> 6] >> UInt64(b & 63)) & 1 == 0:
                            break
                    assert_true(ok, String("gap: ", at))
            assert_true(matches > 40, String(pattern, ": ", matches))


def _in(set: SIMD[DType.uint64, 4], b: Byte) -> Bool:
    return (set[Int(b) >> 6] >> UInt64(b & 63)) & 1 != 0


def test_no_fingerprint() raises:
    # A match of one byte, sets that are everywhere, a start that is
    # nothing but lookahead text.
    comptime one = build_fingerprint(_build_static_nfa("[a-f]x?"))
    comptime wide = build_fingerprint(_build_static_nfa("[a-z ]{8}"))
    assert_false(one.valid)
    assert_false(wide.valid)


def test_lane() raises:
    """The lanes the prefilter serves, and those that keep their own."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        # Capture-free: attempts on the classic table.
        assert_true(Regex["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"]._fp_attempts)
        # A pivot byte at an unknown distance is not a fingerprint.
        assert_false(Regex["[a-z.]+@[a-z.]+"]._use_fp)
        # A literal prefix keeps its scanner.
        assert_false(Regex["ab[0-9]-[0-9]"]._use_fp)


def test_from_the_end() raises:
    """`$` and `(?m)$`: matches at the end, none there, a walk that runs
    into its limit, and captures."""
    var re = Regex["([a-z]+) *$"]()
    assert_equal(Regex["([a-z]+) *$"]._use_end, HAS_FAST_BYTE_SHUFFLE)
    assert_true(Regex["([a-z]+) *$"]._end_min_rest < 300)
    var text = String("1") * 300
    assert_false(re.is_match(text))
    text += "abc  "
    var m = re.search(text)
    assert_equal(m.start, 300)
    assert_equal(m.end, 305)
    assert_equal(m.group_str(text, 1), "abc")
    text = "7" + String("a") * 1000
    assert_equal(re.search(text).start, 1)
    assert_equal(re.count(text), 1)

    var blanks = Regex["(?m)[a-d][ \t]+$"]()
    assert_equal(Regex["(?m)[a-d][ \t]+$"]._use_end, HAS_FAST_BYTE_SHUFFLE)
    assert_equal(
        blanks.replace("a \na b \t\n\nc  d\nc\t", "<>"),
        "<>\na <>\n\nc  d\n<>",
    )
    assert_equal(blanks.count("a b c" * 60), 0)
    # A last byte so rare that it is looked for alone, at every distance
    # from the end: a hit need not have the newline behind it.
    comptime Marks = Regex["(?m)(?:[#~]x)?[#~]+$"]
    var marks = Marks()
    assert_equal(Marks._use_end, HAS_FAST_BYTE_SHUFFLE)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(Marks._end.fp.n, 1)
    for n in range(130):
        var line = String("m") * n + "## #~"
        for tail in ["", "\n", "\nmm# m"]:
            assert_equal(marks.search(line + tail).start, n + 3)
    # Its literal prefix is a better scan, and so are the class-run masks.
    assert_false(Regex["(?m)[ \t]+$"]._use_end)
    assert_false(Regex["(?m)é+$"]._use_end)
    # Not with a match that crosses lines, or can be empty.
    assert_false(Regex["(?m)\\s+$"]._use_end)
    # Nor what the reverse automaton does not know: it would step over a
    # backreference as if it took no bytes.
    comptime backref = _build_static_nfa("([a-z])\\1$")
    comptime ahead = _build_static_nfa("(?=a)[a-z]b$")
    comptime kinds = (
        build_end_plan(backref, True).kind.code(),
        build_end_plan(ahead, True).kind.code(),
    )
    assert_equal(kinds[0], -1)
    assert_equal(kinds[1], -1)


def test_attempts() raises:
    """`_plan_next_match`: matches behind failed candidates, dense ones, one
    whose leftmost-first end is not the longest, and none."""
    comptime R = Regex["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"]
    var re = R()
    var text = String()
    for _ in range(300):
        text += "K1A 0C "
    text += "K1A 0C9 M5V3L9M5V 3L9"
    var got = re.findall(text)
    assert_equal(len(got), 3)
    assert_equal(got[0], "K1A 0C9")
    assert_equal(got[1], "M5V3L9")
    assert_equal(got[2], "M5V 3L9")
    assert_equal(re.search(text).start, 2100)
    assert_true(re.is_match(text))
    assert_false(re.is_match(text.as_bytes()[:2100]))


def test_plan_scan() raises:
    """`_plan_scan`. Behind the dot of `b.9@` it is back in its start state
    with the match still alive, and the plan's next candidate is not where
    that one begins."""
    comptime R = Regex["\\w+(?:\\.\\w+)*@[a-z]+\\.(?:com|org)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap and R._plan_stops[0] >= 0)
    var re = R()
    for n in range(100):
        # On either side of the length from which the plan is asked.
        var text = "rg@b.9@x.com, a@b" + " " * (2 * n)
        var m = re.search(text)
        assert_equal(m.start, 3)
        assert_equal(m.end, 12)
        assert_equal(re.count(text), 1)
        assert_true(re.is_match(text))


def test_lane_makes_the_attempt() raises:
    """`_plan_lane` on a lane whose attempts are the backtracker's: the one
    close by, what follows when it fails, and a match that the plan found."""
    comptime R = Regex["((\\w+)(-(\\w+))*)@(\\w+)"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap and R._lf_anchored_sbt)
        assert_true(R._plan_min_rest < 130)
    var re = R()
    var pieces: List[String] = ["ab", "-", " ", "x-y@z", "@", "; ", "one two "]
    var seed = UInt64(5)
    for n in range(130, 420, 7):
        var text = String()
        while text.byte_length() < n:
            text += pieces[_next(seed) % len(pieces)]
        var at = 0
        while True:
            var want = re._pike_search(text, at)
            var got = re.search(text, at)
            assert_equal(got.matched, want.matched)
            if not want.matched:
                break
            assert_equal(got.start, want.start)
            assert_equal(got.end, want.end)
            for k in range(1, 6):
                assert_equal(got.group_str(text, k), want.group_str(text, k))
            at = want.end


def test_blank_line_is_a_start() raises:
    """`_plan_near` under `(?m)^`: a match that begins at a blank line, right
    where the search does."""
    comptime R = Regex["(?m)^\\s*#.*?kod"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_gap)
    var re = R()
    var text = "xx\n\n\n\n# a kod" + "abc " * 600
    for at in range(3, 7):
        assert_equal(re.search(text, at).start, at)
    assert_equal(re.search(text).start, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
