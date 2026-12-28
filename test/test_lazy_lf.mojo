"""The leftmost-first lazy DFA (lazy_lf.mojo): the search-family verbs of
DFA patterns whose comptime tables overflowed.

Both patterns carry the `(?:a|b)*a(?:a|b){12}` window (~2^13 classic
states, past EDFA_STATE_CAP), so they cannot ride an eager table; each
test pins the lane before asserting behaviour. The cache regimes (clear,
give up) are pinned in test_lazy_dfa_cache.mojo.
"""

from emberregex import Regex
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.lazy_lf import (
    LazyLF,
    LLF_FRESH_TAG,
    LLF_ID_MASK,
    LLF_JUMP_PROBATION,
    LLF_MATCH_TAG,
    LLF_ROW_BYTES,
    has_anchor,
    lazy_eligible,
)
from emberregex.nfa import NFA, _build_static_nfa
from std.testing import assert_equal, assert_false, assert_true, TestSuite


# An overflowing alternative beside two overlapping short ones: priority
# (`x` before `xy`), the unanchored restart, and the reverse start walk.
comptime PRIO = "(?:a|b)*a(?:a|b){12}z|x|xy"
# A literal prefix: the walk leaves the bare restart state through the
# filter-prefix scanner instead of stepping the bytes in between.
comptime PREFIX = "hello(?:a|b)*a(?:a|b){12}"


def test_lanes() raises:
    comptime P = Regex[PRIO]
    assert_true(P._use_lazy_lf)
    assert_false(P._use_scan_filter)
    comptime Q = Regex[PREFIX]
    assert_true(Q._use_lazy_lf)
    assert_true(Q._use_scan_filter)


def test_leftmost_first_priority_and_start() raises:
    # Python: re.finditer(PRIO, 'xy') -> [(0, 1)] (not the longer `xy`);
    # 'cxyz' -> [(1, 2)]; the window alternative -> [(0, 26)].
    var re = Regex[PRIO]()
    var a = re.search("xy")
    assert_true(a.matched)
    assert_equal(a.start, 0)
    assert_equal(a.end, 1)
    var b = re.finditer("cxyz")
    assert_equal(len(b), 1)
    assert_equal(b[0].start, 1)
    assert_equal(b[0].end, 2)
    # Python's match(): the same end, not the classic walk's longest one.
    assert_equal(re.match_prefix("xy").span(), (0, 1))
    assert_false(re.match_prefix("cxy").matched)
    # On the lazy automaton, from a state that starts nothing later: the
    # backtracker took 0.3 ms to give up `(?:\w\w?\s?){3,60}!`.
    var cold = Regex[PRIO]()
    assert_equal(cold.match_prefix("xy").span(), (0, 1))
    assert_false(cold.match_prefix("c" + "xy" * 50).matched)
    ref once = rebind[LazyLF](cold._llf)
    assert_true(once.fwd.count() > 0)
    assert_equal(once.starts[0], -1)
    assert_equal(cold.search("cxy").span(), (1, 2))
    var long_in = "ab" * 6 + "a" + "b" * 12 + "z"
    var c = re.search(long_in)
    assert_equal(c.start, 0)
    assert_equal(c.end, 26)
    # No match, twice: the second walk reads every transition from the
    # cache, four at a time, up to the end of the input.
    for _ in range(2):
        assert_false(re.search("ab" * 6).matched)
        assert_equal(re.search("ab" * 6 + "x").span(), (12, 13))


def test_count_walks_no_match_backwards() raises:
    var re = Regex[PRIO]()
    var text = "cxyz ab" + "ab" * 6 + "a" + "b" * 12 + "z x"
    assert_equal(re.count(text), 3)
    ref llf = rebind[LazyLF](re._llf)
    assert_equal(llf.rev.bytes, 0)
    assert_equal(len(re.spans(text)), 3)
    assert_true(rebind[LazyLF](re._llf).rev.bytes > 0)


def test_capture_patterns_ask_it_after_failures() raises:
    # The tables of this one overflow, so its search verbs run on the
    # backtracker, and on the lazy DFA's word for the next start once the
    # attempts have failed often enough, or one of them gave up.
    comptime R = Regex["(a|b)*a(a|b){12}(c)"]
    comptime assert R._use_bt_far and not R._use_lf_lane
    var hit = "ab" * 6 + "a" + "b" * 12 + "c"
    # Python: re.finditer(..., text) -> [(400, 426), (430, 456)], groups
    # ((411, 412), (424, 425), (425, 426)) and 30 further on.
    var text = "ab. " * 100 + hit + ". ." + " " + hit
    # Starts that the start plan has to let through, and that all fail.
    text += (" " + "a" * 8 + "b" * 13 + "c") * 60
    var re = R()
    assert_equal(re.count(text, 0, 300), 0)
    assert_equal(len(rebind[NFA](re._dfa_nfa).states), 0)
    for _ in range(3):
        var ms = re.finditer(text)
        assert_equal(len(ms), 2)
        assert_equal(ms[0].span(), (400, 426))
        assert_equal((ms[0].slots[0], ms[0].slots[1]), (411, 412))
        assert_equal(ms[1].span(), (430, 456))
        assert_equal((ms[1].slots[2], ms[1].slots[3]), (454, 455))
        assert_equal((ms[1].slots[4], ms[1].slots[5]), (455, 456))
    assert_true(len(rebind[NFA](re._dfa_nfa).states) > 0)
    # One run that spends the backtracker's budget; the match is behind it.
    var run = "ab" * 3000 + "b" * 12 + "c."
    for verb in range(4):
        var cold = R()
        var at = -1
        if verb == 0:
            at = cold.search(run + hit).start
        elif verb == 1:
            at = cold.spans(run + hit)[0][0]
        elif verb == 2:
            for m in cold.iter(run + hit):
                at = m.start
        elif cold.is_match(run + hit) and not cold.is_match(run):
            at = 6014
        assert_equal(at, 6014)
        assert_true(len(rebind[NFA](cold._dfa_nfa).states) > 0)
    # Behind it the matches are close together, with starts that fail in
    # between: the attempts have their turn again. One verb wants the first
    # match alone.
    var near = run + hit + " " + "abab " * 40 + hit + "." + hit
    var last = 6014 + 27 + 200
    var again = R()
    var spans = again.spans(near)
    assert_equal(len(spans), 3)
    assert_equal(spans[0], (6014, 6040))
    assert_equal(spans[1], (last, last + 26))
    assert_equal(spans[2], (last + 27, last + 53))
    var other = R()
    var once = other.replace(near, "-", 1)
    assert_equal(once.byte_length(), near.byte_length() - 25)
    # A match so long that the walk to its end is no shorter than an attempt.
    var long = ". " + "ab" * 3000 + "a" + "b" * 12 + "c" + "." + hit
    var third = R()
    var both = third.spans(long)
    assert_equal(len(both), 2)
    assert_equal(both[0], (2, 6016))
    assert_equal(both[1], (6017, 6043))
    var fourth = R()
    assert_equal(fourth.search(long).span(), (2, 6016))


def test_start_finder_gives_up_too() raises:
    # Text without a pattern to it: 2^16 sets of states, more than the cache
    # holds, and few bytes for each. The Pike VM finishes the search.
    comptime R = Regex["(a|b)*a(a|b){16}(c)"]
    comptime assert R._use_bt_far
    var seed = UInt64(3)
    var text = List[Byte](capacity=200_100)
    for _ in range(200_000):
        seed = seed * 6364136223846793005 + 1442695040888963407
        text.append(UInt8(97 + Int(seed >> 63)))
    text.append(UInt8(ord(".")))
    for b in ("a" + "b" * 16 + "c").as_bytes():
        text.append(b)
    var re = R()
    assert_equal(re.search(text).span(), (200_001, 200_019))
    var cold = R()
    var spans = cold.spans(text)
    assert_equal(len(spans), 1)
    assert_equal(spans[0], (200_001, 200_019))
    assert_true(re.is_match(text))
    assert_false(re.is_match(text, 0, 200_000))


def test_prefilter_jumps_between_candidates() raises:
    # Python: [m.span() for m in re.finditer(PREFIX, s)] -> [(3, 33),
    # (40, 58)]: the `hellx` near-miss is skipped by the scanner, and the
    # second match starts at its own candidate after the reverse walk.
    var re = Regex[PREFIX]()
    var s = "hi hello" + "ab" * 6 + "a" + "b" * 12 + " hellx hello" + "a" * 13
    s += "c"
    var ms = re.finditer(s)
    assert_equal(len(ms), 2)
    assert_equal(ms[0].start, 3)
    assert_equal(ms[0].end, 33)
    assert_equal(ms[1].start, 40)
    assert_equal(ms[1].end, 58)
    assert_equal(re.replace(s, "X"), "hi X hellx Xc")
    assert_true(re.is_match(s, 40))
    assert_false(re.is_match(s, 41))  # no candidate left
    assert_true(re.is_match(s, 0, 21))
    assert_false(re.is_match(s, 0, 20))


def test_dense_prefilter_jumps_stop_being_taken() raises:
    # PRIO's first bytes (`a`, `b`, `x`) fill this input, so every jump
    # from the restart state lands on the next byte: after
    # LLF_JUMP_PROBATION such jumps the start state loses its tag and
    # the walk stops leaving its fast loop there. Matches are unchanged:
    # Python finds every `x`: [(10, 11), (21, 22), ...].
    var re = Regex[PRIO]()
    var s = String("ab ba ab b") + "x"
    s = s * 200
    var ms = re.finditer(s)
    assert_equal(len(ms), 200)
    assert_equal(ms[1].start, 21)
    assert_equal(ms[1].end, 22)
    ref llf = rebind[LazyLF](re._llf)
    assert_false(llf.jumps.pay)
    # Candidates 25 bytes apart: the jumps pay, and are counted afresh.
    var far = Regex[PREFIX]()
    var gaps = (String("hello") + " " * 20) * (LLF_JUMP_PROBATION + 7)
    assert_false(far.search(gaps + "helloab").matched)
    ref lf = rebind[LazyLF](far._llf)
    assert_true(lf.jumps.pay)
    assert_equal(lf.jumps.count, 7)
    assert_equal(lf.jumps.bytes, 7 * 19)


def test_single_class_repeat_takes_its_start_from_the_walk() raises:
    # `[a-z]{2,150}` overflows the eager tables and repeats one class:
    # every thread steps the same class in unison, so the match starts
    # where the forward walk last left its bare restart state
    # (`NFA.class_repeat`) and no reverse walk runs. PRIO, an
    # alternation, keeps the reverse walk. Python spans below; the
    # 160-byte run splits at 150. With a fast byte shuffle the class-run
    # lane has the search verbs, and there is no lazy search DFA to ask.
    comptime R = Regex["[a-z]{2,150}"]
    assert_true(R._use_lazy_dfa)
    assert_equal(R._use_lazy_lf, not R._use_runs)
    assert_equal(R._llf_start_from_walk, not R._use_runs)
    assert_false(Regex[PRIO]._llf_start_from_walk)
    var re = R()
    var s = String("a bc ") + String("x") * 160 + " d efg1hij"
    var sp = re.spans(s)
    assert_equal(len(sp), 5)
    assert_equal(sp[0][0], 2)
    assert_equal(sp[0][1], 4)
    assert_equal(sp[1][0], 5)
    assert_equal(sp[1][1], 155)
    assert_equal(sp[2][0], 155)
    assert_equal(sp[2][1], 165)
    assert_equal(sp[3][0], 168)
    assert_equal(sp[3][1], 171)
    assert_equal(sp[4][0], 172)
    assert_equal(sp[4][1], 175)
    # The window, the anchored verbs and the verdicts on this lane.
    assert_equal(re.match(s, 5, 155).span(), (5, 155))
    assert_false(re.match(s, 5, 156).matched)
    assert_equal(re.match_prefix(s, 6, 9).span(), (6, 9))
    assert_false(re.match_prefix(s, 4).matched)
    assert_equal(re.spans(s, 156, 170), [(156, 165), (168, 170)])
    assert_equal(re.count(s, 156, 170), 2)
    assert_true(re.is_match(s, 164, 170))
    assert_false(re.is_match(s, 164, 168))
    # A verdict stops at the first end: 2 bytes of the 160 the run has, and
    # the cache is told of 2.
    comptime if R._use_lazy_lf:
        var one = R()
        assert_true(one.is_match(s, 5))
        assert_equal(rebind[LazyLF](one._llf).fwd.bytes, 2)


def test_start_from_the_walk_skips_a_truncated_sequence() raises:
    # The start-from-the-walk shortcut assumes the oldest thread's death
    # empties the state. On invalid UTF-8 it does not: a lead byte cut
    # short by the first byte of a character the class takes kills the
    # old thread and starts a new one on the SAME transition, so the walk
    # never passes through its bare restart state. The start used to stay
    # at the truncated bytes — a `(?u)` match that began mid-garbage.
    # Bytes: "β", a lone 0xCE, "γδ".
    comptime G = Regex["(?u)[α-ω]{2,150}"]
    assert_true(G._use_lazy_dfa)
    assert_equal(G._llf_start_from_walk, not G._use_runs)
    var re = G()
    var raw: List[Byte] = [0xCE, 0xB2, 0xCE, 0xCE, 0xB3, 0xCE, 0xB4]
    var input = String(StringSpan(unsafe_from_utf8=Span(raw)))
    var m = re.search(input)
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.end, 7)
    var oracle = re._pike_search(input)
    assert_equal(oracle.start, 3)
    assert_equal(oracle.end, 7)
    # Valid input is untouched: "αβ γδε" is two words.
    var sp = re.spans("αβ γδε")
    assert_equal(len(sp), 2)
    assert_equal(sp[0][0], 0)
    assert_equal(sp[0][1], 4)
    assert_equal(sp[1][0], 5)
    assert_equal(sp[1][1], 11)
    # The cache says at which byte that was, when it is asked to: where a
    # character is cut short with no match behind it, and the byte that does
    # so begins one.
    var nfa = _build_static_nfa("(?u)[а-яa-c]{2,3}|x")
    raw = [0xD0, 0xB4, 0xD0, 0xD0, 0xB5, 0x61, 0xD0, 0x62, 0xD0, 0x78, 0xD0]
    raw.append(0x2E)
    raw.append(0x63)
    for track in [False, True]:
        var lf = LazyLF(track_fresh=track)
        lf.ensure_init(nfa)
        var cur = lf.f_start(nfa, 0)
        var fresh = List[Int]()
        for i in range(len(raw)):
            var t = lf.f_step(nfa, cur, Int(raw[i]), i)
            if t < 0:
                cur = lf.f_start(nfa, 0)
                continue
            if t & LLF_FRESH_TAG != 0:
                fresh.append(i)
            cur = (t & LLF_ID_MASK) // (lf.ncls * LLF_ROW_BYTES)
        assert_equal(fresh, [3, 9] if track else List[Int]())


def _walk(
    mut lf: LazyLF, nfa: NFA, input: Span[Byte, _], pos: Int
) raises -> Tuple[Int, Int]:
    """The first match from `pos` on: `Regex._llf_find_end` without its
    prefilter jumps, then the reverse walk."""
    lf.ensure_init(nfa)
    lf.run_start = pos
    var cur = lf.f_start(nfa, 0)
    var last = pos if lf.fwd.flag[cur] else -1
    var q = pos
    while q < len(input):
        var t = Int(lf.fwd.trans[cur * lf.ncls + Int(lf.cls[Int(input[q])])])
        if t < 0:
            t = lf.f_step(nfa, cur, Int(input[q]), q)
            if t < 0:
                break
        q += 1
        cur = (t & LLF_ID_MASK) // (lf.ncls * LLF_ROW_BYTES)
        if t & LLF_MATCH_TAG:
            last = q
    if last < 0:
        return (-1, -1)
    return (lf.rev_find_start(nfa, input, last, pos), last)


def test_every_state_kind_agrees_with_the_pike_vm() raises:
    # Few overflowing patterns have a `.`, a group or a truncating MATCH in
    # the middle of a list; the caches take any anchor-free NFA, so the
    # shapes are run here on runtime ones, from every start, the caches kept
    # from one walk to the next.
    var inputs: List[String] = [
        "",
        "abcd",
        "xabcdd.c\nabd",
        "<a><<b>\n<c",
        "aaab\nab.b",
        "\n\nacb",
        "a\tb\na\nb a\n\tb",
    ]
    for p in [
        "(a|ab)(c|bcd)(d*)",
        "a.{1,2}b|.c",
        "<(.*?)>",
        "(?:(a)|b)*?[^b]",
        "(a*)|b",
        "\n.|[^a-c\n]",
        "(?s:.)b",
    ]:
        var nfa = _build_static_nfa(p)
        assert_true(lazy_eligible(nfa) and not has_anchor(nfa))
        var lf = LazyLF()
        var vm = PikeVM[0](nfa.copy())
        var bufs = _VMBuffers(len(nfa.states), 0)
        for text in inputs:
            var input = text.as_bytes()
            for pos in range(len(input) + 1):
                var want = vm._execute_with_bufs(
                    input, pos, bufs, unanchored=True
                )
                assert_equal(
                    _walk(lf, nfa, input, pos),
                    (want.start, want.end),
                    String(p, " ", repr(text), " ", pos),
                )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
