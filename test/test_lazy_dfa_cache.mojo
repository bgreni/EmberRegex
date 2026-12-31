"""Tests for the lazy DFA's state-cache clearing (regex-automata hybrid).

When a lazy DFA fills its state cache it clears the cache and carries
the walk on instead of abandoning it to the Pike VM. It only gives up --
raising `EngineGaveUp.llf_state_cap`, which `Regex` catches and re-runs on
the Pike VM -- once clearing has stopped paying for itself
(`LLF_MIN_CLEARS` clears *and* fewer than `LLF_MIN_BYTES_PER_STATE` input
bytes consumed per state built since the last clear).

`(?:a|b)*a(?:a|b){12}` is the blowup shape: a DFA state here is the
13-byte window of "was this byte an `a`", so determinization wants ~2^13
states, the comptime eager DFA bails out, and the lazy one (lazy_lf.mojo) is
in charge: for `match()` one whose states are sets, for the search verbs one
whose states are ordered. WIDE has more states than the cache holds.

Two input shapes drive the two regimes:

- `_lcg_ab` (uniform random a/b) mints a state roughly every 1.4 bytes,
  which is the thrashing regime: clear, clear, clear, give up.
- `_burst_ab` (long `a` runs punctuated by short random bursts) consumes
  some 20 bytes per state minted, so clearing keeps paying and the walk runs
  to completion on the DFA.
"""

from emberregex import Regex
from emberregex.engine import _build_static_nfa
from emberregex.fallback import EngineGaveUp
from emberregex.lazy_lf import (
    LazyLF,
    _consumes,
    LLF_ID_MASK,
    LLF_MATCH_TAG,
    LLF_MIN_CLEARS,
    LLF_ROW_BYTES,
    LLF_STATE_CAP,
    NOTE_MISSES,
    NOTE_STEP,
    QuietNotes,
)
from emberregex.nfa import NFA
from std.testing import assert_equal, assert_false, assert_true, TestSuite


comptime BLOWUP = "(?:a|b)*a(?:a|b){12}"
# Three more window bytes: past the lazy DFA's 16384-state cache on random
# a/b input (~2^16 states).
comptime WIDE = "(?:a|b)*a(?:a|b){15}"
# The same shape with an empty alternative: still past the eager cap, and
# every position without the long match is an empty match.
comptime EMPTY_ALT = BLOWUP + "|"


def _lcg_ab(seed: Int, n: Int) -> String:
    """Deterministic pseudo-random string over {a, b}."""
    var out = List[Byte](capacity=n)
    var x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(Byte(97 + ((x >> 16) & 1)))
    return String(unsafe_from_utf8=Span(out))


def _burst_ab(seed: Int, n: Int, gap: Int, burst: Int) -> String:
    """`gap` bytes of 'a' then `burst` pseudo-random a/b bytes, repeated.

    New DFA states are only minted around the bursts, so the cache fills
    slowly relative to the bytes consumed -- the "clearing still pays"
    regime the give-up heuristic must not trip on.
    """
    var out = List[Byte](capacity=n)
    var x = seed
    while len(out) < n:
        for _ in range(gap):
            out.append(97)
        for _ in range(burst):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            out.append(Byte(97 + ((x >> 16) & 1)))
    out.resize(n, 97)
    return String(unsafe_from_utf8=Span(out))


def test_blowup_pattern_rides_the_lazy_dfa() raises:
    comptime S = Regex[BLOWUP]
    assert_true(S._strategy.use_dfa)
    assert_true(S._use_lazy_dfa)
    assert_false(S._strategy.use_eager_dfa)
    assert_false(S._strategy.use_teddy)
    assert_true(S._use_lazy_lf)
    assert_true(S._use_lf_lane)
    assert_false(S._use_scan_filter)


def test_full_match_across_clears_matches_pike() raises:
    # Straight on the walker, so that a silent fall back to the Pike VM can't
    # make this vacuous: it clears its cache in mid-walk, again and again once
    # the free clears are used up (the walk pays for them), and does not
    # raise.
    var input = _burst_ab(7, 1024 * 1024, 300, 17)
    var re = Regex[WIDE]()
    ref dfa = rebind[LazyLF](re._dfa)
    ref nfa = rebind[NFA](re._dfa_nfa)
    assert_true(re._pike_match(input).matched)
    for _ in range(3):
        assert_true(dfa.whole_match(nfa, input.as_bytes(), 0))
    assert_true(dfa.fwd.clears > LLF_MIN_CLEARS)
    # The start states are rebuilt by every clear, so the same DFA still
    # answers ordinary queries.
    var small = "ab" * 6 + "a" + "b" * 15
    assert_true(re.match(small).matched)
    assert_true(re.match("c" + small, 1).matched)
    assert_false(re.match("c" + small).matched)
    assert_false(re.match("abc").matched)


def test_hostile_input_gives_up_and_falls_back() raises:
    var input = _lcg_ab(4242, 200 * 1024)
    var re = Regex[WIDE]()
    ref dfa = rebind[LazyLF](re._dfa)
    ref nfa = rebind[NFA](re._dfa_nfa)
    var raised = False
    try:
        _ = dfa.whole_match(nfa, input.as_bytes(), 0)
    except e:
        raised = True
        assert_true(e == EngineGaveUp.llf_state_cap)
    assert_true(raised)
    assert_equal(dfa.fwd.clears, LLF_MIN_CLEARS)

    # And the public API still returns the Pike-exact answer.
    var re2 = Regex[WIDE]()
    var got = re2.match(input)
    var want = re2._pike_match(input)
    assert_equal(got.matched, want.matched)
    assert_equal(got.end, want.end)


def test_hostile_search_still_matches_pike() raises:
    # The search verbs' lazy engine on its thrash regime: random a/b mints
    # a new ordered state every few bytes, so after LLF_MIN_CLEARS clears
    # the walk gives up and `_llf_next_match` answers on the Pike VM.
    var input = _lcg_ab(12345, 200 * 1024)
    var re = Regex[WIDE + "z"]()
    # Without the `z` the Pike VM's answer is that there is no match.
    assert_false(re.search(input).matched)
    assert_false(re.is_match(input))
    input += "z"
    var got = re.search(input)
    var want = re._pike_search(input)
    assert_true(want.matched)
    assert_equal(got.matched, want.matched)
    assert_equal(got.start, want.start)
    assert_equal(got.end, want.end)
    assert_equal(rebind[LazyLF](re._llf).fwd.clears, LLF_MIN_CLEARS)
    # A verb with a walk of its own hands over the same way.
    assert_true(re.is_match(input))
    var prefix = re.match_prefix(input, want.start)
    assert_equal(prefix.span(), want.span())


def test_lazy_lf_search_across_a_clear_matches_pike() raises:
    # ... and on the regime where clearing pays: ~20 bytes per state, so
    # the forward cache fills, clears and the walk carries on.
    var input = _burst_ab(7, 1024 * 1024, 300, 17)
    var re = Regex[WIDE]()
    var got = re.search(input)
    var want = re._pike_search(input)
    assert_true(want.matched)
    assert_equal(got.start, want.start)
    assert_equal(got.end, want.end)
    ref llf = rebind[LazyLF](re._llf)
    assert_true(llf.fwd.clears > 0)
    assert_true(llf.fwd.clears < LLF_MIN_CLEARS)


def test_lazy_lf_reverse_walk_counts_its_bytes() raises:
    # The reverse cache clears by the same rule, and a match found by one
    # long walk is one long reverse walk: the bytes it has read so far must
    # count when it fills the cache. They used to be added only at its end,
    # so the fill after the last free clear always gave up. Backwards the
    # states of this pattern are 16-byte windows of "was it an `a`".
    # Called on the cache itself: `Regex` answers on the Pike VM instead.
    var nfa = _build_static_nfa("(?:a|b){15}a(?:a|b)*")
    var paying = _burst_ab(7, 1024 * 1024, 300, 17)
    var lf = LazyLF()
    lf.ensure_init(nfa)
    lf.rev.clears = LLF_MIN_CLEARS  # the free ones are used up
    var n = paying.byte_length()
    assert_equal(lf.rev_find_start(nfa, paying.as_bytes(), n, 0), 0)
    assert_true(lf.rev.clears > LLF_MIN_CLEARS)
    # Only the bytes since the last clear are on the books.
    assert_true(lf.rev.bytes > 0 and lf.rev.bytes < n)
    # A walk that mints a state every other byte still gives up.
    var hostile = _lcg_ab(12345, 200 * 1024)
    var lf2 = LazyLF()
    lf2.ensure_init(nfa)
    var raised = False
    try:
        _ = lf2.rev_find_start(nfa, hostile.as_bytes(), 200 * 1024, 0)
    except e:
        raised = True
        assert_true(e == EngineGaveUp.llf_state_cap)
    assert_true(raised)
    assert_equal(lf2.rev.clears, LLF_MIN_CLEARS)


def test_a_byte_class_holds_what_no_state_tells_apart() raises:
    # Sets that begin at, end at and span the multiples of 64, 0 and 255.
    for p in [
        r"[\x00-\x3f]",
        r"[\x30-\x4f\x80-\xc8]x|\xff",
        r"[^\xc0-\xfe]y|.a",
    ]:
        var nfa = _build_static_nfa(String(p))
        var lf = LazyLF()
        lf.ensure_init(nfa)
        for b in range(1, 256):
            var apart = False
            for s in range(len(nfa.states)):
                apart |= _consumes(nfa, s, UInt8(b)) != _consumes(
                    nfa, s, UInt8(b - 1)
                )
            assert_equal(lf.cls[b] != lf.cls[b - 1], apart)
        assert_equal(lf.ncls, Int(lf.cls[255]) + 2)


def test_a_clear_in_mid_walk() raises:
    # The step that finds the cache full empties it: what it returns is a
    # state of the new cache, and the start states are built again.
    var nfa = _build_static_nfa("a*b*")
    var lf = LazyLF()
    lf.ensure_init(nfa)
    var row = lf.ncls * LLF_ROW_BYTES
    var seed = lf.r_seed(nfa, 0)
    assert_true(lf.rev.flag[seed])
    # The hash table is small until there are states to put in it, or a first
    # search of one word would pay for 64 K slots. It finds what it held
    # before it grew.
    assert_true(len(lf.rev.table) < LLF_STATE_CAP)
    var first = lf.rev.count()
    var fill = 0
    while lf.rev.count() < LLF_STATE_CAP:
        _ = lf.rev.intern([fill, fill + 1], False, False, lf.ncls)
        fill += 1
    assert_true(len(lf.rev.table) >= 4 * LLF_STATE_CAP)
    for i in range(fill):
        var id = lf.rev.intern([i, i + 1], False, False, lf.ncls)
        assert_equal(id, first + i)
    var u = lf._r_step(nfa, seed, ord("a"), 0)
    assert_equal(lf.rev.clears, 1)
    assert_equal(lf.rev.count(), 1)
    assert_true(u & LLF_MATCH_TAG != 0)
    assert_equal((u & LLF_ID_MASK) // row, 0)
    assert_equal(lf.seeds[0], -1)
    assert_equal(lf.rev_find_start(nfa, "xaabb".as_bytes(), 5, 0), 1)
    assert_equal(lf.rev.clears, 1)


# --- The search-family verbs over a long walk --------------------------
#
# Each verb's lane loop opens with `_lf_next_match` from position 0.
# Nothing in an a/b string kills `(?:a|b)*`, so the first leftmost-first
# walk covers the whole input: ~8200 ordered states for BLOWUP, inside the
# lazy engine's cache, so every verb completes on it without a clear (the
# give-up path is pinned on WIDE above).
#
# Expected values from Python on the same input (the pattern is Python
# syntax): with s = _lcg_ab(4242, 204800) reproduced in Python,
#   [m.span() for m in re.finditer(r'(?:a|b)*a(?:a|b){12}', s)] -> [(0, 204798)]
#   re.sub(..., 'X', s) -> 'Xaa';  re.split(..., s) -> ['', 'aa']
# By hand: `(?:a|b)*` eats the whole a/b input and backs off to the last `a`
# at an index <= len - 13, which is 204785, so the match ends at 204798 and
# leaves "aa"; no `a` after it can start a second 13-byte match.
comptime HOSTILE_SEED = 4242
comptime HOSTILE_LEN = 200 * 1024
comptime HOSTILE_END = 204798
comptime HOSTILE_TAIL = "aa"


def test_long_walk_finditer() raises:
    var input = _lcg_ab(HOSTILE_SEED, HOSTILE_LEN)
    var re = Regex[BLOWUP]()
    var it = re.finditer(input)
    assert_equal(len(it), 1)
    assert_equal(it[0].start, 0)
    assert_equal(it[0].end, HOSTILE_END)
    assert_equal(rebind[LazyLF](re._llf).fwd.clears, 0)


def test_long_walk_findall() raises:
    var input = _lcg_ab(HOSTILE_SEED, HOSTILE_LEN)
    var re = Regex[BLOWUP]()
    var all = re.findall(input)
    assert_equal(len(all), 1)
    assert_equal(all[0].byte_length(), HOSTILE_END)
    assert_equal(
        all[0], String(unsafe_from_utf8=input.as_bytes()[0:HOSTILE_END])
    )
    assert_equal(rebind[LazyLF](re._llf).fwd.clears, 0)


def test_long_walk_replace() raises:
    var input = _lcg_ab(HOSTILE_SEED, HOSTILE_LEN)
    var re = Regex[BLOWUP]()
    assert_equal(re.replace(input, "X"), "X" + HOSTILE_TAIL)
    assert_equal(rebind[LazyLF](re._llf).fwd.clears, 0)


def test_long_walk_split() raises:
    var input = _lcg_ab(HOSTILE_SEED, HOSTILE_LEN)
    var re = Regex[BLOWUP]()
    var parts = re.split(input)
    assert_equal(len(parts), 2)
    assert_equal(parts[0], "")
    assert_equal(parts[1], HOSTILE_TAIL)
    assert_equal(rebind[LazyLF](re._llf).fwd.clears, 0)


def test_small_inputs_never_clear() raises:
    var re = Regex[BLOWUP]()
    assert_true(re.match("ab" * 6 + "a" + "b" * 12).matched)
    assert_true(re.search("xx" + "ab" * 6 + "a" + "b" * 12).matched)
    assert_false(re.match("abc").matched)
    assert_equal(rebind[LazyLF](re._dfa).fwd.clears, 0)


def test_empty_alternative_bumps_past_empty_matches_on_the_lazy_lane() raises:
    # Python: [m.span() for m in re.finditer(r'(?:a|b)*a(?:a|b){12}|', 'cc')]
    #   -> [(0, 0), (1, 1), (2, 2)]; re.sub(..., 'X', 'cc') -> 'XcXcX';
    #   re.split(..., 'cc') -> ['', 'c', 'c', '']
    comptime S = Regex[EMPTY_ALT]
    assert_true(S._use_lazy_dfa)
    assert_false(S._strategy.use_eager_dfa)
    var re = S()
    var it = re.finditer("cc")
    assert_equal(len(it), 3)
    for i in range(3):
        assert_equal(it[i].start, i)
        assert_equal(it[i].end, i)
    var all = re.findall("cc")
    assert_equal(len(all), 3)
    assert_equal(all[0], "")
    assert_true(re.is_match("cc", 1))
    assert_equal(re.replace("cc", "X"), "XcXcX")
    assert_equal(re.replace("cc", "X", 2), "XcXc")
    var parts = re.split("cc")
    assert_equal(len(parts), 4)
    assert_equal(parts[0], "")
    assert_equal(parts[1], "c")
    assert_equal(parts[2], "c")
    assert_equal(parts[3], "")
    # ... and drops one right behind a match, as Rust does.
    var long = "ab" * 6 + "a" + "b" * 12
    assert_equal(re.spans(long), [(0, 25)])
    assert_equal(re.spans(long + "c"), [(0, 25), (26, 26)])
    # The long alternative still wins where it can (leftmost-first end).
    var hit = re.search(long)
    assert_true(hit.matched)
    assert_equal(hit.start, 0)
    assert_equal(hit.end, 25)


def test_an_anchored_overflow_searches_on_the_lazy_dfa() raises:
    # Python's spans.
    comptime S = Regex["(?m)(?:a|b)*a(?:a|b){12}$|x\\n?|xy|z(?:\\ny|$)|^$"]
    assert_true(S._use_lazy_dfa)
    assert_true(S._use_look)
    var re = S()
    var text = String("cxy\n\nba") + "ab" * 6 + "\n" + "b" * 12 + "\n\n"
    var spans = re.spans(text)
    assert_equal(spans, [(1, 2), (4, 4), (5, 19), (33, 33), (34, 34)])
    var all = re._pike_finditer(text)
    assert_equal(len(all), 5)
    for i in range(5):
        assert_equal(all[i].span(), spans[i])
    # An empty match right behind a match is dropped on this lane too.
    assert_equal(re.spans("x\n\n\nb"), [(0, 2), (3, 3)])
    assert_equal(re.replace(text, "-", 2), "c-y\n-\n" + String(text[byte=5:]))
    assert_equal(re.search(text, 6).span(), (6, 19))
    assert_equal(re.search(text, 7).span(), (33, 33))
    assert_equal(re.match_prefix("xy").span(), (0, 1))
    assert_true(re.is_match(text, 33))
    # A `$` that the newline decides while a better way goes on over it.
    assert_equal(re.search("z\nq").span(), (0, 1))
    assert_equal(re.search("z\ny").span(), (0, 3))
    assert_true(re.is_match("z\nq"))
    assert_false(re.is_match("ab" * 6 + "\nb"))
    # A new state per byte: the cache gives up, the Pike VM goes on.
    var hostile = "x" + _lcg_ab(7, 20 * 1024) + "c\nx"
    var n = hostile.byte_length()
    assert_equal(re.search(hostile, 1).span(), (n - 1, n))
    assert_true(re.is_match(hostile, 1))
    assert_false(re.is_match(hostile, 1, n - 2))
    # On a fresh cache the hand-over comes behind the first match.
    re = S()
    assert_equal(re.spans(hostile), [(0, 1), (n - 1, n)])
    # The first arm fails after a walk through the line, and the third would
    # match to its end (Python: (0, 1)).
    comptime T = Regex["(?m)(?:a|aa)+c|a|(?:a|b)*a(?:a|b){60}$"]
    assert_true(T._use_lazy_dfa)
    assert_true(T._use_look)
    var ret = T()
    var line = String("a") * 26 + "b" * 60
    assert_equal(ret.search(line).span(), (0, 1))
    assert_equal(ret.search(line, 25).span(), (25, 26))


def test_no_place_behind_a_match_is_read_again_and_again() raises:
    # Behind every letter the walk goes on to the first `;`, for the first arm.
    comptime P = Regex["(?:a[^;]*;){1,90}x|\\w"]
    assert_true(P._use_lazy_lf)
    var re = P()
    var text = "ab c " * 3000
    var n = text.byte_length()
    assert_equal(re.count(text), 9000)
    # (All of them would be 67 million, the first few 0.1.)
    assert_true(re._rt_llf().fwd.bytes < 3_000_000)
    text += "b;ab;;ab;ac;x"
    var spans = re.spans(text)
    assert_equal(len(spans), 9004)
    assert_equal(spans[9000], (n, n + 1))
    assert_equal(spans[9001], (n + 2, n + 3))
    assert_equal(spans[9003], (n + 6, n + 13))
    # Walks that never meet a note do without, until they have read much more.
    ref fwd = re._rt_llf().fwd
    var quiet = QuietNotes()
    quiet.done(fwd, 0, n, n)
    assert_true(quiet.at != 0)
    for _ in range(NOTE_MISSES + 1):
        assert_true(quiet.begin(0) == NOTE_STEP)
        quiet.done(fwd, 0, n, n)
    assert_equal(quiet.at, 0)
    quiet.done(fwd, 0, n, n)
    assert_equal(quiet.begin(0), Int.max)
    # What a walk has noted holds until the cache drops its states.
    var kept = QuietNotes()
    kept.done(fwd, 0, n, n)
    var at = kept.begin(0)
    assert_true(kept.ask(fwd, at, 512, 0) > at)
    kept.done(fwd, 0, n, n)
    assert_equal(kept.ask(fwd, at, 512, 0), -1)
    fwd.clears += 1
    assert_true(kept.ask(fwd, at, 512, 0) > at)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
