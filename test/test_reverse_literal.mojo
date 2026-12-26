"""Tests for the reverse-suffix / reverse-inner required-literal strategy
(Rust regex's ReverseSuffix/ReverseInner, effects (a)+(b)).

- `extract_inner_literal` (optimize.mojo): a REQUIRED literal run — every
  match contains these bytes contiguously — that does not sit at fixed
  offset 0 (the prefix scanners' territory), with the min/max byte gap
  any match consumes before it.
- `simd_find_literal_rare` (simd_scan.mojo): the two-rarest-probe Mula
  memmem lifted out of the filter-prefix scanner.
- `Regex._use_rev_literal` and its two effects inside `_lf_next_match`:
  (a) no literal occurrence at or after `pos + min_offset` proves no
  match — return without scanning; (b) when the pre-literal gap is
  comptime-bounded, the scan starts at `lit_pos - max_offset`.

Differentials run every search-family verb (slots included) against the
Pike VM over LCG inputs that plant the literal both inside and outside
matches, adjacent matches, matches at 0 and EOF, newlines and bytes >=
0x80.
"""

from emberregex import Regex
from emberregex.static_bytes import list_arr
from emberregex.optimize import select_probe_offsets
from emberregex.simd_scan import (
    LIT_VERIFY_VEC_MIN,
    _fold_bytes,
    _learned_scan,
    _rare_scan,
    simd_find_literal_rare,
)
from std.benchmark import keep
from std.sys import simd_width_of
from std.testing import assert_true, assert_false, assert_equal, TestSuite
from std.time import perf_counter_ns


# --- Extraction pins ---------------------------------------------------------


def _assert_inner[
    p: StaticString,
    expect: StaticString,
    min_off: Int,
    max_off: Int,
]() raises:
    comptime il = Regex[p]._inner_lit
    assert_true(il.valid, String("inner literal missing for ", p))
    comptime eb = expect.as_bytes()
    comptime n = len(il.bytes)
    assert_equal(n, len(eb), String("literal length for ", p))
    comptime for i in range(n):
        comptime bi = il.bytes[i]
        comptime ei = eb[i]
        assert_equal(Int(bi), Int(ei), String("byte ", i, " of ", p))
    assert_equal(il.min_offset, min_off, String("min_offset for ", p))
    assert_equal(il.max_offset, max_off, String("max_offset for ", p))


def _assert_no_inner[p: StaticString]() raises:
    comptime il = Regex[p]._inner_lit
    assert_false(il.valid, String("unexpected inner literal for ", p))


def test_extraction_suffix_after_loop() raises:
    # The canonical reverse-suffix shape: an unbounded loop, then a
    # required literal ending the match.
    _assert_inner["\\w+\\.txt", ".txt", 1, -1]()
    _assert_inner["\\d+\\.txt", ".txt", 1, -1]()
    # ANY-based loop.
    _assert_inner[".+\\.txt", ".txt", 1, -1]()
    # Literal run preceded by a loop plus an exact byte; the run absorbs
    # the byte ("z.txt"), so the gap is the loop alone.
    _assert_inner["[ab]+z\\.txt", "z.txt", 1, -1]()


def test_extraction_inner_run() raises:
    # The reverse-inner shape: the run continues into more consuming
    # states.
    _assert_inner["[a-z]+://[^ ]+", "://", 1, -1]()
    # Same run, nothing after it (the reverse-suffix shape).
    _assert_inner["[a-z]+://", "://", 1, -1]()


def test_extraction_alternation_gap() raises:
    # EXTRACTION pins only: at the engine level these literal
    # alternations are Teddy-owned (see test_strategy_on_for_bounded_gap
    # for the shapes that actually run effect (b)).
    # Both arms consume exactly 3 bytes: the gap is bounded.
    _assert_inner["(foo|bar)\\.txt", ".txt", 3, 3]()
    _assert_inner["(?:foo|bar)\\.txt", ".txt", 3, 3]()
    # Arms of different lengths: min 1, max 2; the trailing charset
    # closes the run.
    _assert_inner["(a|bb)cde[0-9]", "cde", 1, 2]()
    # Multi-way alternation (a chained SPLIT tree).
    _assert_inner["(?:a|bb|ccc)\\.txt", ".txt", 1, 3]()
    # The only mandatory run after the alternation is one byte long:
    # a single required byte is `required_byte`'s territory, not a
    # literal worth a memmem.
    _assert_no_inner["(foo|bar)x"]()


def test_extraction_bounded_counted_gap() raises:
    # {m,n} compiles to required copies + a ?-ladder; the ladder's splits
    # compose min/max through the alternation walk. These four shapes
    # also HOLD the strategy at the engine level (unlike the literal
    # alternations above) — they are the effect-(b) test fleet.
    _assert_inner["[ab]{0,3}foo", "foo", 0, 3]()
    _assert_inner["[0-9]{2,5}xy", "xy", 2, 5]()
    _assert_inner[".{0,2}foo", "foo", 0, 2]()
    _assert_inner["[ab]?[cd]?foo", "foo", 0, 2]()


def test_extraction_rejects_prefix_and_short_runs() raises:
    # `a` sits at fixed offset 0 (the prefix machinery's run), `b` is one
    # byte: no inner literal.
    _assert_no_inner["a.*b"]()
    # The whole literal part is the (caseless) filter prefix.
    _assert_no_inner["(?i)HTTP/[0-9]"]()
    assert_equal(Regex["(?i)HTTP/[0-9]"]._strategy.fprefix_len, 5)
    # No literal run at all.
    _assert_no_inner["\\w+"]()
    _assert_no_inner["<.*?>"]()
    # Alternation arms are not mandatory runs.
    _assert_no_inner["foo|bar"]()


def test_extraction_prefix_run_skipped_inner_kept() raises:
    # "ab" is the pattern's literal prefix (fixed offset 0) — skipped;
    # "cd" after the loop is the inner literal.
    _assert_inner["ab\\d+cd", "cd", 3, -1]()


def test_extraction_caseless() raises:
    comptime il = Regex["(?i)\\d+href"]._inner_lit
    assert_true(il.valid)
    comptime n = len(il.bytes)
    assert_equal(n, 4)
    comptime hb = StaticString("href").as_bytes()
    comptime for i in range(n):
        comptime bi = il.bytes[i]
        comptime ci = il.caseless[i]
        comptime hi = hb[i]
        assert_equal(Int(bi), Int(hi))
        assert_true(ci)
    assert_equal(il.min_offset, 1)
    assert_equal(il.max_offset, -1)


def test_extraction_prefers_rarest_run() raises:
    # Two mandatory runs; "qux" ('q' is rarer than anything in "the")
    # wins regardless of order.
    _assert_inner["[0-9]+the[0-9]+qux[0-9]+", "qux", 5, -1]()
    _assert_inner["[0-9]+qux[0-9]+the[0-9]+", "qux", 1, -1]()


# --- Strategy selection ------------------------------------------------------


def test_strategy_on_for_bench_patterns() raises:
    comptime S = Regex["\\w+\\.txt"]
    assert_true(S._use_lf_dfa)
    assert_true(S._use_rev_literal)
    comptime T = Regex["[a-z]+://[^ ]+"]
    assert_true(T._use_lf_dfa)
    assert_true(T._use_rev_literal)


def test_strategy_on_for_capture_lane() raises:
    comptime S = Regex["(\\w+)@(\\w+)\\.com"]
    assert_true(S._use_dfa_span)
    assert_true(S._use_rev_literal)


def test_strategy_on_for_bounded_gap() raises:
    # The effect-(b) lane: a bounded max_offset AND the strategy held.
    # Pinned so the scan-start skip cannot silently lose its coverage
    # again (the review found every bounded-gap test pattern was
    # Teddy-owned and never reached the skip).
    comptime A = Regex["[ab]{0,3}foo"]
    assert_true(A._use_rev_literal)
    assert_equal(A._inner_lit.max_offset, 3)
    comptime B = Regex["[0-9]{2,5}xy"]
    assert_true(B._use_rev_literal)
    assert_equal(B._inner_lit.max_offset, 5)
    assert_true(Regex[".{0,2}foo"]._use_rev_literal)
    assert_true(Regex["[ab]?[cd]?foo"]._use_rev_literal)
    # Controls: same bounded extraction, but the whole pattern is a
    # literal alternation Teddy claims — off-lane, no strategy.
    assert_false(Regex["(?:foo|bar)\\.txt"]._use_rev_literal)
    assert_false(Regex["(?:a|bb|ccc)\\.txt"]._use_rev_literal)
    assert_false(Regex["(a|bb)cde[0-9]"]._use_rev_literal)


def test_strategy_off_when_a_scanner_exists() raises:
    # Filter prefix ("http:") claims the candidate scan.
    comptime S = Regex["http://[a-z]+"]
    assert_true(S._use_scan_filter)
    assert_false(S._use_rev_literal)
    # Short filter prefix (one byte) still wins over the inner literal.
    comptime T = Regex["x[ab]*\\.txt"]
    assert_true(T._use_scan_filter)
    assert_false(T._use_rev_literal)
    # Teddy alternation prefix.
    comptime U = Regex["(?:GET|POST) /[a-z]+"]
    assert_false(U._use_rev_literal)


def test_strategy_off_without_a_literal_or_off_lane() raises:
    # LF lane, but no inner literal of length >= 2.
    comptime S = Regex["<.*?>{1}"]
    assert_true(S._use_lf_lane)
    assert_false(S._use_rev_literal)
    # Backtracker lane (never reads the literal).
    comptime T = Regex["\\b\\w+\\b"]
    assert_false(T._use_lf_dfa)
    assert_false(T._use_rev_literal)


# --- The memmem kernel -------------------------------------------------------


comptime _TXT_LIT = list_arr[UInt8, 4]([0x2E, 0x74, 0x78, 0x74], 0)  # ".txt"
comptime _TXT_CL = list_arr[Bool, 4]([False, False, False, False], False)
comptime _AB_LIT = list_arr[UInt8, 2]([0x61, 0x62], 0)  # "ab"
comptime _AB_CL_A = list_arr[Bool, 2]([True, False], False)  # caseless 'a'


def _find_txt(input: String, start: Int) -> Int:
    return simd_find_literal_rare[lit=_TXT_LIT, cl=_TXT_CL, off_a=0, off_b=2](
        input.as_bytes(), start
    )


def test_memmem_basic() raises:
    assert_equal(_find_txt(".txt", 0), 0)
    assert_equal(_find_txt("a.txt", 0), 1)
    assert_equal(_find_txt("a.txt", 2), -1)
    assert_equal(_find_txt("", 0), -1)
    assert_equal(_find_txt(".tx", 0), -1)
    assert_equal(_find_txt("txt.", 0), -1)
    # Near misses that hit the probe pair ('.' at +0, 'x' at +2).
    assert_equal(_find_txt(".tx..tx..txt", 0), 8)
    # First of several occurrences; then from past it.
    var two = String("xx.txt..a.txt")
    assert_equal(_find_txt(two, 0), 2)
    assert_equal(_find_txt(two, 3), 9)
    # Start beyond the input is a miss, not a crash.
    assert_equal(_find_txt("....", 9), -1)


def test_memmem_across_simd_boundaries() raises:
    # One hit at every offset around chunk boundaries of a 1100-byte
    # haystack; the filler carries probe-pair false positives (".qx") on
    # every block, so from 0 the dense gate ('.') switches at 512 to the
    # paired scan on `alt` ('t') and the gate — hits around there pin
    # the resume point. Starts swept up to each hit exercise the masked
    # overlapping tail chunk.
    comptime N = 1100
    for hit in [
        0,
        1,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        447,
        448,
        510,
        511,
        512,
        513,
        600,
        1000,
        N - 5,
        N - 4,
    ]:
        var body = List[Byte]()
        var filler = ".qx.".as_bytes()
        while len(body) < N:
            body.append(filler[len(body) & 3])
        var s = String(unsafe_from_utf8=Span(body))
        var bytes = s.as_bytes()
        var edited = List[Byte]()
        for i in range(len(bytes)):
            edited.append(bytes[i])
        var lit = ".txt".as_bytes()
        for i in range(4):
            edited[hit + i] = lit[i]
        var hs = String(unsafe_from_utf8=Span(edited))
        var eb = hs.as_bytes()
        for start in range(max(0, hit - 70), hit + 3):
            var got = simd_find_literal_rare[
                lit=_TXT_LIT, cl=_TXT_CL, off_a=0, off_b=2, alt=3
            ](eb, start)
            # The edit can create an earlier ".txt" only by accident;
            # assert the first occurrence via a scalar reference scan.
            var expect = -1
            for i in range(start, len(eb) - 3):
                if (
                    eb[i] == lit[0]
                    and eb[i + 1] == lit[1]
                    and eb[i + 2] == lit[2]
                    and eb[i + 3] == lit[3]
                ):
                    expect = i
                    break
            assert_equal(got, expect, String("hit at ", hit, " from ", start))
        var from0 = simd_find_literal_rare[
            lit=_TXT_LIT, cl=_TXT_CL, off_a=0, off_b=2, alt=3
        ](eb, 0)
        assert_equal(from0, hit, String("hit at ", hit, " from 0"))


def test_memmem_short_inputs_match_scalar() raises:
    # Every length up to two chunks + 8 and every start, against a byte
    # loop: the first-byte hop (less than SHORT_MIN candidates), the filter
    # on two loads (`load_short`, under a native chunk + 3 where the target
    # uses it), the native loop and its tail. The text is dense
    # in probe-pair near misses (".tx.", ".qxt").
    comptime W = simd_width_of[DType.uint8]()
    var alphabet = ".txq".as_bytes()
    var x = UInt64(99)
    for length in range(2 * W + 9):
        var body = List[Byte]()
        for _ in range(length):
            x = x * 6364136223846793005 + 1442695040888963407
            body.append(alphabet[Int((x >> 33) % 4)])
        var s = String(unsafe_from_utf8=Span(body))
        var b = s.as_bytes()
        for start in range(length + 2):
            var expect = -1
            for i in range(start, length - 3):
                if (
                    b[i] == 0x2E
                    and b[i + 1] == 0x74
                    and b[i + 2] == 0x78
                    and b[i + 3] == 0x74
                ):
                    expect = i
                    break
            var got = _find_txt(s, start)
            if got != expect:
                assert_equal(
                    got, expect, String("len ", length, " from ", start)
                )


def test_learned_scan() raises:
    """`_learned_scan` against a byte loop at every length, over texts where
    a chunk holds several candidates and the first ones fail, whichever
    offsets are the probes; and that the scans before it hand over to it on
    such a text."""
    # The text repeats most of the literal, one case of the letters free, a
    # byte off at one place after another.
    comptime LIT = list_arr[UInt8, 5](
        [0x61, 0x62, 0x20, 0x31, 0x38], 0
    )  # "ab 18"
    comptime CL = list_arr[Bool, 5]([True, True, False, False, False], False)
    var lit = materialize[LIT]()
    var folds = _fold_bytes(materialize[CL]())
    var near = ["ab 17", "ab 28", "aB-18", "ac 18", "Xb 18", "ab"]
    var x = UInt64(5)
    var behind = 0
    for n in range(560):
        var text = List[Byte](capacity=n + 8)
        var with_match = n % 4 != 0
        while len(text) < n:
            x = x * 6364136223846793005 + 1442695040888963407
            var k = Int(x >> 33) % (64 if with_match else 63)
            var piece = near[k % 6] if k < 63 else String("Ab 18")
            for b in piece.as_bytes():
                text.append(b)
        text.resize(n, 0)
        var start = n % 7
        var want = -1
        var failed = -1
        for i in range(start, n - 4):
            if (
                (text[i] | 0x20) == 0x61
                and (text[i + 1] | 0x20) == 0x62
                and text[i + 2] == 0x20
                and text[i + 3] == 0x31
                and text[i + 4] == 0x38
            ):
                want = i
                break
            if (text[i] | 0x20) == 0x61 and text[i + 4] == 0x38:
                failed = i
        for probe in range(5):
            var got = _learned_scan(
                Span(text),
                start,
                lit.unsafe_ptr(),
                folds.unsafe_ptr(),
                5,
                probe,
            )
            if got != want:
                assert_equal(got, want, String("len ", n, " probe ", probe))
        # A candidate of the first pair of probes that fails, right in front
        # of the match.
        behind += Int(want >= 0 and failed >= max(0, want - 12))
    assert_true(behind > 100)
    # Nothing but the match, in each vector of a block of four.
    var blank = List[Byte](fill=UInt8(ord(".")), length=6 * 64)
    for at in range(len(blank) - 4):
        for k in range(5):
            blank[at + k] = lit[k]
        for probe in range(5):
            assert_equal(
                _learned_scan(
                    Span(blank),
                    0,
                    lit.unsafe_ptr(),
                    folds.unsafe_ptr(),
                    5,
                    probe,
                ),
                at,
            )
        for k in range(5):
            blank[at + k] = UInt8(ord("."))

    # The scans in front of it give up on such a text, and the search still
    # finds a match at any place behind that.
    comptime find = simd_find_literal_rare[lit=LIT, cl=CL, off_a=0, off_b=1]
    var hay = "ab 17ab 28ab-18ac 18" * 400
    var gate = _rare_scan[
        lit=LIT, cl=CL, off_a=0, off_b=1, adapt=True, paired=False
    ](hay.as_bytes(), 0)
    assert_true(gate < -1)
    assert_true(
        _rare_scan[lit=LIT, cl=CL, off_a=1, off_b=0, adapt=True, paired=True](
            hay.as_bytes(), -2 - gate
        )
        < -1
    )
    assert_equal(find(hay.as_bytes(), 0), -1)
    var n = hay.byte_length()
    for at in range(n % 97, n + 1, 97):
        var text = String()
        text += StringSpan(unsafe_from_utf8=hay.as_bytes()[:at])
        text += "AB 18"
        assert_equal(find(text.as_bytes()[: at + 4], 0), -1)
        text += StringSpan(unsafe_from_utf8=hay.as_bytes()[at:])
        assert_equal(find(text.as_bytes(), 0), at)


def test_memmem_caseless_positions() raises:
    # 'a' is caseless (matches 'a' and 'A'), 'b' is exact.
    def find_ab(s: String) -> Int:
        return simd_find_literal_rare[
            lit=_AB_LIT, cl=_AB_CL_A, off_a=0, off_b=1
        ](s.as_bytes(), 0)

    assert_equal(find_ab("ab"), 0)
    assert_equal(find_ab("Ab"), 0)
    assert_equal(find_ab("aB"), -1)
    assert_equal(find_ab("xxAbxx"), 2)
    assert_equal(find_ab(String("qA") * 40 + "Ab"), 80)


def test_probe_ties_take_the_widest_spread() raises:
    # A run literal: every rank ties, so the gate is the last offset and
    # the second probe the one farthest from it. Two probes at the end
    # (7 and 6) would pass at each of the 6 positions before a real
    # occurrence in "....aaaaaaaa".
    var run = List[UInt8](fill=UInt8(ord("a")), length=8)
    var exact = List[Bool](fill=False, length=8)
    var pr = select_probe_offsets(run, exact)
    assert_equal(pr[0], 7)
    assert_equal(pr[1], 0)
    assert_equal(pr[2], -1)
    # "aaab": whichever byte ranks rarer, the second probe is an 'a' tied
    # with the others, and offset 0 is the farthest from either gate.
    var aaab: List[UInt8] = [0x61, 0x61, 0x61, 0x62]
    assert_equal(
        select_probe_offsets(aaab, List[Bool](fill=False, length=4))[1], 0
    )
    # A caseless letter is as common as its two cases together: `z` is
    # rarer than `x` alone, not with `Z`. The third offset is the rarest
    # one that is left.
    var zx: List[UInt8] = [0x7A, 0x78]
    assert_equal(select_probe_offsets(zx, [False, False])[0], 0)
    assert_equal(select_probe_offsets(zx, [True, False])[0], 1)
    var exzq: List[UInt8] = [0x65, 0x78, 0x7A, 0x71]
    var four = select_probe_offsets(exzq, List[Bool](fill=False, length=4))
    assert_equal(four[0], 2)
    assert_equal(four[1], 3)
    assert_equal(four[2], 1)


# "sherlock holmes!!" (17 bytes): letters caseless, the space and the two
# '!' exact — verified as two overlapping 16-byte chunks, or one byte at a
# time below LIT_VERIFY_VEC_MIN.
comptime _SH_BYTES = "sherlock holmes!!"
comptime _SH_N = 17


def _sh_lit() -> List[UInt8]:
    var out = List[UInt8]()
    for b in _SH_BYTES.as_bytes():
        out.append(b)
    return out^


def _sh_cl() -> List[Bool]:
    var out = List[Bool]()
    for b in _SH_BYTES.as_bytes():
        out.append(b >= 0x61 and b <= 0x7A)
    return out^


comptime _SH_LIT = list_arr[UInt8, _SH_N](_sh_lit(), 0)
comptime _SH_CL = list_arr[Bool, _SH_N](_sh_cl(), False)


def test_memmem_long_literal_vector_verify() raises:
    assert_true(_SH_N >= LIT_VERIFY_VEC_MIN)

    def find(s: String) -> Int:
        # Probes on the two '!' (offsets 16 and 15): every near miss
        # below passes both and is decided by the verify alone.
        return simd_find_literal_rare[
            lit=_SH_LIT, cl=_SH_CL, off_a=16, off_b=15
        ](s.as_bytes(), 0)

    var pad = String("-") * 70
    for lead in [String(""), String("-") * 3, pad, pad + pad]:
        var at = lead.byte_length()
        assert_equal(find(lead + "sherlock holmes!!" + pad), at)
        assert_equal(find(lead + "SHERLOCK HoLmEs!!"), at)
        # One byte off, at the first, a middle and the last-but-probes
        # position; then the real one after it.
        for miss in [
            "therlock holmes!!",
            "sherlock_holmes!!",
            "sherlock holmez!!",
        ]:
            assert_equal(find(lead + miss + pad), -1)
            assert_equal(find(lead + miss + "Sherlock Holmes!!"), at + _SH_N)
        # The |0x20 fold applies to the caseless (letter) lanes only:
        # NUL | 0x20 is the space, which is an exact position.
        assert_equal(find(lead + "sherlock\x00holmes!!" + pad), -1)


def test_search_literal_probe_and_hint() raises:
    # `search` asks the required-literal question itself, from
    # `pos + min_offset`, and hands a hit to the walk as its first
    # literal position: every start position must still agree with the
    # Pike VM, the literal present, absent, and present only before `pos`.
    comptime T = Regex["\\w+\\.txt"]
    assert_true(T._use_rev_literal)
    var re = T()
    for text in [
        String(""),
        String("a.txt"),
        String(".txt"),
        String("ab.txt cd.tx"),
        String("x.txt y.txt"),
        String("no literal in this line at all"),
        String("-") * 60 + "log.txt",
        String("a.txt") + String(" ") * 251,
        String("b.txt") + String(" ") * 252,
    ]:
        for pos in range(min(text.byte_length(), 70) + 2):
            var got = re.search(text, pos)
            var want = re._pike_search(text, pos)
            if (
                got.matched != want.matched
                or got.start != want.start
                or got.end != want.end
            ):
                assert_equal(got.matched, want.matched, String(text, " @", pos))
                assert_equal(got.start, want.start, String(text, " @", pos))
                assert_equal(got.end, want.end, String(text, " @", pos))


# --- Hand-picked engine semantics -------------------------------------------


def _agree[p: StaticString](input: String, label: String) raises:
    var re = Regex[p]()
    var got = re.search(input)
    var exp = re._pike_search(input)
    assert_equal(got.matched, exp.matched, String(label, " search.matched"))
    if exp.matched:
        assert_equal(got.start, exp.start, String(label, " search.start"))
        assert_equal(got.end, exp.end, String(label, " search.end"))
    var got_f = re.finditer(input)
    var exp_f = re._pike_finditer(input)
    assert_equal(len(got_f), len(exp_f), String(label, " finditer len"))
    comptime NS = Regex[p]._num_slots
    for i in range(len(got_f)):
        for k in range(NS):
            assert_equal(
                got_f[i].slots[k],
                exp_f[i].slots[k],
                String(label, " finditer[", i, "].slots[", k, "]"),
            )


def _verdicts[p: StaticString](input: String, label: String) raises:
    """`is_match` from every start of `input` against the Pike VM."""
    var re = Regex[p]()
    for pos in range(input.byte_length() + 1):
        assert_equal(
            re.is_match(input, pos),
            re._pike_search(input, pos).matched,
            String(label, " is_match @", pos),
        )


def test_literal_occurrence_outside_any_match() raises:
    # ".txt" preceded by letters when digits are required: the literal
    # test passes, the scan must still miss.
    _agree["\\d+\\.txt"]("abc.txt", "letters before .txt")
    _agree["\\d+\\.txt"](".txt", ".txt alone")
    _agree["\\d+\\.txt"]("a.txt 9.txt b.txt", "mixed hits and misses")
    # Bounded-gap (effect (b)) patterns with literal occurrences the
    # skip must step over or land on — strategy pinned ON.
    assert_true(Regex["[0-9]{2,5}xy"]._use_rev_literal)
    _agree["[0-9]{2,5}xy"]("xy 1xy 12xy", "bare and short xy")
    _agree["[0-9]{2,5}xy"]("axy bxy 123xy xy", "letters before xy")
    assert_true(Regex["[ab]{0,3}foo"]._use_rev_literal)
    _agree["[ab]{0,3}foo"]("zzfoo abfoo", "non-class bytes before foo")
    # Off-lane control (Teddy owns the literal alternation): same input
    # shape, different engine, same answers.
    assert_false(Regex["(foo|bar)\\.txt"]._use_rev_literal)
    _agree["(foo|bar)\\.txt"]("xx.txt foo.txt", "control: early false literal")


def test_reverse_inner_lane_and_safety() raises:
    # Effect (c), an unbounded gap: the reverse walk over the prefix
    # starts the scan. On when some literal byte is one the prefix never
    # consumes, or when a disjoint separator class precedes the literal.
    assert_true(Regex["\\w+\\.txt"]._use_rev_inner)
    assert_true(Regex["[a-z]+://[^ ]+"]._use_rev_inner)
    assert_true(Regex["(\\w+)@(\\w+)\\.com"]._use_rev_inner)
    assert_true(Regex["\\w+\\s+Holmes"]._use_rev_inner)
    # Off: the prefix can contain the literal and nothing separates them.
    assert_false(Regex["\\w+Holmes"]._use_rev_inner)
    assert_false(Regex[".*foo"]._use_rev_inner)
    # Bounded gaps take it too when it is safe; the first-separator rule
    # (Rust's `\\s[A-Za-z]{0,12}ing`) admits a class that starts the match.
    assert_true(Regex["[0-9]{2,5}xy"]._use_rev_inner)
    assert_true(Regex["\\s[a-zA-Z]{0,12}ing\\s"]._use_rev_inner)
    # Its classic end is not provably the leftmost-first one, so a
    # confirmed start takes the forward walk for the end — and keeps the
    # start, with no reverse walk (the `_agree` sweep below checks it).
    assert_false(Regex["\\s[a-zA-Z]{0,12}ing\\s"]._lf_anchored_classic)
    # Unsafe bounded gaps keep effect (b), the scan-start skip.
    assert_false(Regex["[a-z]{2,5}xy"]._use_rev_inner)
    assert_true(Regex["[a-z]{2,5}xy"]._use_rev_literal)


def test_reverse_inner_semantics() raises:
    # The separator shape: an earlier occurrence inside a later match's
    # prefix (the walk from the second "Holmes" runs into its floor
    # alive, and the plain scan answers), adjacent matches, misses.
    _agree["\\w+\\s+Holmes"]("Holmes Holmes", "occurrence in prefix")
    _agree["\\w+\\s+Holmes"]("a Holmes b Holmes", "two matches")
    _agree["\\w+\\s+Holmes"]("xHolmes  Holmes", "no separator first")
    _agree["\\w+\\s+Holmes"]("Holmes", "literal alone")
    # Inner literal: failed anchored probes ("Holmes." / "Holmes,") move
    # on to the next occurrence; a probe that walks past the next
    # occurrence hands the call to the plain scan.
    _agree["\\w+\\s+Holmes\\s+\\w+"](
        "a Holmes. b Holmes, c Holmes d", "failed probes then hit"
    )
    _agree["\\w+\\s+Holmes\\s+\\w+"](
        "a Holmes Holmes. b", "probe runs over the next occurrence"
    )
    _agree["\\w+\\s+Holmes\\s+\\w+"]("x Holmes\ty z Holmes", "tab")
    # The reverse walk from the second literal is alive at the first.
    comptime A = "\\w+\\s+Holmes\\s+\\w+"
    _agree[A]("a HolmesX Holmes b", "over the floor")
    _verdicts[A]("a HolmesX Holmes b", "over the floor")
    # ...and no start is found up to there: it lies in front of it.
    comptime D = "\\d\\w*\\s+Holmes"
    assert_true(Regex[D]._use_rev_inner)
    _agree[D]("1aHolmesX Holmes", "start before the floor")
    _verdicts[D]("1aHolmesX Holmes", "start before the floor")
    # A long word in front: is_match()'s probe has its own walk for that.
    var far = String("w") * 70 + " Holmes"
    _verdicts[A](far + ".", "long word, no match")
    _verdicts[A](far + ". a Holmes b", "... then one")
    _verdicts[A](far + " b", "long word, match")
    # A failed probe that has read past the next start: the scan decides.
    comptime U = "[a-z]+://[a-z:/]+ "
    assert_true(Regex[U]._use_rev_inner)
    for s in [" aa://bb://cc", " aa://bb://c9 x://y "]:
        _agree[U](s, s)
        _verdicts[U](s, s)
    # Anchors on both ends of the confirm: `^` decides the reverse walk at
    # a newline, `\\b` the probe (and the end) at the byte behind.
    comptime B = "(?m)^\\w+\\s+Holmes\\b"
    assert_true(Regex[B]._use_rev_inner)
    for s in [
        "a b Holmes\nMr Holmesx\nMr Holmes",
        "x\nMr Holmes, Dr Holmes",
        "a\nb Holmes",
    ]:
        _agree[B](s, s)
        _verdicts[B](s, s)
    # Captures, but no attempt at the start: the probe says where to scan.
    comptime C = "(\\w+)\\s+(?:Holmes)+"
    assert_true(Regex[C]._use_rev_inner and Regex[C]._use_dfa_span)
    assert_false(Regex[C]._ri_attempt)
    _agree[C]("Holmes, Mr HolmesHolmes a Holme", "captures by the scan")
    # First separator, bounded gap.
    _agree["\\s[a-zA-Z]{0,12}ing\\s"](
        " sing along ringing\nthings kingthing inging ", "ing words"
    )


def test_backtracker_literal_window() raises:
    # Backtracker lane: a required literal at a small bounded offset
    # window picks the start candidates (`_use_bt_window`). A single rare
    # byte at a fixed offset — one candidate per `x`:
    comptime S = Regex["[a-q][^u-z]{13}x"]
    assert_true(S._use_bt_window)
    _agree["[a-q][^u-z]{13}x"]("abcdefghijklmnx aqqqqqqqqqqqqqx", "fixed")
    _agree["[a-q][^u-z]{13}x"](
        String("x") * 20 + "a" + String("b") * 13 + "x", "x before starts"
    )
    _agree["[a-q][^u-z]{13}x"]("zzzzzzzzzzzzzzzzx", "no start class")
    # A window [2, 4] whose literal also occurs inside the run before it
    # (the lookahead keeps the pattern on the backtracker).
    comptime T = Regex["(?=\\w)(\\w{2,4})ab"]
    assert_true(T._use_bt_window)
    _agree["(?=\\w)(\\w{2,4})ab"]("xxab abab ababab", "window")
    _agree["(?=\\w)(\\w{2,4})ab"]("ab xab xxxxxab", "short and long runs")
    # One byte in either case.
    comptime U = Regex["(?is)(?<!b).a"]
    assert_true(U._use_bt_window)
    _agree["(?is)(?<!b).a"]("\tAab-A", "the upper-case one is first")
    _agree["(?is)(?<!b).a"]("-" * 70 + "bAxA", "past a vector")


def test_matches_at_edges_and_adjacent() raises:
    _agree["\\w+\\.txt"]("a.txt", "whole input")
    _agree["\\w+\\.txt"]("a.txtb.txt", "adjacent literals")
    _agree["\\w+\\.txt"]("a.txt b.txt", "two matches")
    _agree["\\w+\\.txt"]("x.txt" + String(" ") * 40 + "y.txt", "far apart")
    _agree["[a-z]+://[^ ]+"]("a://b", "whole input")
    _agree["[a-z]+://[^ ]+"]("x a://b c://d", "two matches")
    _agree["[a-z]+://[^ ]+"]("://x", "no run before literal")
    _agree["\\w+\\.txt"]("", "empty input")
    _agree["\\w+\\.txt"](".txt.txt", "literal twice no word char")


def test_anchored_variants_agree() raises:
    # Line anchors compose with the prefilter: the literal test only ever
    # skips positions no match can occupy, whatever the anchors demand.
    _agree["\\w+\\.txt$"]("a.txt b.txt", "eol anchor")
    _agree["\\w+\\.txt$"]("a.txt b.txtx", "eol anchor tail miss")
    _agree["(?m)\\w+\\.txt$"]("a.txt\nb.txt c.txt\n", "multiline eol")
    _agree["(?m)^\\w+\\.txt"]("a.txt\nxb.txt\nc.txt", "multiline bol")


def test_long_gap_stays_linear() raises:
    # The brief's backscan-guard shape: 10 KB of `a` then ".txt" with
    # `\d+\.txt`. With the (a)/(b) design there is no leftward walk — one
    # memmem, one forward scan, a miss.
    var input = String("a") * (10 * 1024) + ".txt"
    var re = Regex["\\d+\\.txt"]()
    assert_false(re.search(input).matched)
    assert_false(re._pike_search(input).matched)
    # And with digits it is a hit whose start the reverse walk recovers.
    var hit = String("a") * (10 * 1024) + "12.txt"
    var r = re.search(hit)
    assert_true(r.matched)
    assert_equal(r.start, 10 * 1024)
    assert_equal(r.end, 10 * 1024 + 6)


def test_bounded_gap_skip_finds_leftmost() raises:
    # Effect (b): the candidate pipeline starts at lit_pos - max_offset.
    # The pattern must actually HOLD the strategy (an earlier version
    # used a Teddy-owned alternation here and never reached the skip).
    comptime S = Regex["[0-9]{2,5}xy"]
    assert_true(S._use_rev_literal)
    assert_equal(S._inner_lit.max_offset, 5)
    var re = S()
    # A bare "xy" (never a match: no digits before it) every 6 bytes,
    # then real matches: every _lf_next_match call skips ahead of a
    # false literal occurrence and must still report the leftmost match.
    var input = String("xy ab ") * 30 + "12345xy 99xy tail"
    var spans = re.finditer(input)
    var exp = re._pike_finditer(input)
    assert_equal(len(spans), len(exp))
    for i in range(len(spans)):
        assert_equal(spans[i].start, exp[i].start)
        assert_equal(spans[i].end, exp[i].end)
    # A match whose start is EXACTLY lit_pos - max_offset survives the
    # skip landing right on it.
    var edge = String("......") + "12345xy"
    var r = re.search(edge)
    assert_true(r.matched)
    assert_equal(r.start, 6)
    assert_equal(r.end, 13)
    # And a min_offset == 0 shape, where the literal alone is a match.
    comptime T = Regex["[ab]{0,3}foo"]
    assert_true(T._use_rev_literal)
    var re2 = T()
    var input2 = String("zzfoo abfoo foo")
    var s2 = re2.finditer(input2)
    var e2 = re2._pike_finditer(input2)
    assert_equal(len(s2), len(e2))
    for i in range(len(s2)):
        assert_equal(s2[i].start, e2[i].start)
        assert_equal(s2[i].end, e2[i].end)


# --- Differentials vs the Pike VM -------------------------------------------


def _lcg_text(seed: Int, n: Int, alphabet: List[String]) -> String:
    """LCG text of exactly `n` bytes; symbols come off the high bits and
    may be multi-byte, so the text stays valid UTF-8. When the next
    symbol would overrun `n`, the first (single-byte) symbol fills in."""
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
    var got_s = re.search(input)
    var exp_s = re._pike_search(input)
    assert_equal(got_s.matched, exp_s.matched, String(label, " search.matched"))
    if exp_s.matched:
        assert_equal(got_s.start, exp_s.start, String(label, " search.start"))
        assert_equal(got_s.end, exp_s.end, String(label, " search.end"))

    var got_m = re.match(input)
    var exp_m = re._pike_match(input)
    assert_equal(got_m.matched, exp_m.matched, String(label, " match.matched"))
    if exp_m.matched:
        assert_equal(got_m.end, exp_m.end, String(label, " match.end"))

    var got_f = re.finditer(input)
    var exp_f = re._pike_finditer(input)
    assert_equal(len(got_f), len(exp_f), String(label, " finditer len"))
    comptime NS = Regex[p]._num_slots
    for i in range(len(got_f)):
        assert_equal(
            got_f[i].start,
            exp_f[i].start,
            String(label, " finditer[", i, "].start"),
        )
        assert_equal(
            got_f[i].end, exp_f[i].end, String(label, " finditer[", i, "].end")
        )
        for k in range(NS):
            assert_equal(
                got_f[i].slots[k],
                exp_f[i].slots[k],
                String(label, " finditer[", i, "].slots[", k, "]"),
            )

    var got_a = re.findall(input)
    var exp_a = re._pike_findall(input)
    assert_equal(len(got_a), len(exp_a), String(label, " findall len"))
    for i in range(len(got_a)):
        assert_equal(got_a[i], exp_a[i], String(label, " findall[", i, "]"))

    assert_equal(
        re.replace(input, "<\\0>"),
        re._pike_replace(input, "<\\0>"),
        String(label, " replace"),
    )

    var got_p = re.split(input)
    var exp_p = re._pike_split(input)
    assert_equal(len(got_p), len(exp_p), String(label, " split len"))
    for i in range(len(got_p)):
        assert_equal(got_p[i], exp_p[i], String(label, " split[", i, "]"))


def _differential[
    p: StaticString
](alphabet: List[String], label: String) raises:
    """4 seeds x 11 SIMD-boundary lengths = 44 inputs per pattern."""
    for seed in [1, 7, 99, 4242]:
        for n in [15, 16, 17, 31, 32, 33, 63, 64, 65, 120, 600]:
            var data = _lcg_text(seed, n, alphabet)
            _assert_pike_agreement[p](
                data, String(label, " seed=", seed, " n=", n)
            )


def _txt_alphabet() -> List[String]:
    # Plants full matches ("9.txt"), literal occurrences that are not in
    # any match for the digit variant (".txt" after letters), near-misses
    # that hit the probe pair (".tx"), newlines, and multi-byte
    # characters so scans cross bytes >= 0x80.
    return [
        "a",
        "b",
        "t",
        "x",
        ".",
        "9",
        " ",
        "\n",
        "é",
        "€",
        ".txt",
        "9.txt",
        "ab.txt",
        ".tx",
        "txt",
    ]


def _url_alphabet() -> List[String]:
    return [
        "a",
        "z",
        ":",
        "/",
        " ",
        "\n",
        "é",
        "€",
        "://",
        "a://b",
        ":/",
        "//",
    ]


def test_differential_suffix_literal() raises:
    _differential["\\w+\\.txt"](_txt_alphabet(), "\\w+\\.txt")
    _differential["\\d+\\.txt"](_txt_alphabet(), "\\d+\\.txt")
    _differential[".+\\.txt{1}"](_txt_alphabet(), ".+\\.txt")
    _differential["[ab]+z\\.txt"](
        ["a", "b", "z", ".", " ", "\n", "z.txt", "bz.txt", ".txt", "é"],
        "[ab]+z\\.txt",
    )


def test_differential_inner_literal() raises:
    _differential["[a-z]+://[^ ]+"](_url_alphabet(), "[a-z]+://[^ ]+")
    _differential["[a-z]+://"](_url_alphabet(), "[a-z]+://")


def test_differential_bounded_gap() raises:
    # Effect (b) live on every pattern here — strategy pinned, so the
    # coverage cannot silently reopen. (The literal alternations that
    # LOOK bounded, `(?:foo|bar)\\.txt`, are Teddy-owned; one lives in
    # the controls test.)
    assert_true(Regex["[ab]{0,3}foo"]._use_rev_literal)
    _differential["[ab]{0,3}foo"](
        ["a", "b", "f", "o", " ", "\n", "foo", "afoo", "bbfoo", "fo", "é"],
        "[ab]{0,3}foo",
    )
    assert_true(Regex["[0-9]{2,5}xy"]._use_rev_literal)
    _differential["[0-9]{2,5}xy"](
        [
            "0",
            "1",
            "9",
            "x",
            "y",
            " ",
            "\n",
            "xy",
            "12xy",
            "999999xy",
            "axy",
            "é",
        ],
        "[0-9]{2,5}xy",
    )
    assert_true(Regex[".{0,2}foo"]._use_rev_literal)
    # ASCII-only alphabet: `.` consumes single bytes, so a match could
    # otherwise start inside a multi-byte character and findall's String
    # slice would be rejected under -D ASSERT=all on every lane alike.
    _differential[".{0,2}foo"](
        ["a", "z", "f", "o", ".", " ", "\n", "foo", "xfoo", "ofo"],
        ".{0,2}foo",
    )
    assert_true(Regex["[ab]?[cd]?foo"]._use_rev_literal)
    _differential["[ab]?[cd]?foo"](
        ["a", "b", "c", "d", "f", "o", " ", "\n", "foo", "acfoo", "bfoo", "é"],
        "[ab]?[cd]?foo",
    )


def test_differential_caseless() raises:
    _differential["(?i)\\d+href"](
        [
            "1",
            "9",
            "h",
            "r",
            "e",
            "f",
            "H",
            " ",
            "\n",
            "href",
            "HREF",
            "9href",
            "1HrEf",
            "é",
        ],
        "(?i)\\d+href",
    )


def test_differential_capture_lane() raises:
    _differential["(\\w+)@(\\w+)\\.com"](
        [
            "a",
            "u",
            "@",
            ".",
            "c",
            "o",
            "m",
            " ",
            "\n",
            ".com",
            "u@v.com",
            "@x.com",
            "a.com",
            "é",
        ],
        "(\\w+)@(\\w+)\\.com",
    )


def test_differential_controls_off_strategy() raises:
    # Same shapes with the strategy off (scanner present): the lane must
    # behave identically with and without the literal test.
    _differential["x[ab]*\\.txt"](
        ["x", "a", "b", ".", " ", "\n", "x.txt", "xab.txt", ".txt", "é"],
        "x[ab]*\\.txt",
    )
    _differential["http://[a-z]+"](
        ["h", "t", "p", ":", "/", "a", " ", "\n", "http://ab", "http:/", "é"],
        "http://[a-z]+",
    )
    # Bounded-gap-LOOKING literal alternation: Teddy-owned, off-strategy.
    assert_false(Regex["(?:foo|bar)\\.txt"]._use_rev_literal)
    _differential["(?:foo|bar)\\.txt"](
        [
            "f",
            "o",
            "b",
            "a",
            "r",
            ".",
            " ",
            "\n",
            "foo",
            "bar",
            ".txt",
            "foo.txt",
            "bar.txt",
            "é",
        ],
        "(?:foo|bar)\\.txt",
    )


# --- The early-no-match path is fast ----------------------------------------


def test_early_no_match_is_fast() raises:
    # 64 KB whose every token carries '.' (the required byte) but never
    # ".txt": with the strategy, search is one memmem; without it, the
    # unanchored LF scan walks the whole input bouncing between the
    # class-run and partial-literal states. Generous bound: the memmem
    # path must be at least 4x faster than the raw scan it replaces
    # (measured ~10-20x; the row reverse_suffix_search_64KB tracks it).
    comptime S = Regex["\\w+\\.txt"]
    assert_true(S._use_rev_literal)
    var re = S()
    var input = String("wo.rd tx.ttx ") * (64 * 1024 // 13)
    var bytes = input.as_bytes()
    assert_false(re.search(input).matched)

    comptime ROUNDS = 7
    comptime CALLS = 10
    var t_search = Int.max
    var t_scan = Int.max
    for _ in range(ROUNDS):
        var t0 = perf_counter_ns()
        for _ in range(CALLS):
            keep(re.search(input).matched)
        var t1 = perf_counter_ns()
        for _ in range(CALLS):
            var accel = True
            keep(re._lf_find_end(bytes, 0, accel))
        var t2 = perf_counter_ns()
        if t1 - t0 < t_search:
            t_search = t1 - t0
        if t2 - t1 < t_scan:
            t_scan = t2 - t1
    assert_true(
        4 * t_search < t_scan,
        String(
            "early-no-match not fast enough: search ",
            t_search,
            " ns vs scan ",
            t_scan,
            " ns",
        ),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
