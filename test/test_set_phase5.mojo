"""Phase-5 tests: start-of-match (set_reverse.mojo, set_pike SOM).

`scan_som` reports `(id, start, end)` where `start` is the LEFTMOST start
of any match of `id` ending at `end`. Two independent implementations
back it — a determinized reverse automaton walked leftward, and
per-thread start slots in the Pike VM — so most of the confidence here
comes from differentials between them, on top of expectations derived
from CPython (`tools/set_oracle.py::sweep_ctx_som`, the O(n²) sweep;
anchored cases here are hand-derived).

`scan_spans` filters that stream to per-id leftmost non-overlapping
spans. It is leftmost-LONGEST, not CPython's leftmost-first; the tests
pin both the (large) region where they agree and the exact divergence.
"""

from emberregex import SetSpan, RegexSet
from emberregex.set_nfa import build_union_nfa
from emberregex.set_engine import (
    _cand_pop,
    _cand_push,
    _first_start,
    _SpanCand,
    _StartMap,
)
from emberregex.set_pike import PikeReverse, set_pike_scan, set_pike_som_scan
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def assert_spans(
    got: List[SetSpan], expected: List[SetSpan], label: String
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


def _lcg_bytes(seed: Int, n: Int, alphabet: List[Byte]) -> List[Byte]:
    var out = List[Byte]()
    var x = seed
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(alphabet[x % len(alphabet)])
    return out^


def _differential[
    patterns: List[String]
](alphabet: List[Byte], label: String) raises:
    """Reverse automaton vs the SOM-carrying Pike over LCG inputs."""
    var db = RegexSet[patterns]()
    # The database already holds the materialized union NFA: rebuilding
    # it here elaborated the runtime parser + union builder into every
    # instantiation of this helper.
    ref unfa = db._nfa
    for seed in [3, 29, 83, 251, 1009]:
        for n in [0, 1, 2, 3, 5, 8, 13, 16, 17, 31, 32, 33, 64, 65, 100]:
            var data = _lcg_bytes(seed, n, alphabet)
            var got = db.scan_som(Span(data))
            var want = set_pike_som_scan(unfa, Span(data))
            assert_spans(got, want, String(label, " seed=", seed, " n=", n))


# --- Contract, against the CPython sweep ------------------------------------


def test_som_reverse_lane_selected() raises:
    comptime S = RegexSet[["ERROR", "\\d+ms", "a+b"]]
    comptime use_rdfa = S._use_rdfa
    assert_true(use_rdfa)


def test_som_basic() raises:
    var db = RegexSet[["ERROR", "\\d+ms", "a+b"]]()
    assert_spans(
        db.scan_som("x ERROR 1500ms zaaab"),
        [SetSpan(0, 2, 7), SetSpan(1, 8, 14), SetSpan(2, 16, 20)],
        "som basic",
    )
    assert_spans(db.scan_som(""), List[SetSpan](), "som empty")


def test_som_overlapping_ends() raises:
    # `\d+ms` on "1500ms" could start at 8..11; SOM must report the
    # leftmost (8), and `a+b` the run start, not the last `a`.
    var db = RegexSet[["ab|b", "c+"]]()
    assert_spans(
        db.scan_som("xabccb"),
        [
            SetSpan(0, 1, 3),
            SetSpan(1, 3, 4),
            SetSpan(1, 3, 5),
            SetSpan(0, 5, 6),
        ],
        "som overlapping",
    )


def test_som_does_not_step_past_a_pending_bol() raises:
    # The reverse automaton keeps BOL kinds as pending members; it must
    # not follow their predecessors on a byte that cannot resolve them
    # (`x^` never holds mid-input), or the start walks past the true
    # start. BOL_MULTILINE resolves on the '\n' transition and IS stepped
    # past there.
    var db = RegexSet[["(?:x^y|y)", "zzz"]]()
    var unfa = build_union_nfa(["(?:x^y|y)", "zzz"])
    assert_spans(
        db.scan_som("xy"), set_pike_som_scan(unfa, "xy".as_bytes()), "x^y"
    )
    assert_spans(db.scan_som("xy"), [SetSpan(0, 1, 2)], "x^y exact")
    var dbm = RegexSet[["(?m)(?:x^y|y)", "(?m)(?:x\n^y|y)"]]()
    var unfam = build_union_nfa(["(?m)(?:x^y|y)", "(?m)(?:x\n^y|y)"])
    for input in ["xy", "x\ny", "xzy", "yx\ny"]:
        assert_spans(
            dbm.scan_som(input),
            set_pike_som_scan(unfam, input.as_bytes()),
            String("(?m) ", input),
        )
    assert_spans(
        dbm.scan_som("x\ny"),
        [SetSpan(0, 2, 3), SetSpan(1, 0, 3)],
        "(?m) x\\ny exact",
    )


def test_som_shared_end() raises:
    # Three ids ending at the same position, each with its own start —
    # one leftward walk serves all of them.
    var db = RegexSet[["abc", "bc", "c"]]()
    assert_spans(
        db.scan_som("zabc"),
        [SetSpan(0, 1, 4), SetSpan(1, 2, 4), SetSpan(2, 3, 4)],
        "som shared end",
    )


def test_som_star_leftmost() raises:
    var db = RegexSet[["a*b"]]()
    assert_spans(
        db.scan_som("aab b"),
        [SetSpan(0, 0, 3), SetSpan(0, 4, 5)],
        "som star",
    )


# --- Anchors: the reverse automaton's deferred BOL case ---------------------


def test_som_bol_anchors() raises:
    # A BOL anchor sits behind the match start, so the reverse walk can
    # only resolve it once it knows input[p-1] — the bol0 / bolnl slices.
    var db = RegexSet[["^ab+", "(?m)^cd"]]()
    assert_spans(
        db.scan_som("abb"), [SetSpan(0, 0, 2), SetSpan(0, 0, 3)], "^ at 0"
    )
    assert_spans(db.scan_som("xabb"), List[SetSpan](), "^ mid-input")
    assert_spans(db.scan_som("x\ncd"), [SetSpan(1, 2, 4)], "(?m)^ after \\n")
    assert_spans(db.scan_som("xcd"), List[SetSpan](), "(?m)^ mid-line")


def test_som_entry_is_a_pending_bol_anchor() raises:
    # A pattern whose fragment ENTRY is the BOL anchor state itself (no
    # leading flag group in front of it). The reverse closure keeps that
    # anchor in the set unresolved, and the `norm` slice used to count it
    # as a start: every position the body matched from became one, so the
    # match ending at 4 was reported from 1 — mid-line — instead of 3.
    # (A plain `^` hid this: its real start, 0, is always further left.)
    comptime S = RegexSet[["(?m:^[b\\n]+)"]]
    comptime use_rdfa = S._use_rdfa
    assert_true(use_rdfa)
    var db = RegexSet[["(?m:^[b\\n]+)"]]()
    assert_spans(db.scan_som("xb\nb"), [SetSpan(0, 3, 4)], "line start only")
    # The same with an empty match: `^b*` has one at 0 only.
    var star = RegexSet[["^b*"], True]()
    assert_spans(star.scan_spans("bb"), [SetSpan(0, 0, 2)], "no empty at 2")
    assert_spans(star.scan_spans("ab"), [SetSpan(0, 0, 0)], "empty at 0")


def test_som_eol_anchors() raises:
    # EOL resolves during the reverse closure (the byte just consumed IS
    # input[p]), so these need no slice.
    var db = RegexSet[["a+$", "(?m)b+$"]]()
    assert_spans(db.scan_som("xaa"), [SetSpan(0, 1, 3)], "$ at end")
    assert_spans(db.scan_som("bb\nx"), [SetSpan(1, 0, 2)], "(?m)$ before \\n")


def test_som_both_anchors() raises:
    var db = RegexSet[["^a+$"]]()
    assert_spans(db.scan_som("aaa"), [SetSpan(0, 0, 3)], "^a+$ whole")
    assert_spans(db.scan_som("aaab"), List[SetSpan](), "^a+$ no match")


# --- Every start, not only the leftmost -------------------------------------


def _assert_starts_agree[
    patterns: List[String], allow_empty: Bool
](inputs: List[String], label: String) raises:
    """For every (id, end, floor): the first start `>= floor` the reverse
    lane records (`_starts_into` — the reverse DFA, or the union NFA
    walked leftwards on sets without one) against a forward run of the
    SOM-carrying Pike windowed to `[floor, end]`.

    `scan_som` only ever shows the LEFTMOST start of an end, which hides a
    reverse table that reports too many starts or loses all but one."""
    var db = RegexSet[patterns, allow_empty]()
    comptime np = RegexSet[patterns, allow_empty].num_patterns
    var rev = PikeReverse()
    for inp in inputs:
        var data = inp.as_bytes()
        var n = len(data)
        for floor in range(n + 1):
            var want = List[Int](fill=-1, length=(n + 1) * np)
            for sp in set_pike_som_scan(db._nfa, data, floor, n):
                want[sp.end * np + sp.id] = sp.start
            for id in range(np):
                for end in range(floor, n + 1):
                    var bits = List[UInt64](
                        fill=0, length=((end - floor) >> 6) + 1
                    )
                    db._starts_into(data, id, end, floor, bits, 0, rev)
                    assert_equal(
                        _first_start(bits, _SpanCand(-1, end, 0, floor), floor),
                        want[end * np + id],
                        String(
                            label, " id=", id, " end=", end, " floor=", floor
                        ),
                    )


def test_starts_from_every_floor() raises:
    # A BOL_MULTILINE anchor in the MIDDLE of a pattern, reached through
    # the loop's SPLIT rather than straight from a consuming state. The
    # reverse step on '\n' continued from the anchor's own predecessors
    # only, so the match had no start at all: scan_som said (0, -1, 4)
    # and scan_spans dropped it.
    comptime A = RegexSet[["a\\n+(?m:^)b"]]
    comptime a_rdfa = A._use_rdfa
    assert_true(a_rdfa)
    var a = RegexSet[["a\\n+(?m:^)b"]]()
    assert_spans(a.scan_som("a\n\nb"), [SetSpan(0, 0, 4)], "through the loop")
    _assert_starts_agree[["a\\n+(?m:^)b"], False](
        ["a\n\nb", "a\nb\n\n\nba\na\nb"], "split behind ^"
    )
    # An EOL anchor right behind a BOL one needs the byte AFTER the
    # position when the walk is already one step past it, so such a union
    # stays off the reverse DFA (this one, a Rose-lane set, had no start
    # for "foox\n" either).
    comptime E = RegexSet[["(?m)foox\\n$^", "barbaz"]]
    comptime e_rdfa = E._use_rdfa
    assert_false(e_rdfa)
    _assert_starts_agree[["(?m)foox\\n$^", "barbaz"], False](
        ["foox\n\ny barbaz", "foox\ny foox\n"], "$ behind ^"
    )
    # Entry anchors (the bol0 / bolnl slices), and the lane without a
    # reverse DFA, where the union NFA is walked leftwards.
    _assert_starts_agree[["^ab+", "(?m)^cd"], False](
        ["abb\ncd\nabcd", "cd\n\ncdab"], "entry ^"
    )
    _assert_starts_agree[["\\bab|b+"], False](
        ["abb b ab", "b abbb"], "pike lane"
    )


# --- Scanning a window -------------------------------------------------------


def _assert_windows_agree[
    patterns: List[String], allow_empty: Bool = False
](inputs: List[String], label: String) raises:
    """`scan` / `scan_som` over every `[pos, endpos)`, out-of-range ones
    included, against the SOM-carrying Pike started at `pos` on the input
    cut at `endpos`."""
    var db = RegexSet[patterns, allow_empty]()
    for inp in inputs:
        var data = inp.as_bytes()
        var n = len(data)
        for pos in range(-1, n + 2):
            for endpos in range(-1, n + 2):
                var lo = min(max(pos, 0), n)
                var hi = min(max(endpos, 0), n)
                var want = List[SetSpan]()
                if lo <= hi:
                    want = set_pike_som_scan(db._nfa, data[:hi], lo)
                var tag = String(label, " ", repr(inp), " ", pos, " ", endpos)
                assert_spans(db.scan_som(inp, pos, endpos), want, tag)
                var ends = db.scan(inp, pos, endpos)
                assert_equal(len(ends), len(want), tag)
                for i in range(len(want)):
                    assert_equal(ends[i].id, want[i].id, tag)
                    assert_equal(ends[i].end, want[i].end, tag)


def test_window_sees_what_is_before_it() raises:
    # Four ways a scan starts in the middle: `input[pos:]` as it is (no
    # anchor looks left, or only `(?m)^` and a newline is there), with one
    # byte of context and the reverse DFA to drop what starts on it, and
    # the Pike VM.
    comptime F: List[String] = ["ERROR", "\\d+ms", "GET /[a-z]+"]
    comptime A: List[String] = ["^ab+", "(?m)^cd"]
    comptime L: List[String] = ["a\\n+(?m:^)b"]
    comptime W: List[String] = ["\\bab|b+"]
    comptime ctx = [
        RegexSet[F]._left_ctx,
        RegexSet[L]._left_ctx,
        RegexSet[A]._left_ctx,
        RegexSet[W]._left_ctx,
    ]
    assert_equal(materialize[ctx](), [0, 1, 2, 2])
    comptime a_rdfa = RegexSet[A]._use_rdfa
    comptime w_rdfa = RegexSet[W]._use_rdfa
    assert_true(a_rdfa)
    assert_false(w_rdfa)
    _assert_windows_agree[F](["17ms ERROR GET /ab"], "free")
    _assert_windows_agree[L](["a\n\nb\na\nb"], "(?m)^ only")
    _assert_windows_agree[A](["abb\ncd\nabcd", "cdab"], "^ and (?m)^")
    _assert_windows_agree[W](["abb b ab"], "word boundary")
    # The byte of context has a place for an empty match in front of it.
    comptime E: List[String] = ["^a|b*"]
    comptime e_rdfa = RegexSet[E, True]._use_rdfa
    assert_true(e_rdfa)
    _assert_windows_agree[E, True](["abba"], "empty before the window")
    # Many ends that reach far back: the walks would be quadratic, so past
    # WINDOW_WALK_BUDGET the Pike VM answers, the same.
    var dense = String("a") + "b" * 300
    var e = RegexSet[E, True]()
    var want = set_pike_scan(e._nfa, dense.as_bytes(), 150)
    assert_equal(len(want), 152)
    var got = e.scan(dense, 150)
    assert_equal(len(got), len(want))
    for i in range(len(want)):
        assert_equal(got[i].end, want[i].end)
    var a = RegexSet[A]()
    assert_equal(len(a.scan(dense, 1)), 0)
    assert_false(a.is_match(dense, 1))
    assert_true(a.is_match(dense))
    # The spans resume from the first one in the window.
    var db = RegexSet[["ab|b[^z]*z"]]()
    assert_spans(
        db.scan_spans("ab ab bz", 1),
        [SetSpan(0, 1, 8)],
        "the long match from its first b",
    )
    assert_spans(
        db.scan_spans("ab ab bz", 2, 7), [SetSpan(0, 3, 5)], "cut before z"
    )
    assert_equal(len(db.scan_spans("ab ab bz", 3, 2)), 0)


# --- Fallback lane ----------------------------------------------------------


def test_som_word_boundary_uses_pike() raises:
    # `\b` needs both neighbours at once, so the reverse automaton is not
    # built and the SOM-carrying Pike takes over.
    comptime S = RegexSet[["\\bcat\\b", "at+"]]
    comptime use_rdfa = S._use_rdfa
    assert_false(use_rdfa)
    var db = RegexSet[["\\bcat\\b", "at+"]]()
    assert_spans(
        db.scan_som("cat catt"),
        [
            SetSpan(0, 0, 3),
            SetSpan(1, 1, 3),
            SetSpan(1, 5, 7),
            SetSpan(1, 5, 8),
        ],
        "wb som",
    )


def test_som_matches_scan_reports() raises:
    # scan_som must report exactly the same (id, end) stream as scan, in
    # the same order — it only adds starts.
    comptime PATS: List[String] = ["ERROR", "\\d+ms", "GET /[a-z]+"]
    var db = RegexSet[PATS]()
    var inp = String("ERROR 12ms GET /api 7ms")
    var plain = db.scan(inp)
    var som = db.scan_som(inp)
    assert_equal(len(plain), len(som), "scan vs scan_som count")
    for i in range(len(plain)):
        assert_equal(plain[i].id, som[i].id, "id agrees")
        assert_equal(plain[i].end, som[i].end, "end agrees")
        assert_true(som[i].start >= 0, "start recovered")
        assert_true(som[i].start <= som[i].end, "start <= end")


# --- scan_spans -------------------------------------------------------------


def test_scan_spans_matches_finditer() raises:
    # Greedy, unambiguous patterns: leftmost-longest == leftmost-first,
    # so these agree with CPython re.finditer exactly.
    var a = RegexSet[["a+b", "b+a", "zz"]]()
    assert_spans(
        a.scan_spans("aaabzzbba"),
        [SetSpan(0, 0, 4), SetSpan(2, 4, 6), SetSpan(1, 6, 9)],
        "spans vs finditer 1",
    )
    assert_spans(a.scan_spans("zzz"), [SetSpan(2, 0, 2)], "one id only")
    var b = RegexSet[["cat", "at+"]]()
    assert_spans(
        b.scan_spans("cattat catt"),
        [
            SetSpan(0, 0, 3),
            SetSpan(1, 1, 4),
            SetSpan(1, 4, 6),
            SetSpan(0, 7, 10),
            SetSpan(1, 8, 11),
        ],
        "spans vs finditer 2",
    )
    var c = RegexSet[["\\d+ms", "[a-c]{2,4}z"]]()
    assert_spans(
        c.scan_spans("12ms abcz 7ms"),
        [SetSpan(0, 0, 4), SetSpan(1, 5, 9), SetSpan(0, 10, 13)],
        "spans vs finditer 3",
    )


def test_scan_spans_is_leftmost_longest() raises:
    # The documented divergence: CPython's leftmost-FIRST picks the `ab`
    # arm here (1..3); leftmost-longest picks `abc` (1..4). Pinned so the
    # choice is deliberate rather than accidental.
    var db = RegexSet[["ab|abc"]]()
    assert_spans(db.scan_spans("xabc"), [SetSpan(0, 1, 4)], "leftmost-longest")


def test_scan_spans_non_overlapping() raises:
    # Overlapping all-ends reports collapse to a non-overlapping walk.
    var db = RegexSet[["aa"]]()
    assert_spans(
        db.scan_spans("aaaa"), [SetSpan(0, 0, 2), SetSpan(0, 2, 4)], "aa x2"
    )


def test_scan_spans_resumes_inside_an_overlapping_match() raises:
    # "x1" is the leftmost-longest span at 0. The next one is "2", but the
    # all-ends stream gives end 3 the start of its LEFTMOST match, "12" at
    # 1 — inside "x1". scan_spans used to drop the candidate there and
    # lose the "2"; it now asks for end 3's leftmost start from 2 on.
    comptime S = RegexSet[["x\\d|\\d+"]]
    comptime use_rdfa = S._use_rdfa
    assert_true(use_rdfa)
    var db = RegexSet[["x\\d|\\d+"]]()
    assert_spans(
        db.scan_som("x12"), [SetSpan(0, 0, 2), SetSpan(0, 1, 3)], "stream"
    )
    assert_spans(
        db.scan_spans("x12"), [SetSpan(0, 0, 2), SetSpan(0, 2, 3)], "x1 then 2"
    )
    # Same shape on the lane without a reverse automaton (`\b`), where
    # the start comes from a windowed run of the SOM-carrying Pike.
    comptime P = RegexSet[["\\bab|b+"]]
    comptime pike_som = not P._use_rdfa
    assert_true(pike_som)
    var wb = RegexSet[["\\bab|b+"]]()
    assert_spans(
        wb.scan_spans("abb b"),
        [SetSpan(0, 0, 2), SetSpan(0, 2, 3), SetSpan(0, 4, 5)],
        "ab, b, b",
    )
    # An empty match right behind a span is not reported, as in
    # Regex.finditer (Rust's rule); the one at the end is.
    var star = RegexSet[["a*"], True]()
    assert_spans(
        star.scan_spans("aab"),
        [SetSpan(0, 0, 2), SetSpan(0, 3, 3)],
        "aa, then empty at 3",
    )
    # ... also where the end was asked for all its starts: at 4 those are 1
    # ("bcd", inside "ab"), 2 and 4 itself, once "cd" is taken right behind
    # it.
    var again = RegexSet[["ab|bcd|cd|"], True]()
    assert_spans(
        again.scan_spans("abcdx"),
        [SetSpan(0, 0, 2), SetSpan(0, 2, 4), SetSpan(0, 5, 5)],
        "ab, cd, then empty at 5",
    )


def test_scan_spans_one_end_overlapping_several_spans() raises:
    # The match ending at the "z" has a start at every "b", so its end
    # stays a candidate while the "ab" spans are taken one after another,
    # each claiming the start it was queued at. Its starts are walked once
    # and read again per floor (a walk per taken span was quadratic: 240 ms
    # for 24 KB of "ab "). Here the last "b" is free and the long match is
    # taken from it...
    comptime S = RegexSet[["ab|b[^z]*z"]]
    comptime use_rdfa = S._use_rdfa
    assert_true(use_rdfa)
    var db = RegexSet[["ab|b[^z]*z"]]()
    assert_spans(
        db.scan_som("ab ab bz"),
        [SetSpan(0, 0, 2), SetSpan(0, 3, 5), SetSpan(0, 1, 8)],
        "stream: the long match starts at the first b",
    )
    assert_spans(
        db.scan_spans("ab ab bz"),
        [SetSpan(0, 0, 2), SetSpan(0, 3, 5), SetSpan(0, 6, 8)],
        "ab, ab, bz",
    )
    # ... and here every "b" is claimed, so the end runs out of starts.
    assert_spans(
        db.scan_spans("ab ab abz"),
        [SetSpan(0, 0, 2), SetSpan(0, 3, 5), SetSpan(0, 6, 8)],
        "ab, ab, ab",
    )
    # Several ends that reach back wait at once, and come out by start.
    assert_spans(
        db.scan_spans("ab ab bz ab bz ab ab abz"),
        [
            SetSpan(0, 0, 2),
            SetSpan(0, 3, 5),
            SetSpan(0, 6, 8),
            SetSpan(0, 9, 11),
            SetSpan(0, 12, 14),
            SetSpan(0, 15, 17),
            SetSpan(0, 18, 20),
            SetSpan(0, 21, 23),
        ],
        "three long matches",
    )


def test_candidate_heap_pops_in_order() raises:
    # (start, end) ascending, whatever the order of the pushes, equal
    # pairs included, and with pushes between the pops.
    var heap = List[_SpanCand]()
    var keys = List[Int]()
    var x = 5
    for round in range(12):
        for _ in range(7):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            var start = (x >> 8) % 9
            var end = start + (x >> 16) % 5
            _cand_push(heap, _SpanCand(start, end, start, end))
            keys.append(start * 100 + end)
        sort(keys)
        for _ in range(3 if round < 11 else len(keys)):
            var c = _cand_pop(heap)
            assert_equal(c.start * 100 + c.end, keys.pop(0))
            assert_equal(c.bits * 100 + c.base, c.start * 100 + c.end)
    assert_equal(len(heap), 0)
    # The starts such a candidate has left: found words further on, and
    # none past the last word.
    var bits: List[UInt64] = [99, 1 << 5, 0, 0, 1 << 3]
    var c = _SpanCand(-1, 10 + 3 * 64 + 9, 1, 10)
    assert_equal(_first_start(bits, c, 10), 15)
    assert_equal(_first_start(bits, c, 16), 10 + 3 * 64 + 3)
    assert_equal(_first_start(bits, c, 10 + 3 * 64 + 4), -1)
    assert_equal(_first_start(bits, c, 10 + 4 * 64), -1)


def test_start_map_keeps_the_longest_end_per_start() raises:
    # What `scan_spans` reads once ends overlap a taken span: whatever the
    # number of ends that share a start, one entry.
    var map = _StartMap()
    var bits = List[UInt64](fill=0, length=4)

    def merge(floor: Int, end: Int, starts: List[Int]) {mut map, mut bits}:
        for p in starts:
            bits[(p - floor) >> 6] |= UInt64(1) << UInt64((p - floor) & 63)
        map.merge(200, bits, floor, end)

    merge(3, 150, [5, 64, 149])
    merge(3, 90, [5, 70, 90])  # shorter: 5 keeps 150
    merge(3, 199, [64, 130])  # longer: 64 moves to 199
    for w in bits:
        assert_true(w == 0, "the shared words are handed back clear")
    var want: List[Tuple[Int, Int]] = [
        (5, 150),
        (64, 199),
        (70, 90),
        (90, 90),
        (130, 199),
        (149, 150),
    ]
    var floor = 3
    for p in want:
        map.seek(floor)
        assert_equal(map.next, p[0])
        assert_equal(map.longest[map.next], p[1])
        floor = p[0] + 1
    map.seek(floor)
    assert_equal(map.next, Int.max)
    # A merge after the last start was read, and a fresh id.
    merge(150, 200, [200])
    map.seek(150)
    assert_equal(map.next, 200)
    map.clear()
    merge(0, 7, [6])
    map.seek(0)
    assert_equal(map.next, 6)
    map.seek(7)
    assert_equal(map.next, Int.max)


def test_scan_spans_empty_input() raises:
    var db = RegexSet[["a+"]]()
    assert_spans(db.scan_spans(""), List[SetSpan](), "spans empty")


# --- Differentials ----------------------------------------------------------


def test_differential_plus() raises:
    _differential[["a+b", "b+a", "zz"]]([97, 98, 122], "plus")


def test_differential_alternation_widths() raises:
    _differential[["ab|b", "c+"]]([97, 98, 99], "alt-widths")


def test_differential_classes() raises:
    _differential[["\\d+ms", "[a-c]{2,4}z"]](
        [48, 49, 109, 115, 97, 98, 99, 122], "classes"
    )


def test_differential_anchors() raises:
    _differential[["(?m)^ab+", "(?m)cd+$", "^ef"]](
        [97, 98, 99, 100, 101, 102, 10], "anchors"
    )


def test_differential_strict_anchors() raises:
    _differential[["^a+$", "b+"]]([97, 98, 10], "strict-anchors")


def test_differential_star() raises:
    _differential[["a*b", "ab*"]]([97, 98], "star")


def test_differential_high_bytes() raises:
    _differential[["\\xc3\\xa9+", "\\xffz"]](
        [0xC3, 0xA9, 0xFF, 0x7A, 0x61], "high bytes"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
