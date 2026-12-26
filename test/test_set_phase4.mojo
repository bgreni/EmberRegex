"""Phase-4 tests: patterns run around their literals (set_rose.mojo).

1. **Factoring**: which patterns have a usable literal, and which are left
   over. `build_rose` runs at run time here.
2. **The scan against the tagged Pike reference**, over texts put together
   from tokens that nearly match, at every length up to two vectors, whole
   and in rounds of a few bytes, so that literals, matches and the state
   kept for a pattern cross the ends of rounds. The engine is driven
   directly: a `RegexSet` walks an automaton on inputs this short.
3. **Through `RegexSet`** on inputs long enough for the lane, `matched_ids`
   and `is_match` among them, which stop early.
"""

from emberregex import SetMatch, RegexSet
from emberregex.nfa import NFA, build_nfa
from emberregex.parser import parse
from emberregex.set_index import IndexShape, IndexShapes
from emberregex.set_nfa import build_union_nfa
from emberregex.set_pike import (
    KeepScanning,
    ReportGate,
    order_reports,
    set_pike_scan,
)
from emberregex.set_rose import (
    _LitUses,
    RoseSet,
    build_rose,
    rose_scan_until,
)
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_bytes import static_bytes
from std.testing import assert_equal, assert_false, assert_true, TestSuite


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


def _all(n: Int) -> List[Int]:
    var ids = List[Int]()
    for i in range(n):
        ids.append(i)
    return ids^


def _factored(
    patterns: List[String], allow_empty: Bool = False
) raises -> String:
    """The patterns with a literal (`1`) and those left over (`0`)."""
    var n = len(patterns)
    var rose = build_rose(
        build_union_nfa(patterns, allow_empty), _all(n), n, True, n
    )
    var out = String()
    for id in range(n):
        var left = not rose.valid
        for r in rose.residual:
            left = left or r == id
        out += "0" if left else "1"
    return out^


# --- Factoring --------------------------------------------------------------


def test_what_has_a_literal() raises:
    assert_equal(
        _factored(
            [
                "\\d+ms",  # behind a loop
                "\\d{4}-ERR",  # at a distance
                "(?:GET|POST) /[a-z]+",  # one per arm
                "(?i)error[0-9]",
                "abc.*xyz",  # the state after `abc` never dies
                "aa+b",
                "\\bcat\\b",
                "(?m)ab$\\ncd",
                "[xy]{3}k",  # eight short strings
            ]
        ),
        "111111111",
    )


def test_what_has_none() raises:
    assert_equal(
        _factored(
            [
                "hello[0-9]",
                "a[0-9]+",  # one byte
                "[a-z]+[0-9]+",
                "hello|[0-9]+",  # not in every match
                "(?:hello)?x",
                " e",  # two of the commonest bytes
            ]
        ),
        "100000",
    )
    # Too many ways to spell what is in front, and the literal behind it.
    assert_equal(
        _factored(["a?b?c?d?e?f?g?h?i?j?k?l?m?n?o?p?q?r?s?t?u?v?w?x?y?zero"]),
        "1",
    )
    var way = String("a!")
    for c in range(98, 118):
        way += "|" + chr(c) + "!"
    assert_equal(
        _factored(["(?:" + way + ")" + "\\b\\B" * 20 + "zero[0-9]"]), "1"
    )
    # A pattern that matches the empty string has a match without it.
    assert_equal(_factored(["(?:hello)*", "hello"], True), "01")


def test_what_is_refused() raises:
    # Left to the other engines: no answer instead of a wrong one.
    def rose(
        patterns: List[String], enabled: Bool, most_left: Int
    ) raises -> RoseSet:
        var n = len(patterns)
        return build_rose(
            build_union_nfa(patterns), _all(n), n, enabled, most_left
        )

    assert_true(rose(["hello[0-9]", "[ab]+"], True, 1).valid)
    assert_false(rose(["hello[0-9]", "[ab]+"], False, 1).valid)
    assert_false(rose(["hello[0-9]", "[ab]+"], True, 0).valid)
    assert_false(rose(["[ab]+", "[bc]+", "hello"], True, 0).valid)
    # Forty literals that no bytes tell apart: the index has no room.
    var same = List[String]()
    for n in range(8, 48):
        same.append("z" * n)
    assert_false(rose(same, True, 0).valid)

    # A union has no states like these, a pattern of its own does.
    for p in [
        "hello(?=a)",
        "hello[0-9](?:|(?=x)y)",
        "(*UTF8)(*UCP)hello\\b[0-9]",
        "(*UTF8)(*UCP)hello[0-9](?:|\\b[a-c])",
        "(?mR)hello[0-9]$",
        "(a)hello\\1",
        "hello",
    ]:
        var ast = parse(p)
        var flags = ast.flags
        var nfa = build_nfa(ast^, flags)
        nfa.pattern_starts = [nfa.start]
        var left = build_rose(nfa, [0], 1, True, 1)
        assert_equal(left.valid, p == "hello", p)
        assert_equal(len(left.residual), Int(p != "hello"), p)


def test_more_literals_than_the_table_takes() raises:
    # Half of its slots are used, then no pattern gets another literal: not a
    # pattern that is one, nor one with an automaton. The ones before are
    # there, each of them once.
    var uses = _LitUses()
    var margin = SIMD[DType.uint8, 64](0)
    var full = _LitUses.SLOTS // 2 + 1
    for i in range(full):
        var cells: List[Int] = [97 + i % 26, 97 + i // 26 % 26, 97 + i // 676]
        for _ in range(2):
            assert_true(
                uses.add(cells.unsafe_ptr(), 0, 3, 7, 0, margin), String(i)
            )
    assert_equal(uses.pool.count(), full)
    var one_more: List[Int] = [48, 49]
    assert_false(uses.add(one_more.unsafe_ptr(), 0, 2, 7, 0, margin))
    # The same in a set: it is left to an engine that has the room.
    var pats = List[String]()
    for i in range(full):
        pats.append(
            chr(97 + i % 26) + chr(97 + i // 26 % 26) + chr(97 + i // 676) + "!"
        )
    pats.append("0123")
    pats.append("012[5-9]")
    var nfa = build_union_nfa(pats)
    var sel = _all(full)
    sel.append(full)
    assert_false(build_rose(nfa, sel, full + 2, True, 0).valid)
    sel[full] = full + 1
    assert_false(build_rose(nfa, sel, full + 2, True, 0).valid)


# --- The scan ---------------------------------------------------------------


def _text(tokens: List[String], seed: Int, n: Int) -> List[Byte]:
    var out = List[Byte]()
    var x = seed
    while len(out) < n:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        for b in tokens[(x >> 8) % len(tokens)].as_bytes():
            out.append(b)
    out.shrink(n)
    return out^


struct _Ear(Movable, ReportGate):
    """Of a verb that may stop, but hears every report out."""

    comptime EARLY = True
    var heard: List[SetMatch]
    var until: Int

    def __init__(out self):
        self.heard = List[SetMatch]()
        self.until = Int.max

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        for m in out:
            _ = self.offer(m)
        out.clear()
        return False

    def wants(self, id: Int) -> Bool:
        return True

    def offer(mut self, m: SetMatch) -> Bool:
        if m.end <= self.until:
            self.heard.append(m)
        return True

    def only_until(mut self, end: Int):
        self.until = end


struct _First(Movable, ReportGate):
    """Wants each pattern once, and stops after `left` of them. Every other
    report goes back into the list."""

    comptime EARLY = True
    var seen: List[Bool]
    var left: Int
    var until: Int

    def __init__(out self, patterns: Int, left: Int):
        self.seen = List[Bool](fill=False, length=patterns)
        self.left = left
        self.until = Int.max

    def _take(mut self, m: SetMatch):
        if m.end <= self.until and not self.seen[m.id]:
            self.seen[m.id] = True
            self.left -= 1

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        for m in out:
            self._take(m)
        out.clear()
        return self.left <= 0

    def wants(self, id: Int) -> Bool:
        return not self.seen[id]

    def offer(mut self, m: SetMatch) -> Bool:
        if m.end & 1 == 0:
            return False
        self._take(m)
        return True

    def only_until(mut self, end: Int):
        self.until = end


def _check[
    patterns: List[String]
](tokens: List[String], least: Int = 1000) raises:
    comptime NFA_ = RegexSet[patterns].nfa
    comptime N = len(patterns)
    comptime R = build_rose(NFA_, _all(N), N, True, 0)
    comptime valid = R.valid
    assert_true(valid)
    comptime SHAPES = IndexShapes(R.index.shapes)
    _check_scan[SHAPES](
        static_bytes[R.index.blob]().ptr(),
        static_bytes[R.blob]().ptr(),
        build_union_nfa(materialize[patterns]()),
        tokens,
        least,
    )


def _check_built(
    patterns: List[String], tokens: List[String], least: Int
) raises:
    """`_check` without a comptime set: the tables are built at run time. The
    walkers are compiled for one shape of index."""
    comptime SHAPES = IndexShapes([IndexShape(True, 3, 1, True)])
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var n = len(patterns)
        var nfa = build_union_nfa(patterns)
        var rose = build_rose(nfa, _all(n), n, True, 0)
        assert_true(rose.valid)
        assert_equal(len(rose.index.shapes), 1)
        ref shape = rose.index.shapes[0]
        assert_true(shape.teddy and shape.gram == 3 and shape.plain)
        _check_scan[SHAPES](
            rebind[Pointer[Byte, ImmStaticOrigin]](
                rose.index.blob.as_bytes().unsafe_ptr()
            ),
            rebind[Pointer[Byte, ImmStaticOrigin]](
                rose.blob.as_bytes().unsafe_ptr()
            ),
            nfa,
            tokens,
            least,
        )
        # The scans above read it through pointers.
        _ = rose^


def _check_scan[
    SHAPES: IndexShapes
](
    index: Pointer[Byte, ImmStaticOrigin],
    tables: Pointer[Byte, ImmStaticOrigin],
    nfa: NFA,
    tokens: List[String],
    least: Int,
) raises:
    var N = len(nfa.pattern_starts)
    var hits = 0
    var gone = 0
    for seed in range(3):
        var data = _text(tokens, 77 + seed, 5200)
        for i in range(76):
            # The last ones are long.
            var n = 2 * i + seed % 2
            var from_ = n * 7 if n < 131 else n
            var size = n if n < 131 else (n - 120) * 150
            var part = Span(data)[from_ : from_ + size]
            var want = set_pike_scan(nfa, part)
            hits += len(want)
            var gate = KeepScanning()
            var left = False
            var label = String("n=", size, " seed=", seed)
            assert_reports(
                rose_scan_until[shapes=SHAPES](index, tables, part, gate, left),
                want,
                label,
            )
            assert_reports(
                rose_scan_until[shapes=SHAPES, round=37](
                    index, tables, part, gate, left
                ),
                want,
                label + " in rounds",
            )
            var ear = _Ear()
            _ = rose_scan_until[shapes=SHAPES](index, tables, part, ear, left)
            order_reports(ear.heard)
            assert_reports(ear.heard, want, label + " heard")
            ear = _Ear()
            _ = rose_scan_until[shapes=SHAPES, round=37](
                index, tables, part, ear, left
            )
            order_reports(ear.heard)
            assert_reports(ear.heard, want, label + " heard in rounds")
            # Which patterns match, all of them or as many as are asked for.
            var ids = List[Bool](fill=False, length=N)
            var count = 0
            for m in want:
                count += Int(not ids[m.id])
                ids[m.id] = True
            var most = [1, count, N + 1][i % 3]
            var some = _First(N, most)
            var rest = rose_scan_until[shapes=SHAPES, round=37](
                index, tables, part, some, left
            )
            _ = some.enough(rest)
            assert_true(most - some.left >= min(most, count), label)
            for id in range(N):
                assert_true(ids[id] or not some.seen[id], label)
            assert_false(left)
            # All or nothing where it may leave the text to another engine.
            var got = rose_scan_until[shapes=SHAPES, or_leave=True](
                index, tables, part, gate, left
            )
            if left:
                assert_equal(len(got), 0)
                gone += 1
            else:
                assert_reports(got, want, label + " or nothing")
    assert_true(hits > least, String(hits, " reports"))
    # Short ones are never left, and most of these are full of literals.
    assert_true(gone < 3 * 76)
    assert_true(gone > 0 or least == 0)


comptime LOG_PATS: List[String] = [
    "ERROR",
    "WARN",
    "timeout",
    "\\d+ms",
    "conn=\\d+",
    "retry",
    "fatal",
    "GET /[a-z]+",
]


def test_log_lines() raises:
    _check[LOG_PATS](
        [
            "ERROR",
            "WAR",
            "N ",
            "time",
            "out",
            "12",
            "ms ",
            "conn=",
            "7",
            "GET /a",
            "retry",
        ]
    )


def test_where_the_literal_is() raises:
    # In front, at a distance, behind loops, in the arms of an alternation,
    # overlapping itself, next to bytes over 127, and in front of loops and
    # ladders that take the same bytes to different places.
    _check[
        [
            "\\d{4}-ERR",
            "(?:GET|POST) /[a-z]+",
            "(?i)error[0-9]",
            "zb.[0-9]",
            "[a-z]+@ex[0-9]",
            "[0-9]?error!",
            "qq+w",
            "\\xc3\\xa9rr[0-9]",
            "go(?:[xy]{0,3}7|[xy]{1,5}!|x+q)",
        ]
    ](
        [
            "2019",
            "-ERR",
            "GET /",
            "POST /x",
            "eRRor",
            "error",
            "!",
            "7",
            "zb",
            "\n",
            "@ex",
            "q",
            "qw",
            "é",
            "rr3",
            "go",
            "x",
            "yx",
        ]
    )


def test_anchors() raises:
    _check[
        [
            "(?m)^ab[0-9]",
            "(?m)cd$",
            "\\bcat\\b",
            "^head",
            "tail$",
            "\\Bdog",
            "zq$$",
            "(?m)a1$\\nb2",
            "\\b{start}ox[0-9]*\\b{end}",
            "do\\bg[0-9]",  # matches nothing
        ]
    ](
        [
            "ab1",
            "\n",
            "cd",
            "cat",
            " ",
            "head",
            "tail",
            "dog",
            "zq",
            "a1",
            "\nb2",
            "ox",
            "3",
            "_",
        ]
    )


def test_what_is_around_the_literal() raises:
    # A few bytes on either side decide for most patterns, before any
    # automaton runs: classes that leave out next to nothing, or a byte that
    # has to be there, more different ones than there are buckets, anchors at
    # the ends of the input, and a match longer than one word of positions.
    _check[
        [
            "HX[0-9]{2}",
            "(?s).needle[0-9]",
            "kq7.[a-c]",
            "vv9(?s:.)",
            "\\bword[0-9]\\b",
            "[b-d]mid!$",
            "(?m)^line[x-z]",
            "(?i)Case[^a-z]",
            "[aeiou][0-9A-F][_:;,]many[ghi][^0-9][xyz!?][JKQ]",
            "(?:ab|cd)twin(?:e|fg)",
            "[0-9][a-z]{66}stop[0-9]",
        ]
    ](
        [
            "HX",
            "7",
            "42",
            "needle",
            "x",
            "kq7",
            "b",
            "vv9",
            "\n",
            "word",
            "word5 ",
            "mid!",
            "c",
            "line",
            "cAsE",
            "a7_many",
            "gax",
            "J",
            "abtwin",
            "efg",
            "qwertyuiopasdfghjklzxcvbnmqwertyuiopasdfghjklzxcvbnmqwertyuiopasdf",
            "stop",
        ],
        500,
    )


def test_matches_longer_than_a_round() raises:
    # Threads that live from one literal to the next, and starts that lie
    # any distance before the literal.
    _check[
        [
            "foo.*bar",
            "(?s)x1.*y2",
            "ab(?:cd|e)+fg",
            '"[^"]{0,40}!!',
            "(?:(?:jk|lm){2,3}[np]){20}",
        ]
    ](
        [
            "foo",
            "bar",
            " ",
            "x1",
            "\n",
            "y2",
            "ab",
            "cd",
            "e",
            "fg",
            '"',
            "!!",
            "jkjkn",
            "lmjkp",
        ]
    )


def test_what_a_conditional_leaves() raises:
    # The one construct that brings states for the ends of groups into a set.
    # And more classes around a literal than there are bits for them, ways of
    # different lengths before it, anchors of half an edge, and an automaton
    # of more than a word with anchors.
    _check_built(
        [
            "(x)?(?:ab1|cd2)hello(?(1)[0-9]|z)",
            "\\b{start-half}world\\b{end-half}",
            (
                "need(?:[0-9][!-/]|[!-/][:-@]|[:-@][[-`]|[[-`][{-~]|[{-~][!-/]"
                "|[a-cx][{-~]|[d-w][A-Z]|[A-F][d-f])[0-9][acegikmoqsuwy]"
                "[bdfhjlnprt][AFGHZ][!%&+.][,;:_][<=>]"
            ),
            "\\b[0-9]{66,140}stop[0-9]*\\b",
            "again$",
            "ov(?:)er[0-9](?:)",
            "(?:a|bc|cde)near[0-9]",
            "ever(a)?[0-9](?(1)b|c)",
            "(?u)fell[^a]",
        ],
        [
            "x",
            "ab1",
            "cd2",
            "hello",
            "z",
            "7",
            "world",
            " ",
            "need",
            "4+3apZ!:=",
            "cde",
            "bc",
            "near",
            "over",
            "ever",
            "a5b",
            "5c",
            "fell",
            "é",
            "0123456789" * 7,
            "stop",
            "again",
        ],
        250,
    )


def test_what_ends_rounds_after_its_literal() raises:
    # Next to nothing but filler, so that the state of a pattern lives from
    # one stretch of the text to the next, and the report that a verb waits
    # for comes from there: behind another literal, or behind none.
    _check_built(
        [
            "(?s)wait[^z]{0,700}z",
            "(?s)stop.{300,900}done",
            "(?s)wait.*[0-9]hello",
            "again",
        ],
        ["." * 97, "-" * 61, "wait", "stop", "z", "done", "5hello", "again"],
        0,
    )


# --- Through RegexSet -------------------------------------------------------


def test_the_lane_and_what_stops_early() raises:
    comptime S = RegexSet[LOG_PATS]
    comptime use_rose = S._use_rose
    comptime use_index = S._use_index
    comptime rest = len(S._rest)
    assert_true(use_rose)
    assert_false(use_index)
    assert_equal(rest, 0)
    var db = S()
    # One of each, 3000 bytes apart, the last id first.
    var data = List[Byte](length=30000, fill=46)
    var words: List[String] = [
        "GET /x",
        "fatal",
        "retry",
        "conn=1",
        "2ms",
        "timeout",
        "WARN",
        "ERROR",
    ]
    for i in range(8):
        for j in range(words[i].byte_length()):
            data[3000 * (i + 1) + j] = words[i].as_bytes()[j]
    assert_reports(
        db.scan(Span(data)), set_pike_scan(db._nfa, Span(data)), "sparse"
    )
    for n in [2999, 3006, 9007, 24004, 24005, 30000]:
        var part = Span(data)[:n]
        var want = List[Bool](fill=False, length=8)
        for m in set_pike_scan(db._nfa, part):
            want[m.id] = True
        var ids = db.matched_ids(part)
        var k = 0
        for id in range(8):
            if want[id]:
                assert_equal(ids[k], id)
                k += 1
        assert_equal(len(ids), k)
        assert_equal(db.is_match(part), k > 0)


comptime EVERY_ENGINE: List[String] = [
    "hello[0-9]+",
    "goodbye",
    "morning.*[0-9]",
    "night",
    "[c-f]+[0-9]\\b",
    "x[^y]{10}[0-9]",
    "z[^y]{10}\\b[0-9]",
]


def test_patterns_left_over_have_their_own_engines() raises:
    # Three patterns have no literal. One is walked by an automaton. The
    # others need too many states, and `\\b` is not for the bit-parallel NFA:
    # those two, and no other, are on the Pike VM.
    comptime S = RegexSet[EVERY_ENGINE]
    comptime use_rose = S._use_rose
    comptime parts = S._parts.count
    comptime rest = len(S._rest)
    comptime whole = S._use_whole
    comptime pike = S._use_res_pike
    assert_true(use_rose)
    assert_true(pike)
    assert_false(whole)
    assert_equal(parts, 1)
    assert_equal(rest, 2)
    var db = S()
    var data = _text(
        [
            "hello",
            "7",
            "goodbye",
            "morning",
            " ",
            "night",
            "cdef",
            "x",
            "z",
            "é",
            "y",
        ],
        5,
        3000,
    )
    for n in [0, 5, 60, 300, 1000, 3000]:
        assert_reports(
            db.scan(Span(data)[:n]),
            set_pike_scan(db._nfa, Span(data)[:n]),
            String("n=", n),
        )
    # They take turns when the scan may stop: what one of them finds at the
    # start is there before the others have been through the input.
    var one_each: List[String] = ["goodbye ", "c5 ", "z--------- 1 "]
    for early in one_each:
        var text = early + "- " * 30000
        for late in one_each:
            text += late
        var ear = _Ear()
        var left = db._scan_ladder_until(text.as_bytes(), ear)
        _ = ear.enough(left)
        assert_true(ear.heard[0].end < 16, early)
        assert_true(len(ear.heard) >= 4, early)
        var first = _First(comptime (len(EVERY_ENGINE)), 1)
        left = db._scan_ladder_until(text.as_bytes(), first)
        assert_true(first.enough(left), early)
        assert_true(db.is_match(text), early)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
