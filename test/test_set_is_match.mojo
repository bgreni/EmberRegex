"""`RegexSet.is_match` / `matched_ids`: what `scan` would report, reduced
to "anything?" and "which ids?", without scanning to the end for it.

One set per lane, each pinned, checked against its own `scan` over whole
inputs and windows — and with a gate that counts, that the lane really
stops."""

from emberregex import RegexSet, SetFlags, SetMatch
from emberregex.set_pike import ReportGate
from std.testing import assert_equal, assert_false, assert_true, TestSuite


struct StopAtFirst(ReportGate, TrivialRegisterPassable):
    comptime EARLY = True

    def __init__(out self):
        pass

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        return len(out) > 0

    def wants(self, id: Int) -> Bool:
        return True

    def offer(mut self, m: SetMatch) -> Bool:
        return False


def _assert_reduces_scan[
    patterns: List[String],
    allow_empty: Bool = False,
    flags: List[Int] = List[Int](),
    ext: List[Int] = List[Int](),
](inputs: List[String], label: String) raises:
    var db = RegexSet[patterns, allow_empty, flags, ext]()

    def ids_of(reports: List[SetMatch]) {} -> List[Int]:
        var ids = List[Int]()
        for m in reports:
            if m.id not in ids:
                ids.append(m.id)
        sort(ids)
        return ids^

    for s in inputs:
        var tag = String(label, " ", repr(s))
        var want = ids_of(db.scan(s))
        assert_equal(db.matched_ids(s), want, tag)
        assert_equal(db.is_match(s), len(want) > 0, tag)
        var n = s.byte_length()
        for w in [(1, n), (0, n - 1), (n // 2, n), (n, n), (2, 1), (-3, n + 9)]:
            want = ids_of(db.scan(s, w[0], w[1]))
            var at = String(tag, " ", w[0], " ", w[1])
            assert_equal(db.matched_ids(s, w[0], w[1]), want, at)
            assert_equal(db.is_match(s, w[0], w[1]), len(want) > 0, at)


def _assert_stops[
    patterns: List[String], allow_empty: Bool = False
](input: String, label: String) raises:
    """The engine leaves with its first report, later ones still ahead."""
    var db = RegexSet[patterns, allow_empty]()
    var gate = StopAtFirst()
    var rest = db._scan_ladder_until(input.as_bytes(), gate)
    assert_true(len(rest) > 0, label)
    assert_true(len(rest) * 4 < len(db.scan(input)), label)


def test_literal_lane() raises:
    comptime P: List[String] = ["cat", "dog", "bird"]
    comptime lane = RegexSet[P]._use_index
    assert_true(lane)
    var far = String("x") * 200
    _assert_reduces_scan[P](
        ["", "ca", "a cat", "dog cat dog", far + "bird", far + "do" + far],
        "literal",
    )
    _assert_stops[P](String("cat dog ") * 400, "literal")


def test_aho_corasick_lane() raises:
    comptime P = _runs(41)
    comptime lane = RegexSet[P]._use_ac
    assert_true(lane)
    _assert_reduces_scan[P](["", "k", "kk xk kkkk", "xx"], "ac")
    _assert_stops[P](String("kk x ") * 400, "ac")


def _runs(n: Int) -> List[String]:
    """What the literal index refuses: too many literals with the same
    bytes in them."""
    var out = List[String]()
    for i in range(n):
        out.append(String("k") * (i + 1))
    return out^


def test_rose_lane_and_its_residuals() raises:
    comptime R: List[String] = ["ERROR", "\\d+ms", "GET /[a-z]+"]
    comptime rose = RegexSet[R]._use_rose
    comptime bare = RegexSet[R]._has_residual
    assert_true(rose)
    assert_false(bare)
    _assert_reduces_scan[R](
        ["GET /", "x 42ms", "ERROR 1ms GET /a", "ERRORERROR"], "rose"
    )
    _assert_stops[R](String("ERROR 12ms ") * 40, "rose")
    # The second pass only runs for the ids the first one did not find.
    comptime M: List[String] = ["foo[ab]", "bar[0-9]", "[a-c]+z"]
    comptime mdfa = RegexSet[M]._use_res_mdfa
    assert_true(mdfa)
    _assert_reduces_scan[M](
        ["az", "fooa", "fooa bar1 bz", "bar bar1", "zz"], "rose + mdfa"
    )
    _assert_stops[M](String("fooa cz ") * 40, "rose + mdfa")
    _assert_stops[M](String("abcz ") * 40, "residual only")


def test_dfa_lane() raises:
    comptime P: List[String] = ["a[0-9]+", "(?m)b$", "c$"]
    comptime lane = RegexSet[P]._use_mdfa
    assert_true(lane)
    _assert_reduces_scan[P](
        ["", "a", "a12", "b\nx", "xb", "bc", "c a1 b", "a1b\nc"], "mdfa"
    )
    _assert_stops[P](String("a1234 ") * 40, "mdfa")


def test_bitnfa_lane() raises:
    comptime P: List[String] = ["a[ab]{10}", "\\d+x$"]
    comptime lane = RegexSet[P]._use_bitnfa
    assert_true(lane)
    _assert_reduces_scan[P](
        ["", "abababababa", "ababababab 1x", "12x", "aaaaaaaaaaaa 7x"], "bit"
    )
    _assert_stops[P](String("abababababab") * 20, "bit")


def test_pike_lane() raises:
    comptime P: List[String] = ["\\bcat\\b", "at+", "(?u)\\B\u00e9*"]
    comptime lane = RegexSet[P, True]._use_pike
    assert_true(lane)
    _assert_reduces_scan[P, True](
        ["", "cat", "cats", "a cat att", "\u00e9\u00e9", "att"], "pike"
    )
    _assert_stops[P, True](String("cat att ") * 40, "pike")


def test_candidates_are_not_matches() raises:
    # A widened id's report needs the exact confirm: "ab" is a candidate
    # of both and a match of neither.
    comptime P: List[String] = ["(\\w)\\1", "ab(?=c)", "zz"]
    comptime confirms = RegexSet[P]._needs_confirm
    comptime rdfa = RegexSet[P]._use_rdfa
    assert_true(confirms)
    assert_true(rdfa)
    var db = RegexSet[P]()
    assert_false(db.is_match("ab ba ab"))
    assert_equal(len(db.matched_ids("ab ba ab")), 0)
    _assert_reduces_scan[P](["abc", "aab", "zz", "abcc zz", "abab"], "confirm")
    # A window with left context is candidates too, whatever the patterns:
    # an empty match right before `pos` is not one of the window.
    comptime A: List[String] = ["^a|(?m:^)"]
    comptime a_rdfa = RegexSet[A, True]._use_rdfa
    assert_true(a_rdfa)
    _assert_reduces_scan[A, True](["b\nb", "ab", "\n"], "anchored window")
    # The same on the Pike lane, which recovers the starts itself.
    comptime W: List[String] = ["(\\w)\\1", "\\bz"]
    comptime w_rdfa = RegexSet[W]._use_rdfa
    assert_false(w_rdfa)
    _assert_reduces_scan[W](["ab az", "ab z", "zz", "aab"], "confirm, pike")


def _limits(id1_min_length: Int) -> List[Int]:
    """`ext` for three patterns: id 2 must end in 4..6."""
    var e = List[Int](fill=-1, length=15)
    e[5 + 2] = id1_min_length
    e[10] = 4
    e[11] = 6
    return e^


def test_flags_and_limits_apply() raises:
    # id 0 is QUIET, id 1 needs two bytes, id 2 must end in 4..6.
    comptime P: List[String] = ["q", "a+", "b"]
    comptime F: List[Int] = [SetFlags.QUIET, 0, SetFlags.SINGLEMATCH]
    comptime E = _limits(2)
    _assert_reduces_scan[P, False, F, E](
        ["q", "a", "q aa", "b", "xxxb", "bbbbbbbb", "aaab", "xxxxxxxb"],
        "min_length",
    )
    # Without min_length the reports are final and the scan may stop.
    comptime E2 = _limits(-1)
    _assert_reduces_scan[P, False, F, E2](
        ["q", "b", "xxxb", "bbbbbbbb", "xxxxxxxb", "q a"], "offsets"
    )
    comptime Q: List[Int] = [SetFlags.QUIET, SetFlags.QUIET, SetFlags.QUIET]
    var none = RegexSet[P, False, Q]()
    assert_false(none.is_match("q aa b"))
    assert_equal(len(none.matched_ids("q aa b")), 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
