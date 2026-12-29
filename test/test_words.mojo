"""The lists of whole words of literal_list.mojo: what is one, the search over
masks and the hash table, and the verbs on it."""

from emberregex import Regex
from emberregex.executor import heapbt_match
from emberregex.gap import GapAt
from emberregex.literal_list import LiteralList, list_find
from emberregex.nfa import _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_bytes import static_bytes
from std.testing import assert_equal, assert_false, assert_true, TestSuite

comptime KEYWORDS = (
    "\\b(if|else|for|while|do|switch|case|break|continue|return|constexpr"
    "|unsigned_long|a|goto)\\b"
)
# One word and two that begin with it, either way around, classes, options, and
# an entry with other bytes than a word's.
comptime MIXED = (
    "(?i)\\b(?:order by|order|group|group by|colou?r|[Gg]rey|x[0-3]"
    "|left-hand side of it|(?-i:SELECT|Insert_into_9))\\b"
)


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _sweep[pattern: String, entries: Int](pieces: List[String]) raises:
    """Every length 0..200 on a heap block of its own, from a few starts,
    against the heap walk at every position."""
    comptime words = LiteralList(_build_static_nfa(pattern))
    comptime P = words.plan
    comptime TABLES = static_bytes[words.tables]()
    assert_true(P.valid and P.words)
    assert_equal(P.n, entries)
    var nfa = materialize[_build_static_nfa(pattern)]()
    var seed = UInt64(20261227)
    var found = 0
    for n in range(201):
        for _ in range(3):
            var text = List[Byte](capacity=n)
            while len(text) < n:
                for b in pieces[_next(seed) % len(pieces)].as_bytes():
                    if len(text) < n:
                        text.append(b)
            var input = Span(text)
            var start = 0 if n == 0 else _next(seed) % min(n, 7)
            var at = GapAt(True, True)
            while start <= n:
                var r = list_find[P](input, TABLES.ptr(), start, at)
                var stop = r[0] if r[0] >= 0 else n
                var slots = Array[Int, 2](fill=-1)
                var what = String(pattern, ", ", n, " from ", start)
                for q in range(start, stop):
                    assert_true(
                        heapbt_match(nfa, input, nfa.start, q, slots) < 0, what
                    )
                if r[0] < 0:
                    break
                assert_equal(
                    heapbt_match(nfa, input, nfa.start, r[0], slots),
                    r[1],
                    what,
                )
                found += 1
                start = r[1]
    assert_true(found > 700, String(found))


def test_every_length() raises:
    comptime if HAS_FAST_BYTE_SHUFFLE:
        _sweep[KEYWORDS, 14](
            [
                "if", " ", "else", "-", "constexpr", "constexpr2", " a ", "_",
                "unsigned_long ", "unsigned_lon ", "goto", "continue ", "é",
            ]
        )  # fmt: skip
        _sweep[MIXED, 14](
            [
                "ORDER", " ", "Order by", " by ", "group", "GROUP BY", "color ",
                "Colour", "GREY", "gRey", "X2", " x4", "Left-hand side of it",
                "left-hand sid", "SELECT", "select ", "Insert_into_9", "\n",
                "insert_into_9 ", "é",
            ]
        )  # fmt: skip


def test_what_is_a_list() raises:
    comptime EIGHT = "aa|bb|cc|dd|ee|ff|gg|hh"
    for c in [
        ("\\b(?:" + EIGHT + ")\\b", True),
        ("(\\b((?:" + EIGHT + "))\\b)", True),
        ("\\<(?:" + EIGHT + ")\\>", True),
        ("(?i)\\b(?:" + EIGHT + ")\\b", True),
        ("\\b(?:" + EIGHT + "|left-hand side|international)\\b", True),
        # Too few, and too much for a list.
        ("\\b(?:aa|bb|cc)\\b", False),
        ("\\b[a-z]{3}\\b", False),
        ("\\b[ab]{12}\\b", False),
        ("\\b(?:" + EIGHT + "|x+)\\b", False),
        ("\\b(?:" + EIGHT + "|" + "x" * 70 + ")\\b", False),
        # A word's edge is missing, or somewhere else.
        ("\\B(?:" + EIGHT + ")\\b", False),
        ("\\b(?:" + EIGHT + ")", False),
        ("(?:" + EIGHT + ")\\b", False),
        ("\\b(?:" + EIGHT + "|-x)\\b", False),
        ("\\b(?:" + EIGHT + "|x-)\\b", False),
        ("\\b(?:" + EIGHT + "|)\\b", False),
        ("\\b(?:" + EIGHT + ")\\b\\d", False),
        ("\\b(?:" + EIGHT + "|x\\b y)\\b", False),
        ("\\b(?:" + EIGHT + ")\\<", False),
        ("\\b(?:" + EIGHT + "|(?=x)xy)\\b", False),
        # A set of too many letters, and one behind too many bytes.
        ("\\b(?:" + EIGHT + "|x[aceg])\\b", True),
        ("\\b(?:" + EIGHT + "|x[acegi])\\b", False),
        # One SPLIT is enough, none is not.
        ("\\b(?:foo|bar)[1-4]\\b", True),
        ("\\b[a-d][1-4]\\b", False),
        ("\\b(?:" + EIGHT + "|" + "x" * 64 + "[ab])\\b", False),
        # A group that is not the whole match.
        ("\\b(?:" + EIGHT + "|(xx))\\b", False),
        ("\\b(x)?(?:" + EIGHT + ")\\b", False),
        ("()\\b(?:" + EIGHT + ")\\b", False),
        ("\\b()(?:" + EIGHT + ")\\b", False),
        ("\\b(?:" + EIGHT + ")\\b()", False),
    ]:
        comptime if HAS_FAST_BYTE_SHUFFLE:
            assert_equal(
                LiteralList(_build_static_nfa(c[0])).plan.valid, c[1], c[0]
            )


def test_verbs() raises:
    """The lane, dense and sparse text one after the other."""
    comptime R = Regex[KEYWORDS]
    comptime S = Regex[MIXED]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_words and S._use_words)
        assert_false(R._use_lf_dfa or R._use_dfa_span)
    var re = R()
    var se = S()
    var text = String()
    var pieces: List[String] = [
        "for x in while ", "do (else) ", "nothing to see here, ifs and fors ",
        "order by Colour ", "ORDER BY x3; left-hand side ", "\n",
    ]  # fmt: skip
    var seed = UInt64(3)
    for part in range(6):
        for _ in range(12):
            text += pieces[_next(seed) % len(pieces)]
        text += "There is some text in between with other terms. " * (30 * part)
    var want = re._pike_findall(text)
    var got = re.findall(text)
    assert_true(len(want) > 40)
    assert_equal(len(got), len(want))
    for i in range(len(got)):
        assert_equal(got[i], want[i])
    var at = 0
    var n = 0
    for m in se.iter(text):
        var w = se._pike_search(text, at)
        assert_equal(m.start, w.start)
        assert_equal(m.end, w.end)
        assert_equal(se.search(text, at).start, w.start)
        at = m.end
        n += 1
    assert_equal(se.count(text), n)
    assert_true(n > 15)
    var m = re.search("ifs a=if")
    assert_equal(m.start, 4)
    assert_equal(m.group_str("ifs a=if", 1), "a")
    assert_false(re.is_match("ifs"))
    assert_true(re.is_match("ifs(if", 4))
    assert_false(re.is_match("ifs(xif", 5))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
