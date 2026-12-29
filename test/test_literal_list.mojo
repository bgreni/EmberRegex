"""The lists of strings of literal_list.mojo: what is one, the two filters in
front of the hash table, and the verbs on it."""

from emberregex import Regex
from emberregex.executor import heapbt_match
from emberregex.fingerprint import build_fingerprint
from emberregex.gap import GapAt
from emberregex.literal_list import LIST_FP_BAR, LiteralList, list_find
from emberregex.nfa import _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_bytes import static_bytes
from std.testing import assert_equal, assert_false, assert_true, TestSuite

# Strings that begin another, before it and behind it; more than eight that
# begin alike; more than 8 and more than 16 bytes.
comptime MASKS = (
    "inter|interact|internal|internet|interval|interviews|inte|intend|into"
    "|international|in the middle of the night|in the middle of the day"
    "|a man|a plan|a canal|pa(?:na|per)ma|x[0-3]y|zz"
)
comptime CASELESS = (
    "(?i)(?:select|insert|update|delete|(?-i:FROM|where)|order by|group"
    "|limit|offset|é_|having)"
)
comptime GRAMS = (
    "characteristic|internationally|representation|responsibility"
    "|straightforward|characteristics of it|(?i:communications)|understanding"
    # (A gram of two strings, further on in the one that begins first.)
    "|administrative|identification|erstanding it is"
)


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _sweep[
    pattern: String, entries: Int, masks: Bool
](pieces: List[String]) raises:
    """Every length 0..200 on a heap block of its own, all matches from a few
    starts, against the heap walk at every position."""
    comptime list = LiteralList(_build_static_nfa(pattern), masks)
    comptime P = list.plan
    comptime TABLES = static_bytes[list.tables]()
    assert_true(P.valid)
    assert_equal(P.n, entries)
    assert_equal(P.k > 0, masks)
    var nfa = materialize[_build_static_nfa(pattern)]()
    # (Every byte of the tables is written: made here they are the same.)
    assert_true(LiteralList(nfa, masks).tables == materialize[list.tables]())
    var seed = UInt64(20261228)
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
        _sweep[MASKS, 22, True](
            [
                "inter", " ", "interact", "internat", "ional", "int", "interview",
                "s", "a man", " a pla", "a canal", "panama", "paperm", "x2y",
                "in the middle of the ", "night", "day", "z", "zz", "zz", "é",
            ]
        )  # fmt: skip
        _sweep[CASELESS, 12, True](
            [
                "Select", "INSERT", " ", "updat", "e", "FROM", "from", "WHERE",
                "where", "order BY", "order", "Group", "limiT", "é", "_", "é_",
                "\xe9_", "offset", "hav", "ing", "@",
            ]
        )  # fmt: skip
    _sweep[GRAMS, 11, False](
        [
            "characteristic", "s of it", " ", "internationally", "represent",
            "ation", "Communications", "responsibility", "communICATIONS",
            "administrative", "understand", "ing", "identification", "é",
            " it is",
        ]
    )  # fmt: skip


def test_far_apart() raises:
    """Strings that share a rare byte, thousands of bytes apart: the scan for
    that byte takes over (`_FAR`), and hands back at what it finds."""
    comptime nfa = _build_static_nfa(
        "user_id|user_name|user_email|user_role|user_key|user_url|user_age"
        "|user_zip|user_tag"
    )
    comptime list = LiteralList(nfa)
    comptime fp = build_fingerprint(nfa)
    comptime TABLES = static_bytes[list.tables]()
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(list.plan.k > 0)
        assert_true(fp.valid and fp.density <= LIST_FP_BAR)
        var seed = UInt64(77)
        for _ in range(300):
            var text = List[Byte]()
            var want = List[Int]()
            for _ in range(_next(seed) % 4):
                for _ in range(_next(seed) % 6000):
                    text.append(46)
                # A few of the shared bytes, and no string.
                if _next(seed) % 2 == 0:
                    for b in "user_nope user_".as_bytes():
                        text.append(b)
                else:
                    want.append(len(text))
                    for b in "user_zip".as_bytes():
                        text.append(b)
            for _ in range(_next(seed) % 3000):
                text.append(46)
            var at = GapAt(True, True)
            var start = 0
            for w in want:
                var r = list_find[list.plan, fp](text, TABLES.ptr(), start, at)
                assert_equal(r[0], w)
                assert_equal(r[1], w + 8)
                start = r[1]
            assert_equal(
                list_find[list.plan, fp](text, TABLES.ptr(), start, at)[0], -1
            )


def test_what_is_a_list() raises:
    comptime NINE = "ab|bc|cd|de|ef|fg|gh|hi|jk"
    for c in [
        (NINE, True),
        ("((?:" + NINE + "))", True),
        ("(?i)" + NINE, True),
        ("(?:" + NINE + ")q?", True),
        # A string is as long as the bytes of its state say.
        (NINE + "|" + "x" * 64, True),
        # Few, and too much for a list.
        ("ab|bc|cd", False),
        (NINE + "|x+", False),
        (NINE + "|", False),
        (NINE + "|" + "x" * 70, False),
        # No choice but that of a class: the start plans find it.
        ("[abc][def]", False),
        ("a(?:b|c|d|e|f|g|h|i|j)", False),
        # Not the strings alone.
        ("\\b(?:" + NINE + ")", False),
        ("^(?:" + NINE + ")", False),
        ("(?:" + NINE + ")$", False),
        # A group that is not the whole match.
        ("(ab)|bc|cd|de|ef|fg|gh|hi|jk", False),
        ("(?:" + NINE + ")()", False),
        # Every byte of a text would be asked for.
        ("e|t|a|o|i|n|s|r|h th", False),
    ]:
        comptime if HAS_FAST_BYTE_SHUFFLE:
            assert_equal(
                LiteralList(_build_static_nfa(c[0])).plan.valid, c[1], c[0]
            )


def test_verbs() raises:
    """The lane, on texts of a chunk and less and of several, a match right
    behind another among them."""
    comptime R = Regex["(" + MASKS + ")"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(R._use_words and R._LIST_PLAN.k > 0)
        assert_false(R._use_lf_lane or R._strategy.use_teddy)
    var re = R()
    var pieces: List[String] = [
        "interact", "inter", " ", "into", "zz", "panama", "x1y", "z", "in the ",
        "nothing to see in this part of a text ", "international",
    ]  # fmt: skip
    var seed = UInt64(5)
    for size in [0, 1, 3, 9, 200]:
        for _ in range(40 if size < 200 else 3):
            var text = String()
            for _ in range(size):
                text += pieces[_next(seed) % len(pieces)]
            var want = re._pike_finditer(text)
            assert_equal(re.count(text), len(want))
            var i = 0
            for m in re.iter(text):
                assert_equal(m.start, want[i].start)
                assert_equal(m.end, want[i].end)
                assert_equal(m.slots[0], m.start)
                assert_equal(m.slots[1], m.end)
                i += 1
            assert_equal(i, len(want))
            assert_equal(re.replace(text, "<>"), re._pike_replace(text, "<>"))
            assert_equal(len(re.split(text)) > 1, len(want) > 0)
            var one = re.search(text)
            assert_equal(one.matched, len(want) > 0)
            assert_equal(re.is_match(text), one.matched)
            if one.matched:
                assert_equal(one.start, want[0].start)
                assert_equal(one.end, want[0].end)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
