"""The start masks of bit_starts.mojo: no place where a match begins is passed
over, whatever the pattern has in it, and few others are named."""

from emberregex import Regex
from emberregex.bit_starts import bits_find, build_bit_plan
from emberregex.executor import heapbt_match
from emberregex.nfa import _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_false, assert_true, TestSuite

comptime OCTETS = "\\b(?:(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\.){3}(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\b"
comptime URI = (
    "([a-zA-Z][a-zA-Z0-9]*)://([^ /\\n]+)(/[^ \\n]*)?|([^ @\\n]+)@([^ @\\n]+)"
)


def _next(mut seed: UInt64) -> Int:
    seed = seed * 6364136223846793005 + 1442695040888963407
    return Int(seed >> 33)


def _sweep[pattern: String](pieces: List[String], most: Float64) raises:
    """Every length 64..200, each text on a heap block of its own, against the
    heap walk at every position. `most`: positions that may pass for one that
    is a start."""
    comptime P = build_bit_plan(_build_static_nfa(pattern))
    assert_true(P.valid, pattern)
    var nfa = _build_static_nfa(pattern)
    # Made here it is the plan that the compiler made.
    var plan = build_bit_plan(nfa)
    assert_equal((plan.n, plan.root, plan.k), (P.n, P.root, P.k))
    assert_true(plan.kind.eq(P.kind).reduce_and())
    assert_true(plan.a.eq(P.a).reduce_and() and plan.b.eq(P.b).reduce_and())
    var seed = UInt64(20261229)
    var found = 0
    var passed = 0
    for n in range(64, 201):
        for _ in range(3):
            var text = List[Byte](capacity=n)
            while len(text) < n:
                for b in pieces[_next(seed) % len(pieces)].as_bytes():
                    if len(text) < n:
                        text.append(b)
            var input = Span(text)
            var next = 0
            for q in range(n + 1):
                if q > next or q == 0:
                    next = bits_find[P](input, q)
                    # The same in stretches, which say how far they came.
                    var by = q
                    var part = bits_find[P](input, by, 60)
                    while part < -1:
                        assert_true(-2 - part >= by + 60)
                        by = -2 - part
                        part = bits_find[P](input, by, 60)
                    assert_equal(part, next)
                    if next < 0:
                        next = n + 1
                var slots = Array[Int, 8](fill=-1)
                var is_match = (
                    heapbt_match(nfa, input, nfa.start, q, slots) >= 0
                )
                var what = String(pattern, ", ", n, " at ", q)
                if is_match:
                    assert_equal(q, next, what)
                found += Int(is_match)
                passed += Int(q == next)
    assert_true(found > 100, String(pattern, ": ", found))
    var rate = Float64(passed) / Float64(found)
    assert_true(rate <= most, String(pattern, ": ", rate))


def test_no_start_is_lost() raises:
    var numbers: List[String] = [
        "1", "25", "255", "256", "10.", "1.2.3.4", ".", " ", "249.0", "x",
        "300.1.1.1", "9.9.",
    ]  # fmt: skip
    _sweep[OCTETS](numbers, 1.6)
    _sweep["\\b\\d{1,3}(?:\\.\\d{1,3}){3}\\b"](numbers, 1.0)
    _sweep["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]"](
        ["K1A", " ", "0C9", "M5V3L9", "K", "1", "x"], 1.0
    )
    # Loops: one set after another, ends that lie behind the window, a loop of
    # several states.
    _sweep[URI](
        ["http", "://", ":/", "a", " ", "x.y", "/", "@", "me@", "\n", "Z9"], 1.3
    )
    _sweep["[a-c]+\\d*[x-z]+!"](
        ["abc", "a", "12", "x", "zy", "!", " ", "ca"], 1.01
    )
    _sweep["(?:[ab]\\d|x)+y{2,}"](["a1", "b2", "x", "y", "yy", " ", "a"], 3.2)
    _sweep["\\w+(?:[-.]\\w+)*@[a-z]{2,40}\\.com"](
        ["ab", "a.b", "-", "@", "abcdefghij", ".com", " ", "x@y."], 46.0
    )
    # Every word anchor; a line anchor, a lookahead and a group looked back at,
    # which are not looked into.
    _sweep["\\b{start}\\w\\d\\B\\w|\\W\\b{end-half}\\W="](
        ["a1", "b", " ", "_", "- =", "9", "=", "é"], 1.0
    )
    _sweep["\\<[a-c]\\d\\>|\\b{start-half}-\\b{end}|\\b7"](
        ["a1", "b2", "7", "-", " ", "x", "77", "a-"], 1.0
    )
    _sweep["(?m)^\\w{2}=(?=\\d)|(\\d)\\1x$"](
        ["ab=", "1", "\n", "11x", "x", " ", "cd=7"], 18.0
    )


def test_what_has_no_plan() raises:
    for p in [".*", "[a-z]*x?", "(?=ab)", "(?:ab|c)*", "$"]:
        assert_false(build_bit_plan(_build_static_nfa(p)).valid, p)
    # More values than there is room for, even with a short look ahead; and
    # more kinds of bytes.
    var steps = String("[ab]")
    var kinds = String("a")
    for i in range(1, 40):
        steps += String("|", "x" * (i % 7), "\\d" * (i % 5), "[ab]" * (i % 9))
        kinds += String("|", chr(98 + i), "x")
    assert_false(build_bit_plan(_build_static_nfa(steps)).valid)
    assert_false(build_bit_plan(_build_static_nfa(kinds)).valid)


def test_lane() raises:
    """Alone, and behind a fingerprint whose candidates keep failing; and back
    to that one over a stretch without a digit."""
    comptime U = Regex[URI]
    comptime O = Regex[OCTETS]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(U._use_bits and not U._use_fp and U._use_lf_lane)
        assert_true(O._use_bits and O._use_fp and O._use_lf_lane)
        # Parts with one place each are the fingerprint's alone.
        assert_false(Regex["\\d{4}-\\d\\d-\\d\\d"]._use_bits)
        # Branches of such parts, too: it asks them apart.
        for c in [
            ("[cgt]gggtaaa|tttaccc[acg]", True),
            ("ab\\d|cd|e[fg]h", True),
            ("ab\\d\\d?x|cd", False),
            ("a(?:b|cd)e", False),
            ("ab\\d+x|cd", False),
        ]:
            assert_equal(
                build_bit_plan(_build_static_nfa(c[0])).fixed, c[1], c[0]
            )
    var text = String()
    for i in range(400):
        text += String("x", i, ".1.2 256.1.2.3 v1.2.3.4a ftp:/x a:// b@@ ")
        if i % 40 == 7:
            text += String("10.0.0.", i % 256, " see http://x.y/z or me@home ")
        if i % 100 == 50:
            text += String("nothing in here, not a number at all") * 200
    var re = O()
    var want = re._pike_finditer(text)
    assert_equal(len(want), 10)
    var got = re.finditer(text)
    assert_equal(len(got), 10)
    for i in range(10):
        assert_equal(got[i].start, want[i].start)
        assert_equal(got[i].end, want[i].end)
    assert_equal(re.count(text), 10)
    var uri = U()
    var wanted = uri._pike_finditer(text)
    var i = 0
    for m in uri.iter(text):
        assert_equal(m.start, wanted[i].start)
        assert_equal(m.end, wanted[i].end)
        assert_equal(m.slots[0], wanted[i].slots[0])
        i += 1
    assert_equal(i, len(wanted))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
