"""Patterns too wide for the backtracker's code (`Regex._wide`): the lazy
automata that take anchors, the slots of a known span (lazy_look.mojo), and
the heap walk for the rest."""

from emberregex import Regex
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.lazy_lf import (
    LLF_ID_MASK,
    LLF_MIN_BYTES_PER_STATE,
    LLF_MIN_CLEARS,
    LLF_STATE_CAP,
    _Cache,
    LLF_MATCH_TAG,
    LLF_ROW_BYTES,
    LazyLF,
    lazy_lf_eligible,
)
from emberregex.lazy_look import (
    LSL_CELLS,
    LLK_BEFORE,
    LLK_DEAD_BEFORE,
    LazySlots,
    LookLF,
    _ctx_of,
    lazy_look_eligible,
)
from emberregex.nfa import NFA, _build_static_nfa, walk_size
from std.collections import Array
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)


def _walk(
    mut lf: LookLF, nfa: NFA, input: Span[Byte, _], pos: Int
) raises -> Tuple[Int, Int]:
    """The first match from `pos` on: `Regex._look_find_end` without its
    jumps, then the walk back."""
    lf.ensure_init(nfa)
    lf.run_start = pos
    var cur = lf.f_start(nfa, _ctx_of(-1 if pos == 0 else Int(input[pos - 1])))
    var last = pos if lf.fwd.flag[cur] else -1
    var q = pos
    while True:
        var b = -1
        var col = lf.ncls - 1
        if q < len(input):
            b = Int(input[q])
            col = Int(lf.cls[b])
        var t = Int(lf.fwd.trans[cur * lf.ncls + col])
        if t == -1:
            t = lf.f_step(nfa, cur, b, q)
        if t < 0:
            if t == Int(LLK_DEAD_BEFORE):
                last = q
            break
        if t & LLK_BEFORE:
            last = q
        q += 1
        cur = (t & LLF_ID_MASK) // (lf.ncls * LLF_ROW_BYTES)
        if t & LLF_MATCH_TAG:
            last = q
    if last < 0:
        return (-1, -1)
    return (lf.rev_find_start(nfa, input, last, pos), last)


def test_anchors_and_slots_agree_with_the_pike_vm() raises:
    var inputs: List[String] = [
        "",
        "ab",
        "xab ab\nabd",
        "ab_ -ab\n\nab",
        "\na\nb\n",
        "aab bbac, ab.",
        "abcabcab ab",
    ]
    var told = 0
    for p in [
        "(\\b(a)|a(b))(b?)",
        "\\b(\\w+)\\b",
        "(?m)^(a|ab)$",
        "(?m)(^|x)(a?)(b|$)",
        "(a*?)$",
        "^(a|\\n)*b",
        "(\\Bb|a)\\B(.)",
        "(?m)(a|\\b|$)+",
        "\\b{start}(a*)(b*)\\b{end}|( )",
        "(\\b{start-half}ab|b)(\\b{end-half}|b)",
        # No anchor: the slots come from `LazyLF`'s walk back.
        "(a|ab)(c|bcd)?(.*)",
        "((a)|(b)|(ab))+?( |$)",
        "(aab|a)(b)?((?: |b)*)(b|a)",
    ]:
        var nfa = _build_static_nfa(p)
        assert_true(lazy_look_eligible(nfa), p)
        var lf = LookLF()
        var plain = LazyLF()
        var slots = LazySlots()
        slots.ensure_init(nfa)
        var vm = PikeVM[8](nfa.copy())
        var bufs = _VMBuffers(len(nfa.states), 8)
        for text in inputs:
            var input = text.as_bytes()
            # match(): the first way at every byte, if that tells.
            var full = vm.full_match_with_bufs(text, bufs)
            var spans = Array[Int, 8](fill=-1)
            var known = slots.whole(
                nfa, input, 0, Int(spans.unsafe_ptr()), 8, lf.rev
            )
            if known >= 0:
                told += 1
                assert_equal(known == 1, full.matched, String(p, repr(text)))
                for i in range(8):
                    assert_equal(spans[i], full.slots[i], p)
            for pos in range(len(input) + 1):
                var want = vm._execute_with_bufs(
                    input, pos, bufs, unanchored=True
                )
                var what = String(p, " ", repr(text), " ", pos)
                assert_equal(
                    _walk(lf, nfa, input, pos), (want.start, want.end), what
                )
                if not want.matched:
                    continue
                for way in range(2):
                    # `asks`: a trace from the outset, or on demand.
                    var got = Array[Int, 8](fill=-1)
                    var addr = Int(got.unsafe_ptr())
                    slots.asks = way == 1
                    if lazy_lf_eligible(nfa):
                        plain.ensure_init(nfa)
                        assert_true(
                            slots.write(
                                nfa, input, want.start, want.end, addr, 8, plain
                            ),
                            what,
                        )
                    else:
                        assert_true(
                            slots.write(
                                nfa, input, want.start, want.end, addr, 8, lf
                            ),
                            what,
                        )
                    for i in range(8):
                        assert_equal(got[i], want.slots[i], what)
    assert_true(told > 40)
    for p in ["a(?=b)", "(a)\\1", "(?>a|ab)+c", "(?mR)^a", "(*UTF8)(*UCP)\\ba"]:
        assert_false(lazy_look_eligible(_build_static_nfa(p)), p)


def test_caches_that_are_full() raises:
    """States are dropped when there are LLF_STATE_CAP of them, and the search
    given up when that brought it no further; the tables of the slots begin
    again when they have grown too big."""
    var cache = _Cache()
    assert_true(LookLF._room(cache, 0))
    for clears in range(LLF_MIN_CLEARS + 1):
        for i in range(LLF_STATE_CAP):
            assert_equal(cache.intern([i], False, False, 2), i)
        if clears < LLF_MIN_CLEARS:
            assert_false(LookLF._room(cache, 0))
            assert_equal(cache.count(), 0)
    # Five bytes for each state are too few, and as many as it takes are not.
    with assert_raises():
        _ = LookLF._room(cache, 5 * LLF_STATE_CAP)
    assert_false(LookLF._room(cache, cache.built * LLF_MIN_BYTES_PER_STATE))

    var nfa = _build_static_nfa("(a)|(b)(c)")
    var slots = LazySlots()
    slots.ensure_init(nfa)
    for _ in range(2):
        for case_ in [("a", 0, 1), ("bc", 2, 4)]:
            var text = String(case_[0])
            var got = Array[Int, 6](fill=-1)
            var known = slots.whole(
                nfa,
                text.as_bytes(),
                0,
                Int(got.unsafe_ptr()),
                6,
                cache,
            )
            assert_equal(known, 1)
            assert_equal(got[case_[1]], 0)
            assert_equal(
                got[case_[2]], text.byte_length() if case_[2] == 1 else 1
            )
        slots.cells.resize(LSL_CELLS + 1, 0)


def test_walk_size() raises:
    # What a class repeats is a loop of the walk and not code.
    assert_true(walk_size(_build_static_nfa("a{1,2000}b"), 1 << 20) < 10)
    assert_true(walk_size(_build_static_nfa("[ab]{900}"), 1 << 20) < 10)
    assert_equal(walk_size(_build_static_nfa("abcdef"), 1 << 20), 7)
    assert_equal(walk_size(_build_static_nfa("abcdef"), 3), 3)
    # Nor is a long run of bytes, or of classes.
    var text = String("the quick brown fox jumps over the lazy dog ") * 4
    assert_equal(walk_size(_build_static_nfa(text), 1 << 20), 2)
    assert_true(walk_size(_build_static_nfa("(?i)" + text), 1 << 20) < 10)
    assert_equal(walk_size(_build_static_nfa(text + "|a"), 60), 4)


# 12 upper-case letters, each a few hundred states wide.
comptime WIDE = "(?u)\\b(\\p{Lu}{12})\\b(!)?|(\\d+)"


def test_a_wide_pattern_runs_on_data() raises:
    comptime R = Regex[WIDE]
    assert_true(R._wide)
    assert_true(R._use_lazy_lf)
    assert_true(R._use_look)
    assert_true(R._use_lazy_slots)
    var re = R()
    var text = "xABCDEFGHIJKL ÀBCDEFGHIJKÉ! ABCDEFGHIJKLM 17"
    var all = re.finditer(text)
    # `\b` is the ASCII one: the first word has none in front of its `À`.
    assert_equal(len(all), 1)
    assert_equal(all[0].group_span(3), (44, 46))
    var m = re.search(" ABCDEFGHIJKL! 5")
    assert_equal(m.span(), (1, 14))
    assert_equal(m.group_span(1), (1, 13))
    assert_equal(m.group_span(2), (13, 14))
    assert_equal(m.group_span(3), (-1, -1))
    assert_true(re.is_match("a 1"))
    assert_false(re.is_match("ABCDEFGHIJKLM"))
    assert_equal(re.count("1 2 ABCDEFGHIJKL"), 3)
    # The walk goes two bytes at a time, to an end at either, and stops at
    # its start state while the jumps from there pay.
    for n in range(5):
        var near = re.search(String(" ") * n + "17")
        assert_equal(near.span(), (n, n + 2))
    ref look = rebind[LookLF](re._look)
    assert_true(look.jumps.pay)
    assert_equal(re.count(String("1 ") * 100), 100)
    assert_equal(re.count(String("ABCDEFG ") * 100 + "1"), 1)
    assert_false(look.jumps.pay)
    assert_equal(re.count(String("ABCDEFG ") * 100 + "1"), 1)
    # match() follows the first way at every byte, and only where that
    # leaves a question the heap walk.
    m = re.match("ABCDEFGHIJKL!")
    assert_equal(m.group_span(2), (12, 13))
    assert_false(re.match("ABCDEFGHIJKL!!").matched)


def test_a_wide_pattern_with_a_lookahead_is_the_heap_walk() raises:
    """`_bt_wide`: no automaton takes the lookahead."""
    comptime R = Regex[
        "(?u)(\\p{L})1(\\p{L})2(\\p{L})3(\\p{L})4(\\p{L})5(\\p{L})(?!6)"
    ]
    assert_true(R._wide)
    assert_false(R._use_lf_lane or R._strategy.use_dfa)
    var re = R()
    var m = re.search("xa1b2c3d4e5f6 a1é2c3d4e5f7")
    assert_equal(m.span(), (14, 26))
    assert_equal(m.group_span(2), (16, 18))
    assert_true(re.match("a1é2c3d4e5я").matched)
    assert_false(re.match("a1é2c3d4e5f6").matched)
    for n in [3, 100]:
        var misses = String("𞤀1𞤀2𞤀3𞤀4𞤀5𞤀6 ") * n
        assert_false(re.is_match(misses))
        assert_equal(re.search(misses + "a1b2c3d4e5f").start, 31 * n)
        assert_equal(re.count(misses + "a1b2c3d4e5f-" + misses), 1)
        assert_equal(len(re.findall_groups("a1b2c3d4e5f " + misses)), 1)
    # Attempts that fail add up their steps, and a search that has spent more
    # than SBT_WALK_STEPS a byte goes on with the failure memo.
    var text = String("𞤀1𞤀2𞤀3𞤀4𞤀5𞤀6 ") * 700 + "a1b2c3d4e5f"
    var memo = List[UInt64]()
    var loops = R._Loops()
    var turned = -1
    var end = -1
    for pos in range(text.byte_length()):
        var slots = Array[Int, R._num_slots](fill=-1)
        end = re._bt(text.as_bytes(), pos, slots, memo, loops)
        if turned < 0 and len(memo) > 0:
            turned = pos
        if end >= 0:
            assert_equal(pos, 31 * 700)
            assert_equal(slots[0], pos)
            break
    assert_equal(end, text.byte_length())
    assert_true(5000 < turned < 20000)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
