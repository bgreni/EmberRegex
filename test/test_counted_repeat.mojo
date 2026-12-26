"""Iterative counted repetition (`x{n,m}`) in the specialized backtracker.

`_build_repetition` expands a counted quantifier into `n` required copies of
the body plus either a star loop (`{n,}`) or `(m-n)` optional copies wrapped
in `?` SPLITs (`{n,m}`). The DFA lanes need that expansion, but for the
backtracker it means one function instantiation and one stack frame PER COPY:
`a{1,2000}` compiled ~4000 specialized walkers and recursed 2000 deep.

When the body is a single consuming state and no capture is written inside
the chain, every path through it that consumes k bytes is the same path, so
the chain can be walked as a counted loop instead. `_sbt_counted_shape`
recognises that at compile time and the walker compiles it to one bounded
loop whose only recursive call is into the chain's exit.

These tests pin three things:
  1. the comptime shape detection itself (`sbt_counted_shapes`) — including
     the shapes it must REFUSE (multi-state bodies, captured bodies),
  2. that every affected pattern still agrees with the Pike VM, which shares
     the backtracker's leftmost-first semantics but none of its rewrites,
  3. that the chain no longer costs a frame per copy: `a{1,2000}b` over 2000
     `a`s must return from `_sbt_run` instead of conceding to the Pike VM.

Every pattern here carries a capture group so that engine selection keeps it
on the backtracker (a capture-free counted repeat goes to a DFA lane and
would never exercise this code); `test_all_patterns_stay_off_the_dfa` pins
that.
"""

from emberregex import Regex
from emberregex.backtrack import (
    SBT_BUDGET,
    SBT_RUN_LANES,
    SBT_RUN_LITERAL,
    SBT_RUN_UNIFORM,
    _SP_STRIDE,
    _sbt_counted_shape,
    _sbt_try_match,
    sbt_counted_shapes,
    sbt_info_at,
    sbt_run_shapes,
    sbt_state_plan,
)
from emberregex.engine import _sbt_run
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.nfa import NFA
from std.collections import Array
from std.testing import assert_true, assert_false, assert_equal, TestSuite
from std.time import perf_counter_ns


# --- comptime shape detection ----------------------------------------------


def _fmt_bounds(nfa: NFA, needs_guard: Bool) -> String:
    """`"lo:hi lo:hi"` for every counted chain the walker compiles, in state
    order. A string keeps the pin readable and the comparison exact."""
    var v = sbt_counted_shapes(nfa, needs_guard)
    var out = String("")
    for i in range(0, len(v), 3):
        if i > 0:
            out += " "
        out += String(v[i + 1]) + ":" + String(v[i + 2])
    return out^


def _bounds_str[pattern: String]() -> String:
    comptime s = _fmt_bounds(
        Regex[pattern].nfa, Regex[pattern]._sbt_plan.needs_guard
    )
    return s


def test_shape_bounded_charset() raises:
    assert_equal(_bounds_str["([a-z]{3,7})\\d"](), "3:7")
    # The giveback twin of that pattern (bench counted_repeat_giveback_2KB):
    # same chain, but an exit that starts on the body's own class.
    assert_equal(_bounds_str["([a-z]{3,7})[a-z]x"](), "3:7")
    assert_equal(_bounds_str["([^x]{2,4})[^x]y"](), "2:4")


def test_shape_unbounded_is_minus_one() raises:
    assert_equal(_bounds_str["(a{2,})b"](), "2:-1")
    assert_equal(_bounds_str["([^x]{2,})y"](), "2:-1")


def test_shape_zero_lower_bound() raises:
    assert_equal(_bounds_str["(.{0,5})x"](), "0:5")
    assert_equal(_bounds_str["(x)a{0,3}$"](), "0:3")


def test_shape_refuses_fixed_chains() raises:
    """A fixed chain (`hi == lo`) is a run of body states whose recursive
    call is a TAIL call, so the compiler already turns it into a jump: it
    costs no frame and there is no giveback to collapse. The counted form
    would buy instantiations and give up the tail call to do it."""
    assert_equal(_bounds_str["(a{3})"](), "")
    assert_equal(_bounds_str["(x)a{4}b"](), "")
    # Same shape from a different surface syntax: a literal run.
    assert_equal(_bounds_str["(x)aaab"](), "")


def _fmt_runs(nfa: NFA, cyclic: List[Bool], needs_guard: Bool) -> String:
    """`"len:kind len:kind"` for every fixed run the walker compiles to
    one loop, in state order."""
    var v = sbt_run_shapes(nfa, cyclic, needs_guard)
    var out = String("")
    for i in range(0, len(v), 3):
        if i > 0:
            out += " "
        out += String(v[i + 1]) + ":" + String(v[i + 2])
    return out^


def _runs_str[pattern: String]() -> String:
    comptime s = _fmt_runs(
        Regex[pattern].nfa,
        Regex[pattern]._cyclic,
        Regex[pattern]._sbt_plan.needs_guard,
    )
    return s


def test_long_fixed_runs_are_one_loop() raises:
    """A fixed chain is refused by the counted form (above) and used to be
    one instantiation per copy: exact, but LLVM's cost for the inlined
    chain grows faster than its length (28 s for `a{400}`). From 16 CHAR
    states, or 32 class states, the walker compares the run in one loop
    and then calls the state after it. Shorter runs keep the chain."""
    comptime LIT = "(\\w+) the quick brown fox (\\d+)"
    comptime CLS = "(x)[0-9a-f]{32}(y)"
    assert_equal(_runs_str[LIT](), String("21:") + String(SBT_RUN_LITERAL))
    # `x`, the class, `y`: with a byte shuffle all of it, a vector at a time.
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(_runs_str[CLS](), String("32:") + String(SBT_RUN_LANES))
    else:
        assert_equal(_runs_str[CLS](), String("32:") + String(SBT_RUN_UNIFORM))
    assert_equal(_runs_str["(x)a{4}b"](), "")
    assert_equal(_runs_str["([a-z]{3,7})\\d"](), "")
    assert_false(Regex[LIT]._strategy.use_dfa)
    assert_false(Regex[CLS]._strategy.use_dfa)

    var lit = Regex[LIT]()
    var base = String("over the quick brown fox 42 jumps")
    var m = lit.search(base)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 27)
    assert_equal(m.group_str(base, 1), "over")
    assert_equal(m.group_str(base, 2), "42")
    # Every byte of the run matters, and so does every byte of the input:
    # one wrong byte anywhere in the run, or an input that ends inside it,
    # refutes the match — in agreement with the Pike VM on every verb.
    var bytes = base.as_bytes()
    for k in range(4, 25):
        var wrong = String("")
        var cut = String("")
        for i in range(len(bytes)):
            if i == k:
                wrong += "#"
            else:
                wrong += chr(Int(bytes[i]))
            if i < k:
                cut += chr(Int(bytes[i]))
        assert_false(lit.search(wrong).matched, wrong)
        assert_false(lit.search(cut).matched, cut)
        _assert_pike_agrees[LIT](wrong, "wrong byte " + String(k))
        _assert_pike_agrees[LIT](cut, "cut at " + String(k))
    _assert_pike_agrees[LIT](base + base, "twice")

    var cls = Regex[CLS]()
    var hex = String("x0123456789abcdef0123456789ABCDEFy")
    assert_false(cls.match(hex).matched)  # upper case is not in the class
    var good = String("x0123456789abcdef0123456789abcdefy")
    var g = cls.match(good)
    assert_true(g.matched)
    assert_equal(g.end, 34)
    assert_equal(g.slots[2], 33)
    _sweep[CLS](
        ["x", "y", "0", "9", "a", "f", "g"],
        "class run",
        [good, good + good, "x" + good, String("x") + "0" * 31 + "y", hex],
    )


def _state_outside_plan(nfa: NFA, cyclic: List[Bool], needs_guard: Bool) -> Int:
    """The first state whose counted shape the plan does not hold (the
    walker is never instantiated there on its own) but which would start
    a counted chain if it were, or -1."""
    var plan = sbt_state_plan(nfa, cyclic, needs_guard)
    for s in range(len(nfa.states)):
        var info = sbt_info_at(plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE))
        if not info.cnt_known and _sbt_counted_shape(nfa, s).ok:
            return s
    return -1


def _end_from_state_outside_plan[p: String](input: String) -> Int:
    comptime R = Regex[p]
    comptime K = _state_outside_plan(R.nfa, R._cyclic, R._sbt_plan.needs_guard)
    comptime if K < 0:
        return -2
    else:
        var slots = Array[Int, R._num_slots](fill=-1)
        var budget = SBT_BUDGET
        return _sbt_try_match[
            pattern=R._pat,
            state_idx=K,
            num_slots=R._num_slots,
            anchored_end=False,
            memo_on=False,
        ](input.as_bytes(), 0, slots, budget, 0)


def test_walker_asks_directly_at_a_state_outside_the_plan() raises:
    """The plan computes a counted shape only for the states the walker
    can reach (and where a run needs to know); anywhere else the record
    says "unknown" and the walker asks `_sbt_counted_shape` on the light
    copy, loop filter included. Nothing instantiates the walker at such a
    state on its own, so this does: the second required copy of each
    chain, from which the rest is still a counted loop — `[a-z]{2,6}\\d`
    and the lazy `a{1,4}?b`."""
    assert_equal(_end_from_state_outside_plan["([a-z]{3,7})\\d"]("abc5"), 4)
    assert_equal(_end_from_state_outside_plan["([a-z]{3,7})\\d"]("abcdef5"), 7)
    assert_equal(_end_from_state_outside_plan["([a-z]{3,7})\\d"]("a5"), -1)
    assert_equal(
        _end_from_state_outside_plan["([a-z]{3,7})\\d"]("abcdefg5"), -1
    )
    assert_equal(_end_from_state_outside_plan["(a{2,5}?)b"]("aab"), 3)
    assert_equal(_end_from_state_outside_plan["(a{2,5}?)b"]("aaaab"), 5)
    assert_equal(_end_from_state_outside_plan["(a{2,5}?)b"]("b"), -1)
    assert_equal(_end_from_state_outside_plan["(a{2,5}?)b"]("aaaaab"), -1)
    assert_equal(_end_from_state_outside_plan["(a{2,5}?)b"]("aaa"), -1)


def test_shape_refuses_input_depth_recursion() raises:
    """The whole NFA is refused when it contains a general cyclic SPLIT.

    Those walks already recurse once per input byte, and the counted loop
    calls its exit from inside the giveback — not a tail position — where
    the body copies it replaces were tail calls costing no frame. Trading
    free frames for real ones there overflows the stack, and a call count
    cannot catch it because it counts CALLS, not stack: measured,
    `(?:a|a{2,3})+b` on 2000 `a`s went from completing to crashing.
    """
    assert_equal(_bounds_str["((?:a|a{2,3})+)b"](), "")
    assert_equal(_bounds_str["(?:a|aa)+b"](), "")
    assert_equal(_bounds_str["(a|aa)+b"](), "")
    assert_equal(_bounds_str["([a-z]+[0-9]{2,5})+x"](), "")
    # Same chain, same pattern, minus the cyclic SPLIT: it fires again.
    assert_equal(_bounds_str["([a-z]+[0-9]{2,5})x"](), "2:5")


def test_nested_counted_recursion_matches_pike() raises:
    """Behavioural companion to the pin above — the refused shapes must
    still answer correctly, on the general path."""
    var alpha: List[String] = ["a", "b", "x", "0", "1"]
    _sweep["((?:a|a{2,3})+)b"](
        alpha, "cyclic-counted", ["aab", "aaab", "ab", "aaaaab", "aaa"]
    )
    _sweep["([a-z]+[0-9]{2,5})+x"](
        alpha, "cyclic-counted-2", ["ab12x", "a123b45x", "ab1x", "ab12"]
    )


def test_shape_lazy_counted() raises:
    assert_equal(_bounds_str["(a{2,5}?)b"](), "2:5")


def test_shape_nested_dotted_quad() raises:
    # The outer `{3}` has a multi-state body and stays expanded; each of the
    # four `\\d{1,3}` inside it is compiled to a loop.
    assert_equal(
        _bounds_str["(\\d{1,3})(?:\\.\\d{1,3}){3}"](), "1:3 1:3 1:3 1:3"
    )


def test_shape_refuses_multi_state_body() raises:
    # `(?:ab){2,3}` repeats two states; there is no single byte class to
    # count, so the chain must stay on the general path.
    assert_equal(_bounds_str["((?:ab){2,3})"](), "")


def test_shape_refuses_captured_body() raises:
    # `(a){3}` writes slots inside the chain, so paths of equal length are
    # NOT interchangeable — which copy ran decides the capture.
    assert_equal(_bounds_str["((a){3})"](), "")
    assert_equal(_bounds_str["((a){2,4})"](), "")


def test_shape_leaves_simple_loops_alone() raises:
    # `a+` / `a*` / `a?` are already iterative in the SPLIT branch, which
    # also carries the folded-exit specializations. The gate must not steal
    # them.
    assert_equal(_bounds_str["(x)a+b"](), "")
    assert_equal(_bounds_str["(x)a*b"](), "")
    assert_equal(_bounds_str["(x)a?b"](), "")
    assert_equal(_bounds_str["(x)a{1,2}b"](), "")
    # One optional copy is one SPLIT frame either way.
    assert_equal(_bounds_str["(x)a{0,1}b"](), "")


def test_all_patterns_stay_off_the_dfa() raises:
    """`_strategy.use_dfa` governs match(): these pins say match() runs
    the counted loop on the backtracker for every differential pattern.
    The search verbs of a capture pattern with a DFA-representable shape
    ride the DFA-bounded capture lane (`Regex._use_dfa_span`), whose
    anchored attempts and span confirms are this same backtracker, so the
    differential below still executes the counted loop in search and
    findall as well — but through the lane. The two bench rows carry a
    leading `(?=[a-z])` (same language, `can_use_dfa` off) so they time
    the loop alone; pin that they stay off every lane."""
    assert_false(Regex["(?=[a-z])([a-z]{3,7})\\d"]._use_lf_lane)
    assert_false(Regex["(?=[a-z])([a-z]{3,7})\\d"]._use_dfa_span)
    assert_false(Regex["(?=[a-z])([a-z]{3,7})[a-z]x"]._use_lf_lane)
    assert_false(Regex["(?=[a-z])([a-z]{3,7})[a-z]x"]._use_dfa_span)
    assert_equal(_bounds_str["(?=[a-z])([a-z]{3,7})\\d"](), "3:7")
    assert_equal(_bounds_str["(?=[a-z])([a-z]{3,7})[a-z]x"](), "3:7")
    assert_true(Regex["([a-z]{3,7})\\d"]._use_dfa_span)
    assert_false(Regex["([a-z]{3,7})\\d"]._strategy.use_dfa)
    assert_false(Regex["(a{2,})b"]._strategy.use_dfa)
    assert_false(Regex["(.{0,5})x"]._strategy.use_dfa)
    assert_false(Regex["((?:ab){2,3})"]._strategy.use_dfa)
    assert_false(Regex["(\\d{1,3})(?:\\.\\d{1,3}){3}"]._strategy.use_dfa)
    assert_false(Regex["(a{3})"]._strategy.use_dfa)
    assert_false(Regex["(x)a{0,3}$"]._strategy.use_dfa)
    assert_false(Regex["(a{2,5}?)b"]._strategy.use_dfa)
    assert_false(Regex["((a){3})"]._strategy.use_dfa)
    assert_false(Regex["([^x]{2,})y"]._strategy.use_dfa)
    assert_false(Regex["([a-z]{2,4})a"]._strategy.use_dfa)
    assert_false(Regex["(a{2,4})(?:b|$)"]._strategy.use_dfa)
    assert_false(Regex["(a{2,5}?)(?:b|$)"]._strategy.use_dfa)
    assert_false(Regex["(.{1,4}?)(?:x|$)"]._strategy.use_dfa)
    assert_false(Regex["(x)a{2,4}"]._strategy.use_dfa)
    assert_false(Regex["([^x]{2,4})[^x]y"]._strategy.use_dfa)
    assert_false(Regex["([a-z]{3,7})[a-z]x"]._strategy.use_dfa)
    assert_false(Regex["((?:a|a{2,3})+)b"]._strategy.use_dfa)
    assert_false(Regex["([a-z]+[0-9]{2,5})+x"]._strategy.use_dfa)
    assert_false(Regex["([a-z]+[0-9]{2,5})x"]._strategy.use_dfa)


# --- differential against the Pike VM ---------------------------------------


def _lcg_bytes(seed: Int, n: Int, alphabet: List[String]) -> String:
    """LCG stream seeded from BOTH `seed` and `n`, so the ten lengths of one
    seed are ten independent inputs rather than prefixes of one stream.

    The alphabet holds whole CHARACTERS, not single bytes, so that
    multi-byte entries land as valid UTF-8 (a stream of loose bytes >= 0x80
    is not a `String` and crashes on construction). The engine is
    byte-oriented here, so it still sees the individual high bytes — which
    is the point of having them."""
    var out = String("")
    var x = (seed * 1000003 + n * 104729 + 12345) & 0x7FFFFFFF
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out += alphabet[x % len(alphabet)]
    return out^


def _assert_pike_agrees[pattern: String](data: String, label: String) raises:
    var re = Regex[pattern]()

    var got = re.search(data)
    var want = re._pike_search(data)
    assert_equal(got.matched, want.matched, label + " search matched")
    if want.matched:
        assert_equal(got.start, want.start, label + " search start")
        assert_equal(got.end, want.end, label + " search end")
        for i in range(Regex[pattern]._num_slots):
            assert_equal(
                got.slots[i], want.slots[i], label + " slot " + String(i)
            )

    # match() (anchored at 0) reaches the same branch through `anchored_end`,
    # which the folded-exit forms of the counted loop treat separately.
    var gm = re.match(data)
    var wm = re._pike_match(data)
    assert_equal(gm.matched, wm.matched, label + " match matched")
    if wm.matched:
        assert_equal(gm.end, wm.end, label + " match end")
        for i in range(Regex[pattern]._num_slots):
            assert_equal(
                gm.slots[i], wm.slots[i], label + " match slot " + String(i)
            )

    # findall() restarts the walk at every candidate position, so it is the
    # verb that would expose an off-by-one in the giveback bound.
    var gf = re.findall(data)
    var wf = re._pike_findall(data)
    assert_equal(len(gf), len(wf), label + " findall count")
    for i in range(len(wf)):
        assert_equal(gf[i], wf[i], label + " findall " + String(i))


def _sweep[
    pattern: String
](alphabet: List[String], label: String, crafted: List[String]) raises:
    """50 LCG inputs plus the crafted ones — random text over a small
    alphabet rarely produces the exact run lengths that sit on a counted
    chain's `lo`/`hi` boundary, which is where the bugs are."""
    for seed in [1, 7, 42, 99, 20260823]:
        for n in [0, 1, 2, 3, 5, 8, 13, 21, 34, 55]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_pike_agrees[pattern](
                data, label + " seed=" + String(seed) + " n=" + String(n)
            )
    for c in crafted:
        _assert_pike_agrees[pattern](c, label + " crafted=" + c)


def test_counted_against_pike() raises:
    # a b x y z 0 1 9 . space \n plus four bytes >= 0x80. The engine is
    # byte-oriented here (no `(?u)`), and the high bytes are what make
    # `[^x]{2,}` and `.{0,5}` — whose classes are defined by what they
    # EXCLUDE — actually see the other 128 values of the byte range.
    var alpha: List[String] = [
        "a",
        "b",
        "x",
        "y",
        "z",
        "0",
        "1",
        "9",
        ".",
        " ",
        "\n",
    ]

    # Bounded charset body, digit exit: the giveback walks 7 -> 3.
    _sweep["([a-z]{3,7})\\d"](
        alpha,
        "bounded-charset",
        ["abc1", "ab1", "abcdefg9", "abcdefgh9", "abcdefgh", "zzz0zzz"],
    )
    # Unbounded tail (`{n,}` = required copies + star loop).
    _sweep["(a{2,})b"](
        alpha, "unbounded", ["aab", "ab", "aaaab", "b", "aaa", "xaaab"]
    )
    _sweep["([^x]{2,})y"](
        alpha, "unbounded-negated", ["aby", "ay", "y", "abxy", "aaay"]
    )
    # lo == 0, ANY body — the whole chain may consume nothing.
    _sweep["(.{0,5})x"](
        alpha, "zero-lower", ["x", "ax", "abcdex", "abcdefx", "\nx", "a\nx"]
    )
    # Multi-state body: must still work, via the general path.
    _sweep["((?:ab){2,3})"](
        alpha, "multi-state-body", ["abab", "ababab", "abababab", "ab", ""]
    )
    # Four counted chains in one pattern.
    _sweep["(\\d{1,3})(?:\\.\\d{1,3}){3}"](
        alpha,
        "dotted-quad",
        ["1.2.3.4", "192.168.0.1", "255.255.255.255", "1.2.3", "1234.1.1.1"],
    )
    # Exact count: refused by the gate, so this pins that the general path
    # still produces the same answers for a shape the detector SEES.
    _sweep["(a{3})"](alpha, "exact", ["aaa", "aa", "aaaa", "", "baaa"])
    # Zero lower bound against an EOL exit — the folded `$` form.
    _sweep["(x)a{0,3}$"](
        alpha, "eol-exit", ["x", "xa", "xaaa", "xaaaa", "xb", "xa\n"]
    )
    # Lazy counted repeat: shortest count first.
    _sweep["(a{2,5}?)b"](
        alpha, "lazy", ["aab", "ab", "aaab", "aaaaab", "aaaaaab", "aa"]
    )
    # Captures inside the chain: general path, last copy wins the slot.
    _sweep["((a){3})"](alpha, "captured-body", ["aaa", "aa", "aaaa", "xaaa"])
    # A counted chain whose exit shares the body's byte class, so nothing can
    # be possessified and every giveback position is really tried.
    _sweep["([a-z]{2,4})a"](
        alpha, "overlapping-exit", ["aaa", "aab", "zzzza", "zza", "za"]
    )
    # Exits that can match EMPTY switch the giveback/skip analysis off
    # entirely (`SbtGiveback.all`), which is the only configuration in
    # which the loops step one count at a time. Without these the lazy
    # extension and the greedy hand-back are dead code in this file: a
    # possessified exit resolves both in a single iteration.
    _sweep["(a{2,4})(?:b|$)"](
        alpha, "greedy-empty-capable", ["aa", "aab", "aaaa", "aaaaa", "a"]
    )
    _sweep["(a{2,5}?)(?:b|$)"](
        alpha, "lazy-empty-capable", ["aa", "aab", "aaaab", "aaaaaa", "a"]
    )
    _sweep["(.{1,4}?)(?:x|$)"](
        alpha, "lazy-any-empty-capable", ["a", "abx", "abcdx", "abcdex", "x"]
    )
    # The chain runs straight into MATCH, which both loops fold: the greedy
    # one returns its longest reach without calling the exit at all.
    _sweep["(x)a{2,4}"](
        alpha, "exit-is-match", ["xaa", "xa", "xaaaa", "xaaaaa"]
    )


def _assert_pike_spans_agree[
    pattern: String
](data: String, label: String) raises:
    """Differential that compares OFFSETS only — never match text.

    The sweep above materializes every match as a `String` (findall,
    group_str), which is fine over ASCII and impossible over bytes >= 0x80:
    a leftmost-first match of `[^x]{2,}` may legitimately start or end in
    the middle of a multi-byte sequence, and slicing a `String` there is not
    a `String`. The engine is byte-oriented, so offsets are the whole
    answer anyway."""
    var re = Regex[pattern]()

    var got = re.search(data)
    var want = re._pike_search(data)
    assert_equal(got.matched, want.matched, label + " search matched")
    if want.matched:
        assert_equal(got.start, want.start, label + " search start")
        assert_equal(got.end, want.end, label + " search end")
        for i in range(Regex[pattern]._num_slots):
            assert_equal(
                got.slots[i], want.slots[i], label + " slot " + String(i)
            )

    var gm = re.match(data)
    var wm = re._pike_match(data)
    assert_equal(gm.matched, wm.matched, label + " match matched")
    if wm.matched:
        assert_equal(gm.end, wm.end, label + " match end")


def _sweep_high_bytes[
    pattern: String
](alphabet: List[String], label: String) raises:
    for seed in [3, 11, 57, 4242, 20260823]:
        for n in [0, 1, 2, 3, 5, 8, 13, 21, 34, 55]:
            var data = _lcg_bytes(seed, n, alphabet)
            _assert_pike_spans_agree[pattern](
                data, label + " seed=" + String(seed) + " n=" + String(n)
            )


def test_counted_high_bytes_against_pike() raises:
    """The classes defined by what they EXCLUDE (`[^x]`, `.`) accept every
    byte >= 0x80, and nothing in the ASCII sweep above ever hands them one.
    The alphabet holds whole characters so the inputs stay valid UTF-8;
    the byte-oriented engine still sees the individual high bytes."""
    var alpha: List[String] = [
        "a",
        "b",
        "x",
        "y",
        "0",
        " ",
        "\n",
        "é",
        "€",
        "Ā",
        "ÿ",
    ]
    _sweep_high_bytes["([^x]{2,})y"](alpha, "hi-negated")
    _sweep_high_bytes["(.{0,5})x"](alpha, "hi-any")
    _sweep_high_bytes["([a-z]{3,7})\\d"](alpha, "hi-bounded")
    _sweep_high_bytes["(a{2,5}?)(?:b|$)"](alpha, "hi-lazy")
    _sweep_high_bytes["([^x]{2,4})[^x]y"](alpha, "hi-giveback")


# --- recursion depth --------------------------------------------------------


def _sbt_end[p: String](input: String, pos: Int = 0) raises -> Int:
    """End offset the backtracker reaches, or a raise when it gave up on
    budget/depth — i.e. when the caller would concede to the Pike VM. The
    test calls this rather than `search` precisely so the fallback is
    visible instead of being papered over."""
    comptime R = Regex[p]
    var slots = Array[Int, R._num_slots](fill=-1)
    var memo = List[UInt64]()
    return _sbt_run[
        pattern=R.pattern, state_idx=R._start, num_slots=R._num_slots
    ](input.as_bytes(), pos, slots, memo)


def test_wide_counted_repeat_stays_in_backtracker() raises:
    """`a{1,2000}` used to be 2000 nested `?` SPLITs: 2000 specialized
    walkers, 2000 stack frames, and ~12 minutes of compile time for this one
    pattern. As one counted loop it is a single frame and a single
    instantiation — this test is only affordable at all because of that."""
    comptime P = "(x)a{1,2000}b"
    assert_equal(_bounds_str[P](), "1:2000")
    var text = String("x") + String("a") * 2000 + "b"
    assert_equal(_sbt_end[P](text), 2002)
    # The no-match direction. This exit is POSSESSIVE ('b' is disjoint
    # from the body's 'a'), so the loop scans 2000 bytes and refutes all
    # 2000 counts with ONE exit call — the point being that neither
    # direction recurses per copy. `([a-z]{3,7})[a-z]x` in
    # test_bench_coverage covers the hand-back itself.
    var miss = String("x") + String("a") * 2000
    assert_equal(_sbt_end[P](miss), -1)


def test_counted_giveback_stops_when_the_budget_runs_out() raises:
    """Twenty `a{1,2}` chains in a row, greedy and lazy. Refuting the `c`
    after 30 `a`s explores ~2^20 combinations, so SBT_BUDGET runs out deep
    in the walk and every counted loop on the unwind must hand back at
    once instead of trying its remaining counts; nothing here is cyclic,
    so there is no memo retry and the verb goes to the Pike VM. The
    lookahead keeps match() on the backtracker."""
    comptime G = "(?=a)(?:a{1,2}){20}c"
    comptime L = "(?=a)(?:a{1,2}?){20}c"
    # The expansion is `a a? a a? ...`; a chain starts at each copy's
    # optional `a` and runs through the next copy's required one, so the
    # detector sees 19 fused `a{2,3}` chains (the path that skips an
    # optional `a` enters the next chain one state later).
    var want = String("2:3")
    for _ in range(18):
        want += " 2:3"
    assert_equal(_bounds_str[G](), want)
    assert_equal(_bounds_str[L](), want)
    assert_false(Regex[G]._strategy.use_dfa)
    assert_false(Regex[G]._sbt_general_loop)
    assert_false(Regex[L]._strategy.use_dfa)
    assert_false(Regex[L]._sbt_general_loop)
    var run = String("a") * 30
    var g = Regex[G]()
    assert_false(g.match(run + "b").matched)
    var gh = g.match(run + "c")
    assert_true(gh.matched)
    assert_equal(gh.end, 31)
    assert_equal(gh.end, g._pike_match(run + "c").end)
    var l = Regex[L]()
    assert_false(l.match(run + "b").matched)
    var lh = l.match(run + "c")
    assert_true(lh.matched)
    assert_equal(lh.end, 31)
    assert_equal(lh.end, l._pike_match(run + "c").end)


def test_lazy_count_does_not_scan_past_its_last_copy() raises:
    """The exit of this loop needs a `,` or the end of the input, so the
    loop skips to the next one, over digits in this text: an attempt may
    look at three bytes, not at all the digits behind it. 8 times the text
    takes 8 times as long, and 64 times when each attempt scans the rest."""
    comptime P = "(?<!x)\\d{1,3}?(?:,|$)"
    var re = Regex[P]()
    assert_false(Regex[P]._strategy.use_dfa)
    var best = [1 << 62, 1 << 62]
    var texts = [String("1234567890") * 500, String("1234567890") * 4000]
    for _ in range(5):
        for k in range(2):
            var t0 = perf_counter_ns()
            var m = re.search(texts[k])
            var t = Int(perf_counter_ns() - t0)
            best[k] = min(best[k], t)
            assert_equal(m.start, texts[k].byte_length() - 3)
    assert_true(
        best[1] < 24 * best[0],
        String("5 KB ", best[0], " ns, 40 KB ", best[1], " ns"),
    )
    # The end of the input counts as an exit, one past the last copy not.
    assert_equal(_sbt_end[P]("1234"), -1)
    assert_equal(_sbt_end[P]("123"), 3)
    assert_equal(_sbt_end[P]("123,"), 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
