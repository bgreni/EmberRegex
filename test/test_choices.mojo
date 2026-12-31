"""Tests for choices.mojo: what the backtracker is told the next byte
decides. All of it runs on NFAs built at run time; that the walks built on
it give the right matches is what every backtracker test, and the
differential oracles, are for.
"""

from emberregex import Regex
from emberregex.choices import (
    CH_AT_END,
    CH_COMMIT,
    CH_LOOP,
    CH_OWN_PINNED,
    CH_OWN_SEARCH,
    CH_PIN_LOOP,
    CH_SURE,
    LINE_NEEDS,
    MATCH_LEN_MAX,
    ends_with_input,
    line_needs,
    match_lengths,
    most_bytes,
    shortest_nonempty,
    sbt_choices,
    walk_is_free,
    CH_TRIES,
)
from emberregex.backtrack import (
    _SP_STRIDE,
    sbt_depth_plan,
    sbt_info_at,
    sbt_state_plan,
)
from emberregex.executor import heapbt_match
from emberregex.fallback import SbtFallback
from emberregex.nfa import (
    NFA,
    NFAStateKind,
    build_nfa,
    sbt_fallback,
    split_cycle_flags,
)
from emberregex.parser import parse
from std.collections import Array
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _nfa(pattern: String) raises -> NFA:
    return build_nfa(parse(pattern))


def _has(set: SIMD[DType.uint8, 32], b: UInt8) -> Bool:
    return (set[Int(b) >> 3] >> (b & 7)) & 1 != 0


def _main_states(nfa: NFA) -> List[Int]:
    """The states a walk of the whole pattern goes through, assertions and
    atomic bodies left out."""
    var seen = List[Bool](length=len(nfa.states), fill=False)
    var out = List[Int]()
    var stack: List[Int] = [nfa.start]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or seen[s]:
            continue
        seen[s] = True
        out.append(s)
        ref st = nfa.states[s]
        if st.kind == NFAStateKind.atomic:
            stack.append(nfa.states[st.sub_start].out1)
        else:
            stack.append(st.out1)
            stack.append(st.out2)
    return out^


def test_sets_admit_every_byte_a_match_goes_on_at() raises:
    # From every state, at every position of every text of up to three
    # bytes (two where all five kinds of byte are used): where the heap walk gets to a match, the state's set has the
    # byte there (or says that it needs none), and a "sure" state always
    # gets to one.
    comptime SLOTS = 8
    var texts: List[String] = [""]
    var from_ = 0
    for round in range(3):
        var upto = len(texts)
        for i in range(from_, upto):
            for c in ["a", "b", "1", "-", "\n"]:
                if round < 2 or c == "a" or c == "b":
                    texts.append(texts[i] + c)
        from_ = upto
    var found = 0
    for p in [
        "(a|1)*b",
        "(?:a-?b)+$",
        "(?m)^(?:a|b1)*$\\n?",
        "(a+)(?:-(1+))?",
        "(?:(?:ab?)*1)*-?",
        "a*?(?:b|$)",
        "\\b(?:a|-)+\\b(?!1)",
        "(?:a(?=b)|b(?!-)|1(?<=1))*",
        "(?=[ab])[a1]?(?:b|\\n)*",
        "(a)?(?:\\1|b)-?",
        "(?>a|ab)(?:b|1)?",
        "(?>a*?)(?:a|b)",
        "(?:a?b?){2}1??",
        "(?mR)a*$",
        "(?>|b)a?",
        "(a?)1(?:\\1)+b?",
        "(?>ab|a)+1",
        "(?:(?:(?=a)|(?=b))a-?)*1",
    ]:
        var nfa = _nfa(p)
        var ch = sbt_choices(nfa, split_cycle_flags(nfa))
        for s in _main_states(nfa):
            for text in texts:
                var t = text.as_bytes()
                for pos in range(len(t) + 1):
                    for e in range(-1, len(t) + 1):
                        if e >= 0 and pos > e:
                            continue
                        var slots = Array[Int, SLOTS](fill=-1)
                        var r = heapbt_match(nfa, t, s, pos, slots, e >= 0, e)
                        if e < 0 and ch.flags[s] & CH_SURE != 0:
                            assert_true(r >= 0, p)
                        if r < 0:
                            continue
                        found += 1
                        if pos == (e if e >= 0 else len(t)):
                            assert_true(ch.flags[s] & CH_AT_END != 0, p)
                        else:
                            assert_true(
                                _has(
                                    ch.search[s] if e < 0 else ch.pinned[s],
                                    t[pos],
                                ),
                                p,
                            )
    assert_true(found > 10000)


def test_which_loops_and_alternations_are_taken_apart() raises:
    # (pattern, loops walked as loops, alternations walked to where their
    # arms meet, SAVEs that write for good, does the walk still recurse)
    for c in [
        ("(?:([a-z])|(\\d)|;)+", 1, 2, 0, False),
        ("(?:([a-z])|(\\d)|;)+$", 1, 2, 4, False),
        ("((\\w+)(-(\\w+))*)@(\\w+)", 1, 0, 10, False),
        ("(?:,(\\d+))*", 1, 0, 0, False),
        ("(?:(?:a-)+b)*c", 2, 0, 0, False),
        ("(?:(?:a-)+)+c", 0, 0, 0, True),
        # The body, or the exit, leaves the byte open.
        ("(?:ab|a)*c", 0, 0, 0, True),
        ("(?:ab)*a", 0, 0, 0, True),
        ("(?:a*b?)*c", 0, 0, 0, True),
        ("(?:ab|a)*", 0, 0, 0, True),
        ("(?:ab|ac)c(d)", 0, 0, 0, False),
        ("(?:a|bc)(?:d)?(e)", 0, 2, 2, False),
        # Only what is behind an open decision has to put slots back.
        ("(a)(?:b|bc)(d)", 0, 0, 2, False),
        ("(a+)a(b)", 0, 0, 1, False),
        ("(?=(a))(b)", 0, 0, 0, False),
        ("(?:a-|b(?!\\d))*(?!\\w)", 1, 1, 0, False),
        # One loop's end is where the next one starts.
        ("(?:(?:(?:a-)+b)+c)+?d", 3, 0, 0, False),
        # The two ways never meet: a `$` ends one of them for good.
        ("(?m)^(?<=($|a){0,2}+)*", 0, 3, 0, False),
        # The first `?` is settled by its byte. Behind the second one the way
        # on can fail where there is no pin.
        ("\\s?ab\\s?\\b", 0, 1, 0, False),
        # Sixteen choices in one pass are too many to look at,
        (
            String("(?:", "(?:a-|b-|1-)" * 16, ")*x"),
            0,
            32,
            0,
            True,
        ),
        # and so many ways not to take a byte are never settled.
        (String("(?:", "(?:a|b?)(?:1|a?)(?:-|b?)" * 3, ")*"), 0, 0, 0, True),
        # A chain of ways longer than the rounds the sets settle in.
        (
            "(?:a-|b-|c-|d-|e-|f-|g-|h-|i-|j-|k-|l-|m-|n-|o-|p-|q)",
            0,
            16,
            0,
            False,
        ),
    ]:
        var nfa = _nfa(c[0])
        var cyc = split_cycle_flags(nfa)
        var ch = sbt_choices(nfa, cyc)
        var loops = 0
        var joins = 0
        var commits = 0
        for s in range(len(nfa.states)):
            loops += Int(ch.flags[s] & CH_LOOP != 0)
            # (With CH_TRIES both arms are tried.)
            joins += Int(ch.join[s] >= 0 and ch.flags[s] & CH_TRIES == 0)
            commits += Int(
                nfa.states[s].kind == NFAStateKind.save
                and ch.flags[s] & CH_COMMIT != 0
            )
        var what = String(c[0])
        assert_equal(loops, c[1], what)
        assert_equal(joins, c[2], what)
        assert_equal(commits, c[3], what)
        assert_equal(sbt_depth_plan(nfa, cyc).needs_guard, c[4], what)


def test_what_only_a_pinned_walk_can_do_as_a_loop() raises:
    # (pattern, loops with a pin only, does a pinned walk recurse, single-byte
    # loops that only a way back to their own body follows, with a pin and
    # without one)
    for c in [
        ("(?:(a)|b)+\\b", 1, False, 0, 0),
        ("(?:(a)|b)+?", 1, False, 0, 0),
        ("(?:(a)|bc)+(?:(a)|b(?!\\d))", 0, True, 0, 0),
        # (Lookarounds: their bodies are walked without the pin.)
        ("(?:(a)|b)+\\b(?!-)", 1, True, 0, 0),
        ("(?:(\\d+)|([a-z]+)|;)+", 0, False, 2, 2),
        ("(?:(\\d+)|([a-z]+)|;)+?", 1, False, 2, 2),
        ("(?:(\\d+)|;)+\\b", 1, False, 1, 0),
        # Another way takes a digit too.
        ("(?:(\\d+)|;)+1", 0, True, 0, 0),
        ("(?:(\\d+)|;\\d|x)+", 0, False, 1, 1),
        ("(?:(\\d+)|\\w;)+", 0, True, 0, 0),
        ("(?:(\\d+?)|;)+", 0, True, 0, 0),
    ]:
        var nfa = _nfa(c[0])
        var cyc = split_cycle_flags(nfa)
        var ch = sbt_choices(nfa, cyc)
        var loops = 0
        var pinned = 0
        var free = 0
        for i in range(len(nfa.states)):
            var f = ch.flags[i]
            loops += Int(f & CH_PIN_LOOP != 0)
            pinned += Int(f & CH_OWN_PINNED != 0)
            free += Int(f & CH_OWN_SEARCH != 0)
        var what = String(c[0])
        assert_equal(loops, c[1], what)
        assert_equal(sbt_depth_plan(nfa, cyc).pinned_guard, c[2], what)
        assert_equal(pinned, c[3], what)
        assert_equal(free, c[4], what)


def test_what_is_not_settled_is_not_used() raises:
    # Any byte may follow, and nothing is decided or written for good.
    var nfa = _nfa(String("(?:", "(?:a|b?)(?:1|a?)(?:-|b?)" * 3, ")*"))
    var ch = sbt_choices(nfa, split_cycle_flags(nfa))
    for s in range(len(nfa.states)):
        assert_equal(ch.flags[s], CH_AT_END)
        assert_equal(ch.join[s], -1)
        assert_true(_has(ch.search[s], 0) and _has(ch.pinned[s], 255))
    assert_true(not ch.one_way and not ch.one_loop)


def _nfa_with_flags(pattern: String) raises -> NFA:
    var ast = parse(pattern)
    var flags = ast.flags
    return build_nfa(ast^, flags)


def test_how_long_a_match_can_be() raises:
    # (pattern, the fewest bytes, the most or -1, does it end where the
    # input does, ways to go that stay open: 0, 1 for one counted loop, 2;
    # 5 for none, but as many arms)
    for c in [
        ("abc", 3, 3, False, 0),
        ("^\\d{3}-\\d{4}$", 8, 8, True, 0),
        ("a?b{2,4}(?:c|de)", 3, 7, False, 0),
        ("a+b", 2, -1, False, 0),
        ("a*$", 0, -1, True, 0),
        ("(?:ab$|cd)$", 2, 2, True, 0),
        ("ab$|cd", 2, 2, False, 0),
        ("(?m)ab$", 2, 2, False, 0),
        ("(?:|a|bcd)", 0, 3, False, 0),
        ("(?=abc)a", 1, 1, False, 2),
        ("(a|bc)\\1", 1, -1, False, 2),
        ("(.)(?:-(\\1))?", 1, -1, False, 2),
        ("\\d{1,3}\\d{3}", 4, 6, False, 1),
        ("\\d{1,3}\\d{3}[a-z]{2,4}[a-f]", 7, 11, False, 2),
        ("(?:a{1}|b|c|d)x", 2, 2, False, 0),
        ("(?:a{1}|b|c|d|e)x", 2, 2, False, 5),
        ("a*a", 1, -1, False, 2),
        ("(?:a{1}|b|c|d|e)\\d{1,3}5", 3, 5, False, 2),
        ("x{70}", MATCH_LEN_MAX, 70, False, 0),
        ("x{70,}", MATCH_LEN_MAX, -1, False, 0),
    ]:
        var nfa = _nfa_with_flags(c[0])
        var cyc = split_cycle_flags(nfa)
        var got = match_lengths(nfa, cyc)
        var what = String(c[0])
        assert_equal(got[0], c[1], what)
        assert_equal(got[1], c[2], what)
        assert_equal(ends_with_input(nfa), c[3], what)
        var ch = sbt_choices(nfa, cyc)
        assert_equal(ch.one_way, c[4] == 0, what)
        assert_equal(ch.single, c[4] == 0 or c[4] == 5, what)
        assert_equal(ch.one_loop, c[4] == 1, what)


def test_most_bytes_before_one() raises:
    for c in [
        ("(\\d\\d):(\\d\\d):", 2),
        ("(?:ab|c):d*", 2),
        ("(?:[:x]y)?:", 2),
        ("a*:", -1),
        ("a:b*", 1),
        (":a", 0),
    ]:
        var nfa = _nfa(c[0])
        var cyc = split_cycle_flags(nfa)
        assert_equal(most_bytes(nfa, cyc, ord(":")), c[1], c[0])


def test_only_empty() raises:
    for c in [
        ("(?:A+){20}|", 20),
        ("|abc", 3),
        ("(?:ab|cde)*", 2),
        ("(?:a{9})?b*", 1),
        # Never empty, never anything else, or empty in some places only.
        ("abc", 0),
        ("(?:)", 0),
        ("\\b(?:abc)?", 0),
        ("(?:abc|$)", 0),
    ]:
        assert_equal(shortest_nonempty(_nfa_with_flags(c[0])), c[1], c[0])
    comptime R = Regex["(?:A+){20}|"]
    assert_equal(R._only_empty, 20)
    var re = R()
    for n in range(45):
        var text = "A" * n
        # One match of 20 or more, and the empty ones but right behind it.
        assert_equal(re.count(text), 1 if n >= 20 else n + 1)
        assert_equal(re.search(text).end, n if n >= 20 else 0)
        assert_equal(re.search("b" + text, 1).end, n + 1 if n >= 20 else 1)


def test_line_needs() raises:
    # What the lookaheads at the front ask for behind a loop on the line:
    # not a common byte, a negated one, one that is not at the front, one
    # whose loop or byte can be a newline, or one without a loop.
    for c in [
        ("(?m)^(?=.*[A-Z])(?=.*\\d).{8,}$", "M7"),
        ("(?m)^(?=.*?#)(?!.*7)(\\w+)(?=.*M)", "#"),
        ("(?m)^(?=.*\\w)(?=[^\\n]*=)(?=a*7)(?=.*M)x", "=7M"),
        ("(?m)^(?=.*M)(?=.*7)(?=.*#)(?=.*=)x", "M7#"),
        ("(?m)^(?=[^M]*M)(?=.*[^\\w])(?=7)(?=.+M)x", ""),
        ("(?m)^(?=(.*)M)x", ""),
    ]:
        var got = line_needs(_nfa_with_flags(c[0]))
        var want = c[1].as_bytes()
        for i in range(LINE_NEEDS):
            for b in "M7#= a\n".as_bytes():
                assert_equal(
                    _has(got[i], b), i < len(want) and want[i] == b, c[0]
                )


def test_which_walks_need_no_budget() raises:
    # (pattern, a search's attempt, a walk pinned to an end, the slots that
    # every match writes once)
    for c in [
        ("(0?[1-9]|1[0-2]):(\\d\\d) ?([ap]m)", True, True, 0b111111),
        ("<(.+?)>", True, True, 0b11),
        ("(\\w+)=(\\S+)", True, True, 0b1111),
        # One pass, whatever its loops do.
        ("(\\w+)(?:-(\\w+))*", True, True, 0b11),
        ("(?:([a-z])|(\\d))+", True, True, 0),
        # Every byte of one loop times every byte of the next.
        (".*a.*b", False, False, 0),
        ("(.*),(.*)", False, False, 0b1111),
        # As far as a search goes the last loop has nothing to give back.
        ("[a-z]+\\.?[a-z]*", True, False, 0),
        # What a pin makes of it.
        ("(\\d+)\\w*", True, False, 0b11),
        # It calls itself, at once or behind a part that does not.
        ("(?:ab|a)*c", False, False, 0),
        ("(\\d+)(?:-(?:a|ab)+)?", False, False, 0b11),
        ("(\\d*)\\d(?:-(?:a|ab)+)?", False, False, 0b11),
        # A loop that does not, in front of a choice.
        ("(\\d)(?:,\\d)*(?:ab|a)", True, True, 0b11),
        # Too many ways; the slots of one arm.
        ("(?:a?b?c?d?){6}x", False, False, 0),
        ("(a)|(b)c", True, True, 0),
        ("(?:(a)|b)(?:c|cd)e(f)", True, True, 0b1100),
        # A copy per count writes it more than once.
        ("(a){2}(b)", True, True, 0b1100),
        # Somebody reads them, or puts them back in one go.
        ("(a)(?=b)", True, True, 0),
        ("(a)\\1", False, False, 0),
        ("(?>(a)b*)", False, False, 0),
    ]:
        var nfa = _nfa(c[0])
        var cyclic = split_cycle_flags(nfa)
        var ch = sbt_choices(nfa, cyclic)
        var needs = sbt_depth_plan(nfa, cyclic).needs_guard
        var plan = sbt_state_plan(nfa, cyclic, needs)
        var fresh = 0
        for s in range(len(nfa.states)):
            var info = sbt_info_at(
                plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE)
            )
            if info.fresh:
                fresh |= 1 << info.save_slot
        assert_equal(fresh, c[3], c[0])
        if sbt_fallback(nfa) != SbtFallback.pike:
            # (Its walk is not to be asked about.)
            assert_false(c[1] or c[2], c[0])
            continue
        assert_equal(walk_is_free(nfa, cyclic, ch, pin=False), c[1], c[0])
        assert_equal(walk_is_free(nfa, cyclic, ch, pin=True), c[2], c[0])


def test_a_straight_chain_asks_once() raises:
    # (pattern, the bytes each state that takes one asks for)
    for c in [
        ("ab(c)d", "4000"),
        ("^ab(c)d", "4000"),
        ("(\\d\\d):(\\d\\d)", "50000"),
        # Every arm, and what is behind the place where they meet.
        ("a(?:bc|de)fg", "1202020"),
        # A loop's body is come to from two places.
        ("a(?:bc)+d", "1201"),
        ("ab+c", "111"),
        ("abc*", "201"),
        # Nothing steps over an assertion, or into one.
        ("ab\\bcd(?=ef)g", "2020201"),
        ("(?<=ab)cd", "2020"),
        # The copies of a counted loop are nobody's.
        ("ab[xy]{2,5}cd", "201111120"),
        # Nor is a long run stepped into: the walk goes on behind it.
        ("abcdefghijklmnopqrst(u)vw", "111111500000000000000300"),
    ]:
        var nfa = _nfa(c[0])
        var cyclic = split_cycle_flags(nfa)
        var needs = sbt_depth_plan(nfa, cyclic).needs_guard
        var plan = sbt_state_plan(nfa, cyclic, needs)
        var rooms = String()
        for s in range(len(nfa.states)):
            var info = sbt_info_at(
                plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE)
            )
            if info.kind.is_consuming():
                rooms += String(info.asks(pinned=True))
            # What a whole chain is charged is one step for every state.
            if not (info.kind.is_consuming() and info.room > 1):
                continue
            # A search asks behind the first byte, unless it has one attempt.
            var late = not c[0].startswith("^")
            assert_equal(info.asks(pinned=False), 1 if late else info.room)
            var steps = info.due
            var states = 1
            var x = info.out1
            var left = info.room - 1
            while left > 0:
                var at = sbt_info_at(
                    plan.unsafe_ptr().unsafe_offset(x * _SP_STRIDE)
                )
                steps += at.due
                states += 1
                if at.kind.is_consuming():
                    assert_equal(at.asks(pinned=False), left if late else 0)
                    late = False
                    left -= 1
                x = at.out1
            assert_equal(steps, states, c[0])
        assert_equal(rooms, c[1], c[0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
