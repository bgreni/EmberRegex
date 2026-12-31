"""Runtime NFA construction tests (nfa.mojo).

`parse(pattern)` + `build_nfa(ast, flags)` run NATIVELY here — the same
code the `Regex[...]` field block runs in the comptime interpreter — so
these tests pin the EXACT Thompson lowering of each AST shape (state
kinds, out1/out2 wiring, SPLIT greediness, SAVE slots, capability flags)
and the analyses over it (`split_cycle_flags`,
`_nfa_has_backref`, `_detect_start_anchor`) without adding a single
comptime `Regex[...]` instantiation to the suite.

State numbers are the builder's own (bottom-up, children before the
node's SPLIT/SAVE states), so an assertion on `states[i]` pins the
numbering every downstream table keys off, not just the language.
"""

from emberregex import raw
from emberregex.ast import AST, ASTNode, AnchorKind, _anchor_of_code
from emberregex.choices import CH_TRIES, sbt_choices
from emberregex.backtrack import (
    SBT_LAST_BYTES_MAX_STATES,
    SBT_LANES_MAX_SETS,
    SBT_RUN_LANES,
    SBT_RUN_LITERAL,
    SBT_RUN_MIN,
    SBT_RUN_MIN_SETS,
    SBT_RUN_SETS,
    SBT_RUN_UNIFORM,
    _SP_STRIDE,
    _exit_is_eol_then_match,
    _sbt_chain_meets,
    _sbt_counted_shape,
    _sbt_is_simple_body,
    _sbt_required_run,
    sbt_atomic_saves,
    sbt_depth_plan,
    sbt_info_at,
    sbt_last_bytes,
    sbt_saves_once,
    sbt_state_plan,
)
from emberregex.executor import (
    PikeVM,
    _VMBuffers,
    _bt_check_anchor,
    _nfa_anchor_holds,
)
from emberregex.fallback import SbtFallback
from emberregex.nfa import (
    NFA,
    NFAState,
    NFAStateKind,
    _kind_of_code,
    _nfa_has_backref,
    _utf8_trie_fragment,
    build_nfa,
    nfa_pack,
    nfa_unpack,
    sbt_fallback,
    split_cycle_flags,
)
from emberregex.optimize import (
    LiteralAlt,
    PROBE_RANKS,
    TEDDY_MAX_LITERALS,
    _state_bytes,
    extract_alt_prefix,
    extract_first_byte_bitmap,
    extract_inner_literal,
    extract_required_byte,
    extract_required_literals,
    extract_required_next,
    leading_repeat,
    literal_alt_pack,
    literal_alt_unpack_from,
    first_byte_bitmap_of,
    loop_body_bitmap,
)
from emberregex.parser import Parser, parse
from emberregex.set_nfa import build_union_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.utf8 import utf8_seq_table
from std.testing import (
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
    TestSuite,
)


def _nfa(pattern: String) raises -> NFA:
    var ast = parse(pattern)
    var flags = ast.flags
    return build_nfa(ast^, flags)


def _assert_state(
    nfa: NFA, idx: Int, kind: NFAStateKind, out1: Int, out2: Int
) raises:
    assert_equal(nfa.states[idx].kind, kind)
    assert_equal(nfa.states[idx].out1, out1)
    assert_equal(nfa.states[idx].out2, out2)


def _ranges(nfa: NFA, cs_idx: Int) -> String:
    """`[lo-hi]` per range, in pool order — the order IS the assertion
    for the fold/negate/bucket tests."""
    var out = String("")
    for r in nfa.charsets[cs_idx].ranges:
        out += "[" + String(r.lo) + "-" + String(r.hi) + "]"
    return out^


def _lookbehind_len(nfa: NFA) raises -> Int:
    """Width of the single LOOKBEHIND state."""
    var found = -1
    var count = 0
    for i in range(len(nfa.states)):
        if nfa.states[i].kind == NFAStateKind.lookbehind:
            found = nfa.states[i].lookbehind_len
            count += 1
    assert_equal(count, 1)
    return found


# --- Root shapes -------------------------------------------------------------


def test_empty_ast_is_lone_match_state() raises:
    # root == -1 (a bare `AST()`) lowers to one MATCH state. The parser
    # never produces it: "" is an EMPTY CONCAT, which lowers to a no-op
    # SPLIT (out2 == -1) in front of MATCH.
    var nfa = build_nfa(AST())
    assert_equal(len(nfa.states), 1)
    assert_equal(nfa.states[0].kind, NFAStateKind.match)
    assert_equal(nfa.start, 0)
    assert_equal(nfa.start_anchor, AnchorKind.none)

    var parsed = _nfa("")
    assert_equal(len(parsed.states), 2)
    _assert_state(parsed, 0, NFAStateKind.split, 1, -1)
    assert_equal(parsed.states[1].kind, NFAStateKind.match)
    assert_equal(parsed.start, 0)


def test_noncapturing_group_node_is_transparent() raises:
    # The parser splices `(?:...)` straight into its parent (no GROUP
    # node), so a GROUP with group_index -1 exists only in a hand-built
    # AST; the builder returns the body fragment untouched, no SAVEs.
    var ast = AST()
    var lit = ast.add_literal(97)
    ast.root = ast.add_node(ASTNode.group(lit, -1))
    var nfa = build_nfa(ast^)
    assert_equal(len(nfa.states), 2)
    assert_equal(nfa.start, 0)
    _assert_state(nfa, 0, NFAStateKind.char, 1, -1)
    assert_equal(nfa.states[1].kind, NFAStateKind.match)
    assert_equal(nfa.group_count, 0)


def test_multiway_alternation_is_right_to_left_split_chain() raises:
    # `a|b|c`, which is one class unless an arm has a count, is ONE 3-child
    # ALTERNATION node; the builder emits the last arm first, then
    # SPLIT(b, c), then SPLIT(a, SPLIT(b, c)) — so `c` is state 0 and the
    # entry SPLIT is the last state before MATCH.
    assert_equal(len(_nfa("a|[b-d]|_").states), 2)
    assert_equal(len(_nfa("a|[^b]").states), 4)
    assert_equal(len(_nfa("a|é").states), 5)
    var nfa = _nfa("a{1}|b|c")
    assert_equal(len(nfa.states), 6)
    assert_equal(nfa.start, 4)
    _assert_state(nfa, 0, NFAStateKind.char, 5, -1)
    assert_equal(nfa.states[0].char_value, 99)
    _assert_state(nfa, 1, NFAStateKind.char, 5, -1)
    assert_equal(nfa.states[1].char_value, 98)
    _assert_state(nfa, 2, NFAStateKind.split, 1, 0)
    _assert_state(nfa, 3, NFAStateKind.char, 5, -1)
    assert_equal(nfa.states[3].char_value, 97)
    _assert_state(nfa, 4, NFAStateKind.split, 3, 2)
    assert_equal(nfa.states[5].kind, NFAStateKind.match)
    assert_true(nfa.states[4].greedy)
    assert_true(nfa.can_use_dfa)
    assert_false(nfa.has_lazy)
    assert_false(_nfa_has_backref(nfa))
    # An alternation is a branch, not a loop.
    var cyc = split_cycle_flags(nfa)
    for i in range(6):
        assert_false(cyc[i])


# --- Leading anchors ---------------------------------------------------------


def test_leading_anchor_detection() raises:
    # `^abc`: the ANCHOR is the start state; the engine may enter at its
    # out1 once it has checked BOL itself.
    var bol = _nfa("^abc")
    assert_equal(bol.start, 0)
    assert_equal(bol.states[0].kind, NFAStateKind.anchor)
    assert_equal(bol.states[0].anchor_type, AnchorKind.bol)
    assert_equal(bol.start_anchor, AnchorKind.bol)
    assert_equal(bol.start_after_leading_anchor, 1)

    # `^a|b`: the anchor sits behind a real alternation SPLIT, so it does
    # not dominate every match path and must NOT be recorded.
    var alt = _nfa("^a|b")
    assert_equal(alt.states[alt.start].kind, NFAStateKind.split)
    assert_equal(alt.states[alt.start].out2, 2)
    assert_equal(alt.start_anchor, AnchorKind.none)
    assert_equal(alt.start_after_leading_anchor, -1)

    # `(?m)^a`: the empty inline-flag group is a no-op SPLIT (out2 == -1)
    # the walk steps over; MULTILINE is baked into the anchor kind.
    var ml = _nfa("(?m)^a")
    _assert_state(ml, 0, NFAStateKind.split, 1, -1)
    assert_equal(ml.states[1].anchor_type, AnchorKind.bol_multiline)
    assert_equal(ml.start_anchor, AnchorKind.bol_multiline)
    assert_equal(ml.start_after_leading_anchor, 2)
    # A trailing anchor is promoted the same way but is not a leading one.
    var eol = _nfa("(?m)a$")
    assert_equal(eol.states[2].kind, NFAStateKind.anchor)
    assert_equal(eol.states[2].anchor_type, AnchorKind.eol_multiline)
    assert_equal(eol.start_anchor, AnchorKind.none)

    # `\bx\B`: word boundaries are leading anchors too, flag the NFA, and
    # do not clear can_use_dfa for a single pattern.
    var wb = _nfa("\\bx\\B")
    assert_equal(wb.start_anchor, AnchorKind.word_boundary)
    assert_equal(wb.start_after_leading_anchor, 1)
    assert_equal(wb.states[2].anchor_type, AnchorKind.not_word_boundary)
    assert_true(wb.has_word_boundary)
    assert_true(wb.can_use_dfa)
    assert_false(bol.has_word_boundary)


def test_crlf_mode_lowering() raises:
    # `(?mR)`: `^` and `$` are kinds of their own, which no table models:
    # `can_use_dfa` is off.
    var line = _nfa("(?mR)^(a)$")
    assert_equal(line.start_anchor, AnchorKind.bol_crlf)
    assert_equal(line.states[len(line.states) - 2].anchor_type, .eol_crlf)
    assert_false(line.can_use_dfa)
    # Without `(?m)` they are the ends of the input as always, and so are
    # `\A` and `\z` with it; a scope can switch either flag.
    for p in ["(?R)^a$", "(?mR)\\Aa\\z", "(?mR)(?-m:^a$)", "(?R)a|^b$"]:
        var nfa = _nfa(p)
        assert_true(nfa.can_use_dfa, p)
        for i in range(len(nfa.states)):
            var at = nfa.states[i].anchor_type
            assert_true(at != .bol_crlf and at != .eol_crlf, p)
    assert_false(_nfa("(?m)a(?R:$)").can_use_dfa)
    assert_true(_nfa("(?mR)a(?-R:$)").can_use_dfa)

    # `.` is a class without the two bytes, so it stays on every lane.
    def dot(p: String, takes_lf: Bool, takes_cr: Bool) raises:
        var nfa = _nfa(p)
        assert_true(nfa.can_use_dfa, p)
        var hit = SIMD[DType.uint8, 32](0)
        for i in range(len(nfa.states)):
            hit |= _state_bytes(nfa, i)
        assert_equal((hit[1] >> 2) & 1 == 1, takes_lf, p)
        assert_equal((hit[1] >> 5) & 1 == 1, takes_cr, p)
        assert_equal(hit[1] & 0x18, 0x18, p)

    dot("(?R).", False, False)
    dot("(?Ru).", False, False)
    dot("(?R)\\N", False, False)
    dot("(?Rs)\\N", False, False)
    dot("(?Rs).", True, True)
    dot("(?R)(?-R:.)", False, True)
    dot("(*ANYCRLF)(*LF).", False, True)


def test_flags_behind_content_hold_to_the_end_of_the_group() raises:
    # `a(?i)b` is `a(?i:b)`, the later alternatives of the group included
    # (Rust, PCRE, Perl): the same NFA, so no engine knows the difference.
    for pair in [
        ("a(?i)b", "a(?i:b)"),
        ("a(?i)b|c", "a(?i:b)|(?i:c)"),
        ("(a(?i)b|c)d|e", "(a(?i:b)|(?i:c))d|e"),
        ("(?:(?i)a)b", "(?i:a)b"),
        ("|(?i)a", "|(?i:a)"),
        ("a|(?i)|b", "a||(?i:b)"),
        ("a(?i)", "a"),
        # They add up, and a later one can take an earlier one back.
        ("a(?i)b(?s).|c(?-i).d", "a(?i:b)(?is:.)|(?is:c)(?s:.d)"),
        ("(?i)a(?-i)b", "(?i)a(?-i:b)"),
        ("(?s)a(?i-s).", "(?s)a(?i-s:.)"),
        ("a(?i)(?-i)b", "ab"),
        # Every reader of a flag.
        ("^a$(?m)^b$", "^a$(?m:^b$)"),
        ("x(?mR)$^.", "x(?mR:$^.)"),
        ("(a)\\1(?i)\\1", "(a)\\1(?i:\\1)"),
        ("(?=a(?i)b)c", "(?=a(?i:b))c"),
        ("(?<=(?i)a|b)c", "(?<=(?i:a)|(?i:b))c"),
        ("(?>a(?i)b|ab)c", "(?>a(?i:b)|(?i:ab))c"),
        ("(a)?(?(1)b(?i)c|d)e", "(a)?(?(1)b(?i:c)|(?i:d))e"),
        ("[a](?i)[b-c]\\w", "[a](?i:[b-c]\\w)"),
        ("x.(?u).\u00e9+", "x.(?u:.\u00e9+)"),
        ("(*UCP)(*UTF8)\\w(?a)\\w\\b", "(*UCP)(*UTF8)\\w(?a:\\w\\b)"),
        # These two are over once the pattern is read.
        ("a(?x) b # c\n c", "abc"),
        ("(?x)a (?-x) b", "(?x)a\\ b"),
        ("(a(?x) b ) c", "(ab) c"),
        ("a+(?U)a+b+?", "a+a+?b+"),
        ("(a(?U)b+)b+", "(ab+?)b+"),
        # A brace with nothing to repeat is text, as at the start.
        ("a(?i){2}", "a\\{2\\}"),
    ]:
        var got = _nfa(pair[0])
        _assert_same_nfa(got, _nfa(pair[1]), pair[0])


def test_ucp_word_boundary_lowering() raises:
    # Under UCP `\b` and `\B` are kinds of their own that no table models.
    # They share one word set in the charset pool: the one `\w` matches.
    var nfa = _nfa("(*UCP)(*UTF8)\\bx\\B")
    ref left = nfa.states[nfa.start]
    assert_equal(left.anchor_type, AnchorKind.word_boundary_u)
    ref right = nfa.states[nfa.states[left.out1].out1]
    assert_equal(right.anchor_type, AnchorKind.not_word_boundary_u)
    assert_false(nfa.can_use_dfa)
    assert_equal(left.charset_index, right.charset_index)
    assert_equal(len(nfa.charsets), 1)
    var word = parse("(*UCP)(*UTF8)\\w")
    ref a = nfa.charsets[0].ranges
    ref b = word.charsets[word.nodes[word.root].charset_index].ranges
    assert_equal(len(a), len(b))
    for i in range(len(a)):
        assert_equal(a[i].lo, b[i].lo)
        assert_equal(a[i].hi, b[i].hi)
    # ASCII everywhere else: UTF-8 mode alone, `(?a:...)`, and a byte-mode
    # scope.
    for p in [
        "(?u)\\bx",
        "(*UCP)(*UTF8)(?a:\\bx)",
        "(*UCP)(*UTF8)(?a)\\bx",
        "(*UCP)(*UTF8)(?-u:\\bx)",
    ]:
        var ascii = _nfa(p)
        assert_true(ascii.has_word_boundary and ascii.can_use_dfa, p)


def test_word_edges_at_every_position() raises:
    # The word edges by their definition (Rust), in ASCII and under UCP:
    # "a" and "é" stand for the word characters, "é" for one only the UCP
    # kinds know, "-" and "日"'s first two bytes for the rest. Beside those
    # two bytes, which are no character, the half edges of UCP do not hold.
    var ascii: List[AnchorKind] = [
        .word_start,
        .word_end,
        .word_start_half,
        .word_end_half,
    ]
    for ucp in [False, True]:
        var prefix = String("(*UTF8)(*UCP)") if ucp else String("(?u)")
        var names: List[String] = ["\\<", "\\>", "\\b{start-half}"]
        names.append("\\b{end-half}")
        for e in range(4):
            var nfa = _nfa(prefix + names[e])
            var at = 0
            while nfa.states[at].kind != NFAStateKind.anchor:
                at += 1
            ref st = nfa.states[at]
            var kind = ascii[e].under_ucp() if ucp else ascii[e]
            assert_equal(st.anchor_type, kind)
            assert_equal(nfa.can_use_dfa, not ucp)
            assert_equal(nfa.has_word_boundary, not ucp)
            for l in range(5):
                for r in range(5):
                    var text = List[Byte]()
                    text.extend(_side(l))
                    var pos = len(text)
                    text.extend(_side(r))
                    # 0 nothing, 1 "a", 2 "é", 3 "-", 4 not a character
                    var left = l == 1 or (ucp and l == 2)
                    var right = r == 1 or (ucp and r == 2)
                    var want: Bool
                    if e == 0:
                        want = not left and right
                    elif e == 1:
                        want = left and not right
                    elif e == 2:
                        want = not left and not (ucp and l == 4)
                    else:
                        want = not right and not (ucp and r == 4)
                    assert_equal(
                        _nfa_anchor_holds(nfa, st, Span(text), len(text), pos),
                        want,
                        String(names[e], " ucp=", ucp, " ", l, " ", r),
                    )


def _side(which: Int) -> List[Byte]:
    if which == 0:
        return []
    elif which == 1:
        return [97]
    elif which == 2:
        return [0xC3, 0xA9]
    elif which == 3:
        return [45]
    return [0xE6, 0x97]


def test_crlf_line_anchors_at_every_position() raises:
    # Against the lines themselves, split at `\r\n`, `\n` and `\r`: `^`
    # holds where a line starts and `$` where one ends, nowhere else. (The
    # same answers as Rust's regex crate over all these strings.)
    var alphabet: List[Byte] = [97, 13, 10]
    var size = 1
    for n in range(7):
        for code in range(size):
            var s = List[Byte]()
            var c = code
            for _ in range(n):
                s.append(alphabet[c % 3])
                c //= 3
            var starts = List[Bool](fill=False, length=n + 1)
            var ends = List[Bool](fill=False, length=n + 1)
            starts[0] = True
            var i = 0
            while i < n:
                if s[i] == 97:
                    i += 1
                    continue
                ends[i] = True
                i += 2 if s[i] == 13 and i + 1 < n and s[i + 1] == 10 else 1
                starts[i] = True
            ends[n] = True
            for p in range(n + 1):
                assert_equal(
                    _bt_check_anchor(.bol_crlf, Span(s), n, p), starts[p]
                )
                assert_equal(
                    _bt_check_anchor(.eol_crlf, Span(s), n, p), ends[p]
                )
        size *= 3


# --- Quantifiers -------------------------------------------------------------


def test_lazy_star_and_question_prefer_skip_arm() raises:
    # Greedy: out1 = body (loop), out2 dangling (skip). Lazy swaps them so
    # the walkers' "try out1 first" rule prefers the skip.
    var star = _nfa("a*?")
    assert_equal(len(star.states), 3)
    assert_equal(star.start, 1)
    _assert_state(star, 0, NFAStateKind.char, 1, -1)
    _assert_state(star, 1, NFAStateKind.split, 2, 0)
    assert_false(star.states[1].greedy)
    assert_true(star.has_lazy)
    var cyc = split_cycle_flags(star)
    assert_true(cyc[0])
    assert_true(cyc[1])
    assert_false(cyc[2])

    # `{0,}` is routed to the star builder, not the counted one.
    var greedy = _nfa("a{0,}")
    assert_equal(len(greedy.states), 3)
    assert_equal(greedy.start, 1)
    _assert_state(greedy, 1, NFAStateKind.split, 0, 2)
    assert_true(greedy.states[1].greedy)
    assert_false(greedy.has_lazy)

    # `a??`: the body exits forward (no loop edge), the SPLIT prefers skip.
    var q = _nfa("a??")
    assert_equal(len(q.states), 3)
    assert_equal(q.start, 1)
    _assert_state(q, 0, NFAStateKind.char, 2, -1)
    _assert_state(q, 1, NFAStateKind.split, 2, 0)
    assert_false(q.states[1].greedy)
    assert_true(q.has_lazy)
    var qcyc = split_cycle_flags(q)
    assert_false(qcyc[0])
    assert_false(qcyc[1])


def test_plus_loops_body_back_to_split() raises:
    # `+` starts at the BODY and exits from the SPLIT behind it; a
    # two-state body makes the loop a 3-cycle through the SPLIT.
    var plus = _nfa("(?:ab)+")
    assert_equal(len(plus.states), 4)
    assert_equal(plus.start, 0)
    _assert_state(plus, 0, NFAStateKind.char, 1, -1)
    _assert_state(plus, 1, NFAStateKind.char, 2, -1)
    _assert_state(plus, 2, NFAStateKind.split, 0, 3)
    assert_true(plus.states[2].greedy)
    assert_equal(plus.states[3].kind, NFAStateKind.match)
    assert_false(plus.has_lazy)
    var cyc = split_cycle_flags(plus)
    assert_true(cyc[0])
    assert_true(cyc[1])
    assert_true(cyc[2])
    assert_false(cyc[3])

    # Lazy: the exit edge is out1, the loop edge out2.
    var lazy = _nfa("a+?")
    assert_equal(len(lazy.states), 3)
    assert_equal(lazy.start, 0)
    _assert_state(lazy, 0, NFAStateKind.char, 1, -1)
    _assert_state(lazy, 1, NFAStateKind.split, 2, 0)
    assert_false(lazy.states[1].greedy)
    assert_true(lazy.has_lazy)
    assert_true(split_cycle_flags(lazy)[1])


def test_counted_repetition_lowering() raises:
    # {0}: an epsilon (no-op SPLIT) straight to MATCH.
    var zero = _nfa("a{0}")
    assert_equal(len(zero.states), 2)
    assert_equal(zero.start, 0)
    _assert_state(zero, 0, NFAStateKind.split, 1, -1)
    assert_equal(zero.states[1].kind, NFAStateKind.match)

    # {2,}: two required copies chained, then a star loop on a third.
    var open_ = _nfa("a{2,}")
    assert_equal(len(open_.states), 5)
    assert_equal(open_.start, 0)
    _assert_state(open_, 0, NFAStateKind.char, 1, -1)
    _assert_state(open_, 1, NFAStateKind.char, 3, -1)
    _assert_state(open_, 2, NFAStateKind.char, 3, -1)
    _assert_state(open_, 3, NFAStateKind.split, 2, 4)
    assert_true(open_.states[3].greedy)
    assert_equal(open_.states[4].kind, NFAStateKind.match)
    var cyc = split_cycle_flags(open_)
    assert_false(cyc[0])
    assert_false(cyc[1])
    assert_true(cyc[2])
    assert_true(cyc[3])
    assert_false(cyc[4])

    # {1,3}: one required copy, then two optional copies in the nested
    # shape — each SPLIT's skip edge goes straight to the continuation
    # (MATCH), and each body leads into the next copy's SPLIT.
    var nest = _nfa("a{1,3}")
    assert_equal(len(nest.states), 6)
    assert_equal(nest.start, 0)
    _assert_state(nest, 0, NFAStateKind.char, 2, -1)
    _assert_state(nest, 2, NFAStateKind.split, 1, 5)
    _assert_state(nest, 1, NFAStateKind.char, 4, -1)
    _assert_state(nest, 4, NFAStateKind.split, 3, 5)
    _assert_state(nest, 3, NFAStateKind.char, 5, -1)
    assert_equal(nest.states[5].kind, NFAStateKind.match)
    var ncyc = split_cycle_flags(nest)
    assert_false(ncyc[2])
    assert_false(ncyc[4])

    # {0,2}: no required copy, so the first optional copy IS the start.
    var opt = _nfa("a{0,2}")
    assert_equal(len(opt.states), 5)
    assert_equal(opt.start, 1)
    _assert_state(opt, 1, NFAStateKind.split, 0, 4)
    _assert_state(opt, 0, NFAStateKind.char, 3, -1)
    _assert_state(opt, 3, NFAStateKind.split, 2, 4)
    _assert_state(opt, 2, NFAStateKind.char, 4, -1)
    assert_equal(opt.states[4].kind, NFAStateKind.match)

    # A copy's lookaround runs the copy's own sub-automaton: the same NFA
    # as the body written out.
    var look = String("(?:a(?=b)|b)")
    _assert_same_nfa(_nfa(look + "{4}"), _nfa(look * 4), look)


def _has_epsilon_cycle(nfa: NFA) -> Bool:
    """A cycle through non-consuming states only, reachable or not."""
    var n = len(nfa.states)
    var color = List[Int](fill=0, length=n)
    for root in range(n):
        if color[root] != 0:
            continue
        var stack = List[Int]()
        var edge = List[Int]()
        stack.append(root)
        edge.append(0)
        color[root] = 1
        while len(stack) > 0:
            var v = stack[len(stack) - 1]
            var k = edge[len(edge) - 1]
            if k > 1 or nfa.states[v].kind.is_consuming():
                color[v] = 2
                _ = stack.pop()
                _ = edge.pop()
                continue
            edge[len(edge) - 1] = k + 1
            var t = nfa.states[v].out1 if k == 0 else nfa.states[v].out2
            if t < 0 or nfa.states[v].kind == NFAStateKind.match:
                continue
            if color[t] == 1:
                return True
            if color[t] == 0:
                color[t] = 1
                stack.append(t)
                edge.append(0)
    return False


def test_nullable_loop_bodies_are_split_by_consumed() raises:
    # `(?:a?)*`: the body twice — [0, 2) is the has-consumed half, its
    # clone [2, 4) the nothing-consumed half and the entry. The clone's
    # `a` hands over to where the first copy's leads (back to the loop
    # SPLIT 4); the clone's skip edge is the loop's EXIT, not a way back.
    var star = _nfa("(?:a?)*")
    assert_equal(len(star.states), 6)
    assert_equal(star.start, 4)
    _assert_state(star, 4, NFAStateKind.split, 3, 5)
    _assert_state(star, 3, NFAStateKind.split, 2, 5)
    _assert_state(star, 2, NFAStateKind.char, 4, -1)
    _assert_state(star, 0, NFAStateKind.char, 4, -1)
    assert_equal(star.states[5].kind, NFAStateKind.match)
    assert_false(_has_epsilon_cycle(star))

    # Lazy: the loop SPLIT prefers the exit, the body is the same.
    var lazy = _nfa("(?:a?)*?")
    _assert_state(lazy, 4, NFAStateKind.split, 5, 3)
    assert_false(lazy.states[4].greedy)

    # `+`: a plain required copy [0, 2) in front of that star, whose
    # halves are [2, 4) and [4, 6).
    var plus = _nfa("(?:a?)+")
    assert_equal(len(plus.states), 8)
    assert_equal(plus.start, 1)
    _assert_state(plus, 1, NFAStateKind.split, 0, 6)
    _assert_state(plus, 0, NFAStateKind.char, 6, -1)
    _assert_state(plus, 6, NFAStateKind.split, 5, 7)
    _assert_state(plus, 5, NFAStateKind.split, 4, 7)
    _assert_state(plus, 4, NFAStateKind.char, 6, -1)
    assert_false(_has_epsilon_cycle(plus))

    # `{2,}`: the same star behind two plain copies.
    var open_ = _nfa("(?:a?){2,}")
    assert_equal(len(open_.states), 10)
    _assert_state(open_, 8, NFAStateKind.split, 7, 9)
    assert_false(_has_epsilon_cycle(open_))

    # `{0,2}`: the first optional copy is split (its empty way out, SPLIT
    # 3's skip, is the EXIT; only its `a` leads on to SPLIT 7); the last
    # copy [5, 7) has one way on anyway and stays single.
    var opt = _nfa("(?:a?){0,2}")
    assert_equal(len(opt.states), 9)
    assert_equal(opt.start, 4)
    _assert_state(opt, 4, NFAStateKind.split, 3, 8)
    _assert_state(opt, 3, NFAStateKind.split, 2, 8)
    _assert_state(opt, 2, NFAStateKind.char, 7, -1)
    _assert_state(opt, 7, NFAStateKind.split, 6, 8)
    _assert_state(opt, 6, NFAStateKind.split, 5, 8)
    _assert_state(opt, 5, NFAStateKind.char, 8, -1)

    # A body that cannot match empty is untouched (`a{0,2}` and `(?:ab)+`
    # above), and so is the lowering of a nullable `?`.
    assert_equal(len(_nfa("(?:a?)?").states), 4)

    # A lookaround in the body is zero-width, so the body is split like
    # any other: the clone [5, 10) is the entry, its lookahead leads to
    # the EXIT (nothing consumed) and its `b` back to the loop SPLIT 10.
    # The assertion's sub-automaton [5, 7) is not part of the iteration
    # and keeps its edges inside the clone. (Was one copy with the empty
    # cycle below: `((?<=a)|a)*` matched "aa" whole where Python stops
    # after the empty second iteration.)
    var look = _nfa("(?:(?=a)|b)*")
    assert_equal(len(look.states), 12)
    assert_equal(look.start, 10)
    _assert_state(look, 10, NFAStateKind.split, 9, 11)
    _assert_state(look, 9, NFAStateKind.split, 7, 8)
    _assert_state(look, 7, NFAStateKind.lookahead, 11, -1)
    assert_equal(look.states[7].sub_start, 5)
    _assert_state(look, 5, NFAStateKind.char, 6, -1)
    _assert_state(look, 8, NFAStateKind.char, 10, -1)
    assert_false(_has_epsilon_cycle(look))

    # A backreference in the body: its width is known at run time only, so
    # the clone's BACKREF 5 has a join (7) behind it that leads back to
    # the loop SPLIT 8 after a non-empty match and to the EXIT 9 after an
    # empty one. The has-consumed half's BACKREF 3 needs none.
    var ref_ = _nfa("(a)(?:\\1?)*")
    assert_equal(len(ref_.states), 10)
    _assert_state(ref_, 8, NFAStateKind.split, 6, 9)
    _assert_state(ref_, 6, NFAStateKind.split, 5, 9)
    _assert_state(ref_, 5, NFAStateKind.backref, 7, -1)
    assert_true(ref_.states[5].negated)
    _assert_state(ref_, 7, NFAStateKind.split, 8, 9)
    assert_true(ref_.states[7].negated)
    _assert_state(ref_, 3, NFAStateKind.backref, 8, -1)
    assert_false(ref_.states[3].negated)

    # Nested: cloning an inner loop never puts a second join in front of
    # the one its BACKREF has. Every join's own edges lead elsewhere.
    var nested = _nfa("(a?)(?:(?:(?:\\1)*)*)*")
    var joins = 0
    for i in range(len(nested.states)):
        ref st = nested.states[i]
        if st.kind == NFAStateKind.backref and st.negated:
            joins += 1
            assert_true(nested.states[st.out1].negated)
            ref join = nested.states[st.out1]
            assert_false(
                nested.states[join.out1].kind == NFAStateKind.split
                and nested.states[join.out1].negated
            )
            assert_false(
                nested.states[join.out2].kind == NFAStateKind.split
                and nested.states[join.out2].negated
            )
    assert_true(joins >= 3)

    # A reference to a group that cannot be empty is not nullable: the
    # plain one-SPLIT loop.
    assert_equal(len(_nfa("(a)\\1+").states), 6)


# --- Atomic groups -----------------------------------------------------------


def test_atomic_groups_that_decide_nothing_are_dropped() raises:
    # The next byte says which arm of every SPLIT in the body is live, so
    # there is nothing to come back for: exactly the plain pattern's NFA.
    var same: List[Tuple[String, String]] = [
        ("a++b", "a+b"),
        ("([^,]*+),", "([^,]*),"),
        ('"(?:\\\\.|[^"\\\\])*+"', '"(?:\\\\.|[^"\\\\])*"'),
        ("(?>ab|cd)e", "(?:ab|cd)e"),
        ("(\\()?+\\d(?(1)\\))", "(\\()?\\d(?(1)\\))"),
        ("a*+$x?b", "a*$x?b"),
        # One width, so one end, whatever the arms share.
        ("(?>ab|ac|[ab]d)e", "(?:ab|ac|[ab]d)e"),
        # A conditional inside the body is no choice, nor is an empty arm.
        ("(?>(x)?(?(1)ab|a))c", "(?:(x)?(?(1)ab|a))c"),
        ("(?>(?:)a*(?:))b", "(?:(?:)a*(?:))b"),
        # Zero-width conditions in front of an arm's first byte.
        ("(?>\\bab|\\Bc|^d)e", "(?:\\bab|\\Bc|^d)e"),
        ("(?>\\<ab|\\b{end-half}-|c)e", "(?:\\<ab|\\b{end-half}-|c)e"),
        ("(?m)\\r*+$", "(?m)\\r*$"),
    ]
    for pair in same:
        _assert_same_nfa(_nfa(pair[0]), _nfa(pair[1]), pair[0])
        assert_true(_nfa(pair[0]).can_use_dfa)
        assert_true(sbt_fallback(_nfa(pair[0])) == SbtFallback.pike, pair[0])
    # The same under UCP, whose word anchors keep it off the tables.
    var ucp = String("(*UTF8)(*UCP)")
    _assert_same_nfa(
        _nfa(ucp + "(?>\\<ab|\\b{end-half}-|c)e"),
        _nfa(ucp + "(?:\\<ab|\\b{end-half}-|c)e"),
        "word edges",
    )

    var kept: List[String] = [
        "a++ab",  # the exit can start with an `a` too
        "(?>|a)b",  # the preferred arm is empty
        "(?>a*?)b",
        "(?>a|ab)c",
        "a++",  # MATCH: a set asks for every end
        "a++(?=b)",
        "(a)b*+\\1",
        "(?>(?u:.)|.)x",  # one or two bytes: not a fixed width
        # Both arms are live at the end of input, and capture differently.
        "(?>(?:$|b)|(?:$()|c))\\1",
        "(?>(?:$|b)|(?:(?m:$)()|c))\\1",
        "(?>\\bab|\\Ba)c",  # `a` starts both arms
        "(?mR)\\r*+$",  # `$` holds in front of the next `\r` as well
    ]
    for p in kept:
        var nfa = _nfa(p)
        assert_false(nfa.can_use_dfa, p)
        assert_true(sbt_fallback(nfa) != SbtFallback.pike, p)
    # Kept for the same reason, and a condition cannot ask about it.
    with assert_raises(contains="captured inside a lookaround"):
        _ = _nfa("(?>(?:$|b)|(?:$()|c))(?(1)|x)")
    # An anchor at the head of the body does not lead the pattern: a
    # search that jumped past it would start inside the body.
    assert_true(_nfa("(?>^a|^ab)c").start_anchor == AnchorKind.none)


def test_self_references_do_not_multiply() raises:
    # "Can this body be empty" and "how wide is it" follow a reference into
    # its group. In a group that names itself that visited the body once per
    # path of references: 12^8 times here, a build that never ended.
    var refs = String("\\1") * 12
    _ = _nfa("(?:(a|" + refs + "))+")
    with assert_raises(contains="Lookbehind requires"):
        _ = _nfa("(a|" + refs + ")(?<=\\1)b")


def test_atomic_group_states() raises:
    var nfa = _nfa("(?>a|ab)c")
    assert_equal(len(nfa.states), 8)
    assert_equal(nfa.start, 5)
    _assert_state(nfa, 5, NFAStateKind.atomic, 3, -1)
    assert_equal(nfa.states[5].sub_start, 4)
    _assert_state(nfa, 4, NFAStateKind.cut, 6, -1)
    assert_false(nfa.states[4].negated)

    # In a loop the group's width decides whether the iteration was empty,
    # so the nothing-consumed copy has a join behind its CUT - one, also
    # where an outer loop copied an inner one.
    for p in ["(?:(?>a*))*", "(?:(?:(?>(a*)))*)*", "(?:(?:(?>a*))*(?:b)?)*c"]:
        var loop = _nfa(String(p))
        var joins = 0
        for i in range(len(loop.states)):
            ref st = loop.states[i]
            if st.kind == NFAStateKind.cut and st.negated:
                joins += 1
                ref join = loop.states[st.out1]
                assert_true(join.negated, String(p))
                for t in [join.out1, join.out2]:
                    assert_false(
                        loop.states[t].kind == NFAStateKind.split
                        and loop.states[t].negated,
                        String(p),
                    )
        assert_true(joins > 0, String(p))


def test_atomic_body_that_writes_a_slot() raises:
    # Its captures are written as the walk goes, not on the way out. What
    # stands behind the CUT is not the body; what a lookaround inside it
    # captures is.
    for c in [
        ("(?>(a)|ab)c", True),
        ("(?>a|ab)(c)", False),
        ("(x)(?>a|ab)", False),
        ("(?>a|a(?=(b))b)c", True),
    ]:
        var nfa = _nfa(c[0])
        var plan = sbt_state_plan(nfa, split_cycle_flags(nfa), True)
        var seen = 0
        for s in range(len(nfa.states)):
            if nfa.states[s].kind != NFAStateKind.atomic:
                continue
            seen += 1
            assert_equal(sbt_atomic_saves(nfa, s), c[1], c[0])
            var at = plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE)
            assert_equal(sbt_info_at(at).body_saves, c[1], c[0])
        assert_equal(seen, 1, c[0])


# --- Conditionals ------------------------------------------------------------


def test_conditionals_are_compiled_away() raises:
    # `(?(N)yes|no)` is lowered to the product of the states with "group N
    # captured": no conditional SPLIT is left, and only the states between
    # the group and the last condition on it exist twice.
    var nfa = _nfa("(a)?x(?(1)b|c)yz")
    for i in range(len(nfa.states)):
        ref st = nfa.states[i]
        assert_false(st.kind == NFAStateKind.split and st.backref_group >= 0)
    var counts = List[Int](length=128, fill=0)
    var accepts = 0
    for i in range(len(nfa.states)):
        if nfa.states[i].kind == NFAStateKind.char:
            counts[Int(nfa.states[i].char_value)] += 1
        if nfa.states[i].kind == NFAStateKind.match:
            accepts += 1
    assert_equal(counts[ord("x")], 2)
    assert_equal(counts[ord("b")], 1)
    assert_equal(counts[ord("c")], 1)
    assert_equal(counts[ord("y")], 1)
    assert_equal(accepts, 1)
    assert_true(nfa.can_use_dfa)
    # A condition on a group nothing before it opens is "no": the plain
    # pattern, with the group behind it.
    assert_equal(len(_nfa("(?(1)b|c)(a)").states), 5)

    # `(?(1))` is an assertion, from fancy-regex 0.22 (Python: (0, 1) on "b").
    var bare = _nfa("(a)?(?(1))b")
    var bufs = _VMBuffers(len(bare.states), 2)
    var vm = PikeVM[2](bare^)
    assert_false(vm.search_with_bufs("b", bufs).matched)
    assert_equal(vm.search_with_bufs("ab", bufs).end, 2)

    # A hand-built AST can ask about a group the NFA does not have. Left
    # alone, the condition would be a choice between the arms.
    var ast = AST()
    var a = ast.add_literal(97)
    var b = ast.add_literal(98)
    ast.root = ast.add_node(ASTNode.conditional(1, a, b))
    with assert_raises(contains="a group this NFA does not have"):
        _ = build_nfa(ast^)

    with assert_raises(contains="captured inside a lookaround"):
        _ = _nfa("(?=(a)?)(?(1)a|b)")
    with assert_raises(contains="captured inside a lookaround"):
        _ = _nfa("(?=(?=(b)))b(?(1)a|)")  # one lookaround further in
    _ = _nfa("(?=(?!(b)a))b(?(1)a|)")
    # A negative assertion never keeps a capture.
    _ = _nfa("(?!(a)b)a(?(1)x|y)")
    with assert_raises(contains="more than 8 different groups"):
        _ = _nfa(
            "(a)?(b)?(c)?(d)?(e)?(f)?(g)?(h)?(i)?(?(1)a)(?(2)a)(?(3)a)"
            "(?(4)a)(?(5)a)(?(6)a)(?(7)a)(?(8)a)(?(9)a)"
        )


# --- IGNORECASE --------------------------------------------------------------


def test_ignorecase_folds_charsets_at_use_site() raises:
    # A class folds into a NEW pool entry; the parser's original stays
    # intact (scoped `(?-i:...)` may still need it unfolded).
    var lower = _nfa("(?i)[a-z]")
    assert_equal(len(lower.charsets), 2)
    assert_equal(_ranges(lower, 0), "[97-122]")
    assert_equal(_ranges(lower, 1), "[97-122][65-90]")
    assert_equal(lower.states[1].kind, NFAStateKind.charset)
    assert_equal(lower.states[1].charset_index, 1)

    var upper = _nfa("(?i)[A-Z]")
    assert_equal(_ranges(upper, 1), "[65-90][97-122]")

    # A literal with two cases becomes a two-member CHARSET.
    var lit = _nfa("(?i)a")
    assert_equal(len(lit.charsets), 1)
    assert_equal(_ranges(lit, 0), "[97-97][65-65]")
    assert_equal(lit.states[1].kind, NFAStateKind.charset)

    # Scoped flags fold only their subtree: `b` stays a CHAR.
    var scoped = _nfa("(?i:a)b")
    assert_equal(len(scoped.states), 3)
    assert_equal(scoped.start, 0)
    assert_equal(scoped.states[0].kind, NFAStateKind.charset)
    assert_equal(_ranges(scoped, 0), "[97-97][65-65]")
    _assert_state(scoped, 1, NFAStateKind.char, 2, -1)
    assert_equal(scoped.states[1].char_value, 98)


# --- UTF-8 mode --------------------------------------------------------------


def test_unicode_literals_lower_to_utf8_byte_chains() raises:
    # U+0100 = C4 80: two single-byte CHARSETs in sequence, emitted
    # continuation first (the automaton is built targets-before-sources).
    var cp = _nfa("(?u)\\x{100}")
    assert_true(cp.is_unicode)
    assert_equal(len(cp.states), 4)
    assert_equal(len(cp.charsets), 2)
    _assert_state(cp, 0, NFAStateKind.split, 2, -1)
    _assert_state(cp, 2, NFAStateKind.charset, 1, -1)
    assert_equal(cp.states[2].charset_index, 1)
    _assert_state(cp, 1, NFAStateKind.charset, 3, -1)
    assert_equal(cp.states[1].charset_index, 0)
    assert_equal(_ranges(cp, 1), "[196-196]")
    assert_equal(_ranges(cp, 0), "[128-128]")

    # U+00E9 under (?u) is its encoding C3 A9, never the raw byte E9.
    var latin1 = _nfa("(?u)\\xe9")
    assert_equal(len(latin1.states), 4)
    assert_equal(_ranges(latin1, 1), "[195-195]")
    assert_equal(_ranges(latin1, 0), "[169-169]")

    # ASCII is its own encoding: still a CHAR state.
    var ascii = _nfa("(?u)a")
    assert_equal(len(ascii.states), 3)
    _assert_state(ascii, 1, NFAStateKind.char, 2, -1)
    assert_equal(ascii.states[1].char_value, 97)


def test_quantifier_repeats_a_whole_character_in_byte_mode() raises:
    # Rust's reading: a character written as itself is one atom, whatever
    # its bytes. So the quantified form is that of the group.
    for pair in [
        ("é+", "(?:é)+"),
        ("a日{2}b", "a(?:日){2}b"),
        ("😀{,3}?", "(?:😀){,3}?"),
        ("éñ*?|ñ??é", "é(?:ñ)*?|(?:ñ)??é"),
        ("é++é", "(?:é)++é"),
        ("é(?#c)+", "(?:é)+"),
        ("(?x)é # c\n +", "(?x)(?:é)+"),
        ("(?i)É+k", "(?i)(?:É)+k"),
        ("\\é+", "(?:é)+"),
        ("\\Qñé\\E+", "ñ(?:é)+"),
        ("\\Qé+", "é\\+"),
        ("(?<=aé{2})x", "(?<=a(?:é){2})x"),
        ("(?P<n>é+)(?P=n)", "(?P<n>(?:é)+)(?P=n)"),
        ("(a)?(?(1)é+|ñ*)", "(a)?(?(1)(?:é)+|(?:ñ)*)"),
        ("(?u)é(?-u:é+.)", "(?u)é(?-u:(?:é)+.)"),
        ("(?-u)é+", "(?-u)(?:é)+"),
        ("a(?u:é+)é+", "a(?u:é+)(?:é)+"),
        # Bytes written as escapes are atoms of one byte.
        ("\\xc3\\xa9+", "\\xc3(?:\\xa9)+"),
        # An escape that names a code point is that character.
        ("a\\x{e9}b", "aéb"),
        ("\\u00e9+\\u{65e5}", "é+日"),
        ("\\U0001F600{2}|\\o{351}?", "😀{2}|é?"),
        ("(?u)(?-u:\\x{e9}+.)", "(?u)(?-u:é+.)"),
    ]:
        _assert_same_nfa(_nfa(pair[0]), _nfa(pair[1]), pair[0])

    # A pattern that is not UTF-8 there: every byte is an atom.
    var broken: List[List[Int]] = [
        [0xC3],
        [0xA9],
        [0xE2, 0x82],
        [0xF0, 0x9F, 0x98],
        [0xC1, 0x81],  # overlong
        [0xE0, 0x9F, 0xBF],
        [0xF0, 0x8F, 0xBF, 0xBF],
        [0xED, 0xA0, 0x80],  # a surrogate
        [0xF4, 0x90, 0x80, 0x80],  # above U+10FFFF
        [0xF5, 0x80, 0x80, 0x80],
    ]
    for bad in broken:
        var raw = List[UInt8]()
        var escaped = String()
        for b in bad:
            raw.append(UInt8(b))
            escaped += "\\" + oct(b, prefix="")
        raw.append(UInt8(ord("+")))
        var p = Parser(Span(raw))
        var ast = p.parse()
        var flags = ast.flags
        var got = build_nfa(ast^, flags)
        _assert_same_nfa(got, _nfa(escaped + "+"), escaped)
    # The rest of a character behind the end of the pattern is not read.
    var cut = Parser("é".as_bytes()[0:1])
    assert_equal(len(cut.parse().nodes), 1)


def test_unicode_dot_is_one_codepoint() raises:
    # `.` is the MINIMAL automaton over well-formed sequences: equal tails
    # are one state, so the lead bytes E1-EC and EE-EF (same continuation)
    # share one multi-range charset, and `\\n` is carved out of the ASCII
    # class. Continuations come first in the pool (targets before sources).
    var dot = _nfa("(?u).")
    assert_equal(len(dot.states), 24)
    assert_equal(len(dot.charsets), 13)
    var classes = String("")
    for i in range(13):
        classes += _ranges(dot, i)
    assert_equal(
        classes,
        (
            "[128-191][128-143][144-191][128-159][160-191][0-9][11-127]"
            "[194-223][224-224][225-236][238-239][237-237][240-240]"
            "[241-243][244-244]"
        ),
    )
    _assert_state(dot, 0, NFAStateKind.split, 22, -1)
    _assert_state(dot, 22, NFAStateKind.split, 8, 21)
    _assert_state(dot, 8, NFAStateKind.charset, 23, -1)
    assert_equal(dot.states[8].charset_index, 5)
    assert_equal(dot.states[23].kind, NFAStateKind.match)

    # DOTALL: the ASCII class takes `\\n` back; same shape otherwise.
    var dotall = _nfa("(?us).")
    assert_equal(len(dotall.states), 24)
    assert_equal(len(dotall.charsets), 13)
    assert_equal(_ranges(dotall, 5), "[0-127]")
    assert_equal(_ranges(dotall, 6), "[194-223]")

    # Byte mode: DOTALL is one CHARSET over everything (no trie); plain
    # `.` stays an ANY state.
    var bytes_all = _nfa("(?s).")
    assert_equal(len(bytes_all.states), 3)
    assert_equal(len(bytes_all.charsets), 1)
    _assert_state(bytes_all, 1, NFAStateKind.charset, 2, -1)
    assert_equal(_ranges(bytes_all, 0), "[0-1114111]")
    assert_false(bytes_all.is_unicode)
    var bytes_dot = _nfa(".")
    assert_equal(len(bytes_dot.states), 2)
    _assert_state(bytes_dot, 0, NFAStateKind.any, 1, -1)


def test_unicode_negated_class_complements_codepoints() raises:
    # `[^a]` is complemented over CODEPOINTS before encoding: the ASCII
    # side splits around `a` (both pieces one charset: same target), and
    # the pooled original (charset 0) keeps its negation flag untouched.
    var one = _nfa("(?u)[^a]")
    assert_equal(len(one.states), 24)
    assert_equal(len(one.charsets), 14)
    assert_true(one.charsets[0].negated)
    assert_equal(_ranges(one, 0), "[97-97]")
    assert_equal(_ranges(one, 6), "[0-96][98-127]")
    assert_equal(_ranges(one, 7), "[194-223]")
    assert_false(one.charsets[6].negated)

    # Out-of-order members (`x` before `a`) go through the insertion
    # sort in `negate_ranges`; the complement is still ascending.
    var two = _nfa("(?u)[^xa]")
    assert_equal(len(two.states), 24)
    assert_equal(len(two.charsets), 14)
    assert_equal(_ranges(two, 0), "[120-120][97-97]")
    assert_equal(_ranges(two, 6), "[0-96][98-119][121-127]")
    assert_equal(_ranges(two, 7), "[194-223]")

    # The in-order spelling takes the sort's skip path; only the pooled
    # original differs, every derived charset and state is identical.
    var ordered = _nfa("(?u)[^ax]")
    assert_equal(_ranges(ordered, 0), "[97-97][120-120]")
    assert_equal(len(ordered.states), len(two.states))
    assert_equal(len(ordered.charsets), len(two.charsets))
    for i in range(1, len(two.charsets)):
        assert_equal(_ranges(ordered, i), _ranges(two, i))
    for i in range(len(two.states)):
        ref want = two.states[i]
        _assert_state(ordered, i, want.kind, want.out1, want.out2)
        assert_equal(ordered.states[i].charset_index, want.charset_index)


def test_unicode_empty_class_is_dead_charset() raises:
    # Complementing the whole codepoint space leaves no sequence; the
    # honest encoding is one CHARSET with an empty (lo > hi) range.
    var dead = _nfa("(?u)[^\\x00-\\x{10FFFF}]")
    assert_equal(len(dead.states), 3)
    assert_equal(len(dead.charsets), 2)
    _assert_state(dead, 0, NFAStateKind.split, 1, -1)
    _assert_state(dead, 1, NFAStateKind.charset, 2, -1)
    assert_equal(dead.states[1].charset_index, 1)
    assert_equal(_ranges(dead, 1), "[1-0]")
    assert_true(dead.charsets[1].bitmap_valid)
    assert_equal(dead.states[2].kind, NFAStateKind.match)


def test_unicode_class_ranges_normalized_into_one_charset() raises:
    # Hand-written classes are not in codepoint order; the builder sorts
    # and merges the ranges first, and every ASCII range leads to the
    # same accept node, so the class is ONE multi-range CHARSET state.
    var cls = _nfa("(?u)[a-cA-C0-3]")
    assert_equal(len(cls.states), 3)
    assert_equal(len(cls.charsets), 2)
    assert_equal(_ranges(cls, 0), "[97-99][65-67][48-51]")
    assert_equal(_ranges(cls, 1), "[48-51][65-67][97-99]")
    _assert_state(cls, 0, NFAStateKind.split, 1, -1)
    _assert_state(cls, 1, NFAStateKind.charset, 2, -1)
    assert_equal(cls.states[1].charset_index, 1)
    assert_equal(cls.states[2].kind, NFAStateKind.match)


def test_unicode_trie_merges_equal_continuations() raises:
    # U+80-BF and U+100-13F, written out of order and split in four:
    # normalized they are C2 80-BF and C4 80-BF. Both lead bytes reach the
    # same continuation node, which the suffix merge makes one state, so
    # the leads are one charset [C2][C4] into one [80-BF] state.
    var t = _nfa(
        "(?u)[\\x{100}-\\x{11F}\\x{80}-\\x{9F}\\x{A0}-\\x{BF}\\x{120}-\\x{13F}]"
    )
    assert_equal(len(t.states), 4)
    assert_equal(len(t.charsets), 3)
    assert_equal(_ranges(t, 1), "[128-191]")
    assert_equal(_ranges(t, 2), "[194-194][196-196]")
    _assert_state(t, 0, NFAStateKind.split, 2, -1)
    _assert_state(t, 2, NFAStateKind.charset, 1, -1)
    assert_equal(t.states[2].charset_index, 2)
    _assert_state(t, 1, NFAStateKind.charset, 3, -1)
    assert_equal(t.states[1].charset_index, 1)
    assert_equal(t.states[3].kind, NFAStateKind.match)


def test_unicode_trie_refuses_unsorted_sequences() raises:
    # Sharing prefixes by comparing neighbours is right only for sorted,
    # disjoint sequences: anything else would lose some, so it is an error.
    var e8 = utf8_seq_table([0xE8, 0xE8])
    var e9 = utf8_seq_table([0xE9, 0xE9])
    var sorted_ = e8.words + e9.words.copy()
    var nfa = NFA()
    _ = _utf8_trie_fragment(nfa, sorted_, 2)
    var swapped = e9.words + e8.words.copy()
    with assert_raises(contains="not sorted and disjoint at position 1"):
        _ = _utf8_trie_fragment(nfa, swapped, 2)
    var twice = e9.words + e9.words.copy()
    with assert_raises(contains="duplicate or nested"):
        _ = _utf8_trie_fragment(nfa, twice, 2)


def test_unicode_icase_class_folds_before_encoding() raises:
    # Folding closes [a-c] under Python's case orbits and hands the
    # builder [A-C][a-c], sorted: one charset, one state.
    var cls = _nfa("(?ui)[a-c]")
    assert_equal(len(cls.states), 3)
    assert_equal(len(cls.charsets), 2)
    assert_equal(_ranges(cls, 0), "[97-99]")
    assert_equal(_ranges(cls, 1), "[65-67][97-99]")
    _assert_state(cls, 1, NFAStateKind.charset, 2, -1)
    assert_equal(cls.states[1].charset_index, 1)


def test_negated_set_under_ignorecase_is_the_complement() raises:
    # The complement of what the set matches under (?i) (Rust, PCRE2, the
    # `regex` module), as `[^a]` is; not the complement folded, which gave
    # `\\P{Lt}` its titlecase letters back and `\\P{L}` the iota that the
    # mark U+0345 folds to.
    def found(pattern: String, text: String) raises -> String:
        var nfa = _nfa(pattern)
        var bufs = _VMBuffers(len(nfa.states), 2)
        var vm = PikeVM[2](nfa^)
        var out = String("")
        for c in text.codepoints():
            if vm.search_with_bufs(String(c), bufs).matched:
                out += String(c)
        return out^

    assert_equal(found("(?iu)\\P{L}", "a1ι\u0345"), "1")
    var text = "aA1Ǆǅǆ"
    assert_equal(found("(?iu)\\P{Lt}", text), "aA1")
    assert_equal(found("(?iu)\\p{^Lt}", text), "aA1")
    assert_equal(found("(?iu)\\P{^Lt}", text), "Ǆǅǆ")
    assert_equal(found("(?iu)[^\\P{Lt}]", text), "Ǆǅǆ")
    assert_equal(found("(?iu)[\\P{Lt}ǆ]", text), text)
    assert_equal(found("(?iu)[[:^upper:]]", text), "1Ǆǅǆ")
    assert_equal(found("(*UCP)(*UTF8)(?i)[[:^upper:]]", "aAéÉ1ª"), "1ª")
    assert_equal(found("(?i)[[:^lower:]]", "aA1"), "1")
    assert_equal(found("(?i)[^[:^lower:]]", "aA1"), "aA")
    # Without (?i) the plain complement.
    assert_equal(found("(?u)\\P{Lt}", text), "aA1Ǆǆ")


def test_lookbehind_state_fields() raises:
    # The sub-pattern is a closed fragment (own MATCH); the LOOKBEHIND
    # state names its entry and carries the fixed byte width.
    var pos = _nfa("(?<=ab)c")
    assert_equal(len(pos.states), 6)
    assert_equal(pos.start, 3)
    assert_false(pos.can_use_dfa)
    _assert_state(pos, 0, NFAStateKind.char, 1, -1)
    _assert_state(pos, 1, NFAStateKind.char, 2, -1)
    assert_equal(pos.states[2].kind, NFAStateKind.match)
    _assert_state(pos, 3, NFAStateKind.lookbehind, 4, -1)
    assert_equal(pos.states[3].sub_start, 0)
    assert_false(pos.states[3].negated)
    assert_equal(pos.states[3].lookbehind_len, 2)
    _assert_state(pos, 4, NFAStateKind.char, 5, -1)
    assert_equal(pos.states[5].kind, NFAStateKind.match)

    var neg = _nfa("(?<!a)b")
    assert_equal(len(neg.states), 5)
    assert_equal(neg.start, 2)
    _assert_state(neg, 2, NFAStateKind.lookbehind, 3, -1)
    assert_equal(neg.states[2].sub_start, 0)
    assert_true(neg.states[2].negated)
    assert_equal(neg.states[2].lookbehind_len, 1)


def test_lookbehind_fixed_width_by_node_kind() raises:
    # `_ast_width`, one AST node kind per body.
    assert_equal(_lookbehind_len(_nfa("(?<=.)x")), 1)
    assert_equal(_lookbehind_len(_nfa("(?<=[ab])x")), 1)
    assert_equal(_lookbehind_len(_nfa("(?<=a|b)x")), 1)
    assert_equal(_lookbehind_len(_nfa("(?<=a{3})x")), 3)
    assert_equal(_lookbehind_len(_nfa("(?<=a{0})x")), 0)
    assert_equal(_lookbehind_len(_nfa("(?<=(ab))x")), 2)
    assert_equal(_lookbehind_len(_nfa("(?<=^)x")), 0)
    assert_equal(_lookbehind_len(_nfa("(?<=a(?=b))x")), 1)
    assert_equal(_lookbehind_len(_nfa("(?<=(?i:ab))x")), 2)
    # A backref is as wide as its group.
    assert_equal(_lookbehind_len(_nfa("(ab)(?<=\\1)x")), 2)
    # Bytes, under the flags in force at the node: a scoped `(?u:...)`
    # counted its characters as one byte each, so `(?<=(?u:\u00e9))x` looked
    # one byte back and never matched, and its negation always did.
    assert_equal(_lookbehind_len(_nfa("(?<=(?u:\u00e9))x")), 2)
    assert_equal(_lookbehind_len(_nfa("(?<=a(?u:[\u00e0-\u00ff]))x")), 3)
    assert_equal(_lookbehind_len(_nfa("(?<=(?u:\u20ac){2})x")), 6)
    assert_equal(_lookbehind_len(_nfa("(?u:(\u00e9))(?<=\\1)x")), 2)
    # A nested lookbehind is zero-width inside the outer one: the outer
    # state (5) is width 1, the inner (2) width 1 and negated.
    var nested = _nfa("(?<=(?<!a)b)c")
    assert_equal(len(nested.states), 8)
    assert_equal(nested.states[5].kind, NFAStateKind.lookbehind)
    assert_equal(nested.states[5].lookbehind_len, 1)
    assert_equal(nested.states[5].sub_start, 2)
    assert_equal(nested.states[2].kind, NFAStateKind.lookbehind)
    assert_equal(nested.states[2].lookbehind_len, 1)
    assert_true(nested.states[2].negated)


def test_lookbehind_variable_width_interval() raises:
    # (min, max) of `_ast_width`, in bytes. The engines try every width
    # between the two, so a wide interval is slow, never wrong.
    def widths(p: String) raises -> Tuple[Int, Int]:
        var nfa = _nfa(p)
        for i in range(len(nfa.states)):
            if nfa.states[i].kind == NFAStateKind.lookbehind:
                return (
                    nfa.states[i].lookbehind_len,
                    nfa.states[i].lookbehind_max,
                )
        return (-1, -1)

    var rows: List[Tuple[String, Int, Int]] = [
        ("(?<=a{2,3})b", 2, 3),
        ("(?<=a|bc)d", 1, 2),
        ("(?<=^|,)a", 0, 1),
        ("(?<=(?:ab?){2,3}c?)d", 2, 7),
        # A zero-width body, however often it repeats.
        ("(?<=(?:^)*a)b", 1, 1),
        ("(?<=(?:a+){0}b)c", 1, 1),
        # A reference is as wide as its group.
        ("(a|bcd)(?<=\\1)x", 1, 3),
        # A conditional is as wide as its arms.
        ("(a)?(?<=(?(1)bcd|e))x", 1, 3),
        ("(a)?(?<=(?(1)b|cde))x", 1, 3),
        # Code points: `.`, a class by its ends, `k` with its case orbit
        # (the Kelvin sign), a scope inside a byte-mode body.
        ("(?u)(?<=.)b", 1, 4),
        ("(?u)(?<=[a\u00e9])b", 1, 2),
        ("(?u)(?<=[^\\s\\S])b", 1, 1),  # an empty class
        ("(?iu)(?<=k)b", 1, 3),
        ("(?<=(?u:\u00e9)|.)b", 1, 2),
        ("(?<=a{0,1020})b", 0, 1020),
        # One fixed width has no cap.
        ("(?<=a{1500})b", 1500, 1500),
    ]
    for r in rows:
        var w = widths(r[0])
        assert_equal(w[0], r[1], r[0])
        assert_equal(w[1], r[2], r[0])


def test_lookbehind_rejects_unbounded_width() raises:
    # Each pattern takes a different unbounded exit of `_ast_width`.
    var unbounded: List[String] = [
        "(?<=a+)b",  # unbounded quantifier
        "(?<=ab+)c",  # CONCAT with an unbounded child
        "(?<=a+|b)c",  # ALTERNATION whose first arm is unbounded
        "(?<=(?:a+){2})b",  # fixed count of an unbounded body
        "(?<=(a\\1))b",  # self-referential group: the backref hop cap
        "(?iu)(a)(?<=\\1)b",  # case variants differ in length
        "(?<=a{0,1021})b",  # past LOOKBEHIND_MAX_BYTES
        "(?u)(?<=.{0,256})b",
        "(?<=(?:a{0,2000}){2000})b",  # past the width counter
        "(a)?(?<=(?(1)b+|c))x",  # either arm of a conditional
        "(a)?(?<=(?(1)b|c+))x",
    ]
    for p in unbounded:
        with assert_raises(contains="Lookbehind requires a bounded-length"):
            _ = _nfa(p)


def test_lookbehind_backref_without_group_is_unbounded() raises:
    # The parser rejects `\1` before group 1 exists; a hand-built AST can
    # still ask, and the width walk answers -1 rather than indexing past
    # the group list.
    var ast = AST()
    var br = ast.add_node(ASTNode.backreference(1))
    ast.root = ast.add_node(ASTNode.lookbehind(br, False))
    with assert_raises(contains="bounded-length"):
        _ = build_nfa(ast^)

    # Nor can such a reference be proved to consume: the loop around it is
    # the one for bodies that may match empty (the join is its mark).
    var ast2 = AST()
    var br2 = ast2.add_node(ASTNode.backreference(1))
    ast2.root = ast2.add_node(ASTNode.quantifier(br2, 0, -1, True))
    var loop = build_nfa(ast2^)
    var joins = 0
    for i in range(len(loop.states)):
        ref st = loop.states[i]
        if st.kind == NFAStateKind.split and st.negated:
            joins += 1
    assert_equal(joins, 1)


# --- Backreferences ----------------------------------------------------------


def test_backref_state_bakes_icase() raises:
    var plain = _nfa("(a)\\1")
    assert_equal(len(plain.states), 5)
    assert_equal(plain.start, 1)
    _assert_state(plain, 1, NFAStateKind.save, 0, -1)
    assert_equal(plain.states[1].save_slot, 0)
    _assert_state(plain, 0, NFAStateKind.char, 2, -1)
    _assert_state(plain, 2, NFAStateKind.save, 3, -1)
    assert_equal(plain.states[2].save_slot, 1)
    _assert_state(plain, 3, NFAStateKind.backref, 4, -1)
    assert_equal(plain.states[3].backref_group, 1)
    assert_false(plain.states[3].icase)
    assert_equal(plain.states[4].kind, NFAStateKind.match)
    assert_equal(plain.group_count, 1)
    assert_true(_nfa_has_backref(plain))
    # A backref does not clear can_use_dfa; `_dfa_candidate` scans for it.
    assert_true(plain.can_use_dfa)

    var icase = _nfa("(?i)(a)\\1")
    assert_equal(icase.states[4].kind, NFAStateKind.backref)
    assert_true(icase.states[4].icase)

    # A backref to its own (still open) group is accepted and wires to
    # the group's closing SAVE. The opening SAVE writes the hidden slot
    # and the closing one takes the start from it, so the capture pair
    # stays the last completed one while the group is open.
    var open_ = _nfa("(a\\1)")
    assert_equal(len(open_.states), 5)
    _assert_state(open_, 1, NFAStateKind.backref, 3, -1)
    assert_equal(open_.states[1].backref_group, 1)
    assert_equal(open_.states[3].save_slot, 1)
    assert_equal(plain.hidden_slots, 0)
    assert_equal(open_.hidden_slots, 1)
    assert_equal(open_.states[2].save_slot, 2)
    assert_equal(open_.states[3].backref_group, 2)

    # A reference that builds no state (`{0}`, an arm no path takes)
    # leaves nothing to hide the start from, and engines that know no
    # hidden slot take such a pattern: its SAVEs are the ordinary pair.
    # The Pike VM reported group 1 as (-1, 4), and another engine wrote
    # past its slots.
    for pattern in ["(ab\\1{0})+", "(ab(?(2)\\1))+|( )"]:
        var gone = _nfa(pattern)
        assert_false(_nfa_has_backref(gone))
        assert_equal(gone.hidden_slots, 0)
        var bufs = _VMBuffers(len(gone.states), 4)
        gone.group_count = 2
        var m = PikeVM[4](gone^).search_with_bufs("abab", bufs)
        assert_equal(m.end, 4)
        assert_equal(m.group_span(1)[0], 2)
        assert_equal(m.group_span(1)[1], 4)


# --- Cycle analysis on hand-built graphs -------------------------------------


def test_split_cycle_flags_self_edge_singletons() raises:
    # Thompson's construction never emits a self-edge (every loop goes
    # through a SPLIT and back), so the singleton-SCC arm of the Tarjan
    # pass is reachable only from a hand-built graph: a state is cyclic
    # when it is its own out1, or a SPLIT that is its own out2.
    var loop1 = NFA()
    var s0 = NFAState.char_state(97)
    s0.out1 = 0
    _ = loop1.add_state(s0^)
    _ = loop1.add_state(NFAState.match_state())
    var c1 = split_cycle_flags(loop1)
    assert_true(c1[0])
    assert_false(c1[1])

    var loop2 = NFA()
    _ = loop2.add_state(NFAState.split_state(1, 0))
    _ = loop2.add_state(NFAState.match_state())
    var c2 = split_cycle_flags(loop2)
    assert_true(c2[0])
    assert_false(c2[1])

    # A dangling arm (-1) is not an edge.
    var dangling = NFA()
    _ = dangling.add_state(NFAState.split_state(-1, 1))
    _ = dangling.add_state(NFAState.match_state())
    var c3 = split_cycle_flags(dangling)
    assert_false(c3[0])
    assert_false(c3[1])


def test_required_literals_from_the_required_byte() raises:
    # `A` is required (every path crosses a CHAR `A`) and each such state
    # sits in a forced chain, so the chains are a required set — the
    # aws-keys fast-fail. A chain the byte starts alone (`[xz]A[0-9]`:
    # a class on each side) filters no better than the byte: invalid.
    var nfa = _nfa("x(?:ASIA|AKIA)\\d|(?:AROA|AIDA)y")
    var b = extract_required_byte(nfa)
    assert_equal(b, 65)
    var lits = extract_required_literals(nfa, b)
    assert_true(lits.valid)
    assert_equal(len(lits.lits), 4)
    assert_equal(lits.min_len, 4)
    assert_equal(len(lits.lits[2]), 5)  # AROA, then the forced `y`
    var one = _nfa("[xz]A[0-9]")
    assert_false(
        extract_required_literals(one, extract_required_byte(one)).valid
    )
    # As many chains as Teddy has buckets, and no more; the same chain
    # twice is one.
    for c in [("abcdefgh", TEDDY_MAX_LITERALS), ("abcdefghi", 0)]:
        var p = String("(?:Aa")
        for b in c[0].as_bytes():
            p += String("|A", chr(Int(b)))
        var many = _nfa(p + ")\\d")
        lits = extract_required_literals(many, extract_required_byte(many))
        assert_equal(lits.valid, c[1] > 0, p)
        assert_equal(len(lits.lits), c[1], p)
    # No byte at all.
    b = extract_required_byte(_nfa("a|b"))
    assert_equal(b, -1)
    assert_false(extract_required_literals(nfa, b).valid)


def test_required_byte_of_several() raises:
    # The rarest one, and what a positive lookahead asks for as well: its
    # text lies behind the start of the match, a lookbehind's does not.
    for c in [
        ("e+t+q", "q"),
        ("(?=.*x)a", "x"),
        ("(?=.*(?:xa|bx))\\w+", "x"),
        ("(?=.*(?:xa|b))c", "c"),
        ("(?=a(?=.*k))\\w", "k"),
        ("a(?=b?x)|cx", "x"),
        ("(?!.*x)a", "a"),
        ("(?<=q)a", "a"),
    ]:
        assert_equal(
            extract_required_byte(_nfa(c[0])), Int(c[1].as_bytes()[0]), c[0]
        )
    # Behind a literal prefix the caller looks for the byte with the one that
    # always follows it, or is always in front of it, and a common pair is rarer than a rare byte. Not
    # where only some of the byte's places have that one.
    var skip = SIMD[DType.uint8, 32](0)
    skip[ord("<") >> 3] = UInt8(1) << UInt8(ord("<") & 7)
    for c in [
        ("<(\\w+)[^>]*/>", "/"),
        ("<(\\w+)[^>]*/\\s*>", ">"),
        ("<.*(?:/>|/\\d).*>", ">"),
        ("<.*(/)(>).*q", "/"),
        ("<.*</\\w+>", "/"),
        ("<.*[a<]/\\w+>", ">"),
        ("<.*er.*z", "z"),
    ]:
        assert_equal(
            extract_required_byte(_nfa(c[0]), skip),
            Int(c[1].as_bytes()[0]),
            c[0],
        )


def test_bytes_behind_the_required_byte() raises:
    # What a match consumes behind the byte, over all of its states and
    # through zero-width ones; nothing when that is more than four bytes,
    # when the match can end there, or when a lookaround decides.
    for c in [
        ("(\\w*)a(b|c)", "bc", "a"),
        ("(\\w+)@(?:gmail|yahoo)", "gy", "@"),
        ("[xz]-b[^-]-+\\b[de]", "-bde", "-"),
        ("[xz]-(?:b|c)[^-]-+\\b[de]", "", "-"),
        ("\\d-[b-e]?[b-e]", "bcde", "-"),
        ("\\d-[b-f]", "", "-"),
        ("\\d-b?", "", "-"),
        ("\\d-(?=\\w)[bc]", "", "-"),
        ("\\d-.", "", "-"),
        ("\\d-(?:|\\b)c", "c", "-"),  # two ways to one state
    ]:
        var nfa = _nfa(c[0])
        var got = extract_required_next(nfa, Int(c[2].as_bytes()[0]))
        var want = c[1].as_bytes()
        assert_equal(got[0], len(want), c[0])
        for k in range(got[0]):
            assert_equal(got[1][k], want[k], c[0])
    # No byte that every match has.
    assert_equal(extract_required_next(_nfa("a*"), -1)[0], 0)


def test_first_bytes_of_a_pattern() raises:
    # What a search may skip: a byte missing from the set is never looked
    # at. Zero-width states are looked through; a reference and an empty
    # match leave nothing to skip by.
    for c in [
        ("(?=a)[ab]", "a"),
        ("(?=(?=c)[b-d])[a-c]", "bc"),  # one lookahead deep
        ("(?=a|)[ab]", "ab"),
        ("(?!a)[ab]", "ab"),
        ("(?<=b)(?=[ab])", "ab"),
        ("(?:(?=a)|b)*c", "bc"),  # a loop back to the lookahead
        ("(?<!x)a", "a"),
        ("(?>b|bc)d", "b"),
        ("(?>b?)[^\\x00-w]", "bxyz{|}~\x7f"),
        (".a|b", "*"),
        ("()\\1a", "*"),
        ("a*", "*"),
    ]:
        var got = extract_first_byte_bitmap(_nfa(c[0]))
        for b in range(128):
            var listed = chr(b) in c[1] or c[1] == "*"
            assert_equal((got[b >> 3] >> UInt8(b & 7)) & 1 == 1, listed, c[0])
    # A state that consumes nothing is no loop body, nor is one that is not
    # there, about which nothing is known.
    var edge = _nfa("\\b")
    for s in [0, -1, 99]:
        assert_equal(loop_body_bitmap(edge, s).reduce_or(), 0)
    for s in [-1, 99]:
        assert_true(first_byte_bitmap_of(edge, s).can_be_empty)


def test_equal_bytes_a_match_starts_with() raises:
    for c in [
        ("(.)\\1", 2),
        ("(\\w)\\1{3,}", 4),
        ("(a)\\1{9}", 4),
        ("(?m)^((.))\\b\\2(\\1)", 3),
        ("(.)\\1?", 0),
        ("(?i)(.)\\1", 0),
        ("(.)a\\1", 0),
        ("(ab)\\1", 0),
        ("(a)(b)\\1", 0),
        ("((.)\\2)\\1", 2),  # the second reference is to two bytes
        ("(.|)\\1", 0),
        ("(?:(a|b\\1)c)+", 0),
        ("(?u)(.)\\1", 0),  # a character of one to four bytes
        ("(?u)([a-z])\\1", 2),
    ]:
        assert_equal(leading_repeat(_nfa(c[0])), c[1], c[0])


def test_bytes_an_arm_goes_on_at() raises:
    # (pattern, the ASCII bytes at which the start SPLIT's preferred arm can
    # lead to a match); "*": all of them, because it needs none.
    for c in [
        ("ab|c", "a"),
        ("(?:a|(b))x|c", "ab"),
        ("(?:ax|ay)|c", "a"),
        ("(?:|\\b)a|c", "a"),  # two ways to one state
        ("[^\\x00-yz]|c", "{|}~\x7f"),
        ("a*|c", "*"),
        ("(?s:.)|c", "*"),
        ("(?=a)a|c", "a"),
        ("$a|c", ""),
        ("(?m:$)[\\na]|c", "\n"),
    ]:
        var nfa = _nfa(c[0])
        assert_equal(nfa.states[nfa.start].kind, NFAStateKind.split)
        var set = sbt_choices(nfa, split_cycle_flags(nfa)).search[
            nfa.states[nfa.start].out1
        ]
        for b in range(128):
            var has = (set[b >> 3] >> UInt8(b & 7)) & 1 == 1
            assert_equal(has, chr(b) in c[1] or c[1] == "*", c[0])


def test_last_bytes_of_a_pattern() raises:
    # A pinned walk drops the arm that cannot end in the byte in front of
    # the pin; `lb.ne` is that set, for a non-empty match.
    for c in [
        ("x[^ab]|yc", 98, False),
        ("x[^ab]|yc", 99, True),
        ("x[^ab]?", 120, True),
        ("x[^ab]?", 97, False),
        ("(?:[^a]|ba)+", 97, True),
    ]:
        var nfa = _nfa(c[0])
        var lb = sbt_last_bytes(nfa)
        var ne = lb.ne[nfa.start]
        assert_equal((ne[c[1] >> 3] >> UInt8(c[1] & 7)) & 1 == 1, c[2], c[0])
    # Past the state cap nothing is known.
    var big = _nfa(String("a{", SBT_LAST_BYTES_MAX_STATES, "}"))
    assert_false(sbt_last_bytes(big).prunable[big.start])


# --- Copies and codes -------------------------------------------------------


def _assert_same_nfa(a: NFA, b: NFA, what: String) raises:
    """Every field of the two NFAs, state by state and charset by
    charset."""
    assert_equal(len(a.states), len(b.states), what)
    assert_equal(len(a.charsets), len(b.charsets), what)
    assert_equal(a.start, b.start, what)
    assert_equal(a.group_count, b.group_count, what)
    assert_equal(a.has_lazy, b.has_lazy, what)
    assert_equal(a.can_use_dfa, b.can_use_dfa, what)
    assert_equal(a.has_word_boundary, b.has_word_boundary, what)
    assert_equal(a.is_unicode, b.is_unicode, what)
    assert_equal(a.byte_part, b.byte_part, what)
    assert_equal(a.start_anchor, b.start_anchor, what)
    assert_equal(a.start_after_leading_anchor, b.start_after_leading_anchor)
    assert_equal(a.confirm_ids, b.confirm_ids, what)
    assert_equal(a.pattern_starts, b.pattern_starts, what)
    assert_equal(a.pattern_unicode, b.pattern_unicode, what)
    assert_equal(a.hidden_slots, b.hidden_slots, what)
    for i in range(len(a.states)):
        ref x = a.states[i]
        ref y = b.states[i]
        assert_equal(x.kind, y.kind, what)
        assert_equal(x.char_value, y.char_value, what)
        assert_equal(x.charset_index, y.charset_index, what)
        assert_equal(x.out1, y.out1, what)
        assert_equal(x.out2, y.out2, what)
        assert_equal(x.greedy, y.greedy, what)
        assert_equal(x.save_slot, y.save_slot, what)
        assert_equal(x.anchor_type, y.anchor_type, what)
        assert_equal(x.sub_start, y.sub_start, what)
        assert_equal(x.negated, y.negated, what)
        assert_equal(x.lookbehind_len, y.lookbehind_len, what)
        assert_equal(x.lookbehind_max, y.lookbehind_max, what)
        assert_equal(x.backref_group, y.backref_group, what)
        assert_equal(x.icase, y.icase, what)
        assert_equal(x.icase_unicode, y.icase_unicode, what)
        assert_equal(x.report_id, y.report_id, what)
    for i in range(len(a.charsets)):
        ref x = a.charsets[i]
        ref y = b.charsets[i]
        assert_equal(x.negated, y.negated, what)
        assert_equal(x.bitmap_valid, y.bitmap_valid, what)
        assert_true((x.bitmap ^ y.bitmap).reduce_or() == 0, what)
        assert_equal(len(x.ranges), len(y.ranges), what)
        for r in range(len(x.ranges)):
            assert_equal(x.ranges[r].lo, y.ranges[r].lo, what)
            assert_equal(x.ranges[r].hi, y.ranges[r].hi, what)


def test_probe_ranks_follow_their_rules() raises:
    # The table is written down in optimize.mojo; these are its rules. The
    # bytes from 0x80 up are memchr's `DefaultFrequencyRank`.
    var want = List[Int](length=128, fill=20)
    for pair in [(0x20, 255), (0x0A, 240), (0x09, 210), (0x0D, 200)]:
        want[pair[0]] = pair[1]
    var at = 0
    for b in String("etaoinshrdlcumwfgypbvkjxqz").as_bytes():
        want[Int(b)] = 250 - at
        want[Int(b) - 32] = 170 - at
        at += 4
    for b in String("0123456789").as_bytes():
        want[Int(b)] = 175
    at = 190
    for b in String(".,-_'\"/:=();<>*!+%[]{}#|&@?$^~`\\").as_bytes():
        want[Int(b)] = at
        at -= 5
    comptime ranks = PROBE_RANKS
    for b in range(128):
        assert_equal(Int(ranks[b]), want[b], String(b))
    var high: List[Int] = [212, 211, 210, 213, 228, 197, 169, 159]
    for i in range(8):
        assert_equal(Int(ranks[0x80 + i]), high[i])
        assert_equal(Int(ranks[0xF8 + i]), 255)


def test_plan_codes_read_back() raises:
    # The per-state plan carries kinds and anchors as numbers.
    var patterns: List[String] = [
        "abc",
        "^a$",
        "(?m)^[a-z]+\\d*?$",
        "(?mR)^[a-z]+\\d*?$",
        "\\bfoo\\B(?:x|yz){2,4}",
        "(*UCP)(*UTF8)\\bfoo\\B",
        "\\<\\>\\b{start-half}\\b{end-half}",
        "(*UCP)(*UTF8)\\<\\>\\b{start-half}\\b{end-half}",
        "(a)(b+)?\\1",
        "(?i)(k)\\1",
        "(?iu)(\\w)\\1",
        "(?:(a|b\\1)c)+",
        "(?:(?>(a*)))*b",
        "(?<=ab)c(?!d)(?=e)(?<!f|gh)",
        "[^a-c\\n]+",
        "(?u)(\\p{Lu})(\\p{Ll}+)",
        "(?s).*x",
        "(?u)a(?-u:\\xa9)",
    ]
    for p in patterns:
        for st in _nfa(p).states:
            assert_equal(_kind_of_code(st.kind.code()), st.kind, p)
            assert_equal(
                _anchor_of_code(st.anchor_type.code()), st.anchor_type, p
            )
    # The codes are the cases' places (`ordinal`, raw.mojo): `none` is -1,
    # and an anchor's code is the number of its bit in the closures' masks.
    assert_equal(AnchorKind.none.code(), -1)
    assert_equal(AnchorKind.bol.code(), 0)
    assert_equal(AnchorKind.eol_multiline.code(), 5)
    assert_equal(AnchorKind.word_end_half_u.code(), 17)
    assert_equal(NFAStateKind.char.code(), 0)
    assert_equal(NFAStateKind.cut.code(), 11)


def _assert_same_lists(
    a: List[List[Int]], b: List[List[Int]], what: String
) raises:
    assert_equal(len(a), len(b), what)
    for i in range(len(a)):
        assert_equal(len(a[i]), len(b[i]), what)
        for j in range(len(a[i])):
            assert_equal(a[i][j], b[i][j], what)


def test_light_copy_of_a_literal_alternation_round_trips() raises:
    # The Teddy walkers read this copy instead of the original
    # (`literal_alt_unpack`), so a field the pack drops would change generated
    # code silently. Hand-built, with ragged shapes no extractor produces, so
    # every length is carried by its own cell.
    var alt = LiteralAlt()
    alt.valid = True
    alt.min_len = 3
    alt.lits = [[99, 97, 116], [100, 111, 103, 115], []]
    alt.fold = [[0x20, 0, 0x20], [0, 0, 0, 0x20]]
    var acells = literal_alt_pack(alt)
    var alt2 = literal_alt_unpack_from(
        acells.unsafe_ptr().unsafe_bitcast[Int64]()
    )
    assert_equal(alt2.valid, True)
    assert_equal(alt2.min_len, 3)
    _assert_same_lists(alt.lits, alt2.lits, "alt.lits")
    _assert_same_lists(alt.fold, alt2.fold, "alt.fold")
    var empty_alt = literal_alt_pack(LiteralAlt())
    var alt3 = literal_alt_unpack_from(
        empty_alt.unsafe_ptr().unsafe_bitcast[Int64]()
    )
    assert_equal(alt3.valid, False)
    assert_equal(len(alt3.lits), 0)
    assert_equal(len(alt3.fold), 0)


def _same_set(a: SIMD[DType.uint8, 32], b: SIMD[DType.uint8, 32]) -> Bool:
    return not a.ne(b).reduce_or()


def _check_run(
    nfa: NFA, plan: String, s: Int, needs_guard: Bool, what: String
) raises -> Int:
    """State `s`'s fixed run in `plan` against the NFA: the chain it
    claims, and the run table's entry for each of its states. Returns
    the run's kind."""
    var n = len(nfa.states)
    var info = sbt_info_at(plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE))
    if not nfa.states[s].kind.is_consuming():
        assert_equal(info.run_len, 0, what)
        return 0
    assert_true(info.run_len >= 1, what)
    for i in range(info.run_len):
        ref st = nfa.states[s + i]
        assert_true(st.kind.is_consuming(), what)
        if i + 1 < info.run_len:
            assert_equal(st.out1, s + i + 1, what)
        else:
            assert_equal(st.out1, info.run_exit, what)
        if i > 0 and not needs_guard:
            # The walker would have taken the counted branch there.
            assert_false(_sbt_counted_shape(nfa, s + i).ok, what)
    if info.run_len < SBT_RUN_MIN:
        assert_equal(info.run_kind, 0, what)
        return 0
    # A run of CHAR states is a loop from `SBT_RUN_MIN` states on, one of
    # few classes too where a vector tells them apart, any other from
    # `SBT_RUN_MIN_SETS`.
    var bytes_only = True
    var sets = List[SIMD[DType.uint8, 32]]()
    for i in range(info.run_len):
        if nfa.states[s + i].kind != NFAStateKind.char:
            bytes_only = False
            var b = _state_bytes(nfa, s + i)
            var known = False
            for k in range(len(sets)):
                known = known or _same_set(sets[k], b)
            if not known:
                sets.append(b)
    var lanes = (
        HAS_FAST_BYTE_SHUFFLE
        and not bytes_only
        and len(sets) <= SBT_LANES_MAX_SETS
    )
    assert_equal(info.run_kind == SBT_RUN_LANES, lanes, what)
    assert_equal(
        info.run_kind != 0,
        bytes_only or lanes or info.run_len >= SBT_RUN_MIN_SETS,
        what,
    )
    var table = plan.unsafe_ptr().unsafe_offset(n * _SP_STRIDE + info.run_off)
    for i in range(info.run_len):
        var want = _state_bytes(nfa, s + i)
        if info.run_kind == 0:
            break
        if info.run_kind == SBT_RUN_UNIFORM:
            assert_true(_same_set(want, _state_bytes(nfa, s)), what)
        elif info.run_kind == SBT_RUN_LITERAL:
            assert_true(nfa.states[s + i].kind == NFAStateKind.char, what)
            assert_equal(
                UInt32(table[unsafe_offset=i]),
                nfa.states[s + i].char_value,
                what,
            )
        else:
            assert_true(
                info.run_kind == SBT_RUN_SETS or info.run_kind == SBT_RUN_LANES,
                what,
            )
            assert_true(
                _same_set(
                    want, table.unsafe_offset(32 * i).unsafe_load[width=32]()
                ),
                what,
            )
    return info.run_kind


def _check_state_plan(
    nfa: NFA, needs_guard: Bool, what: String
) raises -> List[Int]:
    """Every record of `sbt_state_plan` against the helper it stands in
    for. Returns how many states carry a recognised counted shape, then
    how many start a run the walker matches with one loop, by kind
    (uniform, literal, sets, lanes)."""
    var n = len(nfa.states)
    var cyc = split_cycle_flags(nfa)
    var plan = sbt_state_plan(nfa, cyc, needs_guard)
    var ch = sbt_choices(nfa, cyc)
    var once = sbt_saves_once(nfa, cyc)
    var lb = sbt_last_bytes(nfa)
    var meets = List[Bool](length=n, fill=False)
    for s in range(n):
        var j = ch.join[s]
        if j < 0:
            continue
        # (Trying an arm of one byte steps over nothing.)
        var short = ch.flags[s] & CH_TRIES != 0
        for arm in [nfa.states[s].out1, nfa.states[s].out2]:
            ref a = nfa.states[arm]
            short = short and (
                arm == j or a.kind.is_consuming() and a.out1 == j
            )
        meets[j] = meets[j] or not short
    assert_true(plan.byte_length() >= n * _SP_STRIDE, what)
    var counted = 0
    var runs: List[Int] = [0, 0, 0, 0, 0]
    for s in range(n):
        runs[_check_run(nfa, plan, s, needs_guard, what)] += 1
        var info = sbt_info_at(plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE))
        ref st = nfa.states[s]
        assert_true(info.valid, what)
        assert_true(info.kind == st.kind, what)
        assert_equal(info.char_value, st.char_value, what)
        assert_equal(info.out1, st.out1, what)
        assert_equal(info.out2, st.out2, what)
        assert_equal(info.greedy, st.greedy, what)
        assert_equal(info.save_slot, st.save_slot, what)
        assert_true(info.anchor_type == st.anchor_type, what)
        assert_equal(info.sub_start, st.sub_start, what)
        assert_equal(info.negated, st.negated, what)
        assert_equal(info.lookbehind_len, st.lookbehind_len, what)
        assert_equal(info.lookbehind_max, st.lookbehind_max, what)
        assert_equal(info.backref_group, st.backref_group, what)
        assert_equal(info.icase, st.icase, what)
        assert_equal(info.icase_unicode, st.icase_unicode, what)
        if st.kind == NFAStateKind.charset:
            ref cs = nfa.charsets[st.charset_index]
            assert_true(_same_set(info.cs_bitmap, cs.bitmap), what)
            assert_equal(info.cs_negated, cs.negated, what)
        assert_equal(info.eol_then_match, _exit_is_eol_then_match(nfa, s), what)
        assert_equal(info.save_once, once[s], what)
        assert_equal(info.choice, ch.flags[s], what)
        var tries = ch.flags[s] & CH_TRIES != 0
        assert_equal(info.tries if tries else info.join, ch.join[s], what)
        assert_equal(info.join if tries else info.tries, -1, what)
        assert_equal(info.enters, ch.enters[s], what)
        assert_equal(info.inner, ch.inner[s], what)
        assert_true(_same_set(info.search, ch.search[s]), what)
        assert_true(_same_set(info.pinned, ch.pinned[s]), what)
        assert_equal(info.lb_prunable, lb.prunable[s], what)
        assert_equal(info.lb_ep, lb.ep[s], what)
        assert_true(_same_set(info.lb_ne, lb.ne[s]), what)
        # The counted shape: the reference's, gated by the depth guard,
        # wherever the plan claims to know it.
        var c = _sbt_counted_shape(nfa, s)
        var cok = c.ok and not needs_guard
        if cok and _sbt_chain_meets(nfa, s, c.exit, meets):
            # An alternation's arms are walked up to a state of the chain.
            cok = False
        if info.cnt_known:
            assert_equal(info.counted.ok, cok, what)
            if cok:
                counted += 1
                assert_equal(info.counted.lo, c.lo, what)
                assert_equal(info.counted.hi, c.hi, what)
                assert_equal(info.counted.body, c.body, what)
                assert_equal(info.counted.exit, c.exit, what)
                assert_equal(info.counted.greedy, c.greedy, what)
        else:
            assert_false(info.counted.ok, what)
        if st.kind != NFAStateKind.split:
            continue
        var loop = st.greedy and _sbt_is_simple_body(nfa, s, st.out1)
        var lazy = (not st.greedy) and _sbt_is_simple_body(nfa, s, st.out2)
        assert_equal(info.simple_loop, loop, what)
        assert_equal(info.simple_lazy, lazy, what)
    # The walker's entry state is always inside the plan's counted walk.
    assert_true(
        sbt_info_at(
            plan.unsafe_ptr().unsafe_offset(nfa.start * _SP_STRIDE)
        ).cnt_known,
        what,
    )
    return [
        counted,
        runs[SBT_RUN_UNIFORM],
        runs[SBT_RUN_LITERAL],
        runs[SBT_RUN_SETS],
        runs[SBT_RUN_LANES],
    ]


def test_state_plan_records_match_the_reference_helpers() raises:
    # `_sbt_walk` reads everything it knows about a state from that
    # state's record of `sbt_state_plan`, never from the helpers
    # themselves, so a record that disagrees with its helper changes
    # generated code with nothing else to notice. One pattern per record
    # family; the count is how many chain heads the plan recognised.
    # (pattern, counted chain heads the plan recognises, then states
    # starting a run the walker loops over: uniform, literal, sets, lanes)
    var cases: List[Tuple[String, Int, Int, Int, Int, Int]] = [
        ("a{3}b", 0, 0, 0, 0, 0),  # fixed chain: every copy asked, none counted
        ("a{2,5}b", 1, 0, 0, 0, 0),
        ("a{2,}?b", 1, 0, 0, 0, 0),
        ("x[a-c]?[a-c]?[a-c]?y", 1, 0, 0, 0, 0),  # a written `?` ladder
        ("(?:a?){5}c", 1, 0, 0, 0, 0),
        ("(a?){5}c", 0, 0, 0, 0, 0),  # captured bodies keep the general path
        ("a{0,3}?a{0,3}", 2, 0, 0, 0, 0),  # mixed greediness: two runs
        ("(?m)^(\\w+)\\s*=\\s*(.*?)$", 0, 0, 0, 0, 0),  # simple loops, EOL exit
        (
            "(foo|bar|ba[rz])+(?=x)\\1(?<!y)",
            0,
            0,
            0,
            0,
            0,
        ),  # arm filters, backref
        # A recursive loop anywhere puts the NFA under the depth guard, and
        # the counted form is refused for all of it,
        ("(?:a|a{2,3})+b", 0, 0, 0, 0, 0),
        # ... unless the loop is walked as one, which needs no guard.
        ("(?i)k{2,4}(?:ab|cd)*z", 1, 0, 0, 0, 0),
        # Fixed runs. 36 copies of one class: the first 21 start a run of
        # 16 or more. 21 literal bytes: the first 6. `x`, 36 hex digits,
        # `y`: 23. Four classes in turn: too many for the vectors, so 32
        # states are asked for, and 5 of 36 start that many.
        ("[a-c]{36}(?:x{1}|y)", 0, 0, 0, 0, 21),
        ("(?:[ab][cd][ef][gh]){9}(?:x{1}|y)", 0, 0, 0, 5, 0),
        ("(\\w+) the quick brown fox (\\d+)", 0, 0, 6, 0, 0),
        ("x[0-9a-f]{36}y", 0, 0, 0, 0, 23),
        # A run stops where a counted chain starts: 16 `x`, then `a{2,5}`.
        # And a stretch of one byte inside a longer mixed run is still
        # compared as bytes: `[xy]`, then 20 `a`.
        ("x{16}a{2,5}b", 1, 1, 0, 0, 0),
        ("[xy]a{20}(?:b{1}|c)", 0, 5, 0, 0, 1),
        # 34 states, `.` and a byte in turn.
        ("(?:a.){17}(?:b{1}|c)", 0, 0, 0, 0, 19),
        # Not one loop: the greediness changes on the way; the two classes
        # share a bitmap, one of them negated; an inner arm goes on to `d`,
        # or a skip to `c`, where the other copies do not.
        ("a?a?a??b", 1, 0, 0, 0, 0),
        ("x[^ab]?[ab]?[ab]?y", 1, 0, 0, 0, 0),
        ("(?:a(?:a{1}|c))?d", 0, 0, 0, 0, 0),
        ("(?:aa?c)?d", 0, 0, 0, 0, 0),
        ("(?:aa?)?d", 1, 0, 0, 0, 0),
        # Exits a loop's giveback can use, or not: a negated class, a byte
        # the body eats too, two ways to one state.
        ("(x)a*[^b]", 0, 0, 0, 0, 0),
        ("(x)[a-c]*b", 0, 0, 0, 0, 0),
        ("(x)a*(?:|\\b)b", 0, 0, 0, 0, 0),
        # An arm of the alternation is walked up to a state of the chain.
        ("(?m)\\A(?:A{1}|a)a+\\z", 0, 0, 0, 0, 0),
        ("(?:(?>ab|a)c)*(?:(?:a-)*b)*", 0, 0, 0, 0, 0),
        ("(?:[ab][cd]){12}(?:x{1}|y)", 0, 0, 0, 0, 9),
    ]
    var total = 0
    for i in range(len(cases)):
        var nfa = _nfa(cases[i][0])
        var cyc = split_cycle_flags(nfa)
        var guarded = sbt_depth_plan(nfa, cyc).needs_guard
        var got = _check_state_plan(nfa, guarded, cases[i][0])
        assert_equal(got[0], cases[i][1], cases[i][0])
        comptime if HAS_FAST_BYTE_SHUFFLE:
            assert_equal(got[1], cases[i][2], cases[i][0])
        assert_equal(got[2], cases[i][3], cases[i][0])
        comptime if HAS_FAST_BYTE_SHUFFLE:
            assert_equal(got[3], cases[i][4], cases[i][0])
            assert_equal(got[4], cases[i][5], cases[i][0])
        total += _check_state_plan(nfa, False, cases[i][0])[0]
    # With the guard lifted the guarded pattern shows its chain too.
    assert_equal(total, 12)


def test_required_run_from_any_state() raises:
    # The stretch of identical bodies behind a state, whichever state of
    # it was asked first: the plan asks where the walk goes, and two arms
    # can lead into one stretch.
    for p in ["[xy]a{4}b", "(?:xa|a)a{3}b", "[ab]{3}[^ab]{2}a"]:
        var nfa = _nfa(p)
        var n = len(nfa.states)
        for backwards in [False, True]:
            var runs = List[Int](length=n, fill=0)
            var ends = List[Int](length=n, fill=0)
            for i in range(n):
                var s = n - 1 - i if backwards else i
                if not nfa.states[s].kind.is_consuming():
                    continue
                _sbt_required_run(nfa, s, runs, ends)
                var want = 0
                var at = s
                while nfa.states[at].kind == nfa.states[s].kind and _same_set(
                    _state_bytes(nfa, at), _state_bytes(nfa, s)
                ):
                    want += 1
                    at = nfa.states[at].out1
                assert_equal(runs[s], want, p)
                assert_equal(ends[s], at, p)


def test_which_loops_keep_a_memo_row() raises:
    # (pattern, single-byte loops, those inside a general loop, rows, rows
    # that one attempt can use again). A row says "the exit fails here" to
    # whoever asks, so a loop has none when its way on reads a capture, in
    # a lookaround on the way too; nor when the exit cannot fail, nor a
    # greedy one inside a general loop.
    for c in [
        ("a*bc", 1, 0, 1, 0),
        ("a*$", 1, 0, 0, 0),
        ("(a)b*cd", 1, 0, 1, 0),
        ("(a)b*cd\\1", 1, 0, 0, 0),
        ("(a)b*cd(?=e\\1)f", 1, 0, 0, 0),
        ("(a)\\1b*cd", 1, 0, 1, 0),
        ("(a)b*(?:cd|e\\1)", 1, 0, 0, 0),
        ("(a)(?=b*cd)\\1", 1, 0, 1, 0),
        ("(?:a*b|c)*d", 1, 1, 0, 0),
        ("(?:a*b|c)*?d", 1, 1, 0, 0),
        ("(?:a*?b|c)*d", 1, 1, 1, 1),
        ("a*b(?:cd|e)*f", 1, 0, 1, 0),
        ("(?:cd|e)*a*b", 1, 0, 1, 1),
        ("(?:(?=a*b)c|d)*e", 1, 0, 1, 1),
    ]:
        var nfa = _nfa(c[0])
        var cyc = split_cycle_flags(nfa)
        var guarded = sbt_depth_plan(nfa, cyc).needs_guard
        var plan = sbt_state_plan(nfa, cyc, guarded)
        var loops = 0
        var round = 0
        var rows = 0
        var again = 0
        for s in range(len(nfa.states)):
            var info = sbt_info_at(
                plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE)
            )
            loops += Int(info.simple_loop or info.simple_lazy)
            round += Int(info.loop_round)
            rows += Int(info.loop_row >= 0)
            again += Int(info.loop_again)
            assert_equal(info.loop_rows, c[3], c[0])
            assert_equal(info.loops_again, c[4], c[0])
        assert_equal(loops, c[1], c[0])
        assert_equal(round, c[2], c[0])
        assert_equal(rows, c[3], c[0])
        # A set tries a pattern with a lookaround from many starts, so all
        # its rows serve again there; `loops_again` does not count that.
        assert_equal(again, c[3] if "(?=" in c[0] else c[4], c[0])


def _assert_unpacks(nfa: NFA, what: String) raises:
    var bytes = nfa_pack(nfa)
    var got = nfa_unpack(
        bytes.unsafe_ptr().unsafe_origin_cast[ImmStaticOrigin]()
    )
    # The pointer keeps nothing alive.
    _ = bytes
    assert_equal(len(got.states), len(nfa.states), what)
    for i in range(len(nfa.states)):
        ref a = nfa.states[i]
        ref b = got.states[i]
        assert_equal(b.kind, a.kind, what)
        assert_equal(b.char_value, a.char_value, what)
        assert_equal(b.charset_index, a.charset_index, what)
        assert_equal(b.out1, a.out1, what)
        assert_equal(b.out2, a.out2, what)
        assert_equal(b.greedy, a.greedy, what)
        assert_equal(b.save_slot, a.save_slot, what)
        assert_equal(b.anchor_type.code(), a.anchor_type.code(), what)
        assert_equal(b.sub_start, a.sub_start, what)
        assert_equal(b.negated, a.negated, what)
        assert_equal(b.lookbehind_len, a.lookbehind_len, what)
        assert_equal(b.lookbehind_max, a.lookbehind_max, what)
        assert_equal(b.backref_group, a.backref_group, what)
        assert_equal(b.icase, a.icase, what)
        assert_equal(b.icase_unicode, a.icase_unicode, what)
        assert_equal(b.report_id, a.report_id, what)
    assert_equal(len(got.charsets), len(nfa.charsets), what)
    for i in range(len(nfa.charsets)):
        assert_equal(_ranges(got, i), _ranges(nfa, i), what)
        assert_equal(got.charsets[i].negated, nfa.charsets[i].negated, what)
        assert_equal(
            got.charsets[i].bitmap_valid, nfa.charsets[i].bitmap_valid, what
        )
        assert_true(got.charsets[i].bitmap == nfa.charsets[i].bitmap, what)
    assert_equal(got.start, nfa.start, what)
    assert_equal(got.group_count, nfa.group_count, what)
    assert_equal(got.hidden_slots, nfa.hidden_slots, what)
    assert_equal(
        got.start_after_leading_anchor, nfa.start_after_leading_anchor, what
    )
    assert_equal(got.start_anchor.code(), nfa.start_anchor.code(), what)
    assert_equal(got.has_lazy, nfa.has_lazy, what)
    assert_equal(got.can_use_dfa, nfa.can_use_dfa, what)
    assert_equal(got.has_word_boundary, nfa.has_word_boundary, what)
    assert_equal(got.is_unicode, nfa.is_unicode, what)
    assert_equal(got.byte_part, nfa.byte_part, what)
    assert_equal(got.pattern_starts, nfa.pattern_starts, what)
    assert_equal(got.confirm_ids, nfa.confirm_ids, what)
    assert_equal(got.pattern_unicode, nfa.pattern_unicode, what)


def test_an_nfa_comes_back_from_its_bytes() raises:
    # `runtime_nfa`: every engine that runs on the NFA as data reads it.
    for p in [
        "",
        "^ab*?[^c-e]$",
        "(?m)^\\bx\\B(.)$",
        "(?<=ab|c)(x)(?!y)(?<!z)(?=w)",
        "(?i)(a)\\1(?-i:\\1)",
        "(?iu)(é+)\\1[^ß-ÿ]",
        "(?u)a.(?-u:\\xff)",
        "(?>a|ab)+c",
        "(a)?(?(1)b|c)",
        "(*UTF8)(*UCP)\\b{start}\\w",
    ]:
        _assert_unpacks(_nfa(p), p)
    _assert_unpacks(build_union_nfa(["a(?=b)c", "(?u)é.", "\\bx+$"]), "a union")


def test_equal_classes_are_built_once() raises:
    # `_class_again`: the second of two equal classes is a copy of the
    # first one's states, wherever the first one's outs lead by then.
    var one = _nfa("(?u)[α-ωà-é]")
    # An empty state for the `(?u)`, one for MATCH, the class.
    var width = len(one.states) - 2
    var two = _nfa("(?u)[α-ωà-é]*x[α-ωà-é]")
    assert_equal(len(two.states), 1 + 2 * width + 3)
    var texts: List[String] = ["x", "xα", "αéxω", "αx", "axé", "xa", "éxωx"]
    var whole = [False, True, True, False, False, False, False]
    var vm = PikeVM[0](two.copy())
    var bufs = _VMBuffers(len(two.states), 0)
    for i in range(len(texts)):
        var r = vm._execute_with_bufs(
            texts[i].as_bytes(), 0, bufs, unanchored=False
        )
        assert_equal(
            r.matched and r.end == texts[i].byte_length(), whole[i], texts[i]
        )
    # One entry in the pool per set, at the parser's and the builder's.
    assert_equal(len(two.charsets), len(one.charsets))
    assert_equal(len(_nfa("[ab]x[ab]\\d\\d[ab]").charsets), 2)
    # Under other flags it is another class.
    assert_true(len(_nfa("(?u)[α-β](?i:[α-β])").charsets) > 1)


def _reachable_loops(nfa: NFA) -> Int:
    """SPLITs over one consuming state that the walk can get to."""
    var seen = List[Bool](length=len(nfa.states), fill=False)
    var stack: List[Int] = [nfa.start]
    var n = 0
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or seen[s]:
            continue
        seen[s] = True
        ref st = nfa.states[s]
        stack.append(st.out1)
        stack.append(st.out2)
        if st.kind == NFAStateKind.split:
            if _sbt_is_simple_body(nfa, s, st.out1) or _sbt_is_simple_body(
                nfa, s, st.out2
            ):
                n += 1
    return n


def test_two_loops_in_a_row_are_one() raises:
    """`_merge_loops`: every pair of loops finds what it finds with a group
    between them, which keeps the two apart."""
    var bodies: List[String] = ["a", ".", "[^a]"]
    var quants: List[String] = ["*", "+", "*?", "+?"]
    var texts: List[String] = [""]
    var at = 0
    while len(texts) < 1 + 2 + 4 + 8:
        for c in "ab".codepoint_slices():
            texts.append(texts[at] + c)
        at += 1
    var bufs = _VMBuffers(64, 2)
    var one = 0
    for x in bodies:
        for y in bodies:
            for q in quants:
                for r in quants:
                    for tail in ["", "b"]:
                        var head = x + q
                        var rest = y + r + String(tail)
                        var merged = _nfa(head + rest)
                        var loops = _reachable_loops(merged)
                        assert_true(loops == 1 or loops == 2)
                        one += 2 - loops
                        var a = PikeVM[0](merged^)
                        var b = PikeVM[2](_nfa(head + "()" + rest))
                        for t in texts:
                            var m = a.search_with_bufs(t, bufs)
                            var w = b.search_with_bufs(t, bufs)
                            assert_equal(m.start, w.start, head + rest)
                            assert_equal(m.end, w.end, head + rest)
    # Of the 16 pairs of quantifiers 14 over one class, 12 with the smaller
    # class first and 6 with it behind; twice, for the two tails.
    assert_equal(one, 2 * (3 * 14 + 12 + 6))


def _inner(pattern: String) raises -> Tuple[Int, Int]:
    """The gap in front of the required literal `foo`, (-9, -9) for none."""
    var nfa = _nfa(pattern)
    var lit = extract_inner_literal(nfa, split_cycle_flags(nfa))
    if not lit.valid:
        return (-9, -9)
    assert_equal(String(StringSpan(unsafe_from_utf8=lit.bytes)), "foo")
    return (lit.min_offset, lit.max_offset)


def test_inner_literal_behind_options_and_alternations() raises:
    """How far a required literal can lie behind the start. Options in a row
    are one alternation each, not one inside the other: thirteen of them went
    past the depth that the walk resolves, and ten rounds of a loop between
    two words took 25 s of a build."""
    assert_equal(_inner("xa?b?c?d?e?f?g?h?i?j?k?l?m?foo"), (1, 14))
    assert_equal(_inner("[xy]a??b??foo"), (1, 3))
    assert_equal(_inner("[xy](?:a|b(?:c|d(?:e|f(?:gh|i))))foo"), (2, 6))
    assert_equal(_inner("[xy](?:(?:a{1}|b)*c|(?>a|ab))foo"), (2, -1))
    assert_equal(_inner("[xy](?:(\\d)\\1|(?=a)a)foo"), (2, -1))
    assert_equal(
        _inner(
            "[xy](?:Wats(?:\\s*.+\\s*){0,10}Holm|Holm(?:\\s*.+\\s*){0,10}Wats)"
            "foo"
        ),
        (9, -1),
    )
    # What takes nothing or an unknown number of bytes on the way there.
    assert_equal(_inner("[xy]-\\b(?=f)foo"), (2, 2))
    assert_equal(_inner("([xy])(?:)(?>ab|a)(?>b)\\1(?i)foo[ab]"), (3, -1))
    # The rarest run, of two bytes at least.
    assert_equal(_inner("[xy]e[ab]foo[ab]ee"), (3, 3))
    assert_equal(_inner("[xy](?:(?:a{1}|b)+|c)foo"), (-9, -9))
    assert_equal(_inner("[xy]a{600}foo"), (-9, -9))
    # A loop over an alternation has no single way on, and twenty of them in a
    # row are more than _INNER_MAX_WORK.
    assert_equal(_inner("[xy](?:a|bc)?(?:d|ef)+foo"), (-9, -9))
    assert_equal(_inner("[xy]" + "(?:a|bc)" * 20 + "foo"), (-9, -9))
    # The loop goes on in the copy of the pattern that has group 2 as well,
    # and there it ends in `aa`; an empty round leads to the exit itself.
    assert_equal(_inner("(a)?(?:(?(1)bb|cc)(a)?)*?(?(2)aa|foo)"), (-9, -9))
    assert_equal(_inner("[xy](?:a*b*)*foo"), (1, -1))
    assert_equal(_inner("(?:(?(1)bb|cc)(a)?)*?(?(1)aa|foo)"), (-9, -9))


def test_literals_that_a_branch_begins_with() raises:
    """`extract_alt_prefix`: at most eight bytes of each, with the bit that
    they are compared without (`b/2` is a `b` or a `` ` ``)."""
    var none = String()
    for pattern, want in [
        ("(?:cat|do[gt]|(fi)sh)x", "catx do fishx"),
        ("(?i)(?:a1-|bc)\\d", "a/32 1- b/32 c/32"),
        ("(?:abcdefghij|kl+)m", "abcdefgh kl"),
        # Two arms of one length that differ in a bit at each place.
        ("(?:ab|cd)(?:e{1}|g)x", "abg/2 x cdg/2 x"),
        ("(?:ab|cd)(?:pq|rs)x", "abr/2 s/2 x cdr/2 s/2 x"),
        # ...in more than one, and none beside a byte.
        ("(?:ab|cd)(?:a{1}|b)x", "ab cd"),
        ("(?:ab|cd)(?:e{1}|[xy])x", "ab cd"),
        # The whole pattern, one byte, a loop, an anchor, one branch, many.
        ("ab|cd", none),
        ("(?:a|bcd)\\d", none),
        ("(?:ab|cd)*x", none),
        ("(?:^ab|cd)x", none),
        ("abc\\d", none),
        ("(?:ab" + "|cd" * 8 + ")\\d", none),
        ("(?:ab" + "|cd" * 90 + ")\\d", none),
    ]:
        var alt = extract_alt_prefix(_nfa(pattern))
        var got = String()
        for i in range(len(alt.lits) if alt.valid else 0):
            for k in range(len(alt.lits[i])):
                got += chr(alt.lits[i][k])
                if alt.fold[i][k] != 0:
                    got += String("/", alt.fold[i][k], " ")
            got += " "
        got = String(got.replace("  ", " ").strip())
        assert_equal(got, want, pattern)


def test_the_range_max_and_min_of_the_library() raises:
    for a in range(-3, 4):
        for b in range(-3, 4):
            assert_equal(raw.max(a, b), max(a, b))
            assert_equal(raw.min(a, b), min(a, b))
            var want = [i for i in range(a, b)]
            var got = List[Int]()
            for i in raw.range(a, b):
                got.append(i)
            assert_equal(got, want)
            for step in [-7, -2, -1, 1, 2, 3, 256]:
                want = [i for i in range(a, b, step)]
                got.clear()
                for i in raw.range(a, b, step):
                    got.append(i)
                assert_equal(got, want)
    var n = 0
    for i in raw.range(5):
        assert_equal(i, n)
        n += 1
    assert_equal(n, 5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
