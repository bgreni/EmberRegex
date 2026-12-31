"""Union NFA construction for multi-pattern sets (RegexSet).

Each pattern is parsed independently (inline flags stay per-pattern),
captures are demoted to non-capturing, and the resulting fragments are
spliced into one shared state pool under a SPLIT chain. Each pattern's
MATCH state is tagged with its pattern id via NFAState.report_id, which
the set engines read to emit (id, end) reports.

Set semantics contract (Hyperscan's *reporting model*):
- report (id, end) for every position where some match of pattern `id`
  ends, regardless of start;
- duplicates at the same (id, end) collapse;
- reports are ordered by nondecreasing end, ties by ascending id;
- unanchored by default; anchors inside patterns are honored;
- vacuous patterns (matching the empty buffer) are rejected at build
  time unless allow_empty is set.

Anchor semantics stay this library's Python-aligned ones, NOT PCRE's:
`$` holds strictly at end of input (no before-trailing-newline match)
and `(?m)^` holds after any newline including one that ends the buffer.
Every set lane agrees with the tagged Pike reference on this.

Backreferences and lookaround cannot run on the shared-pool engines. A
pattern with one goes into the union widened, and its reports are confirmed
(set_prefilter.mojo).
"""

from .raw import range
from .ast import AST, ASTNodeKind, AnchorKind
from .choices import _min_match_len
from .set_approx import approx_nfa, splice_nfa
from .set_prefilter import prefilter_ast, widened_constructs
from .set_semantics import EXT_EDIT_DISTANCE, EXT_HAMMING_DISTANCE, ext_of
from .nfa import NFA, NFAState, NFAStateKind, _build_fragment, build_nfa
from .parser import parse


def _demote_captures(mut ast: AST):
    """Turn every capturing group into a non-capturing one.

    Sets do not report captures, and per-pattern SAVE slots would collide
    in the shared pool. A group a conditional tests keeps its SAVEs: they
    set the condition (`_lower_conditionals`), and no set engine reads a
    slot.
    """
    var nodes = ast.nodes.unsafe_ptr()
    for i in range(len(ast.nodes)):
        ref node = nodes[unsafe_offset=i]
        if (
            node.kind == ASTNodeKind.group
            and node.group_index not in ast.cond_groups
        ):
            node.group_index = -1


def _empty_buffer_error(
    patterns: List[String], i: Int, widened: Bool
) raises -> Error:
    """Pattern `i` matches the empty buffer. When its automaton is the
    widened one, that can be the whole reason (`(?mR)^` and `(?=a)` have
    nothing left), so the message names what was left out."""
    if not widened:
        return Error(
            "pattern "
            + String(i)
            + " matches the empty buffer (set allow_empty to permit)"
        )
    return Error(
        "pattern "
        + String(i)
        + " matches the empty buffer without its "
        + widened_constructs(_parse_pattern(patterns, i))
        + ", which the set engines leave out and check afterwards (set"
        " allow_empty to permit)"
    )


def matches_empty_buffer(nfa: NFA, start: Int) -> Bool:
    """True if MATCH is reachable from `start` on an empty buffer.

    Epsilon-only DFS: SPLIT and SAVE pass through; anchors resolve at
    position 0 of empty input (BOL/BOL_MULTILINE/EOL/EOL_MULTILINE hold,
    \\B holds, \\b fails); consuming states end the path.
    """
    var seen = List[Int](length=len(nfa.states), fill=0)
    return _matches_empty(nfa, start, seen, 1)


def _matches_empty(
    nfa: NFA, start: Int, mut seen: List[Int], mark: Int
) -> Bool:
    """`matches_empty_buffer` over a visited list the caller owns: one
    entry per state, `seen[s] == mark` meaning "visited by THIS walk".

    The union builder asks once per pattern, and a fresh visited list
    there is one fill of the whole union so far per pattern — quadratic
    in the set (measured in the comptime interpreter: 21 s of the 32 s a
    1000-literal union took, 1.3 s of 4.1 s at 250). It keeps one list,
    grows it with the pool and passes a new `mark` per pattern instead.
    """
    var num_states = len(nfa.states)
    var states = nfa.states.unsafe_ptr()
    var visited = seen.unsafe_ptr()
    var stack: List[Int] = [start]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= num_states or visited[unsafe_offset=s] == mark:
            continue
        visited[unsafe_offset=s] = mark
        ref st = states[unsafe_offset=s]
        match st.kind:
            case .match:
                return True
            case .split:
                stack.append(st.out1)
                stack.append(st.out2)
            case .save:
                stack.append(st.out1)
            case .anchor:
                match st.anchor_type:
                    case .word_boundary | .word_start | .word_end:
                        pass  # not in an empty input
                    case .word_boundary_u | .word_start_u | .word_end_u:
                        pass
                    case _:
                        stack.append(st.out1)
            case _:
                pass
        # CHAR/CHARSET/ANY/BACKREF consume — path cannot match empty
    return False


def _grow_seen(mut seen: List[Int], n: Int):
    """Extend a `_matches_empty` visited list to `n` states (0 is never a
    mark: marks start at 1)."""
    var had = len(seen)
    seen.resize(unsafe_uninit_length=n)
    var p = seen.unsafe_ptr()
    for i in range(had, n):
        p[unsafe_offset=i] = 0


def _union_any_unicode(nfa: NFA) -> Bool:
    """Comptime: does any pattern in this union use UTF-8 mode?"""
    for i in range(len(nfa.pattern_unicode)):
        if nfa.pattern_unicode[i]:
            return True
    return False


def build_union_nfa(
    patterns: List[String],
    allow_empty: Bool = False,
    ext: List[Int] = List[Int](),
) raises -> NFA:
    """Build one tagged union NFA from a list of patterns.

    Each pattern's MATCH state carries report_id = its index in
    `patterns`. Duplicate patterns get distinct MATCH states (distinct
    ids). The SPLIT chain is built so lower ids sit on higher-priority
    arms, matching the ties-ascending-id report order.
    """
    var sel = List[Int]()
    for i in range(len(patterns)):
        sel.append(i)
    return build_union_subset_nfa(patterns, sel, allow_empty, ext)


def _parse_pattern(patterns: List[String], i: Int) raises -> AST:
    """Parse one pattern, tagging any error with the pattern's index and
    text — a comptime abort gives no source mapping to the list element,
    so the message must carry it."""
    try:
        return parse(patterns[i])
    except e:
        raise Error(String("pattern ", i, " ('", patterns[i], "'): ", e))


def _open_byte_part(
    mut nfa: NFA, id: Int, start: Int, widened: Bool, mut confirm: List[Int]
):
    """Lifts the gate at character boundaries (`pattern_unicode`) from
    pattern `id`, just built at `start`, if it is in UTF-8 mode with a part
    in byte mode (`nfa.byte_part`): its matches may end inside a character.
    Only the empty ones may not, and an end does not say which those are, so
    a pattern that can match empty has its reports confirmed, as a widened
    one has (`confirm_last_start`, set_prefilter.mojo)."""
    if not (nfa.byte_part and nfa.pattern_unicode[id]):
        return
    nfa.pattern_unicode[id] = False
    if not widened and _min_match_len(nfa, 1, start) == 0:
        confirm.append(id)


def build_union_subset_nfa(
    patterns: List[String],
    sel: List[Int],
    allow_empty: Bool = False,
    ext: List[Int] = List[Int](),
    out nfa: NFA,
) raises:
    """Union NFA over the `sel` subset of `patterns`, tagged with the
    ORIGINAL pattern ids.

    The Rose lane splits a set into a literal-factor group and a residual
    group; the residual engine must still report the ids the caller
    knows, so the subset builder tags `report_id = sel[j]` rather than
    the position within the subset.
    """
    if len(sel) == 0:
        raise Error("RegexSet: empty pattern list")

    nfa = NFA()
    nfa.group_count = 0
    nfa.pattern_unicode = List[Bool](length=len(patterns), fill=False)
    var starts = List[Int]()
    var confirm = List[Int]()
    # Visited list of the per-pattern vacuity check and the mark of the
    # pattern being built (see `_matches_empty`).
    var seen = List[Int]()
    var seen_mark = 0

    for j in range(len(sel)):
        var i = sel[j]
        seen_mark += 1
        var ast = _parse_pattern(patterns, i)
        var widened = False
        prefilter_ast(ast, widened)
        if widened:
            confirm.append(i)
        _demote_captures(ast)
        var flags = ast.flags
        nfa.pattern_unicode[i] = flags.unicode()
        nfa.byte_part = False

        # Approximate matching replaces the pattern's automaton wholesale
        # (set_approx.mojo), so it is built standalone and spliced rather
        # than emitted into the shared pool fragment by fragment.
        var edit = ext_of(ext, i, EXT_EDIT_DISTANCE)
        var hamming = ext_of(ext, i, EXT_HAMMING_DISTANCE)
        if edit > 0 or hamming > 0:
            if edit > 0 and hamming > 0:
                raise Error(
                    "pattern "
                    + String(i)
                    + ": edit_distance and hamming_distance are mutually"
                    " exclusive"
                )
            if widened:
                # `approx_nfa` would accept the widened form, and the exact
                # confirm would then drop every match that used an edit.
                raise Error(
                    "pattern "
                    + String(i)
                    + ": approximate matching is not supported for a"
                    " pattern with "
                    + widened_constructs(_parse_pattern(patterns, i))
                )
            var base = build_nfa(ast^, flags)
            var byte_part = base.byte_part
            var k = edit if edit > 0 else hamming
            var approx = approx_nfa(base, k, hamming > 0)
            if len(approx.states) == 0:
                raise Error(
                    "pattern "
                    + String(i)
                    + ": approximate matching is not supported for this"
                    " pattern (word boundaries), or the layered automaton"
                    " would exceed APPROX_MAX_STATES"
                )
            var mark = len(nfa.states)
            var spliced = splice_nfa(nfa, approx)
            for si in range(mark, len(nfa.states)):
                if nfa.states[si].kind == NFAStateKind.match:
                    nfa.states[si].report_id = i
            if not allow_empty:
                _grow_seen(seen, len(nfa.states))
                if _matches_empty(nfa, spliced, seen, seen_mark):
                    raise Error(
                        "pattern "
                        + String(i)
                        + " matches the empty buffer at this edit distance"
                        " (set allow_empty to permit)"
                    )
            # One that can match empty keeps the gate: there is no exact
            # engine to ask which of its reports inside a character are.
            if byte_part and _min_match_len(nfa, 1, spliced) > 0:
                nfa.pattern_unicode[i] = False
            starts.append(spliced)
            continue

        # Conditionals are compiled away on a finished NFA, so such a
        # pattern is built standalone and spliced too.
        if len(ast.cond_groups) > 0:
            var lowered = build_nfa(ast^, flags)
            nfa.byte_part = lowered.byte_part
            var mark = len(nfa.states)
            var spliced = splice_nfa(nfa, lowered)
            for si in range(mark, len(nfa.states)):
                if nfa.states[si].kind == NFAStateKind.match:
                    nfa.states[si].report_id = i
            if not allow_empty:
                _grow_seen(seen, len(nfa.states))
                if _matches_empty(nfa, spliced, seen, seen_mark):
                    raise _empty_buffer_error(patterns, i, widened)
            _open_byte_part(nfa, i, spliced, widened, confirm)
            starts.append(spliced)
            continue

        # Splice this pattern's charset pool into the shared pool and
        # remap the AST's references. Only CHAR_CLASS nodes hold real
        # charset indices — SCOPED_FLAGS repurposes the field for its
        # remove-flags bits and must stay untouched.
        var cs_offset = len(nfa.charsets)
        for j in range(len(ast.charsets)):
            nfa.charsets.append(ast.charsets[j].copy())
        if len(ast.charsets) > 0:
            var nodes = ast.nodes.unsafe_ptr()
            for j in range(len(ast.nodes)):
                ref node = nodes[unsafe_offset=j]
                if node.kind == ASTNodeKind.char_class:
                    node.charset_index += cs_offset

        # `parse()` always sets a root (an empty pattern is an empty
        # CONCAT), so the bare-`AST()` shape build_nfa accepts cannot
        # arrive here.
        var frag = _build_fragment(nfa, ast, ast.root, flags)
        var match_idx = nfa.add_state(NFAState.match_state())
        nfa.states[match_idx].report_id = i
        nfa.patch(frag, match_idx)
        var frag_start = frag.start

        if not allow_empty:
            _grow_seen(seen, len(nfa.states))
            if _matches_empty(nfa, frag_start, seen, seen_mark):
                raise _empty_buffer_error(patterns, i, widened)
        _open_byte_part(nfa, i, frag_start, widened, confirm)
        starts.append(frag_start)
    nfa.byte_part = False

    # Per-pattern fragment entries, indexed by report id (sparse ids from a
    # subset build leave -1 holes). Start-of-match reads these.
    var max_id = 0
    for j in range(len(sel)):
        if sel[j] > max_id:
            max_id = sel[j]
    nfa.confirm_ids = confirm^
    nfa.pattern_starts = List[Int](fill=-1, length=max_id + 1)
    for j in range(len(sel)):
        nfa.pattern_starts[sel[j]] = starts[j]

    # The set lanes (set_dfa, set_reverse, set_bitnfa, set_rose, streaming)
    # resolve anchors with one bit of per-state context and cannot model a
    # word boundary, which needs both neighbours; such unions stay off the
    # DFA lanes exactly as before the single-pattern lanes learned `\b`.
    if nfa.has_word_boundary:
        nfa.can_use_dfa = False

    # Right-to-left SPLIT chain: out1 (higher priority) holds lower ids.
    var cur = starts[len(starts) - 1]
    for j in range(len(starts) - 2, -1, -1):
        cur = nfa.add_state(NFAState.split_state(starts[j], cur))
    nfa.start = cur
