"""Exact backreferences and lookaround inside pattern sets (phase 7 of
MULTIPATTERN_PLAN.md) — the thing Hyperscan cannot do.

Hyperscan rejects both constructs outright; its answers are
`HS_FLAG_PREFILTER` (a superset you confirm yourself) or the separate
Chimera library (Hyperscan bolted to libpcre). emberregex already ships
exact engines for both, so it can do the whole job in one library:

1. **Widen.** Rewrite the pattern into a SUPERSET the set engines can
   actually run — `prefilter_ast` below. Every real match still ends
   where the superset says it might, so no report can be lost.
2. **Confirm.** For each candidate report, re-run the ORIGINAL pattern
   on the exact specialized backtracker (backtrack.mojo), which does
   handle backreferences and lookaround, and keep the report only if a
   real match ends exactly there.

The widening rules, and why each is a superset:

- **Lookaround** (`(?=X)`, `(?!X)`, `(?<=X)`, `(?<!X)`) is zero-width and
  purely restrictive, so DELETING it can only admit more strings.
- **A backreference** `\\k` matches whatever group k captured, and that
  text is by construction a member of group k's own language. Replacing
  `\\k` with a non-capturing COPY of group k's body is therefore a
  superset — and a far tighter one than "any bytes", which is what makes
  the candidate stream small enough for confirmation to be cheap.

Confirmation needs a start to anchor at, which is what phase 5's
start-of-match provides: any real match ending at `end` is also a
superset match ending at `end`, so its start cannot precede the
superset's leftmost start. That bounds the attempts to the width of the
superset match rather than to the input.
"""

from std.collections import Array

from .ast import AST, ASTNode, ASTNodeKind
from .backtrack import (
    SBT_BUDGET,
    _sbt_try_match,
    sbt_depth_plan,
    sbt_stack_floor,
)
from .executor import heapbt_match, PikeVM, _VMBuffers
from .nfa import _build_static_nfa, _nfa_has_backref, NFA, split_cycle_flags


def _clone_subtree(mut ast: AST, node_idx: Int, depth: Int) -> Int:
    """Deep-copy a subtree into fresh pool slots; returns the new root.

    Capturing groups in the copy are demoted to non-capturing: the copy
    stands in for text that was already captured elsewhere, and a second
    writer to the same slot would corrupt it.
    """
    if node_idx < 0 or node_idx >= len(ast.nodes) or depth > 64:
        return -1
    var src_kind = ast.nodes[node_idx].kind
    var new_node = ASTNode(src_kind)
    new_node.char_value = ast.nodes[node_idx].char_value
    new_node.quantifier_min = ast.nodes[node_idx].quantifier_min
    new_node.quantifier_max = ast.nodes[node_idx].quantifier_max
    new_node.greedy = ast.nodes[node_idx].greedy
    new_node.group_index = -1  # demote
    new_node.charset_index = ast.nodes[node_idx].charset_index
    new_node.negated = ast.nodes[node_idx].negated
    new_node.anchor_type = ast.nodes[node_idx].anchor_type
    new_node.flags_val = ast.nodes[node_idx].flags_val

    var kids = List[Int]()
    for i in range(len(ast.nodes[node_idx].children)):
        kids.append(ast.nodes[node_idx].children[i])

    var new_idx = len(ast.nodes)
    ast.nodes.append(new_node^)
    var cloned = List[Int]()
    for k in kids:
        var c = _clone_subtree(ast, k, depth + 1)
        if c < 0:
            return -1
        cloned.append(c)
    ast.nodes[new_idx].children = cloned^
    return new_idx


def _find_group(ast: AST, group_index: Int) -> Int:
    """Node index of the capturing group with this 1-based index."""
    for i in range(len(ast.nodes)):
        if ast.nodes[i].kind == ASTNodeKind.group:
            if ast.nodes[i].group_index == group_index:
                return i
    return -1


def prefilter_ast(mut ast: AST, mut needs_confirm: Bool) -> Bool:
    """Widen `ast` in place into a superset the set engines can run.

    Sets `needs_confirm` when anything was widened — those patterns'
    reports are candidates until the exact engine agrees. Returns False
    when a backreference's group cannot be resolved, in which case the
    caller rejects the set rather than guess. On parsed input this never
    fires — the parser rejects forward references (`\\2(b)`) and every
    GROUP it emits has exactly one child — so it guards a hand-built AST,
    where the alternative is indexing the node pool at -1.
    """
    # The node pool grows while we walk it (cloning appends), so bound the
    # walk to the original nodes — clones contain no lookaround or
    # backreferences of their own, since those were already rewritten.
    var original = len(ast.nodes)
    for i in range(original):
        var kind = ast.nodes[i].kind
        match kind:
            case .lookahead | .lookbehind:
                # Zero-width and purely restrictive: dropping it widens.
                # An empty CONCAT is what the NFA builder turns into epsilon.
                ast.nodes[i].kind = ASTNodeKind.concat
                ast.nodes[i].children = List[Int]()
                needs_confirm = True
            case .backreference:
                var g = _find_group(ast, ast.nodes[i].group_index)
                if g < 0 or len(ast.nodes[g].children) == 0:
                    return False
                var body = ast.nodes[g].children[0]
                var copy = _clone_subtree(ast, body, 0)
                if copy < 0:
                    return False
                # Become a non-capturing group wrapping the copy.
                ast.nodes[i].kind = ASTNodeKind.group
                ast.nodes[i].group_index = -1
                var kids = List[Int]()
                kids.append(copy)
                ast.nodes[i].children = kids^
                needs_confirm = True
            case _:
                pass
    return True


# --- Confirmation -----------------------------------------------------------


def confirm_guarded[pattern: String]() -> Bool:
    """Comptime: does the exact walk of `pattern` carry a stack guard,
    i.e. does `confirm_span` need the thread's stack bounds? The same
    decl-level applies as in `confirm_span`, so this hits their cache
    entries."""
    comptime nfa = _build_static_nfa(pattern)
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    return plan.needs_guard


@always_inline
def confirm_span[
    origin: Origin, //, pattern: String
](
    input: Span[Byte, origin],
    leftmost: Int,
    end: Int,
    stack_lo: Int = 0,
    stack_hi: Int = 0,
) -> Int:
    """The LEFTMOST start of a match of the EXACT pattern ending exactly
    at `end`, or -1 when it has none.

    `stack_lo` / `stack_hi` are the caller's cached `sbt_stack_bounds()`
    (0 = not asked yet); see `confirm_guarded`.

    Tries every start in `[leftmost, end]`, in order, on the specialized
    backtracker, which is the engine that actually implements
    backreferences and lookaround. `anchored_end` makes MATCH accept only
    at the end of the slice, so a match is found iff it ends exactly at
    `end` — it cannot be checked after the fact, because a leftmost-first
    engine may prefer a shorter alternative.

    The start is returned rather than a yes/no because the superset's
    leftmost start is only a lower bound on the real one: `(\\w+)\\1`
    widens to `\\w+\\w+`, whose match ending at 5 in "aabab" starts at 0
    while the real one ("abab") starts at 1. `scan_som`, `scan_spans` and
    `min_length` all read the start, so the candidate's has to be replaced
    by the confirmed one.

    `leftmost` comes from the superset's start-of-match, and no real
    match can start before it (the real match IS a superset match), so
    the loop is bounded by the superset match width rather than by the
    input. The engine sees the FULL input with `end_at` pinning the end,
    because truncating to `[0, end)` would hide the right-hand context a
    lookahead asserts about — that was a real bug before this note.

    Two policies, by what the pattern carries (the same split as the
    single-pattern engine's `_sbt_run`):

    - **backreference** — the confirm is EXACT. It runs unbudgeted, like
      Python and PCRE (the exponential worst case is inherent to
      backreferences), and when the specialized walk's stack guard trips
      it continues on the heap-stack backtracker (`heapbt_match`) over
      the materialized NFA, with the same start and the same end pin.
      The Pike VM cannot execute a BACKREF, so before this the only
      alternative was to keep the candidate — a superset report that a
      long enough input (`(x|y)(?:ab|c)+\\1` over 100k iterations) turned
      into a false positive.
    - **lookaround only** — budgeted (`SBT_BUDGET` per start), and when
      a start exhausts it the rest of the candidate is decided by the Pike
      VM (`_confirm_pike_continue`): one pass over `[start, end]`, the
      lookaround bodies by its bounded nested simulation. Still exact.
      Before the Pike VM could do that, the candidate was KEPT here with
      the superset's start, which turned a pathological pattern into
      false reports: `(a+)+(?!y)[xy]` matched "aaaaaaaaaaaaaaaaaaaay".
    """
    # The EXACT (un-widened) NFA of the pattern, re-derived through the
    # memoized comptime call the backtracker's own instantiations use, so
    # the pattern string — not a printed NFA — names every specialization.
    comptime nfa = _build_static_nfa(pattern)
    # Decl-level applies: the plan (and the cycle pass it needs) run once
    # per pattern and hit the same cache entries the walker's own `PLAN`
    # and the single-pattern engine fill (see `sbt_depth_plan`).
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    comptime NS = 2 if nfa.group_count <= 0 else 2 * nfa.group_count
    comptime unbudgeted = _nfa_has_backref(nfa)
    var lo = leftmost if leftmost >= 0 else 0
    # Once per candidate, not once per start: every attempt below runs
    # from this frame, so the floor is the same, and on Linux the query
    # behind an uncached floor (`pthread_getattr_np`) reads
    # /proc/self/maps. Inside the loop it cost one such read per byte of
    # the superset match; `_confirm` now also hands in the bounds it
    # asked for once per scan, which leaves two compares here.
    var stack_floor = sbt_stack_floor[plan.needs_guard](stack_lo, stack_hi)
    for s in range(lo, end + 1):
        var slots = Array[Int, NS](fill=-1)
        var budget: Int
        comptime if unbudgeted:
            budget = Int.max
        else:
            budget = SBT_BUDGET
        # Full input, not a slice: `end_at` pins the match end while
        # lookahead and anchors still see the real surrounding text.
        var r = _sbt_try_match[
            pattern=pattern,
            state_idx=nfa.start,
            num_slots=NS,
            anchored_end=True,
            memo_on=False,
            # No memo: a confirm NFA carries exactly the lookaround and
            # backreferences memoization is unsound for.
        ](
            input,
            s,
            slots,
            budget,
            memo_addr=0,
            stack_floor=stack_floor,
            end_at=end,
        )
        if budget < 0:
            comptime if unbudgeted:
                # Only the stack guard can get here (the budget is MAX):
                # finish this start on the heap-stack backtracker, same
                # end pin. Every SAVE on the unwind restored its slot,
                # so `slots` are as this attempt found them.
                r = _confirm_stack_continue[pattern=pattern, NS=NS](
                    input, s, slots, end
                )
            else:
                # Starts before `s` are decided (no match); the Pike VM
                # takes the rest in one pass.
                return _confirm_pike_continue[pattern=pattern](input, s, end)
        if r >= 0:
            return s
    return -1


@no_inline
def _confirm_stack_continue[
    origin: Origin, //, pattern: String, NS: Int
](
    input: Span[Byte, origin],
    start: Int,
    mut slots: Array[Int, NS],
    end: Int,
) -> Int:
    """Finish one backreference confirm attempt on the heap-stack
    backtracker after the specialized walk's stack guard tripped: the
    exact NFA, anchored at `start`, MATCH accepting only at `end`. One
    out-of-line instantiation per pattern, elaborated only for patterns
    that carry a BACKREF (`confirm_span` names it under `comptime if
    unbudgeted`)."""
    comptime nfa = _build_static_nfa(pattern)
    var rt = materialize[nfa]()
    return heapbt_match[num_slots=NS](
        rt, input, nfa.start, start, slots, anchored_end=True, end_at=end
    )


@no_inline
def _confirm_pike_continue[
    origin: Origin, //, pattern: String
](input: Span[Byte, origin], start: Int, end: Int) -> Int:
    """Finish a lookaround confirm on the Pike VM after the specialized
    walk ran out of budget (or stack) at `start`: the leftmost start in
    `[start, end]` of a match of the exact pattern ending exactly at
    `end`, or -1.

    One unanchored pass with the end pinned. A fresh thread is seeded at
    every position at the lowest priority, so the thread lists stay in
    ascending start order and a state belongs to the leftmost start that
    reaches it; the first thread at MATCH when the pass stops at `end` is
    therefore the leftmost start. The full input stays visible to anchors
    and lookahead. One out-of-line instantiation per pattern, elaborated
    only for lookaround-only patterns (`confirm_span` names it under
    `comptime if not unbudgeted`)."""
    comptime nfa = _build_static_nfa(pattern)
    comptime VS = 2 * nfa.group_count
    var rt = materialize[nfa]()
    var num_states = len(rt.states)
    var vm = PikeVM[VS](rt^)
    var bufs = _VMBuffers(num_states, VS)
    var r = vm._execute_with_bufs(
        input, start, bufs, unanchored=True, end_at=end
    )
    return r.start if r.matched else -1
