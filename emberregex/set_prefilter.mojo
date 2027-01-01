"""Exact backreferences and lookaround inside pattern sets — the
thing Hyperscan cannot do.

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
  the candidate stream small enough for confirmation to be cheap. The
  copy compiles under the GROUP's flags, not those at the reference
  (`(?i:(a))\\1` repeats what was captured, "A" included), widened by
  case when the reference itself ignores case; and it drops the group's
  anchors, which held where the text was captured. A reference inside its
  own group stands for any run of what the group's leaves match.
- **A line anchor in CRLF mode** (`(?mR)^`, `(?mR)$`) is decided by the
  bytes on both sides, which no set automaton keeps. Zero-width and
  purely restrictive, so it is deleted like a lookaround.
- **`\\b` and `\\B` under UCP** are decided by the characters on both
  sides, of up to four bytes each. The same.
- **An atomic group** `(?>X)`, possessive quantifiers included, only
  forbids going back into X: `(?:X)` admits more.
- **A conditional** `(?(k)yes|no)` is regular, and in a pattern nothing
  else widens it stays: the union builder compiles it away exactly
  (`_lower_conditionals`). In a widened one it is `(?:yes|no)`: group k
  may have been in a lookaround that is gone, or captured between the
  group a copy was made of and the reference the copy stands for.

Confirmation needs a start to anchor at, which start-of-match
(set_reverse.mojo) provides: any real match ending at `end` is also a
superset match ending at `end`, so its start cannot precede the
superset's leftmost start. That bounds the attempts to the width of the
superset match rather than to the input.
"""

from std.collections import Array

from .raw import max, min, range, span_cut
from .ast import AST, ASTNode, ASTNodeKind, AnchorKind, AstAnchor
from .charset import CharSet
from .backtrack import (
    SBT_BUDGET,
    sbt_backref_bounded,
    SBT_WALK_STEPS,
    SbtLoopMemo,
    _SbtSt,
    _sbt_check_anchor,
    _sbt_nested_states,
    _sbt_try_match,
    sbt_depth_plan,
    sbt_stack_bounds,
    sbt_stack_floor,
)
from .executor import (
    hbt_memo_words,
    heapbt_match,
    heapbt_match_limited,
    PikeVM,
    _VMBuffers,
)
from .choices import _min_match_len
from .fallback import (
    SBT_HEAP_RETRY_BUDGET,
    SbtFallback,
    SbtMemo,
    sbt_backref_budget,
    sbt_backref_spent,
)
from .flags import RegexFlags
from .nfa import (
    _ast_nullable,
    _build_static_nfa,
    _nfa_has_backref,
    NFA,
    NFAStateKind,
    runtime_nfa,
    sbt_fallback,
    split_cycle_flags,
)
from .utf8 import inside_char, negate_ranges


comptime PREFILTER_COPY_MAX = 1024
"""Largest group body, in AST nodes, that a backreference copies. A copy
can hold copies (`(a)(\\1\\1)(\\2\\2)...` doubles at every group), so
past this the coarser `_leaf_run` stands in for the text."""


def _fold_level(flags: RegexFlags) -> Int:
    """How a backreference under `flags` compares: 0 exactly, 1 with ASCII
    case folded, 2 codepoint by codepoint under simple case folding."""
    if not flags.ignorecase():
        return 0
    return 2 if flags.unicode() else 1


def _scoped(flags: RegexFlags, add: Int, remove: Int) -> RegexFlags:
    """The flags inside a SCOPED_FLAGS node, as `_build_fragment` reads
    them."""
    return RegexFlags((flags.value | add) & ~remove)


def _with_flags(
    mut ast: AST, child: Int, have: RegexFlags, want: RegexFlags
) -> Int:
    """`child` compiled under `want` where the context has `have`: a
    SCOPED_FLAGS node, or `child` itself when they agree."""
    if have == want:
        return child
    return ast.add_node(
        ASTNode.scoped_flags(
            child,
            RegexFlags(want.value & ~have.value),
            RegexFlags(have.value & ~want.value),
        )
    )


def _fold_leaf(mut ast: AST, leaf: Int, flags: RegexFlags, fold: Int) -> Int:
    """`leaf` — a fresh copy of a LITERAL, DOT or CHAR_CLASS that `flags`
    apply to — turned into one that, compiled under `flags` plus
    IGNORECASE, matches everything equal to the original's text when a
    backreference compares at `fold` (1 or 2, see `_fold_level`).

    IGNORECASE alone does that for a literal and for the listed members
    of a class. It does not for a negated class (`[^a]` captures "A",
    which `(?i:\\1)` matches against "a") or, in UTF-8 mode, for what a
    shorthand contributes, which is never folded (`(?iu)(\\w)\\1` matches
    "k" and the Kelvin sign): those become a plain positive class."""
    if fold == 2 and not flags.unicode():
        # Codepoints compared over text captured byte by byte: the two
        # sides need not even have the same length (the Kelvin sign is
        # three bytes, "k" one). Any bytes.
        ast.nodes[leaf] = ASTNode(ASTNodeKind.dot)
        return _with_flags(
            ast,
            ast.add_node(ASTNode.quantifier(leaf, 0, -1, True)),
            flags | RegexFlags(RegexFlags.UNICODE),
            RegexFlags(RegexFlags.DOTALL),
        )
    if ast.nodes[leaf].kind != ASTNodeKind.char_class:
        return leaf
    ref cs = ast.charsets[ast.nodes[leaf].charset_index]
    var shorthand = flags.unicode() and len(cs.plain) > 0
    if not shorthand and (flags.ignorecase() or not cs.negated):
        return leaf
    var ranges = List[Int]()
    for r in cs.ranges:
        ranges.append(Int(r.lo))
        ranges.append(Int(r.hi))
    if cs.negated:
        ranges = negate_ranges(ranges)
    var positive = CharSet()
    for i in range(0, len(ranges), 2):
        positive.add_range(UInt32(ranges[i]), UInt32(ranges[i + 1]))
    positive.build_bitmap()
    ast.nodes[leaf].charset_index = len(ast.charsets)
    ast.charsets.append(positive^)
    return leaf


def _clone_text(
    mut ast: AST, node_idx: Int, flags: RegexFlags, fold: Int
) -> Int:
    """Copy a subtree that `flags` apply to into fresh pool slots, as a
    superset of the TEXT it can have matched when compared at `fold`;
    returns the new root, to be compiled under `flags` (plus IGNORECASE
    when `fold` is not 0).

    Capturing groups in the copy are demoted to non-capturing: the copy
    stands in for text that was already captured elsewhere, and a second
    writer to the same slot would corrupt it. Anchors held where the text
    was captured and say nothing about where it is repeated (`(^a)\\1`
    matches "aa"), so the copy has none. The other constructs that need
    more than a copy are gone from the subtree: `_widen` has been there.
    """
    var kind = ast.nodes[node_idx].kind
    if kind == ASTNodeKind.anchor:
        return ast.add_node(ASTNode.concat(List[Int]()))
    var copy = ASTNode(kind)
    copy.char_value = ast.nodes[node_idx].char_value
    copy.quantifier_min = ast.nodes[node_idx].quantifier_min
    copy.quantifier_max = ast.nodes[node_idx].quantifier_max
    copy.greedy = ast.nodes[node_idx].greedy
    copy.charset_index = ast.nodes[node_idx].charset_index
    copy.flags_val = ast.nodes[node_idx].flags_val
    copy.group_index = -1
    var inner = flags
    if kind == ASTNodeKind.scoped_flags:
        inner = _scoped(flags, copy.flags_val, copy.charset_index)
        if fold != 0:
            copy.flags_val |= RegexFlags.IGNORECASE
            copy.charset_index &= ~RegexFlags.IGNORECASE
    var kids = ast.nodes[node_idx].children.copy()
    var out = ast.add_node(copy^)
    if len(kids) == 0:
        if fold == 0 or kind == ASTNodeKind.concat:
            return out
        return _fold_leaf(ast, out, flags, fold)
    var cloned = List[Int](capacity=len(kids))
    for k in kids:
        cloned.append(_clone_text(ast, k, inner, fold))
    ast.nodes[out].children = cloned^
    return out


struct _Leaves(Movable):
    """The distinct consuming leaves of a group, for a stand-in that is a
    run of them (`_leaf_run`)."""

    var nodes: List[Int]
    """Copies, each wrapped to compile the same under the reference's
    flags."""
    var keys: List[Int]
    """What each copy is a copy of. Without this a group with several
    self-references doubles its leaves at every one of them."""
    var seen: List[Int]
    """By group: 1 + the fold level its body was collected at, 0 = not
    yet."""

    def __init__(out self, num_groups: Int):
        self.nodes = List[Int]()
        self.keys = List[Int]()
        self.seen = List[Int](fill=0, length=num_groups)

    def collect(
        mut self,
        mut ast: AST,
        node_idx: Int,
        flags: RegexFlags,
        fold: Int,
        context: RegexFlags,
        groups: _GroupTable,
    ):
        """Add every leaf under `node_idx`, widened for `fold`. A
        backreference that is still one contributes the leaves of its
        group."""
        var kind = ast.nodes[node_idx].kind
        match kind:
            case .literal | .dot | .char_class:
                var want = flags
                if fold != 0:
                    want = want | RegexFlags(RegexFlags.IGNORECASE)
                var what = 0
                var value = 0
                if kind == ASTNodeKind.literal:
                    what = 1
                    value = Int(ast.nodes[node_idx].char_value)
                elif kind == ASTNodeKind.char_class:
                    what = 2
                    value = ast.nodes[node_idx].charset_index
                var key = (
                    ((value << 10 | flags.value) << 2 | what) << 2
                ) | fold
                if key in self.keys:
                    return
                self.keys.append(key)
                var leaf = _clone_text(ast, node_idx, flags, fold)
                self.nodes.append(_with_flags(ast, leaf, context, want))
            case .anchor | .lookahead | .lookbehind:
                pass
            case .backreference:
                var g = ast.nodes[node_idx].group_index
                self.collect_group(
                    ast, g, max(fold, _fold_level(flags)), context, groups
                )
            case .scoped_flags:
                var inner = _scoped(
                    flags,
                    ast.nodes[node_idx].flags_val,
                    ast.nodes[node_idx].charset_index,
                )
                var child = ast.nodes[node_idx].children[0]
                self.collect(ast, child, inner, fold, context, groups)
            case (
                .concat
                | .alternation
                | .quantifier
                | .group
                | .conditional
                | .atomic
            ):
                var kids = ast.nodes[node_idx].children.copy()
                for k in kids:
                    self.collect(ast, k, flags, fold, context, groups)

    def collect_group(
        mut self,
        mut ast: AST,
        g: Int,
        fold: Int,
        context: RegexFlags,
        groups: _GroupTable,
    ):
        """`collect` over the body of group `g`, once per fold level."""
        if (
            g < 1
            or g >= len(self.seen)
            or self.seen[g] > fold
            or groups.node[g] < 0
        ):
            return
        self.seen[g] = fold + 1
        var body = ast.nodes[groups.node[g]].children[0]
        var flags = RegexFlags(groups.flags[g])
        self.collect(ast, body, flags, fold, context, groups)


def _leaf_run(
    mut ast: AST, g: Int, fold: Int, context: RegexFlags, groups: _GroupTable
) -> Int:
    """A stand-in for the text of group `g`, compared at `fold`, that needs
    no copy of its body: a run of what its leaves match, in any order. Every
    capture is one, whatever the group nests or refers to."""
    var leaves = _Leaves(len(groups.node))
    leaves.collect_group(ast, g, fold, context, groups)
    if len(leaves.nodes) == 0:
        return ast.add_node(ASTNode.concat(List[Int]()))
    var one = leaves.nodes[0]
    if len(leaves.nodes) > 1:
        one = ast.add_node(ASTNode.alternation(leaves.nodes.copy()))
    var body = ast.nodes[groups.node[g]].children[0]
    var least = 0 if _ast_nullable(ast.charsets, ast, body) else 1
    return ast.add_node(ASTNode.quantifier(one, least, -1, True))


def _copyable(ast: AST, node_idx: Int, mut left: Int):
    """Count the nodes of a subtree down from `left`, stopping below 0."""
    left -= 1
    for i in range(len(ast.nodes[node_idx].children)):
        if left < 0:
            return
        _copyable(ast, ast.nodes[node_idx].children[i], left)


struct _GroupTable(Movable):
    """What the widening needs of each group, by 1-based index."""

    var node: List[Int]
    """Its GROUP node, or -1 when the pattern has none."""
    var flags: List[Int]
    """The flags its body compiles under."""
    var state: List[Int]
    """Where the widening walk is: before it, inside it (a backreference
    met there is a self-reference), or past it."""

    comptime AHEAD = 0
    comptime OPEN = 1
    comptime DONE = 2

    def __init__(out self, ast: AST):
        self.node = List[Int](fill=-1, length=ast.group_count + 1)
        self.flags = List[Int](fill=0, length=ast.group_count + 1)
        self.state = List[Int](fill=Self.AHEAD, length=ast.group_count + 1)
        self._index(ast, ast.root, ast.flags)

    def _index(mut self, ast: AST, node_idx: Int, flags: RegexFlags):
        ref node = ast.nodes[node_idx]
        var inner = flags
        if node.kind == ASTNodeKind.scoped_flags:
            inner = _scoped(flags, node.flags_val, node.charset_index)
        elif (
            node.kind == ASTNodeKind.group
            and node.group_index > 0
            and node.group_index < len(self.node)
            and len(node.children) > 0
        ):
            self.node[node.group_index] = node_idx
            self.flags[node.group_index] = flags.value
        for i in range(len(node.children)):
            self._index(ast, node.children[i], inner)


def _confirmed_anchor(anchor: AstAnchor, flags: RegexFlags) -> Int:
    """Is this anchor under `flags` one the set automata cannot decide
    (those `_build_fragment` turns `can_use_dfa` off for)? The flag that
    makes it one, or 0."""
    match anchor:
        case .bol | .eol:
            return RegexFlags.CRLF if flags.multiline() and flags.crlf() else 0
        case (
            .word_boundary
            | .not_word_boundary
            | .word_start
            | .word_end
            | .word_start_half
            | .word_end_half
        ):
            return RegexFlags.UCP if flags.ucp() and flags.unicode() else 0
        case .bos | .eos:
            return 0


def _confirmed_anchors_below(ast: AST, node_idx: Int, flags: RegexFlags) -> Int:
    """`_confirmed_anchor` of the anchors at or below `node_idx`, or-ed."""
    ref node = ast.nodes[node_idx]
    var inner = flags
    match node.kind:
        case .anchor:
            return _confirmed_anchor(node.anchor_type, flags)
        case .scoped_flags:
            inner = _scoped(flags, node.flags_val, node.charset_index)
        case _:
            pass
    var causes = 0
    for i in range(len(node.children)):
        causes |= _confirmed_anchors_below(ast, node.children[i], inner)
    return causes


def _confirmed_anchors(ast: AST) -> Int:
    """The same for the whole pattern. Reads the node pool once and walks
    the tree only where a flag that makes such an anchor occurs."""
    var bits = ast.flags.value
    var anchors = False
    for i in range(len(ast.nodes)):
        match ast.nodes[i].kind:
            case .anchor:
                anchors = True
            case .scoped_flags:
                bits |= ast.nodes[i].flags_val
            case _:
                pass
    if not anchors or bits & (RegexFlags.CRLF | RegexFlags.UCP) == 0:
        return 0
    return _confirmed_anchors_below(ast, ast.root, ast.flags)


def widened_constructs(ast: AST) -> String:
    """What `prefilter_ast` would widen in `ast`, for a diagnostic."""
    var look = False
    var backref = False
    var atomic = False
    for i in range(len(ast.nodes)):
        match ast.nodes[i].kind:
            case .lookahead | .lookbehind:
                look = True
            case .backreference:
                backref = True
            case .atomic:
                atomic = True
            case _:
                pass
    var names = List[String]()
    if look:
        names.append("lookaround")
    if backref:
        names.append("backreferences")
    if atomic:
        names.append("atomic groups")
    var causes = _confirmed_anchors(ast)
    if causes & RegexFlags.UCP != 0:
        names.append("\\b or \\B under (*UCP)")
    if causes & RegexFlags.CRLF != 0:
        names.append("^ or $ in CRLF mode ((?mR), (*ANYCRLF))")
    var out = String()
    for i in range(len(names)):
        if i > 0:
            out += " and " if i == len(names) - 1 else ", "
        out += names[i]
    return out^


def _widen(
    mut ast: AST, node_idx: Int, flags: RegexFlags, mut groups: _GroupTable
) raises:
    """`prefilter_ast` below one node that `flags` apply to: children
    first, left to right, so whatever a backreference copies is already
    rewritten."""
    var kind = ast.nodes[node_idx].kind
    if kind == ASTNodeKind.backreference:
        var g = ast.nodes[node_idx].group_index
        if (
            g < 1
            or g >= len(groups.node)
            or groups.node[g] < 0
            or groups.state[g] == _GroupTable.AHEAD
        ):
            raise Error("backreference to a group that is not there yet")
        var body = ast.nodes[groups.node[g]].children[0]
        var fold = _fold_level(flags)
        var left = PREFILTER_COPY_MAX
        _copyable(ast, body, left)
        var text: Int
        if groups.state[g] == _GroupTable.OPEN or left < 0:
            # A self-reference repeats the group's last completed capture,
            # which can hold an earlier one in turn: not a regular
            # language, so no copy covers it.
            text = _leaf_run(ast, g, fold, flags, groups)
        else:
            var want = RegexFlags(groups.flags[g])
            text = _clone_text(ast, body, want, fold)
            if fold != 0:
                want = want | RegexFlags(RegexFlags.IGNORECASE)
            text = _with_flags(ast, text, flags, want)
        # Become a non-capturing group wrapping the copy.
        ast.nodes[node_idx].kind = ASTNodeKind.group
        ast.nodes[node_idx].group_index = -1
        ast.nodes[node_idx].children = [text]
        return

    var inner = flags
    var g = -1
    if kind == ASTNodeKind.scoped_flags:
        inner = _scoped(
            flags,
            ast.nodes[node_idx].flags_val,
            ast.nodes[node_idx].charset_index,
        )
    elif kind == ASTNodeKind.group:
        g = ast.nodes[node_idx].group_index
        if g >= len(groups.state):
            g = -1  # not in the table (`_index`)
        if g > 0:
            groups.state[g] = _GroupTable.OPEN
    var kids = ast.nodes[node_idx].children.copy()
    for k in kids:
        _widen(ast, k, inner, groups)
    if g > 0:
        groups.state[g] = _GroupTable.DONE
    if (
        kind == ASTNodeKind.lookahead
        or kind == ASTNodeKind.lookbehind
        or (
            kind == ASTNodeKind.anchor
            and _confirmed_anchor(ast.nodes[node_idx].anchor_type, flags) != 0
        )
    ):
        # Zero-width and purely restrictive: dropping it widens. An empty
        # CONCAT is what the NFA builder turns into epsilon. Its groups
        # stay in `groups`: `(?=(a))\\1` repeats what one captured.
        ast.nodes[node_idx].kind = ASTNodeKind.concat
        ast.nodes[node_idx].children = List[Int]()
    elif kind == ASTNodeKind.atomic:
        ast.nodes[node_idx].kind = ASTNodeKind.group
        ast.nodes[node_idx].group_index = -1
    elif kind == ASTNodeKind.conditional:
        # Its group may have been in a lookaround that is gone now.
        ast.nodes[node_idx].kind = ASTNodeKind.alternation
        ast.nodes[node_idx].group_index = -1


def prefilter_ast(mut ast: AST, mut needs_confirm: Bool) raises:
    """Widen `ast` in place into a superset the set engines can run.

    Sets `needs_confirm` when anything was widened — those patterns'
    reports are candidates until the exact engine agrees. Raises when a
    backreference's group cannot be resolved. On parsed input this never
    happens — the parser rejects forward references (`\\2(b)`) and every
    GROUP it emits has exactly one child — so it guards a hand-built AST,
    where the alternative is indexing the node pool at -1.
    """
    var found = False
    var nodes = ast.nodes.unsafe_ptr()
    for i in range(len(ast.nodes)):
        match nodes[unsafe_offset=i].kind:
            case .lookahead | .lookbehind | .backreference | .atomic:
                found = True
                break
            case _:
                pass
    if not found and _confirmed_anchors(ast) == 0:
        return
    needs_confirm = True
    var groups = _GroupTable(ast)
    var flags = ast.flags
    _widen(ast, ast.root, flags, groups)


# --- Confirmation -----------------------------------------------------------


@always_inline
def take_steps(steps_addr: Int, n: Int) -> Bool:
    """Charge `n` steps to the counter of a `try_` verb (`RegexSet`).
    False once it is overdrawn; it then stays at -1, and whatever the call
    goes on to compute is not used."""
    var steps = Pointer[Int, MutAnyOrigin](unsafe_from_address=steps_addr)
    var left = steps[] - n
    steps[] = max(left, -1)
    return left >= 0


@always_inline
def _allowance[cap: Int](steps_addr: Int) -> Int:
    """The budget of a walk that gets `cap` steps in a plain verb."""
    return min(
        cap, Pointer[Int, ImmAnyOrigin](unsafe_from_address=steps_addr)[]
    )


@always_inline
def _charge_walk[cap: Int](steps_addr: Int, budget: Int) -> Bool:
    """Charge what a walk used of its `_allowance`, `budget` being what it
    left. One that gave up costs all of `cap`, whatever the counter had
    left: what a call costs then does not depend on its limit, so a limit
    either covers it or the call ends here."""
    if budget < 0:
        return take_steps(steps_addr, cap)
    return take_steps(steps_addr, _allowance[cap](steps_addr) - budget)


def _end_state(nfa: NFA) -> Int:
    """Comptime: the zero-width state every match of `nfa` passes last, at
    its end, or -1. All edges into MATCH, SAVEs aside, have to come from one
    lookaround, or from ANCHOR states of one kind (any of which is the
    answer).

    What that state says depends on the end alone, except that a
    lookaround's body may read a capture: -1 with a backreference then."""
    var n = len(nfa.states)
    var sp = nfa.states.unsafe_ptr()
    # A lookaround's body has a MATCH of its own, which is not the end.
    var nested = _sbt_nested_states(nfa)
    var np = nested.unsafe_ptr()
    # One slot more, for the absent outs (-1).
    var ends = List[Bool](length=n + 1, fill=False)
    var ep = ends.unsafe_ptr()
    var changed = True
    while changed:
        changed = False
        for i in range(n):
            if ep[unsafe_offset=i] or np[unsafe_offset=i]:
                continue
            ref st = sp[unsafe_offset=i]
            match st.kind:
                case .`match`:
                    pass
                case .save:
                    if st.out1 < 0 or not ep[unsafe_offset=st.out1]:
                        continue
                case _:
                    continue
            ep[unsafe_offset=i] = True
            changed = True
    if nfa.start < 0 or ep[unsafe_offset=nfa.start]:
        return -1
    var found = -1
    for i in range(n):
        if ep[unsafe_offset=i] or np[unsafe_offset=i]:
            continue
        ref st = sp[unsafe_offset=i]
        var a = st.out1 if st.out1 >= 0 else n
        var b = st.out2 if st.out2 >= 0 else n
        if not (ep[unsafe_offset=a] or ep[unsafe_offset=b]):
            continue
        match st.kind:
            case .anchor:
                if found >= 0 and (
                    sp[unsafe_offset=found].kind != NFAStateKind.anchor
                    or sp[unsafe_offset=found].anchor_type != st.anchor_type
                ):
                    return -1
            case .lookahead | .lookbehind:
                if found >= 0 or _nfa_has_backref(nfa):
                    return -1
            case _:
                return -1
        found = i
    return found


@always_inline
def confirm_end_holds[
    origin: Origin, //, pattern: String, limited: Bool = False
](
    input: Span[Byte, origin],
    end: Int,
    mut stack_lo: Int,
    mut stack_hi: Int,
    mut asking: Int,
    steps_addr: Int = 0,
) -> Bool:
    """False when what the EXACT pattern tests behind everything else, an
    anchor or a lookaround (`_end_state`), rules out every match ending at
    `end`. True decides nothing.

    Asked before any walk. `(?mR)^[a-z ]+$` on one long line widens to a
    report at every byte, and `$` holds at the last one only, as `(?!a)`
    does for `a+(?!a)`; a walk back from each of them, and an attempt from
    each start behind that, made such scans quadratic and worse.

    `stack_lo` / `stack_hi` cache the thread's stack range from call to
    call (0, 0 before the first), as in `RegexSet._confirm`: the walk of a
    lookaround needs it where the pattern can recurse. `asking` is the
    steps such walks may still end undecided with, per scan: one that runs
    out of budget rules nothing out, and where the attempts behind it fail
    at once (`(?<=!)(?:ab)+(?=(?:a|b|ab)*c)`) it is all of the cost.

    `limited`: the walk is charged to the counter at `steps_addr`, as
    `confirm_span_limited` charges its own."""
    comptime nfa = _build_static_nfa(pattern)
    comptime last = _end_state(nfa)
    comptime if last < 0:
        return True
    else:
        comptime kind = nfa.states[last].kind
        comptime if kind == NFAStateKind.anchor:
            comptime at = nfa.states[last].anchor_type
            return _sbt_check_anchor[anchor_type=at](input, len(input), end)
        else:
            comptime guarded = confirm_guarded[pattern]()
            comptime if guarded:
                if asking <= 0:
                    return True
                if stack_hi == 0:
                    var bounds = sbt_stack_bounds()
                    stack_lo = bounds.low
                    stack_hi = bounds.high
            comptime NS = 2 if nfa.group_count <= 0 else 2 * nfa.group_count
            var slots = Array[Int, NS](fill=-1)
            # A body that recurses can be exponential, and the attempts
            # behind an undecided end pay for it again.
            comptime cap = SBT_BUDGET // 4 if guarded else SBT_BUDGET
            var budget = cap
            comptime if limited:
                budget = _allowance[cap](steps_addr)
            var r = _sbt_try_match[
                pattern=pattern,
                state_idx=last,
                num_slots=NS,
                anchored_end=True,
            ](
                input,
                end,
                slots,
                budget,
                memo_addr=0,
                stack_floor=sbt_stack_floor[guarded](stack_lo, stack_hi),
                end_at=end,
            )
            comptime if limited:
                if not _charge_walk[cap](steps_addr, budget):
                    return False
            comptime if guarded:
                if budget < 0:
                    asking -= SBT_BUDGET // 4
            return r >= 0 or budget < 0


@always_inline
def confirm_last_start[
    origin: Origin, //, pattern: String
](input: Span[Byte, origin], end: Int) -> Int:
    """The last start to try for a match ending at `end`: `end` itself, but
    not for an empty match inside a character, which is none in UTF-8 mode
    (`Regex._refused`)."""
    comptime nfa = _build_static_nfa(pattern)
    comptime if nfa.is_unicode and _min_match_len(nfa, 1) == 0:
        return end - 1 if inside_char(input, end) else end
    else:
        return end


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

    - **backreference** — the confirm is EXACT. When the specialized walk
      runs out of its budget, a large one, or of stack, it continues on the heap-stack backtracker (`heapbt_match`) over
      the materialized NFA, with the same start and the same end pin.
      The Pike VM cannot execute a BACKREF, so before this the only
      alternative was to keep the candidate — a superset report that a
      long enough input (`(x|y)(?:ab|c)+\\1` over 100k iterations) turned
      into a false positive.
    - **atomic group** (without a backreference) — exact too, on the same
      two walks, but budgeted first: the heap walk behind it has a failure
      memo, shared by the starts of this one end.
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
    comptime fallback = sbt_fallback(nfa)
    comptime unbudgeted = fallback != SbtFallback.pike
    # The heap walk's failure memo: this input and this end pin only.
    var memo = SbtMemo()
    var lo = leftmost if leftmost >= 0 else 0
    # Once per candidate, not once per start: every attempt below runs
    # from this frame, so the floor is the same, and on Linux the query
    # behind an uncached floor (`pthread_getattr_np`) reads
    # /proc/self/maps. Inside the loop it cost one such read per byte of
    # the superset match; `_confirm` now also hands in the bounds it
    # asked for once per scan, which leaves two compares here.
    var stack_floor = sbt_stack_floor[plan.needs_guard](stack_lo, stack_hi)
    # What one start finds out about the pattern's loops, the next one may
    # use: they share the input and the end pin. Without it a run of n bytes
    # in front of `end` was walked from each of its n starts, each a pass
    # over the run (`a+(?!a)`: a pass per byte handed back, too).
    # A pattern without such a loop sets none up: `foo(?!bar)` 1.1x with it.
    comptime ROWS = _SbtSt[pattern, nfa.start].info.loop_rows
    var loops = SbtLoopMemo[ROWS](ROWS > 0)
    var loops_addr = 0
    comptime if ROWS > 0:
        loops_addr = loops.addr()
    var spent = 0
    var last = confirm_last_start[pattern=pattern](input, end)
    for s in range(lo, last + 1):
        var slots = Array[Int, NS](fill=-1)
        var budget: Int
        comptime if fallback == SbtFallback.heap_memo:
            budget = SBT_BUDGET if len(memo) == 0 else SBT_HEAP_RETRY_BUDGET
        elif unbudgeted:
            comptime if sbt_backref_bounded(nfa, plan.general_loop):
                budget = Int.max
            else:
                budget = sbt_backref_budget(len(input), memo)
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
            memo_addr=loops_addr,
            stack_floor=stack_floor,
            end_at=end,
        )
        comptime if ROWS > 0:
            loops.alive()
        if budget < 0:
            comptime if fallback == SbtFallback.heap_memo:
                comptime NST = len(nfa.states)
                var words = hbt_memo_words(NST, len(input))
                if len(memo) == 0:
                    memo.fill(words)
                r = _confirm_stack_continue[pattern=pattern, NS=NS](
                    input,
                    s,
                    slots,
                    end,
                    memo.addr if words > 0 else 0,
                )
            elif unbudgeted:
                # The budget or the stack ran out: finish this start on the
                # heap-stack backtracker, same end pin. Every SAVE on the unwind restored its slot,
                # so `slots` are as this attempt found them.
                r = _confirm_stack_continue[pattern=pattern, NS=NS](
                    input, s, slots, end, Int(Pointer(to=memo))
                )
            else:
                # Starts before `s` are decided (no match); the Pike VM
                # takes the rest in one pass.
                return _confirm_pike_continue[pattern=pattern](input, s, end)
        comptime if fallback == SbtFallback.heap:
            comptime if not sbt_backref_bounded(nfa, plan.general_loop):
                sbt_backref_spent(memo, budget)
        if r >= 0:
            return s
        # The starts that fail within their budget add up, as in `_sbt_run`.
        # Without a recursive or a simple loop they cannot.
        comptime if fallback != SbtFallback.heap and (
            plan.general_loop or ROWS
        ):
            if len(memo) == 0:
                spent += SBT_BUDGET - budget
                if spent > SBT_BUDGET + SBT_WALK_STEPS * (s - lo):
                    comptime if fallback == SbtFallback.heap_memo:
                        comptime NST = len(nfa.states)
                        var words = hbt_memo_words(NST, len(input))
                        memo.fill(words)
                    else:
                        return _confirm_pike_continue[pattern=pattern](
                            input, s + 1, end
                        )
    return -1


def _right_reach(nfa: NFA) -> Int:
    """Comptime: how far behind `end` the bytes are that decide a match of
    `nfa` ending there, or -1 without a bound. An anchor looks at the one
    character behind it (4 bytes), and an assertion's body starts at `end` at
    the latest. An atomic group takes the first way through its body, and
    that may lead past `end`."""
    var cyclic = split_cycle_flags(nfa)
    var nested = _sbt_nested_states(nfa)
    var cp = cyclic.unsafe_ptr()
    var np = nested.unsafe_ptr()
    var sp = nfa.states.unsafe_ptr()
    var reach = 0
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        var inside = np[unsafe_offset=i]
        if inside and cp[unsafe_offset=i]:
            return -1
        match st.kind:
            case .char | .charset | .any:
                if inside:
                    # Off a cycle, a state is passed once at most.
                    reach += 1
            case .backref:
                if inside:
                    return -1
            case .atomic:
                return -1
            case _:
                pass
    return reach + 4


@always_inline
def confirm_span_limited[
    origin: Origin, //, pattern: String
](
    full: Span[Byte, origin],
    leftmost: Int,
    end: Int,
    stack_lo: Int,
    stack_hi: Int,
    steps_addr: Int,
) -> Int:
    """`confirm_span` on the step counter of a `try_` verb. The same
    answer, unless the counter is at -1 afterwards: then none.

    The first walk is `confirm_span`'s. Behind it there is only the
    heap-stack backtracker here, for the lookaround patterns as well: it
    counts its steps, which the Pike VM does not, and with the failure memo
    it is as polynomial. That memo costs a step per 8 words.

    Without a memo (backreferences) the counter is the walk's only budget,
    and a walk that ends below 0 may as well have run out of stack. As in
    `Regex._bt_limited` the heap walk then redoes the attempt with the steps
    the attempt began with, and its count is the one that stands: a call
    does at most about twice what it is allowed.

    A step that scans a run, or compares a backreference, reads up to the
    end of the input, which made 1,000,000 steps of `(a+)\\1` over 64 KB of
    `a` take a second. So the input is cut where no match that ends at `end`
    can tell the difference (`_right_reach`)."""
    comptime nfa = _build_static_nfa(pattern)
    comptime reach = _right_reach(nfa)
    var input = full
    comptime if reach >= 0:
        input = span_cut(full, 0, min(end + reach, len(full)))
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    comptime NS = 2 if nfa.group_count <= 0 else 2 * nfa.group_count
    comptime memoized = sbt_fallback(nfa) != SbtFallback.heap
    comptime ROWS = _SbtSt[pattern, nfa.start].info.loop_rows
    var memo = SbtMemo()
    var words = 0
    comptime if memoized:
        comptime NST = len(nfa.states)
        words = hbt_memo_words(NST, len(input))
    var stack_floor = sbt_stack_floor[plan.needs_guard](stack_lo, stack_hi)
    var loops = SbtLoopMemo[ROWS](ROWS > 0)
    var loops_addr = 0
    comptime if ROWS > 0:
        loops_addr = loops.addr()
    var lo = max(leftmost, 0)
    var spent = 0
    var last = confirm_last_start[pattern=pattern](input, end)
    for s in range(lo, last + 1):
        var slots = Array[Int, NS](fill=-1)
        var cap = Int.max
        comptime if memoized:
            cap = SBT_BUDGET if len(memo) == 0 else SBT_HEAP_RETRY_BUDGET
        var steps = Pointer[Int, MutAnyOrigin](unsafe_from_address=steps_addr)
        var allowance = min(cap, steps[])
        var budget = allowance
        var r = _sbt_try_match[
            pattern=pattern,
            state_idx=nfa.start,
            num_slots=NS,
            anchored_end=True,
            memo_on=False,
        ](
            input,
            s,
            slots,
            budget,
            memo_addr=loops_addr,
            stack_floor=stack_floor,
            end_at=end,
        )
        comptime if ROWS > 0:
            loops.alive()
        if budget >= 0:
            steps[] -= allowance - budget
            if r >= 0:
                return s
            comptime if memoized:
                # The starts that fail add up, as in `confirm_span`.
                if len(memo) == 0:
                    spent += allowance - budget
                    if spent > SBT_BUDGET + SBT_WALK_STEPS * (s - lo):
                        if not take_steps(steps_addr, words >> 3):
                            return -1
                        memo.fill(words)
            continue
        comptime if memoized:
            # All of `cap`: see `_charge_walk`.
            if not take_steps(steps_addr, cap):
                return -1
            if len(memo) == 0:
                if not take_steps(steps_addr, words >> 3):
                    return -1
                memo.fill(words)
        var left = steps[]
        r = _confirm_heap_limited[pattern=pattern, NS=NS](
            input,
            s,
            slots,
            end,
            memo.addr if words > 0 else 0,
            left,
        )
        steps[] = left
        if left < 0:
            return -1
        if r >= 0:
            return s
    return -1


@no_inline
def _confirm_heap_limited[
    origin: Origin, //, pattern: String, NS: Int
](
    input: Span[Byte, origin],
    start: Int,
    mut slots: Array[Int, NS],
    end: Int,
    memo_addr: Int,
    mut steps: Int,
) -> Int:
    """`_confirm_stack_continue` for `confirm_span_limited`: `steps` is what
    the walk may do, and -1 once it did more."""
    # (As `_sbt_stack_continue`, engine.mojo.)
    slots = Array[Int, NS](fill=-1)
    comptime nfa = _build_static_nfa(pattern)
    var rt = runtime_nfa[pattern]()
    return heapbt_match_limited[num_slots=NS, every_state=True](
        rt,
        input,
        nfa.start,
        start,
        slots,
        steps,
        anchored_end=True,
        end_at=end,
        memo_addr=memo_addr,
    )


@no_inline
def _confirm_stack_continue[
    origin: Origin, //, pattern: String, NS: Int
](
    input: Span[Byte, origin],
    start: Int,
    mut slots: Array[Int, NS],
    end: Int,
    memo_addr: Int = 0,
) -> Int:
    """Finish one confirm attempt of a pattern with a backreference or an
    atomic group on the heap-stack backtracker, after the specialized
    walk's stack guard tripped or its budget ended: the exact NFA,
    anchored at `start`, MATCH accepting only at `end`. One out-of-line
    instantiation per pattern, elaborated only for such patterns
    (`confirm_span` names it under `comptime if`)."""
    # (As `_sbt_stack_continue`, engine.mojo.)
    slots = Array[Int, NS](fill=-1)
    comptime nfa = _build_static_nfa(pattern)
    var rt = runtime_nfa[pattern]()
    comptime reads = sbt_fallback(nfa) == .heap
    return heapbt_match[num_slots=NS, reads=reads](
        rt,
        input,
        nfa.start,
        start,
        slots,
        anchored_end=True,
        end_at=end,
        memo_addr=memo_addr,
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
    var rt = runtime_nfa[pattern]()
    var num_states = len(rt.states)
    var vm = PikeVM[VS](rt^)
    var bufs = _VMBuffers(num_states, VS)
    var r = vm._execute_with_bufs(
        input, start, bufs, unanchored=True, end_at=end
    )
    # (The VM refuses an empty match inside a character, but takes its own
    # first position as given.)
    var last = confirm_last_start[pattern=pattern](input, end)
    return r.start if r.matched and r.start <= last else -1
