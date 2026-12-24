"""Reverse union automaton: start-of-match for pattern sets.

The forward lanes report `(id, end)` and deliberately know nothing about
where a match began — that is what lets them fold the unanchored restart
into every state. Start-of-match recovers the beginning afterwards, by
walking a determinized REVERSE automaton leftward from each reported end:

    forward:  state set = "which NFA states are about to consume input[p]"
    reverse:  state set = "which NFA states could be ENTERED at position p"

Seeded at `end` with the closure of the MATCH states and stepped
right-to-left over `input[p-1]`, the reverse set contains pattern i's
fragment entry exactly at the positions where a match of i ends at `end`.
Positions come out in decreasing order, so the LAST one seen per id is
the leftmost start — Hyperscan's `SOM_LEFTMOST`. One walk serves every id
reporting at that end.

**Anchors mirror the forward design exactly, with the roles swapped.**
Walking leftward, the byte just consumed IS `input[p]`, so EOL resolves
during the closure (`EOL_MULTILINE` iff that byte is '\\n', `EOL` only at
the seed when `end == len`), while BOL depends on `input[p-1]` — the byte
about to be consumed — and so must be deferred to per-state slices, the
way the forward lanes defer EOL:

  - `norm`  — ids whose entry is live with no BOL anchor crossed
  - `bol0`  — ids reachable by resolving BOL *and* BOL_MULTILINE (p == 0)
  - `bolnl` — ids reachable by resolving BOL_MULTILINE only
              (p > 0 and input[p-1] == '\\n')

Word boundaries need both neighbours at once; they keep a SET off the DFA
lanes (`can_use_dfa` is cleared for such unions in set_nfa.mojo), and such
sets take the SOM-carrying Pike instead (`set_pike.som_scan`), so this
reverse lane never models them. The single-pattern reverse DFA
(static_rdfa.mojo) does, with a per-state look-ahead class — the same
trick would lift the restriction here.

Cost is one leftward walk per distinct reported end, each bounded by the
reverse automaton dying — i.e. by the longest match that can end there,
not by the input. Unbounded patterns (`a+b`) therefore cost their run
length, which is why SOM is a separate entry point rather than something
`scan` pays for.
"""

from std.bit import count_trailing_zeros, pop_count
from std.builtin.globals import global_constant
from std.collections import Array
from std.math import max

from .ast import AnchorKind
from .constants import CHAR_NEWLINE
from .nfa import NFA, NFAStateKind
from .set_dfa import (
    SET_DFA_WORK_BUDGET,
    _bs_find_or_add,
    _find_or_add_set,
    _needs_more_sets,
    _pool_slice,
    _sorted_dedup,
    new_set_index,
)
from .set_pike import SetSpan
from .static_dfa import (
    EDFA_NFA_CAP,
    _FlatNFA,
    _StateBits,
    _bs_any,
    _bs_members,
    _bs_set,
    _bs_words,
    _byte_classes,
    _cells_fill,
    _class_bounds,
    _row_cells,
    _wb_holds,
    WbMode,
)

# Mirrors MDFA_STATE_CAP: the reverse table is the same shape and the same
# comptime cost, and a set that blows it falls back to the SOM Pike.
comptime RDFA_STATE_CAP = 512


struct ReverseDFA(Copyable, Movable):
    """Comptime-computed reverse automaton. Only ever exists as a comptime
    value; the walker reads the materialized Array forms."""

    var valid: Bool
    var num_states: Int
    var table: List[Int]  # num_states * 256; -1 = dead
    # Seed states by the context at the reported end.
    var seed_at_end: Int  # end == len(input)
    var seed_at_nl: Int  # end < len and input[end] == '\n'
    var seed_other: Int  # end < len and input[end] != '\n'
    # Flat id pool + three per-state slices (ids sorted asc, deduped).
    var pool: List[Int]
    var norm_off: List[Int]
    var norm_len: List[Int]
    var bol0_off: List[Int]
    var bol0_len: List[Int]
    var bolnl_off: List[Int]
    var bolnl_len: List[Int]

    def __init__(out self):
        self.valid = False
        self.num_states = 1
        self.table = List[Int](fill=-1, length=256)
        self.seed_at_end = 0
        self.seed_at_nl = 0
        self.seed_other = 0
        self.pool = List[Int](fill=0, length=1)
        self.norm_off = List[Int](fill=0, length=1)
        self.norm_len = List[Int](fill=0, length=1)
        self.bol0_off = List[Int](fill=0, length=1)
        self.bol0_len = List[Int](fill=0, length=1)
        self.bolnl_off = List[Int](fill=0, length=1)
        self.bolnl_len = List[Int](fill=0, length=1)


def _reverse_edges(nfa: NFA) -> List[List[Int]]:
    """Comptime: predecessors of every state over the main control flow.

    LOOKAHEAD/LOOKBEHIND sub-graphs are not part of it (`sub_start` is
    never followed); such patterns are rejected from sets anyway.
    """
    var n = len(nfa.states)
    var preds = List[List[Int]]()
    for _ in range(n):
        preds.append(List[Int]())
    for s in range(n):
        var kind = nfa.states[s].kind
        if kind == NFAStateKind.match:
            continue
        var t1 = nfa.states[s].out1
        if t1 >= 0 and t1 < n:
            preds[t1].append(s)
        if kind == NFAStateKind.split:
            var t2 = nfa.states[s].out2
            if t2 >= 0 and t2 < n:
                preds[t2].append(s)
    return preds^


def _rev_closure(
    nfa: NFA,
    preds: List[List[Int]],
    var seeds: List[Int],
    mut out: List[Int],
    at_end: Bool,
    on_newline: Bool,
):
    """Comptime: reverse epsilon closure of `seeds` at one position.

    Walks predecessors through SPLIT/SAVE and through EOL anchors that
    hold here; BOL anchors are KEPT in the set for the walker to resolve
    against `input[p-1]` (see the module docstring). Consuming states end
    the walk backwards — they are the states the next leftward step will
    try to satisfy — and are kept.
    """
    var n = len(nfa.states)
    var visited = List[Bool](fill=False, length=n)
    var stack = seeds^
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or visited[s]:
            continue
        visited[s] = True
        out.append(s)
        var kind = nfa.states[s].kind
        if kind == NFAStateKind.anchor:
            if nfa.states[s].anchor_type.is_bol_kind():
                # Terminal: kept IN the set but not walked past, exactly
                # as the forward closure parks an unresolved EOL anchor.
                # `_bol_start_ids` continues from here once the walker
                # knows input[p-1].
                continue
        # Every predecessor of an epsilon-reachable state is reachable
        # backwards, but only through states that consume nothing.
        for p in preds[s]:
            var pk = nfa.states[p].kind
            match pk:
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    match nfa.states[p].anchor_type:
                        case .eol:
                            if at_end:
                                stack.append(p)
                        case .eol_multiline:
                            if at_end or on_newline:
                                stack.append(p)
                        case _:
                            # BOL kinds: keep them so the slices can find
                            # them, but the pop above stops the walk there.
                            stack.append(p)
                case _:
                    pass
    sort(out)


def _start_id_map(nfa: NFA) -> List[Int]:
    """Comptime: NFA state -> the pattern id whose fragment entry it is,
    -1 elsewhere. One id per state suffices: the union builders
    (`build_union_subset_nfa`, `splice_nfa`) give every pattern a fresh
    entry state.

    An entry that is itself a BOL-kind anchor (`^b+`, `(?m:^x)`) is left
    out. The reverse closure keeps a BOL anchor in the set UNRESOLVED, so
    its presence says only that the rest of the pattern matches from
    here, not that the pattern may start here: that is `_bol_start_ids`'s
    answer, in the `bol0` / `bolnl` slices. Counting it in `norm` as well
    made every position the body matches from a start — `(?m:^[b\\n]+)`
    on "xb\\nb" reported the match ending at 4 as starting at 1, in the
    middle of a line."""
    var m = List[Int](fill=-1, length=len(nfa.states))
    for i in range(len(nfa.pattern_starts)):
        var st = nfa.pattern_starts[i]
        if st < 0:
            continue
        if (
            nfa.states[st].kind == NFAStateKind.anchor
            and nfa.states[st].anchor_type.is_bol_kind()
        ):
            continue
        m[st] = i
    return m^


def _start_ids_mapped(start_id_of: List[Int], states: List[Int]) -> List[Int]:
    """Comptime: ids whose fragment entry is live in this set, sorted and
    deduplicated — one map read per member."""
    var ids = List[Int]()
    for s in states:
        var i = start_id_of[s]
        if i >= 0:
            ids.append(i)
    return _sorted_dedup(ids^)


def _nfa_has_bol(nfa: NFA) -> Bool:
    for i in range(len(nfa.states)):
        if nfa.states[i].kind != NFAStateKind.anchor:
            continue
        if nfa.states[i].anchor_type.is_bol_kind():
            return True
    return False


def _bol_start_ids(
    nfa: NFA, preds: List[List[Int]], states: List[Int], at_zero: Bool
) -> List[Int]:
    """Comptime: ids reachable by resolving BOL anchors in the set.

    at_zero=True resolves BOL and BOL_MULTILINE (position 0);
    at_zero=False resolves only BOL_MULTILINE (just after a '\\n').
    Crossing one BOL anchor may expose more epsilon predecessors, so the
    walk continues through SPLIT/SAVE and further BOL anchors of a kind
    that also holds here.
    """
    var n = len(nfa.states)
    var ids = List[Int]()
    var visited = List[Bool](fill=False, length=n)
    var stack = List[Int]()
    for s in states:
        if nfa.states[s].kind != NFAStateKind.anchor:
            continue
        match nfa.states[s].anchor_type:
            case .bol:
                if at_zero:
                    stack.append(s)
            case .bol_multiline:
                stack.append(s)
            case _:
                pass
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or visited[s]:
            continue
        visited[s] = True
        for i in range(len(nfa.pattern_starts)):
            if nfa.pattern_starts[i] == s:
                ids.append(i)
        for p in preds[s]:
            var pk = nfa.states[p].kind
            match pk:
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    match nfa.states[p].anchor_type:
                        case .bol:
                            if at_zero:
                                stack.append(p)
                        case .bol_multiline:
                            stack.append(p)
                        case _:
                            pass
                case _:
                    pass
    return _sorted_dedup(ids^)


def _bol_ml_back(nfa: NFA, preds: List[List[Int]], anchor: Int) -> List[Int]:
    """Comptime: `anchor` (a BOL_MULTILINE state) plus every state that
    reaches it without consuming, once the walk knows the byte before it
    is a '\\n': back through SPLIT/SAVE and further BOL_MULTILINE anchors
    (a BOL cannot hold there — the position is not 0).

    These are the states whose consuming predecessors the leftward step
    on '\\n' continues from. Taking only the anchor's own predecessors lost
    every path that reaches it through a SPLIT: `a\\n+(?m:^)b` on
    "a\\n\\nb" had no start at all, the loop's SPLIT sitting between the
    last `\\n` and the anchor.

    EOL kinds are not walked through: whether one holds here depends on
    the byte AFTER the position, which the state set no longer knows.
    `_eol_behind_bol` keeps such NFAs off the reverse DFA."""
    var n = len(nfa.states)
    var out = List[Int]()
    var visited = List[Bool](fill=False, length=n)
    var stack = List[Int]()
    stack.append(anchor)
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or visited[s]:
            continue
        visited[s] = True
        out.append(s)
        for p in preds[s]:
            match nfa.states[p].kind:
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    if nfa.states[p].anchor_type == AnchorKind.bol_multiline:
                        stack.append(p)
                case _:
                    pass
    return out^


def _bol_states(nfa: NFA) -> List[Int]:
    """Comptime: the BOL-kind anchor states, for the List-based builder
    (the bitset builder already has them as a bitset)."""
    var out = List[Int]()
    var sp = nfa.states.unsafe_ptr()
    for s in range(len(nfa.states)):
        if (
            sp[unsafe_offset=s].kind == NFAStateKind.anchor
            and sp[unsafe_offset=s].anchor_type.is_bol_kind()
        ):
            out.append(s)
    return out^


def _eol_behind_bol(
    nfa: NFA, preds: List[List[Int]], var stack: List[Int]
) -> Bool:
    """Comptime: does some EOL-kind anchor reach a BOL-kind anchor without
    consuming (`$^`, `(?m)$\\n*^`)? `stack` holds the BOL-kind anchor
    states. The reverse walk resolves a BOL anchor one step after the
    closure that met it, and by then the context an EOL anchor behind it
    needs — is this the end, is the next byte a '\\n' — is gone. Such
    unions take the SOM-carrying Pike instead."""
    var n = len(nfa.states)
    if len(stack) == 0:
        return False
    var visited = List[Bool](fill=False, length=n)
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or visited[s]:
            continue
        visited[s] = True
        for p in preds[s]:
            match nfa.states[p].kind:
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    if nfa.states[p].anchor_type.is_eol_kind():
                        return True
                    if nfa.states[p].anchor_type.is_bol_kind():
                        stack.append(p)
                case _:
                    pass
    return False


def _rev_take(
    nfa: NFA, preds: List[List[Int]], t: Int, byte: Int, mut out: List[Int]
):
    """Comptime: append the predecessors of `t` that consume `byte`."""
    for p in preds[t]:
        var pk = nfa.states[p].kind
        var ok: Bool
        match pk:
            case .char:
                ok = UInt32(byte) == nfa.states[p].char_value
            case .any:
                ok = byte != Int(CHAR_NEWLINE)
            case .charset:
                ok = nfa.charsets[nfa.states[p].charset_index].contains(
                    UInt32(byte)
                )
            case _:
                ok = False
        if ok:
            out.append(p)


def _rev_step(
    nfa: NFA, preds: List[List[Int]], states: List[Int], byte: Int
) -> List[Int]:
    """Comptime: the raw (unclosed) set one byte to the LEFT.

    A state `s` belongs there when `s` consumes `byte` and its successor
    is live here — the exact mirror of the forward transition.
    """
    # No liveness array here: the loop below iterates `states` directly, so
    # every `t` it visits is live by construction. A `List[Bool]` sized to the
    # whole NFA used to be built and filled here and never read — allocated
    # and zero-filled once per (reverse-DFA state x byte class).
    var out = List[Int]()
    for t in states:
        # A pending BOL kind is stepped past only where it resolves:
        # BOL_MULTILINE on a '\n' (the byte about to be consumed is the
        # one before the anchor's position), BOL never mid-input. Its
        # predecessors must not feed the step otherwise, or `(?:x^y|y)`
        # on "xy" walks to start 0 through an anchor that never held.
        # Where it does resolve, everything that reaches it without
        # consuming is live here too (`_bol_ml_back`).
        if nfa.states[t].kind == NFAStateKind.anchor:
            match nfa.states[t].anchor_type:
                case .bol:
                    continue
                case .bol_multiline:
                    if byte == Int(CHAR_NEWLINE):
                        for u in _bol_ml_back(nfa, preds, t):
                            _rev_take(nfa, preds, u, byte, out)
                    continue
                case _:
                    pass
        _rev_take(nfa, preds, t, byte, out)
    return out^


def _rev_find_or_add(
    var closed: List[Int],
    mut sets: List[List[Int]],
    mut fps: List[Int],
    mut index: List[Int],
) -> Int:
    """Intern a reverse state set. Shares `set_dfa`'s open-addressed index:
    this was a verbatim copy of the forward lookup, including its O(states)
    scan, so it inherited the same quadratic build and had to be fixed twice.
    Insertion order — and therefore state numbering — is unchanged."""
    return _find_or_add_set(closed^, sets, fps, index)


def _rev_flat_closure(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    pred_data: List[Int],
    pred_off: List[Int],
    pred_len: List[Int],
    seeds: List[Int],
    at_end: Bool,
    on_newline: Bool,
    wb_mode: WbMode = WbMode.drop,
    left_word: Bool = False,
    right_word: Bool = False,
) -> _StateBits:
    """`_rev_closure` over flat views, as a bitset.

    Mirrors it exactly: every visited state is kept; BOL-kind anchors are
    kept but not walked past; predecessors expand only through SPLIT/SAVE
    and anchors whose kind holds in this context (EOL at end, EOL_ML at
    end or on a newline, BOL kinds always pushed so the slices can find
    them).

    Word anchors follow `wb_mode`: walked past by default, like
    `_rev_closure` (the set lanes never determinize one); kept but not
    walked past (`WbMode.pending`) for the single-pattern reverse DFA; or
    resolved (`WbMode.resolve`): one that holds between `left_word` /
    `right_word` is walked past and one that does not is dropped.
    """
    var n = len(kinds)
    var bits = _StateBits(0)
    var visited = _StateBits(0)
    # Pointer views and a List-as-buffer stack (`sp[0..top)` live), as in
    # static_dfa's `_flat_closure`: a pointer access is ~0.5 us in the
    # comptime interpreter, `unsafe_get` ~26, a List pop ~46.
    var kinds_p = kinds.unsafe_ptr()
    var anchors_p = anchors.unsafe_ptr()
    var pdata_p = pred_data.unsafe_ptr()
    var poff_p = pred_off.unsafe_ptr()
    var plen_p = pred_len.unsafe_ptr()
    var stack = seeds.copy()
    var sp = stack.unsafe_ptr()
    var top = len(stack)
    var cap = top
    while top > 0:
        top -= 1
        var s = sp[unsafe_offset=top]
        if s < 0 or s >= n:
            continue
        if (visited[s >> 6] >> UInt64(s & 63)) & 1 != 0:
            continue
        _bs_set(visited, s)
        _bs_set(bits, s)
        var kind = kinds_p[unsafe_offset=s]
        if kind == NFAStateKind.anchor:
            var sat = anchors_p[unsafe_offset=s]
            match sat:
                case .bol | .bol_multiline:
                    continue  # kept, not walked past
                case (
                    .word_boundary
                    | .not_word_boundary
                    | .word_start
                    | .word_end
                    | .word_start_half
                    | .word_end_half
                ):
                    match wb_mode:
                        case .pending:
                            continue  # kept, not walked past
                        case .resolve:
                            if not _wb_holds(sat, left_word, right_word):
                                # Dropped: clear the membership set above.
                                bits[s >> 6] = bits[s >> 6] & ~(
                                    UInt64(1) << UInt64(s & 63)
                                )
                                continue
                        case .drop:
                            pass
                case _:
                    pass
        var off = poff_p[unsafe_offset=s]
        var np = plen_p[unsafe_offset=s]
        while top + np > cap:
            stack.append(0)
            cap += 1
            sp = stack.unsafe_ptr()
        for k in range(np):
            var p = pdata_p[unsafe_offset=off + k]
            var pk = kinds_p[unsafe_offset=p]
            var push = False
            match pk:
                case .split | .save:
                    push = True
                case .anchor:
                    match anchors_p[unsafe_offset=p]:
                        case .eol:
                            push = at_end
                        case .eol_multiline:
                            push = at_end or on_newline
                        case _:
                            push = True
                case _:
                    pass
            if push:
                sp[unsafe_offset=top] = p
                top += 1
    return bits


def build_reverse_dfa(nfa: NFA, enabled: Bool) -> ReverseDFA:
    """Determinize the reverse union automaton — runs at compile time.

    Returns an invalid placeholder when disabled, when the set cannot ride
    a DFA at all (`can_use_dfa`), or when the state count exceeds
    RDFA_STATE_CAP. Callers then use the SOM-carrying Pike.

    Shaped for the comptime interpreter like `build_eager_dfa`
    (static_dfa.mojo): reverse state sets are SIMD bitsets, the raw
    reverse step is one bitset AND (predecessors-of-members against
    per-class acceptance), and per-seed reverse closures are memoized.
    Discovery order matches the List-based form exactly, so state
    numbering and every materialized table and slice is byte-identical;
    `_build_reverse_dfa_list` keeps the original as the over-capacity
    fallback and the verification reference.
    """
    var result = ReverseDFA()
    if not enabled or not nfa.can_use_dfa or len(nfa.pattern_starts) == 0:
        return result^
    if _needs_more_sets(nfa, reverse=True, cap=RDFA_STATE_CAP):
        return result^
    if len(nfa.states) > EDFA_NFA_CAP:
        return _build_reverse_dfa_list(nfa)

    var n = len(nfa.states)
    var preds = _reverse_edges(nfa)

    # --- Byte classes + flat views (shared with the forward builders). ---
    var flat = _FlatNFA(nfa)
    var nclasses = flat.nclasses
    var nl_class = flat.nl_class
    ref kinds = flat.kinds
    ref anchors = flat.anchors
    ref cls_mask = flat.cls_mask
    ref eol_bits = flat.eol_bits
    var has_bol_ml = flat.has_bol_ml

    # Predecessors, flattened, plus a predecessor bitset per state (the
    # raw reverse step is then a union of per-member bitsets filtered by
    # one per-class acceptance bitset).
    # Everything below is read and written through raw pointers, bitsets
    # a word at a time: in the comptime interpreter a pointer access is
    # ~0.5 us where `unsafe_get` is ~26, `list[i]` ~50 (twice that through
    # a nested list) and a lane write into a 64-lane bitset ~5.
    var nw = _bs_words(n)
    var ncw = (nclasses + 63) >> 6
    var kinds_p = kinds.unsafe_ptr()
    var anchors_p = anchors.unsafe_ptr()
    var pred_data = List[Int]()
    var pred_off = List[Int](fill=0, length=n)
    var pred_len = List[Int](fill=0, length=n)
    var pred_bits = List[_StateBits](fill=_StateBits(0), length=n)
    var poff_p = pred_off.unsafe_ptr()
    var plen_p = pred_len.unsafe_ptr()
    var pbits_p = pred_bits.unsafe_ptr()
    var pbits_w = pbits_p.unsafe_bitcast[UInt64]()
    var preds_p = preds.unsafe_ptr()
    for t in range(n):
        ref pt = preds_p[unsafe_offset=t]
        var np = len(pt)
        var ptp = pt.unsafe_ptr()
        poff_p[unsafe_offset=t] = len(pred_data)
        plen_p[unsafe_offset=t] = np
        for k in range(np):
            var p = ptp[unsafe_offset=k]
            pred_data.append(p)
            var wi = t * 64 + (p >> 6)
            pbits_w[unsafe_offset=wi] = pbits_w[unsafe_offset=wi] | (
                UInt64(1) << UInt64(p & 63)
            )

    # Per-class acceptance bitsets over (consuming) states.
    var acc = List[_StateBits](fill=_StateBits(0), length=nclasses)
    var acc_p = acc.unsafe_ptr()
    var acc_w = acc_p.unsafe_bitcast[UInt64]()
    var cm_p = cls_mask.unsafe_ptr()
    for s in range(n):
        var cm = cm_p[unsafe_offset=s]
        var sbit = UInt64(1) << UInt64(s & 63)
        for cw in range(ncw):
            var cwbits = cm[cw]
            while cwbits != 0:
                var ci = 64 * cw + Int(count_trailing_zeros(cwbits))
                cwbits &= cwbits - 1
                var wi = ci * 64 + (s >> 6)
                acc_w[unsafe_offset=wi] = acc_w[unsafe_offset=wi] | sbit

    # Seeds: the MATCH states, closed in each end context.
    var match_states = List[Int]()
    for s in range(n):
        if kinds_p[unsafe_offset=s] == NFAStateKind.match:
            match_states.append(s)

    var sets_bits = List[_StateBits]()
    var hashes = List[UInt64]()
    var index = new_set_index()

    var c_end = _rev_flat_closure(
        kinds,
        anchors,
        pred_data,
        pred_off,
        pred_len,
        match_states,
        True,
        True,
        WbMode.drop,
    )
    var s_end = _bs_find_or_add(c_end, sets_bits, hashes, index, nw)
    var c_nl = _rev_flat_closure(
        kinds,
        anchors,
        pred_data,
        pred_off,
        pred_len,
        match_states,
        False,
        True,
        WbMode.drop,
    )
    var s_nl = _bs_find_or_add(c_nl, sets_bits, hashes, index, nw)
    var c_other = _rev_flat_closure(
        kinds,
        anchors,
        pred_data,
        pred_off,
        pred_len,
        match_states,
        False,
        False,
        WbMode.drop,
    )
    var s_other = _bs_find_or_add(c_other, sets_bits, hashes, index, nw)

    # Per-seed reverse closures, memoized lazily (closure distributes
    # over union). Two variants: mid-line and just-after-'\n'.
    var gslot = List[Int](fill=-1, length=n)
    var gslot_p = gslot.unsafe_ptr()
    var gval_o = List[_StateBits]()
    var gval_n = List[_StateBits]()
    var gvo_p = gval_o.unsafe_ptr()
    var gvn_p = gval_n.unsafe_ptr()
    var ngval = 0
    var one_seed = List[Int](fill=0, length=1)
    var need_nl_variant = has_bol_ml or _bs_any(eol_bits)

    # Pending BOL kinds are stepped past only where they resolve (see
    # `_rev_step`): never for BOL, on the '\n' class for BOL_MULTILINE.
    var bol_bits = _StateBits(0)
    var bol_ml_bits = _StateBits(0)
    for s in range(n):
        if kinds_p[unsafe_offset=s] != NFAStateKind.anchor:
            continue
        match anchors_p[unsafe_offset=s]:
            case .bol:
                _bs_set(bol_bits, s)
            case .bol_multiline:
                _bs_set(bol_bits, s)
                _bs_set(bol_ml_bits, s)
            case _:
                pass

    # An EOL anchor behind one of them: not for this lane. Only a union
    # that has both kinds pays for the walk that finds out.
    if _bs_any(bol_bits) and _bs_any(eol_bits):
        if _eol_behind_bol(nfa, preds, _bs_members(bol_bits, nw)):
            return result^

    var ml_slot = List[Int](fill=-1, length=n)
    var ml_slot_p = ml_slot.unsafe_ptr()
    var ml_back = List[_StateBits]()

    var rows = List[SIMD[DType.int32, 256]]()
    var bounds = _class_bounds(flat.reps)
    var bounds_p = bounds.unsafe_ptr()
    var cur = 0
    # Members stepped over plus members of the closures built: see
    # SET_DFA_WORK_BUDGET.
    var work = 0
    var budget = SET_DFA_WORK_BUDGET * max(1, len(nfa.pattern_starts) // 16)
    while cur < len(sets_bits):
        if len(sets_bits) > RDFA_STATE_CAP or work > budget:
            return result^
        # Union of predecessors of every member that may be stepped past.
        var cur_bits = sets_bits.unsafe_ptr()[unsafe_offset=cur]
        var step_bits = cur_bits & ~bol_bits
        var pu = _StateBits(0)
        for l in range(nw):
            var w = step_bits[l]
            while w != 0:
                var t = 64 * l + Int(count_trailing_zeros(w))
                w &= w - 1
                work += 1
                pu = pu | pbits_p[unsafe_offset=t]
        var pu_nl = pu
        if has_bol_ml:
            var bm = cur_bits & bol_ml_bits
            for l in range(nw):
                var w = bm[l]
                while w != 0:
                    var t = 64 * l + Int(count_trailing_zeros(w))
                    w &= w - 1
                    # Predecessors of everything that reaches the
                    # anchor without consuming (`_bol_ml_back`), not of
                    # the anchor alone. Once per anchor.
                    var slot = ml_slot_p[unsafe_offset=t]
                    if slot < 0:
                        var back = _StateBits(0)
                        for u in _bol_ml_back(nfa, preds, t):
                            back = back | pbits_p[unsafe_offset=u]
                        slot = len(ml_back)
                        ml_back.append(back)
                        ml_slot_p[unsafe_offset=t] = slot
                    pu_nl = pu_nl | ml_back.unsafe_ptr()[unsafe_offset=slot]

        # The row is written in place, a class's span at a time (see
        # static_dfa `_cells_fill`).
        rows.append(SIMD[DType.int32, 256](-1))
        var row = _row_cells(rows.unsafe_ptr()).unsafe_offset(cur * 256)
        for ci in range(nclasses):
            var is_nl = ci == nl_class
            var raw = (pu_nl if is_nl else pu) & acc_p[unsafe_offset=ci]
            var closed = _StateBits(0)
            var live = False
            for l in range(nw):
                var w = raw[l]
                if w != 0:
                    live = True
                while w != 0:
                    var p = 64 * l + Int(count_trailing_zeros(w))
                    w &= w - 1
                    work += 1
                    var slot = gslot_p[unsafe_offset=p]
                    if slot < 0:
                        one_seed[0] = p
                        var g_o = _rev_flat_closure(
                            kinds,
                            anchors,
                            pred_data,
                            pred_off,
                            pred_len,
                            one_seed,
                            False,
                            False,
                            WbMode.drop,
                        )
                        var g_n = g_o
                        if need_nl_variant:
                            g_n = _rev_flat_closure(
                                kinds,
                                anchors,
                                pred_data,
                                pred_off,
                                pred_len,
                                one_seed,
                                False,
                                True,
                                WbMode.drop,
                            )
                        for l2 in range(nw):
                            work += Int(pop_count(g_o[l2]))
                        gval_o.append(g_o)
                        gval_n.append(g_n)
                        gvo_p = gval_o.unsafe_ptr()
                        gvn_p = gval_n.unsafe_ptr()
                        slot = ngval
                        ngval += 1
                        gslot_p[unsafe_offset=p] = slot
                    if is_nl:
                        closed = closed | gvn_p[unsafe_offset=slot]
                    else:
                        closed = closed | gvo_p[unsafe_offset=slot]
            if not live:
                continue  # dead: the walk stops here
            var tid = _bs_find_or_add(closed, sets_bits, hashes, index, nw)
            _cells_fill(
                row,
                bounds_p[unsafe_offset=ci],
                bounds_p[unsafe_offset=ci + 1] - 1,
                Int32(tid),
            )
        cur += 1

    # Materialize member lists (ascending, matching the sorted order) and
    # the flat table in discovery order.
    var n_sets = len(sets_bits)
    var sets = List[List[Int]]()
    for si in range(n_sets):
        sets.append(_bs_members(sets_bits.unsafe_get(si), nw))
    # One 256-lane vector store per row, into a table allocated without a
    # `fill=` (see static_dfa `_edfa_finish`): every row is stored whole.
    var table = List[Int](unsafe_uninit_length=n_sets * 256)
    var table_p = table.unsafe_ptr().unsafe_bitcast[Int64]()
    var rows_p = rows.unsafe_ptr()
    for si in range(n_sets):
        table_p.unsafe_offset(si * 256).unsafe_store(
            rows_p[unsafe_offset=si].cast[DType.int64]()
        )

    return _rdfa_finish(nfa, preds, sets, table^, s_end, s_nl, s_other, result^)


def _build_reverse_dfa_list(nfa: NFA) -> ReverseDFA:
    """The original List-based reverse determinization.

    Kept verbatim as (a) the fallback for NFAs past the bitset capacity
    (EDFA_NFA_CAP) and (b) the verification reference the bitset builder
    is asserted byte-identical against. Same discovery order, same
    `_rdfa_finish` tail.
    """
    var result = ReverseDFA()

    var preds = _reverse_edges(nfa)
    if _eol_behind_bol(nfa, preds, _bol_states(nfa)):
        return result^
    var class_of = List[Int](unsafe_uninit_length=256)
    var reps = _byte_classes(nfa, class_of)

    # Seeds: the MATCH states, closed in each end context.
    var match_states = List[Int]()
    for s in range(len(nfa.states)):
        if nfa.states[s].kind == NFAStateKind.match:
            match_states.append(s)

    var sets = List[List[Int]]()
    var fps = List[Int]()
    var index = new_set_index()

    var c_end = List[Int]()
    _rev_closure(
        nfa, preds, match_states.copy(), c_end, at_end=True, on_newline=True
    )
    var s_end = _rev_find_or_add(c_end^, sets, fps, index)
    var c_nl = List[Int]()
    _rev_closure(
        nfa, preds, match_states.copy(), c_nl, at_end=False, on_newline=True
    )
    var s_nl = _rev_find_or_add(c_nl^, sets, fps, index)
    var c_other = List[Int]()
    _rev_closure(
        nfa, preds, match_states.copy(), c_other, at_end=False, on_newline=False
    )
    var s_other = _rev_find_or_add(c_other^, sets, fps, index)

    var table = List[Int]()
    var cur = 0
    while cur < len(sets):
        if len(sets) > RDFA_STATE_CAP:
            return result^
        var class_targets = List[Int](fill=-1, length=len(reps))
        for ci in range(len(reps)):
            var byte = reps[ci]
            var raw = _rev_step(nfa, preds, sets[cur], byte)
            if len(raw) == 0:
                continue  # dead: the walk stops here
            var closed = List[Int]()
            _rev_closure(
                nfa,
                preds,
                raw^,
                closed,
                at_end=False,
                on_newline=byte == Int(CHAR_NEWLINE),
            )
            class_targets[ci] = _rev_find_or_add(closed^, sets, fps, index)
        for byte in range(256):
            table.append(class_targets[class_of[byte]])
        cur += 1

    return _rdfa_finish(nfa, preds, sets, table^, s_end, s_nl, s_other, result^)


def _rdfa_finish(
    nfa: NFA,
    preds: List[List[Int]],
    sets: List[List[Int]],
    var table: List[Int],
    s_end: Int,
    s_nl: Int,
    s_other: Int,
    var result: ReverseDFA,
) -> ReverseDFA:
    """Slices and assembly — shared by the bitset builder and the
    List-based fallback, taking the discovered sets and the flat table in
    discovery order."""
    var n = len(sets)
    result.pool = List[Int]()
    result.norm_off = List[Int](fill=0, length=n)
    result.norm_len = List[Int](fill=0, length=n)
    result.bol0_off = List[Int](fill=0, length=n)
    result.bol0_len = List[Int](fill=0, length=n)
    result.bolnl_off = List[Int](fill=0, length=n)
    result.bolnl_len = List[Int](fill=0, length=n)
    # One NFA-state -> pattern-id map for the whole finish: scanning every
    # pattern against every member per state was O(patterns x members)
    # List reads — ~17 s for a 456-state reverse DFA over 100 literals.
    # The BOL walks are skipped outright when the union has no BOL anchor
    # (they return empty then): they allocate a visited array per member
    # anchor and walk the predecessor lists.
    var start_id_of = _start_id_map(nfa)
    var has_bol = _nfa_has_bol(nfa)
    for s in range(n):
        var sn = _pool_slice(
            result.pool, _start_ids_mapped(start_id_of, sets[s])
        )
        result.norm_off[s] = sn[0]
        result.norm_len[s] = sn[1]
        var s0 = _pool_slice(
            result.pool,
            _bol_start_ids(nfa, preds, sets[s], True) if has_bol else List[
                Int
            ](),
        )
        result.bol0_off[s] = s0[0]
        result.bol0_len[s] = s0[1]
        var sl = _pool_slice(
            result.pool,
            _bol_start_ids(nfa, preds, sets[s], False) if has_bol else List[
                Int
            ](),
        )
        result.bolnl_off[s] = sl[0]
        result.bolnl_len[s] = sl[1]
    if len(result.pool) == 0:
        result.pool.append(0)

    result.valid = True
    result.num_states = n
    result.table = table^
    result.seed_at_end = s_end
    result.seed_at_nl = s_nl
    result.seed_other = s_other
    return result^


# --- Comptime materialization helpers ---------------------------------------


def rdfa_slices_arr[n: Int](d: ReverseDFA) -> Array[Int32, n]:
    """Per-state slice metadata, 6 Int32 per state:
    (norm_off, norm_len, bol0_off, bol0_len, bolnl_off, bolnl_len)."""
    var arr = Array[Int32, n](fill=0)
    for s in range(d.num_states):
        arr[6 * s + 0] = Int32(d.norm_off[s])
        arr[6 * s + 1] = Int32(d.norm_len[s])
        arr[6 * s + 2] = Int32(d.bol0_off[s])
        arr[6 * s + 3] = Int32(d.bol0_len[s])
        arr[6 * s + 4] = Int32(d.bolnl_off[s])
        arr[6 * s + 5] = Int32(d.bolnl_len[s])
    return arr^


def rdfa_view(d: ReverseDFA) -> ReverseView:
    """Comptime: the scalar half, for the same symbol-length reason
    RoseView exists (see set_rose.mojo)."""
    var v = ReverseView()
    v.num_states = d.num_states
    v.seed_at_end = d.seed_at_end
    v.seed_at_nl = d.seed_at_nl
    v.seed_other = d.seed_other
    return v^


struct ReverseView(Copyable, Movable):
    """POD scalars for the walker; tables arrive as Arrays."""

    var num_states: Int
    var seed_at_end: Int
    var seed_at_nl: Int
    var seed_other: Int

    def __init__(out self):
        self.num_states = 1
        self.seed_at_end = 0
        self.seed_at_nl = 0
        self.seed_other = 0


# --- Runtime walker ----------------------------------------------------------


@always_inline
def _record[
    pn: Int, //, pool: Array[Int32, pn]
](off: Int, n: Int, pos: Int, mut starts: List[Int]):
    """Positions arrive in decreasing order, so every write is an
    improvement — the last one per id is the leftmost start."""
    ref pl = global_constant[pool]()
    for i in range(n):
        var id = Int(pl.unsafe_get(off + i))
        if id < len(starts):
            starts[id] = pos


def reverse_som[
    origin: Origin,
    pn: Int,
    sn: Int,
    //,
    d: ReverseView,
    table: StringLiteral,
    pool: Array[Int32, pn],
    slices: Array[Int32, sn],
    bounded: Bool = False,
](
    input: Span[Byte, origin],
    end: Int,
    num_patterns: Int,
    mut starts: List[Int],
    floor: Int = 0,
) -> Int:
    """Fill `starts[id]` with the leftmost start of a match of `id` ending
    at `end`, or leave it -1 when no match of `id` ends there.

    Returns where the walk stopped, so a caller can bound the bytes read.

    `starts` must be `num_patterns` long; the caller resets it per end.

    `bounded` (comptime) stops at `floor`, for a scan from an offset: the
    leftmost start is then the leftmost one that is `>= floor`. The byte
    before `floor` is still read, as the context of a match starting there.
    """
    # Comptime arrays bound to the binary's constant data (no copy).
    var tbl = table.ptr().unsafe_bitcast[Int32]()
    ref sl = global_constant[slices]()
    var input_len = len(input)
    var cur: Int
    if end >= input_len:
        cur = d.seed_at_end
    elif input.unsafe_get(end) == CHAR_NEWLINE:
        cur = d.seed_at_nl
    else:
        cur = d.seed_other

    var pos = end
    while True:
        var base = 6 * cur
        _record[pool=pool](
            Int(sl.unsafe_get(base)),
            Int(sl.unsafe_get(base + 1)),
            pos,
            starts,
        )
        if pos == 0:
            _record[pool=pool](
                Int(sl.unsafe_get(base + 2)),
                Int(sl.unsafe_get(base + 3)),
                pos,
                starts,
            )
            return pos
        if input.unsafe_get(pos - 1) == CHAR_NEWLINE:
            _record[pool=pool](
                Int(sl.unsafe_get(base + 4)),
                Int(sl.unsafe_get(base + 5)),
                pos,
                starts,
            )
        comptime if bounded:
            if pos <= floor:
                return pos
        var nxt = Int(
            tbl[unsafe_offset=cur * 256 + Int(input.unsafe_get(pos - 1))]
        )
        if nxt < 0:
            return pos
        cur = nxt
        pos -= 1


@always_inline
def _slice_has[
    pn: Int, //, pool: Array[Int32, pn]
](off: Int, n: Int, id: Int) -> Bool:
    """Is `id` in this pool slice (ids ascending)?"""
    ref pl = global_constant[pool]()
    for i in range(n):
        var v = Int(pl.unsafe_get(off + i))
        if v >= id:
            return v == id
    return False


def reverse_starts[
    origin: Origin,
    pn: Int,
    sn: Int,
    //,
    d: ReverseView,
    table: StringLiteral,
    pool: Array[Int32, pn],
    slices: Array[Int32, sn],
](
    input: Span[Byte, origin],
    id: Int,
    end: Int,
    floor: Int,
    mut bits: List[UInt64],
    off: Int,
):
    """EVERY start `>= floor` of a match of `id` ending at `end`, as a
    bitmap: bit `p - floor` of the words at `bits[off...]` is set for each
    such start `p`. The caller has zeroed `((end - floor) >> 6) + 1` words
    there.

    The same walk as `reverse_som`, stopped at `floor` and keeping every
    position instead of the last one. `scan_spans` asks this once per
    (id, end) whose leftmost start an earlier span has claimed, and then
    reads the next start from the bitmap each time its floor moves — a
    walk per floor made it quadratic.
    """
    var tbl = table.ptr().unsafe_bitcast[Int32]()
    ref sl = global_constant[slices]()
    var input_len = len(input)
    var cur: Int
    if end >= input_len:
        cur = d.seed_at_end
    elif input.unsafe_get(end) == CHAR_NEWLINE:
        cur = d.seed_at_nl
    else:
        cur = d.seed_other

    var pos = end
    while True:
        var base = 6 * cur
        var hit = _slice_has[pool=pool](
            Int(sl.unsafe_get(base)), Int(sl.unsafe_get(base + 1)), id
        )
        if pos == 0:
            hit = hit or _slice_has[pool=pool](
                Int(sl.unsafe_get(base + 2)), Int(sl.unsafe_get(base + 3)), id
            )
        elif input.unsafe_get(pos - 1) == CHAR_NEWLINE:
            hit = hit or _slice_has[pool=pool](
                Int(sl.unsafe_get(base + 4)), Int(sl.unsafe_get(base + 5)), id
            )
        if hit:
            var bit = pos - floor
            bits[off + (bit >> 6)] |= UInt64(1) << UInt64(bit & 63)
        if pos <= floor:
            return
        var nxt = Int(
            tbl[unsafe_offset=cur * 256 + Int(input.unsafe_get(pos - 1))]
        )
        if nxt < 0:
            return
        cur = nxt
        pos -= 1
