"""Multi-accept eager DFA: the general block engine for pattern sets
(phase 2 of MULTIPATTERN_PLAN.md).

Determinizes `.*?(P0|P1|...)` at compile time: the unanchored start
closure is folded into every state, so the automaton never dies and
never restarts, and each state's report slice names exactly the
patterns whose match ends there. One Int16 table lookup per byte, no
per-pattern work.

Reporting uses a flat id pool with three per-state slices, all sorted
ascending and deduped at build time:
- norm:  ids reported at every arrival in this state
- nl:    ids reported when the NEXT byte is '\\n' (EOL_MULTILINE)
- end:   ids reported at end of input (EOL / EOL_MULTILINE)

States are permuted so slice-carrying states occupy ids
[0, num_report_states): the hot-loop "any report here?" test is one
integer compare. Identical slices share pool storage.

Acceleration mirrors static_dfa.mojo (self-loop states SIMD-scan to
their next exit byte) under the phase-2 hard rule: a state with ANY
report slice is never accelerated, so a skip provably cannot cross a
reporting position.

Sets whose determinization exceeds MDFA_STATE_CAP, or whose EOL
continuations hit constructs the build cannot resolve (word boundaries
already disqualify via can_use_dfa), stay on the fallback ladder
(bit-parallel NFA in phase 3; tagged Pike today).
"""

from std.bit import count_trailing_zeros
from std.builtin.globals import global_constant
from std.collections import Array
from std.math import max
from std.sys import simd_width_of

from .ast import AnchorKind
from .constants import CHAR_NEWLINE
from .dfa import _epsilon_closure
from .nfa import NFA, NFAStateKind
from .set_pike import KeepScanning, ReportGate, SetMatch
from .simd_kernels import (
    AccelSet,
    _class_contains,
    accel_pack,
    accel_unpack,
    find_in_class,
    nibble_table_from,
)
from .simd_scan import first_lane_index, lane_bits
from .static_bytes import static_bytes
from .static_dfa import (
    EDFA_NFA_CAP,
    _FlatNFA,
    _StateBits,
    _bs_eq,
    _bs_hash_w,
    _bs_members,
    _bs_words,
    _byte_classes,
    _cells_fill,
    _class_bounds,
    _row_cells,
    _find_exit2,
    _flat_closure,
    WbMode,
)

# Determinization cap. The plan's open call starts this high: getting
# sets onto the table walk is worth real compile time, and the
# compile-time dashboard (tools/compile_dashboard.py) is the check that
# brings it down only if a measured number turns unreasonable.
comptime MDFA_STATE_CAP = 512

# Bound on the determinization work, in member-class visits (the inner
# loop of both set determinizers; ~50 us each in the comptime
# interpreter), for the unions `_needs_more_sets` cannot rule out up
# front. Far above every table that fits the state cap, because a set that
# loses its table loses throughput. Per 16 patterns: the restart keeps the
# first states of every pattern in every set, so the work of a union grows
# with the number of patterns without being a blowup.
comptime SET_DFA_WORK_BUDGET = 1 << 19


def _min_steps(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    takes: List[Bool],
    edges: List[Int],
    edge_off: List[Int],
    seeds: List[Int],
    reverse: Bool,
    real: Bool,
) -> List[Int]:
    """Fewest bytes consumed between `seeds` and each state over `edges`
    (`edge_off[s] .. edge_off[s + 1]` are the ones of state `s`), -1 when
    unreachable. A byte is charged to the NFA state that consumes it,
    which is the source of the edge going forward and its target in
    `reverse`.

    `real` counts only steps the determinizer is sure to take: no anchor,
    except the ones that hold where the walk starts (`^` going forward,
    `$` in reverse), and no class without a member. Otherwise every edge
    counts, so the result is a lower bound whatever the anchors do."""
    var n = len(kinds)
    var dist = List[Int](fill=-1, length=n)
    var dp = dist.unsafe_ptr()
    var kp = kinds.unsafe_ptr()
    var ap = anchors.unsafe_ptr()
    var takes_p = takes.unsafe_ptr()
    var ep = edges.unsafe_ptr()
    var op = edge_off.unsafe_ptr()
    # `queue` holds the states one byte further, a segment per level;
    # `stack` the current level's. A state's edges are followed once, so
    # neither gets more than one entry per edge. Raw buffers: a List
    # append is ~16 us in the comptime interpreter and a pop ~46.
    var room = len(edges) + len(seeds) + 1
    var stack = List[Int](unsafe_uninit_length=room)
    var queue = List[Int](unsafe_uninit_length=room)
    var sp = stack.unsafe_ptr()
    var qp = queue.unsafe_ptr()
    var top = len(seeds)
    for i in range(top):
        sp[unsafe_offset=i] = seeds[i]
    var head = 0
    var tail = 0
    var d = 0
    while top > 0:
        while top > 0:
            top -= 1
            var s = sp[unsafe_offset=top]
            if dp[unsafe_offset=s] >= 0:
                continue
            dp[unsafe_offset=s] = d
            for e in range(op[unsafe_offset=s], op[unsafe_offset=s + 1]):
                var t = ep[unsafe_offset=e]
                if dp[unsafe_offset=t] >= 0:
                    continue
                var by = t if reverse else s
                var kind = kp[unsafe_offset=by]
                if kind.is_consuming():
                    if real and not takes_p[unsafe_offset=by]:
                        continue
                    qp[unsafe_offset=tail] = t
                    tail += 1
                    continue
                if real and kind == NFAStateKind.anchor:
                    var at = ap[unsafe_offset=by]
                    var holds = (
                        at.is_eol_kind() if reverse else at.is_bol_kind()
                    )
                    if d > 0 or not holds:
                        continue
                sp[unsafe_offset=top] = t
                top += 1
        while head < tail:
            sp[unsafe_offset=top] = qp[unsafe_offset=head]
            top += 1
            head += 1
        d += 1
    return dist^


def _step_count_exceeds(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    takes: List[Bool],
    edges: List[Int],
    edge_off: List[Int],
    seeds: List[Int],
    reverse: Bool,
    all_real: Bool,
    cap: Int,
) -> Bool:
    """Is some consuming state surely reached, and by `cap` bytes at
    least? Consuming, because a closed set does not list every epsilon
    state on the way."""
    var real = _min_steps(
        kinds,
        anchors,
        takes,
        edges,
        edge_off,
        seeds,
        reverse,
        not all_real,
    )
    var far = List[Int]()
    var rp = real.unsafe_ptr()
    var kp = kinds.unsafe_ptr()
    for s in range(len(real)):
        if rp[unsafe_offset=s] >= cap and kp[unsafe_offset=s].is_consuming():
            if all_real:
                return True
            far.append(s)
    if len(far) == 0:
        return False
    var lower = _min_steps(
        kinds,
        anchors,
        takes,
        edges,
        edge_off,
        seeds,
        reverse,
        False,
    )
    for s in far:
        if lower[s] == real[s]:
            return True
    return False


def _needs_more_sets(nfa: NFA, reverse: Bool, cap: Int) -> Bool:
    """Comptime: is the determinization of this union — of its reverse,
    from the MATCH states — certain to discover more than `cap` state
    sets? Decided without building one; False means "not certain".

    If the consuming state at the end of a path of `d` bytes from the start
    cannot be reached in fewer, the `d + 1` sets along that path all differ:
    the one after `i` bytes holds the path's `i`-th state, which no set
    after fewer bytes can hold. (The folded restart only adds shorter
    paths.) `a{1,2000}b` therefore has over 2000 sets, and exploring them
    up to the cap took 7 s before the lane was dropped anyway.

    Reversed, nothing is folded in, and the longest path counts as well: a
    set after `i` bytes holds only states with some path of `i` bytes to a
    MATCH, so none whose LONGEST one is shorter. Read backwards the ladder
    above reaches every rung in one byte and then loses one rung per byte
    — 67 s to the cap.
    """
    var n = len(nfa.states)
    if n <= cap:
        return False
    # What the searches read of each state; `takes` is False for a class
    # no byte is in.
    var kinds = List[NFAStateKind](fill=NFAStateKind.split, length=n)
    var anchors = List[AnchorKind](fill=AnchorKind.none, length=n)
    var takes = List[Bool](fill=True, length=n)
    # The edges, forwards and backwards, as flat lists.
    var fwd = List[Int](capacity=2 * n)
    var fwd_off = List[Int](fill=0, length=n + 1)
    var back_off = List[Int](fill=0, length=n + 2)
    var kp = kinds.unsafe_ptr()
    var ap = anchors.unsafe_ptr()
    var tp = takes.unsafe_ptr()
    var bp = back_off.unsafe_ptr()
    var fo = fwd_off.unsafe_ptr()
    var sp = nfa.states.unsafe_ptr()
    var cp = nfa.charsets.unsafe_ptr()
    # Without an anchor or an empty class every step is a real one, and
    # one search answers for both.
    var all_real = True
    for s in range(n):
        ref st = sp[unsafe_offset=s]
        var kind = st.kind
        kp[unsafe_offset=s] = kind
        match kind:
            case .anchor:
                ap[unsafe_offset=s] = st.anchor_type
                all_real = False
            case .char:
                if st.char_value > 255:
                    tp[unsafe_offset=s] = False
                    all_real = False
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                var bits = ~cs.bitmap if cs.negated else cs.bitmap
                if not cs.bitmap_valid or bits.reduce_or() == 0:
                    tp[unsafe_offset=s] = False
                    all_real = False
            case _:
                pass
        if kind != NFAStateKind.match:
            var t1 = st.out1
            if t1 >= 0 and t1 < n:
                fwd.append(t1)
                bp[unsafe_offset=t1 + 2] = bp[unsafe_offset=t1 + 2] + 1
            if kind == NFAStateKind.split:
                var t2 = st.out2
                if t2 >= 0 and t2 < n:
                    fwd.append(t2)
                    bp[unsafe_offset=t2 + 2] = bp[unsafe_offset=t2 + 2] + 1
        fo[unsafe_offset=s + 1] = len(fwd)
    var starts = List[Int]()
    if not reverse:
        starts.append(nfa.start)
        return _step_count_exceeds(
            kinds, anchors, takes, fwd, fwd_off, starts, False, all_real, cap
        )

    for t in range(n + 1):
        bp[unsafe_offset=t + 1] = bp[unsafe_offset=t + 1] + bp[unsafe_offset=t]
    var back = List[Int](fill=0, length=len(fwd))
    var fp = fwd.unsafe_ptr()
    for s in range(n):
        for e in range(fo[unsafe_offset=s], fo[unsafe_offset=s + 1]):
            var t = fp[unsafe_offset=e]
            var at = bp[unsafe_offset=t + 1]
            back.unsafe_ptr()[unsafe_offset=at] = s
            bp[unsafe_offset=t + 1] = at + 1
        if kp[unsafe_offset=s] == NFAStateKind.match:
            starts.append(s)
    # `back[back_off[t] .. back_off[t + 1]]` are now the predecessors of t.
    if _step_count_exceeds(
        kinds, anchors, takes, back, back_off, starts, True, all_real, cap
    ):
        return True

    # Longest paths to a MATCH, for the states where it is finite: a state
    # is decided once all its successors are, which a state on or before a
    # cycle never sees. `upper` takes every edge, `sure` only the ones the
    # determinizer takes (-1 = none does).
    var open = List[Int](fill=0, length=n)
    var opp = open.unsafe_ptr()
    for s in range(n):
        opp[unsafe_offset=s] = fo[unsafe_offset=s + 1] - fo[unsafe_offset=s]
    var upper = List[Int](fill=0, length=n)
    var sure = List[Int](fill=-1, length=n)
    var up = upper.unsafe_ptr()
    var su = sure.unsafe_ptr()
    for s in starts:
        su[unsafe_offset=s] = 0
    while len(starts) > 0:
        var t = starts.pop()
        var u = up[unsafe_offset=t]
        var v = su[unsafe_offset=t]
        if v >= cap and u == v and kp[unsafe_offset=t].is_consuming():
            return True
        for e in range(bp[unsafe_offset=t], bp[unsafe_offset=t + 1]):
            var s = back.unsafe_ptr()[unsafe_offset=e]
            var kind = kp[unsafe_offset=s]
            var step = 1 if kind.is_consuming() else 0
            if u + step > up[unsafe_offset=s]:
                up[unsafe_offset=s] = u + step
            var taken = v >= 0
            if step == 1:
                taken = taken and tp[unsafe_offset=s]
            elif kind == NFAStateKind.anchor:
                taken = taken and v == 0 and ap[unsafe_offset=s].is_eol_kind()
            if taken and v + step > su[unsafe_offset=s]:
                su[unsafe_offset=s] = v + step
            opp[unsafe_offset=s] = opp[unsafe_offset=s] - 1
            if opp[unsafe_offset=s] == 0:
                starts.append(s)
    return False


struct MultiDFA(Copyable, Movable):
    """Comptime-computed multi-accept DFA. Only ever exists as a
    comptime value; the runtime walker reads the materialized forms
    (the `table_bytes` string, the pool, `mdfa_slices_arr`)."""

    var valid: Bool
    var num_states: Int
    var num_report_states: Int
    var table: List[Int]  # num_states * 256; never dead (folded start)
    var start: Int  # entry state for position 0
    # Flat report pool + per-state slices (ids sorted asc, deduped).
    var pool: List[Int]
    var norm_off: List[Int]
    var norm_len: List[Int]
    var nl_off: List[Int]
    var nl_len: List[Int]
    var end_off: List[Int]
    var end_len: List[Int]
    var any_nl: Bool
    var any_end: Bool
    var accel: AccelSet

    def __init__(out self):
        """Invalid placeholder with one state (keeps downstream
        Array sizes nonzero)."""
        self.valid = False
        self.num_states = 1
        self.num_report_states = 0
        self.table = List[Int](fill=0, length=256)
        self.start = 0
        self.pool = List[Int](fill=0, length=1)
        self.norm_off = List[Int](fill=0, length=1)
        self.norm_len = List[Int](fill=0, length=1)
        self.nl_off = List[Int](fill=0, length=1)
        self.nl_len = List[Int](fill=0, length=1)
        self.end_off = List[Int](fill=0, length=1)
        self.end_len = List[Int](fill=0, length=1)
        self.any_nl = False
        self.any_end = False
        self.accel = AccelSet()


def _sorted_dedup(var ids: List[Int]) -> List[Int]:
    sort(ids)
    var out = List[Int]()
    for i in range(len(ids)):
        if len(out) == 0 or out[len(out) - 1] != ids[i]:
            out.append(ids[i])
    return out^


def _norm_report_ids(nfa: NFA, states: List[Int]) -> List[Int]:
    """Report ids of MATCH states in the closed set."""
    var ids = List[Int]()
    # Raw pointers: this runs per DFA state over its members, and in the
    # comptime interpreter `nfa.states[s].kind` is ~50 us a read.
    var sp = nfa.states.unsafe_ptr()
    var mp = states.unsafe_ptr()
    for i in range(len(states)):
        ref st = sp[unsafe_offset=mp[unsafe_offset=i]]
        if st.kind == NFAStateKind.match:
            if st.report_id >= 0:
                ids.append(st.report_id)
    return _sorted_dedup(ids^)


def _eol_report_ids(
    nfa: NFA, states: List[Int], at_end: Bool, mut resolvable: Bool
) -> List[Int]:
    """Report ids reachable by resolving EOL anchors in the set.

    at_end=True resolves EOL and EOL_MULTILINE (end of input);
    at_end=False resolves only EOL_MULTILINE (before '\\n'). The walk
    follows SPLIT/SAVE and *nested EOL anchors of a kind that also
    holds in the same context*. Any other anchor kind in the
    continuation cannot be resolved at build time — `resolvable` goes
    False and the caller abandons the DFA lane instead of silently
    under-reporting.
    """
    var ids = List[Int]()
    var num_states = len(nfa.states)
    var sp = nfa.states.unsafe_ptr()
    var mp = states.unsafe_ptr()
    for mi in range(len(states)):
        var s0 = mp[unsafe_offset=mi]
        if sp[unsafe_offset=s0].kind != NFAStateKind.anchor:
            continue
        var applicable = False
        match sp[unsafe_offset=s0].anchor_type:
            case .eol:
                applicable = at_end
            case .eol_multiline:
                applicable = True
            case _:
                pass
        if not applicable:
            continue
        var visited = List[Bool](length=num_states, fill=False)
        var stack: List[Int] = [nfa.states[s0].out1]
        while len(stack) > 0:
            var s = stack.pop()
            if s < 0 or s >= num_states or visited[s]:
                continue
            visited[s] = True
            var kind = nfa.states[s].kind
            match kind:
                case .match:
                    if nfa.states[s].report_id >= 0:
                        ids.append(nfa.states[s].report_id)
                case .split:
                    stack.append(nfa.states[s].out1)
                    stack.append(nfa.states[s].out2)
                case .save:
                    stack.append(nfa.states[s].out1)
                case .anchor:
                    var holds = False
                    match nfa.states[s].anchor_type:
                        case .eol:
                            holds = at_end
                        case .eol_multiline:
                            holds = True
                        case _:
                            pass
                    if holds:
                        stack.append(nfa.states[s].out1)
                    else:
                        # BOL kinds / EOL-at-end-only in nl context: not
                        # resolvable at build time.
                        resolvable = False
                case _:
                    if not at_end:
                        # Consuming continuation (e.g. `(?m)a$\nb`):
                        # satisfiable at a mid-input newline, but the
                        # transition function never advances through
                        # ANCHOR states, so the DFA cannot model it —
                        # abandon the lane rather than under-report. At
                        # end of input the same shape is provably dead
                        # (nothing can be consumed past the end), so
                        # ignoring it there is exact.
                        resolvable = False
    return _sorted_dedup(ids^)


def _set_fingerprint(closed: List[Int]) -> Int:
    """Cheap order-sensitive hash of a closed state set. Masked per step
    so the comptime interpreter never sees Int overflow."""
    var fp = len(closed)
    for i in range(len(closed)):
        fp = ((fp & 0xFFFFFFFF) * 31 + closed[i]) & 0x7FFFFFFFFFFF
    return fp


# Open-addressed index over discovered state sets. Must stay comfortably
# larger than both MDFA_STATE_CAP and RDFA_STATE_CAP (512 each) or the probe
# loop below could not find a free slot; 2048 keeps the load factor at 25%,
# so lookups land in one or two probes.
comptime _SET_INDEX_SIZE = 2048
comptime _SET_INDEX_MASK = _SET_INDEX_SIZE - 1


def new_set_index() -> List[Int]:
    """A fresh interning index. Each slot holds `set_index + 1`; 0 is empty.

    Zeroed by vector stores: `fill=` costs the comptime interpreter ~5 us
    per element, 10 ms per determinization for this table alone."""
    var index = List[Int](unsafe_uninit_length=_SET_INDEX_SIZE)
    var p = index.unsafe_ptr().unsafe_bitcast[Int64]()
    var zero = SIMD[DType.int64, 256](0)
    for i in range(0, _SET_INDEX_SIZE, 256):
        p.unsafe_offset(i).unsafe_store(zero)
    return index^


def _find_or_add_set(
    var closed: List[Int],
    mut sets: List[List[Int]],
    mut fps: List[Int],
    mut index: List[Int],
) -> Int:
    """Intern a closed state set, returning its id.

    This is the hot path of comptime determinization. It used to scan every
    set discovered so far — a fingerprint pre-filter kept the element-wise
    compare rare, but the scan itself is O(states) per transition, making the
    build O(states^2 x classes). At the 512-state cap that is millions of
    comparisons in the comptime interpreter, which is what the dashboard
    flagged at N=64.

    Hashing on the fingerprint makes it expected O(1). Sets are still appended
    in discovery order, so state numbering — and therefore the emitted
    transition table — is byte-identical to the linear scan.
    """
    var fp = _set_fingerprint(closed)
    var slot = fp & _SET_INDEX_MASK
    while True:
        var packed = index[slot]
        if packed == 0:
            fps.append(fp)
            sets.append(closed^)
            index[slot] = len(sets)  # store id + 1
            return len(sets) - 1
        var k = packed - 1
        if fps[k] == fp and sets[k] == closed:
            return k
        slot = (slot + 1) & _SET_INDEX_MASK


def _pool_slice(mut pool: List[Int], ids: List[Int]) -> Tuple[Int, Int]:
    """Append `ids` to the pool, sharing an existing identical run."""
    var n = len(ids)
    if n == 0:
        return (0, 0)
    var limit = len(pool) - n
    for off in range(limit + 1):
        var same = True
        for i in range(n):
            if pool[off + i] != ids[i]:
                same = False
                break
        if same:
            return (off, n)
    var off = len(pool)
    for i in range(n):
        pool.append(ids[i])
    return (off, n)


def build_multi_dfa(nfa: NFA, enabled: Bool) -> MultiDFA:
    """Full subset construction with the start closure folded into every
    transition — runs at compile time.

    Returns an invalid placeholder when disabled (set routed elsewhere),
    when determinization exceeds MDFA_STATE_CAP, or when an EOL
    continuation is not resolvable at build time.

    Shaped for the comptime interpreter like `build_eager_dfa`
    (static_dfa.mojo): state sets are SIMD bitsets, per-state metadata is
    read out of the NFA exactly once, continuation closures are memoized
    by target state, and the folded restart is one precomputed bitset OR.
    Discovery order matches the List-based form exactly, so state
    numbering — and every materialized table, pool, and slice — is
    byte-identical; `_build_multi_dfa_list` keeps the original as the
    over-capacity fallback and the verification reference.
    """
    var result = MultiDFA()
    if not enabled:
        return result^
    if _needs_more_sets(nfa, reverse=False, cap=MDFA_STATE_CAP):
        return result^
    if len(nfa.states) > EDFA_NFA_CAP:
        return _build_multi_dfa_list(nfa)

    var n = len(nfa.states)

    # --- Byte classes + one flat pass over the NFA (see _FlatNFA). ---
    var flat = _FlatNFA(nfa)
    var nclasses = flat.nclasses
    var nl_class = flat.nl_class
    ref kinds = flat.kinds
    ref out1s = flat.out1s
    ref out2s = flat.out2s
    ref anchors = flat.anchors
    ref cls_mask = flat.cls_mask
    ref consuming_bits = flat.consuming_bits
    var has_bol_ml = flat.has_bol_ml

    # --- The folded unanchored restart, precomputed per context. ---
    var start_o = _flat_closure(
        kinds, out1s, out2s, anchors, nfa.start, False, False, WbMode.drop
    )
    var start_n = _flat_closure(
        kinds, out1s, out2s, anchors, nfa.start, False, True, WbMode.drop
    )

    # --- Continuation closures, memoized by target state. ---
    # Read and written through raw pointers, like every List in the loops
    # below (~0.5 us an access in the comptime interpreter; `unsafe_get`
    # ~26, `list[i] = x` ~47); pointers to Lists that grow are re-taken
    # after each append.
    var nw = _bs_words(n)
    var ncw = (nclasses + 63) >> 6
    var tslot = List[Int](fill=-1, length=n)
    var gslot = List[Int](fill=-1, length=n)
    var gval_o = List[_StateBits]()
    var gval_n = List[_StateBits]()
    var tslot_p = tslot.unsafe_ptr()
    var gslot_p = gslot.unsafe_ptr()
    var gvo_p = gval_o.unsafe_ptr()
    var gvn_p = gval_n.unsafe_ptr()
    var ngval = 0
    var out1_p = out1s.unsafe_ptr()
    var cm_p = cls_mask.unsafe_ptr()

    # --- Set interning: bitsets + hash + the open-addressed index. ---
    var sets_bits = List[_StateBits]()
    var hashes = List[UInt64]()
    var index = new_set_index()

    # Entry state: position 0 (both BOL kinds hold).
    var entry = _flat_closure(
        kinds, out1s, out2s, anchors, nfa.start, True, True, WbMode.drop
    )
    var s0 = _bs_find_or_add(entry, sets_bits, hashes, index, nw)

    var rows = List[SIMD[DType.int32, 256]]()
    var accu = List[_StateBits](fill=_StateBits(0), length=nclasses)
    var accu_gen = List[Int](fill=-1, length=nclasses)
    var accu_p = accu.unsafe_ptr()
    var agen_p = accu_gen.unsafe_ptr()
    var bounds = _class_bounds(flat.reps)
    var bounds_p = bounds.unsafe_ptr()
    var gen = 0
    var cur = 0
    var work = 0
    var budget = SET_DFA_WORK_BUDGET * max(1, len(nfa.pattern_starts) // 16)
    while cur < len(sets_bits):
        if len(sets_bits) > MDFA_STATE_CAP or work > budget:
            return result^  # state blowup: fall down the ladder

        var cur_bits = (
            sets_bits.unsafe_ptr()[unsafe_offset=cur] & consuming_bits
        )
        gen += 1
        for l in range(nw):
            var w = cur_bits[l]
            while w != 0:
                var s = 64 * l + Int(count_trailing_zeros(w))
                w &= w - 1
                var slot = gslot_p[unsafe_offset=s]
                if slot < 0:
                    var t = out1_p[unsafe_offset=s]
                    if t < 0:
                        continue  # dangling out — accepts into nothing
                    slot = tslot_p[unsafe_offset=t]
                    if slot < 0:
                        var c_o = _flat_closure(
                            kinds,
                            out1s,
                            out2s,
                            anchors,
                            t,
                            False,
                            False,
                            WbMode.drop,
                        )
                        var c_n = c_o
                        if has_bol_ml:
                            c_n = _flat_closure(
                                kinds,
                                out1s,
                                out2s,
                                anchors,
                                t,
                                False,
                                True,
                                WbMode.drop,
                            )
                        gval_o.append(c_o)
                        gval_n.append(c_n)
                        gvo_p = gval_o.unsafe_ptr()
                        gvn_p = gval_n.unsafe_ptr()
                        slot = ngval
                        ngval += 1
                        tslot_p[unsafe_offset=t] = slot
                    gslot_p[unsafe_offset=s] = slot
                var g_o = gvo_p[unsafe_offset=slot]
                var cm = cm_p[unsafe_offset=s]
                for cw in range(ncw):
                    var cwbits = cm[cw]
                    while cwbits != 0:
                        var ci = 64 * cw + Int(count_trailing_zeros(cwbits))
                        cwbits &= cwbits - 1
                        work += 1
                        var gv = g_o
                        if ci == nl_class and has_bol_ml:
                            gv = gvn_p[unsafe_offset=slot]
                        if agen_p[unsafe_offset=ci] == gen:
                            accu_p[unsafe_offset=ci] = (
                                accu_p[unsafe_offset=ci] | gv
                            )
                        else:
                            agen_p[unsafe_offset=ci] = gen
                            accu_p[unsafe_offset=ci] = gv

        # Every transition is live: the restart seeds join every target.
        # The row is written in place, a class's span at a time (see
        # static_dfa `_cells_fill`).
        rows.append(SIMD[DType.int32, 256](0))
        var row = _row_cells(rows.unsafe_ptr()).unsafe_offset(cur * 256)
        for ci in range(nclasses):
            var closed = start_n if ci == nl_class else start_o
            if agen_p[unsafe_offset=ci] == gen:
                closed = closed | accu_p[unsafe_offset=ci]
            var tid = _bs_find_or_add(closed, sets_bits, hashes, index, nw)
            _cells_fill(
                row,
                bounds_p[unsafe_offset=ci],
                bounds_p[unsafe_offset=ci + 1] - 1,
                Int32(tid),
            )
        cur += 1

    # Materialize member lists (ascending, matching the sorted closures of
    # the List-based form) for the report-slice helpers.
    var n_sets = len(sets_bits)
    var sets = List[List[Int]]()
    for si in range(n_sets):
        sets.append(_bs_members(sets_bits.unsafe_get(si), nw))

    return _mdfa_finish(nfa, sets, rows^, s0, result^)


def _bs_find_or_add(
    closed: _StateBits,
    mut sets_bits: List[_StateBits],
    mut hashes: List[UInt64],
    mut index: List[Int],
    nw: Int = 64,
) -> Int:
    """Intern a bitset state set via the open-addressed index.

    Same insertion-order contract as `_find_or_add_set`, so state
    numbering is unchanged; only the fingerprint function differs, which
    the numbering never depends on. `nw` is the number of words the sets
    can occupy (`_bs_words`), for the hash; the index, the hashes and the
    sets are read through raw pointers (~0.5 us a read in the comptime
    interpreter, `list[i]` ~50).
    """
    var h = _bs_hash_w(closed, nw)
    var slot = Int(h & UInt64(_SET_INDEX_MASK))
    var index_p = index.unsafe_ptr()
    var hashes_p = hashes.unsafe_ptr()
    var sets_p = sets_bits.unsafe_ptr()
    while True:
        var packed = index_p[unsafe_offset=slot]
        if packed == 0:
            hashes.append(h)
            sets_bits.append(closed)
            index_p[unsafe_offset=slot] = len(sets_bits)  # store id + 1
            return len(sets_bits) - 1
        var k = packed - 1
        if hashes_p[unsafe_offset=k] == h and _bs_eq(
            sets_p[unsafe_offset=k], closed
        ):
            return k
        slot = (slot + 1) & _SET_INDEX_MASK


def _mdfa_finish(
    nfa: NFA,
    sets: List[List[Int]],
    var rows: List[SIMD[DType.int32, 256]],
    s0: Int,
    var result: MultiDFA,
) -> MultiDFA:
    """Report slices, permutation, acceleration, and assembly — shared by
    the bitset builder and the List-based fallback, taking the discovered
    sets and the transition table in discovery order as one SIMD row per
    state (permutation and the acceleration exit scan then run on lanes,
    which the comptime interpreter executes at scalar-arithmetic cost,
    instead of n x 256 List element accesses)."""
    var n = len(sets)
    var resolvable = True
    var norm = List[List[Int]]()
    var nl = List[List[Int]]()
    var endl = List[List[Int]]()
    for si in range(n):
        norm.append(_norm_report_ids(nfa, sets[si]))
        nl.append(_eol_report_ids(nfa, sets[si], False, resolvable))
        endl.append(_eol_report_ids(nfa, sets[si], True, resolvable))
    if not resolvable:
        return result^

    # Permute states so slice-carrying states occupy [0, num_report):
    # the per-byte "any report?" test becomes one integer compare.
    var perm = List[Int](fill=-1, length=n)
    var next_id = 0
    for s in range(n):
        if len(norm[s]) > 0 or len(nl[s]) > 0 or len(endl[s]) > 0:
            perm[s] = next_id
            next_id += 1
    var num_report = next_id
    for s in range(n):
        if perm[s] < 0:
            perm[s] = next_id
            next_id += 1

    # Renumber cell by cell through raw pointers: ~1 us a cell in the
    # comptime interpreter, where the lane form paid a ~12 us lane write
    # per cell (and ~150 us per write of the 1024-lane permutation).
    var new_rows = List[SIMD[DType.int32, 256]](
        fill=SIMD[DType.int32, 256](0), length=n
    )
    var perm_p = perm.unsafe_ptr()
    var old_cells = _row_cells(rows.unsafe_ptr())
    var new_cells = _row_cells(new_rows.unsafe_ptr())
    for s in range(n):
        var src = old_cells.unsafe_offset(s * 256)
        var dst = new_cells.unsafe_offset(perm_p[unsafe_offset=s] * 256)
        for byte in range(256):
            dst[unsafe_offset=byte] = Int32(
                perm_p[unsafe_offset=Int(src[unsafe_offset=byte])]
            )

    result.pool = List[Int]()
    result.norm_off = List[Int](fill=0, length=n)
    result.norm_len = List[Int](fill=0, length=n)
    result.nl_off = List[Int](fill=0, length=n)
    result.nl_len = List[Int](fill=0, length=n)
    result.end_off = List[Int](fill=0, length=n)
    result.end_len = List[Int](fill=0, length=n)
    for s in range(n):
        var p = perm[s]
        var sn = _pool_slice(result.pool, norm[s])
        result.norm_off[p] = sn[0]
        result.norm_len[p] = sn[1]
        var sl = _pool_slice(result.pool, nl[s])
        result.nl_off[p] = sl[0]
        result.nl_len[p] = sl[1]
        if sl[1] > 0:
            result.any_nl = True
        var se = _pool_slice(result.pool, endl[s])
        result.end_off[p] = se[0]
        result.end_len[p] = se[1]
        if se[1] > 0:
            result.any_end = True
    if len(result.pool) == 0:
        result.pool.append(0)  # keep the materialized array nonzero

    # Acceleration — hard rule: report-carrying states never accelerate.
    for s in range(n):
        if s < num_report:
            continue
        result.accel.add_lanes(
            s, new_rows.unsafe_get(s).ne(SIMD[DType.int32, 256](Int32(s)))
        )

    # One 256-lane vector store per row, into a table allocated without a
    # `fill=` (see static_dfa `_edfa_finish`): every row is stored whole.
    var new_table = List[Int](unsafe_uninit_length=n * 256)
    var table_p = new_table.unsafe_ptr().unsafe_bitcast[Int64]()
    var new_rows_p = new_rows.unsafe_ptr()
    for s in range(n):
        table_p.unsafe_offset(s * 256).unsafe_store(
            new_rows_p[unsafe_offset=s].cast[DType.int64]()
        )

    result.valid = True
    result.num_states = n
    result.num_report_states = num_report
    result.start = perm[s0]
    result.table = new_table^
    return result^


def _rows_from_table(table: List[Int]) -> List[SIMD[DType.int32, 256]]:
    """Flat table -> one SIMD row per state (the fallback's bridge into
    the row-based `_mdfa_finish`)."""
    var rows = List[SIMD[DType.int32, 256]]()
    var n = len(table) // 256
    for s in range(n):
        var row = SIMD[DType.int32, 256](0)
        for byte in range(256):
            row[byte] = Int32(table.unsafe_get(s * 256 + byte))
        rows.append(row)
    return rows^


def _build_multi_dfa_list(nfa: NFA) -> MultiDFA:
    """The original List-based subset construction.

    Kept verbatim as (a) the fallback for NFAs past the bitset capacity
    (EDFA_NFA_CAP) and (b) the verification reference the bitset builder
    is asserted byte-identical against. Same discovery order, same
    `_mdfa_finish` tail.
    """
    var result = MultiDFA()

    var class_of = List[Int](unsafe_uninit_length=256)
    var reps = _byte_classes(nfa, class_of)

    var sets = List[List[Int]]()
    var fps = List[Int]()
    var index = new_set_index()

    # Entry state: position 0 (both BOL kinds hold).
    var seeds0: List[Int] = [nfa.start]
    var closed0 = List[Int]()
    _ = _epsilon_closure(
        nfa, seeds0^, closed0, at_start=True, after_newline=True
    )
    var s0 = _find_or_add_set(closed0^, sets, fps, index)

    var table = List[Int]()
    var cur = 0
    while cur < len(sets):
        if len(sets) > MDFA_STATE_CAP:
            return result^  # state blowup: fall down the ladder

        var class_targets = List[Int](fill=-1, length=len(reps))
        for ci in range(len(reps)):
            var byte = reps[ci]
            var nxt = List[Int]()
            for i in range(len(sets[cur])):
                var s = sets[cur][i]
                var kind = nfa.states[s].kind
                var ok: Bool
                match kind:
                    case .char:
                        ok = UInt32(byte) == nfa.states[s].char_value
                    case .any:
                        ok = byte != Int(CHAR_NEWLINE)
                    case .charset:
                        ok = nfa.charsets[nfa.states[s].charset_index].contains(
                            UInt32(byte)
                        )
                    case _:
                        ok = False
                if ok:
                    nxt.append(nfa.states[s].out1)
            # Fold the unanchored restart: every position may start a
            # match, so the start seeds join every transition target.
            nxt.append(nfa.start)
            var closed = List[Int]()
            _ = _epsilon_closure(
                nfa,
                nxt^,
                closed,
                at_start=False,
                after_newline=byte == Int(CHAR_NEWLINE),
            )
            class_targets[ci] = _find_or_add_set(closed^, sets, fps, index)

        for byte in range(256):
            table.append(class_targets[class_of[byte]])
        cur += 1

    return _mdfa_finish(nfa, sets, _rows_from_table(table), s0, result^)


# --- Comptime materialization helpers ---------------------------------------


def mdfa_slices_arr[n: Int](d: MultiDFA) -> Array[Int32, n]:
    """Per-state slice metadata, interleaved as 6 Int32 per state:
    (norm_off, norm_len, nl_off, nl_len, end_off, end_len)."""
    var arr = Array[Int32, n](fill=0)
    for s in range(d.num_states):
        arr[6 * s + 0] = Int32(d.norm_off[s])
        arr[6 * s + 1] = Int32(d.norm_len[s])
        arr[6 * s + 2] = Int32(d.nl_off[s])
        arr[6 * s + 3] = Int32(d.nl_len[s])
        arr[6 * s + 4] = Int32(d.end_off[s])
        arr[6 * s + 5] = Int32(d.end_len[s])
    return arr^


# --- Runtime walker ----------------------------------------------------------


@always_inline
def _mdfa_accel_skip[
    origin: Origin, //, d: MultiDFA
](input: Span[Byte, origin], cur: Int, pos: Int) -> Int:
    """If `cur` is an accelerated state, SIMD-scan to its next exit byte.

    Accelerated states carry no report slices (build-time hard rule), so
    every skipped position provably reports nothing.
    """
    comptime W = simd_width_of[DType.uint8]()
    if pos + W > len(input):
        return pos
    comptime NW = (d.num_states + 63) >> 6
    # `d.accel` again, from a literal: the unrolled reads below would each
    # pay for the determinization behind `d` (see `accel_unpack`).
    comptime acc = accel_unpack(static_bytes[accel_pack(d.accel)]())
    var in_accel = False
    comptime for w in range(NW):
        comptime mw = acc.mask_word(w)
        comptime if mw != 0:
            if (cur >> 6) == w:
                in_accel = ((mw >> UInt64(cur & 63)) & 1) != 0
    if not in_accel:
        return pos

    var p = pos
    comptime for ai in range(len(acc.states)):
        comptime a_state = acc.states[ai]
        comptime a_e1 = UInt8(acc.exit1[ai])
        comptime a_e2 = UInt8(
            acc.exit2[ai] if acc.exit2[ai] >= 0 else acc.exit1[ai]
        )
        if cur == a_state:
            p = _find_exit2[e1=a_e1, e2=a_e2](input, p)
    comptime for ai in range(len(acc.nib_states)):
        comptime a_state = acc.nib_states[ai]
        comptime a_kind = acc.nib_kind[ai]
        comptime a_t0 = nibble_table_from(acc.nib_t0, ai)
        comptime a_t1 = nibble_table_from(acc.nib_t1, ai)
        if cur == a_state:
            # Scalar peek: only vectorize when the current byte actually
            # self-loops; instant exits go back to the table walk.
            if not _class_contains[kind=a_kind, t0=a_t0, t1=a_t1](
                input.unsafe_get(p)
            ):
                p = find_in_class[kind=a_kind, t0=a_t0, t1=a_t1](input, p + 1)
    return p


@always_inline
def _emit_merged[
    pn: Int, //, pool: Array[Int32, pn]
](
    a_off: Int,
    a_len: Int,
    b_off: Int,
    b_len: Int,
    end: Int,
    mut out: List[SetMatch],
):
    """Merge two sorted id slices (deduped) into reports at `end`."""
    ref pl = global_constant[pool]()
    var i = 0
    var j = 0
    while i < a_len or j < b_len:
        var take_a: Bool
        if i >= a_len:
            take_a = False
        elif j >= b_len:
            take_a = True
        else:
            var av = Int(pl.unsafe_get(a_off + i))
            var bv = Int(pl.unsafe_get(b_off + j))
            if av == bv:
                j += 1  # dedup: same id in both slices
                continue
            take_a = av < bv
        if take_a:
            out.append(SetMatch(Int(pl.unsafe_get(a_off + i)), end))
            i += 1
        else:
            out.append(SetMatch(Int(pl.unsafe_get(b_off + j)), end))
            j += 1


@always_inline
def _mdfa_scan_impl[
    origin: Origin,
    pn: Int,
    sn: Int,
    G: ReportGate,
    //,
    d: MultiDFA,
    table: StringLiteral,
    pool: Array[Int32, pn],
    slices: Array[Int32, sn],
    accel: Bool,
](input: Span[Byte, origin], mut out: List[SetMatch], mut gate: G):
    # Comptime arrays bound to the binary's constant data (no copy).
    var tbl = table.ptr().unsafe_bitcast[Int16]()
    ref pl = global_constant[pool]()
    ref sl = global_constant[slices]()
    var input_len = len(input)
    var cur = d.start
    var pos = 0
    while True:
        # Reports at `pos` for the state arrived in. One compare on the
        # hot path; the slice walk only runs in report states.
        if cur < d.num_report_states:
            var base = 6 * cur
            var n_off = Int(sl.unsafe_get(base))
            var n_len = Int(sl.unsafe_get(base + 1))
            comptime if d.any_nl or d.any_end:
                var x_off = 0
                var x_len = 0
                if pos >= input_len:
                    comptime if d.any_end:
                        x_off = Int(sl.unsafe_get(base + 4))
                        x_len = Int(sl.unsafe_get(base + 5))
                else:
                    comptime if d.any_nl:
                        if input.unsafe_get(pos) == CHAR_NEWLINE:
                            x_off = Int(sl.unsafe_get(base + 2))
                            x_len = Int(sl.unsafe_get(base + 3))
                _emit_merged[pool=pool](n_off, n_len, x_off, x_len, pos, out)
            else:
                for i in range(n_len):
                    out.append(SetMatch(Int(pl.unsafe_get(n_off + i)), pos))
            comptime if G.EARLY:
                if gate.enough(out):
                    return
        if pos >= input_len:
            return
        comptime if accel:
            var skipped = _mdfa_accel_skip[d=d](input, cur, pos)
            if skipped > pos:
                pos = skipped
                continue  # re-check reports/EOF at the landing position
        cur = Int(tbl[unsafe_offset=cur * 256 + Int(input.unsafe_get(pos))])
        pos += 1


@always_inline
def mdfa_scan[
    origin: Origin,
    pn: Int,
    sn: Int,
    //,
    d: MultiDFA,
    table: StringLiteral,
    pool: Array[Int32, pn],
    slices: Array[Int32, sn],
](input: Span[Byte, origin]) -> List[SetMatch]:
    """Scan the whole input, reporting every (id, end) per the set
    contract. Non-mutating; one pass, one table load per byte.

    `@always_inline` for the same reason as the eager walkers: `d` is a
    List-carrying value parameter and `table` a string literal, and an
    out-of-line instantiation prints both into its symbol name — the
    bench's LOG_PATS union produced a 3.9 MB symbol that macOS ld
    refuses (`name.size() <= maxLength` assertion). Inlined, no symbol
    is emitted; the callers (`_scan_ladder`, the bench's phase-2 helper)
    each have exactly one call."""
    var gate = KeepScanning()
    return mdfa_scan_until[d=d, table=table, pool=pool, slices=slices](
        input, gate
    )


@always_inline
def mdfa_scan_until[
    origin: Origin,
    pn: Int,
    sn: Int,
    G: ReportGate,
    //,
    d: MultiDFA,
    table: StringLiteral,
    pool: Array[Int32, pn],
    slices: Array[Int32, sn],
](input: Span[Byte, origin], mut gate: G) -> List[SetMatch]:
    """`mdfa_scan`, stopping when `gate` has enough (`ReportGate`); what is
    left in the result is for the caller to hand to `gate`."""
    var out = List[SetMatch]()
    comptime if d.accel.any():
        comptime W = simd_width_of[DType.uint8]()
        if len(input) >= W:
            _mdfa_scan_impl[
                d=d, table=table, pool=pool, slices=slices, accel=True
            ](input, out, gate)
            return out^
    _mdfa_scan_impl[d=d, table=table, pool=pool, slices=slices, accel=False](
        input, out, gate
    )
    return out^
