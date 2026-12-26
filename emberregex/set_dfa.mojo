"""The automata of a pattern set: one table walk, whatever the patterns.

Determinizes `.*?(P0|P1|...)` at compile time: the unanchored start is
folded into every state, so the automaton never restarts, and a state knows
exactly which patterns end in it.

**States over positions.** A state is what can be consumed next, not where
the walk has been: for every kind of byte that may follow, the consuming NFA
states ("positions") within reach and the patterns that end here. Anchors,
`\\b` among them, are decided by the bytes on both sides, and at a transition
both are known, so no anchor is ever pending in a state, and a member with a
`\\b` costs the set nothing. The kinds of bytes (`_SIDE_*`, set_rose.mojo)
only split states where the union's anchors tell them apart: a union without
anchors has one kind.

**Several automata** (`build_set_dfas`). A union can blow up although its
halves do not (each member with a `.*` doubles the states of the others). What
does not fit one table is halved until it does; a pattern that does not fit on
its own is left over (`rest`) and does not touch the others.

**Data, not code.** The tables are one string literal per set, and the
walkers are ordinary functions that read them: a set costs its table, not a
specialized walker. A cell holds the row offset of the next state, 16 bits, a
row has a cell per byte class.

**The walk** (`dfas_scan_until`). A table walk waits for one load after the
other, ~5 cycles a byte, while the machine could do three walks more in the
meantime. So long inputs are walked at four places at once, 1 KB apart, the
other three from a guessed state. Without anchors at the start nearly any
guess comes to the right state within a few bytes: when a stretch is done, the
true state at its beginning is known, and the walk is repeated from there
until it meets the guessed one. The states passed are written down and the
reports taken from that trail with vector compares, so a report costs no
mispredicted branch. States that loop on nearly all bytes are skipped with a
class scan instead, as long as that pays. On a short input there is nothing to
guess, and it is the automata that walk side by side (`_walk_together`).
"""

from std.bit import count_trailing_zeros
from std.collections import Array
from std.math import max, min
from std.memory import pack_bits
from std.sys import simd_width_of
from std.sys.intrinsics import unlikely

from .ast import AnchorKind
from .nfa import NFA, NFAStateKind
from .set_index import BYTE_FREQ, _get, _put
from .set_pike import (
    REPORT_INIT_CAP,
    ReportGate,
    SetMatch,
    merge_reports,
    push_report,
)
from .set_rose import (
    _Bytes,
    _SIDE_EDGE,
    _anchor_holds,
    _runs_anchor,
    _split_classes,
    _side,
    _state_bytes,
)
from .simd_kernels import HAS_FAST_BYTE_SHUFFLE, nibble_lookup
from .simd_scan import (
    any_nonzero_lane,
    first_lane_index,
    lane_bits,
)
from .static_bytes import filled_string
from .static_dfa import _StateBits, _bs_eq, _bs_hash_w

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


def _sorted_dedup(var ids: List[Int]) -> List[Int]:
    sort(ids)
    var out = List[Int]()
    for i in range(len(ids)):
        if len(out) == 0 or out[len(out) - 1] != ids[i]:
            out.append(ids[i])
    return out^


def _set_fingerprint(closed: List[Int]) -> Int:
    """Cheap order-sensitive hash of a closed state set. Masked per step
    so the comptime interpreter never sees Int overflow."""
    var fp = len(closed)
    for i in range(len(closed)):
        fp = ((fp & 0xFFFFFFFF) * 31 + closed[i]) & 0x7FFFFFFFFFFF
    return fp


# Open-addressed index over discovered state sets. Must stay comfortably
# larger than RDFA_STATE_CAP (512) or the probe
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


struct SetDFA(Movable):
    """One automaton (`_emit_dfa` has the layout of `blob`)."""

    var valid: Bool
    var num_states: Int
    var num_skips: Int
    """States that skip."""
    var dead: Bool
    """Is there a state no match can come from again?"""
    var blob: String

    def __init__(out self):
        self.valid = False
        self.num_states = 0
        self.num_skips = 0
        self.dead = False
        self.blob = String()


def _filled(n: Int, v: Int) -> List[Int]:
    """At least `n` cells of `v`, by vector stores: `fill=` costs the comptime
    interpreter ~5 us a cell."""
    var out = List[Int](unsafe_uninit_length=(n + 255) & ~255)
    var p = out.unsafe_ptr().unsafe_bitcast[Int64]()
    var vs = SIMD[DType.int64, 256](v)
    for i in range(0, n, 256):
        p.unsafe_offset(i).unsafe_store(vs)
    return out^


def build_set_dfa(
    nfa: NFA,
    sel: List[Int],
    num_patterns: Int,
    most: Int,
    budget: Int,
    only_count: Bool = False,
) -> SetDFA:
    """Comptime: the automaton of the patterns `sel` of a union. Invalid
    past `most` states or `budget` steps of work, or with an anchor that two
    neighbouring bytes do not decide. `only_count`: no table, for a caller
    that asks how many states there are."""
    var result = SetDFA()
    var n_states = len(nfa.states)
    var states = nfa.states.unsafe_ptr()
    var seen_l = _filled(n_states, 0)
    var seen = seen_l.unsafe_ptr()
    var pos_l = _filled(n_states, -1)
    var pos_of = pos_l.unsafe_ptr()
    var stack_l = List[Int](unsafe_uninit_length=2 * n_states + 2)
    var stack = stack_l.unsafe_ptr()
    var top: Int

    # Positions and anchor kinds of the selected patterns.
    var at_l = List[Int](unsafe_uninit_length=n_states)
    var at = at_l.unsafe_ptr()
    var n = 0
    var kinds = List[AnchorKind]()
    for id in sel:
        stack[unsafe_offset=0] = nfa.pattern_starts[id]
        top = 1
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0 or seen[unsafe_offset=s] != 0:
                continue
            seen[unsafe_offset=s] = 1
            ref st = states[unsafe_offset=s]
            match st.kind:
                case .match:
                    pass
                case .split:
                    stack[unsafe_offset=top] = st.out2
                    stack[unsafe_offset=top + 1] = st.out1
                    top += 2
                case .save:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case .anchor:
                    if st.charset_index >= 0 or not _runs_anchor(
                        st.anchor_type
                    ):
                        return result^
                    var known = False
                    for k in kinds:
                        known = known or k == st.anchor_type
                    if not known:
                        kinds.append(st.anchor_type)
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case .char | .charset | .any:
                    pos_of[unsafe_offset=s] = n
                    at[unsafe_offset=n] = s
                    n += 1
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case _:
                    return result^

    # Which kinds of neighbours the anchors tell apart. `lclass[l]` and
    # `rclass[r]` number them, `*_rep` is a member of each.
    var answers = List[Int](unsafe_uninit_length=16)
    for sides in range(16):
        var a = 0
        for k in range(len(kinds)):
            a |= Int(_anchor_holds(kinds[k], sides)) << k
        answers[sides] = a
    var lclass = List[Int]()
    var lrep = List[Int]()
    var rclass = List[Int]()
    var rrep = List[Int]()
    for x in range(4):
        var l = -1
        for j in range(len(lrep)):
            var same = True
            for y in range(4):
                same = same and answers[4 * lrep[j] + y] == answers[4 * x + y]
            if same:
                l = j
        if l < 0:
            l = len(lrep)
            lrep.append(x)
        lclass.append(l)
        var r = -1
        for j in range(len(rrep)):
            var same = True
            for y in range(4):
                same = same and answers[4 * y + rrep[j]] == answers[4 * y + x]
            if same:
                r = j
        if r < 0:
            r = len(rrep)
            rrep.append(x)
        rclass.append(r)
    var L = len(lrep)
    var R = len(rrep)

    # Byte classes: refined by the accepted sets and the sides. A set of one
    # byte only splits that byte off.
    var clp_l = List[Int](unsafe_uninit_length=256)
    var clp = clp_l.unsafe_ptr()
    clp.unsafe_bitcast[Int64]().unsafe_store(SIMD[DType.int64, 256](0))
    var size_l = List[Int](unsafe_uninit_length=257)
    var size = size_l.unsafe_ptr()
    size[unsafe_offset=0] = 256
    var classes = 1
    var sets = List[_Bytes]()
    var set_l = List[Int](unsafe_uninit_length=n + 1)
    var set_of = set_l.unsafe_ptr()
    if len(kinds) > 0:
        # The bytes `_side` calls a word: 0-9, A-Z, _, a-z.
        sets.append(_Bytes(0x3FF << 48, 0x07FFFFFE87FFFFFE, 0, 0))
        sets.append(_Bytes(1 << 10, 0, 0, 0))
    # The set a kind of state had last time.
    var n_known = 257 + len(nfa.charsets)
    var known_l = _filled(n_known, -1)
    var known = known_l.unsafe_ptr()
    for k in range(n):
        ref st = states[unsafe_offset=at[unsafe_offset=k]]
        var name = 256
        if st.kind == .char:
            name = Int(st.char_value) & 255
        elif st.kind == .charset:
            name = 257 + st.charset_index
        var j = known[unsafe_offset=name]
        if j < 0:
            j = len(sets)
            sets.append(_state_bytes(nfa, at[unsafe_offset=k]))
            known[unsafe_offset=name] = j
        set_of[unsafe_offset=k] = j
    var n_sets = len(sets)
    var sets_p = sets.unsafe_ptr()
    var into_l = List[Int](unsafe_uninit_length=257)
    var into = into_l.unsafe_ptr()
    for j in range(n_sets):
        classes = _split_classes(
            sets_p[unsafe_offset=j], clp, size, into, classes
        )
    var rep_l = List[Int](unsafe_uninit_length=classes)
    var rep = rep_l.unsafe_ptr()
    for b in range(255, -1, -1):
        rep[unsafe_offset=clp[unsafe_offset=b]] = b
    # A class's right side as the next byte, and left side as the last one.
    var cr_l = List[Int](unsafe_uninit_length=classes)
    var cr = cr_l.unsafe_ptr()
    var cl_l = List[Int](unsafe_uninit_length=classes)
    var cl = cl_l.unsafe_ptr()
    for c in range(classes):
        var side = _side(UInt8(rep[unsafe_offset=c]))
        cr[unsafe_offset=c] = rclass[side]
        cl[unsafe_offset=c] = lclass[side]
    # The classes of a set, per right side.
    var in_l = List[Int](unsafe_uninit_length=n_sets * classes)
    var in_ = in_l.unsafe_ptr()
    var in_at_l = List[Int](unsafe_uninit_length=n_sets * R + 1)
    var in_at = in_at_l.unsafe_ptr()
    var n_in = 0
    for j in range(n_sets):
        ref b = sets_p[unsafe_offset=j]
        for r in range(R):
            in_at[unsafe_offset=j * R + r] = n_in
            for c in range(classes):
                var byte = rep[unsafe_offset=c]
                if (
                    cr[unsafe_offset=c] == r
                    and (b[byte >> 6] >> UInt64(byte & 63)) & 1 != 0
                ):
                    in_[unsafe_offset=n_in] = c
                    n_in += 1
    in_at[unsafe_offset=n_sets * R] = n_in

    # What follows a position, or the start: per (left, right) the positions
    # and the patterns that end. `K` words per left side, a whole number of
    # vectors.
    var W = max(1, (n + 63) >> 6)
    var A = max(1, (num_patterns + 63) >> 6)
    var V = W + A
    var K = (R * V + 7) & ~7
    var most_blocks = n + 1
    if most_blocks * L * K // 8 > budget:
        return result^
    # The words a closure wrote to, some more than once.
    var wrote_l = List[Int](unsafe_uninit_length=n + len(sel) + 1)
    var wrote = wrote_l.unsafe_ptr()
    var follow_l = List[UInt64](unsafe_uninit_length=most_blocks * L * K)
    var follow = follow_l.unsafe_ptr()
    # Positions whose bytes go on to the same NFA state share them.
    var fol_l = List[Int](unsafe_uninit_length=n + 1)
    var fol = fol_l.unsafe_ptr()
    var block_l = _filled(n_states, -1)
    var block = block_l.unsafe_ptr()
    var stamp = 1
    var blocks = 0
    for k in range(n + 1):
        var to = -1
        if k < n:
            to = states[unsafe_offset=at[unsafe_offset=k]].out1
            var had = block[unsafe_offset=to]
            if had >= 0:
                fol[unsafe_offset=k] = had
                continue
            block[unsafe_offset=to] = blocks
        var base = blocks * L * K
        fol[unsafe_offset=k] = blocks
        blocks += 1
        for i in range(0, L * K, 8):
            follow.unsafe_offset(base + i).unsafe_store(_Eight(0))
        var v = 0
        while v < L * R:
            var l = v // R
            var r = v % R
            var sides = 4 * lrep[l] + rrep[r]
            var out = follow.unsafe_offset(base + l * K + r * V)
            var anchored = False
            var n_wrote = 0
            stamp += 1
            if k < n:
                stack[unsafe_offset=0] = to
                top = 1
            else:
                top = 0
                for id in sel:
                    stack[unsafe_offset=top] = nfa.pattern_starts[id]
                    top += 1
            while top > 0:
                top -= 1
                var s = stack[unsafe_offset=top]
                if s < 0 or seen[unsafe_offset=s] == stamp:
                    continue
                seen[unsafe_offset=s] = stamp
                ref st = states[unsafe_offset=s]
                match st.kind:
                    case .match:
                        var id = st.report_id
                        out[unsafe_offset=W + (id >> 6)] |= UInt64(1) << UInt64(
                            id & 63
                        )
                        wrote[unsafe_offset=n_wrote] = W + (id >> 6)
                        n_wrote += 1
                    case .split:
                        stack[unsafe_offset=top] = st.out2
                        stack[unsafe_offset=top + 1] = st.out1
                        top += 2
                    case .save:
                        stack[unsafe_offset=top] = st.out1
                        top += 1
                    case .anchor:
                        anchored = True
                        if _anchor_holds(st.anchor_type, sides):
                            stack[unsafe_offset=top] = st.out1
                            top += 1
                    case _:
                        var t = pos_of[unsafe_offset=s]
                        out[unsafe_offset=t >> 6] |= UInt64(1) << UInt64(t & 63)
                        wrote[unsafe_offset=n_wrote] = t >> 6
                        n_wrote += 1
            if v == 0 and not anchored:
                # The same whatever the sides.
                for u in range(1, L * R):
                    var other = follow.unsafe_offset(
                        base + (u // R) * K + (u % R) * V
                    )
                    for i in range(n_wrote):
                        var w = wrote[unsafe_offset=i]
                        other[unsafe_offset=w] = out[unsafe_offset=w]
                break
            v += 1
    var first = follow.unsafe_offset(fol[unsafe_offset=n] * L * K)

    # The construction. A state is a key: per right side the positions and
    # the ids. All keys made with one left side `l` hold the restart,
    # `first[l]`, and where a class leads from that is worked out once per
    # `l` (rounds -L .. -1 below); a state then only follows the positions it
    # has besides. A class starts with the tag of its base target, and each
    # position moves the classes that take it to a tag with that position
    # added: equal tags are equal targets, whose key is put together once.
    # Row offsets are 16 bits, a row has a cell per class and one more.
    var cap = min(most, 65535 // (classes + 1))
    var keys_l = List[UInt64](unsafe_uninit_length=(cap + 1) * K)
    var keys = keys_l.unsafe_ptr()
    var left_l = List[Int](unsafe_uninit_length=cap + 1)
    var left = left_l.unsafe_ptr()
    var hash_l = List[UInt64](unsafe_uninit_length=cap + 1)
    var hashes = hash_l.unsafe_ptr()
    var slot_l = List[Int](unsafe_uninit_length=_SLOTS)
    var slot = slot_l.unsafe_ptr()
    var zeros = SIMD[DType.int64, 256](0)
    for i in range(0, _SLOTS, 256):
        slot.unsafe_offset(i).unsafe_bitcast[Int64]().unsafe_store(zeros)
    # Tags 0 .. L - 1: the restarts; then those of the bases, then a state's.
    var most_tags = L + L * classes + classes * (n + 1)
    most_tags = min(most_tags, L + L * classes + 4096)
    var tag_keys_l = List[UInt64](unsafe_uninit_length=most_tags * K)
    var tag_keys = tag_keys_l.unsafe_ptr()
    var tag_to_l = List[Int](unsafe_uninit_length=most_tags)
    var tag_to = tag_to_l.unsafe_ptr()  # its state, or -1
    var moved_l = _filled(2 * most_tags, -1)
    var moved = moved_l.unsafe_ptr()  # (round, tag) it goes to
    var tags = L
    for l in range(L):
        for i in range(0, K, 8):
            tag_keys.unsafe_offset(l * K + i).unsafe_store(
                first.unsafe_offset(l * K + i).unsafe_load[width=8]()
            )
        tag_to[unsafe_offset=l] = -1
    var base_l = List[Int](unsafe_uninit_length=L * classes)
    var base_tag = base_l.unsafe_ptr()
    var tag_l = List[Int](unsafe_uninit_length=classes)
    var tag = tag_l.unsafe_ptr()
    var touched_l = List[Int](unsafe_uninit_length=classes)
    var touched = touched_l.unsafe_ptr()
    var round_l = _filled(classes, -5)  # no round
    var round = round_l.unsafe_ptr()
    var now_l = List[UInt64](unsafe_uninit_length=K)
    var now = now_l.unsafe_ptr()  # the state's key
    # The rows, `wide` cells apart, and before them a row per base.
    var wide = (classes + 15) & ~15
    var rows_l = List[Int32](unsafe_uninit_length=(L + cap + 1) * wide)
    var bases = rows_l.unsafe_ptr()
    var cells = bases.unsafe_offset(L * wide)
    var based_l = List[Bool](fill=False, length=L)
    var based = based_l.unsafe_ptr()
    var count = 1
    var work = 0
    for i in range(0, K, 8):
        keys.unsafe_offset(i).unsafe_store(
            first.unsafe_offset(lclass[_SIDE_EDGE] * K + i).unsafe_load[
                width=8
            ]()
        )
    left[unsafe_offset=0] = lclass[_SIDE_EDGE]
    var h0 = _hash_key(keys, K)
    hashes[unsafe_offset=0] = h0
    slot[unsafe_offset=Int(h0 & (_SLOTS - 1))] = 1
    var turn = 0
    var bases_end = L
    var cur = -L
    while cur < count:
        turn += 1
        var l0 = cur + L
        for i in range(0, K, 8):
            var words = first.unsafe_offset(
                (l0 if cur < 0 else 0) * K + i
            ).unsafe_load[width=8]()
            if cur >= 0:
                words = keys.unsafe_offset(cur * K + i).unsafe_load[width=8]()
            now.unsafe_offset(i).unsafe_store(words)
        if cur >= 0:
            l0 = left[unsafe_offset=cur]
            tags = bases_end
            if not based[unsafe_offset=l0]:
                # The states a restart alone leads to.
                based[unsafe_offset=l0] = True
                for c in range(classes):
                    var t = base_tag[unsafe_offset=l0 * classes + c]
                    if tag_to[unsafe_offset=t] < 0:
                        tag_to[unsafe_offset=t] = _intern(
                            tag_keys.unsafe_offset(t * K),
                            K,
                            cl[unsafe_offset=c],
                            keys,
                            left,
                            hashes,
                            slot,
                            count,
                        )
                        if count > cap:
                            return result^
                    bases[unsafe_offset=l0 * wide + c] = Int32(
                        tag_to[unsafe_offset=t]
                    )
        var restart = first.unsafe_offset(l0 * K)
        var n_touched = 0
        for r in range(R):
            for w in range(W):
                var bits = now[unsafe_offset=r * V + w]
                if cur >= 0:
                    bits &= ~restart[unsafe_offset=r * V + w]
                while bits != 0:
                    var k = 64 * w + Int(count_trailing_zeros(bits))
                    bits &= bits - 1
                    var j = set_of[unsafe_offset=k] * R + r
                    var add = follow.unsafe_offset(fol[unsafe_offset=k] * L * K)
                    var a = in_at[unsafe_offset=j]
                    var b = in_at[unsafe_offset=j + 1]
                    work += b - a + 4
                    # `moved` answers for one position at a time.
                    turn += 1
                    for i in range(a, b):
                        var c = in_[unsafe_offset=i]
                        var t = tag[unsafe_offset=c]
                        if round[unsafe_offset=c] != cur:
                            round[unsafe_offset=c] = cur
                            touched[unsafe_offset=n_touched] = c
                            n_touched += 1
                            t = cl[unsafe_offset=c]
                            if cur >= 0:
                                t = base_tag[unsafe_offset=l0 * classes + c]
                        if moved[unsafe_offset=2 * t] == turn:
                            tag[unsafe_offset=c] = moved[
                                unsafe_offset=2 * t + 1
                            ]
                            continue
                        if tags == most_tags:
                            return result^
                        moved[unsafe_offset=2 * t] = turn
                        moved[unsafe_offset=2 * t + 1] = tags
                        moved[unsafe_offset=2 * tags] = -1
                        tag_to[unsafe_offset=tags] = -1
                        tag[unsafe_offset=c] = tags
                        var old = tag_keys.unsafe_offset(t * K)
                        var new = tag_keys.unsafe_offset(tags * K)
                        var more = add.unsafe_offset(cl[unsafe_offset=c] * K)
                        for u in range(0, K, 8):
                            new.unsafe_offset(u).unsafe_store(
                                old.unsafe_offset(u).unsafe_load[width=8]()
                                | more.unsafe_offset(u).unsafe_load[width=8]()
                            )
                        tags += 1
        if cur < 0:
            for c in range(classes):
                base_tag[unsafe_offset=l0 * classes + c] = (
                    tag[unsafe_offset=c] if round[unsafe_offset=c]
                    == cur else cl[unsafe_offset=c]
                )
            bases_end = tags
            cur += 1
            continue
        var row = cells.unsafe_offset(cur * wide)
        for i in range(0, wide, 16):
            row.unsafe_offset(i).unsafe_store(
                bases.unsafe_offset(l0 * wide + i).unsafe_load[width=16]()
            )
        for i in range(n_touched):
            var c = touched[unsafe_offset=i]
            var t = tag[unsafe_offset=c]
            var to = tag_to[unsafe_offset=t]
            if to < 0:
                to = _intern(
                    tag_keys.unsafe_offset(t * K),
                    K,
                    cl[unsafe_offset=c],
                    keys,
                    left,
                    hashes,
                    slot,
                    count,
                )
                tag_to[unsafe_offset=t] = to
                work += 16
                if count > cap or work > budget:
                    return result^
            row[unsafe_offset=c] = Int32(to)
        cur += 1

    if only_count:
        result.valid = True
        result.num_states = count
        return result^
    result = _emit_dfa(
        keys,
        count,
        0,
        cells,
        wide,
        clp,
        rep,
        classes,
        rclass,
        R,
        W,
        A,
        K,
    )
    return result^


comptime _Eight = SIMD[DType.uint64, 8]
comptime _SLOTS = 1 << 12


def _hash_key(key: Pointer[UInt64, _], K: Int) -> UInt64:
    # Word by word: folding a vector into a number is what costs the
    # comptime interpreter.
    var h = UInt64(0x9E3779B97F4A7C15)
    for i in range(K):
        h = (h ^ key[unsafe_offset=i]) * 0x9FB21C651E98DF25
        h ^= h >> 32
    return h


def _intern(
    key: Pointer[UInt64, _],
    K: Int,
    l: Int,
    keys: Pointer[UInt64, MutAnyOrigin],
    left: Pointer[Int, MutAnyOrigin],
    hashes: Pointer[UInt64, MutAnyOrigin],
    slot: Pointer[Int, MutAnyOrigin],
    mut count: Int,
) -> Int:
    """The state with this key, new if there is none."""
    var hash = _hash_key(key, K)
    var h = Int(hash & (_SLOTS - 1))
    while slot[unsafe_offset=h] != 0:
        var s = slot[unsafe_offset=h] - 1
        if hashes[unsafe_offset=s] == hash:
            var diff = _Eight(0)
            for i in range(0, K, 8):
                diff |= (
                    key.unsafe_offset(i).unsafe_load[width=8]()
                    ^ keys.unsafe_offset(s * K + i).unsafe_load[width=8]()
                )
            if diff.reduce_or() == 0:
                return s
        h = (h + 1) & (_SLOTS - 1)
    for i in range(0, K, 8):
        keys.unsafe_offset(count * K + i).unsafe_store(
            key.unsafe_offset(i).unsafe_load[width=8]()
        )
    left[unsafe_offset=count] = l
    hashes[unsafe_offset=count] = hash
    count += 1
    slot[unsafe_offset=h] = count
    return count - 1


# A table: these Int32 cells, the byte -> class map (256 bytes), the
# transitions (UInt16: the next state's row offset, in cells), then per
# reporting state and following side (`_SIDE_*`) the place and number of its
# ids, the ids, and per skipping state two nibble tables of its exit bytes.
# The last cell of a row says where the slices, or the tables, of its state are.
comptime _D_LAST = 0  # the last cell of a row, behind those of the classes
comptime _D_START = 1
comptime _D_REPORTS = 2  # rows before this one report (or are dead)
comptime _D_SKIPS = 3  # rows from there to before this one skip
comptime _D_DEAD = 4  # the row no match can come from again, or -1
comptime _D_ROWS = 5
comptime _D_SLICES = 6
comptime _D_IDS = 7
comptime _D_ACCEL = 8
comptime _D_STATES = 9
comptime _D_INNER = 10  # as `_D_REPORTS`, without what only the end reports
comptime _D_CLASS = 64

comptime SKIP_RATE = 0.1
"""A state can skip when no more bytes of text than this leave it. Whether
it does is up to the text (`_walk_on`)."""


def _emit_dfa(
    keys: Pointer[UInt64, _],
    count: Int,
    s0: Int,
    cells: Pointer[Int32, _],
    wide: Int,
    clp: Pointer[Int, _],
    rep: Pointer[Int, _],
    classes: Int,
    rclass: List[Int],
    R: Int,
    W: Int,
    A: Int,
    K: Int,
) -> SetDFA:
    """Comptime: number the states by what the walk does in them, and write
    the table. `keys` holds per state and right side `W` words of positions
    and `A` words of ids, `cells` a target per state and class, `wide` apart."""
    var result = SetDFA()
    var V = W + A
    # The text that a class covers.
    var weight_l = List[Float64](fill=0.0, length=classes)
    var weight = weight_l.unsafe_ptr()
    var freq = BYTE_FREQ
    for b in range(256):
        weight[unsafe_offset=clp[unsafe_offset=b]] += freq[b]
    var side_l = rclass.copy()
    var side_of = side_l.unsafe_ptr()
    # 0 dead, 1 reports, 2 reports at the end of the input only (a walk passes
    # those of `[0-9]+$` at every digit), 3 skips, 4 the others.
    var edge = side_of[unsafe_offset=_SIDE_EDGE]
    for side in range(4):
        if side != _SIDE_EDGE and side_of[unsafe_offset=side] == edge:
            edge = -1
    var kind_l = List[Int](unsafe_uninit_length=count)
    var kind = kind_l.unsafe_ptr()
    var numbers_l = List[Int](fill=0, length=6)
    var numbers = numbers_l.unsafe_ptr()
    for s in range(count):
        var key = keys.unsafe_offset(s * K)
        var any_id = UInt64(0)
        var inner_id = UInt64(0)
        var any_pos = UInt64(0)
        for r in range(R):
            for w in range(W):
                any_pos |= key[unsafe_offset=r * V + w]
            for w in range(W, V):
                any_id |= key[unsafe_offset=r * V + w]
            if r != edge:
                inner_id = any_id
        var row = cells.unsafe_offset(s * wide)
        var leaves = 0.0
        var stays = True
        for c in range(classes):
            if Int(row[unsafe_offset=c]) != s:
                leaves += weight[unsafe_offset=c]
                stays = False
        var k = 4
        if any_id != 0:
            k = 1 if inner_id != 0 else 2
        elif stays and any_pos == 0:
            k = 0
        elif not stays and leaves <= SKIP_RATE and HAS_FAST_BYTE_SHUFFLE:
            k = 3
        kind[unsafe_offset=s] = k
        numbers[unsafe_offset=k + 1] += 1
    result.num_skips = numbers[unsafe_offset=4]
    for k in range(5):
        numbers[unsafe_offset=k + 1] += numbers[unsafe_offset=k]
    var n_inner = numbers[unsafe_offset=2]
    var n_reports = numbers[unsafe_offset=3]
    var n_skips = numbers[unsafe_offset=4]
    var new_l = List[Int](unsafe_uninit_length=count)
    var new = new_l.unsafe_ptr()
    for s in range(count):
        var k = kind[unsafe_offset=s]
        new[unsafe_offset=s] = numbers[unsafe_offset=k]
        numbers[unsafe_offset=k] += 1

    var stride = classes + 1
    # Ids, shared between the sides of a state.
    var ids = List[Int]()
    var slices_l = List[Int](fill=0, length=8 * n_reports)
    var slices = slices_l.unsafe_ptr()
    for s in range(count):
        if not 1 <= kind[unsafe_offset=s] <= 2:
            continue
        var sl = slices.unsafe_offset(8 * new[unsafe_offset=s])
        var places = SIMD[DType.int64, 8](0)
        for r in range(R):
            var words = keys.unsafe_offset(s * K + r * V + W)
            places[2 * r] = Int64(len(ids))
            for w in range(A):
                var bits = words[unsafe_offset=w]
                while bits != 0:
                    ids.append(64 * w + Int(count_trailing_zeros(bits)))
                    bits &= bits - 1
            places[2 * r + 1] = Int64(len(ids)) - places[2 * r]
        for side in range(4):
            var r = side_of[unsafe_offset=side]
            sl[unsafe_offset=2 * side] = Int(places[2 * r])
            sl[unsafe_offset=2 * side + 1] = Int(places[2 * r + 1])

    var rows_at = _D_CLASS + 256
    var slices_at = (rows_at + 2 * count * stride + 63) & ~63
    var ids_at = slices_at + 32 * n_reports
    # One cell more: a walk reads the first id before it knows of any.
    var accel_at = ids_at + 4 * len(ids) + 4
    var total = (accel_at + 32 * (n_skips - n_reports) + 63) & ~63
    result.blob = filled_string(total, 0)
    var p = result.blob.unsafe_ptr_mut()
    var dead = -1
    if n_reports > 0 and numbers[unsafe_offset=0] > 0:
        dead = 0
    _put[DType.int32](p, 4 * _D_LAST, Int32(classes))
    _put[DType.int32](p, 4 * _D_START, Int32(new[unsafe_offset=s0] * stride))
    _put[DType.int32](p, 4 * _D_REPORTS, Int32(n_reports * stride))
    _put[DType.int32](p, 4 * _D_SKIPS, Int32(n_skips * stride))
    _put[DType.int32](p, 4 * _D_DEAD, Int32(dead))
    _put[DType.int32](p, 4 * _D_ROWS, Int32(rows_at))
    _put[DType.int32](p, 4 * _D_SLICES, Int32(slices_at))
    _put[DType.int32](p, 4 * _D_IDS, Int32(ids_at))
    _put[DType.int32](p, 4 * _D_ACCEL, Int32(accel_at))
    _put[DType.int32](p, 4 * _D_STATES, Int32(count))
    _put[DType.int32](p, 4 * _D_INNER, Int32(n_inner * stride))
    for b in range(256):
        p[unsafe_offset=_D_CLASS + b] = UInt8(clp[unsafe_offset=b])
    for s in range(count):
        var at = rows_at + (2 * new[unsafe_offset=s] * stride)
        var row = cells.unsafe_offset(s * wide)
        for c in range(classes):
            _put[DType.uint16](
                p,
                at + 2 * c,
                UInt16(new[unsafe_offset=Int(row[unsafe_offset=c])] * stride),
            )
        var number = new[unsafe_offset=s]
        if number >= n_reports:
            number = min(number, n_skips) - n_reports
        _put[DType.uint16](p, at + 2 * classes, UInt16(number))
    for i in range(8 * n_reports):
        _put[DType.int32](p, slices_at + 4 * i, Int32(slices[unsafe_offset=i]))
    var ids_p = ids.unsafe_ptr()
    for i in range(len(ids)):
        _put[DType.int32](p, ids_at + 4 * i, Int32(ids_p[unsafe_offset=i]))
    # Exit bytes: bit `hi & 7` of cell `lo` of the table for `hi < 8` or not.
    for s in range(count):
        if kind[unsafe_offset=s] != 3:
            continue
        var at = accel_at + 32 * (new[unsafe_offset=s] - n_reports)
        var row = cells.unsafe_offset(s * wide)
        for b in range(256):
            if Int(row[unsafe_offset=clp[unsafe_offset=b]]) != s:
                p[unsafe_offset=at + 16 * (b >> 7) + (b & 15)] |= UInt8(
                    1
                ) << UInt8((b >> 4) & 7)
    result.valid = True
    result.num_states = count
    result.dead = dead >= 0
    return result^


struct SetDFAs(Movable):
    """The automata of a set, in one literal: how many, where each starts
    (Int32 cells), then their tables. `rest` has the patterns that fit
    none."""

    var valid: Bool
    var count: Int
    var states: Int
    """Of all of them."""
    var dead: Bool
    """Can the walk of the only automaton end early?"""
    var blob: String
    var rest: List[Int]

    def __init__(out self):
        self.valid = False
        self.count = 0
        self.states = 0
        self.dead = False
        self.blob = filled_string(64, 0)
        self.rest = List[Int]()


comptime SET_DFA_MOST = 8
"""Automata per set. Each is another pass over the input."""


def build_set_dfas(
    nfa: NFA,
    var sel: List[Int],
    num_patterns: Int,
    enabled: Bool,
    most: Int,
    budget: Int,
    split: Bool,
    failed: Int = 0,
) -> SetDFAs:
    """Comptime: automata for the patterns `sel`, of at most `most` states and
    `budget` work each. Without `split` there is one for all or none.
    `failed`: groups of that many patterns or more are known not to fit."""
    var result = SetDFAs()
    if (
        not enabled
        or len(sel) == 0
        # Certain not to fit, for a union that has no other patterns.
        or (not split and _needs_more_sets(nfa, reverse=False, cap=most))
    ):
        result.rest = sel^
        return result^
    var parts = List[String]()
    var size_of = List[Int](fill=0, length=num_patterns)
    var todo = List[List[Int]]()
    todo.append(sel^)
    while len(todo) > 0:
        var group = todo.pop()
        var d = SetDFA()
        # A table of its own for every pattern that is left would be slower
        # than the engine behind this one.
        if len(parts) < SET_DFA_MOST and (failed == 0 or len(group) < failed):
            d = build_set_dfa(nfa, group, num_patterns, most, budget)
        if d.valid:
            result.states += d.num_states
            result.dead = d.dead
            parts.append(d.blob)
        elif len(group) == 1 or not split or len(parts) == SET_DFA_MOST:
            for id in group:
                result.rest.append(id)
        else:
            # The states of a union grow with the product of what its
            # members do to each other: the large ones away from the small.
            var sizes = List[Int]()
            var fit = List[Int]()
            var total = 0
            for id in group:
                if size_of[id] == 0:
                    var one = build_set_dfa(
                        nfa, [id], num_patterns, most, budget, True
                    )
                    size_of[id] = one.num_states if one.valid else -1
                var size = size_of[id]
                if size < 0:
                    result.rest.append(id)
                    continue
                var at = len(fit)
                fit.append(id)
                sizes.append(size)
                while at > 0 and sizes[at - 1] > size:
                    sizes[at] = sizes[at - 1]
                    fit[at] = fit[at - 1]
                    at -= 1
                sizes[at] = size
                fit[at] = id
                total += size
            if len(fit) == 0:
                continue
            if len(fit) < len(group):
                # The rest may do together without what is gone.
                todo.append(fit^)
                continue
            var head = List[Int]()
            var tail = List[Int]()
            var sum = 0
            for i in range(len(fit)):
                sum += sizes[i]
                if i == 0 or (2 * sum <= total and i + 1 < len(fit)):
                    head.append(fit[i])
                else:
                    tail.append(fit[i])
            if len(tail) > 0:
                todo.append(tail^)
            todo.append(head^)
    if len(parts) == 0:
        return result^
    var total = 64
    for part in parts:
        total += part.byte_length()
    result.blob = filled_string(total, 0)
    var p = result.blob.unsafe_ptr_mut()
    _put[DType.int32](p, 0, Int32(len(parts)))
    var at = 64
    for i in range(len(parts)):
        _put[DType.int32](p, 4 * (i + 1), Int32(at))
        var src = parts[i].as_bytes().unsafe_ptr()
        var n = parts[i].byte_length()
        for j in range(0, n, 64):
            p.unsafe_offset(at + j).unsafe_store(
                src.unsafe_offset(j).unsafe_load[width=64]()
            )
        at += n
    result.valid = True
    result.count = len(parts)
    return result^


# --- Runtime ----------------------------------------------------------------

comptime _Static = Pointer[Byte, ImmStaticOrigin]
comptime _LANES = 4
comptime _STRETCH = 1024
"""Bytes a lane walks before the lanes are joined."""
comptime _TRIAL = 256
"""Bytes walked with skips to see whether they pay."""
comptime _SPAN = 4096
"""Bytes in lanes after the first trial that did not."""
comptime TOGETHER_MOST = 128
"""Inputs shorter than this per automaton get one pass of all automata of a
set, longer ones a pass in lanes for each."""
comptime _LEAST_STRETCH = 24
"""Below this the lanes spend what they gain on meeting again."""
comptime _FIRST_STRETCH = 64
"""The first of a scan that may stop early."""
comptime _NEAR_FIRST = 32
"""What such a scan walks a byte at a time before that."""
comptime _TURN = 1 << 16
"""The longest stretch before the next automaton has its turn: they start
small and grow fourfold, so a match that one automaton finds early costs a few
times the way to it, whatever the others are."""


struct _Table(TrivialRegisterPassable):
    """One automaton of the literal, its places looked up."""

    var classes: _Static
    var rows: Pointer[UInt16, ImmStaticOrigin]
    var slices: Pointer[Int32, ImmStaticOrigin]
    var ids: Pointer[Int32, ImmStaticOrigin]
    var accel: _Static
    var last: Int
    var inner: Int
    var reports: Int
    var skips: Int
    var dead: Int

    @always_inline
    def __init__(out self, p: _Static):
        self.classes = p.unsafe_offset(_D_CLASS)
        self.rows = p.unsafe_offset(
            Int(_get[DType.int32](p, 4 * _D_ROWS))
        ).unsafe_bitcast[UInt16]()
        self.slices = p.unsafe_offset(
            Int(_get[DType.int32](p, 4 * _D_SLICES))
        ).unsafe_bitcast[Int32]()
        self.ids = p.unsafe_offset(
            Int(_get[DType.int32](p, 4 * _D_IDS))
        ).unsafe_bitcast[Int32]()
        self.accel = p.unsafe_offset(Int(_get[DType.int32](p, 4 * _D_ACCEL)))
        self.last = Int(_get[DType.int32](p, 4 * _D_LAST))
        self.inner = Int(_get[DType.int32](p, 4 * _D_INNER))
        self.reports = Int(_get[DType.int32](p, 4 * _D_REPORTS))
        self.skips = Int(_get[DType.int32](p, 4 * _D_SKIPS))
        self.dead = Int(_get[DType.int32](p, 4 * _D_DEAD))

    @always_inline
    def step(self, cur: Int, b: Byte) -> Int:
        # In this order the walk waits for one load and nothing else.
        var column = self.rows.unsafe_offset(
            Int(self.classes[unsafe_offset=Int(b)])
        )
        return Int(column[unsafe_offset=cur])

    @always_inline
    def report[
        G: ReportGate, //
    ](
        self,
        cur: Int,
        pos: Int,
        input: Span[Byte, _],
        mut gate: G,
        mut out: List[SetMatch],
    ):
        """What ends at `pos`, with the walk in the reporting state `cur`."""
        var side = _SIDE_EDGE
        if pos < len(input):
            side = _side(input.unsafe_get(pos))
        var number = Int(self.rows[unsafe_offset=cur + self.last])
        var at = 8 * number + 2 * side
        var ids = self.ids.unsafe_offset(Int(self.slices[unsafe_offset=at]))
        var count = Int(self.slices[unsafe_offset=at + 1])
        comptime if G.EARLY:
            for i in range(count):
                var id = Int(ids[unsafe_offset=i])
                if gate.wants(id) and not gate.offer(SetMatch(id, pos)):
                    push_report(out, SetMatch(id, pos))
        else:
            var have = len(out)
            if unlikely(have + count + 1 > out.capacity()):
                out.reserve(2 * (have + count) + REPORT_INIT_CAP)
            # Usually there is one: written before it is known.
            out.resize(unsafe_uninit_length=have + count + 1)
            var p = out.unsafe_ptr().unsafe_offset(have)
            p[] = SetMatch(Int(ids[]), pos)
            for i in range(1, count):
                p[unsafe_offset=i] = SetMatch(Int(ids[unsafe_offset=i]), pos)
            out.shrink(have + count)


@no_inline
def _skip(tables: _Static, input: Span[Byte, _], start: Int, stop: Int) -> Int:
    """The first position from `start` whose byte is in the class of
    `tables` (two nibble tables), or the length, or one behind `stop` with no
    such byte before it."""
    comptime W = simd_width_of[DType.uint8]()
    var n = len(input)
    var p = input.unsafe_ptr()
    var pos = start
    var low = tables.unsafe_load[width=16]()
    var high = tables.unsafe_offset(16).unsafe_load[width=16]()
    comptime POW2 = SIMD[DType.uint8, 16](
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128
    )
    while pos + W <= n:
        if pos > stop:
            return pos
        var v = p.unsafe_offset(pos).unsafe_load[width=W]()
        var lo = v & 15
        var hi = v >> 4
        var rows = v.lt(0x80).select(
            nibble_lookup(low, lo), nibble_lookup(high, lo)
        )
        var hit = (rows & nibble_lookup(materialize[POW2](), hi)).ne(0)
        if any_nonzero_lane(hit.cast[DType.uint8]()):
            return pos + first_lane_index(lane_bits(hit))
        pos += W
    while pos < n:
        var b = input.unsafe_get(pos)
        var row = tables[unsafe_offset=16 * Int(b >> 7) + Int(b & 15)]
        if (row >> ((b >> 4) & 7)) & 1 != 0:
            break
        pos += 1
    return pos


@always_inline
def _hits[W: Int, //](hit: SIMD[DType.bool, W]) -> UInt64:
    """A bit per lane, whatever the target's mask form: these are few."""
    comptime if W == 8:
        return UInt64(pack_bits[dtype=DType.uint8, width=1](hit)[0])
    elif W == 16:
        return UInt64(pack_bits[dtype=DType.uint16, width=1](hit)[0])
    else:
        return UInt64(pack_bits[dtype=DType.uint32, width=1](hit)[0])


@always_inline
def _walk_one[
    G: ReportGate, //, skips: Bool
](
    t: _Table,
    input: Span[Byte, _],
    mut pos: Int,
    mut cur: Int,
    to: Int,
    mut work: Int,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """Walk to `to`, reporting what ends before it. `work` counts steps, a
    skip as four. True when the scan is over."""
    var limit = t.skips if skips else t.inner
    var at = pos
    var state = cur
    while at < to:
        if unlikely(state < limit):
            if state < t.inner:
                if state == t.dead:
                    return True
                t.report(state, at, input, gate, out)
                comptime if G.EARLY:
                    if gate.enough(out):
                        return True
            elif state >= t.reports:
                comptime if skips:
                    # A scan that may stop early does not run away.
                    var stop = len(input)
                    comptime if G.EARLY:
                        stop = 2 * at + 512
                    var next = _skip(
                        t.accel.unsafe_offset(
                            32 * Int(t.rows[unsafe_offset=state + t.last])
                        ),
                        input,
                        at,
                        stop,
                    )
                    work += 4 - (next - at)
                    if next > at:
                        at = next
                        continue
        state = t.step(state, input.unsafe_get(at))
        at += 1
    work += at - pos
    pos = at
    cur = state
    return False


@no_inline
def _walk_lanes[
    G: ReportGate, //
](
    t: _Table,
    input: Span[Byte, _],
    mut pos: Int,
    mut cur: Int,
    to: Int,
    grow: Bool,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """Walk towards `to` in `_LANES` lanes, up to fewer than
    `_LANES * _LEAST_STRETCH` bytes before it. True when the scan is over."""
    comptime W = simd_width_of[DType.uint16]()
    var trail = Array[UInt16, _LANES * _STRETCH](uninitialized=True)
    var tp = Pointer(to=trail.unsafe_get(0))
    var size = _FIRST_STRETCH if grow else _STRETCH
    var bad = 0
    while pos < to:
        # Whole vectors of trail.
        size = min(size, (to - pos) // _LANES) & ~(32 // _LANES - 1)
        if size < _LEAST_STRETCH:
            return False
        var p = input.unsafe_ptr().unsafe_offset(pos)
        var total = _LANES * size
        if bad > total // 4:
            # The guesses do not hold: one lane, until that is paid back.
            for i in range(total):
                tp[unsafe_offset=i] = UInt16(cur)
                cur = t.step(cur, p[unsafe_offset=i])
            bad -= total // 4
        else:
            var a = cur
            var b = cur
            var c = cur
            var d = cur
            var p1 = p.unsafe_offset(size)
            var p2 = p.unsafe_offset(2 * size)
            var p3 = p.unsafe_offset(3 * size)
            var t1 = tp.unsafe_offset(size)
            var t2 = tp.unsafe_offset(2 * size)
            var t3 = tp.unsafe_offset(3 * size)
            for i in range(size):
                tp[unsafe_offset=i] = UInt16(a)
                t1[unsafe_offset=i] = UInt16(b)
                t2[unsafe_offset=i] = UInt16(c)
                t3[unsafe_offset=i] = UInt16(d)
                a = t.step(a, p[unsafe_offset=i])
                b = t.step(b, p1[unsafe_offset=i])
                c = t.step(c, p2[unsafe_offset=i])
                d = t.step(d, p3[unsafe_offset=i])
            # Join: from the true state at the start of a lane until the
            # walk meets the lane's own.
            var ends = Array[Int, _LANES](fill=0)
            ends.unsafe_get(1) = b
            ends.unsafe_get(2) = c
            ends.unsafe_get(3) = d
            var state = a
            for lane in range(1, _LANES):
                var i = lane * size
                var end = i + size
                while i < end and Int(tp[unsafe_offset=i]) != state:
                    tp[unsafe_offset=i] = UInt16(state)
                    state = t.step(state, p[unsafe_offset=i])
                    i += 1
                bad += i - lane * size
                if i < end:
                    state = ends.unsafe_get(lane)
            cur = state
            bad = max(0, bad - total // 32)
        # Reports, from the trail.
        var i = 0
        var limit = SIMD[DType.uint16, W](UInt16(t.inner))
        while i < total:
            var hit = tp.unsafe_offset(i).unsafe_load[width=W]().lt(limit)
            if any_nonzero_lane(hit.cast[DType.uint8]()):
                var bits = _hits(hit)
                while bits != 0:
                    var j = i + Int(count_trailing_zeros(bits))
                    bits &= bits - 1
                    var state = Int(tp[unsafe_offset=j])
                    if state == t.dead:
                        return True
                    t.report(state, pos + j, input, gate, out)
                    comptime if G.EARLY:
                        if gate.enough(out):
                            return True
            i += W
        pos += total
        comptime if G.EARLY:
            if gate.enough(out):
                return True
        if size < _STRETCH:
            size *= 2
    return False


struct _Walk(TrivialRegisterPassable):
    """The walk of one automaton, a stretch at a time (`go`)."""

    var t: _Table
    var pos: Int
    var cur: Int
    var trial: Int
    """The next stretch with skips."""
    var span: Int
    """The next stretch in lanes, after skips that did not pay."""
    var over: Bool

    @always_inline
    def __init__(out self, table: _Static):
        self.t = _Table(table)
        self.pos = 0
        self.cur = Int(_get[DType.int32](table, 4 * _D_START))
        self.trial = _LANES * _LEAST_STRETCH
        self.span = _SPAN
        self.over = False


@no_inline
def _walk_on[
    G: ReportGate, //
](
    mut w: _Walk,
    input: Span[Byte, _],
    limit: Int,
    mut gate: G,
    mut out: List[SetMatch],
):
    """Go on to `limit`, or a few bytes less, or to the end of the input and
    what is reported there: then, and once `gate` has enough, `w` is `over`."""
    comptime NEAR = _LANES * _LEAST_STRETCH
    var t = w.t
    var n = len(input)
    var to = min(n, limit)
    var pos = w.pos
    var cur = w.cur
    var work = 0
    var skips = t.skips > t.reports
    w.over = True
    comptime if G.EARLY:
        # Before four places are walked at once: it may be over here.
        if pos == 0 and _walk_one[skips=False](
            t, input, pos, cur, min(to, _NEAR_FIRST), work, gate, out
        ):
            return
    while to - pos >= NEAR:
        if skips:
            # A stretch with skips; the lanes when they do not pay, for
            # longer each time.
            var from_ = pos
            work = 0
            if _walk_one[skips=True](
                t, input, pos, cur, min(to, pos + w.trial), work, gate, out
            ):
                return
            if 4 * work < pos - from_:
                w.trial = _STRETCH
                w.span = _SPAN
                continue
            w.trial = _TRIAL
        if _walk_lanes(
            t,
            input,
            pos,
            cur,
            min(to, pos + w.span) if skips else to,
            G.EARLY,
            gate,
            out,
        ):
            return
        if not skips:
            break
        w.span = min(2 * w.span, 64 * _SPAN)
    if to == n:
        if _walk_one[skips=False](t, input, pos, cur, n, work, gate, out):
            return
        if cur < t.reports and cur != t.dead:
            t.report(cur, n, input, gate, out)
        return
    w.pos = pos
    w.cur = cur
    w.over = False


@no_inline
def _walk_short[
    G: ReportGate, //
](blob: _Static, input: Span[Byte, _], mut gate: G, mut out: List[SetMatch],):
    """`_walk_on` over all of an input too short for lanes or skips, without a
    `_Walk` in memory."""
    var t = _Table(blob)
    var pos = 0
    var cur = Int(_get[DType.int32](blob, 4 * _D_START))
    var work = 0
    var n = len(input)
    if _walk_one[skips=False](t, input, pos, cur, n, work, gate, out):
        return
    if cur < t.reports and cur != t.dead:
        t.report(cur, n, input, gate, out)


@always_inline
def _order_ids(mut out: List[SetMatch], start: Int):
    """Reports of one end, a sorted stretch per automaton."""
    var p = out.unsafe_ptr()
    for i in range(start + 1, len(out)):
        var m = p[unsafe_offset=i]
        var j = i
        while j > start and p[unsafe_offset=j - 1].id > m.id:
            p[unsafe_offset=j] = p[unsafe_offset=j - 1]
            j -= 1
        p[unsafe_offset=j] = m


struct DFAScan[count: Int]:
    """A scan of a set's automata for a verb that may stop early: they take
    turns, a stretch each (`advance`)."""

    var blob: _Static
    var walks: Array[_Walk, Self.count]
    var over: Bool

    @always_inline
    def __init__(out self, blob: _Static):
        self.blob = blob
        self.walks = Array[_Walk, Self.count](uninitialized=True)
        comptime for k in range(Self.count):
            self.walks.unsafe_get(k) = _Walk(
                blob.unsafe_offset(Int(_get[DType.int32](blob, 4 * (k + 1))))
            )
        self.over = False

    def advance[
        G: ReportGate, //
    ](
        mut self,
        input: Span[Byte, _],
        limit: Int,
        mut gate: G,
        mut out: List[SetMatch],
    ):
        """Append what ends before `limit`, or a little less, and was not
        reported yet. `over` when there is nothing more, or when `gate` has
        enough."""
        var n = len(input)
        comptime if Self.count > 1:
            if self.walks.unsafe_get(0).pos == 0:
                var to = min(TOGETHER_MOST * Self.count, min(n, limit))
                _walk_together(self.blob, input, to, gate, out, self.walks)
                if gate.enough(out) or to == n:
                    self.over = True
                    return
        var over = True
        for k in range(Self.count):
            ref w = self.walks.unsafe_get(k)
            if w.over or w.pos >= limit:
                over = over and w.over
                continue
            _walk_on(w, input, limit, gate, out)
            if gate.enough(out):
                over = True
                break
            over = over and w.over
        self.over = over


@no_inline
def _walk_together[
    G: ReportGate, //, count: Int
](
    blob: _Static,
    input: Span[Byte, _],
    to: Int,
    mut gate: G,
    mut out: List[SetMatch],
    mut walks: Array[_Walk, count],
):
    """All automata side by side, from the start of the input to `to`, where
    `walks` go on if that is not the end. They do not wait for each other's
    loads, so a byte costs little more than with one, and the reports need no
    merge. These are taken from a trail, as in `_walk_lanes`."""
    comptime W = simd_width_of[DType.uint16]()
    comptime BLOCK = 128
    var tables = Array[_Table, count](uninitialized=True)
    var cur = Array[Int, count](uninitialized=True)
    # The rows of the states that report, but for those that do at the end of
    # the input only: from `least`, `span` of them.
    var least = Array[UInt16, count](uninitialized=True)
    var span = Array[UInt16, count](uninitialized=True)
    comptime for k in range(count):
        var at = blob.unsafe_offset(Int(_get[DType.int32](blob, 4 * (k + 1))))
        var t = _Table(at)
        tables.unsafe_get(k) = t
        cur.unsafe_get(k) = Int(_get[DType.int32](at, 4 * _D_START))
        least.unsafe_get(k) = UInt16(t.last + 1 if t.dead == 0 else 0)
        span.unsafe_get(k) = UInt16(t.inner) - least.unsafe_get(k)
    var trail = Array[UInt16, count * BLOCK](uninitialized=True)
    var tp = Pointer(to=trail.unsafe_get(0))
    var n = len(input)
    var pos = 0
    var most = BLOCK
    comptime if G.EARLY:
        most = _NEAR_FIRST
    while pos < to:
        var size = min(most, to - pos)
        var p = input.unsafe_ptr().unsafe_offset(pos)
        for i in range(size):
            var b = p[unsafe_offset=i]
            comptime for k in range(count):
                var state = cur.unsafe_get(k)
                tp[unsafe_offset=k * BLOCK + i] = UInt16(state)
                cur.unsafe_get(k) = tables.unsafe_get(k).step(state, b)
        for i in range(0, size, W):
            var hit = SIMD[DType.bool, W](fill=False)
            comptime for k in range(count):
                var v = tp.unsafe_offset(k * BLOCK + i).unsafe_load[width=W]()
                hit |= (v - least.unsafe_get(k)).lt(span.unsafe_get(k))
            if not any_nonzero_lane(hit.cast[DType.uint8]()):
                continue
            var bits = _hits(hit)
            if size - i < W:
                bits &= (UInt64(1) << UInt64(size - i)) - 1
            while bits != 0:
                var j = i + Int(count_trailing_zeros(bits))
                bits &= bits - 1
                var have = len(out)
                comptime for k in range(count):
                    var state = tp[unsafe_offset=k * BLOCK + j]
                    if state - least.unsafe_get(k) < span.unsafe_get(k):
                        tables.unsafe_get(k).report(
                            Int(state), pos + j, input, gate, out
                        )
                _order_ids(out, have)
        comptime if G.EARLY:
            if gate.enough(out):
                return
            most = BLOCK
        pos += size
    if to < n:
        comptime for k in range(count):
            ref w = walks.unsafe_get(k)
            w.pos = pos
            w.cur = cur.unsafe_get(k)
        return
    var have = len(out)
    comptime for k in range(count):
        ref t = tables.unsafe_get(k)
        var state = cur.unsafe_get(k)
        if state < t.reports and state != t.dead:
            t.report(state, n, input, gate, out)
    _order_ids(out, have)


@always_inline
def dfas_scan_until[
    G: ReportGate, //, count: Int
](blob: _Static, input: Span[Byte, _], mut gate: G) -> List[SetMatch]:
    """Every report of the `count` automata of a set, in contract order, or
    what is left once `gate` has enough."""
    var out = List[SetMatch]()
    var n = len(input)
    comptime if count == 1:
        if n < _LANES * _LEAST_STRETCH:
            var table = blob.unsafe_offset(Int(_get[DType.int32](blob, 4)))
            _walk_short(table, input, gate, out)
            return out^
    comptime if count > 1:
        if n < TOGETHER_MOST * count:
            var none = Array[_Walk, count](uninitialized=True)
            _walk_together(blob, input, n, gate, out, none)
            return out^
    var scan = DFAScan[count](blob)
    comptime if count > 1:
        comptime if G.EARLY:
            var limit = TOGETHER_MOST
            while not scan.over:
                scan.advance(input, limit, gate, out)
                limit += min(3 * limit, _TURN)
            return out^
    _walk_on(scan.walks.unsafe_get(0), input, n, gate, out)
    comptime if count > 1:
        for k in range(1, count):
            var more = List[SetMatch]()
            _walk_on(scan.walks.unsafe_get(k), input, n, gate, more)
            out = merge_reports(out^, more)
    return out^
