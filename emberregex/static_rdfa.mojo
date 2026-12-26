"""Reverse DFA for one pattern: start-of-match recovery behind the
leftmost-first forward scan (static_lfdfa.mojo).

The forward scan reports where the leftmost-first match ENDS and
deliberately knows nothing about where it began — that is what lets it
fold the unanchored restart into every state. This automaton walks
leftward from that end over the NFA with its edges reversed, seeded at
MATCH, and accepts at every position where the pattern's entry state is
live: exactly the positions a match ending at `end` can start from. The
smallest accepting position at or above the caller's `floor` is the
match start, and it is the leftmost-first start with no priority
bookkeeping at all: a position left of the true start with a match
ending at `end` would be an earlier match start, and the forward scan
would have reported that one.

Anchors mirror the forward design with the roles swapped, exactly as in
the set lane's `set_reverse.mojo` (whose closure this reuses): walking
leftward the byte just consumed IS `input[p]`, so EOL resolves during
the closure, while BOL depends on the byte about to be consumed and is
deferred to per-state flag bits the walker checks against `p == 0` and
`input[p - 1] == '\\n'`. A pending BOL kind is never stepped past on
the transition that does not resolve it: only BOL_MULTILINE on the
'\\n' byte walks through (`(?:x^y|y)` on "xy" starts at 1, not 0).

Word boundaries follow the same mirror. Walking leftward the byte just
consumed is the anchor's look-AHEAD side and the byte about to be
consumed its look-behind, so a reverse state records the word class of
the byte it was entered on (the `right` class, set only while a word
anchor is pending — `\\b`-free states intern exactly as before), keeps
word anchors as pending members, and resolves them against the byte it
is about to consume: on the transition (expanding the anchor's reverse
continuation before taking the predecessors) and in the accept flags
(`RDFA_WB_LEFT_WORD` / `RDFA_WB_LEFT_NONWORD`: the entry becomes live
iff `input[p - 1]` has that class, out of input counting as non-word).

The walk is bounded by `end - floor` and by the automaton dying, so for
`findall` it never passes the previous match end. It is also accelerated
the way the forward walk is: a reverse state that self-loops on all but
<= 2 bytes (the `.*` of `.*x`, walking back over everything but '\n')
SIMD-scans backward to the previous exit byte — the whole run is one
state with one flag byte, so its leftmost position is the only one that
matters. States carrying a BOL flag are excluded (a '\n' inside the run
would be an accept point the skip cannot see).
"""

from std.bit import count_trailing_zeros
from std.collections import Array
from std.math import iota
from std.sys import simd_width_of

from .raw import Raw
from .ast import AnchorKind
from .constants import CHAR_NEWLINE, is_word_byte
from .nfa import NFA, NFAStateKind
from .set_reverse import _rev_flat_closure
from .simd_kernels import (
    AccelSet,
    _class_contains,
    nibble_table_from,
    rfind_in_class,
)
from .simd_scan import lane_bits, last_lane_index
from .static_dfa import (
    accel_class_worth_trying,
    accel_worth_trying,
    edfa_id_dtype,
    EDFA_NFA_CAP,
    _HT_CAP,
    _HTab,
    _MIN_CAP,
    _StateBits,
    _WB_PREV_SALT,
    _bs_any,
    _bs_eq,
    _bs_hash_w,
    _bs_set,
    _bs_words,
    _cells_fill,
    _class_bounds,
    _FlatNFA,
    _class_ranges,
    _ht_slot,
    _row_cells,
    _word_classes,
    _minimize,
    _nfa_has_word_anchor,
    _wb_holds,
    _word_anchor_bits,
    WbMode,
)

# Per-state accept bits.
comptime RDFA_NORM: UInt8 = 1  # the entry state is live here
comptime RDFA_BOL0: UInt8 = 2  # ...after resolving BOL kinds at p == 0
comptime RDFA_BOLNL: UInt8 = 4  # ...after resolving BOL_MULTILINE after '\n'
# ...after resolving a pending word anchor against input[p - 1] being a
# word byte / a non-word byte (or p == 0). Both together are RDFA_NORM.
comptime RDFA_WB_LEFT_WORD: UInt8 = 8
comptime RDFA_WB_LEFT_NONWORD: UInt8 = 16

# Same cap as the forward table: the reverse automaton of a pattern that
# fits EDFA_STATE_CAP forward states normally fits comfortably, and
# `_minimize` only covers this many.
comptime RDFA_STATE_CAP = _MIN_CAP


struct RDFA(Copyable, Movable):
    """Comptime-computed reverse DFA. Only ever exists as a comptime
    value; the walker reads the materialized forms (`table_bytes` /
    `int_arr` of its table and flags)."""

    var valid: Bool
    var num_states: Int
    var table: List[Int]  # num_states * 256; -1 = dead
    var flags: List[Int]  # RDFA_* bits per state
    var seed_at_end: Int  # end == len(input)
    var seed_at_nl: Int  # end < len and input[end] == '\n'
    var seed_other: Int  # end < len and input[end] a non-word byte
    var seed_other_word: Int  # end < len and input[end] a word byte
    var any_bol0: Bool
    var any_bolnl: Bool
    var any_wb: Bool  # some state carries an RDFA_WB_* bit
    # Accelerated states (no BOL flag): self-loop on all but <= 2 bytes,
    # or on a nibble-encodable set — the same two flavours as EagerDFA,
    # scanning backward. Every reverse self-loop is a genuine one (there
    # is no restart here), so none is vetoed.
    var accel: AccelSet

    def __init__(out self):
        self.valid = False
        self.num_states = 1
        # One vector store, not `fill=` (see `EagerDFA.__init__`).
        self.table = List[Int](unsafe_uninit_length=256)
        self.table.unsafe_ptr().unsafe_bitcast[Int64]().unsafe_store(
            SIMD[DType.int64, 256](-1)
        )
        self.flags = List[Int](fill=0, length=1)
        self.seed_at_end = 0
        self.seed_at_nl = 0
        self.seed_other = 0
        self.seed_other_word = 0
        self.any_bol0 = False
        self.any_bolnl = False
        self.any_wb = False
        self.accel = AccelSet()


def _rev_bol_reaches_start(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    pred_data: List[Int],
    pred_off: List[Int],
    pred_len: List[Int],
    start: Int,
    members: _StateBits,
    at_zero: Bool,
) -> Bool:
    """Comptime: resolving the BOL anchors in this reverse set (both
    kinds at position 0, BOL_MULTILINE only after a '\\n') and walking
    their epsilon predecessors — can the pattern's entry be reached?
    Mirrors `_bol_start_ids` for a single entry state, over the flat
    views (this runs twice per reverse state; the NFA and its nested
    predecessor lists would be copied on every call)."""
    var n = len(kinds)
    var visited = _StateBits(0)
    var stack = List[Int]()
    for l in range(64):
        var w = members[l]
        while w != 0:
            var s = 64 * l + Int(count_trailing_zeros(w))
            w &= w - 1
            if kinds.unsafe_get(s) != NFAStateKind.anchor:
                continue
            match anchors.unsafe_get(s):
                case .bol:
                    if at_zero:
                        stack.append(s)
                case .bol_multiline:
                    stack.append(s)
                case _:
                    pass
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n:
            continue
        if (visited[s >> 6] >> UInt64(s & 63)) & 1 != 0:
            continue
        _bs_set(visited, s)
        if s == start:
            return True
        var off = pred_off.unsafe_get(s)
        for k in range(pred_len.unsafe_get(s)):
            var p = pred_data.unsafe_get(off + k)
            var pk = kinds.unsafe_get(p)
            match pk:
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    match anchors.unsafe_get(p):
                        case .bol:
                            if at_zero:
                                stack.append(p)
                        case .bol_multiline:
                            stack.append(p)
                        case _:
                            pass
                case _:
                    pass
    return False


def _bol_ml_behind(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    pred_data: List[Int],
    pred_off: List[Int],
    pred_len: List[Int],
    members: _StateBits,
) -> _StateBits:
    """Comptime: the BOL_MULTILINE anchors in `members` plus every state
    that reaches one without consuming, once the byte before them is known
    to be a '\\n': back through SPLIT / SAVE and further BOL_MULTILINE
    anchors. The consuming predecessors of all of these are where the
    leftward step on '\\n' goes on; those of the anchor alone lost every
    path with a SPLIT in between, so `(?m)\\s(?:b|^)a` had no start on
    "\\na". The set lane's `_bol_ml_back`, over bitsets.

    No EOL kind or word anchor can stand behind the anchor here:
    `_dfa_candidate` keeps such patterns off the DFA lanes."""
    var out = _StateBits(0)
    var stack = List[Int]()
    for l in range(64):
        var w = members[l]
        while w != 0:
            stack.append(64 * l + Int(count_trailing_zeros(w)))
            w &= w - 1
    while len(stack) > 0:
        var s = stack.pop()
        if (out[s >> 6] >> UInt64(s & 63)) & 1 != 0:
            continue
        _bs_set(out, s)
        var off = pred_off.unsafe_get(s)
        for k in range(pred_len.unsafe_get(s)):
            var p = pred_data.unsafe_get(off + k)
            match kinds.unsafe_get(p):
                case .split | .save:
                    stack.append(p)
                case .anchor:
                    if anchors.unsafe_get(p) == AnchorKind.bol_multiline:
                        stack.append(p)
                case _:
                    pass
    return out


def _rev_wb_resolve(
    kinds: List[NFAStateKind],
    anchors: List[AnchorKind],
    pred_data: List[Int],
    pred_off: List[Int],
    pred_len: List[Int],
    wb_bits: _StateBits,
    bits: _StateBits,
    left_word: Bool,
    right_word: Bool,
    entry: Int,
    mut entry_hit: Bool,
    mut resolved: _StateBits,
) -> _StateBits:
    """Comptime: `bits` with every pending word anchor that holds between
    `left_word` (the byte about to be consumed) and `right_word` (the
    byte just consumed) walked past: its backward epsilon closure joins
    the set (nested anchors resolved the same way, BOL kinds kept
    pending) and the anchor itself goes into `resolved`, so the step can
    follow its consuming predecessors like any plain member's. Sets
    `entry_hit` when a resolved anchor IS the pattern's entry (`\\bfoo`:
    the entry is live exactly then)."""
    var out = bits
    var pend = bits & wb_bits
    for l in range(64):
        var w = pend[l]
        while w != 0:
            var a = 64 * l + Int(count_trailing_zeros(w))
            w &= w - 1
            if not _wb_holds(anchors.unsafe_get(a), left_word, right_word):
                continue
            if a == entry:
                entry_hit = True
            var seeds = List[Int](fill=a, length=1)
            var c = _rev_flat_closure(
                kinds,
                anchors,
                pred_data,
                pred_off,
                pred_len,
                seeds,
                False,
                False,
                WbMode.resolve,
                left_word,
                right_word,
            )
            # Anchors still in the closure are the ones that held (a
            # nested one that did not is dropped by the closure).
            resolved = resolved | (c & wb_bits)
            if (c & wb_bits)[entry >> 6] >> UInt64(entry & 63) & 1 != 0:
                entry_hit = True
            out = out | c
    return out


def build_reverse_dfa(nfa: NFA, enabled: Bool, out result: RDFA):
    """Determinize the reversed NFA, anchored at MATCH — runs at compile
    time. Invalid when disabled, when the NFA cannot ride a DFA, or when
    the state count exceeds RDFA_STATE_CAP.

    Same bitset machinery as `set_reverse.build_reverse_dfa` (reverse
    sets are SIMD bitsets, the raw step is predecessors-of-members AND
    per-class acceptance, per-seed closures memoized), minus the report
    slices: the only question per state is whether the single entry is
    live, directly or through a BOL anchor.
    """
    result = RDFA()
    if not enabled or not nfa.can_use_dfa:
        return
    var n = len(nfa.states)
    if n > EDFA_NFA_CAP:
        return
    var flat = _FlatNFA(nfa)
    var nclasses = flat.nclasses
    var nl_class = flat.nl_class
    ref kinds = flat.kinds
    ref anchors = flat.anchors
    ref cls_mask = flat.cls_mask
    ref eol_bits = flat.eol_bits
    var has_bol_ml = flat.has_bol_ml
    var rep_lo = SIMD[DType.int32, 256](0)
    var rep_hi = SIMD[DType.int32, 256](0)
    _class_ranges(flat.reps, rep_lo, rep_hi)
    var nw = _bs_words(n)
    var ncw = (nclasses + 63) >> 6
    # Every List below is read and written through a raw pointer (~0.5 us
    # in the comptime interpreter; `unsafe_get` ~26, `list[i]` ~50, a lane
    # write into a 64-lane bitset ~5), bitsets a word at a time.
    var kinds_p = Raw(kinds.unsafe_ptr())
    var anchors_p = Raw(anchors.unsafe_ptr())
    var out1_p = Raw(flat.out1s.unsafe_ptr())
    var out2_p = Raw(flat.out2s.unsafe_ptr())
    var cm_p = Raw(cls_mask.unsafe_ptr())

    # Predecessors over the main control flow, in `_reverse_edges` order
    # (sources ascending, a SPLIT's `out1` edge before its `out2` edge),
    # as one flat list with per-target offsets, plus a bitset per target.
    var pred_len = List[Int](fill=0, length=n)
    var plen_p = Raw(pred_len.unsafe_ptr())
    for s in range(n):
        var kind = kinds_p[unsafe_offset=s]
        if kind == NFAStateKind.match:
            continue
        var t1 = out1_p[unsafe_offset=s]
        if t1 >= 0 and t1 < n:
            plen_p[unsafe_offset=t1] = plen_p[unsafe_offset=t1] + 1
        if kind == NFAStateKind.split:
            var t2 = out2_p[unsafe_offset=s]
            if t2 >= 0 and t2 < n:
                plen_p[unsafe_offset=t2] = plen_p[unsafe_offset=t2] + 1
    var pred_off = List[Int](fill=0, length=n)
    var poff_p = Raw(pred_off.unsafe_ptr())
    var fill_at = List[Int](fill=0, length=n)
    var fill_p = Raw(fill_at.unsafe_ptr())
    var npred = 0
    for t in range(n):
        poff_p[unsafe_offset=t] = npred
        fill_p[unsafe_offset=t] = npred
        npred += plen_p[unsafe_offset=t]
    var pred_data = List[Int](fill=0, length=npred)
    var pdata_p = Raw(pred_data.unsafe_ptr())
    var pred_bits = List[_StateBits](fill=_StateBits(0), length=n)
    var pbits_p = pred_bits.unsafe_ptr()
    var pbits_w = pbits_p.unsafe_bitcast[UInt64]()
    for s in range(n):
        var kind = kinds_p[unsafe_offset=s]
        if kind == NFAStateKind.match:
            continue
        var sbit = UInt64(1) << UInt64(s & 63)
        var t1 = out1_p[unsafe_offset=s]
        if t1 >= 0 and t1 < n:
            pdata_p[unsafe_offset=fill_p[unsafe_offset=t1]] = s
            fill_p[unsafe_offset=t1] = fill_p[unsafe_offset=t1] + 1
            var wi = t1 * 64 + (s >> 6)
            pbits_w[unsafe_offset=wi] = pbits_w[unsafe_offset=wi] | sbit
        if kind == NFAStateKind.split:
            var t2 = out2_p[unsafe_offset=s]
            if t2 >= 0 and t2 < n:
                pdata_p[unsafe_offset=fill_p[unsafe_offset=t2]] = s
                fill_p[unsafe_offset=t2] = fill_p[unsafe_offset=t2] + 1
                var wi = t2 * 64 + (s >> 6)
                pbits_w[unsafe_offset=wi] = pbits_w[unsafe_offset=wi] | sbit

    # Per class: the states accepting it.
    var acc = List[_StateBits](fill=_StateBits(0), length=nclasses)
    var acc_p = acc.unsafe_ptr()
    var acc_w = acc_p.unsafe_bitcast[UInt64]()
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

    var match_states = List[Int]()
    for s in range(n):
        if kinds_p[unsafe_offset=s] == NFAStateKind.match:
            match_states.append(s)
    if len(match_states) == 0:
        return

    # Pending anchors are members that are never stepped past on a
    # transition that does not resolve them: BOL kinds (resolved by the
    # walker's flag checks at p == 0 / after '\n', and BOL_MULTILINE also
    # on the '\n' transition itself) and word anchors (resolved per
    # transition against the byte about to be consumed).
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
    var has_wb = _nfa_has_word_anchor(nfa)
    var wb_bits = _word_anchor_bits(kinds, anchors)
    var st = nfa.start

    var sets_bits = List[_StateBits]()
    var rightv = SIMD[DType.int8, 256](
        0
    )  # word class of the byte just consumed
    var hashv = SIMD[DType.uint64, 256](0)
    # Interned sets are found through `htab` (static_dfa `_HTab`).
    var htab = _HTab(0)
    var nsets = 0
    var sets_p = Raw(sets_bits.unsafe_ptr())

    # Seeds: MATCH closed in each end context (plus the mid-input context
    # after a word byte when a word anchor exists).
    var starts = List[
        Int
    ]()  # (other, at-nl, at-end[, other-word]) — _minimize order
    var nseed = 4 if has_wb else 3
    for k in range(nseed):
        var ctx = k if k < 3 else 0
        var closed = _rev_flat_closure(
            kinds,
            anchors,
            pred_data,
            pred_off,
            pred_len,
            match_states,
            ctx == 2,
            ctx >= 1,
            WbMode.pending,
        )
        var right = k == 3 and _bs_any(closed & wb_bits)
        var h = _bs_hash_w(closed, nw)
        if right:
            h ^= _WB_PREV_SALT
        var found = -1
        var hs = _ht_slot(h)
        while True:
            var e = Int(htab[hs])
            if e == 0:
                break
            if (
                hashv[e - 1] == h
                and Int(rightv[e - 1]) == Int(right)
                and _bs_eq(sets_p[unsafe_offset=e - 1], closed)
            ):
                found = e - 1
                break
            hs = (hs + 1) & (_HT_CAP - 1)
        if found < 0:
            found = nsets
            hashv[found] = h
            rightv[found] = Int8(1) if right else Int8(0)
            htab[hs] = Int16(found + 1)
            sets_bits.append(closed)
            sets_p = Raw(sets_bits.unsafe_ptr())
            nsets += 1
        starts.append(found)

    var gslot = List[Int](fill=-1, length=n)
    var gslot_p = Raw(gslot.unsafe_ptr())
    var gval_o = List[_StateBits]()
    var gval_n = List[_StateBits]()
    var gvo_p = Raw(gval_o.unsafe_ptr())
    var gvn_p = Raw(gval_n.unsafe_ptr())
    var ngval = 0
    var one_seed = List[Int](fill=0, length=1)
    var need_nl_variant = has_bol_ml or _bs_any(eol_bits)
    var word_cls = _word_classes(rep_lo, nclasses)
    var bounds = _class_bounds(flat.reps)
    var bounds_p = Raw(bounds.unsafe_ptr())

    var rows = List[SIMD[DType.int32, 256]]()
    var cur = 0
    while cur < nsets:
        var cur_bits = sets_p[unsafe_offset=cur]
        var cur_right = Int(rightv[cur]) != 0
        var cur_wb = has_wb and _bs_any(cur_bits & wb_bits)
        # Predecessors of the members that may be stepped past: the
        # pending anchors are excluded here and re-admitted per class
        # below (BOL_MULTILINE on '\n', word anchors that hold).
        var step_bits = cur_bits & ~bol_bits & ~wb_bits
        var pu0 = _StateBits(0)
        for l in range(nw):
            var w = step_bits[l]
            while w != 0:
                var t = 64 * l + Int(count_trailing_zeros(w))
                w &= w - 1
                pu0 = pu0 | pbits_p[unsafe_offset=t]
        var pu_nl = pu0
        if has_bol_ml and _bs_any(cur_bits & bol_ml_bits):
            var bm = _bol_ml_behind(
                kinds,
                anchors,
                pred_data,
                pred_off,
                pred_len,
                cur_bits & bol_ml_bits,
            )
            for l in range(nw):
                var w = bm[l]
                while w != 0:
                    var t = 64 * l + Int(count_trailing_zeros(w))
                    w &= w - 1
                    pu_nl = pu_nl | pbits_p[unsafe_offset=t]
        # Word anchors resolve against the class of the byte about to be
        # consumed: one resolved predecessor set per class.
        var pu_w = pu0
        var pu_n = pu0
        var pu_n_nl = pu_nl
        if cur_wb:
            for li in range(2):
                var left = li == 0
                var hit = False
                var resolved = _StateBits(0)
                var r = _rev_wb_resolve(
                    kinds,
                    anchors,
                    pred_data,
                    pred_off,
                    pred_len,
                    wb_bits,
                    cur_bits,
                    left,
                    cur_right,
                    st,
                    hit,
                    resolved,
                )
                # The closure's new plain members, plus the anchors that
                # resolved (their predecessors are stepped past now).
                var extra = ((r & ~cur_bits) & ~bol_bits & ~wb_bits) | resolved
                var pe = _StateBits(0)
                for l in range(nw):
                    var w = extra[l]
                    while w != 0:
                        var t = 64 * l + Int(count_trailing_zeros(w))
                        w &= w - 1
                        pe = pe | pbits_p[unsafe_offset=t]
                if left:
                    pu_w = pu0 | pe
                else:
                    pu_n = pu0 | pe
                    # A BOL_MULTILINE the continuation reached is walked
                    # past on the '\n' transition like a pending one.
                    var extra_ml = _bol_ml_behind(
                        kinds,
                        anchors,
                        pred_data,
                        pred_off,
                        pred_len,
                        (r & ~cur_bits) & bol_ml_bits,
                    )
                    var pe_ml = _StateBits(0)
                    for l in range(nw):
                        var w = extra_ml[l]
                        while w != 0:
                            var t = 64 * l + Int(count_trailing_zeros(w))
                            w &= w - 1
                            pe_ml = pe_ml | pbits_p[unsafe_offset=t]
                    pu_n_nl = pu_nl | pe | pe_ml

        rows.append(SIMD[DType.int32, 256](-1))
        var row = _row_cells(rows.unsafe_ptr()).unsafe_offset(cur * 256)
        for ci in range(nclasses):
            var is_nl = ci == nl_class
            var cw = (word_cls[ci >> 6] >> UInt64(ci & 63)) & 1 != 0
            var pu: _StateBits
            if is_nl:
                pu = pu_n_nl
            elif cw:
                pu = pu_w
            else:
                pu = pu_n
            var raw = pu & acc_p[unsafe_offset=ci]
            var closed = _StateBits(0)
            var live = False
            for l in range(nw):
                var w = raw[l]
                if w != 0:
                    live = True
                while w != 0:
                    var p = 64 * l + Int(count_trailing_zeros(w))
                    w &= w - 1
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
                            WbMode.pending,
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
                                WbMode.pending,
                            )
                        gval_o.append(g_o)
                        gval_n.append(g_n)
                        gvo_p = Raw(gval_o.unsafe_ptr())
                        gvn_p = Raw(gval_n.unsafe_ptr())
                        slot = ngval
                        ngval += 1
                        gslot_p[unsafe_offset=p] = slot
                    if is_nl:
                        closed = closed | gvn_p[unsafe_offset=slot]
                    else:
                        closed = closed | gvo_p[unsafe_offset=slot]
            if not live:
                continue
            var right = cw and has_wb and _bs_any(closed & wb_bits)
            var h = _bs_hash_w(closed, nw)
            if right:
                h ^= _WB_PREV_SALT
            var tid = -1
            var hs = _ht_slot(h)
            while True:
                var e = Int(htab[hs])
                if e == 0:
                    break
                if (
                    hashv[e - 1] == h
                    and Int(rightv[e - 1]) == Int(right)
                    and _bs_eq(sets_p[unsafe_offset=e - 1], closed)
                ):
                    tid = e - 1
                    break
                hs = (hs + 1) & (_HT_CAP - 1)
            if tid < 0:
                if nsets >= RDFA_STATE_CAP + 1:
                    return
                tid = nsets
                hashv[tid] = h
                rightv[tid] = Int8(1) if right else Int8(0)
                htab[hs] = Int16(tid + 1)
                sets_bits.append(closed)
                sets_p = Raw(sets_bits.unsafe_ptr())
                nsets += 1
            _cells_fill(
                row,
                bounds_p[unsafe_offset=ci],
                bounds_p[unsafe_offset=ci + 1] - 1,
                Int32(tid),
            )
        cur += 1
        if nsets > RDFA_STATE_CAP:
            return

    # Accept flags per state from the member lists.
    var n_sets = len(sets_bits)
    var flags = List[Int]()
    var st_kind = nfa.states[st].kind
    var st_at = nfa.states[st].anchor_type
    var st_is_bol = st_kind == NFAStateKind.anchor and st_at.is_bol_kind()
    var st_is_wb = st_kind == NFAStateKind.anchor and st_at.is_word_kind()
    # Pending anchors are the only members a resolution walk starts
    # from; a set without one (most, in most patterns) needs no walk.
    for si in range(n_sets):
        var bits = sets_bits.unsafe_get(si)
        var f = 0
        # A pending word anchor makes the entry's liveness depend on the
        # byte about to be consumed: resolve for both classes.
        var r_w = bits
        var r_n = bits
        var hit_w = False
        var hit_n = False
        if has_wb and _bs_any(bits & wb_bits):
            var unused_w = _StateBits(0)
            var unused_n = _StateBits(0)
            r_w = _rev_wb_resolve(
                kinds,
                anchors,
                pred_data,
                pred_off,
                pred_len,
                wb_bits,
                bits,
                True,
                Int(rightv[si]) != 0,
                st,
                hit_w,
                unused_w,
            )
            r_n = _rev_wb_resolve(
                kinds,
                anchors,
                pred_data,
                pred_off,
                pred_len,
                wb_bits,
                bits,
                False,
                Int(rightv[si]) != 0,
                st,
                hit_n,
                unused_n,
            )
        # The entry is "entered" here only if it is not itself an
        # unresolved anchor (kept in the set, not walked past).
        var st_plain = not st_is_bol and not st_is_wb
        var live_w = hit_w or (
            st_plain and (r_w[st >> 6] >> UInt64(st & 63)) & 1 != 0
        )
        var live_n = hit_n or (
            st_plain and (r_n[st >> 6] >> UInt64(st & 63)) & 1 != 0
        )
        if live_w and live_n:
            f |= Int(RDFA_NORM)
        elif live_w:
            f |= Int(RDFA_WB_LEFT_WORD)
        elif live_n:
            f |= Int(RDFA_WB_LEFT_NONWORD)
        # BOL kinds hold only where the byte before is '\n' or absent —
        # a non-word left side — so they resolve over `r_n`.
        if _bs_any(r_n & bol_bits):
            if _rev_bol_reaches_start(
                kinds, anchors, pred_data, pred_off, pred_len, st, r_n, True
            ):
                f |= Int(RDFA_BOL0)
            if _rev_bol_reaches_start(
                kinds, anchors, pred_data, pred_off, pred_len, st, r_n, False
            ):
                f |= Int(RDFA_BOLNL)
        flags.append(f)

    _minimize(rows, flags, starts, rep_lo, rep_hi, nclasses)

    var nfinal = len(rows)
    # One 256-lane vector store per row, into a table allocated without a
    # `fill=` (see `_edfa_finish`): every row is stored whole.
    var table = List[Int](unsafe_uninit_length=nfinal * 256)
    var table_p = table.unsafe_ptr().unsafe_bitcast[Int64]()
    var rows_p = Raw(rows.unsafe_ptr())
    for si in range(nfinal):
        table_p.unsafe_offset(si * 256).unsafe_store(
            rows_p[unsafe_offset=si].cast[DType.int64]()
        )
    for f in flags:
        if f & Int(RDFA_BOL0) != 0:
            result.any_bol0 = True
        if f & Int(RDFA_BOLNL) != 0:
            result.any_bolnl = True
        if f & (Int(RDFA_WB_LEFT_WORD) | Int(RDFA_WB_LEFT_NONWORD)) != 0:
            result.any_wb = True
    # Acceleration (see the module docstring; same rules as _edfa_finish).
    # States whose acceptance depends on the byte about to be consumed
    # (BOL flags, word-anchor flags) are excluded: a skip would pass
    # their per-byte checks.
    for si in range(nfinal):
        if (
            flags[si]
            & (
                Int(RDFA_BOL0)
                | Int(RDFA_BOLNL)
                | Int(RDFA_WB_LEFT_WORD)
                | Int(RDFA_WB_LEFT_NONWORD)
            )
            != 0
        ):
            continue
        result.accel.add_lanes(
            si, rows_p[unsafe_offset=si].ne(SIMD[DType.int32, 256](Int32(si)))
        )
    result.valid = True
    result.num_states = nfinal
    result.table = table^
    result.flags = flags^
    result.seed_other = starts[0]
    result.seed_at_nl = starts[1]
    result.seed_at_end = starts[2]
    result.seed_other_word = starts[3] if has_wb else starts[0]


@always_inline
def _rfind_exit2[
    origin: Origin, //, e1: UInt8, e2: UInt8
](input: Span[Byte, origin], pos: Int, floor: Int) -> Int:
    """Smallest p in [floor, pos] such that no byte of input[p:pos] is
    e1 or e2 — the backward twin of `_find_exit2`."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var p = pos
    while p - W >= floor:
        var block = ptr.unsafe_offset(p - W).unsafe_load[width=W]()
        var bits = lane_bits(block.eq(e1) | block.eq(e2))
        if bits != 0:
            return p - W + last_lane_index(bits) + 1
        p -= W
    if p > floor and len(input) >= W:
        # The tail as one chunk ending at `p` (starting at 0 when `p` is
        # less than a chunk in), the lanes outside [floor, p) masked off.
        var base = max(p - W, 0)
        var block = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var lanes = iota[DType.uint8, W]()
        var bits = lane_bits(
            (block.eq(e1) | block.eq(e2))
            & lanes.ge(UInt8(floor - base))
            & lanes.lt(UInt8(p - base))
        )
        return base + last_lane_index(bits) + 1 if bits != 0 else floor
    while p > floor:
        var b = input.unsafe_get(p - 1)
        if b == e1 or b == e2:
            return p
        p -= 1
    return floor


@always_inline
def _rdfa_accel_skip[
    origin: Origin, //, d: RDFA
](input: Span[Byte, origin], cur: Int, pos: Int, floor: Int) -> Int:
    """If `cur` is an accelerated reverse state, SIMD-scan backward to
    just after its previous exit byte (never below `floor`). Returns the
    new position (== pos when nothing was skipped)."""
    # See `_edfa_accel_skip`: exit-byte skips run inside the last chunk,
    # class skips ask for a whole one.
    comptime has_exit = len(d.accel.states) > 0
    comptime if has_exit:
        if not accel_worth_trying(len(input), pos - floor):
            return pos
    else:
        if not accel_class_worth_trying(pos - floor):
            return pos
    comptime m0 = d.accel.mask_word(0)
    comptime m1 = d.accel.mask_word(1)
    comptime if d.num_states <= 64:
        if (m0 >> UInt64(cur)) & 1 == 0:
            return pos
    else:
        var m = m0 if cur < 64 else m1
        if (m >> UInt64(cur & 63)) & 1 == 0:
            return pos
    var p = pos
    comptime for ai in range(len(d.accel.states)):
        comptime a_state = d.accel.states[ai]
        comptime a_e1 = UInt8(d.accel.exit1[ai])
        comptime a_e2 = UInt8(
            d.accel.exit2[ai] if d.accel.exit2[ai] >= 0 else d.accel.exit1[ai]
        )
        if cur == a_state:
            p = _rfind_exit2[e1=a_e1, e2=a_e2](input, p, floor)
    comptime if has_exit and len(d.accel.nib_states) > 0:
        if not accel_class_worth_trying(pos - floor):
            return p
    comptime for ai in range(len(d.accel.nib_states)):
        comptime a_state = d.accel.nib_states[ai]
        comptime a_kind = d.accel.nib_kind[ai]
        comptime a_t0 = nibble_table_from(d.accel.nib_t0, ai)
        comptime a_t1 = nibble_table_from(d.accel.nib_t1, ai)
        if cur == a_state:
            # Scalar peek at the byte about to be consumed: only
            # vectorize when it actually self-loops.
            if not _class_contains[kind=a_kind, t0=a_t0, t1=a_t1](
                input.unsafe_get(p - 1)
            ):
                p = rfind_in_class[kind=a_kind, t0=a_t0, t1=a_t1](
                    input, p - 1, floor
                )
    return p


@always_inline
def rdfa_find_start[
    origin: Origin,
    ns: Int,
    //,
    d: RDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin], end: Int, floor: Int) -> Int:
    """Leftmost (smallest) position >= `floor` from which a match ends
    exactly at `end`, or -1 if none (which the forward scan rules out).

    Positions come in decreasing order, so every accepting position
    overwrites the last; the walk stops at `floor`, at position 0, or
    when the reverse automaton dies. An accelerated state skips its run
    first and records its flags at the run's leftmost position.
    """
    comptime dt = edfa_id_dtype(d.num_states)
    var tbl = table.ptr().unsafe_bitcast[Scalar[dt]]()
    var flg = materialize[flags]()
    var input_len = len(input)
    var cur: Int
    if end >= input_len:
        cur = d.seed_at_end
    elif input.unsafe_get(end) == CHAR_NEWLINE:
        cur = d.seed_at_nl
    else:
        comptime if d.seed_other_word != d.seed_other:
            cur = d.seed_other_word if is_word_byte(
                input.unsafe_get(end)
            ) else d.seed_other
        else:
            cur = d.seed_other
    var pos = end
    var best = -1
    # With no position-0 / look-behind flag to resolve, the walk's two
    # stops — position 0 and `floor` — both just return `best`, so they
    # are ONE compare against the higher of the two. Left as two tests,
    # LLVM (as of Mojo 1.3; 1.1 kept two branches) folds them into
    # `sete; setle; or; jne` with `setle` writing the low byte of the
    # register that holds `f`: through that merge the exit branch depends
    # on the flag load, and so on the table-load chain the walk is bound
    # by. It is a cost per call, not per byte (a late-resolved exit
    # branch), and it comes and goes with code layout. Measured on the
    # 22-byte walk of the 2 KB email search row: 75 ns per search in one
    # layout and 97-101 ns in four others, against 71-72 ns in all five
    # with the single compare (and 72-74 ns with an `xor` of that register
    # inserted by hand before the `cmp`, which only breaks the dependency).
    comptime plain_stop = not (d.any_bol0 or d.any_wb or d.any_bolnl)
    while True:
        var f = flg.unsafe_get(cur)
        comptime if d.accel.any():
            pos = _rdfa_accel_skip[d=d](input, cur, pos, floor)
        if (f & RDFA_NORM) != 0:
            best = pos
        comptime if plain_stop:
            if pos <= max(floor, 0):
                return best
        else:
            if pos == 0:
                comptime if d.any_bol0:
                    if (f & RDFA_BOL0) != 0:
                        best = 0
                comptime if d.any_wb:
                    if (f & RDFA_WB_LEFT_NONWORD) != 0:
                        best = 0  # out of input is non-word
                return best
        var b = input.unsafe_get(pos - 1)
        comptime if d.any_bolnl:
            if (f & RDFA_BOLNL) != 0 and b == CHAR_NEWLINE:
                best = pos
        comptime if d.any_wb:
            if (f & (RDFA_WB_LEFT_WORD | RDFA_WB_LEFT_NONWORD)) != 0:
                if ((f & RDFA_WB_LEFT_WORD) != 0) == is_word_byte(b):
                    best = pos
        comptime if not plain_stop:
            if pos <= floor:
                return best
        var nxt = Int(tbl[unsafe_offset=cur * 256 + Int(b)])
        if nxt < 0:
            return best
        cur = nxt
        pos -= 1


@always_inline
def rdfa_find_start_lim[
    origin: Origin,
    ns: Int,
    //,
    d: RDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin], end: Int, floor: Int) -> Int:
    """`rdfa_find_start`, except that reaching `floor` (> 0) with the walk
    still alive answers -2: a start further left cannot be ruled out. The
    reverse-inner prefilter floors each walk at the previous literal
    occurrence and falls back to the plain scan on -2, which is what
    keeps its total work linear."""
    assert 0 < floor <= end, "the floor is behind an earlier occurrence"
    comptime dt = edfa_id_dtype(d.num_states)
    var tbl = table.ptr().unsafe_bitcast[Scalar[dt]]()
    var flg = materialize[flags]()
    var input_len = len(input)
    var cur: Int
    if end >= input_len:
        cur = d.seed_at_end
    elif input.unsafe_get(end) == CHAR_NEWLINE:
        cur = d.seed_at_nl
    else:
        comptime if d.seed_other_word != d.seed_other:
            cur = d.seed_other_word if is_word_byte(
                input.unsafe_get(end)
            ) else d.seed_other
        else:
            cur = d.seed_other
    var pos = end
    var best = -1
    while True:
        var f = flg.unsafe_get(cur)
        comptime if d.accel.any():
            pos = _rdfa_accel_skip[d=d](input, cur, pos, floor)
        if (f & RDFA_NORM) != 0:
            best = pos
        # `pos` stops at the floor, so there is a byte before it.
        var b = input.unsafe_get(pos - 1)
        comptime if d.any_bolnl:
            if (f & RDFA_BOLNL) != 0 and b == CHAR_NEWLINE:
                best = pos
        comptime if d.any_wb:
            if (f & (RDFA_WB_LEFT_WORD | RDFA_WB_LEFT_NONWORD)) != 0:
                if ((f & RDFA_WB_LEFT_WORD) != 0) == is_word_byte(b):
                    best = pos
        var nxt = Int(tbl[unsafe_offset=cur * 256 + Int(b)])
        if pos <= floor:
            return best if nxt < 0 else -2
        if nxt < 0:
            return best
        cur = nxt
        pos -= 1
