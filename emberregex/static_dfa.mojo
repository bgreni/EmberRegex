"""Eager DFA: NFA determinization at compile time.

Subset construction runs inside Regex's comptime field initializers,
producing a flat transition table (num_states x 256) plus per-state flag
bytes that materialize as constant data. The runtime engine is then a pure
table walk: no lazy state construction, no hashing, no fallible paths, and
no mutable engine state.

Patterns whose subset construction exceeds EDFA_STATE_CAP states are
detected at compile time and fall back to the runtime lazy DFA (lazy_lf.mojo),
which keeps its own 4096-state cap and Pike VM fallback.
"""

from std.bit import count_trailing_zeros, pop_count
from std.memory import pack_bits
from std.builtin.globals import global_constant
from std.collections import Array
from std.math import iota
from std.sys import simd_width_of

from .raw import Raw, ordinal, ramp, span_cut
from .ast import AnchorKind
from .constants import CHAR_NEWLINE, is_word_byte
from .nfa import NFA, NFAStateKind
from .optimize import PROBE_RANKS
from .static_bytes import filled_string, int_arr, static_bytes
from .charset import BITMAP_WIDTH
from .simd_scan import first_lane_index, lane_bits, simd_find_byte
from .simd_kernels import (
    AccelKind,
    AccelSet,
    _NibbleTable,
    _class_hit,
    _ShuffleIndex,
    _class_contains,
    _sheng_step,
    bits_of,
    build_class_masks,
    find_in_class,
    rfind_in_class,
    nibble_table_from,
)

# Per-state flag bits (see EagerDFA.flags)
comptime EDFA_MATCH: UInt8 = 1
comptime EDFA_EOL_AT_END: UInt8 = 2
comptime EDFA_EOL_AT_NEWLINE: UInt8 = 4
# Build-time only: a producer's veto on accelerating a state (the
# leftmost-first determinizer sets it on states whose self-loops exist
# only because the unanchored restart re-created a thread the byte had
# just killed — a SIMD scan there never skips anything). Honoured and
# then stripped by _edfa_finish, so materialized flag bytes never carry
# it and _minimize keeps such states apart from accelerable ones.
comptime EDFA_NO_ACCEL: UInt8 = 8
# Word-boundary-conditional match flags: a pending `\b` / `\B` whose
# continuation reaches MATCH makes the state a match end iff the NEXT
# byte has the right word class. Resolved by the walkers before consuming
# the byte, exactly like EDFA_EOL_AT_NEWLINE; at end of input the next
# "byte" counts as non-word, so EDFA_MATCH_IF_NONWORD also carries
# EDFA_EOL_AT_END. A state matching under both classes is a plain
# EDFA_MATCH state instead (so it joins the match-state permutation).
comptime EDFA_MATCH_IF_WORD: UInt8 = 16
comptime EDFA_MATCH_IF_NONWORD: UInt8 = 32

# Determinization cap. Chosen well below the lazy DFA's runtime cap: the
# comptime interpreter pays for every state x 256 byte columns, and any
# pattern needing more states than this is better served by the lazy DFA
# discovering only the states the input actually reaches.
comptime EDFA_STATE_CAP = 128
comptime EDFA_WORK_BUDGET = 32768
"""Comptime budget for one classic determinization ATTEMPT, in member-class
visits (one NFA member of one DFA state stepping one byte class). The
state cap alone does not bound the attempt: a counted ladder like
`a{1,2000}b` fills each of its first 128 DFA states with ~2000 members, so
reaching the cap took ~70 s. Calibration (2026-09-02): every DFA that FITS
the cap in a spread of shapes used <= 408 visits (`(?u)\\p{Greek}+`, 23
states); the ladders that blow the cap used 33k-63k, at ~7k visits/s. A
pattern past the budget stays on the lazy DFA, exactly like one past the
state cap.
"""

# Largest exit set a region acceleration (EagerDFA.region_states) is
# built for: the scan restarts after every candidate, so it only pays
# when exit bytes are sparse in ordinary text.
comptime _REGION_MAX_EXITS = 4

# NFA-size capacity of the bitset determinizer: 64 lanes x 64 bits. An NFA
# past this cannot fit a subset bitset; in practice such NFAs overflow
# EDFA_STATE_CAP anyway, so the pattern falls to the lazy DFA unchanged.
comptime EDFA_NFA_CAP = 4096


# --- Runtime transition-table element type ---------------------------------
#
# The comptime table stays `List[Int]` with -1 for dead cells; only the
# materialized copy narrows, to the smallest SIGNED type that holds every
# state id. Two things are hot in the walk: how much of the table stays in
# cache (EDFA_STATE_CAP * 256 cells is 32KB as Int32, 8KB as Int8) and the
# per-byte instruction count.
#
# Signed, keeping -1, is what makes both affordable. The walk's dead test
# is `next < 0` — one test-and-branch on the value just loaded. Retiring
# -1 for a positive sentinel (an unsigned type, premultiplied or not)
# costs a compare against a constant in that same loop, and measured
# +14% to +32% on a 128-state walk — more than narrowing wins back. See
# the task A2 report for the five-way comparison.
comptime EDFA_DEAD = -1


def edfa_id_dtype(num_states: Int) -> DType:
    """Comptime: narrowest signed element type holding every state id.

    Signed because the dead marker is -1; Int8 covers ids 0..127, which
    is every id an EDFA_STATE_CAP-state DFA has.
    """
    if num_states <= 128:
        return DType.int8
    elif num_states <= 32768:
        return DType.int16
    return DType.int32


# Smallest materialized table, in bytes. A comptime constant aggregate
# below this size lowers to a per-call STACK COPY inside every walker that
# `materialize`s it (the compiler expands the initializer into stores);
# at this size and above it lowers to one shared global and the walk
# indexes the constant directly. Measured 2026-08-23 on a 3-state reverse
# table (768 B): 13.5 ns per 5-byte walk against 2.5 ns once padded to
# 1024 B — the fixed cost that made `<.*?>` findall 2.4x slower than the
# backtracker. Tables are padded with dead rows up to this size
# (`edfa_table_len`); the padding is never indexed.
comptime EDFA_TABLE_MIN_BYTES = 1024


def edfa_table_len(num_states: Int) -> Int:
    """Comptime: element count of the materialized transition table for
    `num_states` rows of `edfa_id_dtype(num_states)` ids — the rows
    themselves, padded with dead rows up to EDFA_TABLE_MIN_BYTES (see
    there). 0 for an empty (disabled) DFA."""
    var n = num_states * 256
    if n == 0:
        return 0
    var dt = edfa_id_dtype(num_states)
    var elem_bytes = 1
    if dt == DType.int16:
        elem_bytes = 2
    elif dt == DType.int32:
        elem_bytes = 4
    var min_n = EDFA_TABLE_MIN_BYTES // elem_bytes
    return n if n > min_n else min_n


enum WbMode:
    """How a closure treats a WORD_BOUNDARY / NOT_WORD_BOUNDARY state."""

    case drop
    """Dropped, as `_epsilon_closure` does (the set lanes)."""
    case pending
    """Kept as a pending member (single-pattern lanes)."""
    case resolve
    """Resolved against (prev_word, next_word)."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


def _is_word_byte(b: Int) -> Bool:
    """Comptime: ASCII word byte `[A-Za-z0-9_]` — `constants.is_word_byte`
    over an `Int` byte value (bytes >= 0x80 are non-word, UTF-8 mode
    included)."""
    return b >= 0 and b < 256 and is_word_byte(Byte(b))


def _wb_holds(
    anchor_kind: AnchorKind, prev_word: Bool, next_word: Bool
) -> Bool:
    """Comptime: does a word-boundary anchor of `anchor_kind` hold between
    a byte of class `prev_word` and one of class `next_word`? Out of
    input on either side counts as non-word (backtrack.mojo semantics)."""
    var at = 2 * Int(prev_word) + Int(next_word)
    return (anchor_kind.word_table() >> at) & 1 != 0


def _nfa_has_word_anchor(nfa: NFA) -> Bool:
    """Comptime: any WORD_BOUNDARY / NOT_WORD_BOUNDARY state? Read off
    the states rather than `nfa.has_word_boundary` so every determinizer
    agrees with what it is actually given."""
    var sp = Raw(nfa.states.unsafe_ptr())
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        if st.kind != NFAStateKind.anchor:
            continue
        if st.anchor_type.is_word_kind():
            return True
    return False


# NFA state sets as SIMD bitsets. The comptime interpreter models SIMD
# natively (whole-vector ops and lane accesses cost about as much as scalar
# arithmetic, ~1us), while every List element access costs ~40us and every
# call passing the NFA aggregate ~0.7ms — measured 2026-08. The determinizer
# below is shaped around that: bitsets and SIMD lanes in the hot loops, List
# reads only where unavoidable, no NFA-passing calls per (state, byte).
comptime _StateBits = SIMD[DType.uint64, 64]


@always_inline
def _bs_set(mut b: _StateBits, i: Int):
    b[i >> 6] = b[i >> 6] | (UInt64(1) << UInt64(i & 63))


@always_inline
def _bs_any(b: _StateBits) -> Bool:
    return b.reduce_or() != 0


@always_inline
def _bs_eq(a: _StateBits, b: _StateBits) -> Bool:
    return (a ^ b).reduce_or() == 0


comptime _BS_SALT_K: UInt64 = 0x9E3779B97F4A7C15


@always_inline
def _bs_hash_w(b: _StateBits, nw: Int) -> UInt64:
    """Hash of a state set whose words past the first `nw` are zero (`nw =
    _bs_words(n)` for states of an `n`-state NFA): each word times a
    distinct odd multiplier per lane, so identical words in different
    lanes hash differently, summed.

    A scalar loop over the words that can be set, not `(b *
    salts).reduce_add()` over all 64 lanes: that `reduce_add` alone costs
    the comptime interpreter ~210 us, a word here ~6 us, and most NFAs
    fit one or two words. The value is the vector form's."""
    var h = UInt64(0)
    for l in range(nw):
        h += b[l] * (UInt64(2 * l + 1) * _BS_SALT_K)
    return h


@always_inline
def _bs_words(n: Int) -> Int:
    """Words of a `_StateBits` an `n`-state NFA can set: the per-member
    loops walk these instead of all 64 lanes."""
    return (n + 63) >> 6


# Open-addressing index over a determinizer's interned states, in lanes:
# slot -> state id + 1 (0 = empty). The lookup it replaces compared the
# new set's hash against every interned state's, ~8 us each in the comptime
# interpreter — per (state, class), so quadratic in the DFA. `_HT_CAP` is
# at least twice any state cap that uses it (EDFA_STATE_CAP + 2, 256 lanes
# of hash vector), so probe runs stay short.
comptime _HT_CAP = 512
comptime _HTab = SIMD[DType.int16, _HT_CAP]


@always_inline
def _ht_slot(h: UInt64) -> Int:
    """First probe slot for hash `h` (its top bits: the hashes here are
    sums of multiplicative terms, whose low bits are the weak ones)."""
    return Int(h >> 55)


@always_inline
def _cells_fill[
    origin: MutOrigin, //
](cells: Pointer[Int32, origin], lo: Int, hi: Int, v: Int32):
    """`cells[lo..hi] = v`, for a byte class's span of a transition row
    that lives in a List's memory (`_row_cells`).

    Shaped by what the comptime interpreter charges: a pointer store is
    ~2 us whether it writes one cell or a 64-lane splat, a lane write
    into a 256-lane row ~12 us and a compare-and-select on one ~55. So a
    row is written in place, wide spans by splat stores and the rest cell
    by cell — a few us per class, where the per-byte lane writes this
    replaces were 3 ms for a row with every byte live."""
    var b = lo
    if hi - lo >= 15:
        var v64 = SIMD[DType.int32, 64](v)
        while b + 63 <= hi:
            cells.unsafe_offset(b).unsafe_store(v64)
            b += 64
        var v16 = SIMD[DType.int32, 16](v)
        while b + 15 <= hi:
            cells.unsafe_offset(b).unsafe_store(v16)
            b += 16
    while b <= hi:
        cells[unsafe_offset=b] = v
        b += 1


@always_inline
def _row_cells[
    origin: MutOrigin, //
](rows: Pointer[SIMD[DType.int32, 256], origin]) -> Pointer[Int32, origin]:
    """The transition cells of a `List[SIMD[int32, 256]]` of rows, row
    `s` at `s * 256`: a cell read or write is a ~0.5 us pointer access in
    the comptime interpreter, where reading a row out of the List copies
    1 KB (~30 us) and a lane write into it costs ~12."""
    return rows.unsafe_bitcast[Int32]()


def _flat_closure(
    kinds: List[NFAStateKind],
    out1s: List[Int],
    out2s: List[Int],
    anchors: List[AnchorKind],
    seed: Int,
    at_start: Bool,
    after_newline: Bool,
    wb_mode: WbMode = WbMode.drop,
    prev_word: Bool = False,
    next_word: Bool = False,
) -> _StateBits:
    """Epsilon closure of one seed state as a bitset, over flat NFA views.

    Mirrors `_epsilon_closure` exactly: SPLIT/SAVE expand, BOL kinds
    resolve against the position context, EOL kinds are KEPT in the set
    for runtime resolution, everything else (consuming, MATCH, and the
    non-DFA state kinds) is kept as-is.

    Word-boundary anchors follow `wb_mode`: dropped by default (the set
    lanes, which never determinize one — and whose List-based parity
    references drop them); kept as PENDING members for the single-pattern
    lanes (they need the byte on both sides, and a closure only ever
    knows the one behind it); or, for the continuation of a pending
    anchor expanded once both classes are known, resolved against
    `prev_word` / `next_word` and walked past or dropped.
    """
    var bits = _StateBits(0)
    var visited = _StateBits(0)
    var n = len(kinds)
    # The flat views through raw pointers, and the DFS stack as a List
    # used as a buffer (`sp[0..top)` live, grown two slots at a time — a
    # state pushes at most two): in the comptime interpreter a pointer
    # access is ~0.5 us where `unsafe_get` is ~26, a List pop ~46, an
    # append ~16 and a one-element list literal ~110.
    var kinds_p = Raw(kinds.unsafe_ptr())
    var out1_p = Raw(out1s.unsafe_ptr())
    var out2_p = Raw(out2s.unsafe_ptr())
    var anchors_p = Raw(anchors.unsafe_ptr())
    var stack = List[Int](fill=seed, length=4)
    var sp = Raw(stack.unsafe_ptr())
    var top = 1
    var cap = 4
    while top > 0:
        top -= 1
        var s = sp[unsafe_offset=top]
        if s < 0 or s >= n:
            continue
        if (visited[s >> 6] >> UInt64(s & 63)) & 1 != 0:
            continue
        _bs_set(visited, s)
        if top + 2 > cap:
            stack.append(0)
            stack.append(0)
            sp = Raw(stack.unsafe_ptr())
            cap += 2
        var kind = kinds_p[unsafe_offset=s]
        match kind:
            case .split:
                sp[unsafe_offset=top] = out1_p[unsafe_offset=s]
                sp[unsafe_offset=top + 1] = out2_p[unsafe_offset=s]
                top += 2
            case .save:
                sp[unsafe_offset=top] = out1_p[unsafe_offset=s]
                top += 1
            case .anchor:
                var at = anchors_p[unsafe_offset=s]
                match at:
                    case .bol:
                        if at_start:
                            sp[unsafe_offset=top] = out1_p[unsafe_offset=s]
                            top += 1
                    case .bol_multiline:
                        if at_start or after_newline:
                            sp[unsafe_offset=top] = out1_p[unsafe_offset=s]
                            top += 1
                    case .eol | .eol_multiline:
                        _bs_set(bits, s)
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
                                _bs_set(bits, s)
                            case .resolve:
                                if _wb_holds(at, prev_word, next_word):
                                    sp[unsafe_offset=top] = out1_p[
                                        unsafe_offset=s
                                    ]
                                    top += 1
                            case .drop:
                                pass
                    case (
                        .bol_crlf
                        | .eol_crlf
                        | .word_boundary_u
                        | .not_word_boundary_u
                        | .word_start_u
                        | .word_end_u
                        | .word_start_half_u
                        | .word_end_half_u
                        | .none
                    ):
                        # Not an anchor kind, or one that `can_use_dfa`
                        # keeps off the tables: contributes nothing.
                        pass
            case _:
                # CHAR, CHARSET, ANY, MATCH, and non-DFA kinds
                _bs_set(bits, s)
    return bits


def _closure_pool(
    kinds: List[NFAStateKind],
    out1s: List[Int],
    out2s: List[Int],
    anchors: List[AnchorKind],
    after_newline: Bool,
) -> List[_StateBits]:
    """Comptime: `_flat_closure(s, at_start=False, after_newline,
    WbMode.pending)` for EVERY state s, as one pool.

    The determinizer's main loop needs exactly these closures (its two
    memo variants differ only in `after_newline`), and used to compute
    each with a fresh per-target DFS. On a counted-repetition ladder
    (`a{1,2000}b`) every one of the ~2000 targets reaches the whole
    remaining ladder, so the lazily-built memo cost O(n^2) List ops —
    measured MINUTES of comptime for one such pattern. This pool is one
    iterative Tarjan pass over the epsilon edges instead: closures
    compose (closure of a state is the union of its epsilon-children's
    closures), SCCs share one closure, and cross-SCC children are final
    before their parents pop, so the whole pool is O(states + edges).

    Per-state semantics mirror `_flat_closure` exactly:
    - SPLIT expands out1+out2, SAVE expands out1 — no self bit;
    - BOL is dead here (at_start is always False in the main loop);
      BOL_MULTILINE expands out1 only when `after_newline`;
    - EOL kinds and word anchors stay as pending SELF members;
    - everything else (consuming, MATCH, non-DFA kinds) is a self bit.
    """
    var n = len(kinds)
    var clo = List[_StateBits](fill=_StateBits(0), length=n)
    # Epsilon-expanding states: children per the rules above. -2 marks
    # "no child in this slot" (a dead anchor arm or single-child kind).
    var ch1 = List[Int](fill=-2, length=n)
    var ch2 = List[Int](fill=-2, length=n)
    var expands = List[Bool](fill=False, length=n)
    for s in range(n):
        var kind = kinds.unsafe_get(s)
        match kind:
            case .split:
                expands[s] = True
                ch1[s] = out1s.unsafe_get(s)
                ch2[s] = out2s.unsafe_get(s)
            case .save:
                expands[s] = True
                ch1[s] = out1s.unsafe_get(s)
            case .anchor:
                match anchors.unsafe_get(s):
                    case .bol:
                        expands[s] = True  # dead: no children, empty closure
                    case .bol_multiline:
                        expands[s] = True
                        if after_newline:
                            ch1[s] = out1s.unsafe_get(s)
                    case (
                        .eol
                        | .eol_multiline
                        | .word_boundary
                        | .not_word_boundary
                        | .word_start
                        | .word_end
                        | .word_start_half
                        | .word_end_half
                    ):
                        # EOL kinds and word anchors: pending self members.
                        _bs_set(clo[s], s)
                    case (
                        .bol_crlf
                        | .eol_crlf
                        | .word_boundary_u
                        | .not_word_boundary_u
                        | .word_start_u
                        | .word_end_u
                        | .word_start_half_u
                        | .word_end_half_u
                        | .none
                    ):
                        # An ANCHOR state without a kind contributes NOTHING,
                        # exactly as `_flat_closure`'s `.none` arm does. The
                        # NFA builder never emits one, so this is unreachable
                        # today — it is written out so the pool cannot
                        # silently diverge from the reference.
                        expands[s] = True  # no children => empty closure
            case _:
                _bs_set(clo[s], s)

    # Iterative Tarjan over the expanding states. A non-expanding child
    # contributes its self bit directly; a child in an already-closed
    # SCC contributes its final closure; a same-SCC child contributes
    # nothing (the close step unions all members). On close, members
    # share the union of what they accumulated.
    var idx = List[Int](fill=-1, length=n)
    var low = List[Int](fill=0, length=n)
    var on = List[Bool](fill=False, length=n)
    var sstack = List[Int]()
    var fs = List[Int]()  # DFS frame: state
    var fc = List[Int]()  # DFS frame: next child cursor (0, 1, 2=done)
    var counter = 0
    for root in range(n):
        if not expands.unsafe_get(root) or idx[root] >= 0:
            continue
        idx[root] = counter
        low[root] = counter
        counter += 1
        sstack.append(root)
        on[root] = True
        fs.append(root)
        fc.append(0)
        while len(fs) > 0:
            var v = fs[len(fs) - 1]
            var c = fc[len(fs) - 1]
            if c < 2:
                fc[len(fs) - 1] = c + 1
                var u = ch1.unsafe_get(v) if c == 0 else ch2.unsafe_get(v)
                if u < 0 or u >= n:
                    continue
                if not expands.unsafe_get(u):
                    _bs_set(clo[v], u)
                    continue
                if idx[u] < 0:
                    idx[u] = counter
                    low[u] = counter
                    counter += 1
                    sstack.append(u)
                    on[u] = True
                    fs.append(u)
                    fc.append(0)
                elif on.unsafe_get(u):
                    if idx[u] < low[v]:
                        low[v] = idx[u]
                else:
                    clo[v] = clo[v] | clo.unsafe_get(u)
                continue
            # Children done: close the SCC if v is its root, then fold
            # into the parent frame.
            _ = fs.pop()
            _ = fc.pop()
            if low[v] == idx[v]:
                var acc = clo.unsafe_get(v)
                var members = List[Int]()
                while True:
                    var w = sstack.pop()
                    on[w] = False
                    members.append(w)
                    if w == v:
                        break
                    acc = acc | clo.unsafe_get(w)
                for m in members:
                    clo[m] = acc
            if len(fs) > 0:
                var p = fs[len(fs) - 1]
                if low[v] < low[p]:
                    low[p] = low[v]
                if not on.unsafe_get(v):
                    clo[p] = clo[p] | clo.unsafe_get(v)
    return clo^


def _word_anchor_bits(
    kinds: List[NFAStateKind], anchors: List[AnchorKind]
) -> _StateBits:
    """Comptime: bitset of the WORD_BOUNDARY / NOT_WORD_BOUNDARY states."""
    var bits = _StateBits(0)
    var kinds_p = Raw(kinds.unsafe_ptr())
    var anchors_p = Raw(anchors.unsafe_ptr())
    for s in range(len(kinds)):
        if kinds_p[unsafe_offset=s] != NFAStateKind.anchor:
            continue
        if anchors_p[unsafe_offset=s].is_word_kind():
            _bs_set(bits, s)
    return bits


def _wb_resolve(
    kinds: List[NFAStateKind],
    out1s: List[Int],
    out2s: List[Int],
    anchors: List[AnchorKind],
    wb_bits: _StateBits,
    bits: _StateBits,
    prev_word: Bool,
    next_word: Bool,
) -> _StateBits:
    """Comptime: `bits` with every pending word anchor that holds between
    `prev_word` and `next_word` expanded into its continuation closure
    (nested word anchors resolved the same way, EOL kinds kept pending).
    Anchors that do not hold stay in the set as inert members."""
    var out = bits
    var pend = bits & wb_bits
    for l in range(64):
        var w = pend[l]
        while w != 0:
            var a = 64 * l + Int(count_trailing_zeros(w))
            w &= w - 1
            if not _wb_holds(anchors.unsafe_get(a), prev_word, next_word):
                continue
            out = out | _flat_closure(
                kinds,
                out1s,
                out2s,
                anchors,
                out1s.unsafe_get(a),
                False,
                False,
                WbMode.resolve,
                prev_word,
                next_word,
            )
    return out


def _wb_anchor_flags(
    kinds: List[NFAStateKind],
    out1s: List[Int],
    out2s: List[Int],
    anchors: List[AnchorKind],
    a: Int,
    prev_word: Bool,
    match_bits: _StateBits,
    eol_end_ok: _StateBits,
    eol_nl_ok: _StateBits,
) -> Int:
    """Comptime: flag bits a pending word anchor `a` contributes to a
    state whose look-behind class is `prev_word`: EDFA_MATCH_IF_WORD /
    _NONWORD when its continuation reaches MATCH under that next-byte
    class, and the EOL flags of the continuation under a non-word next
    byte ('\\n' and end of input are non-word). Combine with
    `_wb_normalize`."""
    var fl = 0
    var at = anchors.unsafe_get(a)
    for nwi in range(2):
        var nw = nwi == 0
        if not _wb_holds(at, prev_word, nw):
            continue
        var r = _flat_closure(
            kinds,
            out1s,
            out2s,
            anchors,
            out1s.unsafe_get(a),
            False,
            False,
            WbMode.resolve,
            prev_word,
            nw,
        )
        if _bs_any(r & match_bits):
            fl |= Int(EDFA_MATCH_IF_WORD) if nw else Int(EDFA_MATCH_IF_NONWORD)
        if not nw:
            if _bs_any(r & eol_end_ok):
                fl |= Int(EDFA_EOL_AT_END)
            if _bs_any(r & eol_nl_ok):
                fl |= Int(EDFA_EOL_AT_NEWLINE)
    return fl


def _wb_normalize(fl: Int) -> Int:
    """Comptime: an unconditional match swallows the conditional flags,
    both conditional flags together ARE an unconditional match, and a
    non-word-conditional match accepts at end of input."""
    var both = Int(EDFA_MATCH_IF_WORD) | Int(EDFA_MATCH_IF_NONWORD)
    if fl & Int(EDFA_MATCH) != 0:
        return fl & ~both
    if fl & both == both:
        return (fl | Int(EDFA_MATCH)) & ~both
    if fl & Int(EDFA_MATCH_IF_NONWORD) != 0:
        return fl | Int(EDFA_EOL_AT_END)
    return fl


struct EagerDFA(Copyable, Movable):
    """Comptime-computed DFA: flat transition table + per-state flags.

    Only ever exists as a comptime value; the runtime engine reads the
    materialized forms (the table as a string literal, the flags as an
    Array — `Regex._EDFA_TABLE` / `_EDFA_FLAGS`).
    """

    var valid: Bool
    var num_states: Int
    # States are permuted so match states occupy ids [0, num_match_states):
    # the per-byte "is this a match state" test is an integer compare
    # instead of a flags load. States with a word-conditional match flag
    # follow them, in [num_match_states, num_match_states + num_cond_states),
    # so the per-byte word-anchor check loads a flag byte only there.
    var num_match_states: Int
    var num_cond_states: Int
    var table: List[Int]  # num_states * 256 entries; -1 = dead
    var flags: List[Int]  # num_states entries; EDFA_* bitmask
    var start_at_0: Int  # initial state at position 0
    var start_after_nl: Int  # initial state just after '\n'
    var start_other: Int  # initial state mid-line, after a non-word byte
    # Mid-line after a WORD byte. Equal to start_other unless the pattern
    # has a word anchor whose truth at the start position depends on it.
    var start_other_word: Int
    var any_eol_nl: Bool  # some state carries EDFA_EOL_AT_NEWLINE
    var any_eol_end: Bool  # some state carries EDFA_EOL_AT_END
    var any_wb: Bool  # some state carries EDFA_MATCH_IF_WORD / _NONWORD
    # Accelerated states (see AccelSet).
    var accel: AccelSet
    # Region acceleration: a small set of flag-free states whose rows
    # agree on every byte outside an exit set and land inside the set —
    # the look-behind-split restart states of a word-anchor pattern
    # (`\b(?:foo|bar)\b` restarts in one state after a word byte and
    # another after a non-word byte, and neither self-loops on prose).
    # The walkers SIMD-scan to the next exit byte as for a single state
    # and land in the member the last skipped byte selects.
    var region_states: List[Int]
    var region_exits: AccelSet  # the region's exit set, as one entry
    var region_land: List[Int]  # 256 entries: member landed in per byte

    def __init__(out self):
        """Invalid placeholder with one dead state (keeps arrays non-empty
        so downstream Array sizes are never zero)."""
        self.valid = False
        self.num_states = 1
        self.num_match_states = 0
        self.num_cond_states = 0
        # The placeholder row as one vector store: `fill=` costs the
        # comptime interpreter ~5 us per element, and every `Regex` builds
        # several of these whether or not it has a DFA.
        self.table = List[Int](unsafe_uninit_length=256)
        self.table.unsafe_ptr().unsafe_bitcast[Int64]().unsafe_store(
            SIMD[DType.int64, 256](-1)
        )
        self.flags = List[Int](fill=0, length=1)
        self.start_at_0 = 0
        self.start_after_nl = 0
        self.start_other = 0
        self.start_other_word = 0
        self.any_eol_nl = False
        self.any_eol_end = False
        self.any_wb = False
        self.accel = AccelSet()
        self.region_states = List[Int]()
        self.region_exits = AccelSet()
        self.region_land = List[Int]()


def _anchor_cont_hits[
    seed_mask: Int, hit_anchor_mask: Int, hit_consuming: Bool
](nfa: NFA) -> Bool:
    """Comptime: does the epsilon continuation (`out1`) of some anchor whose
    kind is in `seed_mask` reach an anchor whose kind is in
    `hit_anchor_mask`, or, with `hit_consuming`, a consuming state (CHAR,
    CHARSET, ANY, BACKREF)? Masks are `1 << AnchorKind.code()`. The walk follows
    SPLIT, SAVE and every other anchor (conservatively assuming it holds);
    anything else ends it."""
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    # One list of visited states for all of them: what an earlier walk has
    # been through leads to no hit. A state goes on the stack once per edge.
    var seen_l = List[Bool]()
    var stack_l = List[Int]()
    for i in range(num_states):
        ref at = sp[unsafe_offset=i]
        match at.kind:
            case .anchor:
                pass
            case _:
                continue
        if (seed_mask >> at.anchor_type.code()) & 1 == 0:
            continue
        if len(seen_l) == 0:
            seen_l = List[Bool](fill=False, length=num_states + 1)
            stack_l = List[Int](unsafe_uninit_length=2 * num_states + 2)
        var seen = Raw(seen_l.unsafe_ptr())
        var stack = Raw(stack_l.unsafe_ptr())
        stack[unsafe_offset=0] = at.out1
        var top = 1
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0 or s >= num_states or seen[unsafe_offset=s]:
                continue
            seen[unsafe_offset=s] = True
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .split:
                    stack[unsafe_offset=top] = st.out1
                    stack[unsafe_offset=top + 1] = st.out2
                    top += 2
                case .save:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case .anchor:
                    if (hit_anchor_mask >> st.anchor_type.code()) & 1 != 0:
                        return True
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case .char | .charset | .any | .backref if hit_consuming:
                    return True
                case _:
                    pass
    return False


comptime _EOL_KINDS = (1 << AnchorKind.eol.code()) | (
    1 << AnchorKind.eol_multiline.code()
)

comptime _wb_cont_reaches_bol = _anchor_cont_hits[
    (1 << AnchorKind.word_boundary.code())
    | (1 << AnchorKind.not_word_boundary.code())
    | (1 << AnchorKind.word_start.code())
    | (1 << AnchorKind.word_end.code())
    | (1 << AnchorKind.word_start_half.code())
    | (1 << AnchorKind.word_end_half.code()),
    (1 << AnchorKind.bol.code()) | (1 << AnchorKind.bol_multiline.code()),
    False,
]
"""Does some word anchor's continuation reach a BOL kind (`\\b^`,
`(?m)\\b^x`)? The DFA lanes expand a word anchor's continuation when the
anchor resolves, without the position context a BOL kind needs, so such
patterns stay off them."""

comptime _eol_ml_continuation_consumes = _anchor_cont_hits[
    1 << AnchorKind.eol_multiline.code(), 0, True
]
"""Does any EOL_MULTILINE anchor's continuation consume? The DFA lanes keep
EOL anchors unresolved in state sets and resolve them via per-state flags,
so a continuation that must consume more input (`(?m)a$\\nb`) is
unreachable there and the DFA would silently under-report. Strict EOL
needs no such guard: it holds only at end of input, where a consuming
continuation is provably dead."""

comptime _eol_continuation_crosses_anchor = _anchor_cont_hits[
    _EOL_KINDS, ~_EOL_KINDS, False
]
"""Does any EOL anchor's continuation reach an anchor whose truth is NOT
implied by the EOL before it? The flag bytes carry one bit of context ("at
a '\\n'" / "at the end"): a nested EOL is fine (`_reaches_match` follows
it, which is what makes `ab$$` work), but a BOL kind or word boundary
depends on the PRECEDING byte, so such patterns stay off these lanes
rather than guess. (Consuming continuations are
`_eol_ml_continuation_consumes`'s.)"""


# Folded into a state's hash when its look-behind class is "word".
comptime _WB_PREV_SALT: UInt64 = 0x94D049BB133111EB


@always_inline
def _classic_flags(
    r_w: _StateBits,
    r_n: _StateBits,
    match_bits: _StateBits,
    eol_end_ok: _StateBits,
    eol_nl_ok: _StateBits,
) -> Int:
    """Comptime: flag byte of a classic DFA state from its two resolved
    sets (`r_w`: next byte is a word byte, `r_n`: non-word or end of
    input; both equal the set itself when no word anchor is pending).

    MATCH in both → EDFA_MATCH; in one → the conditional flag, and the
    non-word one also accepts at end of input. EOL flags come from `r_n`:
    '\\n' and end of input are both non-word."""
    var mw = _bs_any(r_w & match_bits)
    var mn = _bs_any(r_n & match_bits)
    var fl = 0
    if mw and mn:
        fl |= Int(EDFA_MATCH)
    elif mw:
        fl |= Int(EDFA_MATCH_IF_WORD)
    elif mn:
        fl |= Int(EDFA_MATCH_IF_NONWORD) | Int(EDFA_EOL_AT_END)
    if _bs_any(r_n & eol_end_ok):
        fl |= Int(EDFA_EOL_AT_END)
    if _bs_any(r_n & eol_nl_ok):
        fl |= Int(EDFA_EOL_AT_NEWLINE)
    return fl


comptime _IOTA256_I64 = ramp[DType.int64, 256]()


@always_inline
def _mark_byte[o: MutOrigin, //](mark: Raw[UInt64, o], b: Int):
    """Set bit `b` (0..256) of the five mask words at `mark`."""
    mark[unsafe_offset=b >> 6] = mark[unsafe_offset=b >> 6] | (
        UInt64(1) << UInt64(b & 63)
    )


def _byte_classes(nfa: NFA, mut class_of: List[Int]) -> List[Int]:
    """Partition bytes into classes the determinizer can treat as one column.

    Interval-boundary partition: a byte starts a new class wherever some
    consuming state's accept-set boundary lands (a range endpoint, a CHAR
    value, or the newline byte — newline changes the epsilon closure
    context, so it is always cut out on its own). Classes are therefore
    byte INTERVALS, and every class lies entirely inside or outside each
    state's accept set. A set and its complement share boundaries, so
    negated charsets need no special casing.

    This is a REFINEMENT of the exact partition (two equal-behaved but
    non-adjacent intervals stay separate classes), which is all any caller
    needs: bytes within one class provably behave identically. The exact
    partition (256 x #classes x #consuming signature compares) took tens
    of seconds in the comptime interpreter for the big Unicode classes —
    `\\p{L}` is ~1250 consuming states — where this is O(states + 256).

    Fills `class_of` (256 entries, which may come uninitialized) and
    returns one representative byte per class (the first byte of each
    interval).
    """
    # Class boundaries as four mask words (bit b set = a class starts at
    # byte b; bit 256 is dropped): a bit costs the comptime interpreter
    # ~3 us through a pointer, a lane write into a 256-lane vector ~12, and
    # the walk at the end meets the boundaries only, where a test of each of
    # the 256 lanes was ~1 ms per builder — three or four per pattern.
    var mark_l = List[UInt64](fill=0, length=5)
    var mark = Raw(mark_l.unsafe_ptr())
    _mark_byte(mark, 0)
    _mark_byte(mark, Int(CHAR_NEWLINE))
    _mark_byte(mark, Int(CHAR_NEWLINE) + 1)
    # A word anchor resolves by the class of the byte being consumed, so
    # the word set `[A-Za-z0-9_]` must be a union of classes. Only cut
    # when an anchor exists: `\b`-free tables stay byte-identical.
    if _nfa_has_word_anchor(nfa):
        _mark_byte(mark, 0x30)
        _mark_byte(mark, 0x3A)
        _mark_byte(mark, 0x41)
        _mark_byte(mark, 0x5B)
        _mark_byte(mark, 0x5F)
        _mark_byte(mark, 0x60)
        _mark_byte(mark, 0x61)
        _mark_byte(mark, 0x7B)
    # States, charsets and ranges through raw pointers: a pointer read is
    # ~0.5 us in the comptime interpreter where `list[i]` is ~50 (bounds
    # check and all), and a property class brings ~2000 states here.
    var sp = Raw(nfa.states.unsafe_ptr())
    var cp = Raw(nfa.charsets.unsafe_ptr())
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .char:
                var c = Int(st.char_value)
                if c < 256:
                    _mark_byte(mark, c)
                    _mark_byte(mark, c + 1)
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                var rp = Raw(cs.ranges.unsafe_ptr())
                for r in range(len(cs.ranges)):
                    var lo = Int(rp[unsafe_offset=r].lo)
                    var hi = min(Int(rp[unsafe_offset=r].hi), 255)
                    if lo <= hi:
                        _mark_byte(mark, lo)
                        _mark_byte(mark, hi + 1)
            case _:
                # ANY accepts all but newline; newline is already marked.
                pass
    # class_of[b] = (marks in [0, b]) - 1: one vector compare-and-add per
    # class boundary (`shift_right` lowers to an LLVM splice intrinsic the
    # interpreter cannot fold at 256 lanes, so no prefix-sum ladder).
    var iota = _IOTA256_I64
    var one = SIMD[DType.int64, 256](1)
    var zero = SIMD[DType.int64, 256](0)
    var cls = SIMD[DType.int64, 256](-1)
    var reps = List[Int]()
    for w in range(4):
        var word = mark[unsafe_offset=w]
        while word != 0:
            var b = 64 * w + Int(count_trailing_zeros(word))
            word &= word - 1
            reps.append(b)
            cls += iota.ge(SIMD[DType.int64, 256](b)).select(one, zero)
    class_of.unsafe_ptr().unsafe_bitcast[Int64]().unsafe_store(cls)
    return reps^


struct _FlatNFA:
    """Byte classes plus one flat pass over the NFA — the setup every bitset
    determinizer shares. Built ONCE per build, in place (`var flat =
    _FlatNFA(nfa)`); callers bind the fields they need to locals with `ref`
    and pass those, never the struct, into the hot loops, which then never
    carry an aggregate across a call boundary."""

    var class_of: List[Int]  # 256 entries: byte -> class (_byte_classes)
    var reps: List[Int]  # first byte of each class; classes are intervals
    var nclasses: Int
    var nl_class: Int  # the class of '\n'
    # Flat views for the closure walks.
    var kinds: List[NFAStateKind]
    var out1s: List[Int]
    var out2s: List[Int]
    var anchors: List[AnchorKind]
    # Each state's accepted-class mask (classes are byte intervals wholly
    # inside or outside every accept set, so a class bitmask per state
    # captures acceptance exactly).
    var cls_mask: List[SIMD[DType.uint64, 4]]
    var consuming_bits: _StateBits
    var match_bits: _StateBits
    var eol_bits: _StateBits  # EOL / EOL_MULTILINE anchors
    var has_bol_ml: Bool

    def __init__(out self, nfa: NFA):
        self.class_of = List[Int](unsafe_uninit_length=256)
        self.reps = _byte_classes(nfa, self.class_of)
        var nclasses = len(self.reps)
        var nl_class = self.class_of[Int(CHAR_NEWLINE)]
        self.nclasses = nclasses
        self.nl_class = nl_class
        var n = len(nfa.states)
        # Filled up front and written through pointers, like every read
        # below: in the comptime interpreter a pointer access is ~0.5 us,
        # an append ~16 and a `list[i]` ~50, and this constructor runs once
        # per determinizer — three or four times per pattern.
        self.kinds = List[NFAStateKind](fill=NFAStateKind.char, length=n)
        self.out1s = List[Int](fill=-1, length=n)
        self.out2s = List[Int](fill=-1, length=n)
        self.anchors = List[AnchorKind](fill=AnchorKind.none, length=n)
        self.cls_mask = List[SIMD[DType.uint64, 4]](
            fill=SIMD[DType.uint64, 4](0), length=n
        )
        self.consuming_bits = _StateBits(0)
        self.match_bits = _StateBits(0)
        self.eol_bits = _StateBits(0)
        self.has_bol_ml = False
        var sp = Raw(nfa.states.unsafe_ptr())
        var cp = Raw(nfa.charsets.unsafe_ptr())
        var class_p = Raw(self.class_of.unsafe_ptr())
        var kinds_p = Raw(self.kinds.unsafe_ptr())
        var out1_p = Raw(self.out1s.unsafe_ptr())
        var out2_p = Raw(self.out2s.unsafe_ptr())
        var anchors_p = Raw(self.anchors.unsafe_ptr())
        var cm_p = Raw(self.cls_mask.unsafe_ptr())
        # Every class but '\n' (what ANY accepts), and every class at all
        # (what a negated charset's complement is taken within).
        var all_cls = SIMD[DType.uint64, 4](0)
        for ci in range(nclasses):
            all_cls[ci >> 6] = all_cls[ci >> 6] | (UInt64(1) << UInt64(ci & 63))
        var any_cls = all_cls
        any_cls[nl_class >> 6] = any_cls[nl_class >> 6] & ~(
            UInt64(1) << UInt64(nl_class & 63)
        )
        # The consuming / MATCH / EOL sets, built a word at a time: a lane
        # write of the 64-lane bitset per state costs ~5 us.
        var cons_w = UInt64(0)
        var match_w = UInt64(0)
        var eol_w = UInt64(0)
        for i in range(n):
            ref st = sp[unsafe_offset=i]
            var kind = st.kind
            kinds_p[unsafe_offset=i] = kind
            out1_p[unsafe_offset=i] = st.out1
            out2_p[unsafe_offset=i] = st.out2
            var at = st.anchor_type
            anchors_p[unsafe_offset=i] = at
            var bit = UInt64(1) << UInt64(i & 63)
            match kind:
                case .char:
                    var c = Int(st.char_value)
                    if c < 256:
                        var ci = class_p[unsafe_offset=c]
                        var cm = SIMD[DType.uint64, 4](0)
                        cm[ci >> 6] = UInt64(1) << UInt64(ci & 63)
                        cm_p[unsafe_offset=i] = cm
                    cons_w |= bit
                case .any:
                    cm_p[unsafe_offset=i] = any_cls
                    cons_w |= bit
                case .charset:
                    ref cs = cp[unsafe_offset=st.charset_index]
                    var rp = Raw(cs.ranges.unsafe_ptr())
                    var cm = SIMD[DType.uint64, 4](0)
                    for r in range(len(cs.ranges)):
                        var lo = Int(rp[unsafe_offset=r].lo)
                        var hi = min(Int(rp[unsafe_offset=r].hi), 255)
                        # _byte_classes marked lo and hi+1, so the classes of
                        # lo and hi bound exactly the classes inside [lo, hi].
                        if lo <= hi:
                            for ci in range(
                                class_p[unsafe_offset=lo],
                                class_p[unsafe_offset=hi] + 1,
                            ):
                                cm[ci >> 6] = cm[ci >> 6] | (
                                    UInt64(1) << UInt64(ci & 63)
                                )
                    if cs.negated:
                        # Classes are pure w.r.t. this charset, so negation is
                        # exact at class granularity.
                        cm = ~cm & all_cls
                    cm_p[unsafe_offset=i] = cm
                    cons_w |= bit
                case .match:
                    match_w |= bit
                case .anchor:
                    match at:
                        case .eol | .eol_multiline:
                            eol_w |= bit
                        case .bol_multiline:
                            self.has_bol_ml = True
                        case _:
                            pass
                case _:
                    pass
            if (i & 63) == 63 or i == n - 1:
                self.consuming_bits[i >> 6] = cons_w
                self.match_bits[i >> 6] = match_w
                self.eol_bits[i >> 6] = eol_w
                cons_w = 0
                match_w = 0
                eol_w = 0


def _class_ranges(
    reps: List[Int],
    mut rep_lo: SIMD[DType.int32, 256],
    mut rep_hi: SIMD[DType.int32, 256],
):
    """Comptime: class c is the byte interval [rep_lo[c], rep_hi[c]], from
    the first bytes `reps` (`_byte_classes`)."""
    var nclasses = len(reps)
    var rp = Raw(reps.unsafe_ptr())
    for ci in range(nclasses):
        rep_lo[ci] = Int32(rp[unsafe_offset=ci])
        rep_hi[ci] = Int32(
            rp[unsafe_offset=ci + 1] - 1
        ) if ci + 1 < nclasses else Int32(255)


def _class_bounds(reps: List[Int]) -> List[Int]:
    """Comptime: `reps` (the first byte of each class) plus a closing 256,
    so class c is the byte interval `[b[c], b[c + 1] - 1]` and a loop over
    the classes reads both ends through one pointer."""
    var b = reps.copy()
    b.append(256)
    return b^


def _class_bounds_of(
    rep_lo: SIMD[DType.int32, 256], nclasses: Int
) -> List[Int]:
    """Comptime: the classes' first bytes as a List, for the passes that
    are handed the `_class_ranges` vectors and read a first byte per
    (state, class) through a pointer."""
    var b = List[Int](capacity=nclasses + 1)
    for c in range(nclasses):
        b.append(Int(rep_lo[c]))
    b.append(256)
    return b^


def _word_classes(
    rep_lo: SIMD[DType.int32, 256], nclasses: Int
) -> SIMD[DType.uint64, 4]:
    """Comptime: the classes of word bytes, as a class bitmask (classes are
    pure w.r.t. the word set when the NFA has a word anchor)."""
    var word_cls = SIMD[DType.uint64, 4](0)
    for ci in range(nclasses):
        if _is_word_byte(Int(rep_lo[ci])):
            word_cls[ci >> 6] = word_cls[ci >> 6] | (
                UInt64(1) << UInt64(ci & 63)
            )
    return word_cls


def _reaches_match(nfa: NFA, start: Int, at_end: Bool) -> Bool:
    """Check if MATCH is reachable via epsilon transitions from start,
    in the context where an EOL anchor has just been resolved.

    Nested EOL anchors of a kind that ALSO holds in this context are
    followed: `ab$$` puts a second EOL state in the continuation, and
    stopping there would leave the state with no EOL flag at all, so the
    walk would never accept (found by review, 2026-07-26 — it silently
    dropped matches on every DFA lane).

    Any other anchor kind stops the walk: whether it holds depends on
    runtime context the per-state flag bytes cannot carry.
    `_eol_continuation_crosses_anchor` keeps such patterns off these
    lanes entirely, so stopping here never under-reports for a pattern
    that actually rides them.
    """
    var visited = List[Bool](fill=False, length=len(nfa.states))
    var stack: List[Int] = [start]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= len(nfa.states) or visited.unsafe_get(s):
            continue
        visited.unsafe_set(s, True)
        var kind = nfa.states.unsafe_get(s).kind
        match kind:
            case .match:
                return True
            case .split:
                stack.append(nfa.states.unsafe_get(s).out1)
                stack.append(nfa.states.unsafe_get(s).out2)
            case .save:
                stack.append(nfa.states.unsafe_get(s).out1)
            case .anchor:
                match nfa.states.unsafe_get(s).anchor_type:
                    case .eol:
                        if at_end:
                            stack.append(nfa.states.unsafe_get(s).out1)
                    case .eol_multiline:
                        stack.append(nfa.states.unsafe_get(s).out1)
                    case _:
                        pass
            case _:
                pass
    return False


def _eol_ok_bits(
    nfa: NFA,
    f: _FlatNFA,
    mut eol_end_ok: _StateBits,
    mut eol_nl_ok: _StateBits,
):
    """Comptime: pending-EOL resolution per anchor state, as bitsets — does
    its continuation reach MATCH at end of input (`eol_end_ok`) / at a
    '\\n' (`eol_nl_ok`)? The question `_check_eol_match` asks per member,
    precomputed so a state's flags are bitset ANDs."""
    for s in range(len(f.kinds)):
        if (f.eol_bits[s >> 6] >> UInt64(s & 63)) & 1 == 0:
            continue
        if _reaches_match(nfa, f.out1s[s], True):
            _bs_set(eol_end_ok, s)
        if f.anchors[s] == AnchorKind.eol_multiline and _reaches_match(
            nfa, f.out1s[s], False
        ):
            _bs_set(eol_nl_ok, s)


def _bs_members(bits: _StateBits, nw: Int = 64) -> List[Int]:
    """Comptime: the members of a bitset, ascending. `nw` bounds the words
    walked (`_bs_words`) when the caller knows the set's universe."""
    var members = List[Int]()
    for l in range(nw):
        var w = bits[l]
        while w != 0:
            members.append(64 * l + Int(count_trailing_zeros(w)))
            w &= w - 1
    return members^


# --- Hopcroft minimization -------------------------------------------------
#
# Determinization merges NFA state SETS, not languages: two subsets that
# accept the same continuations stay separate DFA states (the three tails
# of `foo|foobar|fob` are one language behind three subsets). Merging them
# pays three ways downstream — a smaller table, a narrower Sheng tier (or
# Sheng viability at all), and self-loops the acceleration scan can only
# see once the duplicates splitting them are gone.
#
# Shaped for the comptime interpreter like the determinizer above: the
# partition lives entirely in SIMD lanes (two 64-bit words per block, one
# lane per state), and the only List the refinement loop touches is the
# transition column it is currently splitting by — of which there are as
# many as the DFA has DISTINCT columns, not as many as it has byte
# classes (see the dedupe in the transpose below).

# States a two-word block bitset holds. A DFA with more states than this
# is returned unminimized rather than overrunning the lanes.
comptime _MIN_CAP = 128


comptime _BIT64 = SIMD[DType.uint64, 64](1) << ramp[DType.uint64, 64]()
comptime _IOTA256 = ramp[DType.int32, 256]()


def _minimize(
    mut rows: List[SIMD[DType.int32, 256]],
    mut flags: List[Int],
    mut starts: List[Int],
    rep_lo: SIMD[DType.int32, 256],
    rep_hi: SIMD[DType.int32, 256],
    nclasses: Int,
):
    """Hopcroft partition refinement over the byte classes, in place.

    Must run BEFORE the match-state permutation and the acceleration
    scan, both of which key off final state ids.

    Takes the DFA's whole observable surface and nothing else — the
    transition rows, the per-state flag bytes, the three start ids and
    the byte-class descriptors — so any determinizer producing that shape
    can reuse it. Preconditions: `len(flags) >= len(rows)`, every entry
    of `starts` is a valid state id, and each row gives every byte of a
    class the same target. A row count above `_MIN_CAP` is NOT a
    precondition — that returns the DFA untouched.

    Rows stay in the caller's byte-indexed SIMD form rather than
    EagerDFA's flat `List[Int]` table on purpose: at 35-70us per List
    element access, one round trip through that table would cost more
    than the whole refinement.

    Soundness. The initial partition separates states by their FULL flag
    byte, so merged states agree on EDFA_MATCH and on both EOL flags.
    Refinement then splits any block whose members disagree, on some byte
    class, about which block they step into; the dead target (-1) is
    nobody's predecessor, so a state stepping to -1 on a class splits
    away from one stepping into a live block on it. What survives is a
    block whose members agree on the flag byte and, class-wise, on the
    successor block, so by induction the walkers observe the identical
    (match, EOL-flag) sequence from either member for any input in any
    start context. Byte classes are a sound refinement alphabet because
    the determinizer gives every byte of a class the same target.
    """
    comptime assert EDFA_STATE_CAP <= _MIN_CAP
    var n = len(rows)
    if n <= 1 or n > _MIN_CAP:
        # Nothing to merge, or more states than the two-word block
        # bitsets and 128-lane partition arrays hold. `build_eager_dfa`
        # caps well under _MIN_CAP, but a different producer must get an
        # unminimized DFA back rather than lanes written out of range.
        return

    # Class-major transition columns (lane s = where s steps on class c)
    # plus each class's image, which lets the refinement reject a
    # (splitter, class) pair without reading the column at all.
    #
    # Shaped for the comptime interpreter, where a raw pointer access is
    # ~0.5 us, a lane write into a 128-lane vector ~7 and a `reduce_add`
    # ~200+: each cell is read straight out of the rows' memory and written
    # straight into the column's (one scratch List, loaded back as a
    # vector per class), and the column's hash and image accumulate in the
    # same pass as scalars.
    var col = List[SIMD[DType.int32, _MIN_CAP]]()
    var colhash = SIMD[DType.uint64, 256](0)
    var img0 = SIMD[DType.uint64, 256](0)
    var img1 = SIMD[DType.uint64, 256](0)
    var cells = rows.unsafe_ptr().unsafe_bitcast[Int32]()
    var scratch = List[SIMD[DType.int32, _MIN_CAP]](
        fill=SIMD[DType.int32, _MIN_CAP](-1), length=1
    )
    var scratch_p = scratch.unsafe_ptr().unsafe_bitcast[Int32]()
    var col_p = Raw(col.unsafe_ptr())
    var ncol = 0
    for c in range(nclasses):
        var b = Int(rep_lo[c])
        var iw0 = UInt64(0)
        var iw1 = UInt64(0)
        var h = UInt64(0)
        var salt = _BS_SALT_K
        for s in range(n):
            var t = Int(cells[unsafe_offset=s * 256 + b])
            scratch_p[unsafe_offset=s] = Int32(t)
            h += UInt64(t + 1) * salt
            salt += 2 * _BS_SALT_K
            if t >= 0:
                if t < 64:
                    iw0 |= UInt64(1) << UInt64(t)
                else:
                    iw1 |= UInt64(1) << UInt64(t - 64)
        var column = Raw(scratch.unsafe_ptr())[unsafe_offset=0]
        # Keep only DISTINCT columns. `_byte_classes` is deliberately
        # a refinement of the exact partition (non-adjacent intervals
        # with identical behaviour stay separate classes), and equal
        # columns are interchangeable as splitters — refining by one
        # is refining by the other — so the refinement below should
        # walk distinct columns, not classes. On the class-heavy
        # shapes this is the whole cost: a 121-state x 130-class DFA
        # has 3 distinct columns, i.e. 3 splitter passes per popped
        # block instead of 130. Hash first (a lane read), confirm
        # with an exact SIMD compare.
        var dup = False
        for d in range(ncol):
            if colhash[d] != h:
                continue
            if (col_p[unsafe_offset=d] ^ column).reduce_or() == 0:
                dup = True
                break
        if not dup:
            colhash[ncol] = h
            img0[ncol] = iw0
            img1[ncol] = iw1
            col.append(column)
            col_p = Raw(col.unsafe_ptr())
            ncol += 1

    # Initial partition: one block per distinct flag byte.
    var blk0 = SIMD[DType.uint64, _MIN_CAP](0)
    var blk1 = SIMD[DType.uint64, _MIN_CAP](0)
    var block_of = SIMD[DType.int32, _MIN_CAP](0)
    # Only the initial blocks need a flag: refinement splits blocks whose
    # members already share one, so blk_flag is never read again after
    # this loop and split-created blocks deliberately leave it stale.
    var blk_flag = SIMD[DType.int32, _MIN_CAP](-1)
    var nblocks = 0
    for s in range(n):
        var f = flags.unsafe_get(s)
        var bi = -1
        for j in range(nblocks):
            if Int(blk_flag[j]) == f:
                bi = j
                break
        if bi < 0:
            bi = nblocks
            blk_flag[bi] = Int32(f)
            nblocks += 1
        block_of[s] = Int32(bi)
        if s < 64:
            blk0[bi] = blk0[bi] | (UInt64(1) << UInt64(s))
        else:
            blk1[bi] = blk1[bi] | (UInt64(1) << UInt64(s - 64))
    if nblocks == n:
        return  # already minimal: the flags alone separate every state

    # Worklist of splitter blocks. EVERY initial block goes in: the usual
    # "all but the largest" shortcut assumes a total transition function,
    # and this table has dead cells.
    #
    # A push only ever targets a block that is NOT already queued (a
    # brand-new Z, or a Y the `queued` test just cleared), so the
    # worklist holds no duplicates and its length stays <= nblocks <=
    # _MIN_CAP. Total pushes over the run can exceed that — a block can
    # be popped and re-queued by a later split — but the length cannot.
    var wl = SIMD[DType.int32, 256](0)
    var wl_n = 0
    var inwl0 = UInt64(0)
    var inwl1 = UInt64(0)
    for b0 in range(nblocks):
        wl[wl_n] = Int32(b0)
        wl_n += 1
        # The flag byte has 6 bits at most.
        assert b0 < 64, "more kinds of state than the flags have"
        inwl0 |= UInt64(1) << UInt64(b0)

    var touched = SIMD[DType.int32, _MIN_CAP](0)
    while wl_n > 0:
        wl_n -= 1
        var a = Int(wl[wl_n])
        if a < 64:
            inwl0 &= ~(UInt64(1) << UInt64(a))
        else:
            inwl1 &= ~(UInt64(1) << UInt64(a - 64))
        var a0 = blk0[a]
        var a1 = blk1[a]
        for c in range(ncol):
            if (img0[c] & a0) == 0 and (img1[c] & a1) == 0:
                continue  # nothing steps into A on this class
            # X = the states stepping into A on class c, one lane each.
            var t = col_p[unsafe_offset=c]
            var live = t.ge(0)
            var sh = t.cast[DType.uint64]() & 63
            var m0 = ((SIMD[DType.uint64, _MIN_CAP](a0) >> sh) & 1).ne(0)
            var m1 = ((SIMD[DType.uint64, _MIN_CAP](a1) >> sh) & 1).ne(0)
            var inx = live & t.lt(64).select(m0, m1)
            # One `pack_bits` for both words: slicing 64 boolean lanes
            # out and OR-reducing them costs the comptime interpreter
            # ~180 us per word.
            var xw = pack_bits[dtype=DType.uint64, width=2](inx)
            var x0 = xw[0]
            var x1 = xw[1]

            # Blocks holding at least one X member. X is non-empty: the
            # image test above found a member of A among this column's
            # targets, and the image was computed from this same column.
            var nt = 0
            var seen0 = UInt64(0)
            var seen1 = UInt64(0)
            for w in range(2):
                var word = x0 if w == 0 else x1
                while word != 0:
                    var s = 64 * w + Int(count_trailing_zeros(word))
                    word &= word - 1
                    var yb = Int(block_of[s])
                    var bit = UInt64(1) << UInt64(yb & 63)
                    if yb < 64:
                        if seen0 & bit != 0:
                            continue
                        seen0 |= bit
                    else:
                        if seen1 & bit != 0:
                            continue
                        seen1 |= bit
                    touched[nt] = Int32(yb)
                    nt += 1

            for ti in range(nt):
                var y = Int(touched[ti])
                var i0 = blk0[y] & x0
                var i1 = blk1[y] & x1
                var d0 = blk0[y] & ~x0
                var d1 = blk1[y] & ~x1
                if d0 == 0 and d1 == 0:
                    continue  # Y lies wholly inside X: nothing to split
                var z = nblocks
                nblocks += 1
                blk0[y] = d0
                blk1[y] = d1
                blk0[z] = i0
                blk1[z] = i1
                for w2 in range(2):
                    var word2 = i0 if w2 == 0 else i1
                    while word2 != 0:
                        var s2 = 64 * w2 + Int(count_trailing_zeros(word2))
                        word2 &= word2 - 1
                        block_of[s2] = Int32(z)
                # Y already queued -> queue Z as well; otherwise queue
                # the smaller half (Hopcroft's n log n argument).
                var queued = (
                    ((inwl0 >> UInt64(y)) & 1)
                    != 0 if y
                    < 64 else (((inwl1 >> UInt64(y - 64)) & 1) != 0)
                )
                var push = z
                var d_size = pop_count(d0) + pop_count(d1)
                var i_size = pop_count(i0) + pop_count(i1)
                if not queued and d_size < i_size:
                    push = y
                wl[wl_n] = Int32(push)
                wl_n += 1
                if push < 64:
                    inwl0 |= UInt64(1) << UInt64(push)
                else:
                    inwl1 |= UInt64(1) << UInt64(push - 64)

    # Rebuild. New ids follow first encounter walking the old ids, so the
    # result does not depend on the order blocks happened to split in.
    var newid = SIMD[DType.int32, _MIN_CAP](-1)
    var repof = SIMD[DType.int32, _MIN_CAP](-1)
    var nnew = 0
    for s in range(n):
        var ob = Int(block_of[s])
        if Int(newid[ob]) < 0:
            newid[ob] = Int32(nnew)
            repof[nnew] = Int32(s)
            nnew += 1
    var remap = SIMD[DType.int32, _MIN_CAP](-1)
    for s in range(n):
        remap[s] = newid[Int(block_of[s])]

    var new_rows = List[SIMD[DType.int32, 256]](
        fill=SIMD[DType.int32, 256](-1), length=nnew
    )
    var new_cells = _row_cells(new_rows.unsafe_ptr())
    var new_flags = List[Int]()
    var bounds = _class_bounds_of(rep_lo, nclasses)
    var bounds_p = Raw(bounds.unsafe_ptr())
    for nb in range(nnew):
        var r = Int(repof[nb])
        for c in range(nclasses):
            var lo = bounds_p[unsafe_offset=c]
            var t = Int(cells[unsafe_offset=r * 256 + lo])
            if t < 0:
                continue  # dead: this class's cells stay -1
            _cells_fill(
                new_cells.unsafe_offset(nb * 256), lo, Int(rep_hi[c]), remap[t]
            )
        new_flags.append(flags.unsafe_get(r))
    for i in range(len(starts)):
        starts[i] = Int(remap[starts[i]])
    rows = new_rows^
    flags = new_flags^


def build_eager_dfa(
    nfa: NFA, enabled: Bool, minimize: Bool = True, out result: EagerDFA
):
    """Full subset construction — runs at compile time.

    Returns an invalid placeholder when `enabled` is False (pattern doesn't
    take a DFA engine, so no comptime work is spent) or when the state count
    exceeds EDFA_STATE_CAP (caller falls back to the lazy DFA).

    Shaped for the comptime interpreter (see _StateBits): state sets are
    SIMD bitsets, per-state metadata is read out of the NFA exactly once,
    and continuation closures are memoized by target state — the inner
    loops touch only bitsets, SIMD lanes, and flat Lists. The naive form
    (per-(state, byte) accept tests, List[Int] state sets) cost tens of
    seconds to minutes per big Unicode class pattern.

    `minimize` is a test hook: it defaults on, and turning it off yields
    the raw subset construction so a test can pin what the merge saved.
    """
    result = EagerDFA()
    if not enabled:
        return

    var n = len(nfa.states)
    if n > EDFA_NFA_CAP:
        return  # cannot bitset; would blow EDFA_STATE_CAP anyway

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
    ref match_bits = flat.match_bits
    var has_bol_ml = flat.has_bol_ml
    var rep_lo = SIMD[DType.int32, 256](0)
    var rep_hi = SIMD[DType.int32, 256](0)
    _class_ranges(flat.reps, rep_lo, rep_hi)

    # --- Continuation closures, memoized by target state. ---
    # closure(union of targets) == union of closures, so per-member work in
    # the main loop is one memo lookup + a bitset OR. The `_nl` variant
    # differs only when a BOL_MULTILINE anchor can resolve differently
    # after '\n'.
    var tslot = List[Int](fill=-1, length=n)
    var gslot = List[Int](fill=-1, length=n)
    var gval_o = List[_StateBits]()
    var gval_n = List[_StateBits]()
    # Every continuation closure the main loop can ask for, precomputed
    # compositionally (see _closure_pool). The per-target lazy DFS this
    # replaces was O(n^2) on counted-repetition ladders.
    # ADAPTIVE, not eager. `_closure_pool` costs O(states) List ops for
    # the WHOLE NFA, which is a large win when many targets are queried
    # and each per-target DFS would walk a long epsilon chain (a counted
    # ladder: 762s -> 126s), but pure waste for an NFA whose
    # determinization blows EDFA_STATE_CAP after a handful of states and
    # is thrown away — a UTF-8 property class builds a ~2000-state trie,
    # bails at the cap, and paid ~1.2s per pattern for a pool it never
    # finished using (measured: test_utf8.mojo 364s -> 396s when this was
    # unconditional).
    #
    # So: stay lazy, and switch only once the lazy path has already spent
    # what the pool costs. `lazy_members` accumulates the size of every
    # closure computed the slow way; the pool's own cost is O(n), so
    # switching at 2n bounds the total at ~2x the better of the two
    # strategies whichever one wins, while still catching the ladder
    # (whose closures are O(n) each, so it trips the threshold after two
    # or three targets).
    var pool_o = List[_StateBits]()
    var pool_n = List[_StateBits]()  # read only when has_bol_ml
    var pool_built = False
    var lazy_members = 0
    var pool_threshold = 2 * n

    var eol_end_ok = _StateBits(0)
    var eol_nl_ok = _StateBits(0)
    _eol_ok_bits(nfa, flat, eol_end_ok, eol_nl_ok)

    # --- Word boundaries: look-behind class per state. ---
    # A DFA state is (set, prev_word): the set keeps word anchors as
    # PENDING members (a closure only knows the byte behind it), and
    # prev_word is the class of the byte that led here — recorded only
    # when the set has a pending anchor, so `\b`-free sets intern exactly
    # as before. Creating a state resolves each pending anchor twice (next
    # byte word / non-word); the two resolved sets carry the flags and
    # feed the word / non-word byte classes of the transitions.
    var has_wb = _nfa_has_word_anchor(nfa)
    var wb_bits = _word_anchor_bits(kinds, anchors)
    var word_cls = _word_classes(rep_lo, nclasses)

    # --- State-set bookkeeping: bitsets, hashes in SIMD lanes, flags. ---
    # The interned sets are found through `htab` (see `_HTab`) and read,
    # like every List in the loops below, through a raw pointer that is
    # re-taken after each append: a pointer read is ~0.5 us in the comptime
    # interpreter, `unsafe_get` ~26.
    var nw = _bs_words(n)
    var sets_bits = List[_StateBits]()
    var sets_rw = List[_StateBits]()  # resolved, next byte word (has_wb)
    var sets_rn = List[_StateBits]()  # resolved, next byte non-word
    var prevv = SIMD[DType.int8, 256](0)
    var flags = List[Int]()
    var hashv = SIMD[DType.uint64, 256](0)
    var htab = _HTab(0)
    var nsets = 0
    var sets_p = Raw(sets_bits.unsafe_ptr())

    # Three position contexts, plus the
    # mid-line-after-a-word-byte context when a word anchor exists.
    var starts = List[Int]()  # other, after-nl, at-0, other-after-word
    var nstart_ctx = 4 if has_wb else 3
    for k in range(nstart_ctx):
        var ctx = k % 3
        var closed = _flat_closure(
            kinds,
            out1s,
            out2s,
            anchors,
            nfa.start,
            ctx == 2,
            ctx >= 1,
            WbMode.pending,
        )
        var prev = k == 3 and _bs_any(closed & wb_bits)
        var h = _bs_hash_w(closed, nw)
        if prev:
            h ^= _WB_PREV_SALT
        var found = -1
        var hs = _ht_slot(h)
        while True:
            var e = Int(htab[hs])
            if e == 0:
                break
            if (
                hashv[e - 1] == h
                and Int(prevv[e - 1]) == Int(prev)
                and _bs_eq(sets_p[unsafe_offset=e - 1], closed)
            ):
                found = e - 1
                break
            hs = (hs + 1) & (_HT_CAP - 1)
        if found < 0:
            var r_w = closed
            var r_n = closed
            if has_wb and _bs_any(closed & wb_bits):
                r_w = _wb_resolve(
                    kinds, out1s, out2s, anchors, wb_bits, closed, prev, True
                )
                r_n = _wb_resolve(
                    kinds, out1s, out2s, anchors, wb_bits, closed, prev, False
                )
                sets_rw.append(r_w)
                sets_rn.append(r_n)
            elif has_wb:
                sets_rw.append(closed)
                sets_rn.append(closed)
            flags.append(
                _classic_flags(r_w, r_n, match_bits, eol_end_ok, eol_nl_ok)
            )
            found = nsets
            hashv[found] = h
            prevv[found] = Int8(1) if prev else Int8(0)
            htab[hs] = Int16(found + 1)
            sets_bits.append(closed)
            sets_p = Raw(sets_bits.unsafe_ptr())
            nsets += 1
        starts.append(found)

    # --- Main loop: one member pass per DFA state feeds ALL classes. ---
    # Per-class accumulators are generation-stamped so they need no
    # per-state reset.
    var rows = List[SIMD[DType.int32, 256]]()
    var accu = List[_StateBits](fill=_StateBits(0), length=nclasses)
    var accu_gen = List[Int](fill=-1, length=nclasses)
    var accu_p = Raw(accu.unsafe_ptr())
    var agen_p = Raw(accu_gen.unsafe_ptr())
    var out1_p = Raw(out1s.unsafe_ptr())
    var cm_p = Raw(cls_mask.unsafe_ptr())
    var tslot_p = Raw(tslot.unsafe_ptr())
    var gslot_p = Raw(gslot.unsafe_ptr())
    var gvo_p = Raw(gval_o.unsafe_ptr())
    var gvn_p = Raw(gval_n.unsafe_ptr())
    var ngval = 0
    var ncw = (nclasses + 63) >> 6
    var bounds = _class_bounds(flat.reps)
    var reps_p = Raw(bounds.unsafe_ptr())
    var gen = 0
    var cur = 0
    var work = 0
    while cur < nsets:
        var r_w = _StateBits(0)
        var r_n = _StateBits(0)
        var cur_bits: _StateBits
        var split_wb = False
        if has_wb:
            r_w = sets_rw.unsafe_get(cur)
            r_n = sets_rn.unsafe_get(cur)
            split_wb = not _bs_eq(r_w, r_n)
            cur_bits = (r_w | r_n) & consuming_bits
        else:
            cur_bits = sets_p[unsafe_offset=cur] & consuming_bits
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
                        var c_o: _StateBits
                        var c_n: _StateBits
                        if pool_built:
                            c_o = pool_o.unsafe_get(t)
                            c_n = pool_n.unsafe_get(t) if has_bol_ml else c_o
                        else:
                            c_o = _flat_closure(
                                kinds,
                                out1s,
                                out2s,
                                anchors,
                                t,
                                False,
                                False,
                                WbMode.pending,
                            )
                            c_n = c_o
                            if has_bol_ml:
                                c_n = _flat_closure(
                                    kinds,
                                    out1s,
                                    out2s,
                                    anchors,
                                    t,
                                    False,
                                    True,
                                    WbMode.pending,
                                )
                            # Closure size stands in for the DFS's cost:
                            # a long epsilon chain yields a big closure.
                            var sz = 0
                            for l2 in range(nw):
                                sz += Int(pop_count(c_o[l2]))
                            lazy_members += sz
                            if lazy_members > pool_threshold:
                                pool_o = _closure_pool(
                                    kinds, out1s, out2s, anchors, False
                                )
                                if has_bol_ml:
                                    pool_n = _closure_pool(
                                        kinds, out1s, out2s, anchors, True
                                    )
                                pool_built = True
                        gval_o.append(c_o)
                        gval_n.append(c_n)
                        gvo_p = Raw(gval_o.unsafe_ptr())
                        gvn_p = Raw(gval_n.unsafe_ptr())
                        slot = ngval
                        ngval += 1
                        tslot_p[unsafe_offset=t] = slot
                    gslot_p[unsafe_offset=s] = slot
                var g_o = gvo_p[unsafe_offset=slot]
                var cm = cm_p[unsafe_offset=s]
                if split_wb:
                    # A member live only under one next-byte class feeds
                    # only that class's columns.
                    if (r_w[s >> 6] >> UInt64(s & 63)) & 1 == 0:
                        cm = cm & ~word_cls
                    if (r_n[s >> 6] >> UInt64(s & 63)) & 1 == 0:
                        cm = cm & word_cls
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

        if work > EDFA_WORK_BUDGET:
            return  # attempt too expensive: stay invalid, use lazy DFA
        rows.append(SIMD[DType.int32, 256](-1))
        var row = _row_cells(rows.unsafe_ptr()).unsafe_offset(cur * 256)
        for ci in range(nclasses):
            if agen_p[unsafe_offset=ci] != gen:
                continue  # dead transition: row cells stay -1
            var closed = accu_p[unsafe_offset=ci]
            var prev = (
                has_wb
                and _bs_any(closed & wb_bits)
                and _is_word_byte(Int(rep_lo[ci]))
            )
            var h = _bs_hash_w(closed, nw)
            if prev:
                h ^= _WB_PREV_SALT
            var found = -1
            var hs = _ht_slot(h)
            while True:
                var e = Int(htab[hs])
                if e == 0:
                    break
                if (
                    hashv[e - 1] == h
                    and Int(prevv[e - 1]) == Int(prev)
                    and _bs_eq(sets_p[unsafe_offset=e - 1], closed)
                ):
                    found = e - 1
                    break
                hs = (hs + 1) & (_HT_CAP - 1)
            if found < 0:
                var n_w = closed
                var n_n = closed
                if has_wb and _bs_any(closed & wb_bits):
                    n_w = _wb_resolve(
                        kinds,
                        out1s,
                        out2s,
                        anchors,
                        wb_bits,
                        closed,
                        prev,
                        True,
                    )
                    n_n = _wb_resolve(
                        kinds,
                        out1s,
                        out2s,
                        anchors,
                        wb_bits,
                        closed,
                        prev,
                        False,
                    )
                    sets_rw.append(n_w)
                    sets_rn.append(n_n)
                elif has_wb:
                    sets_rw.append(closed)
                    sets_rn.append(closed)
                flags.append(
                    _classic_flags(n_w, n_n, match_bits, eol_end_ok, eol_nl_ok)
                )
                if nsets >= EDFA_STATE_CAP + 1:
                    return  # state blowup: stay invalid, use lazy DFA
                found = nsets
                hashv[found] = h
                prevv[found] = Int8(1) if prev else Int8(0)
                htab[hs] = Int16(found + 1)
                sets_bits.append(closed)
                sets_p = Raw(sets_bits.unsafe_ptr())
                nsets += 1
            _cells_fill(
                row,
                reps_p[unsafe_offset=ci],
                reps_p[unsafe_offset=ci + 1] - 1,
                Int32(found),
            )
        cur += 1
        if nsets > EDFA_STATE_CAP:
            return  # state blowup: stay invalid, use lazy DFA

    var pstarts = _edfa_finish(
        result,
        rows,
        flags,
        starts,
        rep_lo,
        rep_hi,
        nclasses,
        minimize,
        nstart_ctx,
    )
    if has_wb:
        result.start_other_word = pstarts[3]


def _edfa_finish(
    mut result: EagerDFA,
    mut rows: List[SIMD[DType.int32, 256]],
    mut flags: List[Int],
    mut starts: List[Int],
    rep_lo: SIMD[DType.int32, 256],
    rep_hi: SIMD[DType.int32, 256],
    nclasses: Int,
    minimize: Bool,
    nregion: Int = 3,
) -> List[Int]:
    """Comptime: the determinizer-independent tail — minimization, the
    match-state permutation, the acceleration scan and the flat table —
    over a DFA in the row form both subset constructions produce.

    `starts` holds any number of start ids in the caller's order, the
    first three being (other, after-'\\n', at-0) for the `start_*`
    fields; the permuted ids come back in the same order so a producer
    with extra ids to track can record them. The first `nregion` of them
    are the candidates for region acceleration (the unanchored start
    contexts). Marks `result`
    valid.
    """
    # Merge states no input can tell apart. Before the permutation and
    # the acceleration scan on purpose: both key off final state ids, and
    # acceleration can only see a self-loop once the duplicate states
    # splitting it are gone.
    if minimize:
        _minimize(rows, flags, starts, rep_lo, rep_hi, nclasses)

    # Permute states so match states occupy ids [0, num_match): the hot
    # per-byte match test becomes `cur < num_match` (no flags load).
    var nsets = len(rows)
    var perm = SIMD[DType.int32, 256](-1)
    var next_id = 0
    for s in range(nsets):
        if flags.unsafe_get(s) & Int(EDFA_MATCH) != 0:
            perm[s] = Int32(next_id)
            next_id += 1
    var num_match = next_id
    for s in range(nsets):
        if (
            Int(perm[s]) < 0
            and flags.unsafe_get(s)
            & (Int(EDFA_MATCH_IF_WORD) | Int(EDFA_MATCH_IF_NONWORD))
            != 0
        ):
            perm[s] = Int32(next_id)
            next_id += 1
    var num_cond = next_id - num_match
    for s in range(nsets):
        if Int(perm[s]) < 0:
            perm[s] = Int32(next_id)
            next_id += 1
    var new_flags = List[Int](fill=0, length=nsets)
    var new_rows = List[SIMD[DType.int32, 256]](
        fill=SIMD[DType.int32, 256](-1), length=nsets
    )
    # Renumber a row one byte CLASS at a time (every producer gives all
    # bytes of a class one target — `_minimize`'s precondition too): one
    # compare-and-select per class where the per-byte form paid a ~12 us
    # lane write for each of up to 256 cells, 3-5 ms per state in the
    # comptime interpreter and most of what a small DFA cost to build.
    var old_cells = _row_cells(rows.unsafe_ptr())
    var new_rows_p = new_rows.unsafe_ptr()
    var new_cells = _row_cells(new_rows_p)
    var bounds = _class_bounds_of(rep_lo, nclasses)
    var bounds_p = Raw(bounds.unsafe_ptr())
    for s in range(nsets):
        var ps = Int(perm[s])
        for c in range(nclasses):
            var lo = bounds_p[unsafe_offset=c]
            var t = Int(old_cells[unsafe_offset=s * 256 + lo])
            if t >= 0:
                _cells_fill(
                    new_cells.unsafe_offset(ps * 256),
                    lo,
                    Int(rep_hi[c]),
                    perm[t],
                )
        new_flags[ps] = flags.unsafe_get(s)

    # Region acceleration over the unanchored start states (see
    # EagerDFA.region_states): members must be flag-free and unvetoed,
    # at least two of them distinct, and their rows must agree on every
    # non-exit byte with a target inside the set. Exit bytes are the rest
    # — where the rows differ, leave the set, or die.
    var members = List[Int]()
    for i in range(min(nregion, len(starts))):
        var sid = Int(perm[starts[i]])
        if new_flags[sid] != 0:
            continue  # match / EOL / word flags, or the NO_ACCEL veto
        var dup = False
        for m in members:
            if m == sid:
                dup = True
        if not dup:
            members.append(sid)
    if len(members) >= 2:
        # Cells and members through raw pointers: the List form read a
        # 1 KB row out of `new_rows` per member per byte, ~50 ms per table
        # in the comptime interpreter for every pattern with a `\\b` or
        # line anchor at its start.
        var land = List[Int](unsafe_uninit_length=256)
        var land_p = Raw(land.unsafe_ptr())
        var members_p = Raw(members.unsafe_ptr())
        var nmem = len(members)
        var m0 = members_p[unsafe_offset=0] * 256
        var exits = List[Int]()
        for byte in range(256):
            var t = Int(new_cells[unsafe_offset=m0 + byte])
            var ok = t >= 0
            if ok:
                var inside = False
                for mi in range(nmem):
                    if members_p[unsafe_offset=mi] == t:
                        inside = True
                ok = inside
            if ok:
                for mi in range(1, nmem):
                    if (
                        Int(
                            new_cells[
                                unsafe_offset=members_p[unsafe_offset=mi] * 256
                                + byte
                            ]
                        )
                        != t
                    ):
                        ok = False
                        break
            if ok:
                land_p[unsafe_offset=byte] = t
            else:
                land_p[unsafe_offset=byte] = -1
                exits.append(byte)
        # Sparse exit sets only: the scan is re-entered after every
        # candidate, and with a dense set it rarely skips anything.
        # Measured on `\b(?:words)\b` findall over 64 KB of prose: 2 exit
        # bytes 80 -> 22 us, 4 exits 80 -> 45 us, 8 exits 79 -> 89 us
        # (slower), 26 exits (`\b[a-z]+ing\b`) 101 -> 128 us (slower).
        if len(exits) > 0 and len(exits) <= _REGION_MAX_EXITS:
            var region_exits = AccelSet()
            region_exits.add(members[0], bits_of(exits))
            if region_exits.any():  # encodable on this target
                result.region_states = members.copy()
                result.region_land = land^
                result.region_exits = region_exits^

    # Acceleration (see AccelSet): a state that self-loops on all but an
    # exit-byte set gets a SIMD scan to its next exit byte instead of a
    # per-byte table walk. EOL_AT_NEWLINE-flagged states are excluded: skipping
    # bytes would skip their per-'\n' last_match updates when '\n'
    # self-loops. So are states the producer vetoed (EDFA_NO_ACCEL) and
    # states whose match-ness depends on the next byte's word class
    # (EDFA_MATCH_IF_*): the skip would pass over the per-byte checks.
    for s in range(nsets):
        if (
            new_flags[s]
            & (
                Int(EDFA_EOL_AT_NEWLINE)
                | Int(EDFA_NO_ACCEL)
                | Int(EDFA_MATCH_IF_WORD)
                | Int(EDFA_MATCH_IF_NONWORD)
            )
            != 0
        ):
            continue
        # A region member takes the region skip instead: its own loop
        # set is a byte class (word bytes, say) whose runs are a few
        # bytes long in prose, while the region's exit set is sparse —
        # a byte the member loops on but the region does not costs one
        # table step, not a scan restart per run.
        var is_member = False
        for m in result.region_states:
            if m == s:
                is_member = True
        if is_member:
            continue
        result.accel.add_lanes(
            s, new_rows_p[unsafe_offset=s].ne(SIMD[DType.int32, 256](Int32(s)))
        )
    # The veto has done its job; the walkers' flag bytes never carry it.
    for s in range(nsets):
        new_flags[s] &= ~Int(EDFA_NO_ACCEL)

    # One 256-lane vector store per row: the comptime interpreter runs it
    # as a single op, where the 256 appends it replaces cost ~35 us each
    # (a 128-state table: ~1.1 s -> ~0). No `fill=` either (~5 us per
    # element, 1.4 ms per state): every row is stored whole below.
    var new_table = List[Int](unsafe_uninit_length=nsets * 256)
    var table_p = new_table.unsafe_ptr().unsafe_bitcast[Int64]()
    for s in range(nsets):
        table_p.unsafe_offset(s * 256).unsafe_store(
            new_rows_p[unsafe_offset=s].cast[DType.int64]()
        )

    result.valid = True
    result.num_states = nsets
    result.num_match_states = num_match
    result.num_cond_states = num_cond
    var pstarts = List[Int]()
    for i in range(len(starts)):
        pstarts.append(Int(perm[starts[i]]))
    result.start_other = pstarts[0]
    result.start_after_nl = pstarts[1]
    result.start_at_0 = pstarts[2]
    # Producers with a word-class start context overwrite this.
    result.start_other_word = pstarts[0]
    for f in new_flags:
        if f & Int(EDFA_EOL_AT_NEWLINE) != 0:
            result.any_eol_nl = True
        if f & Int(EDFA_EOL_AT_END) != 0:
            result.any_eol_end = True
        if f & (Int(EDFA_MATCH_IF_WORD) | Int(EDFA_MATCH_IF_NONWORD)) != 0:
            result.any_wb = True
    result.table = new_table^
    result.flags = new_flags^
    return pstarts^


# --- Runtime table walkers -------------------------------------------------
#
# The DFA metadata `d` and the table/flags arrive as comptime parameters, so
# the arrays lower to constant data and start states / feature booleans /
# acceleration data fold into the instruction stream.


@always_inline
def _find_exit2[
    origin: Origin, //, e1: UInt8, e2: UInt8
](input: Span[Byte, origin], start: Int) -> Int:
    """First position >= start whose byte is e1 or e2, else len(input)."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var input_len = len(input)
    var pos = start
    while pos + W <= input_len:
        var block = ptr.unsafe_offset(pos).unsafe_load[width=W]()
        var bits = lane_bits(block.eq(e1) | block.eq(e2))
        if bits != 0:
            return pos + first_lane_index(bits)
        pos += W
    if pos < input_len and input_len >= W:
        # The tail as one chunk ending at the input's end, overlapping the
        # last with the lanes before `pos` masked off — not a byte loop of
        # up to W - 1 steps (40 of them, 320 of the 880 instructions of a
        # `.*x` search over 1004 bytes).
        var base = input_len - W
        var block = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var bits = lane_bits(
            (block.eq(e1) | block.eq(e2))
            & iota[DType.uint8, W]().ge(UInt8(pos - base))
        )
        return base + first_lane_index(bits) if bits != 0 else input_len
    while pos < input_len:
        var b = input.unsafe_get(pos)
        if b == e1 or b == e2:
            return pos
        pos += 1
    return input_len


@always_inline
def _edfa_accel_skip[
    origin: Origin, //, d: EagerDFA
](input: Span[Byte, origin], cur: Int, pos: Int, mut last_match: Int) -> Int:
    """If `cur` is an accelerated state, SIMD-scan to its next exit byte.

    Returns the new position (== pos when cur isn't accelerated). For
    match-flagged accelerated states every skipped position is a match end,
    so last_match advances to the scan destination. Region members (see
    EagerDFA.region_states) are not handled here; their skip is
    `_edfa_region_skip`, which the walkers call right after this one.

    This runs once per walked byte, so the common cases must exit within a
    few instructions: too little input left to vectorize (short matches),
    then a bitmask test rejecting non-accelerated states before the
    per-state dispatch chain.
    """
    # One length test for the table's skip kinds: with no exit-byte skip
    # the class rule alone, so a table of class skips leaves the last
    # chunk as fast as it always did.
    comptime has_exit = len(d.accel.states) > 0
    comptime if has_exit:
        if not accel_worth_trying(len(input), len(input) - pos):
            return pos
    else:
        if not accel_class_worth_trying(len(input) - pos):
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
            p = _find_exit2[e1=a_e1, e2=a_e2](input, p)
            comptime if a_state < d.num_match_states:
                last_match = p
    comptime if has_exit and len(d.accel.nib_states) > 0:
        if not accel_class_worth_trying(len(input) - p):
            return p
    comptime for ai in range(len(d.accel.nib_states)):
        comptime a_state = d.accel.nib_states[ai]
        comptime a_kind = d.accel.nib_kind[ai]
        comptime a_t0 = nibble_table_from(d.accel.nib_t0, ai)
        comptime a_t1 = nibble_table_from(d.accel.nib_t1, ai)
        if cur == a_state:
            # Scalar peek: only vectorize when the current byte actually
            # self-loops; instant exits go back to the table walk.
            if not _class_contains[kind=a_kind, t0=a_t0, t1=a_t1](
                input.unsafe_get(p)
            ):
                p = find_in_class[kind=a_kind, t0=a_t0, t1=a_t1](input, p + 1)
                comptime if a_state < d.num_match_states:
                    last_match = p
    return p


@always_inline
def _edfa_skip_state[d: EagerDFA](cur: Int) -> Bool:
    """Is `cur` an accelerated state or a region member — a state whose
    visit runs a SIMD skip? The adaptive walkers count those visits."""
    comptime m0 = d.accel.mask_word(0)
    comptime m1 = d.accel.mask_word(1)
    var hit: Bool
    comptime if d.num_states <= 64:
        hit = ((m0 >> UInt64(cur)) & 1) != 0
    else:
        var m = m0 if cur < 64 else m1
        hit = ((m >> UInt64(cur & 63)) & 1) != 0
    comptime for ri in range(len(d.region_states)):
        comptime r_state = d.region_states[ri]
        if cur == r_state:
            hit = True
    return hit


# Adaptive acceleration: after ACCEL_PROBATION visits to skip states, a
# walk whose skips averaged fewer than ACCEL_MIN_AVG bytes turns them off
# for its remainder. On prose the restart state of `[a-zA-Z]+x` exits on
# every letter, so each SIMD skip lands a byte or two later and costs more
# than the table steps it replaces (measured 3.5x on a 600 KB scan); on
# the long runs acceleration exists for (`.*x`, `[a-z]+x` over 20 KB of
# one class) the first skip alone clears the bar.
comptime ACCEL_PROBATION = 8
comptime ACCEL_MIN_AVG = 16
# Bytes that must be left in the input for an EXIT-BYTE skip to be tried
# (a state that loops on all but one or two bytes: `.*`, `[^,]*`,
# `[^"]*`). Every skip used to ask for a whole vector chunk ahead (`pos +
# W <= len`), which on 64-byte vectors switched acceleration off for the
# last 63 bytes of every input: `[^,]*,[^,]*` over two 50-byte fields
# walked the second one byte by byte (58 ns against 5). The scans finish
# on a chunk that ends at the input's end, so all they need is an input
# that holds one chunk; 16 bytes is where a scan beats the table steps it
# replaces. CLASS skips (a `\\w+` state) keep the old rule: their runs
# are short far more often — the tokens of an email at the end of a line
# — and with the accelerated loop on for those the search of one went
# 53 -> 73 ns.
comptime ACCEL_MIN_LEFT = 16


@always_inline
def accel_worth_trying(input_len: Int, left: Int) -> Bool:
    """Can an exit-byte skip be tried with `left` bytes still to walk in
    an input of `input_len`: the input holds a vector chunk (the scans'
    overlapping tail needs one) and at least ACCEL_MIN_LEFT bytes
    remain."""
    comptime W = simd_width_of[DType.uint8]()
    return input_len >= W and left >= ACCEL_MIN_LEFT


@always_inline
def accel_class_worth_trying(left: Int) -> Bool:
    """Can a class skip be tried with `left` bytes still to walk: a whole
    vector chunk of them (see ACCEL_MIN_LEFT)."""
    comptime W = simd_width_of[DType.uint8]()
    return left >= W


def _edfa_exit_skips_beyond(d: EagerDFA, stops: SIMD[DType.int32, 4]) -> Bool:
    """Comptime: does the table carry an exit-byte skip a walk with these
    `stops` can dwell in — the ones tried inside the input's last chunk
    (ACCEL_MIN_LEFT)?"""
    if len(d.region_states) >= 2 and len(d.region_exits.states) > 0:
        return True
    for s in d.accel.states:
        if not stops.eq(Int32(s)).reduce_or():
            return True
    return False


@always_inline
def _edfa_region_skip[
    origin: Origin, //, d: EagerDFA
](input: Span[Byte, origin], mut cur: Int, pos: Int) -> Int:
    """If `cur` is a member of the table's region (EagerDFA.region_states),
    SIMD-scan to the region's next exit byte and land `cur` in the member
    the last skipped byte selects. Returns the new position (== pos when
    nothing was skipped). Only instantiated for tables with a region —
    the walkers guard the call with `_edfa_has_region`.
    """
    var p = pos
    comptime if len(d.region_exits.states) > 0:
        if not accel_worth_trying(len(input), len(input) - p):
            return p
    else:
        if not accel_class_worth_trying(len(input) - p):
            return p
    comptime nreg = len(d.region_states)
    comptime if nreg >= 2:
        var in_region = False
        comptime for ri in range(nreg):
            comptime r_state = d.region_states[ri]
            if cur == r_state:
                in_region = True
        if in_region and p < len(input):
            var p2 = p
            comptime if len(d.region_exits.states) > 0:
                comptime r_e1 = UInt8(d.region_exits.exit1[0])
                comptime r_e2 = UInt8(
                    d.region_exits.exit2[0] if d.region_exits.exit2[0]
                    >= 0 else d.region_exits.exit1[0]
                )
                # Scalar peek: a region is re-entered right after landing
                # on an exit byte (a false candidate), where a vector
                # compare would only confirm what one byte compare does.
                var b0 = input.unsafe_get(p)
                if b0 != r_e1 and b0 != r_e2:
                    p2 = _find_exit2[e1=r_e1, e2=r_e2](input, p + 1)
            else:
                comptime r_kind = d.region_exits.nib_kind[0]
                comptime r_t0 = nibble_table_from(d.region_exits.nib_t0, 0)
                comptime r_t1 = nibble_table_from(d.region_exits.nib_t1, 0)
                if not _class_contains[kind=r_kind, t0=r_t0, t1=r_t1](
                    input.unsafe_get(p)
                ):
                    p2 = find_in_class[kind=r_kind, t0=r_t0, t1=r_t1](
                        input, p + 1
                    )
            if p2 > p:
                # Every skipped byte's target is the same from any
                # member: the state is whatever the last one selected.
                comptime land = int_arr[DType.int16, 256](d.region_land, -1)
                ref lnd = global_constant[land]()
                cur = Int(lnd.unsafe_get(Int(input.unsafe_get(p2 - 1))))
                p = p2
    return p


def _edfa_has_region(d: EagerDFA) -> Bool:
    """Comptime: does the table carry a region acceleration?"""
    return len(d.region_states) >= 2


# A LADDER is a chain of states s_0 -> s_1 -> ... -> s_{L-1} that each
# leave for the next on one byte class C, the same for the whole chain,
# and elsewhere on the rest: the counting states of
# `["'][^"']{0,30}[?!.]["']` after the opening quote. From s_i the next
# byte outside C within L - i bytes decides the whole run, so the walker
# finds it with one SIMD class scan instead of up to L - i table steps
# (`_edfa_walk_from`). Chains shorter than LADDER_MIN are not worth the
# scan; probe bytes pick which transition to follow (C must hold one).
# 16: the 31 rungs of the quotes pattern's `{0,30}` scan 159 us vs 206
# stepped on sherlock, while the 13 of `\\s[a-zA-Z]{0,12}ing\\s` exit
# at a word's end, before a scan pays (146 -> 179 us).
comptime LADDER_MIN = 16
# A walk (one call — a search verb's walks restart at every stop) keeps
# its ladder scans while they average this many bytes.
comptime LADDER_MIN_AVG = 8
comptime LADDER_PROBES = SIMD[DType.int32, 4](0x65, 0x20, 0x61, 0x30)


@fieldwise_init
struct EdfaLadders(Copyable, Movable):
    """The table's ladders (see LADDER_MIN): `at[s]` is `chain << 8 |
    index` for a member, else -1; `chains[c]` lists the members, then the
    state (or -1, dead) the last one leaves for on C; `exits[c]` is the
    bytes outside C."""

    var at: List[Int]
    var chains: List[List[Int]]
    var exits: List[List[Int]]


def edfa_ladders(d: EagerDFA) -> EdfaLadders:
    """Comptime: the ladders of `d`'s final table. Members are plain
    states — no acceleration, region, match or flag — so a skip over them
    passes no match end and no per-byte check."""
    var n = d.num_states
    var res = EdfaLadders(
        List[Int](length=n, fill=-1), List[List[Int]](), List[List[Int]]()
    )
    if not d.valid or n == 0:
        return res^
    var ok = List[Bool](length=n, fill=True)
    for s in d.accel.states:
        ok[s] = False
    for s in d.accel.nib_states:
        ok[s] = False
    for s in d.region_states:
        ok[s] = False
    var nplain = 0
    for s in range(n):
        if s < d.num_match_states + d.num_cond_states or d.flags[s] != 0:
            ok[s] = False
        if ok[s]:
            nplain += 1
    if nplain < LADDER_MIN:
        # A ladder is LADDER_MIN plain states at least: most tables have
        # none to offer, and this function runs three times per table
        # (`_edfa_accel_beyond` is asked per walker family).
        return res^
    # Past that gate the table has at least LADDER_MIN plain states, and
    # the passes below read it — and their own per-state arrays — through
    # raw pointers: ~0.5 us an access in the comptime interpreter, where
    # `list[i]` is ~50 and a fresh `seen` list per chain start was n fills.
    var rows = d.table.unsafe_ptr().unsafe_bitcast[Int64]()
    var ok_p = Raw(ok.unsafe_ptr())
    var at_p = Raw(res.at.unsafe_ptr())
    var nxt = List[Int](length=n, fill=-1)
    var nxt_p = Raw(nxt.unsafe_ptr())
    # `seen[s] == stamp`: s is on the chain being grown.
    var seen = List[Int](length=n, fill=0)
    var seen_p = Raw(seen.unsafe_ptr())
    var stamp = 0
    for pi in range(4):
        var probe = Int(LADDER_PROBES[pi])
        # Comptime only: compiled natively (Mojo 1.3.0), a 64- or 256-lane
        # `SIMD[DType.bool, N]` read back out of a List is all-False. Store
        # `pack_bits` words instead before running this at runtime.
        var cls = List[SIMD[DType.bool, 256]]()
        for s in range(n):
            var row = rows.unsafe_offset(s * 256).unsafe_load[width=256]()
            var t = Int(row[probe])
            nxt_p[unsafe_offset=s] = t
            cls.append(row.eq(SIMD[DType.int64, 256](Int64(t))))
        # A link s -> nxt[s] continues a chain through t when t is a
        # free plain state leaving on the same class.
        var linked = List[Bool](length=n, fill=False)
        var linked_p = Raw(linked.unsafe_ptr())
        for s in range(n):
            var t = nxt_p[unsafe_offset=s]
            if (
                ok_p[unsafe_offset=s]
                and at_p[unsafe_offset=s] < 0
                and t >= 0
                and t != s
                and ok_p[unsafe_offset=t]
                and at_p[unsafe_offset=t] < 0
                and cls[s].eq(cls[t]).reduce_and()
            ):
                linked_p[unsafe_offset=t] = True
        for s0 in range(n):
            if (
                not ok_p[unsafe_offset=s0]
                or at_p[unsafe_offset=s0] >= 0
                or linked_p[unsafe_offset=s0]
            ):
                continue
            var chain = List[Int]()
            chain.append(s0)
            stamp += 1
            seen_p[unsafe_offset=s0] = stamp
            var cur = s0
            while len(chain) < 255:
                var t = nxt_p[unsafe_offset=cur]
                if (
                    t < 0
                    or t == cur
                    or seen_p[unsafe_offset=t] == stamp
                    or not ok_p[unsafe_offset=t]
                    or at_p[unsafe_offset=t] >= 0
                    or not cls[cur].eq(cls[t]).reduce_and()
                ):
                    break
                chain.append(t)
                seen_p[unsafe_offset=t] = stamp
                cur = t
            if len(chain) < LADDER_MIN:
                continue
            var c = len(res.chains)
            for i in range(len(chain)):
                at_p[unsafe_offset=chain[i]] = (c << 8) | i
            var exits = List[Int]()
            for b in range(256):
                if not cls[s0][b]:
                    exits.append(b)
            chain.append(nxt_p[unsafe_offset=cur])
            res.chains.append(chain^)
            res.exits.append(exits^)
    return res^


def _ladder_offset(lad: EdfaLadders, c: Int) -> Int:
    """Comptime: chain `c`'s first cell after the `at` block of
    `edfa_ladder_bytes`."""
    var off = 0
    for i in range(c):
        off += len(lad.chains[i])
    return off


def edfa_ladder_bytes(d: EagerDFA) -> String:
    """Comptime: the ladders as Int16 static data — `at` (num_states
    entries), then each chain's members and end state in order."""
    var lad = edfa_ladders(d)
    var cells = List[Int]()
    for v in lad.at:
        cells.append(v)
    for ch in lad.chains:
        for v in ch:
            cells.append(v)
    var out = filled_string(len(cells) * 2, 0)
    var p = out.unsafe_ptr_mut()
    for i in range(len(cells)):
        Pointer(to=p[unsafe_offset=i * 2]).unsafe_bitcast[Int16]().unsafe_store(
            Int16(cells[i])
        )
    return out^


def _edfa_accel_beyond(d: EagerDFA, stops: SIMD[DType.int32, 4]) -> Bool:
    """Comptime: does the table accelerate some state a walk with these
    `stops` can dwell in? A stop state ends the walk before its skip
    would run, so a table whose only accelerated states are its stops
    walks on the plain loop. Ladders (`edfa_ladders`) count: they run
    in the accelerated loop too."""
    return _edfa_skips_beyond(d, stops) or len(edfa_ladders(d).chains) > 0


def _edfa_skips_beyond(d: EagerDFA, stops: SIMD[DType.int32, 4]) -> Bool:
    """Comptime: `_edfa_accel_beyond` without the ladders."""
    if len(d.region_states) > 0:
        return True
    for s in d.accel.states:
        if not stops.eq(Int32(s)).reduce_or():
            return True
    for s in d.accel.nib_states:
        if not stops.eq(Int32(s)).reduce_or():
            return True
    return False


def _edfa_has_accel(d: EagerDFA) -> Bool:
    """Comptime: does any state carry acceleration data?"""
    return d.accel.any() or len(d.region_states) >= 2


def _start_run_skip_idx(d: EagerDFA) -> Int:
    """Comptime: index into accel.nib_* of a self-looping nib-accel state
    `S1` such that the mid-line start state (`start_other`, `S0`)
    transitions to `S1` on *every* byte that `S1` self-loops on — else -1.

    That is the `[class]+…` shape: `S0` consumes the first class byte into
    `S1`, which then loops on the rest. Under it, a failed match attempt
    at `pos` during search consumed a maximal run `[pos, run_end)` and
    every later start within the run reaches `run_end` in the same state
    `S1`, hence the same (failed) continuation — so search can skip the
    whole run instead of retrying at each position. `match_at` returning
    -1 already implies `S0` is not a match state, so no separate guard is
    needed. Restricted to the `start_other` context (all candidates but
    the first and post-newline ones) to keep the runtime check to a
    single comparison.
    """
    if d.any_wb or d.start_other_word != d.start_other:
        # A start inside a class run is then in the after-word context,
        # a different start state: the run-skip argument does not hold.
        return -1
    var s0 = d.start_other
    # Rows as 256-lane vectors: one load + a few lane-wise compares per
    # state instead of 512 List element reads (~50 us each).
    var row0 = (
        Pointer(to=d.table[s0 * 256])
        .unsafe_bitcast[Int64]()
        .unsafe_load[width=256]()
    )
    for i in range(len(d.accel.nib_states)):
        var s1 = d.accel.nib_states[i]
        var row1 = (
            Pointer(to=d.table[s1 * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        var s1v = SIMD[DType.int64, 256](s1)
        var loops = row1.eq(s1v)  # bytes that self-loop in S1
        var enters = row0.eq(s1v)  # bytes on which S0 enters S1
        var any_loop = loops.reduce_or()
        var uniform = not (loops & ~enters).reduce_or()
        # Soundness requires every skipped start to be in the start_other
        # context. If '\n' self-loops in S1, a start inside the run can sit
        # right after a newline and would use start_after_nl instead — only
        # safe when the two start states coincide (a `(?m)^` alternation arm
        # makes them differ, and skipping would then miss its matches).
        var nl_ok = (
            Int(row1[Int(CHAR_NEWLINE)]) != s1
            or d.start_after_nl == d.start_other
        )
        if uniform and any_loop and nl_ok:
            return i
    return -1


def _pivot_prefilter(d: EagerDFA) -> Tuple[Int, Int]:
    """Comptime: (accel.nib_* index of S1, pivot byte P) enabling the
    pivot-anchored search prefilter, or (-1, -1).

    Qualifying shape — the `[class]+ P …` family (e.g. an email regex's
    `[ident]+@…`): S1 is the run-skip state (uniform start entry plus the
    '\\n' guard, see _start_run_skip_idx); S1 is entered ONLY from the
    start contexts and only on its own self-loop bytes, and no transition
    leads back into those start states (so a backward self-loop-byte run
    from a pivot recovers exactly the possible match starts); some byte
    P's only live transition in the whole table leaves
    S1 (so every P consumption happens in state S1); and no accepting
    state is reachable from any start context without consuming P (so
    matches cannot avoid the pivot).

    Search then hops between P occurrences with simd_find_byte, extends
    backward over the self-loop set, and attempts ONE anchored match per
    occurrence: all other starts inside the run reach the pivot in the
    same state S1 and fail identically (the run-skip argument).
    """
    var rs = _start_run_skip_idx(d)
    if rs < 0:
        return (-1, -1)
    var s1 = d.accel.nib_states[rs]
    var n = d.num_states
    # Rows as 256-lane vectors throughout: the cell-by-cell form read the
    # whole table several times over at ~50 us per List element.
    var s1v = SIMD[DType.int64, 256](s1)
    var zero = SIMD[DType.int64, 256](0)
    var one = SIMD[DType.int64, 256](1)
    var row1 = (
        Pointer(to=d.table[s1 * 256])
        .unsafe_bitcast[Int64]()
        .unsafe_load[width=256]()
    )
    var loops1 = row1.eq(s1v)

    # In-edges of S1: only from start contexts, only on self-loop bytes.
    # `live` counts the live entries per column for the pivot search.
    var live = zero
    var entering = List[Int]()
    for s in range(n):
        var row = (
            Pointer(to=d.table[s * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        live += row.ge(zero).select(one, zero)
        if s == s1:
            continue
        var enters = row.eq(s1v)
        if not enters.reduce_or():
            continue
        var is_start = (
            s == d.start_at_0 or s == d.start_after_nl or s == d.start_other
        )
        if not is_start:
            return (-1, -1)
        if (enters & ~loops1).reduce_or():
            return (-1, -1)  # start enters S1 on a non-loop byte
        entering.append(s)

    # Pivot byte: the only live P-column entry is from S1, leaving S1.
    # Among qualifying bytes prefer the statistically rarest (background
    # frequency): fewer occurrences means fewer candidate attempts.
    var ranks = PROBE_RANKS
    var pivot = -1
    var best_rank = 1_000_000
    var alone = pack_bits[dtype=DType.uint64, width=4](
        row1.ge(zero) & ~loops1 & live.eq(one)
    )
    for w in range(4):
        var bits = alone[w]
        while bits != 0:
            var b = w * 64 + Int(count_trailing_zeros(bits))
            bits &= bits - 1
            var rank = Int(ranks[b])
            if rank < best_rank:
                best_rank = rank
                pivot = b
    if pivot < 0:
        return (-1, -1)

    # The start states that enter S1 must be where the walk BEGAN: nothing
    # may lead back into them. `(?:\w+,)*\w+;` returns to its start state on
    # `,`, so the match of "a,b;" reaches the pivot through S0 → S1 → S0
    # → S1 and starts two runs before it — a backward run from the pivot
    # found "b;". With no way back, every path to the pivot is the start
    # state, one loop byte into S1, then S1's self-loop.
    for e in entering:
        var ev = SIMD[DType.int64, 256](e)
        for s in range(n):
            var row = (
                Pointer(to=d.table[s * 256])
                .unsafe_bitcast[Int64]()
                .unsafe_load[width=256]()
            )
            if row.eq(ev).reduce_or():
                return (-1, -1)

    # No accept reachable without consuming the pivot (match ids and any
    # EOL-flagged state both count as accepting-capable).
    var reach = List[Bool](fill=False, length=n)
    var stack: List[Int] = [d.start_at_0, d.start_after_nl, d.start_other]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or reach[s]:
            continue
        reach[s] = True
        if s < d.num_match_states or d.flags[s] != 0:
            return (-1, -1)
        var row = (
            Pointer(to=d.table[s * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        # Push each distinct target once (a bitset over state ids), not
        # one append per byte.
        var seen = SIMD[DType.uint64, 64](0)
        for b in range(256):
            if b == pivot:
                continue
            var t = Int(row[b])
            if t < 0:
                continue
            var w = t >> 6
            var bit = UInt64(1) << UInt64(t & 63)
            if (seen[w] & bit) == 0:
                seen[w] |= bit
                stack.append(t)
    return (rs, pivot)


def _pivot_forced_chain(d: EagerDFA, pv: Tuple[Int, Int]) -> List[Int]:
    """Comptime: bytes provably forced right after the pivot — from the
    pivot's target state, follow states that have exactly ONE live
    transition byte and no accept capability (capped at 4).

    A match consuming the pivot must consume these bytes next or die, so
    a candidate whose following input differs is rejected with a couple
    of compares instead of a backward extension + anchored attempt. For
    `[a-z]+://…` the chain is "//": on colon-dense text (timestamps),
    that guts the false-candidate cost."""
    var chain = List[Int]()
    if pv[0] < 0:
        return chain^
    var s1 = d.accel.nib_states[pv[0]]
    var cur = d.table[s1 * 256 + pv[1]]
    var cap = 4
    while cap > 0 and cur >= 0:
        if cur < d.num_match_states or d.flags[cur] != 0:
            break  # accept-capable: nothing further is forced
        var row = (
            Pointer(to=d.table[cur * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        var only = -1
        var count = 0
        for b in range(256):
            if Int(row[b]) >= 0:
                count += 1
                only = b
                if count > 1:
                    break
        if count != 1:
            break
        chain.append(only)
        cur = Int(row[only])
        cap -= 1
    return chain^


# Bytes walked between dead-state checks on the plain Sheng full-match
# loop. Bounds the wasted shuffles after an early death while keeping the
# vector->scalar state extract off the per-byte path.
comptime _SHENG_DEAD_CHECK_STRIDE = 64


@always_inline
def _edfa_full_match_impl[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    accel: Bool,
    cap: Int,
](input: Span[Byte, origin]) -> Bool:
    """Anchored full match. `cap == 0` steps the eager table (`table` from
    `table_bytes`); a Sheng tier `cap` steps by one shuffle over the
    mask table `table` (`sheng_masks_str`, sheng.mojo), dead state
    `d.num_states`."""
    # `table` / `flags` are comptime constants; `materialize` binds them to
    # the constant data emitted in the binary (no copy) so the walk can
    # index them.
    comptime dt = edfa_id_dtype(d.num_states)
    var tbl = table.ptr().unsafe_bitcast[Scalar[dt]]()
    var flg = materialize[flags]()
    var cur = d.start_at_0
    var cur_vec = _ShuffleIndex(UInt8(cur))  # Sheng state (cap > 0 only)
    var pos = 0
    var input_len = len(input)
    comptime if cap > 0 and not accel:
        # The dead-state early exit is only an optimization (the dead
        # state self-loops), so the vector->scalar extract runs once per
        # stride instead of per byte — the per-byte loop is then just the
        # load+shuffle dependency chain.
        while pos < input_len:
            var chunk_end = min(pos + _SHENG_DEAD_CHECK_STRIDE, input_len)
            while pos < chunk_end:
                cur_vec = _sheng_step[cap](
                    table, input.unsafe_get(pos), cur_vec
                )
                pos += 1
            cur = Int(cur_vec[0])
            if cur == d.num_states:
                return False
    else:
        while pos < input_len:
            comptime if accel:
                var unused = -1
                pos = _edfa_accel_skip[d=d](input, cur, pos, unused)
                comptime if _edfa_has_region(d):
                    var before = cur
                    pos = _edfa_region_skip[d=d](input, cur, pos)
                    comptime if cap > 0:
                        if cur != before:
                            cur_vec = _ShuffleIndex(UInt8(cur))
                if pos >= input_len:
                    break
            comptime if cap > 0:
                cur_vec = _sheng_step[cap](
                    table, input.unsafe_get(pos), cur_vec
                )
                cur = Int(cur_vec[0])
                if cur == d.num_states:
                    return False
            else:
                var nxt = Int(
                    tbl[unsafe_offset=cur * 256 + Int(input.unsafe_get(pos))]
                )
                if nxt < 0:
                    return False
                cur = nxt
            pos += 1
    comptime if d.any_eol_end:
        return (
            cur < d.num_match_states
            or (flg.unsafe_get(cur) & EDFA_EOL_AT_END) != 0
        )
    else:
        return cur < d.num_match_states


@always_inline
def edfa_full_match[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin]) -> Bool:
    """Anchored full match.

    Dispatches once per walk between an accelerated and a plain loop:
    inputs too short for a vector chunk take the plain loop and pay no
    per-byte acceleration checks at all.
    """
    comptime if _edfa_has_accel(d):
        comptime W = simd_width_of[DType.uint8]()
        if len(input) >= W:
            return _edfa_full_match_impl[
                d=d, table=table, flags=flags, accel=True, cap=0
            ](input)
    return _edfa_full_match_impl[
        d=d, table=table, flags=flags, accel=False, cap=0
    ](input)


def _edfa_start_bytes(after_nl: Int, after_word: Int, other: Int) -> String:
    """Comptime: for every byte `b`, the id of the state a walk starts in
    right after `b` — 256 UInt8 ids (they fit: EDFA_STATE_CAP)."""
    comptime V = SIMD[DType.int32, 256]
    var b = ramp[DType.int32, 256]()
    var lower = b.ge(V(ord("a"))) & b.le(V(ord("z")))
    var upper = b.ge(V(ord("A"))) & b.le(V(ord("Z")))
    var digit = b.ge(V(ord("0"))) & b.le(V(ord("9")))
    var word = lower | upper | digit | b.eq(V(ord("_")))
    var ids = word.select(V(after_word), V(other))
    ids = b.eq(V(Int(CHAR_NEWLINE))).select(V(after_nl), ids)
    var out = String(unsafe_uninit_length=256)
    Pointer(to=out.unsafe_ptr_mut()[unsafe_offset=0]).unsafe_store(
        ids.cast[DType.uint8]()
    )
    return out^


@always_inline
def _edfa_start_after[d: EagerDFA](prev: Byte) -> Int:
    """The state a walk of `d` starts in at a position > 0 whose previous
    byte is `prev`: after a newline, after a word byte, after anything
    else. One load from a 256-byte table when those differ (a `\\b` or
    `(?m)^` pattern) — the classification it replaces, a newline compare
    and four range tests, ran on every restart-stop check of the walk
    (`_edfa_is_fresh_start`) — and the constant when they do not."""
    comptime if (
        d.start_after_nl == d.start_other
        and d.start_other_word == d.start_other
    ):
        return d.start_other
    else:
        comptime assert d.num_states <= 256, "start ids must fit a byte"
        comptime tbl = static_bytes[
            _edfa_start_bytes(
                d.start_after_nl, d.start_other_word, d.start_other
            )
        ]()
        return Int(tbl.ptr()[unsafe_offset=Int(prev)])


@always_inline
def _edfa_is_fresh_start[
    origin: Origin, //, d: EagerDFA, stops: SIMD[DType.int32, 4]
](input: Span[Byte, origin], pos: Int, id: Int) -> Bool:
    """Is `id` — already known to be one of `stops` — the state a fresh
    walk at `pos` (> 0) would start in?

    That, not "is a start state", is what lets a walk stop and resume
    from the caller's next candidate: the resumed walk picks its start
    state from the byte before the candidate. When every context shares
    one start state the two questions are the same and this folds to
    True. When they differ (a `\\b` or `(?m)^` pattern) minimization can
    merge a state with a LIVE thread into the start state of another
    context: in `\\ba*c` the state after the `a` of " ac" is equivalent
    to the after-non-word start (both step to the match on `c`, loop on
    `a`), so the walk sat in a "stop" one byte before the match, and the
    resumed walk — started after a word byte — could not match at all."""
    comptime same = (
        (stops[1] < 0 or stops[1] == stops[0])
        and (stops[2] < 0 or stops[2] == stops[0])
        and (stops[3] < 0 or stops[3] == stops[0])
    )
    comptime if same:
        return True
    else:
        return id == _edfa_start_after[d](input.unsafe_get(pos - 1))


@always_inline
def _edfa_walk_impl[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    accel: Bool,
    cap: Int,
    stops: SIMD[DType.int32, 4] = SIMD[DType.int32, 4](-1),
    earliest: Bool = False,
](input: Span[Byte, origin], start: Int, mut accel_ok: Bool) -> Int:
    """The walk behind `edfa_match_at` / `sheng_match_at`; `cap` picks the
    transition mechanism as in `_edfa_full_match_impl`. `accel_ok` comes
    back False when the walk found its acceleration not paying (see
    `_edfa_walk_from`)."""
    var cur: Int
    if start == 0:
        cur = d.start_at_0
    else:
        cur = _edfa_start_after[d](input.unsafe_get(start - 1))
    var last_match = -1
    if cur < d.num_match_states:
        last_match = start
        comptime if earliest:
            return start
    return _edfa_walk_from[
        d=d,
        table=table,
        flags=flags,
        accel=accel,
        cap=cap,
        stops=stops,
        earliest=earliest,
    ](input, start, cur, last_match, accel_ok)


# Premultiplied walk table (`edfa_pm_bytes`): each entry is the target
# row's BYTE offset, `id << EDFA_PM_SHIFT` (256 UInt16 entries per row),
# and EDFA_PM_DEAD for a dead transition. The walker forms `row(byte) +
# state` as one register-offset load, the byte half computed ahead from
# the input alone, so the state chain is a bare load — not a shift-add
# then a load (measured 1.5x on the lazy walker, which does the same).
comptime EDFA_PM_SHIFT = 9
comptime EDFA_PM_DEAD = 0xFFFF


def edfa_pm_bytes(d: EagerDFA) -> String:
    """Comptime: `d`'s transitions as the premultiplied walk table, one
    256-lane vector op per row. Only for `d.num_states <= 128`, where
    every offset fits UInt16 below EDFA_PM_DEAD."""
    var out = filled_string(d.num_states * 512, 0xFF)
    var p = out.unsafe_ptr_mut()
    var zero = SIMD[DType.int64, 256](0)
    var dead = SIMD[DType.int64, 256](EDFA_PM_DEAD)
    for s in range(d.num_states):
        var row = (
            Pointer(to=d.table[s * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        var v = row.lt(zero).select(dead, row << EDFA_PM_SHIFT)
        Pointer(to=p[unsafe_offset=s * 512]).unsafe_bitcast[
            UInt16
        ]().unsafe_store(v.cast[DType.uint16]())
    return out^


@always_inline
def _edfa_walk_from[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    accel: Bool,
    cap: Int,
    stops: SIMD[DType.int32, 4] = SIMD[DType.int32, 4](-1),
    window: Int = 0,
    earliest: Bool = False,
](
    input: Span[Byte, origin],
    start: Int,
    start_state: Int,
    match0: Int,
    mut accel_ok: Bool,
) -> Int:
    """`_edfa_walk_impl`'s loop from any (position, state, last match).

    The accelerated form is adaptive: once ACCEL_PROBATION visits to skip
    states have averaged under ACCEL_MIN_AVG bytes, it leaves its loop
    (phase 0) for the plain one (phase 1) — a separate loop, since even a
    disabled skip path in the same loop body measured 2x on the table
    steps. One function, both loops unrolled from one body: calling the
    plain instantiation instead read garbage flags when inlined under
    -D ASSERT=all, and a shared out-of-line-shaped step helper measured
    1.6x on the table walk.

    The table walk (`cap == 0`) runs on the premultiplied table
    (`edfa_pm_bytes`): `cur` then holds the state's row offset, and
    `cur >> SH` its id wherever an id is needed off the state chain.

    `window > 0` walks at most that many bytes: a walk without a match
    then answers `-2 - pos`, `pos` being where it died (or the input's
    end), and one still alive at the window's edge EDFA_UNDECIDED.

    `earliest` returns the first match end the walk meets, not the last:
    `is_match`'s question. Sound because a leftmost-first table drops the
    threads below a MATCH and nothing before one, and because no skip can
    pass over a match: a state that is one only before some bytes is
    never accelerated, and the region members and ladder rungs are plain
    states. The caller answers for a match at `start` itself."""
    comptime pm = cap == 0 and d.num_states <= 128
    comptime SH = EDFA_PM_SHIFT if pm else 0
    comptime dt = edfa_id_dtype(d.num_states)
    var tbl = table.ptr().unsafe_bitcast[Scalar[dt]]()
    var flg = materialize[flags]()
    var cur = start_state << SH
    var cur_vec = _ShuffleIndex(UInt8(start_state))  # Sheng (cap > 0)
    var last_match = match0
    var pos = start
    var input_len = len(input)
    comptime if window > 0:
        input_len = min(input_len, start + window)
    var skips = 0
    var skipped = 0
    var lad_on = True
    var lad_visits = 0
    var lad_skipped = 0
    comptime PM = static_bytes[edfa_pm_bytes(d) if pm else String()]()
    var pmb = PM.ptr()
    comptime LAD = edfa_ladders(d) if accel else EdfaLadders(
        List[Int](), List[List[Int]](), List[List[Int]]()
    )
    comptime LADN = len(LAD.chains)
    comptime LADT = static_bytes[
        edfa_ladder_bytes(d) if LADN > 0 else String()
    ]()
    var ladp = LADT.ptr().unsafe_bitcast[Int16]()
    comptime for phase in range(2):
        comptime if phase == 1 or accel:
            while pos < input_len:
                comptime if phase == 0:
                    var p0 = pos
                    var id = cur >> SH
                    var counted = _edfa_skip_state[d](id)
                    # `earliest`: a state with nothing to skip goes straight
                    # to its table step.
                    if not earliest or counted or LADN > 0:
                        pos = _edfa_accel_skip[d=d](input, id, pos, last_match)
                        comptime if _edfa_has_region(d):
                            var before = id
                            pos = _edfa_region_skip[d=d](input, id, pos)
                            if id != before:
                                cur = id << SH
                                comptime if cap > 0:
                                    cur_vec = _ShuffleIndex(UInt8(id))
                        comptime if LADN > 0:
                            # A ladder member: scan for the run's next exit
                            # byte within the rungs left, land on the rung
                            # (or the chain's end) it leaves from.
                            var lp = Int(
                                ladp[unsafe_offset=id]
                            ) if lad_on else -1
                            if lp >= 0:
                                lad_visits += 1
                                lad_skipped -= pos
                                var lidx = lp & 0xFF
                                comptime base = d.num_states
                                comptime for c in range(LADN):
                                    if (lp >> 8) == c:
                                        comptime off = base + _ladder_offset(
                                            LAD, c
                                        )
                                        comptime L = len(LAD.chains[c]) - 1
                                        comptime km = build_class_masks(
                                            LAD.exits[c]
                                        )
                                        var lim = min(
                                            pos + (L - lidx), input_len
                                        )
                                        var q = find_in_class[
                                            kind=km[0], t0=km[1], t1=km[2]
                                        ](span_cut(input, 0, lim), pos)
                                        if q > pos:
                                            var nid = Int(
                                                ladp[
                                                    unsafe_offset=off
                                                    + lidx
                                                    + (q - pos)
                                                ]
                                            )
                                            pos = q
                                            if nid < 0:
                                                comptime if window > 0:
                                                    if last_match < 0:
                                                        return -2 - pos
                                                return last_match
                                            cur = nid << SH
                                            comptime if cap > 0:
                                                cur_vec = _ShuffleIndex(
                                                    UInt8(nid)
                                                )
                                            if nid < d.num_match_states:
                                                last_match = pos
                                                comptime if earliest:
                                                    return pos
                                            comptime if stops[0] >= 0:
                                                if last_match < 0:
                                                    var lad_stop = False
                                                    comptime for k in range(4):
                                                        comptime if stops[
                                                            k
                                                        ] >= 0:
                                                            if nid == Int(
                                                                stops[k]
                                                            ):
                                                                lad_stop = True
                                                    if lad_stop and _edfa_is_fresh_start[
                                                        d=d, stops=stops
                                                    ](
                                                        input, pos, nid
                                                    ):
                                                        return -2 - pos
                                lad_skipped += pos
                                if (
                                    lad_visits >= ACCEL_PROBATION
                                    and lad_skipped
                                    < lad_visits * LADDER_MIN_AVG
                                ):
                                    lad_on = False
                        if counted:
                            skips += 1
                            skipped += pos - p0
                            if (
                                skips >= ACCEL_PROBATION
                                and skipped < skips * ACCEL_MIN_AVG
                            ):
                                # Tell a caller that walks again (a findall's
                                # next match) to start on the plain loop.
                                accel_ok = False
                                break
                    if pos >= input_len:
                        break
                var b = input.unsafe_get(pos)
                comptime if d.any_eol_nl:
                    if (
                        b == CHAR_NEWLINE
                        and (flg.unsafe_get(cur >> SH) & EDFA_EOL_AT_NEWLINE)
                        != 0
                    ):
                        last_match = pos
                        comptime if earliest:
                            return pos
                comptime if d.any_wb:
                    # A pending word anchor resolves against this byte: the
                    # state is a match end here iff the byte's class agrees.
                    # Such states occupy one id range (see num_cond_states).
                    var id = cur >> SH
                    if UInt(id - d.num_match_states) < UInt(d.num_cond_states):
                        var f = flg.unsafe_get(id)
                        if ((f & EDFA_MATCH_IF_WORD) != 0) == is_word_byte(b):
                            last_match = pos
                            comptime if earliest:
                                return pos
                # Died mid-input: EOL-at-end flags don't apply.
                comptime if cap > 0:
                    cur_vec = _sheng_step[cap](table, b, cur_vec)
                    cur = Int(cur_vec[0])
                    if cur == d.num_states:
                        comptime if window > 0:
                            if last_match < 0:
                                return -2 - pos
                        return last_match
                elif pm:
                    var nxt = Int(
                        pmb.unsafe_offset((Int(b) << 1) + cur).unsafe_bitcast[
                            UInt16
                        ]()[]
                    )
                    if nxt == EDFA_PM_DEAD:
                        comptime if window > 0:
                            if last_match < 0:
                                return -2 - pos
                        return last_match
                    cur = nxt
                else:
                    var nxt = Int(tbl[unsafe_offset=cur * 256 + Int(b)])
                    if nxt < 0:
                        comptime if window > 0:
                            if last_match < 0:
                                return -2 - pos
                        return last_match
                    cur = nxt
                pos += 1
                if cur < (d.num_match_states << SH):
                    last_match = pos
                    comptime if earliest:
                        return pos
                comptime if stops[0] >= 0:
                    # Back in a bare restart state with nothing matched: no
                    # thread is live, so the caller's prefilter may jump
                    # ahead.
                    if last_match < 0:
                        var at_stop = False
                        comptime for k in range(4):
                            comptime if stops[k] >= 0:
                                if cur == Int(stops[k]) << SH:
                                    at_stop = True
                        if at_stop and _edfa_is_fresh_start[d=d, stops=stops](
                            input, pos, cur >> SH
                        ):
                            return -2 - pos
    comptime if window > 0:
        if input_len < len(input):
            return EDFA_UNDECIDED
    comptime if d.any_eol_end:
        if (flg.unsafe_get(cur >> SH) & EDFA_EOL_AT_END) != 0:
            last_match = pos
    comptime if window > 0:
        if last_match < 0:
            return -2 - pos
    return last_match


@always_inline
def edfa_anchored_probe[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    earliest: Bool = False,
](input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
    """`edfa_match_at` over the classic table (plain loop) that also says
    where the walk stopped: (leftmost-longest end or -1, stop position).
    The reverse-inner prefilter's forward check — a failed probe's stop
    is a floor for the next candidate (Rust regex's `min_pre_start`),
    which keeps a run of failed probes from rescanning the same bytes.
    `earliest` stops at the first match end (`_edfa_walk_from`)."""
    comptime dt = edfa_id_dtype(d.num_states)
    var tbl = table.ptr().unsafe_bitcast[Scalar[dt]]()
    var flg = materialize[flags]()
    var cur: Int
    if start == 0:
        cur = d.start_at_0
    else:
        cur = _edfa_start_after[d](input.unsafe_get(start - 1))
    var last_match = -1
    if cur < d.num_match_states:
        last_match = start
        comptime if earliest:
            return (start, start)
    var pos = start
    var input_len = len(input)
    while pos < input_len:
        var b = input.unsafe_get(pos)
        comptime if d.any_eol_nl:
            if (
                b == CHAR_NEWLINE
                and (flg.unsafe_get(cur) & EDFA_EOL_AT_NEWLINE) != 0
            ):
                last_match = pos
                comptime if earliest:
                    return (pos, pos)
        comptime if d.any_wb:
            if UInt(cur - d.num_match_states) < UInt(d.num_cond_states):
                var f = flg.unsafe_get(cur)
                if ((f & EDFA_MATCH_IF_WORD) != 0) == is_word_byte(b):
                    last_match = pos
                    comptime if earliest:
                        return (pos, pos)
        var nxt = Int(tbl[unsafe_offset=cur * 256 + Int(b)])
        if nxt < 0:
            return (last_match, pos)
        cur = nxt
        pos += 1
        if cur < d.num_match_states:
            last_match = pos
            comptime if earliest:
                return (pos, pos)
    comptime if d.any_eol_end:
        if (flg.unsafe_get(cur) & EDFA_EOL_AT_END) != 0:
            last_match = pos
    return (last_match, pos)


# `edfa_attempt_at`: the walk was still alive at the end of its window.
comptime EDFA_UNDECIDED = Int.min


@always_inline
def edfa_attempt_at[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    cap: Int,
    window: Int,
    earliest: Bool = False,
](input: Span[Byte, origin], start: Int) -> Int:
    """`edfa_match_at` for a speculative anchored attempt: at most
    `window` bytes, on the plain loop. The match end; `-2 - stop` when
    nothing matches at `start`, `stop` being where the walk ended; or
    EDFA_UNDECIDED. `earliest`: the end of the shortest match will do."""
    var cur = d.start_at_0
    if start > 0:
        cur = _edfa_start_after[d](input.unsafe_get(start - 1))
    var accel_ok = False
    return _edfa_walk_from[
        d=d,
        table=table,
        flags=flags,
        accel=False,
        cap=cap,
        window=window,
        earliest=earliest,
    ](
        input,
        start,
        cur,
        start if cur < d.num_match_states else -1,
        accel_ok,
    )


@always_inline
def edfa_match_at[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    cap: Int = 0,
](input: Span[Byte, origin], start: Int) -> Int:
    """Table walk from `start` in the DFA's own start states (position 0
    / after '\n' / mid-line after a non-word byte / mid-line after a word
    byte — the last two coincide unless a word anchor is live at the
    start), returning the last position where a match state (or a
    resolving EOL / word-boundary flag) was observed, or -1.

    What that position MEANS depends on the table: over the classic
    subset construction it is the leftmost-longest end of a match
    anchored at `start`; over a leftmost-first
    table (static_lfdfa.mojo), whose start states are the unanchored
    ones, it is Python's leftmost-first end of the first match at or
    after `start`.

    `cap > 0` walks the Sheng masks instead (`table` is then
    `sheng_masks_str`; see `sheng_match_at`).

    Dispatches once per walk between an accelerated and a plain loop:
    walks that can never reach a full vector chunk take the plain loop
    and pay no per-byte acceleration checks at all.
    """
    var accel_ok = True
    return edfa_match_at_adaptive[d=d, table=table, flags=flags, cap=cap](
        input, start, accel_ok
    )


@always_inline
def edfa_match_at_adaptive[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    cap: Int = 0,
    stops: SIMD[DType.int32, 4] = SIMD[DType.int32, 4](-1),
    earliest: Bool = False,
](input: Span[Byte, origin], start: Int, mut accel_ok: Bool) -> Int:
    """`edfa_match_at` for a caller that walks repeatedly (a search verb's
    loop): `accel_ok` False skips straight to the plain loop, and the walk
    clears it when its acceleration stops paying (ACCEL_PROBATION).

    With `stops` (the table's bare restart states, -1 padded) a walk that
    returns to one of them before any match stops and answers `-2 - pos`,
    so the caller can resume from its prefilter's next candidate.

    `earliest`: the first match end met, see `_edfa_walk_from`."""
    comptime if _edfa_accel_beyond(d, stops):
        var worth = accel_class_worth_trying(len(input) - start)
        comptime if _edfa_exit_skips_beyond(d, stops):
            worth = accel_worth_trying(len(input), len(input) - start)
        if accel_ok and worth:
            return _edfa_walk_impl[
                d=d,
                table=table,
                flags=flags,
                accel=True,
                cap=cap,
                stops=stops,
                earliest=earliest,
            ](input, start, accel_ok)
    return _edfa_walk_impl[
        d=d,
        table=table,
        flags=flags,
        accel=False,
        cap=cap,
        stops=stops,
        earliest=earliest,
    ](input, start, accel_ok)


@always_inline
def edfa_earliest_probe[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    table: StringLiteral,
    flags: Array[UInt8, ns],
    cap: Int = 0,
](input: Span[Byte, origin], start: Int) -> Int:
    """`edfa_anchored_probe` for a caller that only asks whether a match
    starts at `start`: the first match end the classic table meets there,
    or `-2 - stop`, `stop` being where the walk died (or the input's end).
    With the table's vector skips, where it has any."""
    comptime WHOLE = 1 << 62
    var cur = d.start_at_0
    if start > 0:
        cur = _edfa_start_after[d](input.unsafe_get(start - 1))
    if cur < d.num_match_states:
        return start
    var accel_ok = True
    comptime if _edfa_has_accel(d):
        var left = len(input) - start
        if accel_worth_trying(len(input), left):
            return _edfa_walk_from[
                d=d,
                table=table,
                flags=flags,
                accel=True,
                cap=cap,
                window=WHOLE,
                earliest=True,
            ](input, start, cur, -1, accel_ok)
    return _edfa_walk_from[
        d=d,
        table=table,
        flags=flags,
        accel=False,
        cap=cap,
        window=WHOLE,
        earliest=True,
    ](input, start, cur, -1, accel_ok)


# Bytes of the class run before a pivot that are walked back one at a time
# before `rfind_in_class` takes the rest.
comptime PIVOT_BACK_SCALAR = 32


@always_inline
def pivot_first_candidate[
    origin: Origin, //, d: EagerDFA
](input: Span[Byte, origin], start: Int) -> Int:
    """The start of `pivot_first_run`'s run."""
    return pivot_first_run[d](input, start)[0]


# After so many pivots without a run in front the two are looked for together:
# the full stops of prose, for `\\d+\\.\\d+`.
comptime PIVOT_BARE = 2
# But for no more than so many bytes: a rare pivot (`@` in code) is found
# faster alone.
comptime PIVOT_SPAN = 2048


@no_inline
def _find_behind_run[
    origin: Origin,
    //,
    pivot: UInt8,
    kind: AccelKind,
    t0: _NibbleTable,
    t1: _NibbleTable,
](input: Span[Byte, origin], start: Int) -> Int:
    """The first `pivot` from `start` >= 1 on behind a byte that is not in the
    encoded stop set, or -1."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = Pointer(input.unsafe_ptr())
    var n = len(input)

    @always_inline
    def hits(pos: Int) {ptr} -> UInt64:
        var out = _class_hit[kind=kind, t0=t0, t1=t1](
            ptr.unsafe_offset(pos - 1).unsafe_load[width=W]()
        )
        var here = ptr.unsafe_offset(pos).unsafe_load[width=W]().eq(pivot)
        return lane_bits(here & ~out)

    var pos = start
    while pos + W <= n:
        var bits = hits(pos)
        if bits != 0:
            return pos + first_lane_index(bits)
        pos += W
    if pos < n and n > W:
        # The rest as one more vector, without the lanes in front of `pos`.
        var base = n - W
        var bits = hits(base) & lane_bits(
            iota[DType.uint8, W]().ge(UInt8(pos - base))
        )
        return base + first_lane_index(bits) if bits != 0 else -1
    while pos < n:
        if input.unsafe_get(pos) == pivot and not _class_contains[
            kind=kind, t0=t0, t1=t1
        ](input.unsafe_get(pos - 1)):
            return pos
        pos += 1
    return -1


@no_inline
def _find_pivot[
    origin: Origin,
    //,
    pivot: UInt8,
    kind: AccelKind,
    t0: _NibbleTable,
    t1: _NibbleTable,
](input: Span[Byte, origin], start: Int) -> Int:
    """`_find_behind_run` for PIVOT_SPAN bytes, and behind them the first
    `pivot` whatever is in front of it. Out of line: the loop it is called
    from is part of every search."""
    var upto = min(len(input), start + PIVOT_SPAN)
    var p = _find_behind_run[pivot=pivot, kind=kind, t0=t0, t1=t1](
        span_cut(input, 0, upto), start
    )
    if p < 0 and upto < len(input):
        return simd_find_byte(input, pivot, upto)
    return p


@always_inline
def pivot_first_run[
    origin: Origin, //, d: EagerDFA, hops: Int = 0
](input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
    """First plausible match start >= `start` under the pivot-anchored
    prefilter (the `[class]+ P …` shape, see _pivot_prefilter), and the
    pivot its run leads to; (-1, -1) when no pivot occurrence survives.

    Hops between occurrences of the pivot byte with simd_find_byte,
    rejects those whose forced chain does not follow, and extends the
    survivor backward over S1's self-loop set to the start of the class
    run. Every match from `start` onward begins at such a run start
    (the run-skip argument in _start_run_skip_idx), so an unanchored
    leftmost-first scan from the returned position finds the same match
    a scan from `start` would — minus the prefix the prefilter skipped.
    Only meaningful when `_pivot_prefilter(d)[0] >= 0`. With `hops` it gives
    up at the occurrence with that number: (p, -1), and nothing begins in
    front of `p`.
    """
    comptime pv = _pivot_prefilter(d)
    comptime assert pv[0] >= 0
    comptime pk = d.accel.nib_kind[pv[0]]
    comptime pt0 = nibble_table_from(d.accel.nib_t0, pv[0])
    comptime pt1 = nibble_table_from(d.accel.nib_t1, pv[0])
    comptime pivot_byte = UInt8(pv[1])
    comptime fchain = _pivot_forced_chain(d, pv)
    # S1 is the only state the pivot leaves. Unless it is a start state
    # itself (`\\w*=`), a pivot with no class byte before it is in no match.
    comptime s1 = d.accel.nib_states[pv[0]]
    comptime needs_run = (
        d.start_other != s1 and d.start_after_nl != s1 and d.start_at_0 != s1
    )
    var input_len = len(input)
    var ppos = start
    var left = hops
    # Pivots that had no byte of the class in front of them.
    var bare = 0
    while True:
        comptime if hops > 0:
            if left == 0:
                return (ppos, -1)
            left -= 1
        var p: Int
        if needs_run and bare >= PIVOT_BARE:
            p = _find_pivot[pivot=pivot_byte, kind=pk, t0=pt0, t1=pt1](
                input, ppos
            )
        else:
            p = simd_find_byte(input, pivot_byte, ppos)
        if p < 0:
            return (-1, -1)
        # Forced-chain rejection: bytes required right after the pivot
        # kill false candidates before the extension.
        comptime fclen = len(fchain)
        comptime if fclen > 0:
            var fok = p + 1 + fclen <= input_len
            comptime for j in range(len(fchain)):
                comptime fb = Byte(fchain[j])
                if fok:
                    fok = input.unsafe_get(p + 1 + j) == fb
            if not fok:
                ppos = p + 1
                continue
        # The accel tables encode S1's EXIT set; loop set = complement.
        # A byte at a time over an ordinary word, vectors past that.
        var s = p
        var near = max(start, p - PIVOT_BACK_SCALAR)
        while s > near and not _class_contains[kind=pk, t0=pt0, t1=pt1](
            input.unsafe_get(s - 1)
        ):
            s -= 1
        if s == near and s > start:
            s = rfind_in_class[kind=pk, t0=pt0, t1=pt1](input, s, start)
        comptime if needs_run:
            if s == p:
                ppos = p + 1
                bare += 1
                continue
        return (s, p)
