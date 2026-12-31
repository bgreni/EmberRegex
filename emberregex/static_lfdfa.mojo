"""Leftmost-first eager DFA: priority-ordered determinization at compile
time, with the unanchored restart folded in for the search-family verbs.

The classic subset construction (static_dfa.mojo) tracks which NFA states
are live and nothing else, so its walk reports the leftmost-LONGEST end;
Python's leftmost-first end then used to be recovered by re-running the
backtracker from the start the DFA found, which is also why
lazy quantifiers were kept off the DFA lane: `<.*?>` walked to the end of
the line and paid a second engine for the short answer.

This determinizer is regex-automata's instead. A DFA state is an ORDERED
list of NFA states — the threads of a Pike VM in priority order — plus a
`restart` bit, so the same members in a different order are a different
state. Priority order is the DFS order of the epsilon closure with a
SPLIT's `out1` explored before `out2` (the NFA builder puts the preferred
arm in `out1`: greedy loops carry the body there, lazy loops the exit).
When a transition's closure reaches MATCH, every lower-priority thread is
dropped — leftmost-first truncation — and the walker's "last match state
seen" then IS the leftmost-first end: anything that survives a recorded
match outranks it, so a later match correctly overrides, and nothing that
would have lost to it is left to extend the walk.

The unanchored scan comes from the `restart` bit rather than from trying
every start position: a restart state re-adds the start closure as the
LOWEST-priority threads after every byte (a later start never beats an
earlier one), and truncation clears the bit, which is what makes the scan
terminate at the leftmost-first end instead of running to end of input.
The restart-only state self-loops on every byte outside the pattern's
first-byte set, so the existing acceleration scan turns it into a SIMD
skip to the next candidate for free.

What this engine is NOT for is `Regex.match()`, which is Python's
`fullmatch` — a language-membership question that truncation gets wrong
(`a|ab` fullmatches "ab"). That verb keeps the classic table.

Identity and comptime cost. A state's ordered list lives in a SIMD
vector (`_LFList`, lane reads and writes are ~1us in the interpreter
where a List element is ~40us), the member SET in a `_StateBits` bitset,
and an order-sensitive hash in a lane vector; interning checks hash,
then bitset, then the exact vector. Per DFA state the byte classes are
grouped by which members accept them (an exact per-member bitstring per
class, renumbered before it can overflow), so the ordered successor list
is built once per distinct behaviour rather than once per class.
Continuation closures are memoized per target state in one flat pool.
"""

from std.bit import count_leading_zeros, count_trailing_zeros

from .raw import Raw, filled, ramp
from .ast import AnchorKind
from .nfa import NFA, NFAStateKind
from .static_dfa import (
    EDFA_EOL_AT_END,
    EDFA_EOL_AT_NEWLINE,
    EDFA_MATCH,
    EDFA_MATCH_IF_NONWORD,
    EDFA_MATCH_IF_WORD,
    EDFA_NO_ACCEL,
    EDFA_NFA_CAP,
    EDFA_STATE_CAP,
    EagerDFA,
    _BIT64,
    _HT_CAP,
    _HTab,
    _StateBits,
    _WB_PREV_SALT,
    _bs_set,
    _cells_fill,
    _class_bounds,
    _FlatNFA,
    _class_ranges,
    _eol_ok_bits,
    _edfa_finish,
    _ht_slot,
    _row_cells,
    _nfa_has_word_anchor,
    _wb_holds,
    _wb_normalize,
    _word_anchor_bits,
    _word_classes,
    WbMode,
)

# Lanes of a state's ordered-list vector. The last three lanes are the
# tail-kind, restart and look-behind markers, so a state holds at most
# LF_LIST_CAP - 3 threads; more than that (only the big Unicode classes get near it)
# leaves the pattern off the leftmost-first lane rather than overrunning
# the vector.
comptime LF_LIST_CAP = 512
comptime _LFList = SIMD[DType.int16, LF_LIST_CAP]
comptime _LF_TAIL_LANE = LF_LIST_CAP - 1
comptime _LF_RESTART_LANE = LF_LIST_CAP - 2
# Look-behind word class of the byte that led here (only set while a
# word anchor is pending — see build_lf_dfa).
comptime _LF_PREV_LANE = LF_LIST_CAP - 3
comptime _LF_MAX_MEMBERS = LF_LIST_CAP - 3

# Memoized closure chunk: up to _LF_CLO_ELEMS elements in lanes, the
# count in the last lane. One List read per closure instead of one per
# element; longer closures read from the flat pool.
comptime _LF_CLO_W = 64
comptime _LF_CLO_ELEMS = _LF_CLO_W - 1
comptime _LFClo = SIMD[DType.int16, _LF_CLO_W]

# Consuming members folded into a class signature word before it is
# renumbered to dense ids (8 bits suffice for <= 256 classes), so the
# 64-bit lane never overflows. Below this the word doubles as the exact
# per-member acceptance bitstring.
comptime _LF_SIG_BITS = 56


def _lf_closure(
    flat: _FlatNFA,
    seed: Int,
    at_start: Bool,
    after_newline: Bool,
    mut pool: List[Int],
    wb_mode: WbMode = WbMode.pending,
    prev_word: Bool = False,
    next_word: Bool = False,
) -> Int:
    """Ordered epsilon closure of `seed`, appended to `pool`; returns the
    number of members appended.

    DFS with `out1` explored before `out2`, so the pool order is thread
    priority. Resolves BOL kinds against the position context like
    `_flat_closure`, keeps EOL kinds as pending members, and STOPS at
    MATCH: whatever is still on the stack is lower priority than a
    thread that has already matched. Word anchors are pending members
    too (`WbMode.pending`), unless `wb_mode` is `WbMode.resolve` (an anchor's
    continuation, expanded once both neighbouring classes are known):
    then they resolve against `prev_word` / `next_word` in place.
    """
    var n = len(flat.kinds)
    var visited = _StateBits(0)
    # Pointer views and a List-as-buffer stack, as in `_flat_closure`.
    var kinds_p = Raw(flat.kinds.unsafe_ptr())
    var out1_p = Raw(flat.out1s.unsafe_ptr())
    var out2_p = Raw(flat.out2s.unsafe_ptr())
    var anchors_p = Raw(flat.anchors.unsafe_ptr())
    var stack = List[Int](fill=seed, length=4)
    var sp = Raw(stack.unsafe_ptr())
    var top = 1
    var cap = 4
    var count = 0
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
                sp[unsafe_offset=top] = out2_p[unsafe_offset=s]
                sp[unsafe_offset=top + 1] = out1_p[unsafe_offset=s]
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
                        pool.append(s)
                        count += 1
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
                                pool.append(s)
                                count += 1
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
            case .match:
                pool.append(s)
                count += 1
                break
            case _:
                pool.append(s)
                count += 1
    return count


@always_inline
def _lf_salt(pos: Int) -> UInt64:
    """Order-sensitive hash weight for list position `pos` (odd, distinct
    per position, so swapping two members always changes the sum)."""
    return UInt64(2 * pos + 1) * 0x9E3779B97F4A7C15


comptime _LF_RESTART_SALT: UInt64 = 0xC2B2AE3D27D4EB4F
comptime _LF_TAIL_SALT: UInt64 = 0x165667B19E3779F9


comptime _IOTA64 = ramp[DType.uint64, 64]()


# What a member adds to its state, looked up once per NFA state (`_member_flags`):
# the EDFA_* bits, and behind them two of the builder's own.
comptime _LF_WB = 1 << 8  # a pending word anchor
comptime _LF_CONSUMES = 1 << 9


def _member_flags(nfa: NFA, flat: _FlatNFA) -> List[Int]:
    """Comptime: for each NFA state its EDFA_* and _LF_* bits. A pending EOL
    has those of the ends at which it leads to MATCH (its continuation never
    consumes on this lane, see `_eol_ml_continuation_consumes`)."""
    var n = len(nfa.states)
    var res = filled(n, 0)
    var p = Raw(res.unsafe_ptr())
    var at_end = _StateBits(0)
    var at_nl = _StateBits(0)
    _eol_ok_bits(nfa, flat, at_end, at_nl)
    for k in range(5):
        var sets = flat.consuming_bits
        var add = _LF_CONSUMES
        if k == 1:
            sets = flat.match_bits
            add = Int(EDFA_MATCH)
        elif k == 2:
            sets = at_end
            add = Int(EDFA_EOL_AT_END)
        elif k == 3:
            sets = at_nl
            add = Int(EDFA_EOL_AT_NEWLINE)
        elif k == 4:
            sets = _word_anchor_bits(flat.kinds, flat.anchors)
            add = _LF_WB
        for l in range((n + 63) >> 6):
            var w = sets[l]
            while w != 0:
                p[unsafe_offset=64 * l + Int(count_trailing_zeros(w))] |= add
                w &= w - 1
    return res^


struct _LfStates(Movable):
    """The states found so far: the thread-derived list of each with the
    markers in its last lanes, its flags, and the scalars that its expansion
    needs again. An interned state is found through `tab` (`_HTab`)."""

    var lists: List[_LFList]
    var flags: List[Int]
    var info: List[Int]
    """Threads, the tail kind (<< 16) and the restart bit (<< 18)."""
    var tab: List[_HTab]
    var pool: List[Int]
    """Closures, one behind the other."""
    var start_at: SIMD[DType.int, 4]
    """Where the start closures begin (mid-line, behind a line feed, at the
    start of the input), how long they are, and the bits of their members."""
    var start_len: SIMD[DType.int, 4]
    var start_fl: SIMD[DType.int, 4]

    def __init__(out self):
        self.lists = List[_LFList]()
        self.flags = List[Int]()
        self.info = List[Int]()
        self.tab = List[_HTab](fill=_HTab(0), length=1)
        self.pool = List[Int]()
        self.start_at = SIMD[DType.int, 4](0)
        self.start_len = SIMD[DType.int, 4](0)
        self.start_fl = SIMD[DType.int, 4](0)

    def word_flags(
        mut self, flat: _FlatNFA, mf: List[Int], a: Int, prev_word: Bool
    ) -> Int:
        """What the pending word anchor `a` adds to a state whose look-behind
        class is `prev_word`: EDFA_MATCH_IF_WORD / _NONWORD when its
        continuation reaches MATCH under that class of the next byte, and the
        EOL flags of the continuation under a non-word one ('\\n' and the end
        of the input are non-word). Combine with `_wb_normalize`."""
        var fl = 0
        for nw in range(2):
            if not _wb_holds(flat.anchors.unsafe_get(a), prev_word, nw > 0):
                continue
            var off = len(self.pool)
            var n = _lf_closure(
                flat,
                flat.out1s.unsafe_get(a),
                False,
                False,
                self.pool,
                WbMode.resolve,
                prev_word,
                nw > 0,
            )
            var got = 0
            for k in range(off, off + n):
                got |= mf.unsafe_get(self.pool.unsafe_get(k))
            if got & Int(EDFA_MATCH) != 0:
                fl |= Int(
                    EDFA_MATCH_IF_WORD if nw > 0 else EDFA_MATCH_IF_NONWORD
                )
            if nw < 1:
                fl |= got & (Int(EDFA_EOL_AT_END) | Int(EDFA_EOL_AT_NEWLINE))
        return fl

    def intern(
        mut self,
        flat: _FlatNFA,
        mf: List[Int],
        next: Pointer[Int16, MutAnyOrigin],
        threads: Int,
        bits: Int,
        tail: Int,
        restart: Bool,
        behind_word: Bool,
    ) -> Int:
        """The id of the state whose `threads` members are the first cells of `next`, or -1
        where it would be one too many. `bits` are those of its members and of
        its restart tail (`tail`: one more than the start closure's index, or
        0). The look-behind class is recorded only while a word anchor is
        pending in one of them."""
        var fl = bits & 255
        var prev = False
        if bits & _LF_WB != 0:
            prev = behind_word
            var more = 0
            var from_ = 0
            if tail > 0:
                more = Int(self.start_len[tail - 1])
                from_ = Int(self.start_at[tail - 1])
            for i in range(threads + more):
                var x: Int
                if i < threads:
                    x = Int(next[unsafe_offset=i])
                else:
                    x = self.pool.unsafe_get(from_ + i - threads)
                if mf.unsafe_get(x) & _LF_WB != 0:
                    fl |= self.word_flags(flat, mf, x, prev)
            fl = _wb_normalize(fl)
        next[unsafe_offset=_LF_TAIL_LANE] = Int16(tail)
        next[unsafe_offset=_LF_RESTART_LANE] = Int16(restart)
        next[unsafe_offset=_LF_PREV_LANE] = Int16(prev)
        var h = UInt64(tail) * _LF_TAIL_SALT
        if restart:
            h ^= _LF_RESTART_SALT
        if prev:
            h ^= _WB_PREV_SALT
        for i in range(threads):
            h += UInt64(next[unsafe_offset=i] + 1) * _lf_salt(i)
        var list = next.unsafe_bitcast[_LFList]()[]
        var known = Raw(self.lists.unsafe_ptr())
        var tab = Raw(self.tab.unsafe_ptr().unsafe_bitcast[Int16]())
        var at = _ht_slot(h)
        while True:
            var e = Int(tab[unsafe_offset=at]) - 1
            if e < 0:
                break
            if not (known[unsafe_offset=e] ^ list).reduce_or():
                return e
            at = (at + 1) & (_HT_CAP - 1)
        var n = len(self.lists)
        if n >= EDFA_STATE_CAP:
            return -1
        tab[unsafe_offset=at] = Int16(n + 1)
        self.lists.append(list)
        self.flags.append(fl)
        self.info.append(threads | (tail << 16) | (Int(restart) << 18))
        return n


def build_lf_dfa(nfa: NFA, enabled: Bool, out result: EagerDFA):
    """Leftmost-first subset construction — runs at compile time.

    The table comes back in EagerDFA form — the same walkers,
    acceleration data, flag bytes and Sheng masks apply — with its
    `start_*` fields holding the UNANCHORED start states (restart bit
    set).

    Returns an invalid placeholder when `enabled` is False, when the NFA
    cannot be bitset-indexed, when some state's ordered list would exceed
    the lane capacity, or when the state count exceeds EDFA_STATE_CAP
    (callers then use the lazy DFA, or the backtracker for lazy patterns).

    Start contexts: the three unanchored ones (restart bit set). The
    restart bit is only ever set when some context's start closure is
    non-empty — for a `^`-anchored pattern nothing can start mid-input,
    so its unanchored states are its anchored states.

    Data layout, for the comptime interpreter (see the module docstring):
    a state is stored as the THREAD-derived part of its ordered list in
    one `_LFList` vector plus two marker lanes — the restart bit and the
    "tail kind". The restart tail appended on the last transition is the
    context's start closure minus the members already present, a pure
    function of (list, context), so it never needs storing or appending:
    it is materialized into lanes only when the state is expanded, and
    the vector compare with the markers is the whole identity test.
    Memoized closures are `_LFClo` chunks (one List read per closure,
    elements in lanes) with a flat pool behind them for the rare long
    closure, and while a state has at most _LF_SIG_BITS consuming
    members, "does member k accept class c" is a bit of the class's
    signature word rather than a List read.
    """
    result = EagerDFA()
    if not enabled:
        return
    var n = len(nfa.states)
    if n >= EDFA_NFA_CAP:
        return

    # --- Byte classes + flat NFA views (shared with build_eager_dfa). ---
    var flat = _FlatNFA(nfa)
    var nclasses = flat.nclasses
    var nl_class = flat.nl_class
    var nwords = (nclasses + 63) >> 6
    var has_bol_ml = flat.has_bol_ml
    var rep_lo = SIMD[DType.int32, 256](0)
    var rep_hi = SIMD[DType.int32, 256](0)
    _class_ranges(flat.reps, rep_lo, rep_hi)
    var flags_of = _member_flags(nfa, flat)
    var mf = Raw(flags_of.unsafe_ptr())
    var st = _LfStates()
    # The list under construction, written cell by cell.
    var next = List[_LFList](fill=_LFList(-1), length=1)
    var next_p = Raw(next.unsafe_ptr())
    var cells = (
        next.unsafe_ptr()
        .unsafe_bitcast[Int16]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    # --- Word boundaries: look-behind class per state. ---
    # Word anchors stay PENDING members of a state's list (a closure only
    # knows the byte behind it) and the state records the class of that
    # byte in a marker lane — only when a pending anchor exists, so
    # `\b`-free states intern exactly as before. Expanding a state
    # resolves the anchors twice, for a word and for a non-word next
    # byte, each time in place at the anchor's priority: the resolved
    # list feeds that class's columns through the ordinary member walk
    # (a continuation reaching MATCH truncates there, like a pending
    # EOL_MULTILINE resolving at '\n').
    var has_wb = _nfa_has_word_anchor(nfa)
    var word_cls = _word_classes(rep_lo, nclasses)  # classes of word bytes

    # --- Start states: (other, after-nl, at-0[, other-after-word]),
    # unanchored. The first two are what a restart adds.
    for ctx in range(3):
        st.start_at[ctx] = len(st.pool)
        var cnt = _lf_closure(
            flat, nfa.start, ctx == 2, ctx > 0, st.pool, WbMode.pending
        )
        if cnt > _LF_MAX_MEMBERS:
            return
        var fl = 0
        for k in range(cnt):
            fl |= mf[
                unsafe_offset=st.pool.unsafe_get(Int(st.start_at[ctx]) + k)
            ]
        st.start_len[ctx] = cnt
        st.start_fl[ctx] = fl
    var has_restart = st.start_len[0] + st.start_len[1] > 0
    var starts = List[Int]()
    var nctx = 4 if has_wb else 3
    for ctxk in range(nctx):
        var ctx = ctxk % 3
        next_p[unsafe_offset=0] = _LFList(-1)
        var cnt = Int(st.start_len[ctx])
        for i in range(cnt):
            cells[unsafe_offset=i] = Int16(
                st.pool.unsafe_get(Int(st.start_at[ctx]) + i)
            )
        var fl = Int(st.start_fl[ctx])
        starts.append(
            st.intern(
                flat,
                flags_of,
                cells,
                cnt,
                fl,
                0,
                has_restart and fl & Int(EDFA_MATCH) == 0,
                ctxk == 3,
            )
        )

    # Continuation closures, memoized per (target, context) as chunks.
    var clo_vec = List[_LFClo]()
    var clo_off = List[Int]()
    # Self-loop bookkeeping for the acceleration veto (see EDFA_NO_ACCEL):
    # a state self-loops GENUINELY when one of its own threads survives
    # the byte (a `+` loop, a class run) or when nothing at all survives
    # and only the restart remains (the restart-only state skipping bytes
    # that start nothing). It self-loops SPURIOUSLY when the byte kills
    # every thread and the restart re-creates the identical list
    # (`[c-thread, restart]` on `c` for `cat|cow|…`): a scan there never
    # skips a byte, and a 32-arm alternation had 17 such states each
    # paying the per-byte accelerated-state dispatch for nothing
    # (measured 1.5x on sheng64_alt_32_search_2KB).

    # --- Main loop. ---
    # The scratch arrays are parts of one List allocated once (no `fill=`:
    # every entry is written before it is read) and are read and written
    # through raw pointers, like the flat views: in the comptime interpreter a
    # pointer access is ~0.5 us where `unsafe_get` is ~26, `list[i] = x`
    # ~47, and a lane write into a 256- or 512-lane vector 12-18.
    var rows = List[SIMD[DType.int32, 256]]()
    var bounds = _class_bounds(flat.reps)
    var bounds_p = Raw(bounds.unsafe_ptr())
    var out1_p = Raw(flat.out1s.unsafe_ptr())
    var cm_p = Raw(flat.cls_mask.unsafe_ptr())
    var room = List[Int](unsafe_uninit_length=2 * n + 3 * LF_LIST_CAP + 5 * 257)
    # The slot of each target's memoized closure, for both contexts.
    var memo_p = Raw(room.unsafe_ptr())
    for t in range(2 * n):
        memo_p[unsafe_offset=t] = -1
    # Per list position: consuming index (or -1) and the memoized closure
    # slots for both contexts.
    var cidx_p = memo_p.unsafe_offset(2 * n)
    var slot_p = cidx_p.unsafe_offset(LF_LIST_CAP)
    # Per class group: key, word class, representative class, target; and
    # per class its group (-1: not expanded in this variant).
    var gkeys_p = slot_p.unsafe_offset(2 * LF_LIST_CAP)
    var gword_p = gkeys_p.unsafe_offset(257)
    var grep_p = gword_p.unsafe_offset(257)
    var gfound_p = grep_p.unsafe_offset(257)
    var clsg_p = gfound_p.unsafe_offset(257)
    # Per class its signature word: over the consuming members in order, 1
    # where the member accepts the class. Exact while the member count fits
    # the word; past _LF_SIG_BITS the words are renumbered to dense ids
    # (still an exact grouping key) and acceptance falls back to the
    # class-mask List.
    var sigs = List[SIMD[DType.uint64, 64]](
        fill=SIMD[DType.uint64, 64](0), length=4
    )
    var sig_v = Raw(sigs.unsafe_ptr())
    var sig_p = Raw(sigs.unsafe_ptr().unsafe_bitcast[Int]())
    var cur = 0
    while cur < len(st.lists):
        var lv0 = st.lists.unsafe_get(cur)
        var info = st.info.unsafe_get(cur)
        # Members below this are the state's own threads.
        var thread_len0 = info & 0xFFFF
        var llen0 = thread_len0
        var ltail = (info >> 16) & 3
        var lrestart = info >> 18 > 0
        var lprev = lv0[_LF_PREV_LANE] > 0
        var self_loop = 0  # 1: spurious, 2 or 3: genuine

        # Materialize the restart tail: the tail context's start closure
        # minus what the thread-derived list already holds, in closure
        # order, after it.
        if ltail > 0:
            var lbits = _StateBits(0)
            for i in range(llen0):
                _bs_set(lbits, Int(lv0[i]))
            for k in range(Int(st.start_len[ltail - 1])):
                var x = st.pool.unsafe_get(Int(st.start_at[ltail - 1]) + k)
                if (lbits[x >> 6] >> UInt64(x & 63)) & 1 != 0:
                    continue
                if llen0 >= _LF_MAX_MEMBERS:
                    return
                lv0[llen0] = Int16(x)
                llen0 += 1

        # A pending word anchor splits the expansion by the next byte's
        # class: one resolved list per class feeds that class's columns.
        var has_pending = False
        if has_wb:
            for i in range(llen0):
                if mf[unsafe_offset=Int(lv0[i])] & _LF_WB != 0:
                    has_pending = True
                    break

        rows.append(SIMD[DType.int32, 256](-1))
        var row = _row_cells(rows.unsafe_ptr()).unsafe_offset(cur * 256)
        for variant in range(2 if has_pending else 1):
            var variant_word = variant == 0  # word classes first
            var lv = lv0
            var llen = llen0
            var thread_len = thread_len0
            if has_pending:
                # Resolve in place: an anchor that holds becomes its
                # ordered continuation (nested anchors resolved the same
                # way, EOL kinds pending, MATCH last), one that does not
                # is dropped; duplicates keep their first (highest
                # priority) occurrence.
                var rbits = _StateBits(0)
                llen = 0
                # (Stopped by a MATCH inside the own threads: all of them.)
                thread_len = -1
                var stop = False
                for i in range(llen0):
                    if i == thread_len0:
                        thread_len = llen
                    var x = Int(lv0[i])
                    var off = len(st.pool)
                    var cnt = 1
                    if mf[unsafe_offset=x] & _LF_WB == 0:
                        st.pool.append(x)
                    elif _wb_holds(
                        flat.anchors.unsafe_get(x), lprev, variant_word
                    ):
                        cnt = _lf_closure(
                            flat,
                            flat.out1s.unsafe_get(x),
                            False,
                            False,
                            st.pool,
                            WbMode.resolve,
                            lprev,
                            variant_word,
                        )
                    else:
                        cnt = 0
                    for k in range(cnt):
                        var y = st.pool.unsafe_get(off + k)
                        if (rbits[y >> 6] >> UInt64(y & 63)) & 1 != 0:
                            continue
                        if llen >= _LF_MAX_MEMBERS:
                            return
                        _bs_set(rbits, y)
                        lv[llen] = Int16(y)
                        llen += 1
                        if mf[unsafe_offset=y] & Int(EDFA_MATCH) != 0:
                            stop = True
                            break
                    if stop:
                        break
                if thread_len < 0:
                    thread_len = llen

            # Per-position prep: consuming index (or -1), memoized closure
            # slots for both contexts, and the per-class signature words.
            var cpos = SIMD[DType.int16, 64](-1)  # consuming index -> position
            for w in range(nwords):
                sig_v[unsafe_offset=w] = SIMD[DType.uint64, 64](0)
            # The first pending EOL_MULTILINE that resolves.
            var first_eol_nl_pos = llen
            var ncons = 0
            var nbits = 0
            # A resolved list can carry MATCH (an anchor's continuation)
            # ABOVE live threads; only the member walk truncates there.
            var fast = not has_pending
            for i in range(llen):
                var s = Int(lv[i])
                cidx_p[unsafe_offset=i] = -1
                if mf[unsafe_offset=s] & _LF_CONSUMES == 0:
                    if mf[unsafe_offset=s] & Int(EDFA_EOL_AT_NEWLINE) != 0:
                        first_eol_nl_pos = min(first_eol_nl_pos, i)
                    continue
                var t = out1_p[unsafe_offset=s]
                for nl in range(2 if has_bol_ml else 1):
                    var slot = memo_p[unsafe_offset=2 * t + nl]
                    if slot < 0:
                        # A chunk: the elements in lanes where they fit, the
                        # count in the last lane, and the place in the pool.
                        slot = len(clo_vec)
                        var off = len(st.pool)
                        var cnt = _lf_closure(
                            flat, t, False, nl > 0, st.pool, WbMode.pending
                        )
                        var cv = _LFClo(-1)
                        if cnt <= _LF_CLO_ELEMS:
                            for k in range(cnt):
                                cv[k] = Int16(st.pool.unsafe_get(off + k))
                        cv[_LF_CLO_W - 1] = Int16(cnt)
                        clo_vec.append(cv)
                        clo_off.append(off)
                        memo_p[unsafe_offset=2 * t + nl] = slot
                    slot_p[unsafe_offset=2 * i + nl] = slot
                cidx_p[unsafe_offset=i] = ncons
                if ncons < 64:
                    cpos[ncons] = Int16(i)
                ncons += 1
                var cm = cm_p[unsafe_offset=s]
                for w in range(nwords):
                    sig_v[unsafe_offset=w] = (sig_v[unsafe_offset=w] << 1) | (
                        (SIMD[DType.uint64, 64](cm[w]) & _BIT64) >> _IOTA64
                    )
                nbits += 1
                if nbits >= _LF_SIG_BITS:
                    fast = False
                    var nkeys = 0
                    for ci in range(nclasses):
                        var key = sig_p[unsafe_offset=ci]
                        var id = 0
                        gkeys_p[unsafe_offset=nkeys] = key
                        while gkeys_p[unsafe_offset=id] != key:
                            id += 1
                        nkeys = max(nkeys, id + 1)
                        sig_p[unsafe_offset=ci] = id
                    nbits = 8

            # Group the classes by signature; '\n' always stands alone (its
            # context resolves BOL_MULTILINE and pending EOL_MULTILINE).
            # Under a pending word anchor only this variant's classes are
            # expanded ('\n' is a non-word byte). With a word anchor in
            # the pattern the word class is part of the group key too: a
            # member accepting both classes (`.`, `\S`, `[\w.-]`) would
            # otherwise land word and non-word bytes in ONE target state
            # with ONE look-behind class, and the transition that creates
            # the pending anchor (`.\b.`) needs a class per byte class.
            var ngroups = 0
            for ci in range(nclasses):
                clsg_p[unsafe_offset=ci] = -1
                var cw = Int((word_cls[ci >> 6] >> UInt64(ci & 63)) & 1)
                if has_pending and (cw > 0) != variant_word:
                    continue
                if ci == nl_class:
                    continue
                if not has_wb:
                    cw = 0
                var key = sig_p[unsafe_offset=ci]
                var g = 0
                while g < ngroups and (
                    gkeys_p[unsafe_offset=g] != key
                    or gword_p[unsafe_offset=g] != cw
                ):
                    g += 1
                if g >= ngroups:
                    gkeys_p[unsafe_offset=g] = key
                    gword_p[unsafe_offset=g] = cw
                    grep_p[unsafe_offset=g] = ci
                    ngroups += 1
                clsg_p[unsafe_offset=ci] = g
            if not (has_pending and variant_word):
                grep_p[unsafe_offset=ngroups] = nl_class
                clsg_p[unsafe_offset=nl_class] = ngroups
                ngroups += 1

            for g in range(ngroups):
                gfound_p[unsafe_offset=g] = -1  # dead until a target is set
                var rc = grep_p[unsafe_offset=g]
                var after_nl = rc == nl_class
                var ctx = Int(after_nl and has_bol_ml)
                next_p[unsafe_offset=0] = _LFList(-1)
                var acc_bits = _StateBits(0)
                var acc_len = 0
                var acc_fl = 0
                var trunc = False
                var from_thread = False  # some own thread contributed
                # Walk the members in priority order — on the fast path only
                # those the signature says accept `rc`, highest bit (first
                # member) first — and append each one's closure.
                var bits = UInt64(sig_p[unsafe_offset=rc])
                var step = 0
                while not trunc:
                    var i = step
                    if fast:
                        if bits > 0:
                            var top = 63 - Int(count_leading_zeros(bits))
                            bits &= ~(UInt64(1) << UInt64(top))
                            i = Int(cpos[ncons - 1 - top])
                        else:
                            i = llen
                        if after_nl and i > first_eol_nl_pos:
                            trunc = True  # below the resolving EOL
                            break
                    if i >= llen:
                        break
                    step = i + 1
                    var s = Int(lv[i])
                    if cidx_p[unsafe_offset=i] < 0:
                        # A thread matched at the current position: nothing
                        # below it continues. A pending EOL_MULTILINE
                        # resolving at this '\n': its continuation reaches
                        # MATCH without consuming (the walker recorded the end
                        # via EDFA_EOL_AT_NEWLINE), so everything below it is
                        # dropped.
                        var ends = Int(EDFA_MATCH)
                        if after_nl:
                            ends |= Int(EDFA_EOL_AT_NEWLINE)
                        trunc = mf[unsafe_offset=s] & ends != 0
                        continue
                    if (
                        not fast
                        and (cm_p[unsafe_offset=s][rc >> 6] >> UInt64(rc & 63))
                        & 1
                        == 0
                    ):
                        continue
                    if i < thread_len:
                        from_thread = True
                    var slot = slot_p[unsafe_offset=2 * i + ctx]
                    var cv = clo_vec.unsafe_get(slot)
                    var cnt = Int(cv[_LF_CLO_W - 1])
                    for k in range(cnt):
                        var x: Int
                        if cnt <= _LF_CLO_ELEMS:
                            x = Int(cv[k])
                        else:
                            x = st.pool.unsafe_get(clo_off.unsafe_get(slot) + k)
                        if (acc_bits[x >> 6] >> UInt64(x & 63)) & 1 != 0:
                            continue
                        if acc_len >= _LF_MAX_MEMBERS:
                            return
                        _bs_set(acc_bits, x)
                        cells[unsafe_offset=acc_len] = Int16(x)
                        acc_len += 1
                        acc_fl |= mf[unsafe_offset=x]
                        if acc_fl & Int(EDFA_MATCH) != 0:
                            trunc = True
                            break
                # The restart tail (lowest priority) when the state restarts
                # and nothing truncated: recorded as a kind, never appended.
                # Without BOL_MULTILINE the two contexts' closures are the
                # same list, so kind 1 serves both (kind 2 would mint a
                # duplicate of every restarting state).
                var tail = 0
                if lrestart and not trunc:
                    tail = 1 + ctx
                    acc_fl |= Int(st.start_fl[ctx])
                    # Reachable when one context's start closure ends in
                    # MATCH and the other's does not: `(?m)^|a` restarts
                    # mid-line (closure [a]) and its '\n' step appends
                    # [MATCH], which truncates and clears the restart.
                    trunc = acc_fl & Int(EDFA_MATCH) != 0
                # Dead only when nothing at all is left: no thread and no
                # restart tail. A tail whose closure ends in MATCH clears
                # the restart (the truncation above) but is itself the
                # new state's content — `(?m)^b?` mid-line holds nothing
                # but the restart, and its '\n' step lands on [b, MATCH].
                if acc_len + tail == 0:
                    continue  # dead transition: the group's lanes stay -1
                var found = st.intern(
                    flat,
                    flags_of,
                    cells,
                    acc_len,
                    acc_fl,
                    tail,
                    lrestart and not trunc,
                    (word_cls[rc >> 6] >> UInt64(rc & 63)) & 1 != 0,
                )
                if found < 0:
                    return  # state blowup: stay invalid
                if found == cur:
                    self_loop |= 2 if from_thread or acc_len == 0 else 1
                gfound_p[unsafe_offset=g] = found
            # One pass over the classes writes the variant's targets: each
            # class to its group's, dead groups left at -1.
            for ci in range(nclasses):
                var g = clsg_p[unsafe_offset=ci]
                if g >= 0 and gfound_p[unsafe_offset=g] >= 0:
                    _cells_fill(
                        row,
                        bounds_p[unsafe_offset=ci],
                        bounds_p[unsafe_offset=ci + 1] - 1,
                        Int32(gfound_p[unsafe_offset=g]),
                    )
        if self_loop == 1:
            st.flags.unsafe_get(cur) |= Int(EDFA_NO_ACCEL)
        cur += 1

    var pstarts = _edfa_finish(
        result, rows, st.flags, starts, rep_lo, rep_hi, nclasses, True, nctx
    )
    if has_wb:
        result.start_other_word = pstarts[3]
