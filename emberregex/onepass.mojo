"""One-pass DFA for capture extraction (regex-automata's `onepass`).

A pattern is ONE-PASS when, at every position, at most one NFA thread can
consume the next byte — so the path through the NFA for a given input is
unique and the capture slots can be written during a single forward table
walk, with no backtracking and no per-thread slot copies. Built at compile
time from the NFA; invalid (`valid = False`, every caller falls back to the
backtracker / Pike VM ladder) when the pattern is not one-pass, when the
automaton exceeds ONEPASS_STATE_CAP states or ONEPASS_MAX_SLOTS slots, or
when the NFA carries a construct no table models (lookaround,
backreferences).

The construction is regex-automata's. A DFA state is ONE NFA state (the
target of a byte transition, or the pattern start) plus a position context
(start of input / after `'\\n'` / mid-line, split by the look-behind word
class when the pattern has a word anchor). Expanding a state walks its
epsilon closure in thread-priority order (a SPLIT's `out1` before `out2`,
the NFA builder's preferred arm), carrying the set of SAVE slots passed on
the way; each consuming member contributes, for every byte class it
accepts, a transition to `(its out1, context after the byte)` tagged with
those slot writes. The pattern is NOT one-pass when a second member wants
a class an earlier member already claimed with a different target or a
different slot set: the capture assignment would then depend on bytes not
yet seen. Within one closure the first visit of an NFA state wins (the
backtracker's order), but ONLY among paths carrying the same pending
anchor conditions (the `need` mask): two such paths lead to the same
state at the same position under the same conditions, so the later one
fails wherever the first does and can only ever lose. A duplicate visit
under DIFFERENT conditions is another matter — the first path's pending
`$` / `(?m)$` / `\b` restricts which byte classes (or which match ends)
it contributes, and skipping the later, differently-conditioned path
would leave the automaton stricter than the pattern (`(?:(a)|b)+(?:\\B|)`
must match "ab" through the unconditional empty arm even though the
`\\B`-conditioned arm to MATCH outranks it and fails at end of input).
Handling it exactly would take per-class merging of both contributions
and a disjunction of match conditions; regex-automata instead rejects
EVERY duplicate closure entry — this builder rejects exactly the unsound
subset: a duplicate whose `need` mask differs from the first visit's
makes the pattern NOT one-pass, and such patterns keep the backtracker.

Two things differ from regex-automata by design:

- The closure does NOT stop at MATCH ("all" match kind). `Regex.match()`
  is Python's `fullmatch` — language membership, which leftmost-first
  truncation gets wrong (`(a*?)` must fullmatch "aaa") — and the capture
  lane's span confirm walks a span whose end is already known. Both
  walkers therefore ignore intermediate match states: they walk exactly
  `[start, end_pin)` and require a match state there. With a unique path
  per input, that path's slot writes ARE Python's assignment (the first
  path in priority order that reaches MATCH at the pinned end is the only
  one).
- Anchors resolve at build time where the context allows (BOL kinds
  against the state's context; `\\b` / `\\B` against the look-behind class
  and the class of the byte being consumed — `_byte_classes` cuts the
  word set into its own classes when the NFA has a word anchor; `$` before
  a consuming state is dead, `(?m)$` restricts it to `'\\n'`). Only the
  conditions on the byte AFTER the match end are left to the walker, as
  per-state match flags checked once at `end_pin`.

Slot writes are applied with the position BEFORE the byte is consumed —
every SAVE on the epsilon path into the consuming member happens there —
and a match state's writes (the SAVEs on the path from its NFA state to
MATCH) with the end position. A loop's later iteration overwrites, which
is Python's last-iteration capture semantics; a group the path never
passes keeps the caller's -1.

Tables (POD + Array rule: the struct crosses into the walkers as a
comptime parameter, the bulk as separate arrays the walker reads from
static memory through `global_constant`; they are still padded to at
least EDFA_TABLE_MIN_BYTES, the size from which Mojo 1.1.0's
`materialize` shared them, which 1.3.0's no longer does at any size):
`onepass_table_str` — `num_states x nclasses` Int32 cells (a string
literal, see static_bytes.mojo), -1 dead, else
the premultiplied next row, the next state id and the slot-set id packed
(`_OP_*` shifts); `class_of` — byte to class; `eps_sets` — slot bitsets
by id (id 0 is the empty set); `onepass_state_arr` — per state the match
flags (`OP_*`) and the match slot-set id.

States that self-loop on all but a few bytes with no slot writes are
accelerated exactly like the eager DFA's (`_edfa_accel_skip` over the
`accel` view): the `\\w+` of `(\\w+)@(\\w+)\\.com` is a SIMD class scan,
not a table step per byte.
"""

from std.bit import count_trailing_zeros
from std.builtin.globals import global_constant
from std.collections import Array
from std.sys import simd_width_of

from .raw import Raw
from .backtrack import _sbt_is_simple_body
from .constants import CHAR_NEWLINE, is_word_byte
from .nfa import NFA, NFAStateKind, split_cycle_flags
from .static_bytes import filled_string
from .static_dfa import (
    EDFA_NFA_CAP,
    EDFA_TABLE_MIN_BYTES,
    EagerDFA,
    _StateBits,
    _FlatNFA,
    _bs_set,
    _edfa_accel_skip,
    _edfa_has_accel,
    _is_word_byte,
    _nfa_has_word_anchor,
    _wb_holds,
)

# Caps. A DFA state is one NFA transition target in one context, so the
# state count is bounded by the NFA; the cap keeps the table (and the
# comptime work) of big Unicode tries off this lane.
comptime ONEPASS_STATE_CAP = 128
# Slot sets are the low 63 bits of a 64-bit word.
comptime ONEPASS_MAX_SLOTS = 63

# Per-state match flags (OnePass.match_flags / onepass_state_arr).
comptime OP_MATCH: UInt8 = 1  # MATCH is in the state's closure
comptime OP_NEED_EOL: UInt8 = 2  # ... only at end of input (`$`)
comptime OP_NEED_EOL_ML: UInt8 = 4  # ... at end of input or before '\n'
comptime OP_NEED_WORD: UInt8 = 8  # ... only if the next byte is a word byte
comptime OP_NEED_NONWORD: UInt8 = 16  # ... only if it is not (EOF counts)
comptime _OP_NEED_ANY: UInt8 = OP_NEED_EOL | OP_NEED_EOL_ML | OP_NEED_WORD | OP_NEED_NONWORD

# Position contexts (the look-behind side of a state).
comptime _CTX_AT0 = 0  # position 0
comptime _CTX_NL = 1  # right after '\n'
comptime _CTX_OTHER = 2  # mid-line after a non-word byte
comptime _CTX_WORD = 3  # mid-line after a word byte
comptime _NUM_CTX = 4

# Packed transition cell: bits 0..15 the next state's premultiplied row
# offset (`state * nclasses`, < 128 * 256), bits 16..22 the next state id,
# bits 23..30 the slot-set id. Dead cells are -1 so the walk's dead test
# is the sign bit of the value just loaded (see EDFA_DEAD).
comptime _OP_ROW_MASK = 0xFFFF
comptime _OP_SID_SHIFT = 16
comptime _OP_SID_MASK = 0x7F
comptime _OP_EPS_SHIFT = 23
comptime _OP_MAX_EPS = 256

# Per-state cell (onepass_state_arr): bits 0..7 the match flags, bits
# 8.. the match slot-set id.
comptime _OP_STATE_EPS_SHIFT = 8


struct OnePass(Copyable, Movable):
    """Comptime-computed one-pass DFA (see the module docstring).

    Only ever exists as a comptime value; the walkers read the
    materialized arrays (`onepass_*_arr`) and this struct's scalars.
    """

    var valid: Bool
    var num_states: Int
    var nclasses: Int
    var class_of: List[Int]  # 256 entries: byte -> class
    var trans_next: List[Int]  # num_states * nclasses; -1 = dead
    var trans_eps: List[Int]  # slot-set id per cell (meaningful when live)
    # Slot-set id -> slot bitset (bits 0..62); id 0 = empty.
    var eps_sets: List[UInt64]
    var match_eps: List[Int]  # per state: slot-set id on the path to MATCH
    var match_flags: List[Int]  # per state: OP_* bits
    var start_at0: Int
    var start_nl: Int
    var start_other: Int
    var start_word: Int
    var any_need: Bool  # some match state carries an OP_NEED_* bit
    # Acceleration view: only `accel`, `num_states` and
    # `num_match_states` (0: no match bookkeeping) are filled in, for
    # `_edfa_accel_skip`.
    var accel: EagerDFA

    def __init__(out self):
        """Invalid placeholder with one dead state and one class (keeps
        every downstream array size non-zero)."""
        self.valid = False
        self.num_states = 1
        self.nclasses = 1
        self.class_of = List[Int](fill=0, length=256)
        self.trans_next = List[Int](fill=-1, length=1)
        self.trans_eps = List[Int](fill=0, length=1)
        self.eps_sets = List[UInt64](fill=0, length=1)
        self.match_eps = List[Int](fill=0, length=1)
        self.match_flags = List[Int](fill=0, length=1)
        self.start_at0 = 0
        self.start_nl = 0
        self.start_other = 0
        self.start_word = 0
        self.any_need = False
        self.accel = EagerDFA()


def _op_loop_has_alternation(nfa: NFA, body: Int, split_idx: Int) -> Bool:
    """Comptime: does the loop body reach a two-armed SPLIT other than
    the loop's own (an alternation, `(?:(x)|y)+`, `(a|b)*c`) before it
    returns to `split_idx`? That is where the backtracker re-tries an
    arm per iteration and the one-pass walk does not — the shape the
    walk clearly wins on."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var n = len(nfa.states)
    var seen = List[Bool](fill=False, length=n)
    var stack: List[Int] = [body]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or seen[s] or s == split_idx:
            continue
        seen[s] = True
        ref st = sp[unsafe_offset=s]
        if st.kind == NFAStateKind.match:
            continue
        if st.kind == NFAStateKind.split and st.out2 != -1:
            return True
        stack.append(st.out1)
        if st.kind == NFAStateKind.split:
            stack.append(st.out2)
    return False


def onepass_shape(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Comptime: the shape on which the one-pass walk beats the
    specialized backtracker — a general loop (a cyclic two-armed SPLIT
    the backtracker runs by recursion, not one of the iterative
    simple-loop forms) whose body carries an ALTERNATION, and no simple
    loop anywhere. That is where the backtracker re-tries an arm per
    iteration (`(?:(x)|y)+`, `(?:(x)|(y)|z)+`, `(a|b)*c`,
    `(?:(ab)|(cd))+`), which the single table walk collapses.

    Measured (2026-08-23, `match()`, ns per call, one-pass vs
    backtracker): the walk costs ~1.8 ns per byte whatever the pattern;
    the backtracker pays that per arm it tries. On an alternation loop
    the walk wins at every length and loses the SBT_BUDGET /
    SBT_STACK_BUDGET cliff — `(?:(x)|y)+` 71 vs 326 at 40 bytes, 2.0 vs
    7.8 us at 1 KB (backtracker exhausts the budget → Pike VM past
    8 KB); `(?:(x)|(y)|z)+` 72 vs 612; `(a|b)*(c)` 72 vs 90 and 1.6 vs
    6.4 us; `(?:(ab)|(cd))+` 70 vs 76 and 1.9 vs 5.3 us. Without a body
    alternation the backtracker's recursion is cheap enough that its
    SIMD-speed leaf checks win (`(?:([a-z])(\\d))+` 78 vs 65;
    `((a)(b))+` is a modest walk win at 84 vs 110 but not worth the
    lane admission it forces); a simple loop hands its bytes to the
    backtracker's class scan outright (`(?:(\\w+)=(\\w+);)+` 55 vs 30).
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var found = False
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        if st.kind != NFAStateKind.split or st.out2 == -1:
            continue
        if not cyclic[i]:
            continue
        var body = st.out1 if st.greedy else st.out2
        if _sbt_is_simple_body(nfa, i, body):
            return False
        if _op_loop_has_alternation(nfa, body, i):
            found = True
    return found


def _op_norm_ctx(
    ctx: Int, has_bol: Bool, has_bol_ml: Bool, has_wb: Bool
) -> Int:
    """Fold a context onto the ones the NFA can tell apart, so a pattern
    without `(?m)^` has no after-'\\n' states and one without a word
    anchor no after-word states."""
    if ctx == _CTX_WORD:
        return _CTX_WORD if has_wb else _CTX_OTHER
    if ctx == _CTX_NL:
        return _CTX_NL if has_bol_ml else _CTX_OTHER
    if ctx == _CTX_AT0:
        # Position 0 is "after a non-word byte" to a word anchor; only
        # the BOL kinds tell it apart from mid-line.
        return _CTX_AT0 if (has_bol or has_bol_ml) else _CTX_OTHER
    return ctx


def _op_intern_eps(mut eps_sets: List[UInt64], sl: UInt64) -> Int:
    """Id of the slot-set word, appending a new one when unseen; -1 past
    _OP_MAX_EPS ids."""
    var ep = Raw(eps_sets.unsafe_ptr())
    for i in range(len(eps_sets)):
        if ep[unsafe_offset=i] == sl:
            return i
    if len(eps_sets) >= _OP_MAX_EPS:
        return -1
    eps_sets.append(sl)
    return len(eps_sets) - 1


def _op_intern_state(
    mut key_to_id: List[Int],
    mut st_nfa: List[Int],
    mut st_ctx: List[Int],
    nfa_id: Int,
    ctx: Int,
) -> Int:
    """DFA state id of (NFA state, context), creating it on first use;
    -1 when that would exceed ONEPASS_STATE_CAP."""
    var key = nfa_id * _NUM_CTX + ctx
    var id = Raw(key_to_id.unsafe_ptr())[unsafe_offset=key]
    if id >= 0:
        return id
    if len(st_nfa) >= ONEPASS_STATE_CAP:
        return -1
    id = len(st_nfa)
    key_to_id[key] = id
    st_nfa.append(nfa_id)
    st_ctx.append(ctx)
    return id


def build_onepass(nfa: NFA, enabled: Bool, out result: OnePass):
    """Comptime: the one-pass DFA of `nfa`, or an invalid placeholder
    when `enabled` is False or the pattern is not one-pass (see the
    module docstring for the condition and the encoding)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    result = OnePass()
    if not enabled:
        return
    var n = len(nfa.states)
    if n == 0 or n > EDFA_NFA_CAP:
        return
    if 2 * nfa.group_count > ONEPASS_MAX_SLOTS:
        return
    var has_bol = False
    var has_bol_ml = False
    for i in range(n):
        match sp[unsafe_offset=i].kind:
            case .lookahead | .lookbehind | .backref | .atomic | .cut:
                return
            case .anchor:
                match sp[unsafe_offset=i].anchor_type:
                    case .bol:
                        has_bol = True
                    case .bol_multiline:
                        has_bol_ml = True
                    case .eol | .eol_multiline | .none:
                        pass
                    case (
                        .word_boundary
                        | .not_word_boundary
                        | .word_start
                        | .word_end
                        | .word_start_half
                        | .word_end_half
                    ):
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
                    ):
                        # Decided by a byte on either side, or by whole
                        # characters; a state's context is the class of
                        # the byte on the left.
                        return result^
            case .char | .charset | .any | .split | .save | .match:
                pass
    var has_wb = _nfa_has_word_anchor(nfa)

    # Byte classes and the flat NFA views (shared with the eager DFAs).
    var flat = _FlatNFA(nfa)
    ref class_of = flat.class_of
    ref reps = flat.reps
    var nclasses = flat.nclasses
    var nl_class = flat.nl_class
    ref kinds = flat.kinds
    ref out1s = flat.out1s
    ref out2s = flat.out2s
    ref anchors = flat.anchors
    ref cls_mask = flat.cls_mask
    var save_slots = List[Int](unsafe_uninit_length=n)
    for i in range(n):
        save_slots.unsafe_ptr()[unsafe_offset=i] = sp[unsafe_offset=i].save_slot
    # Class masks of the word classes and of '\n' (classes are pure with
    # respect to the word set when the NFA has a word anchor).
    var word_mask = SIMD[DType.uint64, 4](0)
    var nl_mask = SIMD[DType.uint64, 4](0)
    nl_mask[nl_class >> 6] = UInt64(1) << UInt64(nl_class & 63)
    for c in range(nclasses):
        if _is_word_byte(reps[c]):
            word_mask[c >> 6] = word_mask[c >> 6] | (
                UInt64(1) << UInt64(c & 63)
            )
    var class_is_word = List[Bool](fill=False, length=nclasses)
    for c in range(nclasses):
        class_is_word[c] = _is_word_byte(reps[c])

    # States.
    var key_to_id = List[Int](fill=-1, length=n * _NUM_CTX)
    var st_nfa = List[Int]()
    var st_ctx = List[Int]()
    var trans_next = List[Int]()
    var trans_eps = List[Int]()
    var eps_sets = List[UInt64](fill=0, length=1)
    var match_eps = List[Int]()
    var match_flags = List[Int]()

    var s_at0 = _op_intern_state(
        key_to_id,
        st_nfa,
        st_ctx,
        nfa.start,
        _op_norm_ctx(_CTX_AT0, has_bol, has_bol_ml, has_wb),
    )
    var s_nl = _op_intern_state(
        key_to_id,
        st_nfa,
        st_ctx,
        nfa.start,
        _op_norm_ctx(_CTX_NL, has_bol, has_bol_ml, has_wb),
    )
    var s_other = _op_intern_state(
        key_to_id,
        st_nfa,
        st_ctx,
        nfa.start,
        _op_norm_ctx(_CTX_OTHER, has_bol, has_bol_ml, has_wb),
    )
    var s_word = _op_intern_state(
        key_to_id,
        st_nfa,
        st_ctx,
        nfa.start,
        _op_norm_ctx(_CTX_WORD, has_bol, has_bol_ml, has_wb),
    )

    var kinds_p = Raw(kinds.unsafe_ptr())
    var out1s_p = Raw(out1s.unsafe_ptr())
    var out2s_p = Raw(out2s.unsafe_ptr())
    var anchors_p = Raw(anchors.unsafe_ptr())
    var cls_mask_p = Raw(cls_mask.unsafe_ptr())
    var save_slots_p = save_slots.unsafe_ptr()
    var class_is_word_p = Raw(class_is_word.unsafe_ptr())
    # Closure stack (parallel lists): NFA state, slot set so far, the
    # next-byte conditions collected so far.
    # Buffers with one height, not `append`/`pop`: a state is expanded once
    # per closure and pushes at most two.
    var stk_s_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stk_sl_l = List[UInt64](unsafe_uninit_length=2 * n + 2)
    var stk_need_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stk_s = Raw(stk_s_l.unsafe_ptr())
    var stk_sl = Raw(stk_sl_l.unsafe_ptr())
    var stk_need = Raw(stk_need_l.unsafe_ptr())
    # The `need` mask each NFA state was FIRST visited with, per closure
    # (only read for states whose `seen` bit is set in the CURRENT
    # closure, so it never needs clearing between states). A duplicate
    # visit with a different mask makes the pattern NOT one-pass: the
    # first path's pending anchors restrict what it contributes, and
    # dropping the differently-conditioned later path would leave the
    # automaton stricter than the pattern (`(?:(a)|b)+(?:\B|)` silently
    # failed match("ab") — the unconditional empty arm to MATCH was
    # shadowed by the `\B`-conditioned one).
    var seen_need_l = List[Int](unsafe_uninit_length=n + 1)
    var seen_need = Raw(seen_need_l.unsafe_ptr())
    var d = 0
    while d < len(st_nfa):
        # Rows are appended as states are created below; make sure this
        # state's row exists before its transitions are written.
        if len(trans_next) < (d + 1) * nclasses:
            # resize fills at ~1.6 us per cell; appends cost ~35 us each.
            trans_next.resize((d + 1) * nclasses, -1)
            trans_eps.resize((d + 1) * nclasses, 0)
        while len(match_eps) <= d:
            match_eps.append(0)
            match_flags.append(0)
        # Nothing below grows the two tables.
        var next_row = trans_next.unsafe_ptr().unsafe_offset(d * nclasses)
        var eps_row = trans_eps.unsafe_ptr().unsafe_offset(d * nclasses)
        var ctx = st_ctx[d]
        var seen = _StateBits(0)
        stk_s[unsafe_offset=0] = st_nfa[d]
        stk_sl[unsafe_offset=0] = UInt64(0)
        stk_need[unsafe_offset=0] = 0
        var top = 1
        while top > 0:
            top -= 1
            var s = stk_s[unsafe_offset=top]
            var sl = stk_sl[unsafe_offset=top]
            var need = stk_need[unsafe_offset=top]
            if s < 0 or s >= n:
                continue
            if (seen[s >> 6] >> UInt64(s & 63)) & 1 != 0:
                # First visit wins ONLY among paths carrying the same
                # pending conditions (see the module docstring). A
                # duplicate under different conditions would need
                # per-class merging of the two contributions and a
                # disjunction of match conditions; regex-automata
                # rejects every duplicate — we reject exactly the
                # unsound subset.
                if seen_need[unsafe_offset=s] != need:
                    return
                continue
            _bs_set(seen, s)
            seen_need[unsafe_offset=s] = need
            var kind = kinds_p[unsafe_offset=s]
            match kind:
                case .split:
                    stk_s[unsafe_offset=top] = out2s_p[unsafe_offset=s]
                    stk_sl[unsafe_offset=top] = sl
                    stk_need[unsafe_offset=top] = need
                    top += 1
                    stk_s[unsafe_offset=top] = out1s_p[unsafe_offset=s]
                    stk_sl[unsafe_offset=top] = sl
                    stk_need[unsafe_offset=top] = need
                    top += 1
                case .save:
                    var slot = save_slots_p[unsafe_offset=s]
                    var sl2 = sl
                    if slot >= 0 and slot < ONEPASS_MAX_SLOTS:
                        sl2 = sl | (UInt64(1) << UInt64(slot))
                    stk_s[unsafe_offset=top] = out1s_p[unsafe_offset=s]
                    stk_sl[unsafe_offset=top] = sl2
                    stk_need[unsafe_offset=top] = need
                    top += 1
                case .anchor:
                    var at = anchors_p[unsafe_offset=s]
                    var need2 = need
                    var live = True
                    match at:
                        case .bol:
                            live = ctx == _CTX_AT0
                        case .bol_multiline:
                            live = ctx == _CTX_AT0 or ctx == _CTX_NL
                        case .eol:
                            need2 |= Int(OP_NEED_EOL)
                        case .eol_multiline:
                            need2 |= Int(OP_NEED_EOL_ML)
                        case (
                            .word_boundary
                            | .not_word_boundary
                            | .word_start
                            | .word_end
                            | .word_start_half
                            | .word_end_half
                        ):
                            var prev_word = ctx == _CTX_WORD
                            # Behind this byte an anchor holds before
                            # one of the two kinds of next byte, or, a
                            # word edge, before both or neither.
                            var word = _wb_holds(at, prev_word, True)
                            var other = _wb_holds(at, prev_word, False)
                            live = word or other
                            if not other:
                                need2 |= Int(OP_NEED_WORD)
                            elif not word:
                                need2 |= Int(OP_NEED_NONWORD)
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
                            live = False
                    # Contradictory conditions are dead paths.
                    if (
                        need2 & Int(OP_NEED_WORD) != 0
                        and need2 & (Int(OP_NEED_NONWORD) | Int(OP_NEED_EOL))
                        != 0
                    ):
                        live = False
                    if live:
                        stk_s[unsafe_offset=top] = out1s_p[unsafe_offset=s]
                        stk_sl[unsafe_offset=top] = sl
                        stk_need[unsafe_offset=top] = need2
                        top += 1
                case .match:
                    # First visit only (`seen`): the highest-priority path to
                    # MATCH from this state.
                    var eid = _op_intern_eps(eps_sets, sl)
                    if eid < 0:
                        return
                    match_eps[d] = eid
                    match_flags[d] = Int(OP_MATCH) | need
                case .char | .charset | .any:
                    var cm = cls_mask_p[unsafe_offset=s]
                    if need & Int(OP_NEED_EOL) != 0:
                        cm = SIMD[DType.uint64, 4](0)
                    if need & Int(OP_NEED_EOL_ML) != 0:
                        cm = cm & nl_mask
                    if need & Int(OP_NEED_WORD) != 0:
                        cm = cm & word_mask
                    if need & Int(OP_NEED_NONWORD) != 0:
                        cm = cm & ~word_mask
                    if cm.reduce_or() == 0:
                        continue
                    var eid = _op_intern_eps(eps_sets, sl)
                    if eid < 0:
                        return
                    var target = out1s_p[unsafe_offset=s]
                    for c in range(nclasses):
                        if (cm[c >> 6] >> UInt64(c & 63)) & 1 == 0:
                            continue
                        var tctx = _CTX_OTHER
                        if c == nl_class:
                            tctx = _CTX_NL
                        elif class_is_word_p[unsafe_offset=c]:
                            tctx = _CTX_WORD
                        tctx = _op_norm_ctx(tctx, has_bol, has_bol_ml, has_wb)
                        var tid = _op_intern_state(
                            key_to_id, st_nfa, st_ctx, target, tctx
                        )
                        if tid < 0:
                            return
                        var had = next_row[unsafe_offset=c]
                        if had < 0:
                            next_row[unsafe_offset=c] = tid
                            eps_row[unsafe_offset=c] = eid
                        elif had != tid or eps_row[unsafe_offset=c] != eid:
                            # A lower-priority thread wants a byte an earlier
                            # one already consumes: NOT one-pass.
                            return
                case _:
                    # LOOKAHEAD / LOOKBEHIND / BACKREF were rejected above.
                    return
        d += 1

    var num_states = len(st_nfa)

    # Acceleration: states that self-loop, with no slot writes, on all
    # but a few bytes (the eager DFA's rule, over byte classes). A state
    # whose match-ness depends on the byte after it (`(\\w+)\\B`: the loop
    # bytes satisfy the condition, the exit byte does not) is excluded,
    # as the eager DFA excludes its conditional states: the leftmost-first
    # walker records matches only where it steps.
    var accel = EagerDFA()
    accel.num_states = num_states
    accel.num_match_states = 0
    # Byte -> class as one 256-lane vector: a state's loop-byte set is
    # then `nclasses` vector compares instead of 768 List reads (~50 us
    # each) per state.
    var classv = (
        Pointer(to=class_of[0]).unsafe_bitcast[Int64]().unsafe_load[width=256]()
    )
    var next_p = Raw(trans_next.unsafe_ptr())
    var eps_p = Raw(trans_eps.unsafe_ptr())
    for s in range(num_states):
        if match_flags[s] & Int(_OP_NEED_ANY) != 0:
            continue
        var loopb = SIMD[DType.bool, 256](fill=False)
        for c in range(nclasses):
            var cell = s * nclasses + c
            if (
                next_p[unsafe_offset=cell] == s
                and eps_p[unsafe_offset=cell] == 0
            ):
                loopb |= classv.eq(SIMD[DType.int64, 256](c))
        accel.accel.add_lanes(s, ~loopb)

    var any_need = False
    for s in range(num_states):
        if match_flags[s] & Int(_OP_NEED_ANY) != 0:
            any_need = True

    result.valid = True
    result.num_states = num_states
    result.nclasses = nclasses
    result.class_of = flat.class_of^
    flat.class_of = List[Int]()  # a moved-out field must be reinitialized
    result.trans_next = trans_next^
    result.trans_eps = trans_eps^
    result.eps_sets = eps_sets^
    result.match_eps = match_eps^
    result.match_flags = match_flags^
    result.start_at0 = s_at0
    result.start_nl = s_nl
    result.start_other = s_other
    result.start_word = s_word
    result.any_need = any_need
    result.accel = accel^


# --- Materialization -------------------------------------------------------


def onepass_table_len(op: OnePass) -> Int:
    """Comptime: cell count of the materialized transition table — the
    rows, padded with dead cells up to EDFA_TABLE_MIN_BYTES (see there:
    smaller constant aggregates lower to a per-call stack copy)."""
    var n = op.num_states * op.nclasses
    var min_n = EDFA_TABLE_MIN_BYTES // 4
    return n if n > min_n else min_n


def onepass_table_str[n: Int](op: OnePass) -> String:
    """Comptime: the packed transition table (see `_OP_*`) as `n`
    little-endian Int32 entries (see static_bytes.mojo)."""
    var out = filled_string(n * 4, 0xFF)
    var p = out.unsafe_ptr_mut()
    var m = op.num_states * op.nclasses
    if n < m:
        m = n
    var next_p = Raw(op.trans_next.unsafe_ptr())
    var eps_p = Raw(op.trans_eps.unsafe_ptr())
    for i in range(m):
        var t = next_p[unsafe_offset=i]
        if t < 0:
            continue
        var v = (
            (t * op.nclasses)
            | (t << _OP_SID_SHIFT)
            | (eps_p[unsafe_offset=i] << _OP_EPS_SHIFT)
        )
        Pointer(to=p[unsafe_offset=i * 4]).unsafe_bitcast[Int32]().unsafe_store(
            Int32(v)
        )
    return out^


# Byte-to-class map padded to EDFA_TABLE_MIN_BYTES entries (only the
# first 256 are read).
comptime ONEPASS_CLASS_LEN = EDFA_TABLE_MIN_BYTES


def onepass_eps_len(op: OnePass) -> Int:
    """Comptime: entry count of the slot-set array, padded to
    EDFA_TABLE_MIN_BYTES."""
    var n = len(op.eps_sets)
    var min_n = EDFA_TABLE_MIN_BYTES // 8
    return n if n > min_n else min_n


def onepass_state_len(op: OnePass) -> Int:
    """Comptime: entry count of the per-state array, padded to
    EDFA_TABLE_MIN_BYTES."""
    var n = op.num_states
    var min_n = EDFA_TABLE_MIN_BYTES // 4
    return n if n > min_n else min_n


def onepass_state_arr[n: Int](op: OnePass) -> Array[Int32, n]:
    """Comptime: per state, the match flags (low byte) and the match
    slot-set id (from bit _OP_STATE_EPS_SHIFT)."""
    var arr = Array[Int32, n](fill=0)
    var m = op.num_states
    if n < m:
        m = n
    for s in range(m):
        arr[s] = Int32(
            op.match_flags[s] | (op.match_eps[s] << _OP_STATE_EPS_SHIFT)
        )
    return arr^


# --- Runtime walkers -------------------------------------------------------


@always_inline
def _op_apply(mask: UInt64, pos: Int, mut slots: Array[Int, _]):
    """Write `pos` into every slot of `mask`."""
    var m = mask
    while m != 0:
        var k = Int(count_trailing_zeros(m))
        slots[k] = pos
        m &= m - 1


@always_inline
def _op_start_state[op: OnePass](input: Span[Byte, _], start: Int) -> Int:
    """The start state for a walk beginning at `start`, by the context
    of the byte before it."""
    comptime if (
        op.start_at0 == op.start_nl
        and op.start_at0 == op.start_other
        and op.start_at0 == op.start_word
    ):
        return op.start_at0
    else:
        if start == 0:
            return op.start_at0
        var b = input.unsafe_get(start - 1)
        comptime if op.start_nl != op.start_other:
            if b == CHAR_NEWLINE:
                return op.start_nl
        comptime if op.start_word != op.start_other:
            if is_word_byte(b):
                return op.start_word
        return op.start_other


@always_inline
def _op_match_ok[
    op: OnePass
](input: Span[Byte, _], end_pin: Int, flags: Int) -> Bool:
    """Does a state with match `flags` accept at `end_pin`? The
    conditions on the byte after the end resolve against the REAL input
    (not the pinned span), so `$` and `\\b` see the true neighbour."""
    if flags & Int(OP_MATCH) == 0:
        return False
    comptime if op.any_need:
        if flags & Int(_OP_NEED_ANY) != 0:
            var at_eof = end_pin >= len(input)
            if flags & Int(OP_NEED_EOL) != 0 and not at_eof:
                return False
            if (
                flags & Int(OP_NEED_EOL_ML) != 0
                and not at_eof
                and input.unsafe_get(end_pin) != CHAR_NEWLINE
            ):
                return False
            if flags & Int(OP_NEED_WORD) != 0 and (
                at_eof or not is_word_byte(input.unsafe_get(end_pin))
            ):
                return False
            if (
                flags & Int(OP_NEED_NONWORD) != 0
                and not at_eof
                and is_word_byte(input.unsafe_get(end_pin))
            ):
                return False
    return True


@always_inline
def _onepass_match_impl[
    origin: Origin,
    ne: Int,
    ns: Int,
    //,
    op: OnePass,
    table: StringLiteral,
    classes: Array[UInt8, ONEPASS_CLASS_LEN],
    eps: Array[UInt64, ne],
    states: Array[Int32, ns],
    num_slots: Int,
    accel: Bool,
](
    input: Span[Byte, origin],
    start: Int,
    end_pin: Int,
    mut slots: Array[Int, num_slots],
) -> Int:
    var tbl = table.ptr().unsafe_bitcast[Int32]()
    # `global_constant`, not `materialize`: on Mojo 1.3.0 `materialize` of
    # an Array is an `alloca` + a store of the whole constant at ANY size
    # (1.1.0 lowered arrays of >= EDFA_TABLE_MIN_BYTES to one shared
    # global), so these three padded arrays were rebuilt on the stack —
    # ~3 KB of stores, 13 ns of a 100 ns match() — on every walk.
    # `global_constant` reads static memory and takes no stack slot.
    ref cls = global_constant[classes]()
    ref ep = global_constant[eps]()
    ref st = global_constant[states]()
    var sid = _op_start_state[op](input, start)
    var row = sid * op.nclasses
    var pos = start
    # The pinned span: acceleration scans must not run past `end_pin`.
    var sub = input[0:end_pin]
    while pos < end_pin:
        comptime if accel:
            var unused = -1
            pos = _edfa_accel_skip[d=op.accel](sub, sid, pos, unused)
            if pos >= end_pin:
                break
        var v = Int(
            tbl[
                unsafe_offset=row
                + Int(cls.unsafe_get(Int(input.unsafe_get(pos))))
            ]
        )
        if v < 0:
            return -1
        var e = v >> _OP_EPS_SHIFT
        if e != 0:
            _op_apply(ep.unsafe_get(e), pos, slots)
        row = v & _OP_ROW_MASK
        sid = (v >> _OP_SID_SHIFT) & _OP_SID_MASK
        pos += 1
    var info = Int(st.unsafe_get(sid))
    if not _op_match_ok[op](input, end_pin, info & 0xFF):
        return -1
    _op_apply(ep.unsafe_get(info >> _OP_STATE_EPS_SHIFT), end_pin, slots)
    return end_pin


@always_inline
def onepass_match[
    origin: Origin,
    ne: Int,
    ns: Int,
    //,
    op: OnePass,
    table: StringLiteral,
    classes: Array[UInt8, ONEPASS_CLASS_LEN],
    eps: Array[UInt64, ne],
    states: Array[Int32, ns],
    num_slots: Int,
](
    input: Span[Byte, origin],
    start: Int,
    end_pin: Int,
    mut slots: Array[Int, num_slots],
) -> Int:
    """Anchored walk over exactly `[start, end_pin)`, writing the capture
    slots as it goes: `end_pin` when the walk survives and ends in a
    state that accepts there (its conditions on the byte after the end
    checked against the whole input), else -1 — a definitive answer, not
    a budget exhaustion: a one-pass DFA is exact, so there is nothing
    to fall back to.

    `slots` should hold -1 on entry for every group; a group the path
    does not pass keeps it. On -1 the slots may hold a partial walk's
    writes. `match()` passes `end_pin = len(input)` (Python's
    fullmatch); the capture lane's span confirm passes the span's end.

    Dispatches once per walk between an accelerated and a plain loop
    (see `edfa_full_match`): inputs too short for a vector chunk pay no
    per-byte acceleration checks.
    """
    comptime if _edfa_has_accel(op.accel):
        comptime W = simd_width_of[DType.uint8]()
        if end_pin - start >= W:
            return _onepass_match_impl[
                op=op,
                table=table,
                classes=classes,
                eps=eps,
                states=states,
                num_slots=num_slots,
                accel=True,
            ](input, start, end_pin, slots)
    return _onepass_match_impl[
        op=op,
        table=table,
        classes=classes,
        eps=eps,
        states=states,
        num_slots=num_slots,
        accel=False,
    ](input, start, end_pin, slots)
