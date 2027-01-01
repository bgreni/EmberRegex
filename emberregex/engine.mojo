"""Compile-time regex: pattern is parsed and NFA is built at compile time.

Usage:
    var re = Regex["\\d+\\.\\d+"]()
    var result = re.match(input)
    var result = re.search(input)

The pattern is parsed during compilation. Invalid patterns cause an abort
at compile time. The backtracking engine is specialized per-NFA-state via
comptime parameters: each state's instantiation keeps only the branch for
its own kind, so there is no runtime dispatch on state kind. See
backtrack.mojo for what that does and does not flatten.
"""


from .raw import (
    Raw,
    max,
    min,
    ordinal,
    range,
    span_cut,
)
from .constants import (
    CHAR_BACKSLASH,
    CHAR_CR,
    CHAR_GREATER_THAN,
    CHAR_G_LOWER,
    CHAR_LESS_THAN,
    CHAR_NEWLINE,
    CHAR_NINE,
    CHAR_ONE,
    CHAR_ZERO,
    is_crlf_line_start,
)
from .nfa import (
    RunEdge,
    nfa_bytes,
    runtime_nfa,
    apply_flags,
    _build_static_nfa,
    group_name_table,
    group_table_find,
    named_group_index,
    _nfa_has_backref,
    sbt_fallback,
    walk_size,
    split_cycle_flags,
    NFA,
    NFAStateKind,
)
from .ast import AnchorKind
from .result import MatchResult, string_of, text_of
from .utf8 import char_end, inside_char, next_boundary
from .template import (
    Template,
    append_group,
    Sheet,
    expand_template,
    static_template,
    template_error,
)
from .tokens import (
    TOK_FAILS,
    TOK_FAILS_SCAN,
    TOK_NEAR,
    TOK_STATES,
    _NearGate,
    _TokBytes,
    TokPlan,
    TokWindow,
    tok_absent,
    tok_next,
    tok_plan,
)
from .fallback import (
    EngineGaveUp,
    MatchLimitExceeded,
    SBT_HEAP_RETRY_BUDGET,
    SbtFallback,
    SbtMemo,
    sbt_backref_budget,
    sbt_backref_spent,
)
from .flags import RegexFlags
from .optimize import (
    _any_byte_bitmap,
    FilterPrefix,
    InnerLiteral,
    first_byte_bitmap_of,
    start_arm_bytes,
    LiteralAlt,
    extract_alt_prefix,
    extract_filter_prefix,
    extract_inner_literal,
    extract_literal_alternation,
    extract_literal_prefix,
    extract_literal_suffix,
    extract_first_byte_bitmap,
    bytes_in_front,
    extract_required_byte,
    extract_required_literals,
    extract_required_next,
    extract_match_sandwich,
    is_byte_chain,
    is_pure_literal,
    literal_alt_pack,
    literal_alt_unpack,
    leading_repeat,
    loop_body_bitmap,
    prefix_nfa,
    rev_inner_safe,
    select_probe_offsets,
    PROBE_RANKS,
    RANK_SHARES,
)
from .teddy import (
    teddy_full_match,
    teddy_match_at,
    teddy_search_forward,
)
from .simd_scan import (
    SHORT_MIN,
    first_lane_index,
    lane_bits,
    simd_find_any,
    _rare_scan_far,
    find_byte_short,
    simd_find_byte,
    simd_find_literal,
    simd_find_literal_lone,
    simd_find_literal_rare,
    simd_find_then,
)
from std.bit import count_leading_zeros, count_trailing_zeros, pop_count
from std.memory import bitcast
from std.memory.alloc import unsafe_alloc
from std.sys.intrinsics import unlikely
from .end_anchor import END_WINDOW, build_end_plan
from .gap import (
    GAP_NOT_BEGUN,
    GAP_ASK_REST,
    GapAt,
    GapPlan,
    build_gap_plan,
    build_gap_plans,
    gap_part_absent,
    gap_seek,
)
from .counting import (
    COUNT_ASK,
    COUNT_NEAR,
    COUNT_NEAR_BYTE,
    CountPlan,
    build_count_plan,
    count_walk,
)
from .bit_starts import (
    BIT_MAX_DENSITY,
    BIT_MIN_FIRST,
    BIT_MIN_STEPS,
    BIT_NEAR,
    BIT_REST,
    bits_find,
    build_bit_plan,
)
from .literal_list import (
    LIST_KINDS,
    LiteralList,
    least_splits,
    list_find,
    splits_and_last_kind,
)
from .class_runs import ByteSet, _mask64, _set_bits
from .constants import is_word_byte
from .fingerprint import (
    BYTE_PROBS,
    Fingerprint,
    NOT_IN_WORD,
    _state_set,
    bits_prob,
    alt_fingerprint,
    fingerprint_cost,
    fingerprint_holds,
    build_fingerprint,
    fp_lead_in,
    fingerprint_find,
)
from std.sys import simd_width_of
from std.sys.intrinsics import assume, likely, unlikely
from .charset import BITMAP_WIDTH
from .choices import (
    CH_AT_END,
    MATCH_LEN_MAX,
    LINE_NEEDS,
    SbtChoices,
    _fill_sets,
    _min_match_len,
    ends_with_input,
    lead_run,
    line_needs,
    match_lengths,
    most_bytes,
    shortest_nonempty,
)
from .class_runs import (
    ClassRuns,
    RunCursor,
    count_runs,
    next_lead,
    _first_tells,
    run_at_once,
    whole_run,
    run_next,
)
from .backtrack import (
    SbtDepthPlan,
    sbt_depth_plan,
    sbt_stack_bounds,
    sbt_stack_floor,
    SBT_BUDGET,
    sbt_backref_bounded,
    SBT_MEMO_BITS,
    SBT_WALK_STEPS,
    SBT_WALK_STEPS_PIKE,
    SbtGiveback,
    _sbt_is_simple_body,
    _sbt_first_byte_test,
    _sbt_single_byte,
    _sbt_arm_admits,
    _sbt_try_match,
    _SbtPlanOf,
    _SbtSt,
    SBT_LOOK_ROWS,
    SbtLoopMemo,
    sbt_look_rows,
    sbt_look_skip,
    sbt_memo_budget,
    sbt_memo_ok,
    sbt_memo_rows,
)
from .lazy_lf import (
    LLF_ID_MASK,
    LLF_MATCH_TAG,
    LLF_ROW_BYTES,
    LLF_START_TAG,
    LLF_UNKNOWN,
    LLK_BEFORE,
    LLK_DEAD_BEFORE,
    FarLF,
    FarLFStore,
    LazyLF,
    QuietNotes,
    _Cache,
    has_anchor,
    lazy_eligible,
    left_ctx,
)
from .lazy_look import LazySlots
from .static_dfa import (
    EagerDFA,
    _edfa_accel_beyond,
    _edfa_has_accel,
    _edfa_has_region,
    _eol_continuation_crosses_anchor,
    _eol_ml_continuation_consumes,
    _wb_cont_reaches_bol,
    _pivot_prefilter,
    build_eager_dfa,
    edfa_table_len,
    edfa_id_dtype,
    EDFA_UNDECIDED,
    edfa_anchored_probe,
    edfa_earliest_probe,
    edfa_attempt_at,
    edfa_full_match,
    edfa_match_at,
    edfa_match_at_adaptive,
    pivot_first_candidate,
    pivot_first_run,
)
from .static_lfdfa import build_lf_dfa
from .static_rdfa import (
    build_reverse_dfa,
    rdfa_find_start,
    rdfa_find_start_lim,
)
from std.builtin.globals import global_constant
from .ahead import (
    AHEAD_COUNT_FIRST,
    AHEAD_FIRST,
    AHEAD_LATER,
    Ahead,
    AheadTable,
    ahead_cell,
    looks_ahead,
)
from .static_bytes import int_arr, list_arr, static_bytes, table_bytes
from .sheng import (
    sheng_cap_for,
    sheng_full_match,
    sheng_masks_str,
    sheng_match_at,
    sheng_viable,
)
from .simd_kernels import (
    ByteBits,
    bits_of,
    HAS_FAST_BYTE_SHUFFLE,
    _class_contains,
    _class_hit,
    WORD_BITS,
    bits_count,
    class_masks,
    few_bytes,
    find_in_class,
    rfind_in_class,
    find_repeated_byte,
    find_word_start,
)
from .executor import (
    PikeVM,
    _LatePike,
    _VMBuffers,
    hbt_memo_words,
    heapbt_match,
    heapbt_match_limited,
    pike_run,
    HBT_GAVE_UP,
)
from std.collections import Array


@always_inline
def _sbt_run[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    mut slots: Array[Int, num_slots],
    mut memo: SbtMemo,
    end_at: Int = -1,
    stack_lo: Int = 0,
    stack_hi: Int = 0,
    loops_addr: Int = 0,
) raises EngineGaveUp -> Int:
    """Run backtracker with a fresh budget allocation.

    Raises if the budget is exhausted (work bound) or the walk ran out
    of stack (SBT_STACK_BUDGET), signaling that the result may be a
    false negative and a fallback engine should be used.

    Do NOT scale the budget with input length: for non-simple loops the
    recursion depth tracks consumed bytes, so a larger budget just means
    the walk spends longer before the stack guard concedes (before that
    guard counted bytes, it meant a stack overflow instead — measured:
    `(?:ab)+` on a 50KB input crashed under -D ASSERT=all).

    `memo` is the caller's (state, pos) bitset — see `_sbt_run_memo`. It
    starts empty, is filled by the first attempt that would otherwise have
    been handed to the Pike VM, and is then shared by every later attempt
    in the same walk: a subtree that failed at some position fails there
    whatever position the walk started from, so `search` and `findall`
    pay for the memo once instead of once per candidate.

    `loops_addr` is the address of the caller's `SbtLoopMemo`, or 0: like
    `memo`, it belongs to one walk over one input.
    """
    comptime nfa = _build_static_nfa(pattern)
    # Decl-level applies on the memoized NFA: cache hits on the entries
    # `Regex._cyclic` / `Regex._sbt_plan` filled (see `sbt_depth_plan`).
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    comptime memo_rows = sbt_memo_rows(nfa, plan.general_loop)
    comptime fallback = sbt_fallback(nfa)
    comptime if memo_rows > 0:
        if len(memo) != 0:
            # An earlier attempt in this walk already paid for the memo,
            # so stay on the memoized walker. A buffer sized for a
            # different input is stale, not a cache — drop it.
            comptime if fallback == SbtFallback.heap_memo:
                # The heap walk's memo has the same layout and says the
                # same thing (every SPLIT's failures, not only those of
                # the general loops), so the two walkers share it.
                if len(memo) == _sbt_memo_words(memo_rows, len(input)):
                    return _sbt_run_memo_or_heap[
                        pattern=pattern,
                        state_idx=state_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                    ](input, pos, slots, memo, end_at, stack_lo, stack_hi)
            else:
                if len(memo) == _sbt_memo_words(memo_rows, len(input)):
                    return _sbt_run_memoized[
                        pattern=pattern,
                        state_idx=state_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                    ](input, pos, slots, memo, end_at, stack_lo, stack_hi)
                memo.clear()
    # The Pike VM cannot execute BACKREF states. Behind the walk of such a
    # pattern is the heap walk, which writes down what failed with which
    # captures (`_HbtFails`); it is many times slower, so the budget is a
    # large one until the first give-up.
    # An atomic group rules the Pike VM out too, but such a pattern reads no
    # capture: its walk has a budget, and the heap walk behind it a failure
    # memo (`SbtFallback.heap_memo`). The memo lives in the caller's `memo`
    # list, so an attempt after the first give-up spends only a little
    # before it goes there.
    comptime unbudgeted = fallback != SbtFallback.pike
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
    var result = _sbt_try_match[
        pattern=pattern,
        state_idx=state_idx,
        num_slots=num_slots,
        anchored_end=anchored_end,
        memo_on=False,
    ](
        input,
        pos,
        slots,
        budget,
        memo_addr=loops_addr,
        stack_floor=sbt_stack_floor[plan.needs_guard](stack_lo, stack_hi),
        end_at=end_at,
    )
    comptime FREE = _SbtSt[pattern, state_idx].info.free(anchored_end)
    comptime guard not FREE or plan.general_loop else:
        return result
    if not FREE and budget < 0:
        comptime if fallback == SbtFallback.heap_memo:
            comptime NST = len(nfa.states)
            var words = hbt_memo_words(NST, len(input))
            if len(memo) != max(words, 1):
                # The first give-up on this input (or a stale buffer). A
                # one-word list stands for "too big for a memo".
                memo.fill(words)
            return _sbt_stack_continue[pattern=pattern, num_slots=num_slots](
                input,
                state_idx,
                pos,
                slots,
                anchored_end,
                end_at,
                memo.addr if words > 0 else 0,
            )
        elif unbudgeted:
            # The budget or the stack ran out. The Pike VM cannot run a
            # BACKREF, so the walk continues on the heap-stack
            # backtracker: the same leftmost-first walk over the
            # materialized NFA with its frames on the heap, bounded by
            # memory rather than by the thread's stack. Every SAVE on
            # the unwind restored its slot, so `slots` are as this
            # attempt found them and the restart is exact.
            sbt_backref_spent(memo, 0)
            return _sbt_stack_continue[pattern=pattern, num_slots=num_slots](
                input,
                state_idx,
                pos,
                slots,
                anchored_end,
                end_at,
                Int(Pointer(to=memo)),
            )
        else:
            comptime if memo_rows > 0:
                # The shapes that blow the budget are re-exploring
                # (state, pos) pairs. Build the memo and retry before
                # conceding the pattern to the Pike VM. A walk that ran
                # out of STACK instead gets one wasted retry — the memo
                # prunes repeated subtrees, it cannot make the deepest
                # one shallower — and that retry is bounded by the same
                # SBT_STACK_BUDGET.
                if result < 0:
                    return _sbt_run_memo[
                        pattern=pattern,
                        state_idx=state_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                    ](input, pos, slots, memo, end_at, stack_lo, stack_hi)
            raise EngineGaveUp.sbt_budget
    # An attempt that fails within its budget may still have cost a pass
    # over the rest of the input, and the next one the same: `(?:\\w++ )+!`
    # over words. The attempts of one walk that recurse per byte add up
    # what they spend, and past SBT_WALK_STEPS per byte the walk goes on
    # with its memo (or, without one, on the Pike VM).
    comptime if fallback == SbtFallback.heap:
        comptime if not sbt_backref_bounded(nfa, plan.general_loop):
            sbt_backref_spent(memo, budget)
    elif plan.general_loop:
        if result < 0 and loops_addr != 0:
            var spent = Pointer[Int, MutAnyOrigin](
                unsafe_from_address=loops_addr
            )
            spent[] += SBT_BUDGET - budget
            # Where only the Pike VM is left, it has to be worth its price.
            var per_byte = SBT_WALK_STEPS
            comptime if fallback == SbtFallback.pike:
                if (
                    memo_rows == 0
                    or memo_rows * (len(input) + 1) > SBT_MEMO_BITS
                ):
                    per_byte = SBT_WALK_STEPS_PIKE
            if spent[] > SBT_BUDGET + per_byte * pos:
                comptime if memo_rows > 0:
                    if memo_rows * (len(input) + 1) <= SBT_MEMO_BITS:
                        memo.fill(_sbt_memo_words(memo_rows, len(input)))
                comptime if fallback == SbtFallback.pike:
                    if len(memo) == 0:
                        raise EngineGaveUp.sbt_budget
                else:
                    if len(memo) == 0:
                        # No memoized walker (a lookaround), or the bitset
                        # is too big for it: the heap walk's.
                        comptime NST = len(nfa.states)
                        var words = hbt_memo_words(NST, len(input))
                        if words > 0:
                            memo.fill(words)
    return result


@no_inline
def _sbt_run_memo_or_heap[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool,
](
    input: Span[Byte, origin],
    pos: Int,
    mut slots: Array[Int, num_slots],
    mut memo: SbtMemo,
    end_at: Int,
    stack_lo: Int,
    stack_hi: Int,
) -> Int:
    """`_sbt_run_memoized` for a pattern the Pike VM cannot run (an
    ATOMIC): where that gives up, it empties the memo, and the attempt is
    made again on the heap walk over a new one."""
    try:
        return _sbt_run_memoized[
            pattern=pattern,
            state_idx=state_idx,
            num_slots=num_slots,
            anchored_end=anchored_end,
        ](input, pos, slots, memo, end_at, stack_lo, stack_hi)
    except:
        comptime NST = len(_build_static_nfa(pattern).states)
        var words = hbt_memo_words(NST, len(input))
        memo.fill(words)
        return _sbt_stack_continue[pattern=pattern, num_slots=num_slots](
            input,
            state_idx,
            pos,
            slots,
            anchored_end,
            end_at,
            memo.addr if words > 0 else 0,
        )


@no_inline
def _sbt_stack_continue[
    origin: Origin, //, pattern: String, num_slots: Int
](
    input: Span[Byte, origin],
    state_idx: Int,
    pos: Int,
    mut slots: Array[Int, num_slots],
    anchored_end: Bool,
    end_at: Int,
    memo_addr: Int = 0,
) -> Int:
    """Finish the attempt of a pattern the Pike VM cannot run (a BACKREF,
    an ATOMIC) on the heap-stack backtracker after the specialized walk's
    stack guard tripped, or its budget ended. `memo_addr` is
    `heapbt_match`'s.

    One out-of-line instantiation per pattern (not inlined into every
    `_sbt_run` site), elaborated only for such patterns — `_sbt_run`
    names it under `comptime if` — so no other pattern's binary pays for
    the runtime NFA copy or the engine."""
    # (The walk may have matched with its budget spent: a reference would read
    # what that left.)
    slots = Array[Int, num_slots](fill=-1)
    var rt = runtime_nfa[pattern]()
    comptime reads = sbt_fallback(_build_static_nfa(pattern)) == .heap
    return heapbt_match[num_slots=num_slots, reads=reads](
        rt, input, state_idx, pos, slots, anchored_end, end_at, memo_addr
    )


@always_inline
def _sbt_memo_words(rows: Int, input_len: Int) -> Int:
    """Words of bitset for `rows` memo rows over an input of `input_len`
    bytes (positions run 0..input_len inclusive)."""
    return (rows * (input_len + 1) + 63) >> 6


def _sbt_run_memo[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    mut slots: Array[Int, num_slots],
    mut memo: SbtMemo,
    end_at: Int = -1,
    stack_lo: Int = 0,
    stack_hi: Int = 0,
) raises EngineGaveUp -> Int:
    """Second attempt at a run that exhausted SBT_BUDGET, this time with a
    (state, pos) memo (see backtrack.mojo).

    Deliberately not the first attempt. The bitset is
    `general_splits * (len(input) + 1)` bits that have to be zeroed, and
    the memoized walker is a whole second instantiation of the
    backtracker, so runs that fit in the budget — every run of every
    pattern that is not pathological — keep exactly the code and the cost
    they had before the memo existed. The buffer is the caller's, so once
    one attempt has built it, the rest of that walk starts memoized.

    Restarting is safe: the walkers only ever WRITE capture slots, and
    every SAVE restores its slot when its subtree fails, so the -1 this is
    called on leaves `slots` as the first attempt found them.

    Invariant the whole scheme rests on: **bits are only ever consulted
    after an attempt that returned normally.** A bit means "this subtree
    was explored to completion and failed", but an attempt that runs out
    of budget or depth marks every general SPLIT it unwinds through, and
    those subtrees were cut off rather than refuted. `_sbt_run_memoized`
    therefore throws the buffer away before raising, so no later attempt —
    in this walk or a future one — can read an aborted attempt's bits.
    """
    comptime nfa = _build_static_nfa(pattern)
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    comptime memo_rows = sbt_memo_rows(nfa, plan.general_loop)
    if memo_rows * (len(input) + 1) > SBT_MEMO_BITS:
        # Wider than the memo cap — hand it to the fallback engine rather
        # than allocate an unbounded bitset.
        raise EngineGaveUp.sbt_budget
    memo.fill(_sbt_memo_words(memo_rows, len(input)))
    return _sbt_run_memoized[
        pattern=pattern,
        state_idx=state_idx,
        num_slots=num_slots,
        anchored_end=anchored_end,
    ](input, pos, slots, memo, end_at, stack_lo, stack_hi)


def _sbt_run_memoized[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    mut slots: Array[Int, num_slots],
    mut memo: SbtMemo,
    end_at: Int = -1,
    stack_lo: Int = 0,
    stack_hi: Int = 0,
) raises EngineGaveUp -> Int:
    """One attempt on the memoized walker, over a buffer that is already
    sized and zeroed for this input.

    A separate instantiation from the ordinary walk (`memo_on`), so the
    memo costs the fast path nothing — not even a branch. Not inlined:
    this is the pathological lane.

    The budget here is NOT SBT_BUDGET. This attempt is a gamble placed
    against a fallback (the Pike VM) whose cost is one pass over the same
    (state, position) table, so it gets a table-proportional allowance and
    concedes once it is clear memoization is not collapsing the search —
    see `sbt_memo_budget`.
    """
    comptime nfa = _build_static_nfa(pattern)
    comptime cyclic = split_cycle_flags(nfa)
    comptime plan = sbt_depth_plan(nfa, cyclic)
    comptime memo_rows = sbt_memo_rows(nfa, plan.general_loop)
    var budget = sbt_memo_budget(memo_rows, len(input))
    var result = _sbt_try_match[
        pattern=pattern,
        state_idx=state_idx,
        num_slots=num_slots,
        anchored_end=anchored_end,
        memo_on=True,
    ](
        input,
        pos,
        slots,
        budget,
        memo_addr=memo.addr,
        stack_floor=sbt_stack_floor[plan.needs_guard](stack_lo, stack_hi),
        end_at=end_at,
    )
    if budget < 0:
        # An aborted attempt leaves POISONED bits: every general SPLIT on
        # the unwind marks itself, but those subtrees were cut off, not
        # refuted. Drop the whole buffer rather than let a later attempt
        # read them as failures — the caller is going to the Pike VM
        # anyway, and a future caller that retried in-place would silently
        # miss matches.
        memo.clear()
        raise EngineGaveUp.sbt_budget
    return result


@always_inline
def _leads_with_word_boundary(nfa: NFA) -> Bool:
    """Comptime: the start reaches a `\\b`, or the start of a word (whole
    or half), through SAVEs alone. Before a word byte all three say that
    none is on the left."""
    var s = nfa.start
    while s >= 0 and nfa.states[s].kind == NFAStateKind.save:
        s = nfa.states[s].out1
    if s < 0:
        return False
    match nfa.states[s].anchor_type:
        case .word_boundary | .word_start | .word_start_half:
            return True
        case _:
            return False


def _bitmap_within_words(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Bool:
    """Comptime: every byte of the (first-byte) bitmap is a word byte —
    never true of a nullable pattern, whose bitmap is all ones."""
    return (bitcast[DType.uint64, 4](bitmap) & ~WORD_BITS).reduce_or() == 0


def _skip_saves(nfa: NFA, start: Int) -> Int:
    """Comptime: the first state from `start` that is neither a SAVE nor
    the one-armed SPLIT a flag group leaves behind. (There is one: MATCH, at
    the end.)"""
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = start
    while True:
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .save:
                s = st.out1
            case .split if st.out2 < 0:
                s = st.out1
            case _:
                return s


# States `_lead_loop_class` follows before the loop (`\\w{8,}=` has seven).
comptime LEAD_CHAIN_MAX = 32
# Bytes of a leading run skipped one at a time before the vector scan.
comptime LEAD_SKIP_SCALAR = 16


def _lead_loop_class(
    nfa: NFA, start: Int = -1
) -> Tuple[Bool, SIMD[DType.uint8, BITMAP_WIDTH], Bool]:
    """Comptime: (True, C, same) when every match (or every way from state
    `start` on, if there is one) opens (through SAVEs)
    with a loop over the one-byte class C, after at most one byte of a
    class A inside C and any number of bytes of C itself — `C+`, `C*`,
    `[a-z_]\\w*`, `\\w{3,}`, `<.*?` — and no backreference makes an
    attempt depend on where it started. `same` is A == C.

    Then an attempt that fails at p, where p holds a byte of A, fails
    from every later start p' inside p's run of C bytes: with k states
    before the loop, p' reaches the loop's exit at p' + k .. run end,
    and p's attempt, whose own k bytes are in the run too, tried the
    same continuation at every one of those."""
    var none = (False, SIMD[DType.uint8, BITMAP_WIDTH](0), False)
    if _nfa_has_backref(nfa):
        return none
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = start if start >= 0 else nfa.start
    # The first state's class, and the class every later one must have.
    var first = SIMD[DType.uint8, BITMAP_WIDTH](0)
    var rest = SIMD[DType.uint8, BITMAP_WIDTH](0)
    for k in range(LEAD_CHAIN_MAX):
        s = _skip_saves(nfa, s)
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                var b = st.out1 if st.greedy else st.out2
                if b < 0 or b >= n or sp[unsafe_offset=b].out1 != s:
                    return none
                var c = loop_body_bitmap(nfa, b)
                # Empty: the body is not one consuming state.
                if (
                    c.reduce_or() == 0
                    or (k >= 1 and (first & ~c).reduce_or() != 0)
                    or (k >= 2 and rest.ne(c).reduce_or())
                ):
                    return none
                if k > 0 and not first.ne(_any_byte_bitmap()).reduce_or():
                    # What tells an attempt that began in the run from one
                    # that did not is `_first_byte_bitmap`, which has the
                    # newline that `.` does not take. The run of `.` has not:
                    # shorter, and right for the rest of C too.
                    return (True, first, True)
                return (True, c, k == 0 or not first.ne(c).reduce_or())
            case .char | .charset | .any:
                var c = loop_body_bitmap(nfa, s)
                if k == 0:
                    first = c
                elif k == 1:
                    rest = c
                elif rest.ne(c).reduce_or():
                    return none
                s = st.out1
            case _:
                return none
    return none


@always_inline
def _past_run[
    C: SIMD[DType.uint8, BITMAP_WIDTH]
](input: Span[Byte, _], pos: Int) -> Int:
    """The end of the run of bytes of `C` at `pos`; `pos` where there is
    none."""
    comptime km = class_masks(bitcast[DType.uint64, 4](~C))
    # A byte at a time first: the walk of a short run is a chain of predicted
    # branches, and the next attempt starts on it, where the vector scan's
    # answer is waited for (finditer of `(\\w+) (\\w+)` over short words +30 %).
    var n = len(input)
    var p = pos
    var near = min(pos + LEAD_SKIP_SCALAR, n)
    while p < near and not _class_contains[kind=km[0], t0=km[1], t1=km[2]](
        input.unsafe_get(p)
    ):
        p += 1
    if p < near or p >= n:
        return p
    return find_in_class[kind=km[0], t0=km[1], t1=km[2]](input, p)


# An empty match at one position in so many asks how long the run is that it
# lies in (`_lane_empty_run`): asking at each cost a text without long runs
# 4 ns per match, and a long run is walked at most this many times.
comptime QUIET_STEP = 8


@no_inline
def _quiet_until[
    C: SIMD[DType.uint8, BITMAP_WIDTH]
](input: Span[Byte, _], pos: Int) -> Int:
    """After an empty match at `pos` of a pattern with this `_lane_empty_run`
    class: up to here all matches are empty."""
    return _past_run[C](input, pos)


def _steps_to_split(nfa: NFA) -> Int:
    """Comptime: the backtracker steps an attempt can spend before it
    enters a loop: the states from the start to the first SPLIT, a run of
    equal classes counted once (`\\w{3,}` is one step of the walk). An
    attempt that failed within them did a constant amount of work."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = nfa.start
    var steps = 0
    var prev = SIMD[DType.uint8, BITMAP_WIDTH](0)
    while s >= 0 and s < n and steps < LEAD_CHAIN_MAX:
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset | .any:
                var c = loop_body_bitmap(nfa, s)
                if c.ne(prev).reduce_or():
                    steps += 1
                prev = c
            case .save | .anchor:
                steps += 1
            case .split if st.out2 < 0:
                steps += 1
            case _:
                return steps
        s = st.out1
    return steps


def _attempts_linear(
    nfa: NFA,
    lead: Tuple[Bool, SIMD[DType.uint8, BITMAP_WIDTH], Bool],
    first: SIMD[DType.uint8, BITMAP_WIDTH],
    max_arms: Int = LINEAR_MAX_ARMS,
) -> Bool:
    """Comptime: do the anchored attempts of one search cost linear time
    together, when each failed one is followed by the next candidate past
    its leading run (`Regex._bt_fail_next`)?

    One attempt must take each of its simple loops once: the loop is
    possessive (its exit cannot start on a byte it eats), or its exit reaches MATCH through
    SAVEs, or through one byte and SAVEs (`<(.*?)>`: the first position
    that byte is at decides). And no byte may be in the loops of an
    unbounded number of attempts: either a loop's class holds no byte a
    match can start with (`first`), so its runs hold no candidate, or it
    is inside the leading loop's class C, whose runs hold one candidate
    each; an attempt crosses at most as many runs as the pattern has
    loops. `(\\w+)=(\\d+);`, `(\\w+)\\s+(\\w+)`, `"([^"]*)": (\\d+)` and any
    fixed-length pattern pass; `(\\w+)=(.*);` (every attempt walks the
    rest of the line) and `(\\w*)a(b|c)` (one attempt gives the run back
    a byte at a time) do not.

    A `(?m)^` pattern is attempted at line starts, so there a class without
    `\\n` is enough: its runs hold no second candidate."""
    var n = len(nfa.states)
    if n > LINEAR_MAX_STATES:
        return False
    var sp = Raw(nfa.states.unsafe_ptr())
    var arms = 0
    comptime NL = Int(CHAR_NEWLINE)
    var by_line = nfa.start_anchor == AnchorKind.bol_multiline
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        if st.kind != NFAStateKind.split or st.out2 < 0:
            continue
        var body = st.out1 if st.greedy else st.out2
        var e = st.out2 if st.greedy else st.out1
        if not _sbt_is_simple_body(nfa, i, body):
            arms += 1
            if arms > max_arms:
                return False
            continue
        var c = loop_body_bitmap(nfa, body)
        if (
            (c & first).reduce_or() != 0
            and not (lead[0] and (c & ~lead[1]).reduce_or() == 0)
            and not (by_line and (c[NL >> 3] >> UInt8(NL & 7)) & 1 == 0)
        ):
            return False
        var x = _skip_saves(nfa, e)
        match sp[unsafe_offset=x].kind:
            case .`match`:
                continue
            case .char | .charset | .any:
                x = _skip_saves(nfa, sp[unsafe_offset=x].out1)
                if sp[unsafe_offset=x].kind == NFAStateKind.match:
                    continue
            case _:
                pass
        var fb = first_byte_bitmap_of(nfa, e)
        if fb.can_be_empty or (fb.bitmap & c).reduce_or() != 0:
            return False
    return True


# A first-byte class resumes the leftmost-first walk from its scan (the
# restart stops) only below this estimated frequency (`_byte_set_weight`;
# `e` is ~0.8, whitespace ~1.8, ASCII letters ~5.7): quotes-led
# `["'][^"']{0,30}[?!.]["']` 244 -> 205 us and `\\s`-led
# `\\s[a-zA-Z]{0,12}ing\\s` 154 -> 139 us on sherlock, while the
# letter-led `[a-zA-Z]+ing` went 468 -> 1586 us, re-entering the walk at
# every word.
comptime LF_STOP_MAX_WEIGHT = 3.0


def _plan_rival(
    prefix: List[UInt8],
    caseless: List[Bool],
    pivot: Int,
    lit: InnerLiteral,
    first: SIMD[DType.uint8, BITMAP_WIDTH],
    word_start: Bool,
) -> Float64:
    """Comptime: how often, per byte of text, the best scan a pattern has
    without a fingerprint would stop: for its first byte (`word_start`: at
    the start of a word), its pivot byte, or the two rarest bytes of its
    required literal. Each of those tests less than a fingerprint does, so
    that one has to stop half as often."""

    def share(b: Int, cl: Bool) -> Float64:
        return BYTE_PROBS[b] + (BYTE_PROBS[b - 32] if cl else 0.0)

    var d = bits_prob(bitcast[DType.uint64, 4](first))
    if word_start:
        d *= NOT_IN_WORD
    if len(prefix) == 1:
        d = share(Int(prefix[0]), caseless[0])
    if pivot >= 0:
        d = min(d, share(pivot, False))
    if lit.valid:
        if len(lit.bytes) == 1:
            d = min(d, share(Int(lit.bytes[0]), lit.caseless[0]))
        else:
            var at = select_probe_offsets(lit.bytes, lit.caseless)
            d = min(
                d,
                share(Int(lit.bytes[at[0]]), lit.caseless[at[0]])
                * share(Int(lit.bytes[at[1]]), lit.caseless[at[1]]),
            )
    return 0.5 * d


def _byte_set_weight(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Float64:
    """Comptime: estimated frequency of the bitmap's bytes in text, the
    sum of their RANK_SHARES (as Teddy's rare-byte plan scores a byte
    set)."""
    var t = 0.0
    for b in range(256):
        if (bitmap[b >> 3] >> UInt8(b & 7)) & 1 != 0:
            t += RANK_SHARES[b]
    return t


def _is_bitmap_useful(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Bool:
    """Check if the first-byte bitmap filters any bytes (not all 0xFF)."""
    return bitmap.ne(UInt8(0xFF)).reduce_or()


enum ScanStep:
    """How a scan gets from one start to the next one worth trying."""

    case byte
    """The next byte: byte mode, and a UTF-8 pattern with a byte part
    (`NFA.byte_part`), whose matches may start on any byte. Where such a
    pattern can match empty, the scan refuses the empty matches inside a
    character (`Regex._refused`)."""
    case lead_byte
    """The next byte that is no continuation byte: a UTF-8 pattern whose
    matches all begin with a character."""
    case character
    """The next character boundary (`next_boundary`, utf8.mojo): a UTF-8 pattern
    that can match empty, also beside a byte that belongs to no
    character."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


@always_inline
def _scan_bump[
    origin: Origin, //, step: ScanStep
](bytes: Span[Byte, origin], pos: Int) -> Int:
    """Advance the iteration-scan cursor one position past `pos`, see
    `ScanStep`. Every engine (Python, PCRE2, Perl, Ruby, JS, Rust regex)
    reports zero-width matches at character boundaries only, so the
    verbs' empty-match/failed-attempt bumps must not leave the cursor
    mid-codepoint, unless something non-empty can start there."""
    comptime match step:
        case .byte:
            return pos + 1
        case .lead_byte:
            var p = pos + 1
            while p < len(bytes) and (bytes.unsafe_get(p) & 0xC0) == 0x80:
                p += 1
            return p
        case .character:
            return next_boundary(bytes, pos)


# `Regex._lf_next_line`: lines it crosses one at a time before it scans for
# a byte that can start a match, and the bytes such a scan has to gain.
comptime LINE_HOPS = 4
comptime LINE_SCAN_NEAR = 128
# `Regex._bt_next_bol`: failed attempts in front of a scan for a line that has
# what the lookaheads ask for. Where most lines have it, every scan is lost.
comptime LINE_TRIES = 2


@always_inline
def _line_with[
    origin: Origin, //, needs: SIMD[DType.uint8, BITMAP_WIDTH]
](input: Span[Byte, origin], pos: Int) -> Int:
    """The start of the first line, from the line start `pos` on, that has a
    byte of `needs`; -1 for none."""
    comptime km = class_masks(bitcast[DType.uint64, 4](needs))
    comptime nl = class_masks(
        SIMD[DType.uint64, 4](UInt64(1) << UInt64(CHAR_NEWLINE), 0, 0, 0)
    )
    comptime V = simd_width_of[DType.uint8]()
    if pos + V <= len(input):
        # This line has one as a rule, and near its start: then the lowest
        # bit of the two masks is not the newline's.
        var v = (
            Pointer(input.unsafe_ptr())
            .unsafe_offset(pos)
            .unsafe_load[width=V]()
        )
        var ends = lane_bits(v.eq(CHAR_NEWLINE))
        var hits = lane_bits(_class_hit[kind=km[0], t0=km[1], t1=km[2]](v))
        if hits & (ends ^ (ends - 1)) != 0:
            return pos
    var at = find_in_class[kind=km[0], t0=km[1], t1=km[2]](input, pos)
    if at >= len(input):
        return -1
    return rfind_in_class[kind=nl[0], t0=nl[1], t1=nl[2]](input, at, pos)


@always_inline
def _line_start_after[
    origin: Origin, //, crlf: Bool
](input: Span[Byte, origin], pos: Int) -> Int:
    """The first line start past `pos`, or -1: the position behind the next
    `\\n`, and with `crlf` (`AnchorKind.bol_crlf`) behind a `\\r` too, or
    behind both bytes of a `\\r\\n`.

    The byte at `pos` is looked at before the scan is called: a blank
    line, and a match that reached the end of its line, stop there."""
    var n = len(input)
    comptime if crlf:
        var i = pos
        if i >= n:
            return -1
        var b = input.unsafe_get(i)
        if b != CHAR_NEWLINE and b != CHAR_CR:
            comptime ends = SIMD[DType.uint8, 4](CHAR_NEWLINE, CHAR_CR, 0, 0)
            i = simd_find_any[n=2, targets=ends](input, i + 1)
            if i < 0:
                return -1
            b = input.unsafe_get(i)
        i += 1
        if b == CHAR_CR and i < n and input.unsafe_get(i) == CHAR_NEWLINE:
            i += 1
        return i
    else:
        if pos < n and input.unsafe_get(pos) == CHAR_NEWLINE:
            return pos + 1
        var i = simd_find_byte(input, CHAR_NEWLINE, pos)
        return i + 1 if i >= 0 else -1


@always_inline
def _clamped(pos: Int, length: Int) -> Int:
    """`pos` brought into `0 .. length`. Written so that the constant 0, where
    most calls begin, stays one: every test of the start then folds away."""
    return 0 if pos <= 0 else min(pos, length)


@always_inline
def _window(length: Int, pos: Int, endpos: Int) -> Tuple[Int, Int]:
    """Python's `pos` / `endpos`, clamped to an input of `length` bytes:
    `(start, end)`. The input is cut at `end` (`$`, `\\b` and lookahead
    see it end there); the bytes before `start` stay context. `start` is
    NOT clamped to `end`: a start beyond the cut matches nothing, not even
    empty (`re.compile("").search("abc", 2, 1)` is None)."""
    var end = length
    if endpos < length:
        end = max(endpos, 0)
    return (_clamped(pos, length), end)


def _window_bytes[
    origin: Origin, //
](input: Span[Byte, origin], pos: Int, endpos: Int) -> Span[Byte, origin]:
    """The bytes of the window, empty when it is upside down."""
    var w = _window(len(input), pos, endpos)
    return input[min(w[0], w[1]) : w[1]]


def _has_alternation_splits(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Return True if the NFA has SPLIT states that are alternations (not quantifier loops).

    Quantifier loops (*, +, {n,}) create cyclic SPLITs that the backtracker's
    simple loop optimization already handles in O(n). Only genuine alternation
    SPLITs (from `a|b` patterns) benefit from DFA state merging. If all SPLITs
    are quantifier loops, the backtracker is already near-optimal.

    No-op SPLITs (out2 == -1, e.g. from empty inline-flag groups like `(?m)`)
    have only one live arm and don't create real branching, so they're skipped.
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .split:
                # If this SPLIT doesn't form a cycle, it's an alternation
                # — DFA helps
                if st.out2 != -1 and not cyc[unsafe_offset=i]:
                    return True
            case _:
                pass
    return False


def _quantifier_has_suffix(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Return True if any quantifier loop's exit leads to consuming states.

    When a greedy quantifier (e.g. `.*`, `\\w+`) is followed by more pattern
    (e.g. `.*x`), the backtracker must try every position from max to min on
    failure. The DFA handles this in a single forward pass. Detecting this
    pattern lets us prefer DFA for these cases.
    """
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    # One scratch for every loop's walk: the visited mark of a walk is the
    # loop's own index.
    var stamp = List[Int](unsafe_uninit_length=num_states + 1)
    var stack = List[Int](unsafe_uninit_length=2 * num_states + 2)
    var mp = Raw(stamp.unsafe_ptr())
    for i in range(num_states):
        mp[unsafe_offset=i] = -1
    for i in range(num_states):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .split:
                pass
            case _:
                continue
        if not cyc[unsafe_offset=i]:
            continue
        # This is a quantifier loop. Check if the exit branch (out2 for
        # greedy, out1 for lazy) leads to consuming states before MATCH.
        var exit_idx = st.out2 if st.greedy else st.out1
        if _reaches_consuming_before_match(nfa, exit_idx, stamp, i, stack):
            return True
    return False


def _has_general_loop(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Return True if some loop's body is more than one consuming state
    (`(?:ab)+`, `(?:\\d\\d)*`).

    The backtracker runs such a loop by recursion — a frame and two or
    more steps per iteration — so a long match first runs out of
    SBT_BUDGET or of stack and is then redone on the Pike VM: `(?:ab)+`
    held 1.4-1.9 ns per byte up to 100 KB and cost 12-22 from 150 KB on.
    A table walks it at 0.4-0.6 ns per byte at any length."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    for i in range(len(nfa.states)):
        ref s = sp[unsafe_offset=i]
        match s.kind:
            case .split:
                pass
            case _:
                continue
        if s.out2 == -1 or not cyc[unsafe_offset=i]:
            continue
        var body = s.out1 if s.greedy else s.out2
        if not _sbt_is_simple_body(nfa, i, body):
            return True
    return False


def _tries_first(nfa: NFA) -> Bool:
    """Comptime: is `nfa` little code for the backtracker and much work for a
    determinizer that starts from nothing? Little code: at most
    LLF_TRY_MAX_CODE consuming states, a chain over one byte set (`x{0,100}`,
    which is one loop there) counted once. Much work: such a chain of
    LLF_TRY_MIN_CHAIN states over a set that most text is made of. How far
    along it a walk is makes a state, for each start that is still alive."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var code = 0
    var chain = 0
    var window = False
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        if not st.kind.is_consuming():
            continue
        var o = st.out1
        if o >= 0 and o < n and sp[unsafe_offset=o].kind == NFAStateKind.split:
            var o2 = sp[unsafe_offset=o].out2
            o = sp[unsafe_offset=o].out1
            if o != i and _same_bytes(nfa, i, o2):
                o = o2
        if o != i and _same_bytes(nfa, i, o):
            chain += 1
            continue
        code += 1
        if (
            chain >= LLF_TRY_MIN_CHAIN
            and bits_prob(_state_set(nfa, i)) >= LLF_TRY_WIDE
        ):
            window = True
        chain = 0
    return window and code <= LLF_TRY_MAX_CODE


def _has_wide_loop(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Comptime: does a loop take the bytes that most text is made of
    (LLF_TRY_WIDE)?"""
    var sp = Raw(nfa.states.unsafe_ptr())
    var cp = Raw(cyclic.unsafe_ptr())
    for i in range(len(nfa.states)):
        if (
            cp[unsafe_offset=i]
            and sp[unsafe_offset=i].kind.is_consuming()
            and bits_prob(_state_set(nfa, i)) >= LLF_TRY_WIDE
        ):
            return True
    return False


def _same_bytes(nfa: NFA, a: Int, b: Int) -> Bool:
    """Comptime: are `a` and `b` consuming states over one byte set?"""
    if b < 0 or b >= len(nfa.states):
        return False
    var sp = Raw(nfa.states.unsafe_ptr())
    return (
        sp[unsafe_offset=b].kind.is_consuming()
        and _state_set(nfa, a).eq(_state_set(nfa, b)).reduce_and()
    )


def _reaches_consuming_before_match(
    nfa: NFA, start: Int, mut stamp: List[Int], mark: Int, mut stack: List[Int]
) -> Bool:
    """Return True if following epsilon transitions from start reaches a
    consuming state (CHAR/CHARSET/ANY) before hitting MATCH. The caller
    owns the scratch: `stamp[s] == mark` is this walk's visited flag (one
    entry per state, `mark` unused before), `stack` holds two entries per
    state plus one."""
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var seen = Raw(stamp.unsafe_ptr())
    var st = Raw(stack.unsafe_ptr())
    st[unsafe_offset=0] = start
    var top = 1
    while top > 0:
        top -= 1
        var idx = st[unsafe_offset=top]
        if idx < 0 or idx >= num_states or seen[unsafe_offset=idx] == mark:
            continue
        seen[unsafe_offset=idx] = mark
        ref x = sp[unsafe_offset=idx]
        match x.kind:
            case .char | .charset | .any:
                return True
            case .match:
                # reached MATCH without consuming — this path is fine
                pass
            case .split:
                st[unsafe_offset=top] = x.out1
                st[unsafe_offset=top + 1] = x.out2
                top += 2
            case .save:
                st[unsafe_offset=top] = x.out1
                top += 1
            case .anchor:
                if (
                    nfa.start_anchor == AnchorKind.none
                    and x.anchor_type.is_eol_kind()
                ):
                    # A line-end check after the loop fails for every run
                    # that does not end a line: unanchored `(?m)\\w+$`
                    # attempts each word and keeps one per line, where the
                    # table walk decides in one pass. (A `^`-led pattern
                    # is attempted once per line anyway.)
                    return True
                st[unsafe_offset=top] = x.out1
                top += 1
            case _:
                pass
    return False


def _dfa_end_is_leftmost_first(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """Comptime: True when the DFA's leftmost-longest end always equals the
    backtracker's leftmost-first end, letting `_dfa_prefix_end` report it
    and the leftmost-first lane try its first candidate anchored on the
    classic table (`Regex._lf_anchored_classic`).

    Two independent sufficient conditions, either of which proves
    equality (see the helpers):

    - `_lf_end_single_loop`: one greedy quantifier loop with a
      branch-free deterministic suffix. The suffix may share first bytes
      with the loop body (`[a-z]+x[0-9]` — the loop eats the `x`, then
      gives it back to the fixed suffix); the unique backtrack amount
      keeps first == longest.
    - `_lf_end_deterministic`: every greedy two-armed SPLIT branches on
      DISJOINT first-byte sets (arms never both viable), so there is a
      single match path — UTF-8 property tries, `a|b`, `a+(b|c)`.

    Rejected by both (priority CAN pick a shorter end than longest): a
    lazy quantifier; overlapping alternation arms (`a|ab` on "aab": first
    end 2, longest 3); two loops whose seam overlaps (`a*(?:ab)*`).
    """
    if nfa.has_lazy:
        return False
    if _lf_end_single_loop(nfa, cyclic):
        return True
    return _lf_end_deterministic(nfa)


def _lf_end_single_loop(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """One greedy loop, branch-free deterministic suffix (see caller).

    With a single greedy loop and a suffix that reaches MATCH through
    consuming/anchor/save states only, the backtracker's first success
    uses the maximal repetition count that still lets the fixed suffix
    match, which is also the longest end.
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var cycle_split = -1
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        if st.out2 < 0:
            continue  # (A single-armed epsilon SPLIT too.)
        # An alternation's arm priority affects the end, and so may a second
        # quantifier loop.
        if (
            not st.greedy
            or not Raw(cyclic.unsafe_ptr())[unsafe_offset=i]
            or cycle_split >= 0
        ):
            return False
        cycle_split = i
    if cycle_split < 0:
        return True  # branch-free pattern: only one possible end
    var idx = sp[unsafe_offset=cycle_split].out2
    # (No loop without a second two-armed SPLIT: the walk comes to an end.)
    while True:
        ref st = sp[unsafe_offset=idx]
        match st.kind:
            case .match:
                return True
            case .char | .charset | .any | .anchor | .save:
                pass
            case .split if st.out2 < 0:
                pass
            case _:
                return False
        idx = st.out1


def _lf_end_deterministic(nfa: NFA) -> Bool:
    """Every greedy two-armed SPLIT branches on disjoint first bytes
    (`_fill_sets`).

    Then at every choice point the next input byte selects at most one
    arm, so the higher-priority (leftmost-first) arm can never end sooner
    than the lower-priority one: leftmost-first == leftmost-longest.
    Assumes `not nfa.has_lazy`.
    """
    var ch = SbtChoices(len(nfa.states))
    if not _fill_sets(nfa, ch) or not ch.plain:
        return False
    var sets = Raw(ch.pinned.unsafe_ptr())
    for i in range(len(nfa.states)):
        ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=i]
        if st.out2 < 0:
            continue
        # A greedy arm that can end without a byte may prefer the shorter.
        if (
            not st.greedy
            or Raw(ch.flags.unsafe_ptr())[unsafe_offset=st.out1] & CH_AT_END > 0
            or (sets[unsafe_offset=st.out1] & sets[unsafe_offset=st.out2])
            .ne(0)
            .reduce_or()
        ):
            return False
    return True


# Fresh capture slots: `materialize[ALL_NEG_ONES[n]]()` sometimes gives
# better IR than `Array(fill=-1)`, the initializer folding to a constant.
comptime ALL_NEG_ONES[Size: Int] = Array[Int, Size](fill=-1)

# Steps the leftmost-first lane's speculative backtracker attempt may
# spend at one candidate (see Regex._sbt_match_at). The shapes it is for
# (`<.*?>`, `"[^"]*?"`) decide in a handful of steps; past this the
# unanchored scan is the cheaper judge, so the attempt concedes (-2) and
# the lane stops speculating for the rest of the walk.
comptime LF_SBT_ATTEMPT_BUDGET = 2048

comptime WALK_MAX_STATES = 2250
"""The most states (`walk_size`) for which the backtracker is compiled. Its
code grows with them, and LLVM's time with the code: 1500 states take a
minute, 2466 five of them and 4 GB, and 3000 took longer than anyone waited."""

# Capture patterns whose tables overflow at compile time: failed attempts of
# the backtracker before the lazy leftmost-first DFA is asked where the next
# match starts (`Regex._bt_far`), the first time and once it is warm. Its
# first states cost what some hundred attempts do.
comptime FAR_FAILS_COLD = 512
comptime FAR_FAILS = 32
comptime FAR_NEAR = 256
"""A start found closer than this was not worth the walk: `FAR_FAILS` more
attempts first. The walk may read four times what it skips and `FAR_SLACK`
bytes; one that reads on (`a[^b]*c|d`) is the last of its search, which would
be quadratic."""
comptime FAR_SLACK = 1024
comptime FAR_OFF = Int.max // 2
comptime FAR_GONE = FAR_OFF + 1
"""`FAR_OFF` because the DFA itself gave up: no start was found."""
comptime FAR_NOW = -FAR_FAILS_COLD
"""Whatever it costs: the backtracker has given up."""

# Capture-free patterns with simple loops: the backtracker is asked first
# (`Regex._lf_try_sbt`), on credit. An attempt costs what it cost, and a
# little more; a match pays LF_TRY_PAY back. So a text whose candidates
# mostly match stays with the backtracker, and any other has cost the
# credit once.
comptime LF_TRY_CREDIT = 48
comptime LF_TRY_CREDIT_MAX = 128
comptime LF_TRY_BUDGET = 512
comptime LF_TRY_PAY = 32
comptime LF_TRY_CHARGE = 4
# How far behind a match `Regex._near_token` looks for the next one: over what
# lies between two tokens, not between two words.
comptime LF_TOKEN_NEAR = 4
# The largest NFA for it: every state is an instantiation.
comptime LF_TRY_MAX_STATES = 64
# Bytes `Regex._scan_candidate` looks through with Teddy before it changes to
# the fingerprint.
comptime PREFIX_NEAR = 512
# `Regex._only_empty` is worth the question from here on.
comptime ONLY_EMPTY_MIN = 8
# `_tries_first`.
comptime LLF_TRY_MAX_CODE = 40
comptime LLF_TRY_MIN_CHAIN = 8
comptime LLF_TRY_WIDE = 0.4

# What the attempts that FAIL may cost one call before the unanchored
# scan takes over (capture lane, see Regex._lf_next_match): each is
# charged its backtracker steps plus LF_FAIL_CHARGE for the setup and the
# candidate hop. A simple loop takes a whole run in one step, so where the
# next attempts can walk the same bytes again (`_attempts_linear` is
# False) one that got into a loop is charged LF_FAIL_CHARGE_RESCAN more,
# and that again when the next candidate is less than LF_FAIL_DENSE bytes
# on: `(\\w+)=(.*);` on `a=a=a=...` walks to the end of the line each time,
# and steps alone allowed it 400 of those walks.
comptime LF_FAIL_ALLOWANCE = 256
# The same for a call that wants no slots (spans, split, literal replace).
# Its alternative is two table walks and nothing else, so it concedes
# sooner, and for the rest of the walk: on prose where most candidates
# fail, paying 256 on every call made it twice as slow as the scan.
comptime LF_FAIL_ALLOWANCE_SPAN = 64
comptime LF_FAIL_CHARGE = 16
comptime LF_FAIL_CHARGE_RESCAN = 48
comptime LF_FAIL_DENSE = 8
# The list verbs try the first candidates in their own code
# (`Regex._near_match`) as long as the matches are this close together.
comptime NEAR_BYTES = 32
# How many bytes `_near_match` looks at one by one in a single search before
# it scans for a candidate.
comptime NEAR_CLOSE = 4
# From this share of a text's bytes on, one to three bytes that can begin a
# match are looked for that way first by the list verbs too.
comptime CLOSE_COMMON = 0.1
# The list verbs' results grow from this many entries, not from one: up to
# here a call allocates once.
comptime FIRST_CAPACITY = 8
comptime MOST_CAPACITY = 64
comptime PIECE_BYTES = 4


@always_inline
def _first_reserve[T: Copyable](mut list: List[T], bytes: Int):
    """Room in a list that has none yet for the matches of a text of so many
    bytes, if they are PIECE_BYTES or more apart."""
    if list.capacity() == 0:
        list.reserve(
            max(FIRST_CAPACITY, min(bytes // PIECE_BYTES, MOST_CAPACITY))
        )


# match() on the backtracker's code instead of the DFA's table
# (`Regex._short_walk`): the biggest pattern, in NFA states, and the longest
# input, in bytes, for a pattern that sets no bound itself.
comptime SHORT_WALK_STATES = 128
comptime SHORT_WALK_BYTES = 256
# The steps such a walk may take where the next byte leaves it more than one
# way (`Regex._short_walk`), before the table is asked after all.
comptime SHORT_WALK_BUDGET = 64
# The steps that the failed attempts of `Regex._near_match` may take together,
# each with NEAR_CHARGE more: past that the candidates here are bad ones, and
# the lane's scan, which passes any number of them in one walk, is the better
# bet. An attempt that got into a loop may have gone over more bytes than it
# took steps, and is charged NEAR_CHARGE_RESCAN more where the next can go
# over them again. NEAR_WORK_SCAN: where the candidates come from a literal
# scan, as the lane's do.
comptime NEAR_WORK = 24
comptime NEAR_WORK_SCAN = 32
comptime NEAR_CHARGE = 4
comptime NEAR_CHARGE_RESCAN = 24
# A literal that every match contains, this far behind the first position or
# further, is where the lane starts: no more attempts in front of it.
comptime NEAR_LITERAL = 24
# An attempt is made only when what every match contains is this close: it
# may walk that far and further before it fails.
comptime NEAR_REQUIRED = 1024
# A search looks for its first match in windows of so many bytes
# (`Regex._first_match`), up to so many bytes on, less so many for each attempt
# that failed, and leaves the rest to the lane.
comptime WINDOW_BYTES = 63
comptime WINDOW_FAR = 126
comptime WINDOW_FAIL = 32
# (The next place of a window that has been read costs less.)
comptime WINDOW_FAIL_NEXT = 8
# A place is passed over whose run does not end in one of the bytes that have
# to be there, unless they are this common.
comptime WINDOW_EXIT_MOST = 0.12
# The token lane looks for the first match of a text of up to so many bytes,
comptime TOK_FIRST = 128
# and is not for patterns whose every match has more than so many.
comptime TOK_LONG = 8
# Bytes it looks at one by one before it asks for the next that can begin a
# match.
comptime NEAR_STEPS = 4
# How many line starts it tries for a `(?m)^` pattern in one call.
comptime NEAR_LINES = 16
# In a longer input than this the first attempt waits for the answer to
# whether what every match contains is there (`Regex._ask`), and in a shorter
# one where this share of a text's bytes can start a match.
comptime NEAR_ASK_FIRST = 64
comptime NEAR_COMMON = 0.25
# The longest token of an attempt on the classic table, in bytes.
comptime LF_CLASSIC_WINDOW = 32
# Attempts of that length one call makes behind the pivot prefilter
# (Regex._pivot_next_match) before the unanchored scan takes over.
comptime LF_PIVOT_ATTEMPTS = 2

# A start plan (Regex._use_plan) is asked only with this many bytes to go:
# on fewer, the scans it stands in front of have the answer before its
# tables are loaded. The second number is for a pattern that most bytes can
# begin (`\w+ \d+`): those scans go a byte at a time there.
comptime PLAN_MIN_REST = 256
comptime PLAN_MIN_REST_COMMON = 96
# ...or where the lane is a scan for the bytes a match begins with and an
# attempt at each that it finds, so many that PLAN_STOPS of them are expected,
# but no fewer than this (the start masks read windows of 64 bytes).
comptime PLAN_MIN_REST_STOPS = 64
comptime PLAN_STOPS = 2.5
# ...and this many in front of the backtracker alone, which makes an attempt
# at every candidate: the first of them is always its own (`GapAt.near_now`).
comptime PLAN_MIN_REST_BT = 24
# The gap plan of a pattern that begins with one byte looks for something at
# least so many times rarer: `\n\s*\n` lost 1.8 times by it, at 4, and
# `<(\w+)[^>]*>[^<]*</\1>` 1.4 times, whose start its anchor leaves open.
comptime PLAN_BYTE_GAIN = 12.0
# ...and is asked for with so many states at least: `<.+?>`, `a.*b` have nothing
# further in that is worth the analysis.
comptime PLAN_BYTE_STATES = 10
# A fingerprint found more often than this gives way to a part further in that
# is 64 times as rare: `[а-я]+ Холмс` in Russian text, where the shares of the
# bytes are not those `BYTE_PROBS` has.
comptime PLAN_WEAK_FP = 1.0 / 1024
# ...and with this many where the lane behind it hops between occurrences of
# a rare byte (PLAN_RARE_PIVOT), which needs a longer text to be beaten.
comptime PLAN_MIN_REST_PIVOT = 2048
comptime PLAN_RARE_PIVOT = 0.0125
# ...and first a match is tried for right there, at the first of this many
# bytes that can begin one (Regex._plan_near).
comptime PLAN_NEAR = 8
# From here on the plan goes before the lane's own first attempt.
comptime PLAN_ASKS_FIRST = 2048
# In front of a start plan a verb asks this many bytes or more only for the
# next NEAR_REQUIRED (`Regex._ask`), and ASK_FAR is where what it asks for is
# when that was not enough.
comptime ASK_WHOLE = 8192
comptime ASK_FAR = Int.max // 2
# By how much (PROBE_RANKS) the required byte has to be rarer than a literal
# prefix to be what `Regex._ask` looks for.
comptime ASK_RARER = 16
# Occurrences of the pivot byte that `Regex._ask` looks at before it leaves
# the rest to the lane.
comptime PIVOT_HOPS = 8
# A pattern tied to the end is tried from there (Regex._use_end) with this
# many bytes to go: on fewer the forward lane has walked them in the time the
# reverse walk needs, with the confirm of the captures behind it. The second
# number is for a pattern whose lane skips to a rare byte.
comptime END_MIN_REST = 64
comptime END_MIN_REST_SCAN = 1024
# What an attempt with the search for its candidate costs beside its steps,
# in table steps: see `GapAt.credit`.
comptime PLAN_ATTEMPT_COST = 32
# ...and what the search for one costs by itself.
comptime PLAN_FIND_COST = 24
# ...and what one costs that ends at a line's start behind its anchor: three
# scans, for the anchor, back from it and on to the end of the line.
comptime PLAN_LINE_COST = 48
# The lines that `Regex._line_rate` looks at, and what the lane pays for one
# beside the steps of its attempt.
comptime PLAN_RATE_LINES = 8
comptime PLAN_LINE_STEPS = 16
# What a skipped byte is worth to `GapAt.credit`, as a shift, where the lane
# without the plan does not step through them: `[a-z]+=\d+` goes from `=` to
# `=` a vector at a time (`Regex._lf_pivot_direct`), at a quarter of a table
# step per byte or less.
comptime PLAN_HOP_SHIFT = 2
# Largest NFA `_attempts_linear` analyses, and the most alternation or
# optional SPLITs it lets through (each can double an attempt's work).
comptime LINEAR_MAX_STATES = 256
comptime LINEAR_MAX_ARMS = 6

# Capture lane: an input this short skips the pivot prefilter hop when
# the byte at the candidate position can start a match (see
# Regex._lf_candidate).
comptime LF_SHORT_INPUT = 16
# `_ri_is_match`: a probe tries the classic table's vector skips when the run
# from its start to the literal is this long. A shorter one is stepped, as
# search() steps every one, in less time than two skips take to set up.
comptime RI_PROBE_ACCEL_MIN = 64

# Empty matches inside a UTF-8 character that one leftmost-first scan
# refuses, each at the price of a walk, before the Pike VM takes the call
# over (see Regex._lf_scan_match).
comptime LF_MID_CHAR_REFUSALS = 32

# Shortest input match() asks the classic table about first when the
# backtracker would recurse per byte (`Regex._match_dfa_precheck`); below
# it the table walk is overhead on a walk that is short either way.
comptime MATCH_PRECHECK_MIN = 64
# Bytes of the forward probe that precedes the reverse full-match walk.
comptime MATCH_PRECHECK_HEAD = 16

# `match()` of a run of characters above U+007F leaves its table for the kernel
# of the class from so many bytes on.
comptime WHOLE_WIDE_MIN = 24

# Longest tail verified by the match() suffix fast-fail. The check is a
# necessary condition only, so truncating to the last bytes stays sound.
comptime MATCH_SUFFIX_CHECK_MAX = 8


def _match_suffix_for_fastfail(
    nfa: NFA, use_sandwich: Bool, use_simd_literal: Bool
) -> List[UInt8]:
    """Comptime: guaranteed literal suffix checked before match() engine
    dispatch, truncated to its last MATCH_SUFFIX_CHECK_MAX bytes.

    Empty (check disabled) when a literal path already verifies the tail
    bytes itself: the sandwich match, the SIMD literal compare, or the
    backtracker on a pure literal (which fails on the first mismatching
    byte anyway)."""
    if use_sandwich or use_simd_literal or is_pure_literal(nfa):
        return List[UInt8]()
    var suffix = extract_literal_suffix(nfa)
    if len(suffix) > MATCH_SUFFIX_CHECK_MAX:
        var out = List[UInt8]()
        for i in range(len(suffix) - MATCH_SUFFIX_CHECK_MAX, len(suffix)):
            out.append(suffix[i])
        return out^
    return suffix^


def __literal_can_be_optimized(width: Int) -> Bool:
    # power of two smaller than double the platform simd width
    return (simd_width_of[Byte.dtype]() * 2) >= width > 0 and (
        width & (width - 1)
    ) == 0


comptime TypeForPrefixLength[width: Int] = SIMD[Byte.dtype, width]


# A word-boundary pattern whose every match is this long leaves the
# backtracker re-checking up to this many bytes per word it starts on
# (`\\b\\w{12,}\\b` in prose: 209 us backtracker, 70 us table walk on
# rebar's long-english), while short ones (`\\b\\w+\\b`, a match per
# word) are cheaper there than a forward + reverse walk per match (254
# vs 481 us on all-english).
comptime WB_DFA_MIN_LEN = 8


def _exists_plan(nfa: NFA, cyclic: List[Bool]) -> Tuple[Bool, Int]:
    """Comptime, for is_match(): (does the pattern end in a loop that a
    verdict does not need, how many bytes from its start decide whether an
    attempt succeeds, or -1).

    Call a state DONE when it reaches MATCH through SAVEs and SPLITs alone:
    the loop of `ERROR.*` after its `R`. A path that gets to one is a match
    already, so an attempt has an answer after the longest path that has
    not: 5 bytes there. No such bound when a loop comes before, and none is
    claimed for lookaround, backreferences or atomic groups. A `$` or a
    `\\b` looks at the byte after its position, which the bound then
    includes: cut there, the input must not look ended. An anchor not named
    below may look further (a CRLF, a whole character): no bound."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var done_l = List[Bool](unsafe_uninit_length=n + 1)
    var done = Raw(done_l.unsafe_ptr())
    for i in range(n):
        done[unsafe_offset=i] = False
    # Backwards passes to a fixpoint: a chain of SPLITs and SAVEs before
    # MATCH is a few states long.
    var ahead = 0
    var bounded = True
    var grew = True
    while grew:
        grew = False
        for i in range(n - 1, -1, -1):
            if done[unsafe_offset=i]:
                continue
            ref st = sp[unsafe_offset=i]
            var d = False
            match st.kind:
                case .`match`:
                    d = True
                case .save:
                    d = st.out1 >= 0 and done[unsafe_offset=st.out1]
                case .split:
                    d = (st.out1 >= 0 and done[unsafe_offset=st.out1]) or (
                        st.out2 >= 0 and done[unsafe_offset=st.out2]
                    )
                case .anchor:
                    match st.anchor_type:
                        case .bol | .bol_multiline:
                            pass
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
                            ahead = 1
                        case _:
                            bounded = False
                case _:
                    pass
            if d:
                done[unsafe_offset=i] = True
                grew = True
    var tail = False
    for i in range(n):
        if done[unsafe_offset=i] and cyclic[i]:
            tail = True
    if not tail or not bounded:
        return (tail, -1)
    # The longest path to a DONE state, depth first: `dist` is -1 for a
    # state not entered, -2 for one on the current path.
    var dist_l = List[Int](unsafe_uninit_length=n + 1)
    var dist = Raw(dist_l.unsafe_ptr())
    for i in range(n):
        dist[unsafe_offset=i] = -1
    var stack_l = List[Int](unsafe_uninit_length=3 * n + 3)
    var stack = Raw(stack_l.unsafe_ptr())
    stack[unsafe_offset=0] = nfa.start
    var top = 1
    while top > 0:
        var s = stack[unsafe_offset=top - 1]
        if s < 0 or dist[unsafe_offset=s] >= 0:
            top -= 1
            continue
        if done[unsafe_offset=s]:
            dist[unsafe_offset=s] = 0
            top -= 1
            continue
        ref st = sp[unsafe_offset=s]
        var a = st.out1
        var b = -1
        var w = 0
        match st.kind:
            case .char | .charset | .any:
                w = 1
            case .split:
                b = st.out2
            case .save | .anchor:
                pass
            case _:
                return (True, -1)
        if dist[unsafe_offset=s] == -1:
            dist[unsafe_offset=s] = -2
            for t in [a, b]:
                if t >= 0:
                    if dist[unsafe_offset=t] == -2:
                        return (True, -1)
                    if dist[unsafe_offset=t] == -1:
                        stack[unsafe_offset=top] = t
                        top += 1
        else:
            var m = 0
            if a >= 0:
                m = dist[unsafe_offset=a]
            if b >= 0:
                m = max(m, dist[unsafe_offset=b])
            dist[unsafe_offset=s] = m + w
            top -= 1
    return (True, dist[unsafe_offset=nfa.start] + ahead)


def _dfa_candidate(nfa: NFA, cyclic: List[Bool]) -> Bool:
    """True when the pattern's SHAPE should run on a DFA engine (eager or
    lazy): capture-free, this is the classic/leftmost-first lanes
    (`Regex._use_dfa_candidate`); with captures, the DFA-bounded capture
    lane (`Regex._use_dfa_span_candidate`), whose search verbs take the
    span from the same forward/reverse tables and the slots from the
    backtracker on that span. The shape heuristic is shared: it asks
    whether the backtracker would do real work per candidate (an
    alternation arm to try, or a loop with a suffix to give back into),
    which is what the DFA's single pass saves in either case.

    A capture-free pattern is also admitted for a general loop alone
    (`_has_general_loop`: `(?:ab)+`): no arm to try and nothing to give
    back, but the backtracker recurses per iteration and falls off a
    cliff on long matches. With captures such a pattern stays where it
    is — the lane's span confirm would be that same recursive walk,
    after two table walks.

    Lazy quantifiers no longer exclude a pattern: the leftmost-first
    table (static_lfdfa.mojo) stops `<.*?>` at the first `>` by
    construction, so the search verbs get the lazy end from the DFA
    itself. `_compute_strategy` still keeps a lazy pattern whose
    leftmost-first determinization overflows OFF the DFA lanes (the
    classic tables would walk to the longest end and re-run the
    backtracker — the trap that motivated the old exclusion).

    Word boundaries ride the DFA lanes too (the tables carry the
    look-behind byte class per state — static_dfa.mojo). They add one
    admission to the shape heuristic below, a match of at least
    WB_DFA_MIN_LEN bytes; otherwise `\\bfoo\\b` stays a SIMD literal
    scan plus two byte compares on the backtracker, which measured
    several times faster than a forward + reverse table walk. The one
    shape kept off outright is a word anchor whose continuation reaches
    a BOL kind (`\\b^`), which the lanes cannot expand in context; and
    `_compute_strategy` requires the eager table to have built: behind
    it these shapes are the backtracker's.

    Comptime memoization applies to `comptime` field declarations, not to
    repeated internal calls, so Regex evaluates this ONCE into
    `_use_dfa_candidate` and threads the result — each evaluation walks
    the NFA several times.
    """
    if not nfa.can_use_dfa or _nfa_has_backref(nfa):
        return False
    if nfa.has_word_boundary and _wb_cont_reaches_bol(nfa):
        return False
    if not (
        _has_alternation_splits(nfa, cyclic)
        or _quantifier_has_suffix(nfa, cyclic)
        or (nfa.group_count == 0 and _has_general_loop(nfa, cyclic))
        or (
            nfa.has_word_boundary
            and _min_match_len(nfa, WB_DFA_MIN_LEN) >= WB_DFA_MIN_LEN
        )
    ):
        return False
    return not _eol_ml_continuation_consumes(
        nfa
    ) and not _eol_continuation_crosses_anchor(nfa)


@fieldwise_init
struct MatchStrategy:
    """Compile-time engine selection flags for a given NFA.

    Bundles every Boolean/integer decision derived from the NFA that controls
    which execution path (SIMD literal, DFA, backtracker) is taken and which
    search-acceleration heuristics (prefix scan, first-byte bitmap, anchor
    skipping) apply.

    `use_dfa` means "a DFA engine runs this pattern"; `use_eager_dfa`
    selects the comptime-determinized table over the runtime lazy DFA for
    `match()` (fullmatch — language membership, the classic table);
    `use_sheng` further selects the shuffle walker over the table walk
    for small eager DFAs on targets with a native byte shuffle.

    The search-family lane is deliberately NOT a field here: it is
    `Regex._use_lf_dfa` / `_use_lf_sheng` (the leftmost-first table plus
    the reverse DFA — one unanchored forward scan for the end, one
    reverse walk for the start). Only the search verbs read those, so a
    program that only calls match() never elaborates either table. This
    struct reads the leftmost-first table's validity only for a LAZY
    pattern, whose `use_dfa` genuinely depends on it (a lazy pattern
    rides the DFA lanes only when both tables built; otherwise it takes
    the backtracker).

    Where the search verbs of a `use_dfa` pattern go when the
    leftmost-first lane is off: Teddy if `use_teddy`; otherwise — the
    classic table fits but the leftmost-first one overflowed, a greedy
    near-cap shape such as `(?:a|b|\n)*a(?:a|b|\n){6}` — the backtracker.
    (Where the CLASSIC table overflowed, `_use_lazy_dfa`, they run on the
    lazy DFA of lazy_lf.mojo.)
    """

    var use_simd_literal: Bool
    var use_dfa: Bool
    var use_eager_dfa: Bool
    var use_sheng: Bool
    var use_teddy: Bool
    var use_teddy_prefix: Bool
    var use_sandwich_match: Bool
    var sandwich_suffix_len: Int
    var start_anchor: AnchorKind
    var prefix_len: Int
    var fprefix_len: Int
    var first_byte_useful: Bool
    var required_byte: Int
    var post_leading_anchor_start: Int


def _compute_strategy(
    nfa: NFA,
    prefix: List[UInt8],
    first_byte_bitmap: SIMD[DType.uint8, BITMAP_WIDTH],
    group_count: Int,
    sandwich_valid: Bool,
    sandwich_suffix_len: Int,
    eager_dfa_valid: Bool,
    sheng_ok: Bool,
    lit_alt_valid: Bool,
    pivot_ok: Bool,
    fprefix: List[UInt8],
    alt_prefix_valid: Bool,
    alt_prefix_min_len: Int,
    dfa_candidate: Bool,
) -> MatchStrategy:
    # A lazy pattern and one with a word anchor ride the DFA lanes only when
    # the eager table built. (Whether the leftmost-first one did is the search
    # verbs' question, `_use_lf_dfa`: asked here, it brought its builder into
    # every program that calls match().)
    var use_dfa = dfa_candidate and (
        eager_dfa_valid or not (nfa.has_lazy or nfa.has_word_boundary)
    )
    var prefix_len = len(prefix)
    var first_byte_useful = _is_bitmap_useful(first_byte_bitmap)
    var pure_literal = is_pure_literal(nfa)
    var use_simd_literal = (
        pure_literal
        and group_count == 0
        and __literal_can_be_optimized(prefix_len)
    )
    var use_sandwich_match = (
        sandwich_valid and group_count == 0 and not use_simd_literal
    )
    # Pure literal alternations skip the automaton entirely (Teddy);
    # Sheng masks aren't built for them.
    var use_teddy = use_dfa and lit_alt_valid and HAS_FAST_BYTE_SHUFFLE
    # Alternation-of-literals *prefix* (`(?:GET|POST) /...`): Teddy scans
    # for chain candidates, the selected engine verifies at each.
    var use_teddy_prefix = (
        alt_prefix_valid and HAS_FAST_BYTE_SHUFFLE and not use_teddy
    )
    # A Teddy prefix longer than the filter prefix (the shared `A` of
    # `ASIA|AKIA|AROA|AIDA`) filters better: its candidates are checked by
    # literal compares, the filter prefix's by the engine.
    # And a whole-pattern Teddy search finds its literals itself: the
    # shared `S` of `Sherlock|Street` as a filter prefix would hand it one
    # candidate per call (19.7 vs 8.7 us on sherlock).
    var fprefix_len = len(fprefix)
    if use_teddy or (use_teddy_prefix and alt_prefix_min_len > fprefix_len):
        fprefix_len = 0
    # Required-byte fast-fail: only useful when no other scan already
    # filters by some byte. The pure-literal scan, the filter-prefix scan,
    # the Teddy scans (whole pattern or prefix — `alpha|beta|gamma|delta`
    # requires `a`, and a pre-scan doubled its search), and the pivot
    # prefilter all SIMD-scan for
    # known bytes and short-circuit on absence, so the redundant check
    # would just add work. BOL-anchored patterns skip it too: their search
    # attempts only position 0, so a whole-input pre-scan is pure overhead.
    # A filter prefix short-circuits on the absence of its own bytes
    # only, so a required byte outside it still earns the check:
    # `(a|aa)+b` has prefix `a`, and without the `b` pre-scan a miss
    # walks every `a` of the input.
    var required_byte: Int
    if (
        use_simd_literal
        or nfa.start_anchor == AnchorKind.bol
        or pivot_ok
        or use_teddy
        or use_teddy_prefix
    ):
        required_byte = -1
    else:
        var skip = SIMD[DType.uint8, BITMAP_WIDTH](0)
        for b in fprefix:
            for c in [Int(b), Int(b) & ~0x20]:
                skip[c >> 3] = skip[c >> 3] | (UInt8(1) << UInt8(c & 7))
        required_byte = extract_required_byte(nfa, skip)
    return MatchStrategy(
        use_simd_literal=use_simd_literal,
        use_dfa=use_dfa,
        use_eager_dfa=use_dfa and eager_dfa_valid,
        use_sheng=use_dfa and eager_dfa_valid and sheng_ok and not use_teddy,
        use_teddy=use_teddy,
        use_teddy_prefix=use_teddy_prefix,
        use_sandwich_match=use_sandwich_match,
        sandwich_suffix_len=sandwich_suffix_len,
        start_anchor=nfa.start_anchor,
        prefix_len=prefix_len,
        fprefix_len=fprefix_len,
        first_byte_useful=first_byte_useful,
        required_byte=required_byte,
        post_leading_anchor_start=nfa.start_after_leading_anchor,
    )


def _strategy_of[pattern: String, flags: RegexFlags]() -> MatchStrategy:
    """`Regex[pattern, flags]._strategy_expr` behind a call.

    A struct's comptime field is not a value to the compiler but the
    expression it was declared with: every use substitutes it, fields
    inside it included, down to `_build_static_nfa(pattern, flags)`. The
    strategy's arguments name the DFA tables several times each and those
    their own guards, so the tree behind one `Self._strategy.x` ran to
    several hundred calls, and it stands in the types of four `Regex`
    fields and in nearly every `comptime if`. Behind this function it is one call on
    two small operands, evaluated once: that took a fifth off the compile
    time of a program with one `Regex` in it (executed blocks of the
    compiler, 2160 M to 1843 M)."""
    return materialize[Regex[pattern, flags]._strategy_expr]()


@always_inline
def _llf_step[
    origin: Origin, //
](
    tb: Pointer[UInt8, _],
    cls: Pointer[UInt8, _],
    input: Span[Byte, origin],
    s: Int,
    i: Int,
) -> Int:
    """The lazy leftmost-first transition from byte-offset state `s` on
    input byte `i` (see LLF_ROW_BYTES): the class half depends on the
    input alone, so the chain from one state to the next is a single
    register-offset load."""
    var c = Int(cls[unsafe_offset=Int(input.unsafe_get(i))]) << 2
    return Int(tb.unsafe_offset(c + s).unsafe_bitcast[Int32]()[])


@fieldwise_init
struct StartPlans(Copyable, Movable, TrivialRegisterPassable):
    """What `_start_plans` chose for a pattern."""

    var use_fp: Bool
    var use_gap: Bool
    var use_bits: Bool
    """The start masks (bit_starts.mojo): alone, or with `use_fp` where the
    fingerprint's candidates are too many."""
    var min_rest: Int
    """See PLAN_MIN_REST."""
    var scan_rest: Int
    """...the same for the plan's scan, behind the attempt close by."""


# What the conditions between the lanes of `Regex` come to. Functions of the
# pattern, and not expressions in the members of the same name, where each is
# described: the compiler spells a member out in full wherever one that uses
# it is named, and carries that text through the parameters and the types of
# every method (the fields' types ask some of them). A chain of such
# expressions, each used in the next few, grew to 4.6 MB per method type.
#
# Each returns from a `comptime if`, and not `comptime v = ...; return v`: a
# body that is one constant is folded back into the expression it returns.
# The `and`s keep the evaluation lazy: behind one that fails nothing is built.


def _lane_wide[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        len(R.nfa.states) > WALK_MAX_STATES
        and walk_size(R.nfa, WALK_MAX_STATES + 1) > WALK_MAX_STATES
    ):
        return True
    return False


def _lane_mid[pattern: String, flags: RegexFlags]() -> String:
    comptime R = Regex[pattern, flags]
    comptime if (
        R.nfa.start_arm
        and not (R._has_backref or R._wide or R.nfa.byte_part)
        and (R._attempts_linear or _SbtSt[R._pat, R._start].info.single)
    ):
        # (Not one whose `Regex` is dear to make: an automaton that is built
        # at run time, the bounds of the stack. Nor where the arm hides
        # nothing: a search that comes from the end of the text, or from a
        # literal inside, `(?:^|[^a-z])if(?:[^a-z]|$)`, is as good with it; and
        # a start plan is better than hops from `;` to `;` and an attempt at
        # each, `(?:^|;)\s*(\w+)=` over code: 15 times.)
        comptime MID = "(*-^)" + pattern
        comptime M = Regex[MID, flags]
        comptime if not (
            M._use_lazy_lf
            or M._use_lazy_dfa
            or M._use_bt_far
            or M._sbt_plan.needs_guard
            or R._use_end
            or M._use_rev_literal
            or (
                R._use_plan and not M._use_plan and M._strategy.fprefix_len == 1
            )
        ):
            return comptime (MID)
    return ""


def _lane_each_mid[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._mid.byte_length() > 0:
        # (Where the last match ended is not handed on.)
        return comptime (not Regex[R._mid, flags]._can_be_empty)
    return False


def _depth_plan_of[pattern: String, flags: RegexFlags]() -> SbtDepthPlan:
    """`sbt_depth_plan`, or for a `_wide` pattern, whose walk is no code,
    what claims nothing about it."""
    comptime R = Regex[pattern, flags]
    comptime if R._wide:
        return SbtDepthPlan.unknown()
    else:
        return materialize[sbt_depth_plan(R.nfa, R._cyclic)]()


def _lane_use_dfa_span[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_words
        and R._use_dfa_span_candidate
        and R._lfdfa.valid
        and R._rdfa.valid
        and not (
            R.nfa.has_word_boundary
            and R._use_scan_filter
            and not _edfa_has_region(R._lfdfa)
        )
    ):
        return True
    return False


def _lane_use_rev_literal[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane and not R._use_scan_filter and R._inner_lit.valid
    ):
        return True
    return False


def _lane_use_rev_inner[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._rev_inner_ok and R._prdfa.valid:
        return True
    return False


def _lane_use_lf_lane[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if not R._use_runs and (
        R._use_lf_dfa or R._use_dfa_span or R._use_lazy_lf
    ):
        return True
    return False


def _lane_ri_attempt[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._use_dfa_span and R._use_rev_inner and R._attempts_linear:
        return True
    return False


def _lane_use_lf_sheng[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane and sheng_viable(R._lfdfa) and HAS_FAST_BYTE_SHUFFLE
    ):
        return True
    return False


def _lane_lf_anchored_classic[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._lf_end_is_dfa_end and not R._use_dfa_span:
        return True
    return False


def _lane_lf_anchored_sbt[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if not R._wide and (
        R._use_dfa_span or (R.nfa.has_lazy and not R._sbt_general_loop)
    ):
        return True
    return False


def _lane_lf_sbt_first[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_dfa
        and R._lf_anchored_classic
        and len(R.nfa.states) <= LF_TRY_MAX_STATES
        and not R._sbt_general_loop
        and not R._near_list
        # The verb's loop has made the attempt where a match lies close. A
        # second place for it takes the walk out of line in both, and where
        # every number is a match the table reads it as fast as that call. (Not
        # the lines of `>[^\\n]*\\n|\\n`, which the walk skips through.)
        and not (
            R._near_tokens
            and R._lengths[0] <= 1
            and not _has_wide_loop(R.nfa, R._cyclic)
        )
        # `[a-z]+ing` walks a run and then all the ways back; behind `^` it
        # does so once a line.
        and (
            not R._lead_loop[0]
            or R._strategy.start_anchor == AnchorKind.bol_multiline
        )
    ):
        return True
    return False


def _lane_near_ok[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_runs
        and R._use_lf_lane
        and not R._use_lazy_lf
        and (R._lf_anchored_sbt or R._short_walk)
        and not R._refuses
        and not (R._is_unicode and R._can_be_empty)
    ):
        return True
    return False


def _lane_by_window[pattern: String, flags: RegexFlags]() -> Bool:
    """Do `search` and `is_match` look for the first match in a window of
    the text themselves (`Regex._first_match`)? Where an attempt is one walk
    without a budget, so that a few that fail cost little, or one the
    leftmost-first lane would make too."""
    comptime R = Regex[pattern, flags]
    comptime if (
        not (R._use_runs or R._use_words or R._wide or R._refuses)
        and not (R._strategy.use_teddy or R._strategy.use_simd_literal)
        and R._strategy.start_anchor != AnchorKind.bol_crlf
        and not R._whole_input
        and not (R._use_end and not R._one_match)
        and R._lengths[0] > 0
        # (A literal is the lane's scan and nothing else.)
        and not (
            R._group_count == 0 and R._strategy.fprefix_len == R._lengths[1]
        )
        and not (R._use_lazy_lf or R._use_lazy_dfa)
        and (
            _SbtSt[R._pat, R._start].info.free_search
            or (R._near_ok and (R._strategy.first_byte_useful or R._one_match))
        )
    ):
        return True
    return False


struct WindowProbes(Copyable, Movable, TrivialRegisterPassable):
    """What a window of the text is searched for, for a literal: two of its
    bytes, the rarest first, and their places in it. No pointers inside."""

    var a: ByteSet
    var b: ByteSet
    """Empty where the literal is one byte; both where there is none."""
    var at_a: Int
    var at_b: Int
    var low: Int
    var high: Int
    """A match has at least and at most so many bytes in front of it. `high`
    is -1 where there is no bound or none that a window has room for."""

    def __init__(out self, byte: Int):
        """Comptime. One byte, or none (-1)."""
        self.a = ByteSet(bits_of([byte]) if byte >= 0 else ByteBits(0), 255)
        self.b = ByteSet(ByteBits(0), 255)
        self.at_a = 0
        self.at_b = 0
        self.low = 0
        self.high = -1

    def __init__(out self, bytes: List[UInt8], caseless: List[Bool]):
        """Comptime. `bytes` are 1 or more."""

        def at(i: Int) {imm bytes, imm caseless} -> ByteSet:
            var b = Int(bytes[i])
            if caseless[i]:
                return ByteSet(bits_of([b, b ^ 32]), 255)
            return ByteSet(bits_of([b]), 255)

        self = Self(-1)
        if len(bytes) == 1:
            self.a = at(0)
            return
        var probes = select_probe_offsets(bytes, caseless)
        self.a = at(probes[0])
        self.b = at(probes[1])
        self.at_a = probes[0]
        self.at_b = probes[1]

    @always_inline
    def there(self) -> Bool:
        return self.a.n > 0

    @always_inline
    def span(self) -> Int:
        """How far the probes reach behind the literal's first byte."""
        return max(self.at_a, self.at_b)

    def behind(self, low: Int, high: Int) -> Self:
        """Comptime. The same with `low` and `high`."""
        var r = self
        if 0 <= high < WINDOW_BYTES:
            r.low = low
            r.high = high
        return r


@always_inline
def _probe_bits[P: WindowProbes](v: _TokBytes) -> UInt64:
    """Where in a window the literal of `P` can begin."""
    var a = v.fit(_set_bits[P.a](v.bytes)) >> UInt64(P.at_a)
    comptime if P.b.n > 0:
        return a & (v.fit(_set_bits[P.b](v.bytes)) >> UInt64(P.at_b))
    else:
        return a


def _lane_window_must[pattern: String, flags: RegexFlags]() -> WindowProbes:
    """What `_first_match` asks for, a part of every match."""
    comptime R = Regex[pattern, flags]
    comptime if R._use_scan_filter and not R._ask_behind:
        return WindowProbes(-1)
    elif R._inner_lit.valid and len(R._inner_lit.bytes) > 1:
        comptime W = WindowProbes(
            R._inner_lit.bytes, R._inner_lit.caseless
        ).behind(R._inner_lit.min_offset, R._inner_lit.max_offset)
        return W
    elif R._strategy.required_byte >= 0:
        # (The literal begins with it.)
        comptime W = (
            WindowProbes(R._must.bytes, R._must.caseless) if R._MUST_N
            > 1 else WindowProbes(R._strategy.required_byte)
        ).behind(0, most_bytes(R.nfa, R._cyclic, R._strategy.required_byte))
        return W
    else:
        return WindowProbes(-1)


def _lane_window_run[
    pattern: String, flags: RegexFlags
]() -> Tuple[ByteBits, ByteBits]:
    """`lead_run`'s sets where asking for them says enough: not `\\w+\\s`, for
    most words have a blank behind them."""
    comptime R = Regex[pattern, flags]
    comptime r = lead_run(R.nfa, bitcast[DType.uint64, 4](R._first_byte_bitmap))
    comptime if bits_prob(r[1]) >= WINDOW_EXIT_MOST:
        return (r[0], ByteBits(0))
    return r


def _lane_window_head[pattern: String, flags: RegexFlags]() -> WindowProbes:
    """The literal that every match begins with, if it has two bytes."""
    comptime R = Regex[pattern, flags]
    comptime if R._use_scan_filter and R._strategy.fprefix_len > 1:
        comptime W = WindowProbes(R._fpre.bytes, R._fpre.caseless)
        return W
    else:
        return WindowProbes(-1)


def _lane_bol_walk[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._one_match
        and not R._whole_input
        and not (R._use_runs or R._use_words or R._wide)
        and _SbtSt[R._pat, R._start].info.free_search
        # (Else a long match is worth the question.)
        and R._ask_kind == _Ask.nothing
    ):
        return True
    return False


def _lane_lf_loops[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._wide
        and (
            R._lf_anchored_sbt or R._lf_sbt_first or R._near_ok or R._llf_tries
        )
    ) and _SbtSt[R._pat, R._start].info.loop_rows > 0:
        return True
    return False


def _lane_use_end[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._erdfa.valid:
        return True
    return False


def _lane_use_lazy_lf[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_words
        and (
            R._use_lazy_dfa
            # Its backtracker would be the heap walk.
            or R._wide
            and not R._strategy.use_dfa
            and not R._use_dfa_span
        )
        and not R._use_runs
        and lazy_eligible(R.nfa)
    ):
        return True
    return False


def _lane_use_look[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._use_lazy_lf and has_anchor(R.nfa):
        return True
    return False


def _lane_has_lazy_lf[pattern: String, flags: RegexFlags]() -> Bool:
    """Comptime: does the `Regex` carry the automaton of `_use_lazy_lf`? The
    fields and `match()` ask this and not that: every program has them, and
    would compile the word lists and the search tables to leave it out of a
    few patterns more."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lazy_dfa or R._wide and not R._strategy.use_dfa
    ) and lazy_eligible(R.nfa):
        return True
    return False


def _lane_has_far[pattern: String, flags: RegexFlags]() -> Bool:
    """Comptime: the same for `_may_go_far`."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_dfa_span_candidate
        and R._strategy.start_anchor == AnchorKind.none
        and not R._can_be_empty
        and lazy_eligible(R.nfa)
        and not has_anchor(R.nfa)
    ):
        return True
    return False


def _lane_use_lazy_slots[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._has_lazy_lf and R._group_count > 0:
        return True
    return False


def _lane_only_empty[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    comptime if R._can_be_empty and R._group_count == 0:
        comptime n = shortest_nonempty(R.nfa)
        return n
    return 0


def _lane_llf_tries[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lazy_lf
        and not R._wide
        and R._use_plan
        and not R._can_be_empty
        and _tries_first(R.nfa)
    ):
        return True
    return False


def _lane_lf_pivot_direct[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._lf_pivot[0] >= 0
        and R._lf_pivot[1] < 128
        and R._lf_anchored_classic
        and not R._use_scan_filter
        and R._edfa.start_at_0 == R._edfa.start_other
        and R._edfa.start_after_nl == R._edfa.start_other
        and R._edfa.start_other
        != R._edfa.accel.nib_states[max(R._lf_pivot[0], 0)]
    ):
        return True
    return False


def _lane_refuses[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R.nfa.byte_part and R._can_be_empty:
        return True
    return False


def _lane_whole_input[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R.nfa.start_anchor == AnchorKind.bol
        and not R._refuses
        and not R._match_dfa_precheck
        and ends_with_input(R.nfa)
    ):
        return True
    return False


def _lane_build_dfas[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (R._use_dfa_candidate or R._use_dfa_span_candidate) and not (
        R._lit_alt.valid and HAS_FAST_BYTE_SHUFFLE
    ):
        return True
    return False


def _lane_use_lf_dfa[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_words
        and R._strategy.use_dfa
        and not R._strategy.use_teddy
        and R._lfdfa.valid
        and R._rdfa.valid
        and not (
            R.nfa.has_word_boundary
            and R._use_scan_filter
            and not _edfa_has_region(R._lfdfa)
        )
    ):
        return True
    return False


def _lane_may_go_far[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._has_far
        and not R._use_runs
        and not R._use_scan_filter
        and not R._use_lazy_lf
    ):
        return True
    return False


def _lane_use_bt_far[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._may_go_far and not (R._use_dfa_span or R._use_bt_window):
        return True
    return False


def _lf_start_states[
    pattern: String, flags: RegexFlags
]() -> SIMD[DType.int32, 4]:
    """The leftmost-first table's bare restart states, one per start context."""
    comptime R = Regex[pattern, flags]
    return {
        Int32(R._lfdfa.start_other),
        Int32(R._lfdfa.start_after_nl),
        Int32(R._lfdfa.start_at_0),
        Int32(R._lfdfa.start_other_word),
    }


def _lane_lf_restart_stops[
    pattern: String, flags: RegexFlags
]() -> SIMD[DType.int32, 4]:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_scan_filter
        or (
            R._strategy.first_byte_useful
            and _byte_set_weight(R._first_byte_bitmap) < LF_STOP_MAX_WEIGHT
        )
    ) and R._strategy.start_anchor != AnchorKind.bol:
        return _lf_start_states[pattern, flags]()
    return {-1}


def _lane_use_runs[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (R.nfa.run.valid or R.nfa.box.valid) and R._runs.plan.valid:
        return True
    return False


def _lane_whole_run[
    pattern: String, flags: RegexFlags, ranged: Bool = False
]() -> Int:
    """Comptime: may `match()` be a scan for a byte that is no member of the
    pattern's one class? 1, or 2 for a class above U+007F, where a short text
    is left to the table. `ranged`: from any place in the text on."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R.nfa.run.whole
        # (A fixed number of them is one compare already, `SBT_RUN_LANES`.)
        and R.nfa.run.lo != R.nfa.run.most
        and R._group_count == 0
        and not R._strategy.use_simd_literal
        and R._runs.plan.valid
        # A small table is ahead of the class's own on a word of UTF-8.
        and (R._runs.plan.leaves_at == 0 or R._use_lazy_dfa)
        and (
            not ranged
            or R._runs.plan.left == RunEdge.free
            and R.nfa.start_anchor == AnchorKind.none
        )
    ):
        return 1 + Int(R._runs.plan.wide)
    return 0


@always_inline
def _match_run[
    pattern: String, flags: RegexFlags
](input: Span[Byte, _], start: Int) -> Bool:
    """`whole_run` of the pattern. (Out here it costs the patterns that are
    none nothing: a method's body was built for them, too.)"""
    comptime R = Regex[pattern, flags]
    return whole_run[R._RUN_PLAN, R.nfa.run.most](
        input, R._RUN_TABLES.ptr(), start
    )


def _alt_longest(alt: LiteralAlt) -> Int:
    var n = 0
    for i in range(len(alt.lits)):
        n = max(n, len(alt.lits[i]))
    return n


def _lane_use_words[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not (R._lit_alt.valid and HAS_FAST_BYTE_SHUFFLE)
        and R._kinds[0] >= least_splits(R.nfa)
        and R._kinds[1] <= LIST_KINDS
        and R._list.plan.valid
    ):
        return True
    return False


def _lane_use_lazy_dfa[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._strategy.use_dfa
        and not R._strategy.use_eager_dfa
        and not R._strategy.use_teddy
    ):
        return True
    return False


def _lane_use_scan_filter[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._strategy.fprefix_len > 0 or R._strategy.use_teddy_prefix:
        return True
    return False


def _lane_scan_is_match[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._strategy.fprefix_len > 0
        and R._group_count == 0
        and is_byte_chain(R.nfa, R._strategy.fprefix_len)
    ):
        return True
    return False


def _lane_rev_inner_ok[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (R._use_rev_literal and rev_inner_safe(R.nfa, R._inner_lit)):
        return True
    return False


def _lane_use_plan[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._use_fp or R._use_gap or R._use_bits:
        return True
    return False


def _lane_plan_stops[
    pattern: String, flags: RegexFlags
]() -> SIMD[DType.int32, 4]:
    comptime R = Regex[pattern, flags]
    comptime if R._use_fp or R._use_bits or R._gap.narrows():
        return _lf_start_states[pattern, flags]()
    return {-1}


def _lane_plan_hop_shift[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    comptime if R._use_lf_lane and R._lf_pivot_direct:
        return PLAN_HOP_SHIFT
    elif R._strategy.start_anchor == AnchorKind.bol_multiline:
        return PLAN_HOP_SHIFT
    return 0


def _lane_plan_walks_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane
        and not R._use_lazy_lf
        and not R._use_scan_filter
        and not R._use_rev_literal
        and R._lf_pivot[0] < 0
        # (That lane goes from line to line.)
        and R._strategy.start_anchor != AnchorKind.bol_multiline
    ):
        return True
    return False


def _lane_fp_attempts[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        (R._use_fp or R._use_bits)
        and R._use_lf_dfa
        and (R._lf_anchored_classic or not R._lf_anchored_sbt)
    ):
        return True
    return False


def _lane_fp_window[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    comptime if R._fp.min_len <= LF_CLASSIC_WINDOW // 2:
        return LF_CLASSIC_WINDOW
    return R._fp.min_len + LF_CLASSIC_WINDOW


def _lane_tracks_gap[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._use_words:
        return R._LIST_PLAN.k > 0
    elif R._use_plan or R._asks_part or R._use_end:
        return True
    return False


def _lane_end_min_rest[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    comptime if R._use_plan or R._use_rev_literal or R._lf_pivot[0] >= 0:
        return END_MIN_REST_SCAN
    return END_MIN_REST


def _lane_bt_by_literal[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_lf_lane and R._use_bt_window and len(R._bt_lit.bytes) >= 2
    ):
        return True
    return False


def _lane_use_word_start[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        HAS_FAST_BYTE_SHUFFLE
        and _leads_with_word_boundary(R.nfa)
        and _bitmap_within_words(R._first_byte_bitmap)
    ):
        return True
    return False


def _lane_use_bt_window[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_scan_filter
        and R._bt_lit.valid
        and R._bt_lit.max_offset >= 0
        and R._bt_lit.max_offset - R._bt_lit.min_offset <= 8
        and (
            len(R._bt_lit.bytes) >= 2
            or (
                not R._bt_lit.caseless[0]
                and Int(PROBE_RANKS[Int(R._bt_lit.bytes[0])]) <= 170
            )
            # Any byte is a better question than none (`.y`).
            or not R._strategy.first_byte_useful
        )
    ):
        return True
    return False


def _lane_bt_by_line[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._strategy.start_anchor.is_bol_kind() or (
        R._strategy.start_anchor == AnchorKind.bol_crlf
        and not R._use_scan_filter
    ):
        return True
    return False


def _lane_match_dfa_precheck[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._group_count > 0
        and R._sbt_general_loop
        and R._dfa_shape_ok
        and R._edfa.valid
        and not R._wide
        # One way to go at every byte is one pass as well.
        and not (_SbtSt[R._pat, R._start].info.single or R._one_walk)
    ):
        return True
    return False


def _lane_short_walk[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._group_count == 0
        and R._strategy.use_eager_dfa
        and not R._sbt_general_loop
        and len(R.nfa.states) <= SHORT_WALK_STATES
        and (
            _SbtSt[R._pat, R._start].info.one_way
            or 0 <= R._lengths[1] <= MATCH_LEN_MAX
            and _SbtSt[R._pat, R._start].info.one_loop
        )
    ):
        return True
    return False


def _lane_ask[pattern: String, flags: RegexFlags]() -> _Ask:
    """Comptime: what `Regex._ask` looks for."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R._strategy.use_simd_literal or R._strategy.use_teddy or R._use_words
    ):
        # The lane is one scan already.
        return _Ask.nothing
    elif (
        R._strategy.start_anchor == AnchorKind.bol
        and (
            R._lengths[1] >= 0
            or R._whole_input
            or not _has_wide_loop(R.nfa, R._cyclic)
        )
        and not R._use_runs
    ):
        # The one attempt there is reads less than the question would, and
        # `^...$` is a match().
        return _Ask.nothing
    elif R._use_scan_filter:
        comptime if R._strategy.required_byte < 0:
            # The lane begins with that scan (but for the class runs, which
            # look at every byte).
            comptime if R._use_runs:
                return _Ask.prefix
            else:
                return _Ask.nothing
        elif R._strategy.fprefix_len > 0:
            # It says where a match begins, and the search for the other one
            # goes on from there. But a much rarer byte answers more texts
            # without a match: most have the letters of `return`, not its `;`.
            comptime if (
                _rarest(R._fpre)
                <= _gate_rank(R._must, R._strategy.required_byte) + ASK_RARER
            ):
                return _Ask.prefix
        return _Ask.byte
    elif R._use_rev_literal:
        return _Ask.literal
    elif R._lf_pivot[0] >= 0 and R._use_lf_lane and not R._use_lazy_lf:
        # (Else a rarer byte is asked for.)
        comptime if (
            R._strategy.required_byte in (-1, R._lf_pivot[1])
            and R._strategy.start_anchor == AnchorKind.none
        ):
            return _Ask.pivot
    comptime if R._strategy.required_byte >= 0:
        return _Ask.byte
    else:
        return _Ask.nothing


def _required_literal(nfa: NFA, inner: InnerLiteral, byte: Int) -> FilterPrefix:
    """Comptime: the literal that the required `byte` is part of in every
    match, of two bytes at the least, or an empty one."""
    var out = FilterPrefix()
    if byte < 0:
        return out^
    if inner.valid and len(inner.bytes) > 1:
        for i in range(len(inner.bytes)):
            if Int(inner.bytes[i]) == byte and not inner.caseless[i]:
                out.bytes = inner.bytes.copy()
                out.caseless = inner.caseless.copy()
                return out^
    var nexts = extract_required_next(nfa, byte)
    if nexts[0] == 1:
        out.bytes = [UInt8(byte), nexts[1][0]]
        out.caseless = [False, False]
        return out^
    # (`</`, where the inner literal is another one.)
    var sp = Raw(nfa.states.unsafe_ptr())
    var front = bytes_in_front(nfa)
    var first = -1
    for i in range(len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        if st.kind == NFAStateKind.char and Int(st.char_value) == byte:
            var b = front.unsafe_get(i)
            if b < 0 or (first >= 0 and b != first):
                return out^
            first = b
    if first >= 0:
        out.bytes = [UInt8(first), UInt8(byte)]
        out.caseless = [False, False]
    return out^


def _lane_must_back[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._MUST_N > 0
        and R._inner_lit.valid
        and R._MUST_N == len(R._inner_lit.bytes)
        and R._must.bytes == R._inner_lit.bytes
    ):
        return R._inner_lit.max_offset
    elif R._ask_kind != _Ask.byte:
        return -1
    else:
        # A match holds the byte that is looked for, and its first one.
        comptime lits = extract_required_literals(
            R.nfa, R._strategy.required_byte
        )
        comptime if lits.valid and len(lits.lits) >= 2:
            return -1
        comptime back = most_bytes(R.nfa, R._cyclic, R._strategy.required_byte)
        return back


def _lane_ask_behind[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._strategy.required_byte < 0 or R._strategy.fprefix_len == 0:
        return False
    elif R._MUST_N < 2 and (
        UInt8(max(R._strategy.required_byte, 0)) in R._fpre.bytes
    ):
        return False
    else:
        comptime RARER = 2 * _gate_rank(
            R._must, R._strategy.required_byte
        ) <= _rarest(R._fpre)
        return RARER or R._lengths[1] < 0


def _gate_rank(must: FilterPrefix, byte: Int) -> Int:
    """Comptime: how common the byte is that is looked for first (the lower
    the rarer)."""
    return min(_rarest(must), Int(PROBE_RANKS[byte]))


def _lane_near_ahead[pattern: String, flags: RegexFlags]() -> Int:
    """Comptime: how far on the thing that `Regex._ask` found may be for the
    attempts of `_near_match` to be worth it."""
    comptime R = Regex[pattern, flags]
    comptime if R._strategy.start_anchor != AnchorKind.bol_multiline:
        return NEAR_LITERAL if R._ask_kind == _Ask.literal else NEAR_REQUIRED
    elif R._group_count > 0 or R._use_plan or R._use_rev_literal:
        return NEAR_REQUIRED
    # From line to line, however far: the lane has nothing but its table, which
    # reads every byte up to the right one.
    return ASK_FAR


def _lane_near_eager[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._strategy.start_anchor.is_bol_kind():
        return True
    # (`\\d+-\\d+` has its answer from the first bytes.)
    return (
        bits_prob(bitcast[DType.uint64, 4](R._first_byte_bitmap)) < NEAR_COMMON
        or R._short_asks
    )


def _lane_short_asks[pattern: String, flags: RegexFlags]() -> Bool:
    """Where most texts begin with a byte that a match can begin with: is
    what every match contains asked for (`_first_match`) before an attempt that
    goes over the text once?"""
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._strategy.start_anchor.is_bol_kind()
        and R._strategy.required_byte >= 0
        and bits_prob(bitcast[DType.uint64, 4](R._first_byte_bitmap))
        >= NEAR_COMMON
        and _SbtSt[R._pat, R._start].info.free_search
    ):
        return True
    return False


def _lane_span_lane[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._group_count > 0 and not R._one_walk:
        return True
    return False


def _lane_loop_rows[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    # Where no attempt is made that takes a memo (a class run has one loop,
    # entered once; the heap walk of a wide pattern has its own) the
    # per-state plan is not even built. (A pattern with a table for match() may
    # still search on the backtracker: `b(?:\\B\\d*){2,}c`.)
    comptime if R._wide or R._use_runs or R._strategy.use_simd_literal or (
        R._strategy.use_dfa
        and (R._strategy.use_teddy or R._use_lf_lane or R._use_words)
        and not (R._lf_loops or R._use_lazy_dfa)
    ):
        return 0
    else:  # (Behind the `comptime if` it would be built all the same.)
        return _SbtSt[R._pat, R._start].info.loop_rows


def _lane_match_rows[pattern: String, flags: RegexFlags]() -> Int:
    comptime R = Regex[pattern, flags]
    # Not `_loop_rows`, which asks for the search lanes: a program that only
    # calls match() would compile the start plans (4 % of its build).
    comptime if R._wide:
        return 0
    elif _SbtSt[R._pat, R._start].info.loops_again > 0:
        return _SbtSt[R._pat, R._start].info.loop_rows
    return 0


def _lane_bt_loops[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if not (
        R._strategy.use_simd_literal or R._use_lf_lane or R._strategy.use_teddy
    ) and (R._sbt_general_loop or _SbtSt[R._pat, R._start].info.loop_rows > 0):
        return True
    return False


def _rarest(prefix: FilterPrefix) -> Int:
    """Comptime: the rank of its rarest byte (PROBE_RANKS)."""
    var least = 255
    for i in range(len(prefix.bytes)):
        if not prefix.caseless[i]:
            least = min(least, Int(PROBE_RANKS[Int(prefix.bytes[i])]))
    return least


def _lane_near_scan[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._near_ok
        and R._strategy.fprefix_len > 0
        and R._strategy.start_anchor == AnchorKind.none
    ):
        return True
    return False


def _lane_near_list[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._near_ok
        # (Nor behind an alternation of them.)
        and not R._use_scan_filter
        and R._use_dfa_span
        == (R._strategy.start_anchor != AnchorKind.bol_multiline)
    ):
        return True
    return False


def _lane_near_token[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._near_ok
        and R._use_lf_dfa
        and R._lf_anchored_classic
        and not R._use_end
        and R._strategy.fprefix_len == 0
        and R._strategy.start_anchor == AnchorKind.none
        and len(R.nfa.states) <= LF_TRY_MAX_STATES
        and not R._sbt_general_loop
        and not R._lead_loop[0]
        and not R._can_be_empty
    ):
        return True
    return False


def _lane_tok_plan[pattern: String, flags: RegexFlags]() -> TokPlan:
    """The plan of the token lane (tokens.mojo), which goes in front of the
    leftmost-first lane and the backtracker in the list verbs."""
    comptime R = Regex[pattern, flags]
    comptime if (
        HAS_FAST_BYTE_SHUFFLE
        and len(R.nfa.states) <= TOK_STATES
        and not (R._use_runs or R._use_words or R._one_match)
        and not R._strategy.use_simd_literal
        and not (R._strategy.use_teddy or R._use_lazy_dfa or R._use_lazy_lf)
        and not R._refuses
        and not (R._is_unicode and R._can_be_empty)
        # (`(\\w)\\1` has a scan for bytes that repeat.)
        and R._leading_repeat == 0
        # Without a loop there is no run whose end a mask would know, and what
        # finds the candidates of `[a-z]shing` or of a date is quicker than
        # windows; one window holds few matches of many bytes.
        and True in R._cyclic
        and R._lengths[0] <= TOK_LONG
    ):
        comptime PLAN = tok_plan(
            _SbtPlanOf[R._pat].plan,
            _SbtPlanOf[R._pat].n,
            R._start,
            R._lead_loop,
            R._use_word_start,
            R._can_be_empty,
        )
        # A loop that gives back where one byte can begin a match: `\\n\\s*\\n`
        # has a paragraph between its matches.
        return PLAN if not (
            PLAN.gives.reduce_or() != 0 and R._tok_scans
        ) else TokPlan.none()
    else:
        return TokPlan.none()


def _byte_count(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Int:
    """Comptime: how many bytes are in the set. (All 256 are 0 in a byte.)"""
    return Int(pop_count(bitmap).cast[DType.int32]().reduce_add())


def _lane_tok_patient[pattern: String, flags: RegexFlags]() -> Bool:
    """Does the token lane go on however many attempts fail? Where the search
    lane is the backtracker from one start to the next, more than 32 bytes can
    be one and none is required, it has nothing quicker: `\\b(\\w+)\\s+\\1\\b`
    fails at every word of a text, in masks at twice the speed."""
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_lf_lane
        and not R._use_plan
        and not R._use_scan_filter
        and not R._use_end
        and R._strategy.required_byte < 0
    ):
        comptime FB = R._first_byte_bitmap
        return comptime (_byte_count(FB) > 32)
    return False


def _lane_tok_scans[pattern: String, flags: RegexFlags]() -> Bool:
    """`tok_next`'s `scans`. `,\\s*` over prose, one match in 40 bytes, is one or
    two bytes to scan for and a loop of a byte: 1.5 to 1.8 times as long in
    masks. With a second loop behind it the walk is what takes the time."""
    comptime R = Regex[pattern, flags]
    comptime if _byte_count(R._first_byte_bitmap) <= 2:
        return comptime (_splits(R.nfa) == 1)
    return False


def _lane_tok_least[pattern: String, flags: RegexFlags]() -> Tuple[Int, Bool]:
    """`tok_next`'s `least` and `strict`: one match in 63 bytes is the search
    lane's, if that has a scan or a plan for the next place that can begin one.
    (A table that is stepped over what lies between takes five times as long as
    the masks: `(\\w+)\\s+(\\w+)`. And with a second loop, or groups, that lane's
    walk is what takes the time.)"""
    comptime R = Regex[pattern, flags]
    comptime if R._tok_scans:
        return (TOK_NEAR, True)
    comptime RARE = bits_prob(
        bitcast[DType.uint64, 4](R._first_byte_bitmap)
    ) < NEAR_COMMON / 3
    comptime if R._use_plan and RARE:
        return (TOK_NEAR, True)
    elif R._tok_second or R._use_plan:
        return (2, comptime (R._tok_second and R._TOK.then >= 0))
    else:
        return (2 if comptime (RARE) else 0, False)


def _lane_tok_asks[pattern: String, flags: RegexFlags]() -> Bool:
    """Is there one byte to ask for in a short text, in front of the tokens?"""
    comptime R = Regex[pattern, flags]
    comptime if R._ask_kind != _Ask.nothing and R._strategy.required_byte >= 0:
        comptime if R._TOK.ok:
            return comptime (not R._tok_second)
    return False


def _lane_iter_late[pattern: String, flags: RegexFlags]() -> Bool:
    """Is the state of the pattern's own lane kept apart from a `MatchIter`
    (`_LateRest`)? Where that is the second lane to be asked, unless it is asked
    most: it is a scan for one byte, or a match is most of a line."""
    comptime R = Regex[pattern, flags]
    comptime if R._TOK.ok:
        return comptime (
            not R._tok_scans
            and R._strategy.start_anchor != AnchorKind.bol_multiline
        )
    return False


def _splits(nfa: NFA) -> Int:
    """Comptime: how many SPLITs the pattern has."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var n = 0
    for i in range(len(nfa.states)):
        n += Int(sp[unsafe_offset=i].kind == NFAStateKind.split)
    return n


def _lane_empty_run[
    pattern: String, flags: RegexFlags
]() -> Tuple[Bool, SIMD[DType.uint8, BITMAP_WIDTH]]:
    """(True, C) for a greedy `(?:BODY)*` or `(?:BODY)?`, or `BODY|c?`, whose
    BODY begins with a loop over the class C (`_lead_loop_class`) and that
    takes nothing at a byte of C where BODY fails. An empty match there says
    that it has failed. Then it fails at every later byte of that run, and a
    match there is empty too: the list verbs say so without a search, which
    would walk to the end of the run each time (`(?:([a-z]+)=(\\d+);)*` over
    32 KB of one letter: 0.7 s)."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R._can_be_empty
        and not R._use_runs
        and not R._one_match
        and not R._has_backref
        and R.nfa.states[R._start].kind == NFAStateKind.split
    ):
        return comptime (_empty_run_class(R.nfa, R._is_unicode))
    else:
        return (False, SIMD[DType.uint8, BITMAP_WIDTH](0))


def _empty_run_class(
    nfa: NFA, unicode: Bool
) -> Tuple[Bool, SIMD[DType.uint8, BITMAP_WIDTH]]:
    """Comptime: `_lane_empty_run`'s answer for a pattern without references."""
    var none = (False, SIMD[DType.uint8, BITMAP_WIDTH](0))
    var sp = Raw(nfa.states.unsafe_ptr())
    ref st = sp[unsafe_offset=nfa.start]
    if st.kind != NFAStateKind.split or st.out2 < 0 or not st.greedy:
        return none
    # `x*`: the body does not fail at an `x`.
    if sp[unsafe_offset=st.out1].out1 == nfa.start:
        return none
    var lead = _lead_loop_class(nfa, st.out1)
    if not lead[0] or not lead[2]:
        return none
    # A lazy loop may leave a body empty that takes something further on:
    # `(?:a*?(?:ab)?)?` in front of the `ab`.
    if _min_match_len(nfa, 1, st.out1) == 0:
        return none
    # (In UTF-8 mode every byte of the run has to be a character.)
    if unicode and lead[1].slice[16, offset=16]().reduce_or() != 0:
        return none
    # The other arm: a match, or a choice between one and bytes outside of C.
    var s = st.out2
    var empty = False
    for _ in range(LEAD_CHAIN_MAX):
        ref x = sp[unsafe_offset=s]
        match x.kind:
            case .`match`:
                return (empty or s == st.out2, lead[1])
            case .split if x.out2 >= 0:
                # `c?`, `c*`: one way takes a byte, the other goes on.
                var body = x.out1 if x.greedy else x.out2
                var c = loop_body_bitmap(nfa, body)
                if c.reduce_or() == 0 or (c & lead[1]).reduce_or() != 0:
                    return none
                empty = True
                s = x.out2 if x.greedy else x.out1
            case _:
                return none
    return none


def _lane_attempts_linear[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._sbt_general_loop
        and _attempts_linear(R.nfa, R._lead_loop, R._first_byte_bitmap)
    ):
        return True
    return False


def _lane_line_attempts[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_dfa_span
        and R._strategy.start_anchor == AnchorKind.bol_multiline
        and not R._use_scan_filter
        and not R._sbt_general_loop
        and _attempts_linear(R.nfa, R._lead_loop, R._first_byte_bitmap, 0)
    ):
        return True
    return False


def _lane_one_walk[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        (R._group_count > 0 or not R._strategy.use_dfa)
        and not R._wide
        and not R._sbt_plan.pinned_guard
        and (
            _SbtSt[R._pat, R._start].info.single
            or _SbtSt[R._pat, R._start].info.free_pinned
        )
    ):
        return True
    return False


def _lane_never_raises[pattern: String, flags: RegexFlags]() -> Bool:
    """Does an attempt of a search never give up? Behind a backreference and
    an atomic group is the heap walk; a walk that needs no budget has none,
    unless its failed attempts are added up (`_sbt_run`)."""
    comptime R = Regex[pattern, flags]
    comptime if R._has_backref:
        return True
    elif not (R._wide or R._sbt_general_loop):
        return _SbtSt[R._pat, R._start].info.free_search
    else:
        return False


def _lane_iter_gives_up[pattern: String, flags: RegexFlags]() -> Bool:
    """May the lane of an iterator leave the text to the Pike VM?"""
    comptime R = Regex[pattern, flags]
    return comptime (not (R._use_lf_lane or R._never_raises))


def _lane_build_lf[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._build_dfas and R._edfa.valid:
        return True
    return False


def _lane_build_rdfa[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._build_dfas and R._lfdfa.valid:
        return True
    return False


def _lane_end_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_runs
        and not R._strategy.start_anchor.is_bol_kind()
        and R._strategy.start_anchor != AnchorKind.bol_crlf
        and not R._strategy.use_teddy
        and not R._use_scan_filter
        and not R._refuses
        and not R._bt_by_literal
    ):
        return True
    return False


def _lane_build_erdfa[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._end.kind != AnchorKind.none:
        return True
    return False


def _lane_plan_ok[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        not R._use_runs
        and not R._strategy.use_simd_literal
        and not R._strategy.use_teddy
        and R._strategy.start_anchor != AnchorKind.bol
        and R._strategy.start_anchor != AnchorKind.bol_crlf
    ):
        return True
    return False


def _lane_fp_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._plan_ok
        # (It sees two classes where the scan for `(\\w)\\1` sees a pair.)
        and R._leading_repeat == 0
        and R._strategy.start_anchor != AnchorKind.bol_multiline
        and not R._strategy.use_teddy_prefix
        and R._strategy.fprefix_len < 2
    ):
        return True
    return False


def _lane_bits_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane
        and not R._use_lazy_lf
        and _lane_fp_on[pattern, flags]()
        and not R._use_rev_literal
    ):
        # (Before the plan is made: a program pays for `build_bit_plan` as
        # soon as it is named.)
        comptime if R._fp_ok:
            return R._kinds[0] > 0
        elif R._lf_pivot[0] < 0:
            return comptime (
                bits_prob(bitcast[DType.uint64, 4](R._first_byte_bitmap))
                >= BIT_MIN_FIRST
            )
    return False


def _lane_ahead[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    # (Not where the lane refuses an empty match inside a character.)
    comptime if _lane_counts[pattern, flags]() and not (
        R._can_be_empty and R._is_unicode and R.nfa.has_word_boundary
    ):
        return comptime (looks_ahead(R._lfdfa))
    return False


def _one_first_byte(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Bool:
    """Comptime: every match starts with one byte, or with either case of a
    letter."""
    var n = 0
    for b in range(256):
        n += Int((bitmap[b >> 3] >> UInt8(b & 7)) & 1)
    return n <= 2


def _lane_counts[pattern: String, flags: RegexFlags]() -> Bool:
    """The verbs' loop of the pattern is the leftmost-first lane's."""
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane
        and not R._use_lazy_lf
        and not R._use_runs
        and not R._use_words
        and not R._one_match
        and not R._whole_input
        and not R._strategy.use_simd_literal
    ):
        comptime v = True
        return v
    comptime w = False
    return w


def _lane_fp_ok[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    # (A candidate of the lazy automaton costs more than the scan for it.)
    comptime COST = fingerprint_cost(R._fp) * (0.5 if R._use_lazy_lf else 1.0)
    comptime if COST < 1.0:
        comptime PIVOT = R._lf_pivot[
            1
        ] if R._use_lf_lane and not R._use_lazy_lf else -1
        comptime if COST < _plan_rival(
            R._fpre.bytes,
            R._fpre.caseless,
            PIVOT,
            R._inner_lit if R._use_lf_lane else R._bt_lit,
            R._first_byte_bitmap,
            R._use_word_start,
        ):
            return True
    return False


def _lane_gap_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._plan_ok
        and (
            not R._use_scan_filter
            or (
                R._strategy.fprefix_len == 1
                and R._use_lf_lane
                and len(R.nfa.states) >= PLAN_BYTE_STATES
            )
        )
        and (not R._fp_ok or R._fp.density >= PLAN_WEAK_FP)
        and (R._use_lf_lane or not (R._bt_by_line or R._use_bt_window))
        and not R._use_rev_inner
    ):
        return True
    return False


def _lane_plan_stops_often[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        R._use_lf_lane
        and not R._use_lazy_lf
        and R._lf_pivot[0] < 0
        and not R._use_scan_filter
        and R._strategy.first_byte_useful
        and R._strategy.start_anchor != AnchorKind.bol_multiline
    ):
        return True
    return False


def _lane_gap_fp[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if R._use_gap and R._gap.narrows() and R._fp.valid:
        return R._fp.density < 0.5 * bits_prob(
            bitcast[DType.uint64, 4](R._first_byte_bitmap)
        )
    return False


def _lane_part_on[pattern: String, flags: RegexFlags]() -> Bool:
    comptime R = Regex[pattern, flags]
    comptime if (
        (R._use_lf_dfa or R._use_dfa_span)
        and (R._use_scan_filter or R._lf_pivot_direct)
        and R._strategy.start_anchor != AnchorKind.bol
        and not R._fp_ok
        and (not R._use_gap or R._plan_late)
    ):
        return True
    return False


def _lane_asks_part[pattern: String, flags: RegexFlags]() -> Bool:
    """Comptime: the part is asked for. Not where it is the required literal
    in other words (`[a-z]+://`): the lane has looked for that already."""
    comptime R = Regex[pattern, flags]
    comptime if R._part.valid and not (
        R._use_rev_literal and R._part.fp.full >= _part_least(R._inner_lit)
    ):
        return True
    return False


def _part_least(lit: InnerLiteral) -> Float64:
    """How rare a part has to be to say more than `lit` does."""
    var p = Float64(0.1)
    for i in range(len(lit.bytes)):
        var b = Int(lit.bytes[i])
        p *= BYTE_PROBS[b] + (BYTE_PROBS[b - 32] if lit.caseless[i] else 0.0)
    return p


def _start_plans[pattern: String, flags: RegexFlags]() -> StartPlans:
    """Comptime: which of a `Regex`'s start plans is asked, and when. The
    plans themselves, and what they are tried for: `Regex._fp`, `._gap`."""
    comptime R = Regex[pattern, flags]
    var first = bits_prob(bitcast[DType.uint64, 4](R._first_byte_bitmap))
    var min_rest = PLAN_MIN_REST
    comptime if not R._use_rev_literal:
        # (Not where the lane goes from line start to line start.)
        if first >= 0.25 and (
            R._strategy.start_anchor != AnchorKind.bol_multiline
        ):
            min_rest = PLAN_MIN_REST_COMMON
        comptime if R._plan_stops_often:
            # A fingerprint reads such a text in the time of a stop or two.
            var stops = first * (0.25 if R._use_word_start else 1.0)
            # (No share at all: `[\x01\x02]`.)
            if stops * Float64(min_rest) > PLAN_STOPS:
                min_rest = max(PLAN_MIN_REST_STOPS, Int(PLAN_STOPS / stops))
    comptime if not R._use_lf_lane:
        min_rest = PLAN_MIN_REST_BT
    var scan_rest = min_rest
    var most = 0.5 * first
    comptime if R._use_lf_lane and R._lf_pivot[0] >= 0:
        most = BYTE_PROBS[max(R._lf_pivot[1], 0)]
        if most < PLAN_RARE_PIVOT:
            scan_rest = PLAN_MIN_REST_PIVOT
            min_rest = scan_rest
        comptime if R._lf_anchored_classic or R._lf_anchored_sbt:
            most *= 0.25
        else:
            most *= 1.1
    # A pattern with a scan for its beginning, or for its pivot byte, that
    # must also contain something rare further in (`/\\*.*?\\*/`): once
    # that is not in the rest of the input, nothing matches there.
    var one = R._use_scan_filter
    var use_gap = (
        R._gap.valid
        and R._gap.fp.density < most
        and (
            not R._fp_ok
            or R._gap.fp.density * (16.0 if one else 64.0) < R._fp.density
            # One that says little without its check is asked for less often
            # only if that says more than the anchor does.
            or (
                R._fp.density > 0.02 and R._gap.fp.density < 0.7 * R._fp.checked
            )
        )
        # Its scan for one byte is a fast one, and as a rule the attempts there
        # fail at once: a quote, `[А-Я]`.
        and (
            not one
            or (R._gap.narrows() and R._gap.fp.density * PLAN_BYTE_GAIN < first)
        )
    )
    # Alone where most bytes can begin a match and nothing else says where;
    # behind a fingerprint that ends where the pattern's parts begin to have
    # more than one length.
    var use_bits = False
    comptime if _lane_bits_on[pattern, flags]():
        if R._fp_ok:
            use_bits = (
                R._bits.valid
                and not use_gap
                and R._bits.least >= BIT_MIN_STEPS
                and not R._bits.fixed
            )
        else:
            use_bits = (
                R._bits.valid
                and not use_gap
                and R._bits.density <= BIT_MAX_DENSITY
            )
    return StartPlans(
        R._fp_ok and not use_gap,
        use_gap,
        use_bits,
        min_rest,
        scan_rest,
    )


enum _Ask(Equatable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """The one thing that `Regex._ask` looks for first."""

    case nothing
    case prefix
    """The literal, or the alternation of them, that every match starts
    with."""
    case literal
    """The literal that every match contains (`Regex._use_rev_literal`)."""
    case pivot
    """A run of the leading class that the pivot byte ends."""
    case byte
    """The byte that every match contains, with what must follow it."""


struct _SpanPike[num_slots: Int, span: Bool, rows: Int, lazy: Bool](Movable):
    """The capture lane's per-walk span-confirm state, declared by the
    verbs and reached through `_LFWalk.pike` — a pointer, never the
    struct by value (see `_LFWalk`).

    `sbt_ok` — the backtracker has not yet given up on a span confirm in
    this walk; once it has, every later span of the walk goes straight
    to the Pike VM (`_span_fill_slots`) in `vm`, built once on that
    first give-up and reused. Without the latch a pattern whose
    confirm always exhausts the budget (`(a*)*b`) paid SBT_BUDGET per
    match (measured 64x the whole-input Pike on a 900-byte findall); with
    it the loss on a later, non-pathological span is one Pike pass over
    that span. The capture-free instantiation has a `NoneType` field in
    its place.

    `loops` — what the walk's anchored attempts found out about the
    pattern's loops (`SbtLoopMemo`). Set up only when there are such
    attempts and loops (`Regex._lf_loops`): eight stores that a search
    from one table walk would feel (`^(?:ab|cd)` on a miss 2.9 -> 3.7 ns).

    `gap` — how the walk's start plan stands (`GapAt`); set up only for a
    pattern that has one (`Regex._tracks_gap`).

    `quiet` — on the lazy lane, where its walks found nothing more.
    """

    var sbt_ok: Bool
    # Here for the pointer: passed by value (as any `mut` argument is) it
    # cost every match of every pattern 60 instructions.
    var gap: GapAt
    var loops: SbtLoopMemo[Self.rows]
    var vm: _LatePike[Self.num_slots, False] if Self.span else NoneType
    var quiet: QuietNotes if Self.lazy else NoneType

    @always_inline
    def __init__(
        out self, loops: Bool = True, tracks: Bool = True, later: Bool = False
    ):
        self.sbt_ok = True
        self.gap = GapAt(tracks, later)
        self.loops = SbtLoopMemo[Self.rows](loops)
        comptime if Self.span:
            self.vm = _LatePike[Self.num_slots, False]()
        else:
            self.vm = None
        comptime if Self.lazy:
            self.quiet = QuietNotes()
        else:
            self.quiet = None


struct _LFWalk[P: Movable, origin: MutOrigin](Copyable, Movable):
    """Per-walk state of the leftmost-first lane (one per search / finditer
    / findall / replace / split call), threaded through `_lf_next_match`.

    `speculate` — the anchored-first attempt is still allowed (cleared
    once an attempt runs out of LF_SBT_ATTEMPT_BUDGET, see
    `_lf_next_match`). `pike` — the verb's `_SpanPike` (the capture
    lane's span-confirm latch and lazily built Pike VM).

    A Bool and a pointer, and the pointer value is what crosses into the
    out-of-line scan tail — never a struct. What the pointee costs to
    construct is the whole game: measured on the html findall row, whose
    every match is an attempt-success that never builds a VM, a pointee
    with `Optional[PikeVM]` / `Optional[_VMBuffers]` fields cost 86 ns
    per verb call in construction + destruction — 2x the row — as soon
    as any use of the walk kept it live; `_LatePike` is one word (see
    there). Same family as C4's `memo_addr` finding in
    `_sbt_try_match`: whatever lives in a verb's frame or crosses a call
    must be trivial on the fast path. The pointer carries `origin`, so
    the verb's `_SpanPike` outlives the walk.
    """

    var speculate: Bool
    # What `_lf_try_sbt` may still lose in this walk: none, no attempt.
    var credit: Int
    var pike: Pointer[Self.P, Self.origin]
    # The forward walker's acceleration still pays on this input; the
    # first walk that finds it does not clears it for the rest of the verb
    # (`edfa_match_at_adaptive`), so a findall over prose stops re-probing
    # its skip states at every match.
    var accel: Bool
    # False: the verb reads the ends of the matches and nothing else, so the
    # scan leaves out the reverse walk and the slots, and what comes back as
    # a start is only some position in front of the end. For patterns that
    # cannot match empty (`_each_match`'s `ends_only`).
    var starts: Bool

    @always_inline
    def __init__(
        out self,
        pike: Pointer[Self.P, Self.origin],
    ):
        self.speculate = True
        self.credit = LF_TRY_CREDIT
        self.pike = pike
        self.accel = True
        self.starts = True


struct _IterRest[pattern: String, flags: RegexFlags](Movable):
    """What `MatchIter` keeps for the pattern's own lane, from step to step. An
    `_LFWalk` points at its `_SpanPike`, so it is put together for each step
    and never kept: the pointer would dangle once the iterator moved."""

    comptime _R = Regex[Self.pattern, Self.flags]
    comptime LF = Self._R._use_lf_lane
    comptime GIVES_UP = _lane_iter_gives_up[Self.pattern, Self.flags]()

    var speculate: Bool
    var credit: Int
    var accel: Bool
    var far_at: Int
    """`Regex._bt_candidate`'s."""
    var retried: Bool
    """`_far_each`'s second attempt has been made."""
    var pike: Self._R._Pike
    var memo: SbtMemo if not Self.LF else NoneType
    var loops: Self._R._Loops if not Self.LF else NoneType
    var vm: _LatePike[
        Self._R._num_slots, Self._R._may_look
    ] if Self.GIVES_UP else NoneType
    """The Pike VM the rest of the input is left to once an engine has given up
    (see `_each_match`); empty until then."""
    var far: Self._R._Ahead if Self._R._ahead else NoneType
    """Walks that read far behind their matches (ahead.mojo)."""

    @always_inline
    def __init__(out self, known: Int):
        """`known`: `GapAt.known`."""
        self.speculate = True
        self.credit = LF_TRY_CREDIT
        self.accel = True
        self.far_at = 0
        self.retried = False
        self.pike = Self._R._Pike(
            Self._R._lf_loops,
            Self._R._tracks_gap,
            Self._R._use_plan,
        )
        comptime if Self._R._use_plan:
            self.pike.gap.known = known
        comptime if not Self.LF:
            self.memo = SbtMemo()
            self.loops = Self._R._Loops(Self._R._bt_loops)
        else:
            self.memo = None
            self.loops = None
        comptime if Self.GIVES_UP:
            self.vm = _LatePike[Self._R._num_slots, Self._R._may_look]()
        else:
            self.vm = None
        comptime if Self._R._ahead:
            self.far = Self._R._Ahead(AHEAD_FIRST)
        else:
            self.far = None


comptime LATE_STEPS = 4
"""So many matches of an iterator the token lane leaves to the pattern's own
lane before that gets a state to keep, which costs an allocation: 45 ns."""

comptime LATE_REST = 1024
"""With so much text left it gets one for the second match: without a state
each one pays for the start plan's set-up again."""


comptime ITER_LONG = 16
"""Matches of so many bytes and more make an iterator look for room for the next
one first."""


struct _LateRest[pattern: String, flags: RegexFlags](Movable):
    """An `_IterRest` that is there once the token lane has left LATE_STEPS
    matches to the pattern's own lane (`_late_step`): an address, and how many
    it were until then. What the token lane goes
    by is a handful of numbers, and they stay in registers as long as no part
    of the iterator has its address taken: one that lies in memory costs a
    text of 50 bytes a third of its time."""

    var _at: Int

    @always_inline
    def __init__(out self):
        self._at = 0

    @always_inline
    def keep(mut self, at: Int):
        """(An assignment to the only field from outside counts as a new value:
        what the old one holds was freed in front of it.)"""
        self._at = at

    @always_inline
    def __deinit__(deinit self):
        if self._at > LATE_STEPS:
            _iter_rest_free[Self.pattern, Self.flags](self._at)


@no_inline
def _iter_rest_new[pattern: String, flags: RegexFlags](known: Int) -> Int:
    var p = unsafe_alloc[_IterRest[pattern, flags]](1)
    p.unsafe_write(_IterRest[pattern, flags](known))
    return Int(p)


@no_inline
def _iter_rest_free[pattern: String, flags: RegexFlags](at: Int):
    var p = Pointer[_IterRest[pattern, flags], MutAnyOrigin](
        unsafe_from_address=at
    )
    p.unsafe_deinit_pointee()
    p.unsafe_free()


struct MatchIter[
    pattern: String,
    flags: RegexFlags,
    re_origin: MutOrigin,
    io: ImmOrigin,
    captures: Bool = True,
](Iterator, Movable):
    """The matches of `Regex.iter()`, found one at a time as they are asked
    for: the sequence `finditer` returns, without the List and without the
    work behind the match the caller stops at.

    It borrows the `Regex` and the input. Both have to stay where they are
    while it lives, which the compiler checks; other verbs of the same
    `Regex` may run between two steps, because all a step leaves behind is
    the next start position and the end of the match before it.

    Without `captures` its matches have no groups, and what a lane does only to
    fill them is not done.
    """

    comptime _R = Regex[Self.pattern, Self.flags]
    comptime Element = MatchResult[Self._R._num_slots if Self.captures else 0]
    comptime _Rest = _IterRest[Self.pattern, Self.flags]
    comptime _TOKENS = Self._R._TOK.ok
    comptime _LATE = _lane_iter_late[Self.pattern, Self.flags]()
    # The class runs need nothing but their cursor.
    comptime _OWN = not (Self._LATE or Self._R._use_runs)

    var _re: Pointer[Self._R, Self.re_origin]
    var _input: Span[Byte, Self.io]
    # Where the next match may start; past the input when there is none.
    var _pos: Int
    var _near: _NearGate
    # Where the last match ended, -1 before the first (`_each_match`'s
    # `behind`); kept up only for a pattern that can match empty.
    var _behind: Int
    # The caller's start, where an empty match is one even inside a
    # character (`Regex._refused`).
    var _first: Int
    # Up to here every match is an empty one (`_lane_empty_run`).
    var _quiet: Int
    # The block of text the class-run lane is in (class_runs.mojo).
    var _run: RunCursor if Self._R._use_runs else NoneType
    # The window of text the token lane is in (tokens.mojo).
    var _tok: TokWindow if Self._TOKENS else NoneType
    var _late: _LateRest[Self.pattern, Self.flags] if Self._LATE else NoneType
    var _own: Self._Rest if Self._OWN else NoneType

    @always_inline
    def __init__(
        out self,
        re: Pointer[Self._R, Self.re_origin],
        input: Span[Byte, Self.io],
        pos: Int,
        at: Int,
    ):
        """`at`: where `Regex._ask` found its thing."""
        self._re = re
        self._input = input
        self._pos = pos
        self._near = Self._R._near_gate(len(input) - pos, at - pos)
        self._behind = -1
        self._first = pos
        self._quiet = -1
        comptime if Self._TOKENS:
            self._tok = TokWindow(len(input) - pos)
        else:
            self._tok = None
        comptime if Self._LATE:
            self._late = _LateRest[Self.pattern, Self.flags]()
        else:
            self._late = None
        comptime if Self._OWN:
            # (As in `_each_match`.)
            self._own = Self._Rest(pos if Self._R._use_lf_lane else at)
        else:
            self._own = None
        comptime if Self._R._use_runs:
            self._run = RunCursor()
            Self._R._run_start(input, pos, self._run)
        else:
            self._run = None

    def __iter__(var self) -> Self:
        return self^

    @always_inline
    def __next__(mut self) raises StopIteration -> Self.Element:
        var m = self._advance()
        if not m.matched:
            raise StopIteration()
        return m^

    @always_inline
    def _advance(mut self) -> Self.Element:
        """The next match, or `no_match()` when there is none left, on this
        call and every later one. In the caller's code only where the numbers
        of the token lane are to stay in registers: a wide alternation's
        iterator was 1.2 times as slow with its whole step in the loop."""
        comptime if Self._TOKENS:
            return self._turn()
        else:
            return self._turn_apart()

    def _turn_apart(mut self) -> Self.Element:
        return self._turn()

    @always_inline
    def _turn(mut self) -> Self.Element:
        # (The masks of the first two have the answer where the rest is too
        # short, but not that the iterator is at its end. Behind a long match
        # there is often no room for another.)
        comptime LEAST = 0 if (
            (Self._TOKENS or Self._R._use_runs)
            and Self._R._lengths[0] < ITER_LONG
        ) else max(Self._R._lengths[0], 0)
        if unlikely(self._pos > len(self._input) - LEAST):
            return Self.Element.no_match()
        while True:
            var m: Self.Element
            if Self._R._EMPTY_RUN[0] and self._pos < self._quiet:
                m = Self._span(self._pos, self._pos)
                comptime if Self._TOKENS:
                    self._tok.leave()
            else:
                m = self._step()
                comptime if Self._R._EMPTY_RUN[0]:
                    if m.start == m.end and m.start % QUIET_STEP == 0:
                        self._quiet = _quiet_until[Self._R._EMPTY_RUN[1]](
                            self._input, m.start
                        )
            if unlikely(not m.matched):
                self._pos = len(self._input) + 1
            elif not Self._R._can_be_empty or m.end > m.start:
                self._pos = m.end
                comptime if Self._R._can_be_empty:
                    self._behind = m.end
            else:
                self._pos = _scan_bump[Self._R._scan_step](self._input, m.start)
                comptime if Self._R._can_be_empty:
                    # Right behind the last match: not one, see
                    # `_each_match`.
                    var skip = m.start == self._behind
                    comptime if Self._R._refuses:
                        skip = skip or Self._R._refused(
                            self._input, m.start, self._first
                        )
                    if skip:
                        if self._pos <= len(self._input):
                            continue
                        return Self.Element.no_match()
            return m^

    @staticmethod
    @always_inline
    def _found(
        rng: Tuple[Int, Int], slots: Array[Int, Self._R._num_slots]
    ) -> Self.Element:
        """The match `rng`, or none (< 0)."""
        comptime if Self.captures:
            return Self.Element(
                matched=rng[0] >= 0,
                start=rng[0],
                end=rng[1],
                slots=rebind[Array[Int, Self.Element.num_slots]](slots).copy(),
            )
        else:
            return Self.Element(
                matched=rng[0] >= 0,
                start=rng[0],
                end=rng[1],
                slots=Array[Int, Self.Element.num_slots](fill=-1),
            )

    @staticmethod
    @always_inline
    def _span(start: Int, end: Int) -> Self.Element:
        """A match without groups."""
        return Self.Element(
            matched=True,
            start=start,
            end=end,
            slots=Array[Int, Self.Element.num_slots](fill=-1),
        )

    @staticmethod
    @always_inline
    def _of(var m: MatchResult[Self._R._num_slots]) -> Self.Element:
        comptime if Self.captures:
            return rebind_var[Self.Element](m^)
        else:
            return Self.Element(
                matched=m.matched,
                start=m.start,
                end=m.end,
                slots=Array[Int, Self.Element.num_slots](fill=-1),
            )

    @always_inline
    def _step(mut self) -> Self.Element:
        """One turn of `_each_match`'s loop on the pattern's lane."""
        comptime if Self._R._use_runs:
            var rng = Self._R._run_step(self._input, self._pos, self._run)
            var slots = materialize[ALL_NEG_ONES[Self._R._num_slots]]()
            Self._R._run_slots(self._input, rng, slots)
            return Self._found(rng, slots)
        else:
            var pos = self._pos
            comptime if Self._TOKENS:
                var slots = materialize[ALL_NEG_ONES[Self._R._num_slots]]()
                var rng = self._re[]._tok_next(
                    self._input, pos, self._tok, self._near, slots
                )
                if rng[0] >= 0 or pos > len(self._input):
                    return Self._found(rng, slots)
            comptime if Self._LATE:
                var late = self._late._at
                var m = Self._late_step(self._re, self._input, pos, late)
                self._late.keep(late)
                return m^
            else:
                return Self._lane_step(
                    self._re,
                    self._input,
                    pos,
                    self._near,
                    Pointer(to=self._own).unsafe_bitcast[Self._Rest](),
                )

    @staticmethod
    @no_inline
    def _late_step(
        re: Pointer[Self._R, Self.re_origin],
        input: Span[Byte, Self.io],
        pos: Int,
        mut late: Int,
    ) -> Self.Element:
        """`_lane_step` behind the token lane. Out of line, with every question
        about `late` (`_LateRest`): what that takes in registers would be the
        masks' (dense matches took a quarter more time)."""
        var near = _NearGate()
        var here: Optional[Self._Rest] = None
        if late < (LATE_STEPS if len(input) - pos < LATE_REST else 1):
            late += 1
            here = Self._Rest(pos)
        elif late <= LATE_STEPS:
            late = _iter_rest_new[Self.pattern, Self.flags](pos)
        var rest = Pointer[Self._Rest, MutAnyOrigin](unsafe_from_address=late)
        if here:
            rest = Pointer(to=here.unsafe_value()).unsafe_origin_cast[
                MutAnyOrigin
            ]()
        var m = Self._lane_step(re, input, pos, near, rest)
        _ = here^
        return m^

    @staticmethod
    @always_inline
    def _lane_step[
        ro: MutOrigin, //
    ](
        at: Pointer[Self._R, Self.re_origin],
        input: Span[Byte, Self.io],
        start: Int,
        mut near: _NearGate,
        rest: Pointer[Self._Rest, ro],
    ) -> Self.Element:
        """`_step` on the pattern's own lane, from `start` on. Not a method:
        nothing here takes the iterator's address (`_LateRest`)."""
        ref re = at[]
        ref own = rest[]
        var pos = start
        comptime if Self._R._ahead:
            if own.far.asked():
                var slots = materialize[ALL_NEG_ONES[Self._R._num_slots]]()
                var rng = re._ahead_next(
                    input,
                    pos,
                    own.far,
                    slots,
                    Pointer(to=own.pike),
                    fill=Self.captures,
                )
                if rng[0] == AHEAD_LATER:
                    # (Out of line: another way back into the lane below
                    # costs every match there.)
                    return Self._step_again(at, input, pos, rest)
                return Self._found(rng, slots)
        comptime if Self._R._use_words:
            var rng = re._words_next(input, pos, Pointer(to=own.pike.gap))
            return Self._found(rng, Self._R._words_slots(rng))
        elif Self._R._one_match:
            if pos > 0:
                return Self.Element.no_match()
            return Self._of(re._search_in[False](input, 0, Int.max))
        elif Self._R._strategy.use_simd_literal:
            var at = re._lit_find(input, re._simd_lit, pos)
            if at < 0:
                return Self.Element.no_match()
            return Self._span(at, at + Self._R._strategy.prefix_len)
        elif Self._R._use_lf_lane:
            var walk = _LFWalk(Pointer(to=own.pike))
            walk.speculate = own.speculate
            walk.credit = own.credit
            walk.accel = own.accel
            var slots = materialize[ALL_NEG_ONES[Self._R._num_slots]]()
            comptime if Self._R._near_walks:
                if own.speculate and (Self._TOKENS or near.asked()):
                    var at = -1
                    var rng = re._near_match(
                        input,
                        pos,
                        slots,
                        own.pike.loops,
                        own.speculate,
                        at,
                    )
                    comptime if not Self._TOKENS:
                        near.answer(rng[0] >= 0)
                    if rng[0] >= 0 or pos > len(input):
                        return Self._found(rng, slots)
                    walk.speculate = own.speculate
            elif Self._R._near_behind:
                if own.speculate and near.asked():
                    var rng = re._near_token(
                        input,
                        pos,
                        slots,
                        own.pike.loops,
                        own.speculate,
                        near,
                    )
                    if rng[0] >= 0:
                        return Self._found(rng, slots)
                    walk.speculate = own.speculate
            var rng = re._lf_next_match(
                input, pos, walk, slots, fill=Self.captures
            )
            own.speculate = walk.speculate
            own.credit = walk.credit
            own.accel = walk.accel
            return Self._found(rng, slots)
        elif Self._R._strategy.use_teddy:
            var rng = re._teddy_next(input, pos)
            if rng[0] < 0:
                return Self.Element.no_match()
            return Self._span(rng[0], rng[1])
        else:
            comptime if Self._Rest.GIVES_UP:
                if own.vm.built():
                    return Self._pike_step(input, pos, own.vm)
            try:
                var slots = materialize[ALL_NEG_ONES[Self._R._num_slots]]()
                comptime if Self._R._bt_by_line:
                    var rng = re._bt_next_bol[filtered=False](
                        input, pos, slots, own.memo, own.loops
                    )
                    return Self._found(rng, slots)
                else:
                    while pos <= len(input):
                        pos = re._bt_next[True](
                            input,
                            len(input),
                            pos,
                            own.pike.gap,
                            own.far_at,
                        )
                        if pos < 0:
                            break
                        var end = re._bt_at(
                            input, pos, slots, own.memo, own.loops
                        )
                        if end >= 0:
                            comptime if Self._R._use_plan:
                                own.pike.gap.matched()
                            return Self._found((pos, end), slots)
                        pos = re._bt_failed(input, pos, own.far_at, own.loops)
                    return Self.Element.no_match()
            except EngineGaveUp:
                # See match(): dead under `_never_raises`, gated so
                # the Pike VM is not elaborated into its binary.
                comptime if not Self._Rest.GIVES_UP:
                    assert False, "a walk without a budget raised"
                    return Self.Element.no_match()
                else:
                    comptime if Self._R._use_bt_far:
                        if not own.retried:
                            # As `_far_each`.
                            own.retried = True
                            own.far_at = FAR_NOW
                            comptime if Self._R._use_plan:
                                # Its next candidate may be the same start.
                                own.pike.gap.stop()
                            own.memo.clear()
                            own.loops = Self._R._Loops()
                            return Self._step_again(at, input, start, rest)
                    # The rest of the input is the Pike VM's. One input for the
                    # whole walk: lookahead tables last it.
                    own.vm.build(runtime_nfa[Self._R._pat](), keep_look=True)
                    return Self._pike_step(input, start, own.vm)

    @staticmethod
    @no_inline
    def _step_again[
        ro: MutOrigin, //
    ](
        at: Pointer[Self._R, Self.re_origin],
        input: Span[Byte, Self.io],
        pos: Int,
        rest: Pointer[Self._Rest, ro],
    ) -> Self.Element:
        var near = _NearGate()
        return Self._lane_step(at, input, pos, near, rest)

    @staticmethod
    def _pike_step(
        input: Span[Byte, Self.io],
        pos: Int,
        mut vm: _LatePike[Self._R._num_slots, Self._R._may_look],
    ) -> Self.Element:
        comptime if Self._R._has_backref:
            return Self.Element.no_match()
        else:
            comptime if Self._R._num_slots > 32:
                return Self._pike_apart(input, pos, vm)
            else:
                return Self._of(vm.run(input, pos, unanchored=True))

    @staticmethod
    @no_inline
    def _pike_apart(
        input: Span[Byte, Self.io],
        pos: Int,
        mut vm: _LatePike[Self._R._num_slots, Self._R._may_look],
    ) -> Self.Element:
        """`_pike_step` out of line: a match with many groups lies in memory
        anyway, and the VM's code in the loop takes its registers (a lexer of
        88 groups: 1.25 times as long). With few groups the call costs more
        than it saves: the iterator then has to be in memory."""
        return Self._of(vm.run(input, pos, unanchored=True))


struct SplitIter[
    pattern: String, flags: RegexFlags, re_origin: MutOrigin, io: ImmOrigin
](Iterator, Movable):
    """The pieces of `Regex.split_iter()`, cut out one at a time as they are
    asked for: what `split` returns, without the List. Borrows what `MatchIter`
    does."""

    comptime Element = StringSpan[Self.io]

    var _matches: MatchIter[
        Self.pattern, Self.flags, Self.re_origin, Self.io, False
    ]
    # Where the next piece begins, -1 when there is none.
    var _from: Int
    # Counts down to the last match to split at; from 0 it never gets there.
    var _left: Int

    @always_inline
    def __init__(
        out self,
        var matches: MatchIter[
            Self.pattern, Self.flags, Self.re_origin, Self.io, False
        ],
        start: Int,
        limit: Int,
    ):
        self._matches = matches^
        self._from = start
        self._left = limit
        if limit < 0:
            self._matches._pos = len(self._matches._input) + 1

    def __iter__(var self) -> Self:
        return self^

    @always_inline
    def __next__(mut self) raises StopIteration -> Self.Element:
        var start = self._from
        if start < 0:
            raise StopIteration()
        var m = self._matches._advance()
        self._from = m.end
        if not m.matched:
            m.start = len(self._matches._input)
        else:
            if unlikely(self._left > 0):
                self._left -= 1
                if self._left == 0:
                    self._matches._pos = len(self._matches._input) + 1
        return text_of(span_cut(self._matches._input, start, m.start))


struct Regex[pattern: String, flags: RegexFlags = RegexFlags()](
    Copyable, Movable
):
    """A compile-time regex where parsing and NFA construction happen during
    compilation.

    `flags` is the same as writing them inline: `Regex["ab", RegexFlags(
    RegexFlags.IGNORECASE)]` compiles `(?i)ab`.

    The backtracking engine is specialized per-NFA-state via comptime
    parameters. Each NFA state becomes a distinct function instantiation that
    keeps only the branch for its own kind, eliminating runtime dispatch on
    state kind; acyclic chains inline aggressively. Cyclic splits still
    recurse — see backtrack.mojo.
    """

    # The pattern the backtracker re-derives its NFA from: exactly
    # `pattern` for the default flags, so its per-state symbols and NFA
    # memo entry are the flag-free ones. The ternary is load-bearing: a
    # String RETURNED by a comptime call is a different interpreter value
    # (and symbol mangling) even when equal. `nfa` takes the flags as an
    # operand instead of going through `_pat`: every lane method's type
    # mentions `nfa` (via `_num_slots`), and routing it through the
    # ternary cost ~20% of compile time on bench.mojo.
    comptime _pat = Self.pattern if Self.flags.value == 0 else apply_flags(
        Self.pattern, Self.flags.value
    )
    comptime nfa = _build_static_nfa(Self.pattern, Self.flags.value)
    # One Tarjan pass and one depth plan per pattern: the selection
    # predicates below used to each call `split_cycle_flags(Self.nfa)`
    # inside their own bodies, and calls made inside interpreted bodies
    # are never memoized (only decl-level applies are) — up to five
    # O(states) passes per pattern. The depth plan had the same shape:
    # `_sbt_needs_depth_guard` re-ran the plan AND a Tarjan pass inside
    # it for each distinct caller (this field, `sbt_memo_rows`, the
    # walker's own `PLAN`), so a backtracker-lane pattern paid 3 plans
    # and 4 Tarjan passes. Both are fields now; the walkers reach the
    # same cache entries through decl-level applies on the memoized NFA.
    comptime _cyclic = split_cycle_flags(Self.nfa)
    # Too many states for a walk that is code (WALK_MAX_STATES): the
    # backtracker's attempts are made by the heap walk, over the NFA as data
    # (`_bt_wide`), and the searches run on the lazy DFA where it can.
    comptime _each_mid = _lane_each_mid[Self.pattern, Self.flags]()
    comptime _wide = _lane_wide[Self.pattern, Self.flags]()
    comptime _sbt_plan = _depth_plan_of[Self.pattern, Self.flags]()
    # `(?:^|/)x` behind the start of the text is `(?:/)x`, which the searches
    # look for once an attempt at the start has failed. "": no such pattern.
    comptime _mid = _lane_mid[Self.pattern, Self.flags]()
    comptime _is_unicode = Self.nfa.is_unicode
    # "The fallback is not the Pike VM": the walk is unbudgeted and never
    # raises (see `SbtFallback`).
    comptime _has_backref = sbt_fallback(Self.nfa) != SbtFallback.pike
    comptime _group_count = Self.nfa.group_count
    # `PikeVM.looks`: every lookaround clears the flag (as a few anchors do).
    comptime _may_look = not Self.nfa.can_use_dfa
    comptime _num_slots = 2 * Self.nfa.group_count
    # Can a match be empty? The list verbs then have to know where the last
    # one ended (`_each_match`). True as well where it cannot be told: when
    # a match can consist of backreferences alone.
    comptime _can_be_empty = _min_match_len(Self.nfa, 1) == 0
    # The searches try every byte, and a match may be empty: the ones inside
    # a character have to be refused (`_refused`).
    comptime _refuses = _lane_refuses[Self.pattern, Self.flags]()
    # The fewest and (or -1) the most bytes a match takes: what is asked of
    # the input before anything else.
    comptime _lengths = match_lengths(Self.nfa, Self._cyclic)
    # With fewer bytes to go every match is empty, and one is right here: a
    # walk would go to the end of the input to say so, for each of them. 0:
    # not asked.
    comptime _only_empty = _lane_only_empty[Self.pattern, Self.flags]()
    # `^...$`: a match is the whole input, and search() is match() — where
    # match() is no slower than the search verbs' own attempt.
    comptime _whole_input = _lane_whole_input[Self.pattern, Self.flags]()
    comptime _scan_step = ScanStep.byte if (
        not Self._is_unicode or Self.nfa.byte_part
    ) else (ScanStep.character if Self._can_be_empty else ScanStep.lead_byte)
    comptime _start = Self.nfa.start
    comptime _prefix = extract_literal_prefix(Self.nfa)
    comptime _fpre = extract_filter_prefix(Self.nfa)
    comptime _alt_prefix = extract_alt_prefix(Self.nfa)
    comptime _first_byte_bitmap = extract_first_byte_bitmap(Self.nfa)
    comptime _sandwich = extract_match_sandwich(Self.nfa)
    comptime _lit_alt = extract_literal_alternation(Self.nfa)
    # What the Teddy walkers read: the two literal alternations again,
    # rebuilt from a literal so their per-literal, per-byte decl-level
    # reads do not each pay for the NFA behind the extraction (see
    # `literal_alt_unpack`).
    comptime _lit_alt_rt = literal_alt_unpack(
        static_bytes[literal_alt_pack(Self._lit_alt)]()
    )
    # The byte sets of the first offsets in Teddy's place, where they are the
    # cheaper test.
    comptime _prefix_fp = alt_fingerprint(
        Self.nfa,
        Self._alt_prefix,
        Self._strategy.use_teddy_prefix,
    )
    comptime _alt_prefix_rt = literal_alt_unpack(
        static_bytes[literal_alt_pack(Self._alt_prefix)]()
    )
    # Evaluated once as a field: _dfa_candidate walks the NFA several
    # times, and comptime memoization covers field declarations, not
    # repeated internal calls.
    comptime _dfa_shape_ok = _dfa_candidate(Self.nfa, Self._cyclic)
    # Capture-free: the classic table serves match(), the leftmost-first
    # lane the search verbs. With captures: the DFA-bounded capture lane
    # (`_use_dfa_span`) for the search verbs only — match() keeps the
    # backtracker, which fills the slots in the same pass.
    comptime _use_dfa_candidate = Self._dfa_shape_ok and Self._group_count == 0
    comptime _use_dfa_span_candidate = (
        Self._dfa_shape_ok and Self._group_count > 0
    )
    # Teddy-claimed patterns (pure literal alternations on shuffle targets)
    # never run the DFA engines, so skip their comptime determinization.
    comptime _build_dfas = _lane_build_dfas[Self.pattern, Self.flags]()
    # The classic table: match() (fullmatch) and the prefilter shapes.
    comptime _edfa = build_eager_dfa(Self.nfa, Self._build_dfas)
    # The leftmost-first table and its reverse companion: the search
    # verbs. Gated on the classic table having built: a pattern whose
    # set-based determinization overflows EDFA_STATE_CAP overflows the
    # ordered one too in every shape seen, and the leftmost-first build
    # would otherwise run to the cap before finding out (measured ~4 s
    # of wasted comptime per such pattern). The reverse build is gated
    # on the forward one for the same reason.
    comptime _lfdfa = build_lf_dfa(
        Self.nfa, _lane_build_lf[Self.pattern, Self.flags]()
    )
    comptime _rdfa = build_reverse_dfa(
        Self.nfa, _lane_build_rdfa[Self.pattern, Self.flags]()
    )
    # The classic table is referenced through `_group_count == 0 and`
    # guards: a capture pattern's strategy never reads it (match() is
    # the backtracker there), so a program that only calls match() on
    # capture patterns does not determinize — the tables elaborate when
    # a search verb reads `_use_dfa_span`.
    comptime _strategy_expr = _compute_strategy(
        Self.nfa,
        Self._prefix,
        Self._first_byte_bitmap,
        Self._group_count,
        Self._sandwich.valid,
        len(Self._sandwich.suffix),
        Self._group_count == 0 and Self._edfa.valid,
        Self._group_count == 0
        and sheng_viable(Self._edfa)
        and HAS_FAST_BYTE_SHUFFLE,
        Self._lit_alt.valid,
        Self._group_count == 0 and _pivot_prefilter(Self._edfa)[0] >= 0,
        Self._fpre.bytes,
        Self._alt_prefix.valid,
        Self._alt_prefix.min_len,
        Self._use_dfa_candidate,
    )
    comptime _strategy = _strategy_of[Self.pattern, Self.flags]()
    # The search-family lane (see MatchStrategy's docstring for why it is
    # not a strategy field). Referenced by the search verbs only.
    #
    # The lane runs ONE unanchored scan from the first candidate, so
    # after a false candidate it is the table's restart states that must
    # skip ahead. A pending `\b` splits those by look-behind class, and
    # the pair alternates every few bytes of prose; the region
    # acceleration (EagerDFA.region_states) scans the pair as one when
    # its exit set is sparse. When it is not and the pattern has a
    # candidate scanner (filter prefix or Teddy alternation prefix), the
    # search verbs stay on the backtracker, whose scanner jumps straight
    # to the next literal occurrence (measured 3.6x slower on the lane
    # before the region skip existed).
    comptime _use_lf_dfa = _lane_use_lf_dfa[Self.pattern, Self.flags]()
    # The DFA-bounded capture lane (Rust regex's meta "Core" strategy):
    # the search verbs of a capture pattern take the span from the same
    # unanchored forward scan + reverse walk as the lane above, then run
    # the backtracker anchored at the start and pinned to the end to fill
    # the slots (`_span_fill_slots`). Same `\b` scanner rule as above.
    # Mutually exclusive with `_use_lf_dfa` (captures vs. none); the
    # verbs read the two as one lane with a comptime slot-fill switch.
    comptime _use_dfa_span = _lane_use_dfa_span[Self.pattern, Self.flags]()
    # Where the tables overflow, the search verbs run on lazy_lf.mojo: one
    # unanchored forward walk for the leftmost-first end and a reverse walk
    # for the start, both built at runtime. They ride the leftmost-first
    # lane's verb loops; `_lf_next_match` dispatches.
    # Not where the class-run lane serves them, so that a `Regex` carries no
    # engine that nothing asks.
    comptime _use_lazy_lf = _lane_use_lazy_lf[Self.pattern, Self.flags]()
    # A capture pattern whose tables overflow is the backtracker's. When its
    # attempts keep failing, the same lazy DFA tells it where the next match
    # starts (`_bt_far`). Whether the tables overflow is not asked for the
    # fields, or a program that only calls match() would build them.
    comptime _has_lazy_lf = _lane_has_lazy_lf[Self.pattern, Self.flags]()
    comptime _has_far = _lane_has_far[Self.pattern, Self.flags]()
    comptime _may_go_far = _lane_may_go_far[Self.pattern, Self.flags]()
    comptime _use_bt_far = _lane_use_bt_far[Self.pattern, Self.flags]()
    # An anchor asks for a step at the end of the input. A `_wide` pattern
    # has no backtracker for its captures (lazy_look.mojo).
    comptime _use_look = _lane_use_look[Self.pattern, Self.flags]()
    comptime _use_lazy_slots = _lane_use_lazy_slots[Self.pattern, Self.flags]()
    # A start plan's candidates are tried on the backtracker first
    # (`_llf_try`), when that is little code: every state that this automaton
    # builds costs as much as a walk over hundreds of bytes, and one with a
    # counted gap (`(?s:.){0,100}`) builds them all along the text.
    comptime _llf_tries = _lane_llf_tries[Self.pattern, Self.flags]()
    # The leftmost-first table's bare restart states — one per start
    # context — when a candidate scanner exists (see `_lf_find_end`): a
    # literal filter, or a first-byte class rare enough that stopping to
    # scan for it beats the accelerated loop's per-byte checks; all -1
    # otherwise, and for a `^`-anchored pattern, which has no restart.
    comptime _lf_restart_stops = _lane_lf_restart_stops[
        Self.pattern, Self.flags
    ]()
    comptime _use_lf_lane = _lane_use_lf_lane[Self.pattern, Self.flags]()
    # One repeated class (class_runs.mojo) serves the search verbs without
    # an automaton. It comes first in each of their chains; the flags of
    # the lanes behind it are not read then, so no search table is built.
    comptime _runs = ClassRuns(Self.nfa)
    comptime _use_runs = _lane_use_runs[Self.pattern, Self.flags]()
    comptime _RUN_PLAN = Self._runs.plan
    comptime _RUN_FRONT = (
        Self._runs.front if Self._RUN_PLAN.front_at >= 0 else Self._RUN_PLAN
    )
    # And match(): a scan for a byte that is no member.
    comptime _whole_run = _lane_whole_run[Self.pattern, Self.flags]()
    comptime _RUN_TABLES = static_bytes[Self._runs.tables]()
    # The `span` type parameter of the lane's per-walk state (`_SpanPike`
    # / `_LFWalk`): on the lane, "fills slots" is exactly "has captures"
    # (the two lanes are mutually exclusive on `_group_count`), and this
    # LEAF expression is what must appear in the type. Mojo mangles a
    # comptime Bool parameter as its defining EXPRESSION, not its value,
    # so `_use_dfa_span` there — whose tree repeats `_dfa_shape_ok`, and
    # through it other predicates, at every short-circuit — gave
    # the three `@no_inline` lane methods 2 MB symbol names and a linker
    # assertion (`ld: name.size() <= maxLength`). Only ever read where
    # `_use_lf_lane` holds.
    # The capture lane may need the Pike VM for a span: not where the walk is
    # exact, and its groups are those of the span.
    comptime _span_lane = _lane_span_lane[Self.pattern, Self.flags]()
    comptime _use_lf_sheng = _lane_use_lf_sheng[Self.pattern, Self.flags]()
    # A list of strings, whole words or not (literal_list.mojo), serves the
    # search verbs without one either, and comes second in their chains.
    comptime _kinds = splits_and_last_kind(Self.nfa)
    comptime _list = LiteralList(Self.nfa)
    comptime _LIST_PLAN = Self._list.plan
    comptime _LIST_TABLES = static_bytes[Self._list.tables]()
    comptime _use_words = _lane_use_words[Self.pattern, Self.flags]()
    # What passes a text with few of them, if the strings have some rare byte
    # in common.
    comptime _words_fp = build_fingerprint(Self.nfa, False, Self._use_words)
    # The lazy DFA only backs DFA patterns whose CLASSIC comptime
    # determinization overflowed EDFA_STATE_CAP — and that Teddy didn't
    # claim. Lazy patterns never reach it (see _compute_strategy), and a
    # greedy pattern whose classic table fits but whose leftmost-first
    # table overflowed runs its search verbs on the backtracker: this
    # flag types two instance fields, so it must not depend on the
    # leftmost-first tables or every instantiation would elaborate them.
    comptime _use_lazy_dfa = _lane_use_lazy_dfa[Self.pattern, Self.flags]()
    # The table is the walk's hot data, so it materializes in the
    # narrowest element type the ids fit (see edfa_id_dtype), padded to
    # EDFA_TABLE_MIN_BYTES so the constant lowers to shared data instead
    # of a per-call stack copy (see edfa_table_len).
    comptime _EDFA_TN = edfa_table_len(Self._edfa.num_states)
    comptime _EDFA_DT = edfa_id_dtype(Self._edfa.num_states)
    comptime _EDFA_TABLE_S = table_bytes[Self._EDFA_DT](
        Self._edfa.table, Self._EDFA_TN
    )
    comptime _EDFA_FLAGS = int_arr[DType.uint8, Self._edfa.num_states](
        Self._edfa.flags, 0
    )
    comptime _EDFA_TABLE = static_bytes[Self._EDFA_TABLE_S]()
    # Narrowest tbl tier that holds this DFA: a 6-state DFA keeps 16-lane
    # masks even where 64 lanes are available (see sheng.mojo).
    comptime _SHENG_CAP = sheng_cap_for(Self._edfa, Self._strategy.use_sheng)
    comptime _SHENG_MASKS_S = sheng_masks_str[Self._SHENG_CAP](
        Self._edfa, Self._strategy.use_sheng
    )
    # Leftmost-first lane tables (same materialization rules as above).
    comptime _SHENG_MASKS = static_bytes[Self._SHENG_MASKS_S]()
    comptime _LFDFA_TN = edfa_table_len(Self._lfdfa.num_states)
    comptime _LFDFA_DT = edfa_id_dtype(Self._lfdfa.num_states)
    comptime _LFDFA_TABLE_S = table_bytes[Self._LFDFA_DT](
        Self._lfdfa.table, Self._LFDFA_TN
    )
    comptime _LFDFA_FLAGS = int_arr[DType.uint8, Self._lfdfa.num_states](
        Self._lfdfa.flags, 0
    )
    comptime _LF_SHENG_CAP = sheng_cap_for(Self._lfdfa, Self._use_lf_sheng)
    comptime _LF_SHENG_MASKS_S = sheng_masks_str[Self._LF_SHENG_CAP](
        Self._lfdfa, Self._use_lf_sheng
    )
    comptime _LFDFA_TABLE = static_bytes[Self._LFDFA_TABLE_S]()
    comptime _LF_SHENG_MASKS = static_bytes[Self._LF_SHENG_MASKS_S]()
    # `count()` over dense matches (counting.mojo). Nothing else reads it.
    comptime _count_plan = build_count_plan(
        Self._lfdfa,
        HAS_FAST_BYTE_SHUFFLE
        and not Self._can_be_empty
        and _lane_counts[Self.pattern, Self.flags](),
    )
    comptime _count_near = (
        COUNT_NEAR_BYTE if _one_first_byte(
            Self._first_byte_bitmap
        ) else COUNT_NEAR
    )
    comptime _COUNT_MASKS = static_bytes[Self._count_plan.masks]()
    # The same table for `match()`, which does not ask whether the searches have
    # one: it would compile the builder of the leftmost-first table.
    comptime _match_rdfa = build_reverse_dfa(Self.nfa, Self._match_dfa_precheck)
    comptime _RDFA_TN = edfa_table_len(Self._rdfa.num_states)
    comptime _RDFA_DT = edfa_id_dtype(Self._rdfa.num_states)
    comptime _RDFA_TABLE_S = table_bytes[Self._RDFA_DT](
        Self._rdfa.table, Self._RDFA_TN
    )
    comptime _RDFA_FLAGS = int_arr[DType.uint8, Self._rdfa.num_states](
        Self._rdfa.flags, 0
    )
    comptime _RDFA_TABLE = static_bytes[Self._RDFA_TABLE_S]()
    # Pivot-anchored prefilter shape (the `[class]+ P …` family), read off
    # the classic table; the leftmost-first scan starts at its candidate.
    comptime _lf_pivot = _pivot_prefilter(Self._edfa)
    # ...and its anchored attempts and scans begin at the byte before the
    # pivot (`_pivot_next_match`): one start state for every position, which
    # the pivot does not leave.
    comptime _lf_pivot_direct = _lane_lf_pivot_direct[
        Self.pattern, Self.flags
    ]()
    comptime _match_suffix = _match_suffix_for_fastfail(
        Self.nfa,
        Self._strategy.use_sandwich_match,
        Self._strategy.use_simd_literal,
    )
    # A start-of-match candidate scanner exists: the filter prefix or the
    # Teddy alternation-prefix. Search paths fetch candidates from
    # _scan_candidate and verify with the selected engine.
    comptime _use_scan_filter = _lane_use_scan_filter[
        Self.pattern, Self.flags
    ]()
    # The filter prefix is the pattern: what `_bt_candidate` finds is a
    # match, which the backtracker need not read again.
    comptime _scan_is_match = _lane_scan_is_match[Self.pattern, Self.flags]()
    # The filter prefix as kernel comptime parameters, for
    # _find_prefix_candidate's delegation to simd_find_literal_rare
    # (List-bearing values must not ride as comptime parameters).
    # Referenced only when fprefix_len >= 2.
    comptime _FPRE_LIT = list_arr[UInt8, Self._strategy.fprefix_len](
        Self._fpre.bytes, 0
    )
    comptime _FPRE_CL = list_arr[Bool, Self._strategy.fprefix_len](
        Self._fpre.caseless, False
    )
    # Reverse-suffix / reverse-inner required literal (Rust regex's
    # ReverseSuffix/ReverseInner, effects (a)+(b) — see _lf_next_match's
    # docstring). Only used when no candidate scanner exists: the filter
    # prefix and the Teddy alternation prefix are start-anchored, so
    # their candidate scan already bounds the work per position, and a
    # second memmem was not worth its extra pass in the shapes measured
    # (a 1-byte prefix CAN be less selective than the literal — running
    # both is the unmeasured alternative, not a soundness question). The
    # pivot prefilter may coexist — the literal test runs first, and the
    # pivot then scans a region the literal has vouched for. The `and`
    # chain elaborates the extraction only for LF-lane patterns without
    # a scanner.
    comptime _inner_lit = extract_inner_literal(Self.nfa, Self._cyclic)
    comptime _use_rev_literal = _lane_use_rev_literal[
        Self.pattern, Self.flags
    ]()
    # The inner literal as kernel comptime parameters; referenced only
    # where _use_rev_literal holds, so the invalid case (length 0) never
    # elaborates.
    comptime _IL_N = len(Self._inner_lit.bytes)
    comptime _IL_LIT = list_arr[UInt8, Self._IL_N](Self._inner_lit.bytes, 0)
    comptime _IL_CL = list_arr[Bool, Self._IL_N](
        Self._inner_lit.caseless, False
    )
    comptime _IL_PROBES = select_probe_offsets(
        Self._inner_lit.bytes, Self._inner_lit.caseless
    )
    # Reverse inner (effect (c)): with an UNBOUNDED gap before the literal,
    # walk left from each occurrence over the reverse DFA of the part of
    # the pattern before it (`prefix_nfa`); the leftmost start found is
    # where the scan begins — the leftmost match start whenever
    # `rev_inner_safe` rules out an earlier match spanning an earlier
    # occurrence. `\\w+\\s+Holmes` scans from the word before each
    # "Holmes" instead of from the top of a 600 KB text.
    comptime _rev_inner_ok = _lane_rev_inner_ok[Self.pattern, Self.flags]()
    comptime _prdfa = build_reverse_dfa(
        prefix_nfa(Self.nfa, Self._inner_lit.lit_state), Self._rev_inner_ok
    )
    comptime _use_rev_inner = _lane_use_rev_inner[Self.pattern, Self.flags]()
    comptime _PRDFA_TN = edfa_table_len(Self._prdfa.num_states)
    comptime _PRDFA_DT = edfa_id_dtype(Self._prdfa.num_states)
    comptime _PRDFA_TABLE_S = table_bytes[Self._PRDFA_DT](
        Self._prdfa.table, Self._PRDFA_TN
    )
    comptime _PRDFA_FLAGS = int_arr[DType.uint8, Self._prdfa.num_states](
        Self._prdfa.flags, 0
    )
    comptime _PRDFA_TABLE = static_bytes[Self._PRDFA_TABLE_S]()
    # --- Start plans ---
    # Two more sources of candidates, for the shapes that the scans above
    # serve badly: no literal in front, or one far less telling than what
    # follows. A plan stands IN FRONT of the lane the pattern has anyway
    # (`_plan_next_match`, `_bt_next`) and takes nothing from it: a call
    # with fewer than `_plan_min_rest` bytes to go, and every call after a
    # walk's credit is spent (`GapAt.credit`), runs that lane as if there
    # were no plan. Which one: `_start_plans`.
    comptime _plans = _start_plans[Self.pattern, Self.flags]()
    comptime _plan_ok = _lane_plan_ok[Self.pattern, Self.flags]()
    # The fingerprint (fingerprint.mojo): the byte sets of a few offsets of
    # the match, tested together. For patterns that no literal scan claims,
    # or only one for a literal that is found more often (`_plan_rival`):
    # the pivot byte, the required literal, a prefix of one byte.
    comptime _fp = build_fingerprint(
        Self.nfa,
        Self._use_word_start,
        _lane_fp_on[Self.pattern, Self.flags](),
    )
    comptime _fp_ok = _lane_fp_ok[Self.pattern, Self.flags]()
    comptime _use_fp = Self._plans.use_fp
    # The gap plan (gap.mojo): the start looked for from the rarest part
    # every match passes, back to where that part's prefix can begin. For
    # patterns that no scan for their beginning claims, unless the reverse
    # automaton of the required literal has the start, or the pivot byte is
    # as rare. (That byte by itself is an anchor as good for a pattern that
    # no attempt can be made at, whose scan the plan leaves for good.)
    comptime _gaps = build_gap_plans(
        Self.nfa, Self._cyclic, _lane_gap_on[Self.pattern, Self.flags]()
    )
    comptime _gap = Self._gaps.first
    # What the plan goes over to where attempts from that part's places keep
    # failing: every line of a log has the ` HTTP/` of
    # `"([A-Z]+) (\\S+) HTTP/[\\d.]+" 50([234]) `.
    comptime _gap_turns = Self._gaps.other.narrows() and Self._gaps.other.valid
    comptime _use_gap = Self._plans.use_gap
    # The start masks (bit_starts.mojo): the whole pattern asked at once,
    # parts without a fixed place included.
    comptime _bits = build_bit_plan(Self.nfa)
    comptime _use_bits = Self._plans.use_bits
    # What is ahead of its anchor is looked over with the fingerprint, too
    # weak for a plan of its own (`[A-Za-z]{10}\\s`), before an attempt.
    comptime _gap_fp = _lane_gap_fp[Self.pattern, Self.flags]()
    # See `_part_absent`.
    comptime _part = build_gap_plan(
        Self.nfa,
        Self._cyclic,
        _lane_part_on[Self.pattern, Self.flags](),
        Self._lf_pivot[1] if Self._lf_pivot_direct else -1,
        absent=True,
        # (Its scan has seen the prefix.)
        past=max(1, Self._strategy.fprefix_len),
    )
    comptime _asks_part = _lane_asks_part[Self.pattern, Self.flags]()
    comptime _use_plan = _lane_use_plan[Self.pattern, Self.flags]()
    comptime _plan_min_rest = Self._plans.min_rest
    comptime _plan_stops_often = _lane_plan_stops_often[
        Self.pattern, Self.flags
    ]()
    comptime _plan_scan_rest = Self._plans.scan_rest
    comptime _plan_hop_shift = _lane_plan_hop_shift[Self.pattern, Self.flags]()
    # `_plan_scan` stops where nothing is alive, to go on at the plan's next
    # candidate: always for a fingerprint, for a gap when there are bytes
    # that end the way back from its anchor.
    comptime _plan_late = Self._use_gap and Self._use_scan_filter
    """The plan stands behind the lane's scan for one byte and the attempts
    at the first few places it finds."""
    comptime _plan_stops = _lane_plan_stops[Self.pattern, Self.flags]()
    # Where the credit runs out the call goes on with the unanchored walk and
    # its vector skips, when the lane behind the plan scans for the first byte
    # only: `[A-Z][0-9][A-Z]` in a text of such bytes stops that scan at every
    # other one. (A pivot byte or a literal it does have the better scan for.)
    comptime _plan_walks_on = _lane_plan_walks_on[Self.pattern, Self.flags]()
    # Capture-free patterns with a fingerprint: attempts on the classic
    # table, one candidate after the other.
    comptime _fp_attempts = _lane_fp_attempts[Self.pattern, Self.flags]()
    comptime _fp_window = _lane_fp_window[Self.pattern, Self.flags]()
    # A walk has a `GapAt` to keep from one match to the next.
    comptime _tracks_gap = _lane_tracks_gap[Self.pattern, Self.flags]()
    # Every match ends at `$`: looked for from there (end_anchor.mojo),
    # over the reverse automaton, before any other scan. Not for a pattern
    # that a literal scan serves, a literal at a known offset included: most
    # texts do not have the literal, and that scan says so sooner than a walk
    # back from the end.
    comptime _end = build_end_plan(
        Self.nfa, _lane_end_on[Self.pattern, Self.flags]()
    )
    comptime _erdfa = build_reverse_dfa(
        Self.nfa, _lane_build_erdfa[Self.pattern, Self.flags]()
    )
    comptime _use_end = _lane_use_end[Self.pattern, Self.flags]()
    comptime _end_min_rest = _lane_end_min_rest[Self.pattern, Self.flags]()
    comptime _ERDFA_TN = edfa_table_len(Self._erdfa.num_states)
    comptime _ERDFA_DT = edfa_id_dtype(Self._erdfa.num_states)
    comptime _ERDFA_TABLE_S = table_bytes[Self._ERDFA_DT](
        Self._erdfa.table, Self._ERDFA_TN
    )
    comptime _ERDFA_FLAGS = int_arr[DType.uint8, Self._erdfa.num_states](
        Self._erdfa.flags, 0
    )
    comptime _ERDFA_TABLE = static_bytes[Self._ERDFA_TABLE_S]()
    comptime _bt_by_literal = _lane_bt_by_literal[Self.pattern, Self.flags]()
    # Backtracker lane: a required literal at a SMALL bounded offset window
    # [min, max] (a single rare byte counts: `[a-q][^u-z]{13}x`) makes the
    # candidate starts `max(pos, L - max)` for each occurrence L — the
    # first occurrence at or after `pos + min` rules out every earlier
    # start — instead of every position whose byte can begin a match.
    # Only elaborated where the backtracker's search loops are.
    comptime _bt_lit = extract_inner_literal[min_len=1](Self.nfa, Self._cyclic)
    # A leading `\b` whose first bytes are all word bytes: every match
    # starts where a word does, so the candidates are word starts rather
    # than every first-byte position (`\b\w{12,}\b` in prose: one
    # attempt per word, not per letter).
    comptime _use_word_start = _lane_use_word_start[Self.pattern, Self.flags]()
    comptime _use_bt_window = _lane_use_bt_window[Self.pattern, Self.flags]()
    # `(.)\\1`: a match starts where so many bytes in a row are equal.
    comptime _leading_repeat = leading_repeat(
        Self.nfa
    ) if Self._has_backref else 0
    # The backtracker's search loops go from line start to line start
    # (`_bt_next_bol`) instead of trying every candidate `_bt_candidate`
    # names. Not under CRLF with a literal prefix to scan for: there the
    # verbs take the literal's occurrences, as they do without an anchor.
    comptime _bt_by_line = _lane_bt_by_line[Self.pattern, Self.flags]()
    comptime _BTL_N = len(Self._bt_lit.bytes)
    comptime _BTL_LIT = list_arr[UInt8, Self._BTL_N](Self._bt_lit.bytes, 0)
    comptime _BTL_CL = list_arr[Bool, Self._BTL_N](Self._bt_lit.caseless, False)
    comptime _BTL_PROBES = select_probe_offsets(
        Self._bt_lit.bytes, Self._bt_lit.caseless
    )
    # Field, not a per-method call: the check runs a cycle-flags pass over
    # the NFA, and comptime memoization covers field declarations only.
    # Consulted by `match_prefix` (`_dfa_prefix_end`) and by the
    # leftmost-first lane's anchored-first attempt (below).
    comptime _lf_end_is_dfa_end = _dfa_end_is_leftmost_first(
        Self.nfa, Self._cyclic
    )
    # Leftmost-first lane, anchored-first attempt on the classic table
    # (see _lf_next_match): sound exactly when the classic table's
    # leftmost-longest end IS the leftmost-first end.
    comptime _lf_anchored_classic = _lane_lf_anchored_classic[
        Self.pattern, Self.flags
    ]()
    # ...and on the backtracker for lazy patterns whose every loop is a
    # simple (iterative, SIMD-skipping) loop — `<.*?>`, `"[^"]*?"`: the
    # attempt is a literal check plus one class scan, cheaper than the
    # scan + reverse walk it replaces on a success. On the capture lane
    # the attempt is made for EVERY shape, and takes precedence over the
    # classic-table attempt: a success carries the slots, so it replaces
    # the scan, the reverse walk AND the span confirm — one backtracker
    # pass, exactly the old lane's cost on a true candidate (measured:
    # without it the three passes cost 1.2-1.7x on the short-input
    # findall rows, `<(\w+)[^>]*>` over 110 bytes). A failure is bounded
    # as before: `-1` by the scan's walk over the same bytes, `-2` by
    # LF_SBT_ATTEMPT_BUDGET once per walk (the `speculate` latch).
    # A cyclic SPLIT the backtracker runs by general recursion (a loop
    # whose body is not one ANY/CHAR/CHARSET state): its depth then
    # tracks the input, and so does its cost. Field, not a call: the
    # check walks the NFA, and two fields read it.
    comptime _sbt_general_loop = Self._sbt_plan.general_loop
    # match() on a capture pattern whose backtracker recurses per input
    # byte (a general loop: `([a-z]+[0-9]+)+x`): a miss costs the
    # backtracker its whole exploration, which even memoized is many
    # steps per byte, while the classic table decides membership in one
    # pass. So long inputs are asked there first (Rust regex's meta engine
    # does the same: a DFA finds the match before any capture engine
    # runs). Simple-loop capture shapes stay as they are — their walk is
    # already about one step per byte — and the `_group_count > 0 and`
    # guard keeps the table unelaborated for everything else.
    comptime _match_dfa_precheck = _lane_match_dfa_precheck[
        Self.pattern, Self.flags
    ]()
    # A pattern of a table lane, small enough and with one way to go at
    # every byte, or one short repetition open (then the walk is given a
    # budget and the table has the last word): on a short text the
    # backtracker's code for it beats a table walk, whose every step waits
    # for the last one's load. Without captures general loops stay on the
    # table: their arms are taken in the text's order, which a branch
    # predictor cannot learn, and a missed branch costs more than the DFA's
    # step.
    comptime _short_walk = _lane_short_walk[Self.pattern, Self.flags]()
    comptime _lf_anchored_sbt = _lane_lf_anchored_sbt[
        Self.pattern, Self.flags
    ]()
    # The classic-table patterns that ask the backtracker first
    # (`_lf_try_sbt`). It decides a token in one or two cycles per byte
    # where a table step is five: each load waits for the one before.
    comptime _lf_sbt_first = _lane_lf_sbt_first[Self.pattern, Self.flags]()
    # Do the attempts that share a walk's memo read or write it?
    comptime _lf_loops = _lane_lf_loops[Self.pattern, Self.flags]()
    # What the verbs ask for before anything else (`_ask`), and whether the
    # attempt at the first position of a short text goes before that.
    comptime _ask_kind = _lane_ask[Self.pattern, Self.flags]()
    comptime _near_ahead = _lane_near_ahead[Self.pattern, Self.flags]()
    # The literal around the required byte.
    comptime _must = _required_literal(
        Self.nfa, Self._inner_lit, Self._strategy.required_byte
    )
    # The most bytes a match has in front of it, or -1.
    comptime _must_back = _lane_must_back[Self.pattern, Self.flags]()
    comptime _MUST_N = len(Self._must.bytes)
    comptime _MUST_LIT = list_arr[UInt8, Self._MUST_N](Self._must.bytes, 0)
    comptime _MUST_CL = list_arr[Bool, Self._MUST_N](Self._must.caseless, False)
    comptime _near_eager = _lane_near_eager[Self.pattern, Self.flags]()
    comptime _short_asks = _lane_short_asks[Self.pattern, Self.flags]()
    # Is the required byte asked for behind a literal prefix? Not where an
    # attempt at a match of bounded length costs less, unless it is much rarer.
    comptime _ask_behind = _lane_ask_behind[Self.pattern, Self.flags]()
    # The rows of this pattern's `SbtLoopMemo`: none, no walk is given one.
    comptime _loop_rows = _lane_loop_rows[Self.pattern, Self.flags]()
    comptime _Loops = SbtLoopMemo[Self._loop_rows]
    comptime _match_rows = _lane_match_rows[Self.pattern, Self.flags]()
    # A walk may read any number of bytes behind the end of its match: what
    # the list verbs do about that is in ahead.mojo. Nothing else reads it.
    comptime _ahead = _lane_ahead[Self.pattern, Self.flags]()
    comptime _Ahead = Ahead[ahead_cell(Self._lfdfa.num_states)]
    comptime _Pike = _SpanPike[
        Self._num_slots, Self._span_lane, Self._loop_rows, Self._use_lazy_lf
    ]
    # Does the backtracker lane's walk look at its `SbtLoopMemo` (see
    # `_bt`)? False, and nothing elaborated, on the other lanes.
    comptime _bt_loops = _lane_bt_loops[Self.pattern, Self.flags]()
    # `^` holds at the input's start only: the list verbs have one match at
    # most, and are a search.
    comptime _one_match = (
        Self.nfa.start_anchor == AnchorKind.bol and not Self._refuses
    )
    # A search is one attempt at the input's start and nothing around it.
    comptime _bol_walk = _lane_bol_walk[Self.pattern, Self.flags]()
    # The verbs try the candidates close to where they start in place,
    # before the lane is entered (`_near_match`).
    comptime _near_ok = _lane_near_ok[Self.pattern, Self.flags]()
    comptime _by_window = _lane_by_window[Self.pattern, Self.flags]()
    comptime _window_must = _lane_window_must[Self.pattern, Self.flags]()
    comptime _window_run = _lane_window_run[Self.pattern, Self.flags]()
    comptime _window_head = _lane_window_head[Self.pattern, Self.flags]()
    # `_near_match` takes its candidates from the literal every match starts
    # with, however far that is: it is what the lane would do.
    comptime _near_scan = _lane_near_scan[Self.pattern, Self.flags]()
    # The list verbs do it too, unless the lane is as good at it. Where a
    # match has captures its first attempt is the same one, and behind a
    # literal prefix or at a line start it knows the candidates as well: a
    # second copy of the attempt only takes the first out of line. Without
    # captures its attempts are table walks, which lose to the backtracker's
    # code over the lines of a `(?m)^` pattern only.
    comptime _near_list = _lane_near_list[Self.pattern, Self.flags]()
    # The list verbs make one attempt right behind each match in their own
    # code (`_near_token`).
    comptime _near_tokens = _lane_near_token[Self.pattern, Self.flags]()
    comptime _TOK = _lane_tok_plan[Self.pattern, Self.flags]()
    # The token lane takes the place of both. But `(?m)^` without captures goes
    # from line to line where the tokens leave off: its search lane would step
    # the table over all of a long line.
    comptime _near_walks = Self._near_list and not (
        Self._TOK.ok and Self._use_dfa_span
    )
    comptime _near_behind = Self._near_tokens and not Self._TOK.ok
    # Its search lane looks for the first match all the same.
    comptime _tok_second = (
        Self._strategy.fprefix_len > 1
        or Self._strategy.use_teddy_prefix
        or (Self._ask_kind == _Ask.pivot and Self._strategy.required_byte < 0)
        # (`,\s*`.)
        or Self._tok_scans
    )
    comptime _tok_patient = _lane_tok_patient[Self.pattern, Self.flags]()
    # How many attempts of it may fail in a row (0: any number).
    comptime _tok_allowed = 0 if Self._tok_patient else (
        TOK_FAILS_SCAN if Self._tok_second
        or Self._use_plan
        or Self._TOK.then >= 0 else TOK_FAILS
    )
    comptime _tok_scans = _lane_tok_scans[Self.pattern, Self.flags]()
    comptime _EMPTY_RUN = _lane_empty_run[Self.pattern, Self.flags]()
    # The run a failed attempt rules out (see `_bt_fail_next`). UTF-8
    # mode: only for an ASCII class, whose run ends between characters.
    comptime _lead_class = _lead_loop_class(Self.nfa)
    comptime _lead_loop = Self._lead_class if (
        not Self._is_unicode
        or Self._lead_class[1].slice[16, offset=16]().reduce_or() == 0
    ) else (False, SIMD[DType.uint8, BITMAP_WIDTH](0), False)
    comptime _steps_to_split = _steps_to_split(Self.nfa)
    comptime _attempts_linear = _lane_attempts_linear[
        Self.pattern, Self.flags
    ]()
    # A `(?m)^` pattern whose attempts cost linear time, one per line: no
    # two of them read the same bytes, so they need no allowance. Not with
    # an alternation or a general loop: over short lines the arms cost more
    # than the scan (`^(?:(\w+)|(\S+)|(\w+ \w)) \d$`, 6-byte lines: 1.9x).
    comptime _line_attempts = _lane_line_attempts[Self.pattern, Self.flags]()
    # The reverse-inner prefilter's start goes to that attempt directly
    # (capture lane; see `_lf_next_match`).
    comptime _ri_attempt = _lane_ri_attempt[Self.pattern, Self.flags]()
    # What is_match() can leave out of a match; read by that verb alone.
    comptime _im_plan = _exists_plan(Self.nfa, Self._cyclic)
    # Backtracker (state, pos) memoization is only sound when a subtree's
    # outcome is a function of (state, pos) — see sbt_memo_ok.
    comptime _sbt_memo_ok = sbt_memo_ok(Self.nfa)
    # A pattern with captures or without a table whose walk to a known end has
    # one way to go at every byte and calls itself nowhere: `match()` and the
    # span confirm of the capture lane (`_span_fill_slots`) are that walk,
    # with no budget, no stack guard and no engine behind it.
    comptime _never_raises = _lane_never_raises[Self.pattern, Self.flags]()
    comptime _one_walk = _lane_one_walk[Self.pattern, Self.flags]()

    var _dfa_nfa: NFA if (Self._use_lazy_dfa or Self._wide) else NoneType
    var _dfa: LazyLF if Self._use_lazy_dfa else NoneType
    var _llf: LazyLF if Self._has_lazy_lf else NoneType
    # The same for `_bt_far`.
    var _far_lf: FarLF if Self._has_far else NoneType
    var _lazy_slots: LazySlots if Self._use_lazy_slots else NoneType
    var _simd_lit: TypeForPrefixLength[
        Self._strategy.prefix_len
    ] if Self._strategy.use_simd_literal else NoneType
    # This thread's stack range, asked once here so the backtracker's
    # stack guard does not pay three libc calls per `_sbt_run` (measured
    # 1.388x on `static_nested_quantifier`). `sbt_stack_floor` re-asks
    # whenever the current stack pointer is outside this range, which is
    # what keeps a `Regex` built on one thread and used on another
    # correct. Zeroed — and never queried — for patterns whose walk
    # cannot recurse without bound.
    var _stack_lo: Int
    var _stack_hi: Int

    def __init__(out self):
        comptime if Self._has_far:
            self._far_lf = FarLF()
        else:
            self._far_lf = None
        comptime if Self._sbt_plan.needs_guard:
            var bounds = sbt_stack_bounds()
            self._stack_lo = bounds.low
            self._stack_hi = bounds.high
        else:
            self._stack_lo = 0
            self._stack_hi = 0
        # These fields keep their `rebind` casts: Mojo 1.3 refines a
        # conditional type inside `comptime if <cond>` only when the
        # type's condition is a single conjunct of it, and `_use_lazy_dfa`
        # / `_use_lazy_lf` are themselves short-circuit conjunctions,
        # which are never refined as a whole (not after a `comptime
        # assert` either). `_simd_lit` and the `_SpanPike` fields do
        # refine and are read plainly.
        comptime if Self._use_lazy_dfa:
            var nfa = runtime_nfa[Self._pat]()
            self._dfa_nfa = rebind_var[type_of(self._dfa_nfa)](nfa^)
            var dfa = LazyLF(whole=True)
            self._dfa = rebind_var[type_of(self._dfa)](dfa^)
        else:
            comptime if Self._wide:
                var nfa = runtime_nfa[Self._pat]()
                self._dfa_nfa = rebind_var[type_of(self._dfa_nfa)](nfa^)
            else:
                self._dfa_nfa = rebind_var[type_of(self._dfa_nfa)](None)
            self._dfa = rebind_var[type_of(self._dfa)](None)
        comptime if Self._has_lazy_lf:
            var llf = LazyLF()
            self._llf = rebind_var[type_of(self._llf)](llf^)
        else:
            self._llf = rebind_var[type_of(self._llf)](None)
        comptime if Self._use_lazy_slots:
            self._lazy_slots = LazySlots()
        else:
            self._lazy_slots = None
        comptime if Self._strategy.use_simd_literal:
            comptime vec = Pointer(Self._prefix.unsafe_ptr()).unsafe_load[
                width=Self._strategy.prefix_len
            ]()
            self._simd_lit = vec
        else:
            self._simd_lit = None

    @always_inline
    def _lf_store(mut self) -> Pointer[FarLFStore, MutAnyOrigin]:
        """What `_bt_far` built."""
        comptime if Self._has_far:
            return self._far_lf.store()
        else:
            comptime assert False, "a pattern without `_bt_far`"

    @always_inline
    def _rt_nfa(mut self) -> ref[MutAnyOrigin] NFA:
        """The NFA of the lazy leftmost-first automaton."""
        comptime if Self._use_lazy_lf:
            return Pointer(to=rebind[NFA](self._dfa_nfa)).unsafe_origin_cast[
                MutAnyOrigin
            ]()[]
        else:
            return self._lf_store()[].nfa

    @always_inline
    def _rt_llf(mut self) -> ref[MutAnyOrigin] LazyLF:
        comptime if Self._use_lazy_lf:
            return Pointer(to=rebind[LazyLF](self._llf)).unsafe_origin_cast[
                MutAnyOrigin
            ]()[]
        else:
            return self._lf_store()[].llf

    # --- match() on a table, or on the lazy automaton ---------------------
    # Only the lazy one can raise (EngineGaveUp -> Pike VM fallback); the
    # eager tables are complete by construction.

    @always_inline
    def _dfa_full_match[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], start: Int
    ) raises EngineGaveUp -> Bool:
        comptime if Self._strategy.use_teddy:
            return teddy_full_match[alt=Self._lit_alt_rt](input)
        elif Self._strategy.use_sheng:
            return sheng_full_match[
                d=Self._edfa,
                cap=Self._SHENG_CAP,
                masks=Self._SHENG_MASKS,
                flags=Self._EDFA_FLAGS,
            ](input)
        elif Self._strategy.use_eager_dfa:
            return edfa_full_match[
                d=Self._edfa,
                table=Self._EDFA_TABLE,
                flags=Self._EDFA_FLAGS,
            ](input)
        else:
            ref dfa_nfa = rebind[NFA](self._dfa_nfa)
            ref dfa = rebind[LazyLF](self._dfa)
            return dfa.whole_match(dfa_nfa, input, start)

    # --- Leftmost-first lane: unanchored forward scan + reverse start ----

    @always_inline
    def _lf_find_end[
        origin: Origin, //, earliest: Bool = False, plain: Bool = False
    ](self, input: Span[Byte, origin], pos: Int, mut accel: Bool) -> Int:
        """Leftmost-first match END at or after `pos`, or -1. `accel` is
        the walk's acceleration verdict (see `_LFWalk.accel`). `earliest`:
        the end of whichever match the walk meets first, for a caller that
        asks whether there is one (`_edfa_walk_from`).

        With a candidate scanner, the walk stops each time it falls back to
        a bare restart state (one per start context) with nothing live and
        resumes from the scanner's next candidate: the scan then touches
        only the neighbourhoods of candidates, as Rust regex's lazy DFA
        does when it re-enters its start state (a `(?iu)` Cyrillic literal
        otherwise walks every byte of the text — its start state exits on
        the D0/D1 lead bytes, too dense to accelerate). `plain`: it does
        not."""
        comptime if Self._lf_restart_stops[0] >= 0 and not plain:
            var s = pos
            var n = len(input)
            while True:
                var r: Int
                comptime if Self._use_lf_sheng:
                    r = edfa_match_at_adaptive[
                        d=Self._lfdfa,
                        table=Self._LF_SHENG_MASKS,
                        flags=Self._LFDFA_FLAGS,
                        cap=Self._LF_SHENG_CAP,
                        stops=Self._lf_restart_stops,
                        earliest=earliest,
                    ](input, s, accel)
                else:
                    r = edfa_match_at_adaptive[
                        d=Self._lfdfa,
                        table=Self._LFDFA_TABLE,
                        flags=Self._LFDFA_FLAGS,
                        stops=Self._lf_restart_stops,
                        earliest=earliest,
                    ](input, s, accel)
                if r >= -1:
                    return r
                var c: Int
                comptime if Self._use_scan_filter:
                    c = self._scan_candidate(input, n, -2 - r)
                else:
                    c = self._next_candidate_pos(input, n, -2 - r)
                    if c >= n:
                        return -1
                if c < 0:
                    return -1
                s = c
        elif Self._use_lf_sheng:
            return edfa_match_at_adaptive[
                d=Self._lfdfa,
                table=Self._LF_SHENG_MASKS,
                flags=Self._LFDFA_FLAGS,
                cap=Self._LF_SHENG_CAP,
                earliest=earliest,
            ](input, pos, accel)
        else:
            return edfa_match_at_adaptive[
                d=Self._lfdfa,
                table=Self._LFDFA_TABLE,
                flags=Self._LFDFA_FLAGS,
                earliest=earliest,
            ](input, pos, accel)

    @always_inline
    def _edfa_match_at[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Int:
        """Anchored attempt at `start` on the classic comptime table:
        the leftmost-longest end, or -1. Only meaningful when
        use_eager_dfa."""
        comptime if Self._strategy.use_sheng:
            return sheng_match_at[
                d=Self._edfa,
                cap=Self._SHENG_CAP,
                masks=Self._SHENG_MASKS,
                flags=Self._EDFA_FLAGS,
            ](input, start)
        else:
            return edfa_match_at[
                d=Self._edfa,
                table=Self._EDFA_TABLE,
                flags=Self._EDFA_FLAGS,
            ](input, start)

    @always_inline
    def _bt[
        origin: Origin,
        rows: Int,
        //,
        state_idx: Int = Self._start,
        anchored_end: Bool = False,
        limited: Bool = False,
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut memo: SbtMemo,
        mut loops: SbtLoopMemo[rows],
        end_at: Int = -1,
        steps_addr: Int = 0,
    ) raises EngineGaveUp -> Int:
        """`_sbt_run` on this pattern with this Regex's cached stack range,
        or `_bt_limited` on the step counter at `steps_addr` when
        `limited`. `memo` and `loops` belong to one walk over one input."""
        comptime if limited:
            return self._bt_limited[
                state_idx=state_idx, anchored_end=anchored_end
            ](input, pos, slots, memo, steps_addr)
        elif Self._wide:
            return self._bt_wide(
                input, state_idx, pos, slots, memo, loops, anchored_end, end_at
            )
        else:
            var loops_addr = 0
            comptime info = _SbtSt[Self._pat, state_idx].info
            # (The walk writes to every row that its loops have: a memo with
            # fewer is not handed to it.)
            comptime if rows >= info.loop_rows and (
                (rows > 0 and (info.loops_again > 0 or not anchored_end))
                or (Self._sbt_general_loop and not anchored_end)
            ):
                loops_addr = loops.addr()
            var end = _sbt_run[
                pattern=Self._pat,
                state_idx=state_idx,
                num_slots=Self._num_slots,
                anchored_end=anchored_end,
            ](
                input,
                pos,
                slots,
                memo,
                end_at,
                self._stack_lo,
                self._stack_hi,
                loops_addr,
            )
            loops.alive()
            return end

    @no_inline
    def _bt_wide[
        origin: Origin, rows: Int, //
    ](
        self,
        input: Span[Byte, origin],
        state_idx: Int,
        pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut memo: SbtMemo,
        mut loops: SbtLoopMemo[rows],
        anchored_end: Bool,
        end_at: Int,
    ) raises EngineGaveUp -> Int:
        """`_sbt_run` for a `_wide` pattern, on the heap walk: SBT_BUDGET
        steps, then the walk's failure memo, which the later attempts share
        (`SbtFallback.heap_memo`'s scheme), or the Pike VM where the memo
        would be too big. Failed attempts add up their steps, as there: past
        SBT_WALK_STEPS per byte the search goes on with the memo."""
        ref nfa = rebind[NFA](self._dfa_nfa)
        comptime if sbt_fallback(Self.nfa) == SbtFallback.heap:
            return heapbt_match[num_slots=Self._num_slots, reads=True](
                nfa,
                input,
                state_idx,
                pos,
                slots,
                anchored_end,
                end_at,
                Int(Pointer(to=memo)),
            )
        ref spent = loops.cells[0]
        var words = hbt_memo_words(len(nfa.states), len(input))
        if len(memo) == 0:
            var steps = SBT_BUDGET
            var end = heapbt_match_limited[num_slots=Self._num_slots](
                nfa, input, state_idx, pos, slots, steps, anchored_end, end_at
            )
            if end != HBT_GAVE_UP:
                if end < 0 and end_at < 0:
                    spent += SBT_BUDGET - steps
                    if (
                        spent > SBT_BUDGET + SBT_WALK_STEPS * pos
                        and not Self._has_backref
                    ):
                        if words == 0:
                            raise EngineGaveUp.sbt_budget
                        memo.fill(words)
                return end
            slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
        if words == 0:
            comptime if Self._has_backref:
                return heapbt_match[num_slots=Self._num_slots](
                    nfa, input, state_idx, pos, slots, anchored_end, end_at
                )
            else:
                raise EngineGaveUp.sbt_budget
        if len(memo) != words:
            memo.fill(words)
        return heapbt_match[num_slots=Self._num_slots](
            nfa,
            input,
            state_idx,
            pos,
            slots,
            anchored_end,
            end_at,
            memo.addr,
        )

    @always_inline
    def _bt_at[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut memo: SbtMemo,
        mut loops: Self._Loops,
        steps_addr: Int = 0,
    ) raises EngineGaveUp -> Int:
        """`_bt` at a position that `_bt_candidate` found. A `try_` verb
        still walks, and counts."""
        comptime if Self._scan_is_match and not limited:
            return pos + Self._strategy.fprefix_len
        else:
            return self._bt[limited=limited](
                input, pos, slots, memo, loops, steps_addr=steps_addr
            )

    def _bt_limited[
        origin: Origin,
        //,
        state_idx: Int,
        anchored_end: Bool,
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut memo: SbtMemo,
        steps_addr: Int,
    ) raises EngineGaveUp -> Int:
        """One attempt of a `try_` verb, for a pattern that does not fall
        back to the Pike VM (`_has_backref`). The counter at `steps_addr`
        holds what the whole call may still spend; the attempt takes its
        steps from it, and raises `EngineGaveUp.step_limit` with the
        counter at -1 once it is spent. Otherwise the answer is
        `_sbt_run`'s: these are the walks it makes, over the same
        instantiations, with a smaller budget.

        A walk that ends with a negative budget ran out of steps or of
        stack; telling the two apart inside the walk measured 1.7x. So the
        heap-stack walk, which has no stack to run out of, redoes the
        attempt with the steps the attempt began with, and its count is the
        one that stands. What the abandoned walk did is not charged, and
        does not have to be: the heap walk repeats it, so a call does at
        most about twice `max_steps`.

        With a failure memo (`SbtFallback.heap_memo`) the heap walk need
        not repeat it. There the first abandoned walk of the call stays
        uncharged (once, at most SBT_BUDGET and `max_steps`), and the short
        ones after it are charged."""
        comptime assert Self._has_backref
        comptime memoized = sbt_fallback(Self.nfa) == SbtFallback.heap_memo
        var steps = Pointer[Int, MutAnyOrigin](unsafe_from_address=steps_addr)
        var allowance = steps[]
        comptime if memoized:
            allowance = min(
                allowance,
                SBT_BUDGET if len(memo) == 0 else SBT_HEAP_RETRY_BUDGET,
            )
        var end = -1
        comptime if Self._wide:
            # The heap walk is this pattern's walk.
            allowance = 0
        else:
            var budget = allowance
            end = _sbt_try_match[
                pattern=Self._pat,
                state_idx=state_idx,
                num_slots=Self._num_slots,
                anchored_end=anchored_end,
                memo_on=False,
            ](
                input,
                pos,
                slots,
                budget,
                memo_addr=0,
                stack_floor=sbt_stack_floor[Self._sbt_plan.needs_guard](
                    self._stack_lo, self._stack_hi
                ),
                end_at=-1,
            )
            if budget >= 0:
                steps[] -= allowance - budget
                return end
        var left = steps[]
        var words = 0
        comptime if memoized:
            comptime NST = len(Self.nfa.states)
            words = hbt_memo_words(NST, len(input))
            if len(memo) == 0:
                # One word stands for "too big for a memo", as in _sbt_run.
                memo.fill(words)
            else:
                left -= allowance
        # The attempt itself, so that a pattern without a SPLIT counts too.
        left -= 1
        if left >= 0:
            # (As `_sbt_stack_continue`.)
            slots = Array[Int, Self._num_slots](fill=-1)
            var rt = runtime_nfa[Self._pat]()
            end = heapbt_match_limited[
                num_slots=Self._num_slots, every_state=True
            ](
                rt,
                input,
                state_idx,
                pos,
                slots,
                left,
                anchored_end,
                -1,
                memo.addr if words > 0 else 0,
            )
        if left < 0:
            steps[] = -1
            raise EngineGaveUp.step_limit
        steps[] = left
        return end

    @always_inline
    def _sbt_match_at[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Int:
        """`_sbt_match_at` discarding the capture slots, with a fresh
        LF_SBT_ATTEMPT_BUDGET."""
        var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
        var budget = LF_SBT_ATTEMPT_BUDGET
        var loops = Self._Loops()
        return self._sbt_match_at(input, start, slots, budget, loops)

    @always_inline
    def _sbt_match_at[
        origin: Origin, //, memo: Bool = True
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
        mut slots: Array[Int, Self._num_slots],
        mut budget: Int,
        mut loops: Self._Loops,
    ) -> Int:
        """Speculative anchored attempt at `start` on the specialized
        backtracker: the leftmost-first end, -1 when nothing matches
        there, or -2 when LF_SBT_ATTEMPT_BUDGET steps were spent before
        that was decided. On success `slots` holds the capture slots of
        that match — the backtracker's first success from `start`, which
        is Python's assignment (the DFA-bounded capture lane uses them
        directly, skipping its span confirm).

        Not `_sbt_run`: that one spends the full SBT_BUDGET (200k steps)
        and then gambles on a memoized retry before conceding, which is
        right when the backtracker is the engine of record and wrong
        here, where the unanchored scan decides the same question in
        linear time and the attempt is only worth its first few hundred
        steps (measured: `(?:.*?x){20}` over lines of 39 `x`s burned
        ~197 us per match under the full budget, 440x the lane).

        `budget` is the attempt's step allowance on entry and what is
        left of it on return (negative after a -2). `loops` belongs to
        one walk over one input.
        """
        var loops_addr = 0
        comptime if memo and Self._loop_rows > 0:
            loops_addr = loops.addr()
        var end = _sbt_try_match[
            pattern=Self._pat,
            state_idx=Self._start,
            num_slots=Self._num_slots,
            anchored_end=False,
            memo_on=False,
        ](
            input,
            start,
            slots,
            budget,
            memo_addr=loops_addr,
            stack_floor=sbt_stack_floor[Self._sbt_plan.needs_guard](
                self._stack_lo, self._stack_hi
            ),
            end_at=-1,
        )
        loops.alive()
        if budget < 0:
            return -2
        return end

    @always_inline
    def _near_match[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        mut pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut loops: Self._Loops,
        mut speculate: Bool,
        mut at: Int,
    ) -> Tuple[Int, Int]:
        """The leftmost-first match at one of the first candidates from
        `pos` on, as (start, end) with its `slots`, or (-1, -1) with `pos`
        at the first position not ruled out; past the input when there is
        no match at all. An attempt that spends its budget clears
        `speculate`: the lane is not to make another one.

        These are `_lf_next_match`'s attempts, made in the verb's own code.
        On a short input, or where a match begins at or right behind `pos`,
        what the lane sets up before its first attempt is most of the call:
        a literal scan, a reverse walk to the match's start, a dozen
        arguments. So the candidates are found a byte at a time. The lane is
        still what an input needs that has many of them and no match: the
        failed attempts share NEAR_WORK steps, and those that went past the
        pattern's first loop are made only as long as they are linear
        together (`_attempts_linear`; one otherwise).

        `at` is where the thing is that every match contains (`_ask`), or -1.
        The attempts stop behind NEAR_BYTES: `_NearGate` is to hear that
        nothing is near. A single search has a frame of its own
        (`_first_match`)."""
        var n = len(input)
        comptime if Self._strategy.start_anchor == AnchorKind.bol:
            if pos > 0:
                pos = n + 1
                return (-1, -1)
        comptime if Self._use_end:
            if n - pos >= Self._end_min_rest:
                return (-1, -1)
        var work = NEAR_WORK_SCAN if Self._near_scan else NEAR_WORK
        comptime FB = Self._first_byte_bitmap
        comptime FB1 = _sbt_single_byte(FB)
        comptime BY_LINE = (
            Self._strategy.start_anchor == AnchorKind.bol_multiline
        )
        comptime SCAN = Self._near_scan
        comptime HURRY = (
            Self._strategy.first_byte_useful
            and bits_prob(bitcast[DType.uint64, 4](Self._first_byte_bitmap))
            < NEAR_COMMON
            and not (SCAN or BY_LINE or Self._can_be_empty)
            and Self._strategy.start_anchor == AnchorKind.none
        )
        var p = pos
        # The last position with room for a match, which with a prefix takes
        # a byte whatever `_lengths` knows.
        comptime LOW = max(Self._lengths[0], 1) if SCAN else Self._lengths[0]
        var last = n - LOW
        var stop = p + NEAR_BYTES
        comptime if BY_LINE:
            # From line start to line start, however far the next one is:
            # what is skipped is never looked at again. NEAR_LINES of them,
            # for the lane may have a start plan, which goes from anchor to
            # anchor.
            stop = n + 1
            if p > 0 and p <= n and input.unsafe_get(p - 1) != CHAR_NEWLINE:
                p = _line_start_after[crlf=False](input, p)
                if p < 0:
                    pos = n + 1
                    return (-1, -1)
        var lines = NEAR_LINES
        var by_literal = True
        while True:
            if p > last:
                p = n + 1
                break
            comptime if SCAN:
                if not _sbt_first_byte_test[FB, FB1](input.unsafe_get(p)):
                    p = self._find_prefix_candidate(input, n, p)
                    if p < 0 or p > last:
                        p = n + 1
                        break
            var hit = True
            comptime if not SCAN:
                if p >= stop:
                    break
                comptime if not Self._can_be_empty:
                    # (LOW is 0 for a pattern without a match, too.)
                    hit = (LOW > 0 or p < n) and _sbt_first_byte_test[FB, FB1](
                        input.unsafe_get(p)
                    )
                    comptime if Self._use_word_start:
                        comptime wm = class_masks(WORD_BITS)
                        hit = hit and not (
                            p > 0
                            and _class_contains[wm[0], wm[1], wm[2]](
                                input.unsafe_get(p - 1)
                            )
                        )
            if hit:
                var budget = LF_SBT_ATTEMPT_BUDGET
                var end = self._sbt_match_at(input, p, slots, budget, loops)
                if end >= 0:
                    return (p, end)
                if end == -2:
                    speculate = False
                    break
                comptime if not Self._line_attempts:
                    var steps = LF_SBT_ATTEMPT_BUDGET - budget
                    comptime if (
                        not Self._attempts_linear and Self._lengths[1] < 0
                    ):
                        # Steps say nothing of the bytes a loop went over (a
                        # pattern without one is charged for all of them).
                        if steps > Self._steps_to_split:
                            work -= NEAR_CHARGE_RESCAN
                    work -= steps + NEAR_CHARGE
            comptime if Self._strategy.start_anchor == AnchorKind.bol:
                p = n + 1
                break
            else:
                comptime if BY_LINE:
                    comptime if Self._strategy.fprefix_len > 0:
                        # On to a line that has the literal, until one has it
                        # further on (`[` in a log).
                        if by_literal:
                            p = self._find_prefix_candidate(input, n, p + 1)
                            if p < 0 or p > last:
                                p = n + 1
                                break
                            by_literal = input.unsafe_get(p - 1) == CHAR_NEWLINE
                        if not by_literal:
                            p = _line_start_after[crlf=False](input, p)
                    else:
                        p = _line_start_after[crlf=False](input, p)
                    if p < 0:
                        p = n + 1
                        break
                    comptime if not Self._line_attempts:
                        work -= 1
                    lines -= 1
                    if lines == 0:
                        break
                else:
                    comptime if Self._lead_loop[0] and SCAN:
                        p = self._lf_retry_candidate(input, p)
                        if p < 0:
                            p = n + 1
                            break
                        if work < 0:
                            break
                        continue
                    comptime if Self._lead_loop[0] and not SCAN:
                        # The rest of the run fails too, if the attempt
                        # was in one: `[A-Z]*cb` can start at a `c`.
                        comptime C = Self._lead_loop[1]
                        comptime C1 = _sbt_single_byte(C)
                        # (An attempt behind the last byte was in none.)
                        if (
                            hit
                            and (LOW > 0 or p < n)
                            and _sbt_first_byte_test[C, C1](input.unsafe_get(p))
                        ):
                            while (
                                p + 1 < n
                                and p + 1 < stop
                                and _sbt_first_byte_test[C, C1](
                                    input.unsafe_get(p + 1)
                                )
                            ):
                                p += 1
                            if p + 1 == stop:
                                p += 1
                                break
                    p += 1
                    comptime if HURRY:
                        # Nothing in the first few of NEAR_BYTES: the others in one
                        # look.
                        if not hit and p - pos > NEAR_STEPS:
                            p = self._near_next(
                                span_cut(input, 0, min(n, stop)), p
                            )
                if work < 0:
                    break
        self._ask_passed(at, pos, p)
        pos = p
        return (-1, -1)

    @always_inline
    def _ask_passed(self, mut at: Int, pos: Int, p: Int):
        """What `_ask` found for the old `pos` need not be the first behind
        `p`: `at` is -1 then."""
        comptime if Self._ask_kind == _Ask.literal:
            if at < p + Self._inner_lit.min_offset:
                at = -1
        elif Self._ask_kind == _Ask.pivot:
            if p != pos:
                at = -1
        elif Self._ask_kind != _Ask.nothing:
            if at < p:
                at = -1

    @no_inline
    def _near_pivot[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, failed: Bool) -> Int:
        """The next run that leads to the pivot byte behind `pos`, where an
        attempt `failed` or none was made. -1: none."""
        var p = self._bt_fail_next(input, pos) if failed else pos + 1
        return pivot_first_candidate[d=Self._edfa](input, p)

    @no_inline
    def _near_next[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """The next byte that a match can begin with, or the end."""
        comptime km = class_masks(
            bitcast[DType.uint64, 4](Self._first_byte_bitmap)
        )
        return find_in_class[kind=km[0], t0=km[1], t1=km[2]](input, pos)

    @no_inline
    def _lf_next_line[
        origin: Origin, //
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """`_lf_candidate` of a `(?m)^` pattern from a line start `pos`
        whose byte cannot start a match: the next line start whose byte
        can, or -1. It goes line by line for LINE_HOPS lines, then to the
        next byte that can start a match: one scan when the input has none
        (`(?m)^(\\d+) (\\w+)` over text without a digit). A scan that ends
        close by has gained nothing, and the lines get another turn."""
        var p = pos
        var hops = 0
        while p < input_len:
            if self._first_byte_hit(input.unsafe_get(p)):
                return p
            if hops < LINE_HOPS:
                hops += 1
                p = _line_start_after[crlf=False](input, p)
                if p < 0:
                    return -1
                continue
            var q = self._next_candidate_pos(input, input_len, p)
            if q >= input_len:
                return -1
            if q - p < LINE_SCAN_NEAR:
                hops = 0
            p = q
            if input.unsafe_get(q - 1) != CHAR_NEWLINE:
                p = _line_start_after[crlf=False](input, q)
                if p < 0:
                    return -1
        return -1

    @always_inline
    def _lf_candidate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """First position >= `pos` where a match can begin according to
        the comptime-selected prefilter (filter prefix / Teddy
        alternation prefix / line start / pivot class-run start), `pos`
        itself when there is none, or -1 when no candidate remains."""
        comptime if Self._use_scan_filter:
            return self._scan_candidate(input, input_len, pos)
        elif Self._strategy.start_anchor == AnchorKind.bol_multiline:
            var p = pos
            if p != 0 and input.unsafe_get(p - 1) != CHAR_NEWLINE:
                p = _line_start_after[crlf=False](input, p)
            comptime if Self._use_dfa_span and Self._strategy.first_byte_useful:
                if (
                    p >= 0
                    and p < input_len
                    and not self._first_byte_hit(input.unsafe_get(p))
                ):
                    return self._lf_next_line(input, input_len, p)
            return p
        elif Self._lf_pivot[0] >= 0:
            comptime if Self._use_dfa_span and Self._strategy.first_byte_useful:
                # Capture lane, short input: `pos` itself is a sound
                # candidate whenever its byte can start a match, and the
                # anchored attempt it feeds decides in a few steps — so
                # skip the pivot hop (a SIMD scan to the pivot byte plus a
                # scalar walk back over the class run), which on
                # `(\w+) (\w+)` over "John Doe" cost 9 ns against a 37 ns
                # replace (1.24x) to land on byte 0. The length gate is
                # per input, not per candidate: probing at every candidate
                # (a bitmap bit, but a branch in the loop) measured 1.10x
                # on the 19- and 55-byte replace/findall rows, where the
                # hop is already the cheaper choice. A failed attempt here
                # is bounded like any other and its successor candidate
                # comes from the hop.
                if (
                    input_len <= LF_SHORT_INPUT
                    and pos < input_len
                    and self._first_byte_hit(input.unsafe_get(pos))
                ):
                    return pos
            return pivot_first_candidate[d=Self._edfa](input, pos)
        elif Self._use_dfa_span and Self._strategy.first_byte_useful:
            # Capture lane only: the candidate feeds a backtracker
            # attempt whose success skips two DFA passes, so it is worth
            # a SIMD class scan to land it on a byte the pattern can
            # start with. (The capture-free lane keeps its scan's own
            # accelerated restart state as the prefilter.) Returns
            # input_len, never -1, when no such byte remains — the
            # attempt/scan at input_len answers empty matches.
            comptime if Self._use_word_start:
                return self._next_word_start(input, pos)
            else:
                return self._next_candidate_pos(input, input_len, pos)
        else:
            return pos

    @no_inline
    def _lf_next_match[
        origin: Origin, wo: MutOrigin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
        lit_hint: Int = -1,
    ) -> Tuple[Int, Int]:
        """The leftmost-first match starting at or after `pos` as
        (start, end), or (-1, -1). `lit_hint`, when >= 0, is the caller's
        answer of `_ask`: the required literal's first occurrence at or
        after `pos + min_offset`, or the pivot that the run at `pos` leads
        to, so that it is not looked for again. `walk` is the call's
        per-walk state:
        its `speculate` (True at the start of a walk) enables the
        anchored-first attempt below, and the lane clears it for the
        rest of the walk once an attempt runs out of budget.

        On the DFA-bounded capture lane (`_use_dfa_span`) and with `fill`
        set, `slots` (all -1 on entry) receives the match's capture slots
        — from the anchored backtracker attempt when that is what found
        the match, else from `_span_fill_slots` on the exact span. A
        verb that needs no slots (split, replace without backreferences)
        passes `fill=False` and pays for the span alone. Capture-free
        patterns have zero slots and `fill` is ignored.

        One unanchored forward scan gives the end; the reverse DFA walks
        back from it, never below `pos`, for the start. The prefilters
        only move the scan's starting point: a filter-prefix / Teddy
        alternation-prefix candidate, or the pivot prefilter's class-run
        start — positions before which no match can begin, so the scan
        from there finds the same leftmost match a scan from `pos` would.
        A `^`-anchored pattern has no restart threads (nothing can begin
        mid-input), so its scan from 0 is the anchored attempt and its
        start needs no reverse walk.

        Anchored-first attempt: the first candidate is tried ANCHORED
        before anything else when a cheap anchored engine exists for the
        pattern's shape — the classic table when its leftmost-longest end
        is the leftmost-first end (`_lf_anchored_classic`: one greedy
        loop at most, `[a-z]+x`, `.*x`), the specialized backtracker for
        a lazy pattern whose loops are all simple (`_lf_anchored_sbt`:
        `<.*?>`, where the attempt is a byte compare and one SIMD class
        scan). A success is the match outright: its start is the
        candidate, so the reverse walk — which re-walks the whole match,
        twice the work on a long class run and most of the per-match
        cost on a short one — is skipped. A failure proves nothing
        starts there, and the unanchored scan takes over from the next
        candidate; that one wasted walk is bounded by the scan's own
        walk over the same bytes (the scan keeps every thread of the
        failed attempt alive, at top priority, until it dies), so the
        lane stays linear where the old per-candidate loop was
        quadratic. One attempt per call, never one per candidate.

        Ahead of everything, `_use_rev_literal` patterns run the
        required-literal prefilter: no occurrence of the inner literal at
        or after `pos + min_offset` answers the call outright with
        (-1, -1) — no candidates, no scan — and with a comptime-bounded
        pre-literal gap the whole candidate pipeline starts at
        `lit_pos - max_offset` (see the block below).

        The backtracker attempt is speculative: it gets
        LF_SBT_ATTEMPT_BUDGET steps, and running out decides nothing —
        the scan starts from the same candidate, and `speculate` is
        cleared so no later call in this walk tries again. So the waste
        of an exhausted attempt is bounded by that budget ONCE per walk,
        not per match (a pattern like `(?:.*?x){20}` can exhaust it on
        every line); a failed (-1) attempt is bounded by the scan's walk
        as above.
        """
        comptime if Self._only_empty >= ONLY_EMPTY_MIN:
            if 0 <= len(input) - pos < Self._only_empty:
                return (pos, pos)
        comptime if Self._use_end:
            if (
                len(input) - pos >= Self._end_min_rest
                and walk.pike[].gap.end_open
            ):
                var m = self._end_next(input, pos, walk.pike[].gap.end_open)
                if walk.pike[].gap.end_open:
                    comptime if Self._use_lazy_slots:
                        if fill and walk.starts and m[0] >= 0:
                            self._lazy_fill_slots(
                                input, m[0], m[1], slots, walk.pike
                            )
                    elif Self._use_dfa_span:
                        if fill and m[0] >= 0:
                            self._span_fill_slots(
                                input, m[0], m[1], slots, walk.pike
                            )
                    return m
        comptime if Self._use_lazy_lf:
            var m = self._llf_next_match(input, pos, walk.starts, walk.pike)
            comptime if (
                Self._use_look
                and Self._is_unicode
                and Self._can_be_empty
                and not Self._refuses
            ):
                # An empty match inside a character, as in `_lf_scan_match`.
                var from_ = pos
                var refused = 0
                while (
                    m[0] == m[1] and m[0] > from_ and inside_char(input, m[0])
                ):
                    from_ = char_end(input, m[0])
                    refused += 1
                    if refused > LF_MID_CHAR_REFUSALS:
                        var r = self._pike_search(input, from_)
                        slots = r.slots.copy()
                        return (r.start, r.end)
                    m = self._llf_next_match(
                        input, from_, walk.starts, walk.pike
                    )
            comptime if Self._use_lazy_slots:
                if fill and walk.starts and m[0] >= 0:
                    self._lazy_fill_slots(input, m[0], m[1], slots, walk.pike)
            return m
        elif Self._strategy.start_anchor == AnchorKind.bol:
            if pos > 0:
                return (-1, -1)
            comptime if Self._use_dfa_span and not Self._near_ok:
                # One anchored attempt is the whole search here, so when
                # slots are wanted the backtracker's attempt IS the
                # answer: its end and slots in one pass, where the table
                # walk would scan the match and the confirm scan it
                # again. A -1 is final (nothing else can start); only an
                # exhausted budget takes the two-pass route below.
                # (`_near_match` has made it where it can: this is reached
                # when its budget was not enough.)
                if fill:
                    var budget = LF_SBT_ATTEMPT_BUDGET
                    var aend = self._sbt_match_at(
                        input, 0, slots, budget, walk.pike[].loops
                    )
                    if aend >= 0:
                        return (0, aend)
                    if aend == -1:
                        return (-1, -1)
                    for k in range(Self._num_slots):
                        slots[k] = -1
            var end = self._lf_find_end(input, 0, walk.accel)
            if end < 0:
                return (-1, -1)
            comptime if Self._use_dfa_span:
                if fill:
                    self._span_fill_slots(input, 0, end, slots, walk.pike)
            return (0, end)
        else:
            var input_len = len(input)
            var p = pos
            # The current literal occurrence, and whether the attempts
            # below take their candidates from it (`_ri_attempt`).
            comptime PIVOT_HINT = Self._ask_kind == _Ask.pivot
            var lit_pos = lit_hint
            var by_lit = False
            # The start plan goes on where the attempt below fails, and has
            # said that it is to be made at `p`.
            var pending = False
            var placed = False
            comptime if (
                Self._lf_sbt_first and Self._use_plan and not Self._plan_late
            ):
                # Only behind a match: a verb's loop is a tokenizer then.
                if pos > 0 and walk.credit > 0:
                    var r = self._lf_try_sbt(
                        input,
                        pos,
                        walk,
                        slots,
                        once=self._plan_worth(input, pos),
                    )
                    if r[1] >= 0 or r[0] < 0:
                        return r
                    p = r[0]
                    if lit_pos < p + Self._inner_lit.min_offset:
                        lit_pos = -1
            comptime if Self._use_plan and not Self._plan_late:
                if (
                    Self._lf_anchored_sbt
                    and walk.speculate
                    and walk.pike[].gap.near == 1
                ):
                    # The last match was right behind the one before it: the
                    # lane first, as if it had no plan.
                    pending = True
                elif (
                    Self._lf_anchored_sbt
                    and self._plan_worth(input, pos)
                    and walk.pike[].gap.credit == GAP_NOT_BEGUN
                    and not self._plan_first(input, pos)
                    and walk.speculate
                    and (
                        fill or Self._attempts_linear or not Self._use_dfa_span
                    )
                ):
                    # ...and so the first time: a match is very often there.
                    walk.pike[].gap.near = 1
                    pending = True
                elif self._plan_worth(input, p) and walk.pike[].gap.on(p):
                    if self._ask_again(input, p, walk.pike[].gap):
                        return (-1, -1)
                    p = self._plan_first_stop(input, p)
                    if p < 0:
                        return (-1, -1)
                    var r = self._plan_lane(input, p, walk, slots, fill)
                    if r[0] > -2:
                        return r
                    p = r[1]
                    placed = r[0] == -3
                    pending = placed
                    # Nothing starts before `p`; from there on the lane goes
                    # on as if the plan had not been asked.
                    comptime if Self._use_rev_literal:
                        if placed and not Self._use_rev_inner:
                            # (Any value that leaves `p` where it is.)
                            lit_pos = p + Self._inner_lit.min_offset
                        elif lit_pos < p + Self._inner_lit.min_offset:
                            lit_pos = -1
            comptime if Self._use_rev_literal:
                # Required-literal prefilter (Rust regex's ReverseSuffix
                # / ReverseInner): every match at or after `p` contains
                # the inner literal, at or after `p + min_offset`.
                # (a) No occurrence there means no match — answered by
                # one memmem, no scan. (b) When the pattern consumes a
                # bounded number of bytes before the literal, no match
                # starts before `lit_pos - max_offset`, so the candidate
                # sources and the scan start there. With an unbounded
                # gap the scan still starts at `p` — a match may begin
                # anywhere in the run before the literal, and recovering
                # its start by walking leftward is the quadratic trap
                # REV_INNER_MAX_BACKSCAN guards against in Rust; this
                # arm has no leftward walk (`_use_rev_inner` below has).
                if lit_pos < 0:
                    lit_pos = simd_find_literal_rare[
                        lit=Self._IL_LIT,
                        cl=Self._IL_CL,
                        off_a=Self._IL_PROBES[0],
                        off_b=Self._IL_PROBES[1],
                        alt=Self._IL_PROBES[2],
                    ](input, p + Self._inner_lit.min_offset)
                    if lit_pos < 0:
                        return (-1, -1)
                comptime if Self._inner_lit.max_offset >= 0 and not (
                    Self._use_rev_inner
                ):
                    var lb = lit_pos - Self._inner_lit.max_offset
                    if lb > p:
                        p = lb
                elif Self._use_rev_inner:
                    # (c) Per occurrence: the prefix's leftmost start (the
                    # reverse walk), confirmed by an anchored probe on the
                    # classic table; the first confirmed start is where
                    # the scan begins. A later occurrence's reverse walk
                    # stops at the previous occurrence and its probe must
                    # lie past the last failed probe's stop (Rust regex's
                    # `min_pre_start`), so each byte is walked a bounded
                    # number of times; an inconclusive walk (-2, alive at
                    # its floor) or an overlapping probe hands the call to
                    # the plain scan from `p`.
                    var st = rdfa_find_start[
                        d=Self._prdfa,
                        table=Self._PRDFA_TABLE,
                        flags=Self._PRDFA_FLAGS,
                    ](input, lit_pos, p)
                    var probing = True
                    comptime if Self._ri_attempt:
                        # Capture lane: the backtracker's attempt at `st`
                        # is the confirm and the answer in one, so it runs
                        # in place of the probe, of the candidate hop
                        # (which finds `st` again) and of the walk after
                        # them. A failed one resumes at the next
                        # occurrence (`_ri_next`), as a failed probe does;
                        # its work is bounded by `_attempts_linear`
                        # instead of `min_pre`.
                        if walk.speculate:
                            probing = False
                            if st == -1:
                                st = self._ri_next(input, lit_pos)
                                if st == -1:
                                    return (-1, -1)
                            if st >= 0:
                                by_lit = True
                                p = st
                    var min_pre = p
                    while probing:
                        if st >= 0:
                            if st < min_pre:
                                break
                            var pr = edfa_anchored_probe[
                                d=Self._edfa,
                                table=Self._EDFA_TABLE,
                                flags=Self._EDFA_FLAGS,
                            ](input, st)
                            if pr[0] >= 0:
                                comptime if Self._lf_anchored_classic:
                                    # Longest end == leftmost-first end.
                                    return (st, pr[0])
                                elif not Self._use_dfa_span:
                                    # A match starts at `st` and none
                                    # earlier: the unanchored walk from
                                    # `st` ends the leftmost-first one
                                    # there, and no reverse walk is needed
                                    # to find its start again.
                                    var e = self._lf_find_end(
                                        input, st, walk.accel
                                    )
                                    assert e >= 0, "the probe found a match"
                                    return (st, e)
                                else:
                                    p = st
                                    break
                            min_pre = pr[1]
                        elif st == -2:
                            break
                        var floor = lit_pos + 1
                        lit_pos = simd_find_literal_rare[
                            lit=Self._IL_LIT,
                            cl=Self._IL_CL,
                            off_a=Self._IL_PROBES[0],
                            off_b=Self._IL_PROBES[1],
                            alt=Self._IL_PROBES[2],
                        ](input, floor)
                        if lit_pos < 0:
                            return (-1, -1)
                        st = rdfa_find_start_lim[
                            d=Self._prdfa,
                            table=Self._PRDFA_TABLE,
                            flags=Self._PRDFA_FLAGS,
                        ](input, lit_pos, floor)
            var s0 = p
            if not (by_lit or placed):
                comptime if Self._lf_pivot_direct:
                    return self._pivot_next_match(
                        input,
                        p,
                        walk,
                        slots,
                        lit_hint if PIVOT_HINT and p == pos else -1,
                    )
                if not PIVOT_HINT or lit_hint < 0 or p != pos:
                    s0 = self._lf_candidate(input, input_len, p)
                    if s0 < 0:
                        return (-1, -1)
                comptime if Self._asks_part:
                    if self._part_absent(input, s0, walk.pike[].gap):
                        return (-1, -1)
            comptime if Self._lf_sbt_first and (
                Self._plan_late or not Self._use_plan
            ):
                # Only behind a match, as above.
                if pos > 0 and walk.credit > 0:
                    var r = self._lf_try_sbt(input, s0, walk, slots)
                    if r[1] >= 0 or r[0] < 0:
                        return r
                    s0 = r[0]
            comptime if Self._lf_anchored_classic:
                # Capture-free only (`_lf_anchored_classic` is off on
                # the capture lane), so no slots to fill here.
                #
                # Right behind a match nothing starts as a rule. One more
                # attempt, a short one, at the next byte that can start a
                # match: else the scan and the reverse walk do every token
                # (`\d{1,2}(?:st|nd|rd|th)?`, 1.2x). On credit, and without it
                # the scan has this text to itself.
                comptime TWICE = (
                    Self._strategy.start_anchor != AnchorKind.bol_multiline
                    and Self._strategy.first_byte_useful
                    and not Self._use_scan_filter
                    and Self._lf_pivot[0] < 0
                    and not Self._lf_sbt_first
                )
                if not TWICE or pos == 0 or walk.credit > 0:
                    var aend = self._edfa_match_at(input, s0)
                    if aend >= 0:
                        return (s0, aend)
                    if s0 >= input_len:
                        return (-1, -1)
                    # The next CHARACTER in UTF-8 mode: a scan that began
                    # inside one would take an empty `\B` match there as its
                    # own first position (see `_lf_scan_match`).
                    s0 = _scan_bump[Self._scan_step](input, s0)
                    comptime if TWICE:
                        if pos > 0 and input_len - s0 >= LF_CLASSIC_WINDOW // 2:
                            s0 = self._next_candidate_pos(input, input_len, s0)
                            aend = self._lf_window_attempt(input, s0)
                            if aend >= 0:
                                walk.credit = min(
                                    walk.credit + LF_TRY_PAY, LF_TRY_CREDIT_MAX
                                )
                                return (s0, aend)
                            if s0 >= input_len:
                                return (-1, -1)
                            walk.credit -= LF_TRY_PAY // 2
                    elif (
                        Self._strategy.start_anchor != AnchorKind.bol_multiline
                    ):
                        # (The scan finds the next line start by itself.)
                        s0 = self._lf_candidate(input, input_len, s0)
                        if s0 < 0:
                            return (-1, -1)
            elif Self._lf_anchored_sbt:
                # Capture lane without `fill` (spans, split, replace
                # without group references): no slots to save, so the
                # attempt can only replace the scan and the reverse walk,
                # and is made where it is a cheap bet (`_attempts_linear`:
                # a failed one costs its runs once). A quadratic shape
                # (`.*(?:.*=.*)`) would spend its whole budget on every
                # call.
                # Behind a literal prefix it is one too: candidates are rare,
                # and a loop up to a byte or two is a scan there and a step
                # per byte in the table (`BEGIN (\\w+)-.*?-END (\\w+)-`: 2.8x).
                if walk.speculate and (
                    fill
                    or Self._attempts_linear
                    or not Self._use_dfa_span
                    or Self._use_scan_filter
                ):
                    # The attempt IS the backtracker's first success from
                    # s0, so its slots are the answer — no confirm.
                    #
                    # Capture lane: a -1 moves on to the next candidate
                    # and tries AGAIN while the call's allowance lasts
                    # (`spent`, the steps of the failed attempts so far,
                    # under LF_SBT_ATTEMPT_BUDGET; each attempt keeps its
                    # own full budget, so a pathological candidate is
                    # still a -2 that latches `speculate`). Cheap false
                    # candidates are the common case for a capture
                    # pattern with a prefilter — `<(\w+)[^>]*>` fails
                    # at every `</x>` in three steps — and one attempt
                    # per call sent the match after every such candidate
                    # through the scan, the reverse walk and the confirm
                    # (measured 1.24x on the html findall row). The
                    # allowance keeps the per-call waste bounded by a
                    # constant, never by the candidate count. The
                    # capture-free lane keeps D2's one attempt per call.
                    var spent = 0
                    while True:
                        var budget = LF_SBT_ATTEMPT_BUDGET
                        var aend = self._sbt_match_at(
                            input, s0, slots, budget, walk.pike[].loops
                        )
                        if aend >= 0:
                            return (s0, aend)
                        if aend == -2:
                            walk.speculate = False
                            break
                        if s0 >= input_len:
                            return (-1, -1)
                        comptime if Self._use_plan and not Self._plan_late:
                            if pending:
                                by_lit = False
                                var r = self._plan_go_on(
                                    input, s0, walk, slots, fill
                                )
                                if r[0] > -2:
                                    return r
                                pending = r[0] == -3
                                s0 = r[1]
                                continue
                        comptime if Self._ri_attempt:
                            if by_lit:
                                var st = self._ri_next(input, lit_pos)
                                if st == -1:
                                    return (-1, -1)
                                if st >= 0:
                                    s0 = st
                                    spent += (
                                        LF_SBT_ATTEMPT_BUDGET
                                        - budget
                                        + LF_FAIL_CHARGE
                                    )
                                    if spent < LF_FAIL_ALLOWANCE:
                                        continue
                                    break
                                by_lit = False
                        var nxt: Int
                        comptime if Self._lead_loop[0]:
                            nxt = self._lf_retry_candidate(input, s0)
                        else:
                            nxt = self._lf_candidate(
                                input,
                                input_len,
                                _scan_bump[Self._scan_step](input, s0),
                            )
                        if nxt < 0:
                            return (-1, -1)
                        comptime if Self._line_attempts:
                            s0 = nxt
                            continue
                        elif Self._use_dfa_span:
                            var steps = LF_SBT_ATTEMPT_BUDGET - budget
                            spent += steps
                            if steps > Self._steps_to_split:
                                spent += LF_FAIL_CHARGE
                                comptime if not Self._attempts_linear:
                                    spent += LF_FAIL_CHARGE_RESCAN
                                    if nxt - s0 < LF_FAIL_DENSE:
                                        spent += LF_FAIL_CHARGE_RESCAN
                            s0 = nxt
                            comptime if Self._plan_late:
                                # (Not sooner than the scan would be: the plan's
                                # set-up is ten attempts.)
                                if spent >= (
                                    LF_FAIL_ALLOWANCE if fill else LF_FAIL_ALLOWANCE_SPAN
                                ):
                                    var r = self._plan_behind(
                                        input, s0, walk, slots, fill
                                    )
                                    if r[0] > -2:
                                        return r
                                    s0 = r[1]
                                    if r[0] == -3:
                                        continue
                            if fill:
                                if spent < LF_FAIL_ALLOWANCE:
                                    continue
                            elif spent < LF_FAIL_ALLOWANCE_SPAN:
                                continue
                            else:
                                walk.speculate = False
                        else:
                            s0 = nxt
                        break
            comptime if Self._plan_late:
                var r = self._plan_behind(input, s0, walk, slots, fill)
                if r[0] > -2:
                    return r
                s0 = r[1]
            return self._lf_scan_match(
                input,
                s0,
                walk.pike,
                slots,
                fill,
                walk.accel,
                s0 if walk.starts else -1,
            )

    @always_inline
    def _lf_window_attempt[
        origin: Origin, //
    ](self, input: Span[Byte, origin], s0: Int) -> Int:
        """The anchored attempt at `s0` on the classic table, of at most
        LF_CLASSIC_WINDOW bytes (see `edfa_attempt_at`)."""
        comptime if Self._strategy.use_sheng:
            return edfa_attempt_at[
                d=Self._edfa,
                table=Self._SHENG_MASKS,
                flags=Self._EDFA_FLAGS,
                cap=Self._SHENG_CAP,
                window=LF_CLASSIC_WINDOW,
            ](input, s0)
        else:
            return edfa_attempt_at[
                d=Self._edfa,
                table=Self._EDFA_TABLE,
                flags=Self._EDFA_FLAGS,
                cap=0,
                window=LF_CLASSIC_WINDOW,
            ](input, s0)

    @always_inline
    def _pivot_next_match[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        pivot: Int,
    ) -> Tuple[Int, Int]:
        """`_lf_next_match` for a `_lf_pivot_direct` pattern (`\\w+ \\d+`).
        `pivot`, when >= 0, is the one that a run at `pos` leads to.

        A candidate is a class run and the pivot behind it. Every start in
        the run is in the same state when it reaches the pivot, so all of
        them match, with one end, or none does. The walks therefore begin
        at the run's last byte, however long it is, and a failed attempt
        moves on past the pivot."""
        var c = (pos, pivot)
        if pivot < 0:
            c = pivot_first_run[d=Self._edfa](input, pos)
            if c[0] < 0:
                return (-1, -1)
        comptime if Self._asks_part:
            if self._part_absent(input, c[0], walk.pike[].gap):
                return (-1, -1)
        var end = self._edfa_match_at(input, c[1] - 1)
        if end >= 0:
            return (c[0], end)
        for _ in range(LF_PIVOT_ATTEMPTS):
            c = pivot_first_run[d=Self._edfa](input, c[1] + 1)
            if c[0] < 0:
                return (-1, -1)
            end = self._lf_window_attempt(input, c[1] - 1)
            if end >= 0:
                return (c[0], end)
            if end == EDFA_UNDECIDED:
                break
        return self._lf_scan_match(
            input,
            c[1] - 1,
            walk.pike,
            slots,
            False,
            walk.accel,
            c[0] if walk.starts else -1,
        )

    @always_inline
    def _lf_try_sbt[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        once: Bool = False,
    ) -> Tuple[Int, Int]:
        """The backtracker at the candidates from `pos` on, while `walk` has
        credit: a match, (-1, -1) when there is none, or (s, -1) when the
        credit ran out and nothing starts before `s`. `once`: a start plan
        is next, so only one attempt, at a candidate close by."""
        comptime BY_CLASS = (
            Self._strategy.first_byte_useful
            and not Self._use_scan_filter
            and Self._lf_pivot[0] < 0
            and Self._strategy.start_anchor != AnchorKind.bol_multiline
        )
        var input_len = len(input)
        var s0 = pos
        comptime if Self._use_plan and Self._strategy.first_byte_useful:
            if once:
                # (There are PLAN_MIN_REST bytes.)
                var last = pos + PLAN_NEAR
                while not self._first_byte_hit(input.unsafe_get(s0)):
                    s0 += 1
                    if s0 == last:
                        return (pos, -1)
        while True:
            comptime if BY_CLASS:
                s0 = self._next_candidate_pos(input, input_len, s0)
            var budget = LF_TRY_BUDGET
            var end = self._sbt_match_at(
                input, s0, slots, budget, walk.pike[].loops
            )
            if end >= 0:
                walk.credit = min(walk.credit + LF_TRY_PAY, LF_TRY_CREDIT_MAX)
                return (s0, end)
            if end == -2:
                walk.credit = 0
                return (s0, -1)
            if s0 >= input_len:
                return (-1, -1)
            s0 = self._bt_fail_next(input, s0)
            walk.credit -= LF_TRY_BUDGET - budget + LF_TRY_CHARGE
            comptime if Self._use_plan:
                if once:
                    return (s0, -1)
            comptime if not BY_CLASS:
                s0 = self._lf_candidate(input, input_len, s0)
                if s0 < 0:
                    return (-1, -1)
            if walk.credit <= 0:
                return (s0, -1)

    @no_inline
    def _end_next[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, mut open: Bool) -> Tuple[
        Int, Int
    ]:
        """The leftmost-first match from `pos` on of a pattern whose
        matches end at `$` (`_use_end`), or (-1, -1). Where the walk ran
        into its limit `open` is False, and nothing is decided."""
        var n = len(input)
        comptime if Self._end.kind == AnchorKind.eol:
            var start: Int
            assert pos < n, "the callers ask for `_end_min_rest` bytes"
            if n - pos <= END_WINDOW:
                start = rdfa_find_start[
                    d=Self._erdfa,
                    table=Self._ERDFA_TABLE,
                    flags=Self._ERDFA_FLAGS,
                ](input, n, pos)
            else:
                start = rdfa_find_start_lim[
                    d=Self._erdfa,
                    table=Self._ERDFA_TABLE,
                    flags=Self._ERDFA_FLAGS,
                ](input, n, n - END_WINDOW)
                open = start != -2
            return (start, n) if start >= 0 else (-1, -1)
        else:
            # No match holds a newline: the walk from one line end never
            # reaches another, and the first line with a match has the
            # leftmost.
            var p = pos
            var ahead = pos
            while p < n:
                var e = fingerprint_find[fp=Self._end.fp](input, ahead) + 1
                ahead = e
                if e == 0:
                    e = n
                elif input.unsafe_get(e) != CHAR_NEWLINE:
                    # Near the end of the input a hit is a candidate only:
                    # not a line end, and nothing in front is ruled out.
                    continue
                var start = rdfa_find_start[
                    d=Self._erdfa,
                    table=Self._ERDFA_TABLE,
                    flags=Self._ERDFA_FLAGS,
                ](input, e, p)
                if start >= 0:
                    return (start, e)
                p = e
            return (-1, -1)

    @always_inline
    def _plan_worth[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Bool:
        """Is there enough input behind `pos` for the start plan?"""
        return len(input) - pos >= Self._plan_min_rest

    @always_inline
    def _plan_first_stop[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """Where the plan is asked from: in a short text the first byte that a
        match can begin with, or -1 where there is none, which is what the
        lane sees first. `pos` where that leaves too little for the plan."""
        comptime if Self._plan_stops_often and (
            Self._plan_min_rest < PLAN_MIN_REST
        ):
            if len(input) - pos < PLAN_MIN_REST:
                var p = self._next_candidate_pos(input, len(input), pos)
                if p >= len(input):
                    return -1
                if self._plan_worth(input, p):
                    return p
        return pos

    @always_inline
    def _plan_near[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, mut gap: GapAt) -> Int:
        """Right behind the last match, or where the verb begins: the first
        of PLAN_NEAR bytes that can begin a match, else -1. A match is very
        often there, and one attempt then costs less than the plan's first
        look at the text. There are PLAN_MIN_REST bytes."""
        if not gap.near_now():
            return -1
        comptime if Self._strategy.start_anchor == AnchorKind.bol_multiline:
            # `$` left the last match in front of its newline; a blank line,
            # which `^\\s*x` can begin at, is a start of its own.
            var p = pos
            if p > 0 and input.unsafe_get(p - 1) != CHAR_NEWLINE:
                if input.unsafe_get(p) != CHAR_NEWLINE:
                    return -1
                p += 1
            if self._first_byte_hit(input.unsafe_get(p)):
                gap.near = 1
                return p
        elif Self._strategy.first_byte_useful:
            for p in range(pos, pos + PLAN_NEAR):
                if not self._first_byte_hit(input.unsafe_get(p)):
                    continue
                comptime if Self._use_word_start:
                    comptime wm = class_masks(WORD_BITS)
                    if p > 0 and _class_contains[wm[0], wm[1], wm[2]](
                        input.unsafe_get(p - 1)
                    ):
                        continue
                gap.near = 1
                return p
        return -1

    @always_inline
    def _plan_attempt[
        origin: Origin, //, earliest: Bool = False
    ](self, input: Span[Byte, origin], s: Int) -> Int:
        """`edfa_attempt_at` over `_fp_window` bytes. `earliest`: any match
        end will do."""
        comptime if Self._strategy.use_sheng:
            return edfa_attempt_at[
                d=Self._edfa,
                table=Self._SHENG_MASKS,
                flags=Self._EDFA_FLAGS,
                cap=Self._SHENG_CAP,
                window=Self._fp_window,
                earliest=earliest,
            ](input, s)
        else:
            return edfa_attempt_at[
                d=Self._edfa,
                table=Self._EDFA_TABLE,
                flags=Self._EDFA_FLAGS,
                cap=0,
                window=Self._fp_window,
                earliest=earliest,
            ](input, s)

    @always_inline
    def _plan_near_match[
        origin: Origin, wo: MutOrigin, //, earliest: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        mut from_: Int,
    ) -> Tuple[Int, Int]:
        """The match at `_plan_near`'s position, or (-1, -1) and in `from_`
        where the plan is to look from."""
        from_ = pos
        comptime if (
            Self._fp_attempts
            or Self._lf_anchored_classic
            or Self._lf_anchored_sbt
        ):
            walk.pike[].gap.near = 0
            var near = self._plan_near(input, pos, walk.pike[].gap)
            if near >= 0:
                var end = self._plan_attempt[
                    earliest or not Self._lf_anchored_classic
                ](input, near)
                comptime if not (Self._lf_anchored_classic or earliest):
                    if end >= 0:
                        end = self._lf_find_end(input, near, walk.accel)
                if end >= 0:
                    walk.pike[].gap.matched()
                    return (near, end)
                _ = walk.pike[].gap.near_now()
                # (An attempt that was not finished says nothing.)
                from_ = near + Int(end != EDFA_UNDECIDED)
        return (-1, -1)

    @no_inline
    def _plan_lane[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """What stands in front of `_lf_next_match`: the attempt close by,
        and the start plan. (-2, p): nothing starts before `p`, and the lane
        goes on from there. (-3, p): it is to make an attempt at `p`, and to
        call `_plan_go_on` should that fail. Out of line, so that a short
        text, on which the plan is not asked, does not pay for its frame.

        The plan itself never calls the backtracker. With a second caller
        its walk is no longer inlined into the lane, 4 ns on
        `(\\d+)-(\\d+)` over 16 bytes."""
        walk.pike[].gap.begin()
        var p = pos
        comptime if Self._lf_anchored_sbt:
            if walk.speculate and (
                fill or Self._attempts_linear or not Self._use_dfa_span
            ):
                # (The attempt that this follows was a match, if it was made.)
                walk.pike[].gap.matched()
                p = self._plan_near(input, pos, walk.pike[].gap)
                if p >= 0:
                    if not self._plan_first(input, pos) or walk.pike[].gap.seen:
                        return (-3, p)
                    # Nobody has asked for the required byte, and the
                    # backtracker may walk far before it misses it.
                    var end = self._plan_attempt[True](input, p)
                    if end >= 0:
                        walk.pike[].gap.seen = True
                        return (-3, p)
                    if end == EDFA_UNDECIDED:
                        if self._ask_required(input, p, walk.pike[].gap):
                            return (-1, -1)
                        walk.pike[].gap.seen = True
                        return (-3, p)
                    _ = walk.pike[].gap.near_now()
                    p = self._bt_fail_next(input, p)
                else:
                    p = pos
            if len(input) - p >= Self._plan_scan_rest:
                return self._plan_next_match(input, p, walk, slots, fill)
            return (-2, p)
        var near = self._plan_near_match(input, pos, walk, slots, p)
        if near[0] >= 0:
            return near
        if len(input) - p >= Self._plan_scan_rest:
            return self._plan_next_match(input, p, walk, slots, fill)
        return (-2, p)

    @always_inline
    def _plan_behind[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """The plan of a pattern whose lane has a scan for its first byte and
        has made attempts of its own (`_plan_late`): as `_plan_lane`."""
        if self._plan_worth(input, pos):
            walk.pike[].gap.begin()
            if walk.pike[].gap.on(pos):
                return self._plan_next_match(input, pos, walk, slots, fill)
        return (-2, pos)

    @no_inline
    def _plan_go_on[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        failed: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """`_plan_lane` behind the failed attempt at `failed`."""
        walk.pike[].gap.begin()
        _ = walk.pike[].gap.near_now()
        var p = self._bt_fail_next(input, failed)
        if (
            len(input) - p >= Self._plan_scan_rest
            and walk.pike[].gap.credit >= 0
        ):
            return self._plan_next_match(input, p, walk, slots, fill)
        return (-2, p)

    @no_inline
    def _plan_next_match[
        origin: Origin, wo: MutOrigin, //, earliest: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """`_lf_next_match` from the start plan's candidates (`_use_plan`):
        the match, (-1, -1) when there is none, (-2, p) when the lane
        behind it is to go on from `p`, nothing beginning before that, or
        (-3, p) when a match begins there (see `_plan_lane`). It is where the
        credit is spent (`GapAt.credit`): every candidate is paid for in
        table steps, with those of the attempt that failed at it, and every
        byte passed over earns one, so what the plan adds to a text full of
        candidates is bounded by the credit it starts with and the bytes it
        skipped. `earliest`: any match end will do.

        A capture-free pattern with a fingerprint makes attempts on the
        classic table, one candidate after the other. The unanchored scan
        would do the same work at each, but it cannot go back to the
        scanner while any later start is alive, and in `[a-q][^u-z]{80}x`
        one always is. Another pattern goes on with `_plan_scan` where the
        attempts decide nothing."""
        var r = self._plan_attempts[earliest=earliest](
            input, pos, walk, slots, fill
        )
        comptime if Self._plan_walks_on:
            if r[0] == -2 and walk.pike[].gap.credit < 0:
                # The credit went in this call.
                var end = self._plan_leave[earliest=earliest](
                    input, r[1], walk.accel
                )
                if end < 0:
                    return (-1, -1)
                return self._plan_found[earliest=earliest](
                    input, r[1], end, walk, slots, fill
                )
        return r

    @always_inline
    def _plan_found[
        origin: Origin, wo: MutOrigin, //, earliest: Bool
    ](
        self,
        input: Span[Byte, origin],
        first: Int,
        end: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """The match that an unanchored walk from `first` ended at `end`."""
        comptime if earliest:
            return (first, end)
        else:
            var start = rdfa_find_start[
                d=Self._rdfa,
                table=Self._RDFA_TABLE,
                flags=Self._RDFA_FLAGS,
            ](input, end, first)
            assert start >= 0, "reverse DFA lost the match start"
            comptime if Self._use_dfa_span:
                if fill:
                    comptime if Self._lf_anchored_sbt:
                        # The lane's attempt there fills them.
                        return (-3, start)
                    else:
                        self._span_fill_slots(
                            input, start, end, slots, walk.pike
                        )
            return (start, end)

    @always_inline
    def _plan_attempts[
        origin: Origin, wo: MutOrigin, //, earliest: Bool
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
    ) -> Tuple[Int, Int]:
        """`_plan_next_match` as far as the plan goes."""
        var s = self._plan_candidate(
            input, pos, walk.pike[].gap, PLAN_FIND_COST
        )
        if s < 0:
            return (-1, -1)
        if walk.pike[].gap.credit < 0:
            return (-2, s)
        comptime if Self._fp_attempts:
            while True:
                var end = self._plan_attempt[
                    earliest or not Self._lf_anchored_classic
                ](input, s)
                if end == EDFA_UNDECIDED:
                    # A long one is for the engines that skip, once what
                    # every match contains is known to be there.
                    if self._ask_required(input, s, walk.pike[].gap):
                        return (-1, -1)
                    walk.pike[].gap.earn(0, Self._fp_window)
                    return (-2, s)
                if end >= 0:
                    comptime if not (Self._lf_anchored_classic or earliest):
                        # A match starts at `s` and none earlier: the scan
                        # from `s` ends the leftmost-first one there.
                        end = self._lf_find_end(input, s, walk.accel)
                        assert end >= 0, "the attempt found a match"
                    return (s, end)
                # (-2 - end: where the attempt stopped.)
                s = self._plan_candidate(
                    input,
                    s + 1,
                    walk.pike[].gap,
                    -2 - end - s + PLAN_ATTEMPT_COST,
                )
                if s < 0:
                    return (-1, -1)
                if walk.pike[].gap.credit < 0:
                    return (-2, s)
        else:
            comptime if Self._lf_anchored_sbt:
                # The classic table says where a match begins, and the lane's
                # attempt finds it (see `_plan_lane`).
                while True:
                    var end = self._plan_attempt[True](input, s)
                    if end >= 0:
                        ref gap = walk.pike[].gap
                        gap.seen = True
                        comptime if Self._plan_late:
                            # The scan is next, and finds it again: not where
                            # the matches are close together.
                            gap.earn(0, PLAN_ATTEMPT_COST + end - s)
                            if gap.credit < 0:
                                gap.pause(end)
                        return (s, end) if earliest else (-3, s)
                    if end == EDFA_UNDECIDED:
                        break
                    s = self._plan_candidate(
                        input,
                        self._bt_fail_next(input, s),
                        walk.pike[].gap,
                        -2 - end - s + PLAN_ATTEMPT_COST,
                    )
                    if s < 0:
                        return (-1, -1)
                    if walk.pike[].gap.credit < 0:
                        return (-2, s)
            elif Self._lf_anchored_classic and not earliest:
                var end = self._edfa_match_at(input, s)
                if end >= 0:
                    # Between matches that lie close the table steps over
                    # less than all this costs.
                    ref gap = walk.pike[].gap
                    gap.earn(0, PLAN_ATTEMPT_COST)
                    if gap.credit < 0:
                        gap.pause(end)
                    return (s, end)
                s = self._plan_candidate(
                    input,
                    _scan_bump[Self._scan_step](input, s),
                    walk.pike[].gap,
                    PLAN_ATTEMPT_COST,
                )
                if s < 0:
                    return (-1, -1)
                if walk.pike[].gap.credit < 0:
                    return (-2, s)
            if self._plan_first(input, s) and self._ask_required(
                input, s, walk.pike[].gap
            ):
                return (-1, -1)
            var end = self._plan_scan[earliest=earliest](
                input, s, walk.pike, slots
            )
            if end < 0:
                return (-1, -1)
            # Not from where the last walk began: one that is back in its start
            # state may still have a match begun earlier in it. In
            # `\w+(?:\.\w+)*@` everything goes behind a dot that goes at the
            # start.
            return self._plan_found[earliest=earliest](
                input, s, end, walk, slots, fill
            )

    @always_inline
    def _plan_scan[
        origin: Origin, wo: MutOrigin, //, earliest: Bool
    ](
        self,
        input: Span[Byte, origin],
        first: Int,
        pike: Pointer[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
    ) -> Int:
        """`_lf_find_end` from the candidate `first` on, for a pattern with
        a start plan: where the walk is back in its start state it goes on
        at the plan's next candidate, until the credit is spent."""
        var s = first
        var accel = True
        comptime if Self._plan_stops[0] < 0:
            return self._lf_find_end[earliest=earliest](input, s, accel)
        else:
            while True:
                var r: Int
                comptime if Self._use_lf_sheng:
                    r = edfa_match_at_adaptive[
                        d=Self._lfdfa,
                        table=Self._LF_SHENG_MASKS,
                        flags=Self._LFDFA_FLAGS,
                        cap=Self._LF_SHENG_CAP,
                        stops=Self._plan_stops,
                        earliest=earliest,
                    ](input, s, accel)
                else:
                    r = edfa_match_at_adaptive[
                        d=Self._lfdfa,
                        table=Self._LFDFA_TABLE,
                        flags=Self._LFDFA_FLAGS,
                        stops=Self._plan_stops,
                        earliest=earliest,
                    ](input, s, accel)
                if r >= -1:
                    return r
                s = self._plan_candidate(
                    input, -2 - r, pike[].gap, PLAN_ATTEMPT_COST
                )
                if s < 0:
                    return -1
                if pike[].gap.credit < 0:
                    comptime if earliest or Self._plan_walks_on:
                        return self._plan_leave[earliest=earliest](
                            input, s, accel
                        )
                    else:
                        # The lane's own copy of that.
                        return self._lf_scan_match(
                            input, s, pike, slots, False, accel, -1
                        )[1]

    @no_inline
    def _plan_leave[
        origin: Origin, //, earliest: Bool
    ](self, input: Span[Byte, origin], pos: Int, mut accel: Bool) -> Int:
        """`_lf_find_end` once the plan's credit is spent: the scan goes on
        without it, over the rest of the text as a rule."""
        return self._lf_find_end[earliest=earliest, plain=Self._plan_walks_on](
            input, pos, accel
        )

    @no_inline
    def _plan_is_match[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], start: Int) -> Int:
        """The start plan's part of `_lf_is_match`: -2 when there is a
        match, -1 when there is none, else where the lane goes on from."""
        var pike = Self._Pike(Self._lf_loops, True)
        var walk = _LFWalk(Pointer(to=pike))
        var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
        var p = start
        if (
            self._plan_near_match[earliest=True](input, start, walk, slots, p)[
                0
            ]
            >= 0
        ):
            return -2
        var r = self._plan_next_match[earliest=True](
            input, p, walk, slots, False
        )
        if r[0] == -2:
            return r[1]
        return -2 if r[0] >= 0 else -1

    @always_inline
    def _plan_candidate[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut gap: GapAt,
        cost: Int,
    ) -> Int:
        """`_plan_candidate_at`. The `GapAt` goes behind a pointer: a `mut`
        argument of a function that is out of line is copied there and back
        (15 ns a call)."""
        return self._plan_candidate_at(input, pos, Pointer(to=gap), cost)

    @no_inline
    def _plan_candidate_at[
        origin: Origin, go: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        gap_at: Pointer[GapAt, go],
        var cost: Int,
    ) -> Int:
        """The first position >= `pos` where the start plan lets a match
        begin, or -1. `cost` is what `pos` cost, with the search from it
        (`GapAt.credit`). When the credit is spent the answer is a position
        that no match begins before, for the scans without the plan; or -1
        too, when something else that every match has is missing: those scans
        do not ask."""
        ref gap = gap_at[]
        var p: Int
        var from_ = pos
        comptime if Self._use_bits:
            var q = pos
            while True:
                comptime if Self._use_fp:
                    if not gap.masks:
                        p = fingerprint_find[fp=Self._fp, concede=True](
                            input, q
                        )
                        if p == -1:
                            return -1
                        # (A failed attempt says what a candidate costs, and
                        # the masks read two bytes in the time of a step.
                        # Where a match has just ended nothing is known yet.)
                        if p - q >= (
                            2 * cost if cost > PLAN_FIND_COST else BIT_NEAR
                        ):
                            break
                        q = p if p >= 0 else -2 - p
                # The masks read a byte in ten times what a scan for one
                # takes.
                if not gap.asked and self._ask_required(input, q, gap):
                    return -1
                p = bits_find[Self._bits](
                    input, q, BIT_REST if Self._use_fp else Int.max
                )
                if p == -1:
                    return -1
                gap.masks = p >= 0
                if p >= 0:
                    break
                q = -2 - p
        elif Self._use_fp:
            p = fingerprint_find[fp=Self._fp, concede=True](input, pos)
            if p == -1:
                return -1
            if p < -1:
                # Too many of its candidates fail its own check.
                gap.credit = -1
                p = -2 - p
        else:
            comptime if Self._gap_turns:
                if cost > PLAN_FIND_COST:
                    gap.turn(pos)
                if gap.second:
                    p = self._gap_candidate[Self._gaps.other](
                        input, pos, gap, from_, cost
                    )
                else:
                    p = self._gap_candidate[Self._gap](
                        input, pos, gap, from_, cost
                    )
                # A match has them both, so the question for the other one
                # reads no further than to its end. The rarer one comes first:
                # a text without it is asked for nothing else.
                if p >= 0 and not gap.asked:
                    if self._ask_required(input, pos, gap):
                        return -1
            else:
                p = self._gap_candidate[Self._gap](input, pos, gap, from_, cost)
            if p == -1:
                return -1
            if p < -1:
                p = pos
        gap.earn((p - from_) >> self._hop_shift(gap), cost)
        if gap.credit < 0:
            gap.pause(p)
            if self._ask_required(input, p, gap):
                return -1
        return p

    @always_inline
    def _hop_shift(self, gap: GapAt) -> Int:
        comptime if Self._strategy.start_anchor == AnchorKind.bol_multiline:
            if gap.rate >= 0:
                return gap.rate
        return Self._plan_hop_shift

    @no_inline
    def _line_rate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], first: Int) -> Int:
        """What a byte that the start plan of a `(?m)^` pattern skips is
        worth, as a shift: the steps of the lane without it, which makes an
        attempt at each line start, over the lines from `first` on. It is
        2 steps for `(\\w+)=` on a line of a log, and the whole indentation of a
        line of code for `\\s*(\\w+):`."""
        var p = first
        var steps = 0
        for _ in range(PLAN_RATE_LINES):
            var end = self._plan_attempt[True](input, p)
            if end == EDFA_UNDECIDED:
                steps += Self._fp_window
            else:
                steps += (end if end >= 0 else -2 - end) - p
            steps += PLAN_LINE_STEPS
            p = _line_start_after[crlf=False](input, p)
            if p < 0:
                return Self._plan_hop_shift
        var rate = 0
        while rate < 3 and ((p - first) >> rate) > steps + (steps >> 1):
            rate += 1
        return rate

    @always_inline
    def _gap_candidate[
        origin: Origin, //, plan: GapPlan
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut gap: GapAt,
        mut from_: Int,
        mut cost: Int,
    ) -> Int:
        """`gap_seek`, and from its answer on the first position that also
        has a byte a match can begin with, or a line's start under `(?m)^`,
        with the next anchor when that lies too close to this one. -2, with
        the credit spent, when the anchors fail their own check too often.
        `from_`: where the scan without the plan would go from `pos` for
        nothing. `cost` grows with every anchor that has no line's start in
        front of it: the scan without the plan passes such a line with one
        search for its end."""
        var p = pos
        while True:
            p = gap_seek[plan=plan](input, p, gap)
            if p < 0:
                return p
            comptime if Self._strategy.start_anchor == AnchorKind.bol_multiline:
                if p != 0 and input.unsafe_get(p - 1) != CHAR_NEWLINE:
                    p = _line_start_after[crlf=False](input, p)
                    if p < 0:
                        return -1
                if p + plan.min_off <= gap.anchor:
                    # Nothing is earned with the rest of a line: that scan
                    # goes from one start to the next too.
                    if pos != 0 and input.unsafe_get(pos - 1) != CHAR_NEWLINE:
                        from_ = _line_start_after[crlf=False](input, pos)
                    return p
                cost += PLAN_LINE_COST
                if cost > gap.credit + ((p - pos) >> self._hop_shift(gap)):
                    comptime if Self._use_lf_lane and not Self._use_lazy_lf:
                        if gap.rate < 0 and len(input) - p >= PLAN_ASKS_FIRST:
                            gap.rate = self._line_rate(input, p)
                            if cost <= gap.credit + ((p - pos) >> gap.rate):
                                continue
                    # Nothing begins before `p` all the same.
                    return p
            elif Self._gap_fp:
                # The starts between here and the anchor.
                var top = gap.anchor - plan.min_off
                if p <= top:
                    var q = fingerprint_find[fp=Self._fp](
                        span_cut(
                            input, 0, min(len(input), top + Self._fp.min_len)
                        ),
                        p,
                    )
                    if q >= 0:
                        return q
                    p = top + 1
            else:
                comptime if Self._strategy.first_byte_useful:
                    # (There is a byte at `p`: the anchor is behind it.)
                    if not self._first_byte_hit(input.unsafe_get(p)):
                        p = self._next_candidate_pos(input, len(input), p)
                        if p >= len(input):
                            return -1
                if p + plan.min_off <= gap.anchor:
                    return p
            # No start fits this anchor. A text full of such ones is read as
            # fast without the plan: nothing begins before `p` all the same.
            cost += PLAN_FIND_COST
            if cost > gap.credit + ((p - pos) >> self._hop_shift(gap)):
                return p

    @always_inline
    def _part_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, mut gap: GapAt) -> Bool:
        """`gap_part_absent` of `_part`, when it is time to ask. Where a gap
        plan stands behind the lane's own attempts: once, of a text that this
        reads in the time of a few of them."""
        comptime if Self._plan_late:
            var rest = len(input) - pos
            if rest < GAP_ASK_REST or rest >= ASK_WHOLE:
                return False
            gap.begin()
            if gap.ask == 0:
                return False
            var absent = self._part_ask(input, pos, Pointer(to=gap))
            # (What it notes is of another anchor than the plan's.)
            gap.anchor = -1
            gap.lo = 0
            gap.ask = 0
            return absent
        return (
            len(input) - pos >= GAP_ASK_REST
            and pos >= gap.lo
            and gap.anchor < pos + Self._part.min_off
            and self._part_ask(input, pos, Pointer(to=gap))
        )

    @no_inline
    def _part_ask[
        origin: Origin, go: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        gap_at: Pointer[GapAt, go],
    ) -> Bool:
        return gap_part_absent[plan=Self._part](input, pos, gap_at[])

    @no_inline
    def _lf_retry_candidate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], failed: Int) -> Int:
        """`_lf_candidate` past the attempt that failed at `failed` and
        the run it rules out (`_lead_loop` patterns). Out of line: inlined,
        its scans' constants and bounds are set up on every call of
        `_lf_next_match`, whose first attempt mostly succeeds (+29
        instructions per match)."""
        comptime if (
            Self._lf_pivot[0] >= 0
            and not Self._use_scan_filter
            and Self._strategy.start_anchor != AnchorKind.bol_multiline
            and not Self._use_dfa_span
        ):
            # The same, and one copy of that scan less.
            return self._near_pivot(input, failed, True)
        else:
            return self._lf_candidate(
                input, len(input), self._bt_fail_next(input, failed)
            )

    @no_inline
    def _ri_next[
        origin: Origin, //
    ](self, input: Span[Byte, origin], mut lit_pos: Int) -> Int:
        """The next start candidate of the reverse-inner prefilter after
        the literal occurrence `lit_pos`, which moves on with it: the
        leftmost prefix start of the first later occurrence that has one,
        -1 when no occurrence is left, or -2 when an occurrence's reverse
        walk is still alive at the one before it (`rdfa_find_start_lim`):
        the start cannot be told from here, and the caller scans."""
        while True:
            var floor = lit_pos + 1
            lit_pos = simd_find_literal_rare[
                lit=Self._IL_LIT,
                cl=Self._IL_CL,
                off_a=Self._IL_PROBES[0],
                off_b=Self._IL_PROBES[1],
                alt=Self._IL_PROBES[2],
            ](input, floor)
            if lit_pos < 0:
                return -1
            var st = rdfa_find_start_lim[
                d=Self._prdfa,
                table=Self._PRDFA_TABLE,
                flags=Self._PRDFA_FLAGS,
            ](input, lit_pos, floor)
            if st != -1:
                return st

    @no_inline
    def _llf_next_match[
        origin: Origin, wo: MutOrigin, //, earliest: Bool = False
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int,
        starts: Bool,
        pike: Pointer[Self._Pike, wo],
    ) -> Tuple[Int, Int]:
        """`_lf_next_match` on the lazy leftmost-first engine
        (`_use_lazy_lf`): the forward walk from the first candidate for
        the end, the reverse walk back to `pos` for the start. A cache
        that stops paying raises out of either walk, and the call is
        re-run on the Pike VM from `pos`. In front of that, the
        backtracker at the start plan's candidates (`_llf_tries`).
        `earliest`: any match end will do."""
        var input_len = len(input)
        ref gap = pike[].gap
        comptime if Self._use_plan:
            gap.begin()
        var p = pos
        try:
            while True:
                comptime if Self._llf_tries:
                    if self._plan_worth(input, p) and gap.on(p):
                        var r = self._llf_try(input, p, pike)
                        if r[0] != -2:
                            return r
                        p = r[1]
                p = self._llf_next(input, input_len, p, gap)
                if p < 0:
                    return (-1, -1)
                var fe = self._llf_find_end[
                    earliest=earliest, tries=Self._llf_tries, notes=not earliest
                ](
                    input,
                    p,
                    Pointer(to=gap),
                    Pointer(to=rebind[QuietNotes](pike[].quiet)),
                )
                var end = fe[0]
                if end < 0:
                    comptime if Self._llf_tries:
                        if end == -2:
                            p = fe[1]
                            continue
                    return (-1, -1)
                if earliest or not starts:
                    return (min(p, end), end)
                ref nfa = rebind[NFA](self._dfa_nfa)
                ref llf = rebind[LazyLF](self._llf)
                var start = llf.rev_find_start(nfa, input, end, p)
                assert start >= 0, "lazy reverse DFA lost the match start"
                return (start, end)
        except EngineGaveUp:
            var r = pike_run[Self._num_slots, Self._may_look](
                nfa_bytes[Self._pat](), input, pos, unanchored=True
            )
            return (r.start, r.end)  # no match is (-1, -1)

    @no_inline
    def _words_next[
        origin: Origin, go: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        gap_at: Pointer[GapAt, go],
    ) -> Tuple[Int, Int]:
        """The first match from `pos` on (`_use_words`), or (-1, -1)."""
        comptime LIST = Self._LIST_TABLES
        return list_find[Self._LIST_PLAN, Self._words_fp](
            input, LIST.ptr(), pos, gap_at[]
        )

    @staticmethod
    @always_inline
    def _words_slots(rng: Tuple[Int, Int]) -> Array[Int, Self._num_slots]:
        """Every group of a word list holds the whole match."""
        var slots = Array[Int, Self._num_slots](uninitialized=True)
        comptime for g in range(Self._group_count):
            slots.unsafe_get(2 * g) = rng[0]
            slots.unsafe_get(2 * g + 1) = rng[1]
        return slots^

    @staticmethod
    @always_inline
    def _words_result(rng: Tuple[Int, Int]) -> MatchResult[Self._num_slots]:
        return MatchResult[Self._num_slots](
            matched=rng[0] >= 0,
            start=rng[0],
            end=rng[1],
            slots=Self._words_slots(rng),
        )

    @no_inline
    def _llf_try[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        pike: Pointer[Self._Pike, wo],
    ) -> Tuple[Int, Int]:
        """The backtracker at the start plan's candidates from `pos` on,
        while they pay: a match, (-1, -1) when there is none, or (-2, p) when
        the automaton is to go on from `p`, nothing starting before that."""
        ref gap = pike[].gap
        var p = pos
        var cost = PLAN_ATTEMPT_COST // 4
        while self._plan_worth(input, p):
            p = self._plan_candidate(input, p, gap, cost)
            if p < 0:
                return (-1, -1)
            if gap.credit < 0:
                break
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var budget = LF_TRY_BUDGET
            var end = self._sbt_match_at(input, p, slots, budget, pike[].loops)
            if end >= 0:
                return (p, end)
            if end == -2:
                gap.pause(p)
                break
            cost = (LF_TRY_BUDGET - budget + PLAN_ATTEMPT_COST) // 4
            p = self._bt_fail_next(input, p)
        return (-2, p)

    @always_inline
    def _llf_candidate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """First position >= `pos` where a match can begin (filter prefix
        / Teddy alternation prefix, else the first-byte class, or a line's
        start), `pos` itself when there is no prefilter; -1 when none
        remains."""
        comptime if Self._use_scan_filter:
            return self._scan_candidate(input, input_len, pos)
        elif Self._strategy.start_anchor == AnchorKind.bol:
            return pos if pos == 0 else -1
        elif Self._strategy.start_anchor == AnchorKind.bol_multiline:
            if pos == 0 or input.unsafe_get(pos - 1) == CHAR_NEWLINE:
                return pos
            var nl = simd_find_byte(input, CHAR_NEWLINE, pos)
            return nl + 1 if nl >= 0 else -1
        elif Self._strategy.first_byte_useful:
            return self._next_candidate_pos(input, input_len, pos)
        else:
            return pos

    @always_inline
    def _llf_next[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        input_len: Int,
        pos: Int,
        mut gap: GapAt,
    ) -> Int:
        """`_llf_candidate` behind the start plan, while that pays."""
        comptime if Self._use_plan:
            if self._plan_worth(input, pos) and gap.on(pos):
                var c = self._plan_candidate(input, pos, gap, PLAN_ATTEMPT_COST)
                if c < 0 or gap.credit >= 0:
                    return c
                return self._llf_candidate(input, input_len, c)
        return self._llf_candidate(input, input_len, pos)

    def _llf_find_end[
        origin: Origin,
        go: MutOrigin,
        qo: MutOrigin,
        //,
        earliest: Bool = False,
        tries: Bool = False,
        anchored: Bool = False,
        notes: Bool = False,
    ](
        mut self,
        input: Span[Byte, origin],
        p: Int,
        gap_at: Pointer[GapAt, go],
        quiet: Pointer[QuietNotes, qo],
    ) raises EngineGaveUp -> Tuple[Int, Int]:
        """Leftmost-first end of the first match starting at or after `p`
        (a candidate), or -1: one unanchored walk of the forward lazy
        DFA. In the bare restart state nothing is live, so the walk jumps
        to the next candidate instead of stepping the bytes between.
        `earliest` ends the walk at the first match it
        meets: is_match()'s question. `tries`: (-2, q) when nothing is alive
        at `q` and the start plan is on, for `_llf_try` to go on there.
        `anchored`: of the match that starts at `p`. `notes`: `quiet` is the
        verb's."""
        ref gap = gap_at[]
        ref nfa = self._rt_nfa()
        ref llf = self._rt_llf()
        llf.ensure_init(nfa)
        var input_len = len(input)
        var row = llf.ncls * LLF_ROW_BYTES
        var q = p
        llf.run_start = p
        var id = llf.f_start(
            nfa, left_ctx(input, p) if Self._use_look else 0, anchored
        )
        var cur = id * row
        var last = p if llf.fwd.flag.unsafe_get(id) else -1
        comptime if earliest:
            if last >= 0:
                return (last, q)
        # Raw table pointers carry the lists' interior origins, so every
        # `mut` call on `llf` below invalidates them: both are re-read
        # after each one (all of them are off the per-byte path).
        var tb = llf.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
        var cls = llf.cls.unsafe_ptr()
        var rest = q + llf.rests.wait
        # Where the walk asks whether another one came by.
        var stop = quiet[].begin(p) if notes else Int.max
        var near = min(input_len, stop)
        while True:
            # Plain transitions (no tag, not unknown/dead) four at a time:
            # one unsigned compare per byte, the walk's only branch.
            while q + 4 <= near:
                var a = _llf_step(tb, cls, input, cur, q)
                if UInt(a) > UInt(LLF_ID_MASK):
                    break
                var a2 = _llf_step(tb, cls, input, a, q + 1)
                if UInt(a2) > UInt(LLF_ID_MASK):
                    cur = a
                    q += 1
                    break
                var a3 = _llf_step(tb, cls, input, a2, q + 2)
                if UInt(a3) > UInt(LLF_ID_MASK):
                    cur = a2
                    q += 2
                    break
                var a4 = _llf_step(tb, cls, input, a3, q + 3)
                if UInt(a4) > UInt(LLF_ID_MASK):
                    cur = a3
                    q += 3
                    break
                q += 4
                comptime if HAS_FAST_BYTE_SHUFFLE and not Self._use_look:
                    # (In this order: it is a toss-up in many texts whether
                    # the state is the same. With anchors nothing was found
                    # that gains by it, and 96 keys behind `\b` lost 17 %.)
                    if q >= rest and a4 == cur:
                        # (Not far past the place where it asks.)
                        var to = input_len
                        comptime if notes:
                            to = min(to - 64, stop) + 64
                        q = llf.rests.skip(
                            llf.fwd,
                            llf.cls,
                            llf.ncls,
                            span_cut(input, 0, to),
                            q,
                            cur,
                        )
                        rest = llf.rests.next
                        tb = llf.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                        cls = llf.cls.unsafe_ptr()
                cur = a4
            var t: Int
            if q < near:
                t = _llf_step(tb, cls, input, cur, q)
            elif notes and q < input_len:
                while q >= stop and stop >= 0:
                    stop = quiet[].ask(llf.fwd, stop, cur, max(p, last))
                if stop < 0:
                    break
                near = min(input_len, stop)
                continue
            else:
                comptime if Self._use_look:
                    # `$`, `\b`: the end of the input is a column too.
                    t = Int(
                        llf.fwd.trans.unsafe_get(
                            cur // LLF_ROW_BYTES + llf.ncls - 1
                        )
                    )
                else:
                    break
            if t < 0:
                if t == Int(LLF_UNKNOWN):
                    var b = Int(input.unsafe_get(q)) if q < input_len else -1
                    t = llf.f_step(nfa, cur // row, b, q)
                    tb = llf.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                    cls = llf.cls.unsafe_ptr()
                if t < 0:
                    if t == Int(LLK_DEAD_BEFORE):
                        last = q
                    break
            comptime if Self._use_look:
                if (t & LLK_BEFORE) != 0:
                    last = q
                    comptime if earliest:
                        break
            q += 1
            cur = t & LLF_ID_MASK
            if t > LLF_ID_MASK:
                if (t & LLF_MATCH_TAG) != 0:
                    last = q
                    comptime if earliest:
                        break
                comptime if not anchored and (
                    Self._use_scan_filter
                    or Self._use_plan
                    or Self._strategy.first_byte_useful
                    or Self._strategy.start_anchor == AnchorKind.bol_multiline
                ):
                    if (t & LLF_START_TAG) != 0:
                        # Bare restart state: nothing live, so no match
                        # can begin before the next candidate.
                        comptime if tries:
                            if (
                                last < 0
                                and self._plan_worth(input, q)
                                and gap.on(q)
                            ):
                                llf.fwd.bytes += q - llf.run_start
                                return (-2, q)
                        var c = self._llf_next(input, input_len, q, gap)
                        if c < 0 or (c >= input_len and not Self._use_look):
                            break
                        if c < input_len:
                            llf.jumps.record(llf.fwd, c - q)
                        if c > q:
                            llf.fwd.bytes += q - llf.run_start
                            llf.run_start = c
                            q = c
                            comptime if notes:
                                stop = quiet[].begin(q)
                                near = min(input_len, stop)
                            comptime if Self._use_look:
                                cur = row * llf.f_start(nfa, left_ctx(input, q))
                        tb = llf.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                        cls = llf.cls.unsafe_ptr()
        llf.fwd.bytes += max(q - llf.run_start, 0)
        comptime if notes:
            if last >= 0:
                quiet[].done(llf.fwd, last, q, input_len)
        return (last, q)

    @no_inline
    def _lf_unrefused[
        origin: Origin, wo: MutOrigin, //
    ](
        mut self,
        input: Span[Byte, origin],
        first: Int,
        found: Tuple[Int, Int],
        mut walk: _LFWalk[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
    ) -> Tuple[Int, Int]:
        """The first match from `found` on that is not `_refused`: what
        `_each_match` does between two matches, for the verbs that want one.
        After LF_MID_CHAR_REFUSALS the Pike VM finishes in one pass."""
        var rng = found
        var refused = 0
        while rng[0] == rng[1] and Self._refused(input, rng[0], first):
            var from_ = rng[0] + 1
            refused += 1
            if refused > LF_MID_CHAR_REFUSALS and not inside_char(input, from_):
                var r = self._pike_search(input, from_)
                slots = r.slots.copy()
                return (r.start, r.end) if r.matched else (-1, -1)
            slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            rng = self._lf_next_match(input, from_, walk, slots, fill=True)
        return rng

    @no_inline
    def _lf_scan_match[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        s0: Int,
        pike: Pointer[Self._Pike, wo],
        mut slots: Array[Int, Self._num_slots],
        fill: Bool,
        mut accel: Bool,
        floor: Int,
    ) -> Tuple[Int, Int]:
        """The unanchored scan from `s0` for the end, the reverse walk, not
        below `floor`, for the start, and (capture lane, `fill`) the span
        confirm; with a `floor` of -1 the end alone (`_LFWalk.starts`). The
        tail of `_lf_next_match` after its anchored-first attempt. Out of line
        so the walkers' bodies stay out of the verbs' loops, and handed
        the `_SpanPike` pointer by value (see `_LFWalk`)."""
        var end = self._lf_find_end(input, s0, accel)
        if end < 0:
            return (-1, -1)
        if floor < 0:
            return (s0, end)
        var start = rdfa_find_start[
            d=Self._rdfa,
            table=Self._RDFA_TABLE,
            flags=Self._RDFA_FLAGS,
        ](input, end, floor)
        assert start >= 0, "reverse DFA lost the match start"
        comptime if (
            Self._is_unicode
            and Self.nfa.has_word_boundary
            and Self._can_be_empty
            and not Self._refuses
        ):
            # UTF-8 mode: the scan restarts at every BYTE, and `\B` holds
            # between the bytes of a multi-byte character (none of them
            # is an ASCII word byte), so an empty match can be reported
            # INSIDE one — `(?u)(?:é|)\B` "found" (2, 2) in "BéB", which
            # has no match at all, and replace() wrote into the middle of
            # the é. Every other verb loop steps by character
            # (`_scan_bump`), so such a start is refused here and the
            # scan resumes at the next character: nothing starts before
            # it (the scan is leftmost) and nothing but an empty match
            # can start inside a character. (With a byte part something
            # can: `_lf_unrefused` and `_each_match` refuse instead.)
            # The scan's own first position is the caller's and is taken
            # as given.
            #
            # Each refusal walks the input again from the next character,
            # and a higher-priority thread that stays alive (`[^b]*z|\B`)
            # makes every such walk reach the end: 2 s on 64 KB. After
            # LF_MID_CHAR_REFUSALS of them the Pike VM, which starts at
            # character boundaries only, finishes the call in one pass.
            var from_ = s0
            var refused = 0
            while start == end and start > from_ and inside_char(input, start):
                from_ = char_end(input, start)
                refused += 1
                if refused > LF_MID_CHAR_REFUSALS:
                    var r = pike_run[Self._num_slots, Self._may_look](
                        nfa_bytes[Self._pat](), input, from_, unanchored=True
                    )
                    if not r.matched:
                        return (-1, -1)
                    comptime if Self._use_dfa_span:
                        if fill:
                            for k in range(Self._num_slots):
                                slots[k] = r.slots[k]
                    return (r.start, r.end)
                end = self._lf_find_end(input, from_, accel)
                if end < 0:
                    return (-1, -1)
                start = rdfa_find_start[
                    d=Self._rdfa,
                    table=Self._RDFA_TABLE,
                    flags=Self._RDFA_FLAGS,
                ](input, end, from_)
                assert start >= 0, "reverse DFA lost the match start"
        comptime if Self._use_dfa_span:
            if fill:
                self._span_fill_slots(input, start, end, slots, pike)
        return (start, end)

    @always_inline
    def _ahead_walk[
        all: Bool
    ](self, input: Span[Byte, _], pos: Int, mut far: Self._Ahead) -> Tuple[
        Int, Int
    ]:
        """`Ahead.walk` over this pattern's table."""
        comptime TABLE = Self._LFDFA_TABLE
        ref bits = global_constant[Self._LFDFA_FLAGS]()
        return far.walk[all](
            input,
            pos,
            TABLE.ptr(),
            bits.unsafe_ptr(),
            comptime (AheadTable(Self._lfdfa)),
        )

    @no_inline
    def _ahead_next[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut far: Self._Ahead,
        mut slots: Array[Int, Self._num_slots],
        pike: Pointer[Self._Pike, wo],
        fill: Bool = True,
    ) -> Tuple[Int, Int]:
        """`_lf_next_match` where the walks read far behind their matches
        (ahead.mojo); AHEAD_LATER: that one is to look for it."""
        var end = self._ahead_walk[False](input, pos, far)[1]
        if end < 0:
            return (end, end)
        var start = rdfa_find_start[
            d=Self._rdfa,
            table=Self._RDFA_TABLE,
            flags=Self._RDFA_FLAGS,
        ](input, end, pos)
        assert start >= 0, "reverse DFA lost the match start"
        comptime if Self._use_dfa_span:
            if fill:
                self._span_fill_slots(input, start, end, slots, pike)
        return (start, end)

    @no_inline
    def _lazy_fill_slots[
        origin: Origin, wo: MutOrigin, //
    ](
        mut self,
        input: Span[Byte, origin],
        start: Int,
        end: Int,
        mut slots: Array[Int, Self._num_slots],
        pike: Pointer[Self._Pike, wo],
    ):
        """`_span_fill_slots` for a pattern on the lazy lane."""
        ref nfa = rebind[NFA](self._dfa_nfa)
        ref ls = rebind[LazySlots](self._lazy_slots)
        ls.ensure_init(nfa)
        var addr = Int(slots.unsafe_ptr())
        ref lf = rebind[LazyLF](self._llf)
        lf.ensure_init(nfa)
        if ls.write(nfa, input, start, end, addr, Self._num_slots, lf):
            return
        self._pike_span(input, start, end, slots, pike)

    @no_inline
    def _span_fill_slots[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
        end: Int,
        mut slots: Array[Int, Self._num_slots],
        pike: Pointer[Self._Pike, wo],
    ):
        """Capture slots of the leftmost-first match `[start, end)` —
        step three of the DFA-bounded capture lane: the specialized
        backtracker anchored at `start` and pinned to end at `end`
        (`anchored_end` + `end_at`, the confirm shape set_prefilter.mojo
        also uses), over the WHOLE input so `$` and `\b` see the real
        neighbours of the span. Under `_one_walk` it needs neither a budget
        nor a fallback.

        Why its first success is Python's capture assignment: the span
        is the leftmost-first match, i.e. the first path in NFA priority
        order from `start` that reaches MATCH — and it ends at `end`.
        Every path before it in that order fails to reach MATCH at all
        (one that did would be the first success). The backtracker
        explores in exactly that order (`out1` before `out2`, greedy arm
        first), so the pinned walk rejects nothing before Python's path
        and accepts it when it arrives; it never reaches the
        lower-priority paths that also end at `end` with other slots.
        The pinned walk therefore costs what the unpinned walk from
        `start` costs, minus the `end_at` loop shortcuts.

        The memo buffer is per span, not per walk: a memo bit means
        "this (state, pos) subtree fails" for one fixed `end_at`, and
        every span of a findall pins a different end.

        When the walk exhausts SBT_BUDGET or SBT_STACK_BUDGET the Pike VM
        runs on exactly this span (`_pike_span`) — never on the whole
        input, which would cost the DFA speed the lane exists for — and
        `pike[].sbt_ok` latches off so the rest of the walk's spans skip
        the backtracker (see `_SpanPike`). Should the Pike VM ALSO fail
        to match the span (a table/VM disagreement, which the
        `assert` in `_pike_span` flags under ASSERT), the slots are
        left all `-1`: the span is still reported, only its groups read
        as unset — the lane never drops a match the tables found.
        """
        comptime if Self._one_walk:
            # Exact: a -1 would mean that the tables and the walk disagree
            # about the span.
            var budget = Int.max
            var got = _sbt_try_match[
                pattern=Self._pat,
                state_idx=Self._start,
                num_slots=Self._num_slots,
                anchored_end=True,
            ](input, start, slots, budget, 0, 0, end)
            assert got == end, "the walk rejects the DFA span"
        else:
            if pike[].sbt_ok:
                try:
                    var memo = SbtMemo()
                    var loops = Self._Loops()
                    var got = self._bt[anchored_end=True](
                        input, start, slots, memo, loops, end_at=end
                    )
                    assert (
                        got == end or got < 0
                    ), "anchored_end backtracker returned another end"
                    if got == end:
                        return
                except EngineGaveUp:
                    pass
                pike[].sbt_ok = False
            # Slots may hold a partial walk's writes: the Pike result
            # replaces every one of them. Inside this arm on purpose: naming
            # `_pike_span` above would build the Pike VM into every binary.
            self._pike_span(input, start, end, slots, pike)

    def _pike_span[
        origin: Origin, wo: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
        end: Int,
        mut slots: Array[Int, Self._num_slots],
        pike: Pointer[Self._Pike, wo],
    ):
        """Pike VM on the exact span `[start, end)`: anchored at `start`,
        MATCH accepted only at `end`, anchors resolved against the whole
        input (see `PikeVM._execute_with_bufs`'s `end_at`). The same
        priority-order argument as `_span_fill_slots` applies: the Pike
        VM's first thread to accept at `end` is Python's assignment. The
        VM and its buffers are built on the walk's first call and reused
        by every later span of the same walk."""
        comptime if Self._span_lane:
            # `vm` is a `_LatePike` here: `_span_lane`, which `_use_dfa_span`
            # implies, is the condition in the field's type, and as a
            # conjunct of this branch it refines it.
            ref vm = pike[].vm
            if not vm.built():
                vm.build(runtime_nfa[Self._pat](), keep_look=False)
            var result = vm.run(input, start, end_at=end)
            assert (
                result.matched and result.end == end
            ), "Pike VM disagrees with the DFA span"
            for s in range(Self._num_slots):
                slots[s] = result.slots[s] if result.matched else -1

    def match(mut self, input: String) -> MatchResult[Self._num_slots]:
        """Match the entire input against the pattern.

        No required-byte pre-scan here: match() is anchored at position 0
        and usually fails within a few bytes, so an O(n) scan of the whole
        input for a required byte only adds work.
        """
        return self._match_in[ranged=False](input.as_bytes(), 0)

    def match(
        mut self, input: String, pos: Int, endpos: Int = Int.max
    ) -> MatchResult[Self._num_slots]:
        """Match exactly `input[pos:endpos]` (Python's
        `Pattern.fullmatch(string, pos, endpos)`): the input is cut at
        `endpos`, while the bytes before `pos` are still context — `^`
        without (?m) needs `pos` 0, lookbehind and `\\b` see them. A
        separate overload with `pos` required, because for some engines
        starting mid-input is a different walk; `match(input, 0, endpos)`
        cuts the end alone."""
        return self._match_window(input.as_bytes(), pos, endpos)

    def match[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin]) -> MatchResult[Self._num_slots]:
        """`match` over a byte span."""
        return self._match_in[ranged=False](input, 0)

    def match[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max
    ) -> MatchResult[Self._num_slots]:
        """`match` of a window over a byte span."""
        return self._match_window(input, pos, endpos)

    @always_inline
    def _match_window[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return MatchResult[Self._num_slots].no_match()
        return self._match_in[ranged=True](input[: w[1]], w[0])

    @always_inline
    def _match_fits[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Bool:
        """Can `[start, len(input))` be a match, by its length and its last
        bytes? Asked before anything is walked."""
        # Suffix fast-fail: match() must consume the entire input, so when
        # the pattern has a guaranteed literal suffix the input must end
        # with it — an O(suffix) check that short-circuits misses that
        # would otherwise walk the whole input (e.g. `.*x` on a 5K input
        # with no `x`).
        comptime suffix_n = len(Self._match_suffix)
        comptime LOW = Self._lengths[0]
        comptime HIGH = Self._lengths[1]
        comptime if Self._strategy.use_teddy:
            # One load compares the input with every literal.
            pass
        elif LOW == HIGH:
            # The walk then knows how long the input is.
            if len(input) - start != LOW:
                return False
        else:
            comptime if LOW > 0:
                if len(input) - start < LOW:
                    return False
            comptime if HIGH >= 0:
                if len(input) - start > HIGH:
                    return False
        comptime if suffix_n > 0:
            var suffix_input_len = len(input)
            comptime if Self._strategy.use_teddy or LOW < suffix_n:
                if suffix_input_len - start < suffix_n:
                    return False
            comptime for i in range(suffix_n):
                comptime sb = Self._match_suffix[i]
                if input.unsafe_get(suffix_input_len - suffix_n + i) != sb:
                    return False
        elif (
            HIGH < 0
            and Self._whole_run != 1
            and (Self._group_count > 0 or Self._short_walk)
            and not Self._wide
        ):
            # The same with a set for the last byte: `(?:(\\w+)=(\\d+);)*`
            # ends in a `;`.
            comptime first = _SbtSt[Self._pat, Self._start].info
            comptime if first.lb_prunable:
                if not _sbt_arm_admits[ne=first.lb_ne, ep=first.lb_ep](
                    input, len(input), start
                ):
                    return False
        return True

    @always_inline
    def _match_in[
        origin: Origin, //, ranged: Bool, limited: Bool = False
    ](
        mut self, input: Span[Byte, origin], start: Int, steps_addr: Int = 0
    ) -> MatchResult[Self._num_slots]:
        """Does a match span exactly `[start, len(input))`? `ranged` is
        False when `start` is the constant 0, which some lanes have a
        shorter answer for. `limited`: see `_try_steps`."""
        if not self._match_fits(input, start):
            return MatchResult[Self._num_slots].no_match()
        comptime RUN = _lane_whole_run[Self.pattern, Self.flags, ranged]()
        comptime guard RUN != 1 else:
            if _match_run[Self.pattern, Self.flags](input, start):
                return Self._span_result(start, len(input))
            return MatchResult[Self._num_slots].no_match()
        comptime if RUN == 2:
            # (A word of UTF-8 is through a table before a block is masked.)
            if len(input) - start >= WHOLE_WIDE_MIN:
                if _match_run[Self.pattern, Self.flags](input, start):
                    return Self._span_result(start, len(input))
                return MatchResult[Self._num_slots].no_match()
        comptime if ranged and Self._strategy.use_sandwich_match:
            # The two end checks imply a leading `^` only from offset 0.
            if start == 0:
                return self._match_in[ranged=False](input, 0)
        comptime if Self._strategy.use_sandwich_match and not ranged:
            comptime prefix_len = Self._strategy.prefix_len
            comptime suffix_len = Self._strategy.sandwich_suffix_len
            var input_len = len(input)
            comptime if Self._lengths[0] < prefix_len + suffix_len:
                if input_len < prefix_len + suffix_len:
                    return MatchResult[Self._num_slots].no_match()
            var ptr = Pointer(input.unsafe_ptr())
            comptime for i in range(prefix_len):
                comptime pb = Self._prefix[i]
                if ptr[unsafe_offset=i] != pb:
                    return MatchResult[Self._num_slots].no_match()
            comptime for i in range(suffix_len):
                comptime sb = Self._sandwich.suffix[i]
                if ptr[unsafe_offset=input_len - suffix_len + i] != sb:
                    return MatchResult[Self._num_slots].no_match()
            return Self._span_result(0, input_len)
        elif Self._strategy.use_simd_literal:
            var lit = self._simd_lit
            if len(input) - start == Self._strategy.prefix_len:
                var chunk = (
                    Pointer(input.unsafe_ptr())
                    .unsafe_offset(start)
                    .unsafe_load[width=Self._strategy.prefix_len]()
                )
                if chunk == lit:
                    return Self._span_result(start, len(input))
            return MatchResult[Self._num_slots].no_match()
        elif (Self._one_walk and not limited) or (
            Self._short_walk
            and Self._lengths[1] >= 0
            and _SbtSt[Self._pat, Self._start].info.one_way
        ):
            return self._walk_result[anchored_end=True](input, start)
        elif Self._strategy.use_dfa:
            comptime if Self._short_walk:
                if len(input) - start <= SHORT_WALK_BYTES:
                    var budget = SHORT_WALK_BUDGET
                    var r = self._walk_result[anchored_end=True](
                        input, start, budget
                    )
                    if (
                        _SbtSt[Self._pat, Self._start].info.free_pinned
                        or budget >= 0
                    ):
                        return r^
            try:
                var full: Bool
                comptime if not ranged:
                    full = self._dfa_full_match(input, 0)
                elif Self._strategy.use_teddy:
                    # Not `teddy_match_at`, which stops at the first
                    # literal (`foo|foobar`). Literals have no context,
                    # so the bytes before `start` can go.
                    full = teddy_full_match[alt=Self._lit_alt_rt](
                        span_cut(input, start, len(input))
                    )
                elif Self._strategy.use_eager_dfa:
                    # The classic table's end is the LONGEST one, so it is
                    # the end of the input exactly when that is an end.
                    full = self._edfa_match_at(input, start) == len(input)
                else:
                    full = self._dfa_full_match(input, start)
                if full:
                    return Self._span_result(start, len(input))
                return MatchResult[Self._num_slots].no_match()
            except EngineGaveUp:
                # Only the lazy DFA can raise here (`llf_state_cap`): for
                # eager/Sheng/Teddy tables the handler is dead, yet an
                # unreachable `except` body still ELABORATES, and naming
                # `_pike_*` drags the runtime parser + NFA builder + Pike
                # VM into every binary. Gate the body on the lane that can
                # actually raise.
                #
                # The fallback handlers name `EngineGaveUp` so that a
                # walker which starts raising anything else is a compile
                # error here ("unhandled error types in try body") and
                # not a silent re-run on the slower engine.
                comptime if Self._use_lazy_dfa:
                    return self._pike_match(input, start)
                else:
                    assert False, "eager DFA walker raised"
                    return MatchResult[Self._num_slots].no_match()
        else:
            # `else`, not a trailing fallthrough: a bare block after the
            # comptime if/elif chain elaborates even for patterns whose
            # arm returned (the sandwich, SIMD-literal and DFA lanes all
            # return above), dragging the ~per-NFA-state
            # backtracker instantiation into every DFA pattern's binary
            # (e.g. a `(?u)\p{L}+` trie's ~2100 states). As `else` it is
            # elaborated only for patterns that actually reach the
            # backtracker (lookaround, backrefs, general shapes).
            comptime if Self._match_dfa_precheck:
                if len(input) - start >= MATCH_PRECHECK_MIN:
                    comptime REV = Self._match_rdfa
                    comptime if REV.valid:
                        # Both ends: a short forward probe (a dead walk is
                        # final whatever follows), then the reverse DFA
                        # from the end, which decides fullmatch on its own
                        # — a match `[start, len)` exists iff `start`
                        # is its leftmost accepting start. Misses near either
                        # end die in a few steps.
                        comptime TABLE = table_bytes[
                            edfa_id_dtype(REV.num_states)
                        ](REV.table, edfa_table_len(REV.num_states))
                        comptime FLAGS = int_arr[DType.uint8, REV.num_states](
                            REV.flags, 0
                        )
                        var head = edfa_anchored_probe[
                            d=Self._edfa,
                            table=Self._EDFA_TABLE,
                            flags=Self._EDFA_FLAGS,
                        ](
                            span_cut(input, 0, start + MATCH_PRECHECK_HEAD),
                            start,
                        )
                        if head[1] < start + MATCH_PRECHECK_HEAD:
                            return MatchResult[Self._num_slots].no_match()
                        if (
                            rdfa_find_start[
                                d=REV,
                                table=static_bytes[TABLE](),
                                flags=FLAGS,
                            ](input, len(input), start)
                            != start
                        ):
                            return MatchResult[Self._num_slots].no_match()
                    else:
                        var full: Bool
                        comptime if ranged:
                            full = self._edfa_match_at(input, start) == len(
                                input
                            )
                        else:
                            full = edfa_full_match[
                                d=Self._edfa,
                                table=Self._EDFA_TABLE,
                                flags=Self._EDFA_FLAGS,
                            ](input)
                        if not full:
                            return MatchResult[Self._num_slots].no_match()
            comptime if Self._use_lazy_slots:
                # Mostly one way on at every byte, and that is all to know.
                ref nfa = rebind[NFA](self._dfa_nfa)
                ref ls = rebind[LazySlots](self._lazy_slots)
                ls.ensure_init(nfa)
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                var known = ls.whole(
                    nfa,
                    input,
                    start,
                    Int(slots.unsafe_ptr()),
                    Self._num_slots,
                    _Cache(),
                )
                if known > 0:
                    return MatchResult[Self._num_slots](
                        matched=True, start=start, end=len(input), slots=slots^
                    )
                if known == 0:
                    return MatchResult[Self._num_slots].no_match()
            try:
                var sbt_memo = SbtMemo()
                var sbt_loops = SbtLoopMemo[Self._match_rows]()
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                # anchored_end: MATCH only accepts at end of input, so
                # alternatives that prefer a shorter match (e.g. `(a|ab)`
                # on "ab") can't mask a valid full match.
                var end = self._bt[anchored_end=True, limited=limited](
                    input,
                    start,
                    slots,
                    sbt_memo,
                    sbt_loops,
                    steps_addr=steps_addr,
                )
                # One result either way: a failed walk returns -1 and
                # leaves every slot at -1, which IS `no_match()`. Choosing
                # between `slots` and a constant array here made the
                # optimizer reload the slots ahead of every failing branch
                # of the inlined walk (5 loads per state on the log-line
                # pattern) once the walk wrote them through an address.
                return MatchResult[Self._num_slots](
                    matched=end >= 0,
                    # -1 on a miss, else `start` (0 folds the select away).
                    start=min(end, 0) if not ranged else (
                        start if end >= 0 else -1
                    ),
                    end=end,
                    slots=slots^,
                )
            except EngineGaveUp:
                # Unreachable for a backreference pattern: its `_sbt_run`
                # never raises (unbudgeted; a stack-guard trip continues
                # on the heap-stack backtracker) and nothing else in the
                # lane raises — and the Pike VM could not run it anyway.
                # Gated so the Pike VM (runtime NFA copy, buffers,
                # walker) is not elaborated into those binaries.
                comptime if limited:
                    # `step_limit`: the counter says so to the verb.
                    return MatchResult[Self._num_slots].no_match()
                elif Self._has_backref:
                    assert False, "a walk without a budget raised"
                    return MatchResult[Self._num_slots].no_match()
                else:
                    return self._pike_match(input, start)

    @always_inline
    def _walk_result[
        origin: Origin, //, anchored_end: Bool
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
    ) -> MatchResult[
        Self._num_slots
    ]:
        """What one walk from `start` comes to, for a pattern whose walks need
        no budget (`SbtInfo.free`, `_one_walk`)."""
        var budget = Int.max
        return self._walk_result[anchored_end, alone=True](input, start, budget)

    @always_inline
    def _walk_result[
        origin: Origin, //, anchored_end: Bool, alone: Bool = False
    ](
        self, input: Span[Byte, origin], start: Int, mut budget: Int
    ) -> MatchResult[Self._num_slots]:
        """The same with a budget, if the pattern asks for it: a miss with
        `budget` below 0 says nothing then. No stack guard, and no memo."""
        var slots = Array[Int, Self._num_slots](fill=-1)
        var end = _sbt_try_match[
            pattern=Self._pat,
            state_idx=Self._start,
            num_slots=Self._num_slots,
            anchored_end=anchored_end,
            alone=alone,
        ](input, start, slots, budget, 0, 0, -1)
        comptime if Self._num_slots == 0:
            # A select over the two results has a date wait for the walk's
            # last load (11 ns, not 8).
            if end < 0:
                return MatchResult[Self._num_slots].no_match()
            return MatchResult[Self._num_slots](
                matched=True,
                start=start,
                # (Known before the walk.)
                end=len(input) if anchored_end else end,
                slots=slots^,
            )
        else:
            # One result either way, as in `_match_in`.
            return MatchResult[Self._num_slots](
                matched=end >= 0,
                start=start if end >= 0 else -1,
                end=end,
                slots=slots^,
            )

    def match_prefix(
        mut self, input: String, pos: Int = 0
    ) -> MatchResult[Self._num_slots]:
        """The match that starts exactly at `pos`, wherever it ends:
        Python's `Pattern.match(string, pos, endpos)` (`match` here is
        Python's `fullmatch`). The window works as in `search`.

        Leftmost-first, like the search verbs: `a|ab` on "ab" is (0, 1).
        A miss is decided where no match can go on, usually within a few
        bytes, where `search` would go on to the end of the input."""
        return self._match_prefix_in[False](input.as_bytes(), pos, Int.max)

    def match_prefix[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int = 0) -> MatchResult[
        Self._num_slots
    ]:
        """`match_prefix` over a byte span."""
        return self._match_prefix_in[False](input, pos, Int.max)

    def match_prefix(
        mut self, input: String, pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        """`match_prefix` in a window of the input (see `search`)."""
        return self._match_prefix_in[True](input.as_bytes(), pos, endpos)

    def match_prefix[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        """`match_prefix` in a window of a byte span."""
        return self._match_prefix_in[True](input, pos, endpos)

    @always_inline
    def _match_prefix_in[
        origin: Origin, //, windowed: Bool
    ](
        mut self, whole: Span[Byte, origin], pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        # No required-byte scan, for match()'s reason.
        var input = whole
        var start = _clamped(pos, len(whole))
        comptime if windowed:
            var w = _window(len(whole), pos, endpos)
            if start > w[1]:
                return MatchResult[Self._num_slots].no_match()
            input = span_cut(whole, 0, w[1])
        comptime if Self._strategy.use_simd_literal:
            var lit = self._simd_lit
            var end = start + Self._strategy.prefix_len
            if end <= len(input):
                var chunk = (
                    Pointer(input.unsafe_ptr())
                    .unsafe_offset(start)
                    .unsafe_load[width=Self._strategy.prefix_len]()
                )
                if chunk == lit:
                    return Self._span_result(start, end)
            return MatchResult[Self._num_slots].no_match()
        elif Self._strategy.use_dfa and not Self._use_lazy_dfa:
            var end = self._dfa_prefix_end(input, start)
            if end < 0:
                return MatchResult[Self._num_slots].no_match()
            return Self._span_result(start, end)
        elif Self._use_lazy_dfa and Self._use_lazy_lf:
            # Not the backtracker: too wide for a table is dear to compile.
            var gap = GapAt(False)
            var quiet = QuietNotes()
            try:
                var end = self._llf_find_end[anchored=True](
                    input, start, Pointer(to=gap), Pointer(to=quiet)
                )[0]
                if end < 0:
                    return MatchResult[Self._num_slots].no_match()
                return Self._span_result(start, end)
            except EngineGaveUp:
                return self._pike_prefix(input, start)
        elif not Self._wide and _SbtSt[Self._pat, Self._start].info.free_search:
            return self._walk_result[anchored_end=False](input, start)
        else:
            # Capture patterns stay here even where search() has the DFA
            # span lane, as in match(): one anchored attempt fills the
            # slots, and nothing has to be determinized for it.
            try:
                var sbt_memo = SbtMemo()
                var sbt_loops = Self._Loops()
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                var end = self._bt(input, start, slots, sbt_memo, sbt_loops)
                if end < 0:
                    return MatchResult[Self._num_slots].no_match()
                return MatchResult[Self._num_slots](
                    matched=True, start=start, end=end, slots=slots^
                )
            except EngineGaveUp:
                # See match(): dead under `_never_raises`, gated so
                # the Pike VM is not elaborated into its binary.
                comptime if Self._never_raises:
                    assert False, "a walk without a budget raised"
                    return MatchResult[Self._num_slots].no_match()
                else:
                    return self._pike_prefix(input, start)

    @always_inline
    def _dfa_prefix_end[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Int:
        """Leftmost-first end of the match that starts at `start`, or -1,
        on the tables (or Teddy).

        The classic table is asked first: it is anchored, so it dies as
        soon as nothing can start at `start`. Its end is the LONGEST one,
        so where that can differ from Python's the leftmost-first table
        walks again. That walk is unanchored, but the leftmost match from
        `start` is now known to start at `start`, so its end is the one
        wanted. Asking it alone would be wrong as well as O(n): `abcd|b`
        on "abcx" has a match, only not at 0."""
        comptime if (
            Self._strategy.use_eager_dfa
            and not Self._strategy.use_teddy
            and not Self._lf_end_is_dfa_end
        ):
            # The longest end can lie far past Python's (`<.*?>`: the last
            # ">" of the line), so a budgeted backtracker attempt goes
            # first; only an exhausted one leaves the question to the
            # tables.
            var end = self._sbt_match_at(input, start)
            if end != -2:
                return end
        comptime if Self._strategy.use_teddy:
            return teddy_match_at[alt=Self._lit_alt_rt](input, start)
        else:
            var end = self._edfa_match_at(input, start)
            comptime if Self._lf_end_is_dfa_end:
                return end
            elif Self._use_lf_dfa:
                if end < 0:
                    return -1
                var accel = True
                return self._lf_find_end(input, start, accel)
            else:
                if end < 0:
                    return -1
                var r = pike_run[Self._num_slots, Self._may_look](
                    nfa_bytes[Self._pat](), input, start
                )
                assert r.matched, "the Pike VM lost the DFA's match"
                return r.end

    def search(
        mut self, input: String, pos: Int = 0
    ) -> MatchResult[Self._num_slots]:
        """Search for the first occurrence of the pattern in the input at
        or after byte offset `pos` (Python's `Pattern.search(string,
        pos)`: the rest of the input is still context — lookbehind and
        `\\b` see the bytes before `pos` — while `^` without (?m) still
        only matches at the real start)."""
        return self._search_in[False](input.as_bytes(), pos, Int.max)

    def search[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int = 0) -> MatchResult[
        Self._num_slots
    ]:
        """`search` over a byte span."""
        return self._search_in[False](input, pos, Int.max)

    def search(
        mut self, input: String, pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        """`search` in the window `pos` .. `endpos`, as Python's
        `Pattern.search(string, pos, endpos)`: the input is cut at
        `endpos` (`$`, `\\b` and lookahead see it end there), but the
        bytes before `pos` are still context, as above. Offsets out of
        range are clamped; `pos > endpos` finds nothing.

        Every verb takes this window. Where the verb also has a form
        without one, as here, that form is an overload of its own and
        `pos` has to be given with `endpos`: as a defaulted argument the
        window cost a 2 ns `^` search another 2 ns."""
        return self._search_in[True](input.as_bytes(), pos, endpos)

    def search[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        """`search` in a window of a byte span."""
        return self._search_in[True](input, pos, endpos)

    @always_inline
    def _search_in[
        origin: Origin, //, windowed: Bool
    ](
        mut self, whole: Span[Byte, origin], pos: Int, endpos: Int
    ) -> MatchResult[Self._num_slots]:
        # `windowed` False: no `endpos`. Not left to constant folding, which
        # comes too late to have the smallest searches inlined.
        var input = whole
        var start_pos = _clamped(pos, len(whole))
        comptime if windowed:
            var w = _window(len(whole), pos, endpos)
            if start_pos > w[1]:
                return MatchResult[Self._num_slots].no_match()
            input = span_cut(whole, 0, w[1])
        comptime if Self._mid.byte_length() > 0:
            if start_pos == 0:
                var slots = Array[Int, Self._num_slots](fill=-1)
                var end = self._at_text_start(input, slots)
                if end >= 0:
                    return MatchResult[Self._num_slots](
                        matched=True, start=0, end=end, slots=slots^
                    )
                if end == -2:
                    return MatchResult[Self._num_slots].no_match()
            var mid = Regex[Self._mid, Self.flags]()
            var m = mid.search(input, start_pos)
            return MatchResult[Self._num_slots](
                matched=m.matched,
                start=m.start,
                end=m.end,
                slots=rebind_var[Array[Int, Self._num_slots]](m.slots.copy()),
            )
        elif Self._use_runs:
            comptime if Self._lengths[0] > 1:
                if len(input) - start_pos < Self._lengths[0]:
                    return MatchResult[Self._num_slots].no_match()
            comptime if _first_tells(Self._RUN_PLAN):
                var n = run_at_once[Self._RUN_PLAN](
                    input, Self._RUN_TABLES.ptr(), start_pos
                )
                if n > 0:
                    var rng = (start_pos, start_pos + n)
                    var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                    Self._run_slots(input, rng, slots)
                    return MatchResult[Self._num_slots](
                        matched=True, start=rng[0], end=rng[1], slots=slots^
                    )
            if self._run_absent(input, start_pos):
                return MatchResult[Self._num_slots].no_match()
            var rng: Tuple[Int, Int]
            comptime if Self._RUN_PLAN.left == RunEdge.lead:
                rng = self._run_first[start_only=False](input, start_pos)
            else:
                var cur = RunCursor()
                Self._run_start(input, start_pos, cur)
                rng = Self._run_step(input, start_pos, cur)
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            Self._run_slots(input, rng, slots)
            return MatchResult[Self._num_slots](
                matched=rng[0] >= 0, start=rng[0], end=rng[1], slots=slots^
            )
        elif Self._use_words:
            var gap = GapAt(Self._tracks_gap, True)
            return self._words_result(
                self._words_next(input, start_pos, Pointer(to=gap))
            )
        elif Self._whole_input:
            if start_pos > 0:
                return MatchResult[Self._num_slots].no_match()
            return self._match_in[ranged=False](input, 0)
        elif Self._bol_walk:
            if start_pos > 0:
                return MatchResult[Self._num_slots].no_match()
            return self._walk_result[anchored_end=False](input, 0)
        elif Self._by_window:
            var from_ = start_pos
            var at = -1
            var speculate = True
            var slots = Array[Int, Self._num_slots](fill=-1)
            var end = self._first_match(input, from_, at, speculate, slots)
            if likely(end >= 0):
                return MatchResult[Self._num_slots](
                    matched=True, start=from_, end=end, slots=slots^
                )
            if end == -1:
                return MatchResult[Self._num_slots].no_match()
            return self._search_far(input, from_, speculate, at)
        else:
            comptime if Self._lengths[0] > 0:
                if len(input) - start_pos < Self._lengths[0]:
                    return MatchResult[Self._num_slots].no_match()
            var at = -1
            if self._asked_absent(input, start_pos, at):
                return MatchResult[Self._num_slots].no_match()
            return self._search_lane(input, start_pos, True, at)

    @always_inline
    def _at_text_start[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        mut slots: Array[Int, Self._num_slots],
    ) -> Int:
        """The end of the match that takes the `^` arm of a pattern with a
        `_mid`, or of one that comes before it there, or -1. (The others are
        `_mid`'s own.) -2: a text that has no match at all, where the attempt
        would have been made."""
        comptime FB = start_arm_bytes(Self.nfa)
        if len(input) > 0 and not _sbt_first_byte_test[
            FB, _sbt_single_byte(FB)
        ](input.unsafe_get(0)):
            return -1
        comptime if bits_prob(bitcast[DType.uint64, 4](FB)) >= NEAR_COMMON:
            # (As `_near_eager`: most texts begin with such a byte.)
            if self._short_absent_from(input, 0):
                return -2
        comptime if Self._lengths[1] < 0:
            # An attempt may walk far before it misses what is not there; and
            # what is there lies in the match, if there is one here.
            if len(input) > NEAR_ASK_FIRST and self._required_byte_absent(
                input, 0
            ):
                return -2
        var budget = SBT_BUDGET
        var end = _sbt_try_match[
            pattern=Self._pat, state_idx=Self._start, num_slots=Self._num_slots
        ](
            input,
            0,
            slots,
            budget,
            memo_addr=0,
            stack_floor=sbt_stack_floor[Self._sbt_plan.needs_guard](
                self._stack_lo, self._stack_hi
            ),
            end_at=-1,
        )
        if budget < 0:
            var m = pike_run[Self._num_slots, Self._may_look](
                nfa_bytes[Self._pat](), input, 0
            )
            slots = m.slots.copy()
            return m.end
        return end

    @always_inline
    def _first_match[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        mut pos: Int,
        mut at: Int,
        mut speculate: Bool,
        mut slots: Array[Int, Self._num_slots],
    ) -> Int:
        """The end of the first match from `pos` on, which begins at the new
        `pos`, if it begins close by. -1: there is no match at all. -2: the
        lane is to go on from the new `pos`; `at` and `speculate` are for it.

        The first attempt is made at `pos` itself where its byte says that a
        match can begin there, for in a short text it often does. Behind it, or
        where there is nothing to begin with, the places come from a mask of
        the next 63 bytes. There is one call of the walk, so that it is inlined
        and its slots stay in registers."""
        var n = len(input)
        comptime LOW = Self._lengths[0]
        comptime BOL = Self._strategy.start_anchor == AnchorKind.bol
        comptime LINES = Self._strategy.start_anchor == AnchorKind.bol_multiline
        comptime FREE = _SbtSt[Self._pat, Self._start].info.free_search
        if n - pos < LOW:
            return -1
        comptime if BOL:
            if pos > 0:
                return -1
        # Is there but the attempt at the start itself (`stop` -1)? Where what
        # every match contains is far off it may go as far, and that is made
        # good by the one that succeeds.
        comptime ONCE = Self._window_blind or (
            FREE and Self._ask_kind != _Ask.nothing
        )
        # Attempts that may walk over the same bytes are few.
        comptime LINEAR = Self._attempts_linear or Self._lengths[1] >= 0
        comptime FEW = 2 * WINDOW_FAIL if LINEAR else 3 * WINDOW_FAIL // 2
        # Does one that failed say that the lane is the better bet? It goes to
        # the literal, or tests more of a place than the windows do.
        comptime HANDS = Self._use_rev_inner or (
            Self._use_plan and not Self._use_lf_lane
        )
        # How far to go: every attempt that fails brings the end nearer.
        var stop = pos + WINDOW_FAR
        var hit = self._first_byte_hit(input.unsafe_get(pos))
        var near = n - pos <= WINDOW_BYTES
        var begins = False
        if likely(near):
            begins = hit
            comptime if Self._window_asks:
                if self._window_absent(input, pos, hit):
                    return -1
        else:
            comptime if Self._ask_kind != _Ask.nothing:
                var q = self._ask_on(input, pos)
                if q[0] < 0 or n - q[0] < LOW:
                    return -1
                pos = q[0]
                at = q[1]
                hit = self._first_byte_hit(input.unsafe_get(pos))
            stop = pos + WINDOW_FAR
            comptime if not LINEAR:
                stop = pos + FEW
            elif LINES:
                # From line to line, for the lane has its table or the same
                # attempts.
                comptime if Self._use_rev_literal:
                    stop = pos + NEAR_REQUIRED
                else:
                    # (A plan is for longer texts.)
                    if not Self._use_plan or n - pos <= NEAR_REQUIRED // 2:
                        stop = Int.max // 2
            comptime if Self._window_blind:
                stop = -1
            elif Self._ask_kind != _Ask.nothing:
                if at - pos > Self._near_ahead:
                    # (A walk that goes so far is worth the lane's set-up.)
                    if not FREE or at - pos > NEAR_REQUIRED:
                        return -2
                    stop = -1
        var p = pos
        var more = UInt64(0)
        comptime if Self._use_word_start:
            hit = hit and not (p > 0 and is_word_byte(input.unsafe_get(p - 1)))
        comptime if LINES:
            hit = hit and (p == 0 or input.unsafe_get(p - 1) == CHAR_NEWLINE)
        if not hit:
            comptime if BOL:
                return -1
            comptime if ONCE:
                if stop < 0:
                    self._ask_passed(at, pos, p + 1)
                    pos = p + 1
                    return -2
            comptime if not Self._window_asks:
                # (Less than a window; most short texts have no match.)
                if near and self._short_absent_from(input, pos):
                    return -1
            comptime NEXT = not (
                LINES or HANDS or Self._use_word_start or Self._use_scan_filter
            )
            if (
                NEXT
                and not begins
                and n - p > LOW
                and self._first_byte_hit(input.unsafe_get(p + 1))
            ):
                # A search behind a match is at a blank more often than not.
                p += 1
            else:
                p = self._window_next(input, p, stop, False, more)
            # (Behind a scan that went far there are the same few attempts.)
            stop = max(stop, p + FEW)
        var loops = Self._Loops(Self._lf_loops and not FREE)
        while p >= 0:
            assume(p < n)
            comptime if not (
                LINEAR
                or Self._use_scan_filter
                or Self._ask_kind == _Ask.nothing
            ):
                # What was asked for is behind it: is there another?
                if unlikely(0 <= at < p):
                    p = -2 - p
                    break
            var end: Int
            comptime if FREE:
                var budget = Int.max
                end = _sbt_try_match[
                    pattern=Self._pat,
                    state_idx=Self._start,
                    num_slots=Self._num_slots,
                    alone=True,
                ](input, p, slots, budget, 0)
            else:
                var budget = LF_SBT_ATTEMPT_BUDGET
                end = self._sbt_match_at(input, p, slots, budget, loops)
            if likely(end >= 0):
                pos = p
                return end
            comptime if not FREE:
                if end == -2:
                    self._ask_passed(at, pos, p)
                    pos = p
                    speculate = False
                    return -2
            comptime if BOL:
                return -1
            elif HANDS:
                # (Its set-up is more than one or two last places to try.)
                if (
                    more <= 1
                    and not (near and Self._window_must.high >= 0 and p == pos)
                    or pop_count(more) > 3
                ):
                    p = -3 - p
                    break
            if more > 1:
                stop -= WINDOW_FAIL_NEXT if LINEAR else WINDOW_FAIL
                var step = count_trailing_zeros(more & ~UInt64(1))
                p += Int(step)
                more = ((more >> step) & ~UInt64(1)) | (more & 1)
                if n - p < LOW:
                    return -1
                if unlikely(p > stop):
                    p = -2 - p
                    break
            elif more == 1:
                return -1
            else:
                comptime if ONCE:
                    if stop < 0:
                        p = -3 - p
                        break
                stop -= WINDOW_FAIL
                p = self._window_next(input, p, stop, True, more)
        if p == -1:
            return -1
        p = -2 - p
        self._ask_passed(at, pos, p)
        pos = p
        return -2

    # Does the loop that every match begins with take all the bytes that a
    # match can begin with, and no others?
    comptime _lead_is_first = Self._lead_loop[0] and not (
        Self._lead_loop[1].ne(Self._first_byte_bitmap).reduce_or()
    )
    # Can a match begin at most bytes, with nothing to say which? The lane finds
    # the next place behind an attempt at the start then, but in a short text.
    comptime _window_blind = not (
        Self._near_eager
        or Self._window_must.there()
        or Self._window_run[1].reduce_or() != 0
        or Self._lead_loop[0]
        or Self._use_word_start
    ) and Self._strategy.start_anchor == AnchorKind.none
    # Is what every match contains asked for before the first attempt of a
    # short text? Not where few bytes can begin a match.
    comptime _window_asks = (
        Self._window_must.there() and (Self._short_asks or not Self._near_eager)
    )

    @always_inline
    def _window_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, mut hit: Bool) -> Bool:
        """Is what every match contains missing in the at most 63 bytes behind
        `pos`? `hit` is not, where the run that begins at `pos` does not end in
        a byte that a match can have there."""
        var w = TokWindow(len(input) - pos)
        w.base = pos
        var v = w.read(input)
        comptime if Self._window_run[1].reduce_or() != 0:
            comptime C = ByteSet(Self._window_run[0], 255)
            comptime E = ByteSet(Self._window_run[1], 255)
            var run = count_trailing_zeros(~v.fit(_set_bits[C](v.bytes)))
            hit = hit and (v.fit(_set_bits[E](v.bytes)) >> run) & 1 != 0
        comptime if Self._window_must.b.n == 0:
            if likely(v.short != 0):
                return _set_bits[Self._window_must.a](v.bytes) == 0
        return _probe_bits[Self._window_must](v) == 0

    @no_inline
    def _window_next[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        stop: Int,
        failed: Bool,
        mut more: UInt64,
    ) -> Int:
        """The next place behind `pos` where a match can begin; `failed`: an
        attempt at `pos` has. -1: there is none, and -2 - p: not in front of
        `p`, which is behind `stop`. It reads 63 bytes at a time. `more` (0 to
        begin with): the next places, as bits of the distance behind it, but
        for a pattern whose failed attempt rules some of them out. Bit 0 says
        that there is none behind them."""
        comptime EXITS = Self._window_run[1].reduce_or() != 0
        comptime LINES = Self._strategy.start_anchor == AnchorKind.bol_multiline
        comptime P = Self._window_must
        # Are the places tested in every window, and not in the last one only?
        comptime ALL = (
            P.there()
            and not EXITS
            and 0 <= P.high
            and P.high + P.span() <= WINDOW_BYTES // 2
        )
        var n = len(input)
        comptime if Self._use_scan_filter:
            # The scan for the literal is faster than the windows from the
            # second one on, and in a text that has bytes of it only. (It reads
            # the shortest ones byte by byte; and a window has all the places
            # of one byte, of which the first may well fail, unless the byte is
            # a match.)
            comptime PFX = Self._strategy.fprefix_len
            comptime FIRST = not LINES and (PFX != 1 or Self._lengths[0] == 1)
            if (
                n - pos > WINDOW_BYTES
                or comptime (FIRST)
                and not failed
                and (comptime (PFX == 0) or n - pos >= SHORT_MIN + PFX)
            ):
                var from_ = pos + 1
                comptime if Self._lead_loop[0] and not LINES:
                    if failed:
                        from_ = self._bt_fail_next(input, pos)
                var q = self._lf_candidate(input, n, from_)
                return q if q <= stop or not failed else -2 - q
        elif LINES:
            # Nor is there more than one line start in most windows.
            if n - pos > WINDOW_BYTES:
                # (No look behind `stop`: most lines may have no such byte.)
                var cut = min(n, max(pos, stop) + 1)
                var q = self._lf_candidate(
                    span_cut(input, 0, cut), cut, pos + 1
                )
                if cut < n and not 0 <= q < cut:
                    return -2 - cut
                return q if n - q >= Self._lengths[0] else -1
        # (`pos` itself is not one, and is seen for the run it lies in.)
        var old = UInt64(1)
        var again = failed
        var base = pos
        var far = stop
        while True:
            var w = TokWindow(n - base)
            w.base = base
            var v = w.read(input)
            var starts: UInt64
            comptime if Self._window_head.there():
                starts = _probe_bits[Self._window_head](v)
            else:
                comptime F = ByteSet(
                    bitcast[DType.uint64, 4](Self._first_byte_bitmap), 255
                )
                starts = v.fit(_set_bits[F](v.bytes))
            var last = n - base <= WINDOW_BYTES
            if last and starts == 0:
                return -1
            var step = WINDOW_BYTES - Self._window_head.span()
            # (Most windows of a text without a match have none.)
            if starts != 0:
                starts &= ~old
                comptime if LINES:
                    comptime NL = ByteSet(bits_of([Int(CHAR_NEWLINE)]), 255)
                    starts &= (v.fit(_set_bits[NL](v.bytes)) << 1) | UInt64(
                        base == 0 or input.unsafe_get(base - 1) == CHAR_NEWLINE
                    )
                comptime if Self._lead_loop[0] and not LINES:
                    # The rest of the run that the attempt began in fails too.
                    comptime L = ByteSet(
                        bitcast[DType.uint64, 4](Self._lead_loop[1]), 255
                    )
                    var lead = (starts | old) if Self._lead_is_first else v.fit(
                        _set_bits[L](v.bytes)
                    )
                    if again:
                        starts &= (lead + old) | ~lead
                        if unlikely((lead + 1) >> WINDOW_BYTES != 0):
                            # It goes on behind the window: past all of it.
                            var q = self._lf_retry_candidate(input, pos)
                            if q < 0 or n - q < Self._lengths[0]:
                                return -1
                            return -2 - q
                comptime if ALL:
                    if not last:
                        # What is behind them is in the next window.
                        step -= P.high + P.span()
                        starts &= ~(~UInt64(0) << UInt64(step))
                # (One place is tried as fast as it is ruled out.)
                if starts & (starts - 1) != 0:
                    comptime if Self._use_word_start:
                        comptime W = ByteSet(WORD_BITS, 255)
                        starts &= ~(
                            (v.fit(_set_bits[W](v.bytes)) << 1)
                            | UInt64(
                                base > 0
                                and is_word_byte(input.unsafe_get(base - 1))
                            )
                        )
                    comptime if P.there():
                        if last or ALL:
                            # None behind the last place of what every match
                            # contains, nor further in front of one than a match
                            # can begin.
                            var must = _probe_bits[P](v)
                            if last and must == 0:
                                return -1
                            comptime if P.high < 0:
                                starts &= ~UInt64(0) >> count_leading_zeros(
                                    must
                                )
                            else:
                                must >>= UInt64(P.low)
                                comptime for i in range(6):
                                    # (1, 2, 4 ... more places, then the rest.)
                                    comptime GOT = (1 << i) - 1
                                    comptime REST = P.high - P.low - GOT
                                    comptime if REST > 0:
                                        must |= must >> UInt64(
                                            min(GOT + 1, REST)
                                        )
                                starts &= must
                comptime if EXITS:
                    comptime C = ByteSet(Self._window_run[0], 255)
                    comptime E = ByteSet(Self._window_run[1], 255)
                    if starts & (starts - 1) != 0 or starts == 0:
                        var run = v.fit(_set_bits[C](v.bytes))
                        var ends = (run << 1) & v.fit(_set_bits[E](v.bytes))
                        # The run that this window ends in is the next one's
                        # first, unless it is all there is in this one.
                        var open = Int(count_leading_zeros(~(run << 1)))
                        if open == WINDOW_BYTES and not last:
                            return -2 - base - Int(base == pos)
                        step -= open
                        var all = starts
                        starts = 0
                        while ends != 0:
                            # The places in the run in front of the first one.
                            var below = (ends - 1) & ~ends
                            var front = 64 - count_leading_zeros(~run & below)
                            starts = all & below & (~UInt64(0) << front)
                            if starts != 0:
                                break
                            ends &= ends - 1
                if starts != 0:
                    var first = count_trailing_zeros(starts)
                    var p = base + Int(first)
                    if n - p < Self._lengths[0]:
                        return -1
                    comptime if not Self._lead_loop[0]:
                        more = (starts >> first) & ~UInt64(1)
                    comptime if not EXITS:
                        if last and (
                            not Self._lead_loop[0] or starts & (starts - 1) == 0
                        ):
                            more |= 1
                    return p if p <= far else -2 - p
            elif base == pos and not last:
                # Not one byte that a match can begin with: on to the next, and
                # a window from there.
                comptime if Self._strategy.first_byte_useful:
                    base = self._bt_first_byte(input, n, base + step)
                    if n - base < Self._lengths[0]:
                        return -1
                    old = 0
                    far = max(far, base + WINDOW_BYTES - 1)
                    continue
            old = 0
            again = False
            if last:
                return -1
            base += step
            comptime if LINES:
                # (The line that a window ends in may begin with the next.)
                if input.unsafe_get(base - 1) != CHAR_NEWLINE:
                    base = _line_start_after[crlf=False](input, base)
                if base < 0 or n - base < Self._lengths[0]:
                    return -1
            if base > far:
                return -2 - base

    @no_inline
    def _search_far[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        start_pos: Int,
        speculate: Bool,
        known: Int,
    ) -> MatchResult[Self._num_slots]:
        """`_search_lane` out of line, for what `_near_match` left."""
        var from_ = start_pos
        var at = known
        if self._passed_absent(input, from_, at):
            return MatchResult[Self._num_slots].no_match()
        return self._search_lane(input, from_, speculate, at)

    @always_inline
    def _search_lane[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        start_pos: Int,
        speculate: Bool,
        known: Int,
    ) -> MatchResult[Self._num_slots]:
        """search() from `start_pos` on the pattern's engine, behind `_ask`,
        which found its thing at `known`. `speculate`: `_LFWalk`'s flag."""
        comptime if Self._strategy.use_simd_literal:
            var lit = self._simd_lit
            var at = self._lit_find(input, lit, start_pos)
            if at < 0:
                return MatchResult[Self._num_slots].no_match()
            return Self._span_result(at, at + Self._strategy.prefix_len)
        elif Self._use_lf_lane:
            # The same two-line prologue opens every leftmost-first lane
            # verb: the walk's state lives in the verb's frame and the
            # walk carries a pointer to it — see `_LFWalk`'s docstring
            # for why it is shaped this way.
            var pike = Self._Pike(
                Self._lf_loops,
                Self._tracks_gap,
                Self._use_plan,
            )
            var walk = _LFWalk(Pointer(to=pike))
            walk.speculate = speculate
            comptime if Self._use_plan:
                pike.gap.known = start_pos
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var rng = self._lf_next_match(
                input,
                start_pos,
                walk,
                slots,
                fill=True,
                lit_hint=Self._hint(known),
            )
            comptime if Self._refuses and Self.nfa.has_word_boundary:
                rng = self._lf_unrefused(input, start_pos, rng, walk, slots)
            if rng[0] < 0:
                return MatchResult[Self._num_slots].no_match()
            return MatchResult[Self._num_slots](
                matched=True, start=rng[0], end=rng[1], slots=slots^
            )
        elif Self._strategy.use_teddy:
            var rng = self._teddy_next(input, start_pos)
            if rng[0] < 0:
                return MatchResult[Self._num_slots].no_match()
            return Self._span_result(rng[0], rng[1])
        else:
            # `else`, not a trailing fallthrough: a bare block after the
            # comptime if/elif chain elaborates even for patterns whose
            # arm returned above (see match()).
            try:
                return self._search_impl(input, start_pos, known)
            except EngineGaveUp:
                # See match(): dead under `_never_raises`, gated so
                # the Pike VM is not elaborated into its binary.
                comptime if Self._never_raises:
                    assert False, "a walk without a budget raised"
                    return MatchResult[Self._num_slots].no_match()
                else:
                    comptime if Self._use_bt_far:
                        var far_at = FAR_NOW
                        var at = self._bt_far(input, start_pos, far_at)
                        if at < 0:
                            return MatchResult[Self._num_slots].no_match()
                        try:
                            if far_at != FAR_GONE:
                                return self._search_general(
                                    input, len(input), at
                                )
                        except EngineGaveUp:
                            pass
                    return self._pike_search(input, start_pos)

    def _search_impl[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], start_pos: Int, known: Int
    ) raises EngineGaveUp -> MatchResult[Self._num_slots]:
        """search() on the backtracker lane. `known`: see `_search_lane`."""
        comptime if Self._bt_by_line:
            var sbt_memo = SbtMemo()
            var sbt_loops = Self._Loops()
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var rng = self._bt_next_bol[filtered=True](
                input, start_pos, slots, sbt_memo, sbt_loops
            )
            return MatchResult[Self._num_slots](
                matched=rng[0] >= 0, start=rng[0], end=rng[1], slots=slots^
            )
        else:
            return self._search_general(input, len(input), start_pos, known)

    def _search_general[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        input_len: Int,
        start_pos: Int,
        known: Int = -1,
    ) raises EngineGaveUp -> MatchResult[Self._num_slots]:
        """search() on the backtracker for a pattern that may start
        anywhere: the SIMD prefix scan or first-byte class proposes, the
        backtracker decides."""
        # One (state, pos) memo for this whole walk — see _sbt_run.
        var sbt_memo = SbtMemo()
        var sbt_loops = Self._Loops()
        var gap = GapAt(Self._use_plan or Self._use_end, True)
        comptime if Self._use_plan:
            gap.known = known
        var pos = start_pos
        var far_at = 0
        while pos <= input_len:
            pos = self._bt_next(input, input_len, pos, gap, far_at)
            if pos < 0:
                return MatchResult[Self._num_slots].no_match()
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var end = self._bt_at(input, pos, slots, sbt_memo, sbt_loops)
            comptime if Self._refuses:
                if end == pos and Self._refused(input, pos, start_pos):
                    pos += 1
                    continue
            if end >= 0:
                return MatchResult[Self._num_slots](
                    matched=True, start=pos, end=end, slots=slots^
                )
            pos = self._bt_failed(input, pos, far_at, sbt_loops)
        return MatchResult[Self._num_slots].no_match()

    @always_inline
    def _bt_next_bol[
        origin: Origin, //, filtered: Bool, limited: Bool = False
    ](
        mut self,
        input: Span[Byte, origin],
        start_pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut sbt_memo: SbtMemo,
        mut sbt_loops: Self._Loops,
        steps_addr: Int = 0,
    ) raises EngineGaveUp -> Tuple[Int, Int]:
        """The leftmost-first match starting at or after `start_pos` of a
        `^`, `(?m)^` or `(?mR)^` pattern on the backtracker lane, as
        (start, end) with its `slots`, or (-1, -1) with every slot -1.
        `slots` are all -1 on entry, and a failed attempt leaves them so.
        `sbt_memo` belongs to one input: the caller keeps it for the whole
        walk (see _sbt_run).

        `filtered` puts the literal scan in front of each line start: one
        jump over the lines without the literal, but a second scan per
        line where every line has it (1.8x on such a findall that finds
        nothing). search() asks for it, the list verbs do not."""
        var input_len = len(input)

        # BOL anchor: only try position 0
        comptime if Self._strategy.start_anchor == AnchorKind.bol:
            if start_pos > 0:
                return (-1, -1)
            var end = self._bt[limited=limited](
                input, 0, slots, sbt_memo, sbt_loops, steps_addr=steps_addr
            )
            return (min(end, 0), end)

        # `(?m)^`: skip to line starts. When `post_leading_anchor_start` is
        # set, the loop verifies the condition externally and enters the
        # backtracker at the post-anchor state, eliminating one NFA state
        # transition per attempt.
        else:
            # Selecting the entry state must happen at compile time so the
            # backtracker is specialized to it.
            comptime entry_state = Self._strategy.post_leading_anchor_start if Self._strategy.post_leading_anchor_start >= 0 else Self._start
            comptime skip_anchor = Self._strategy.post_leading_anchor_start >= 0
            comptime crlf = Self._strategy.start_anchor == AnchorKind.bol_crlf
            var pos = start_pos
            # Attempts that failed since the last scan for a byte that the
            # lookaheads ask for and that gained nothing.
            var tries = 0
            while pos <= input_len:
                comptime if filtered and Self._use_scan_filter:
                    pos = self._scan_candidate(input, input_len, pos)
                    if pos < 0:
                        return (-1, -1)
                elif crlf and Self._use_bt_window:
                    # No other lane has this pattern's literal.
                    var none = 0
                    pos = self._bt_candidate(input, input_len, pos, none)
                    if pos < 0:
                        return (-1, -1)
                comptime if skip_anchor:
                    # Verify the line start here so the engine can skip the
                    # leading ANCHOR state. pos==0 always satisfies it;
                    # otherwise the preceding byte must be a newline.
                    var at_start: Bool
                    comptime if crlf:
                        at_start = is_crlf_line_start(input, input_len, pos)
                    else:
                        at_start = (
                            pos == 0
                            or input.unsafe_get(pos - 1) == CHAR_NEWLINE
                        )
                    if not at_start:
                        pos = _line_start_after[crlf=crlf](input, pos)
                        if pos < 0:
                            break
                        continue
                comptime if (
                    crlf
                    and Self._strategy.first_byte_useful
                    and not Self._use_bt_window
                ):
                    # A run of lines that cannot start a match, blank ones
                    # say, is crossed in one scan.
                    if pos < input_len and not self._first_byte_hit(
                        input.unsafe_get(pos)
                    ):
                        pos = self._next_candidate_pos(input, input_len, pos)
                        continue
                var end = self._bt[state_idx=entry_state, limited=limited](
                    input,
                    pos,
                    slots,
                    sbt_memo,
                    sbt_loops,
                    steps_addr=steps_addr,
                )
                if end >= 0:
                    return (pos, end)
                pos = _line_start_after[crlf=crlf](input, pos)
                if pos < 0:
                    break
                comptime if (
                    Self._strategy.start_anchor == AnchorKind.bol_multiline
                    and HAS_FAST_BYTE_SHUFFLE
                ):
                    # On to a line that has what the lookaheads ask for.
                    comptime NEEDS = line_needs(Self.nfa)
                    tries += 1
                    if tries <= LINE_TRIES:
                        continue
                    var line = pos
                    comptime for i in range(LINE_NEEDS):
                        comptime if NEEDS[i].ne(0).reduce_or():
                            # (One of them has moved on: an attempt there
                            # comes first.)
                            if pos == line:
                                pos = _line_with[NEEDS[i]](input, pos)
                                if pos < 0:
                                    return (-1, -1)
                    if pos == line:
                        tries = 0
            return (-1, -1)

    @always_inline
    @staticmethod
    def _span_result(start: Int, end: Int) -> MatchResult[Self._num_slots]:
        """A MatchResult carrying only a span (capture-free lanes)."""
        return MatchResult[Self._num_slots](
            matched=True,
            start=start,
            end=end,
            slots=Array[Int, Self._num_slots](fill=-1),
        )

    # --- The iteration every verb but match() and search() runs ----------

    @always_inline
    def _teddy_next[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start_pos: Int) -> Tuple[Int, Int]:
        """The leftmost-first match starting at or after `start_pos` of an
        alternation of literals, or (-1, -1)."""
        comptime if Self._use_scan_filter:
            var input_len = len(input)
            var pos = start_pos
            while pos <= input_len:
                pos = self._scan_candidate(input, input_len, pos)
                if pos < 0:
                    break
                var end = teddy_match_at[alt=Self._lit_alt_rt](input, pos)
                if end >= 0:
                    return (pos, end)
                pos = _scan_bump[Self._scan_step](input, pos)
            return (-1, -1)
        else:
            return teddy_search_forward[alt=Self._lit_alt_rt](input, start_pos)

    @always_inline
    def _each_match[
        origin: Origin,
        //,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
        limited: Bool = False,
        ends_only: Bool = False,
    ](
        mut self,
        input: Span[Byte, origin],
        start: Int,
        fill: Bool,
        f: F,
        steps_addr: Int = 0,
    ):
        """Calls `f(start, end, slots)` for every non-overlapping match
        that starts at or after `start`, left to right, until there is
        none or `f` returns False. The one copy of the lanes' iteration
        loops: finditer, spans, findall, replace and split differ only in
        `f`. Always inlined, `f` with it, so each verb compiles to the
        loop it would have written by hand.

        `slots` are the capture slots, -1 where a group did not
        participate — and everywhere when `fill` is False, which spares
        the leftmost-first lane its span confirm.

        `pos` and `behind` are the whole state between two matches: where
        the next one may start, and where the last one ended (-1 before
        the first). After an empty match `pos` is one position on (one
        character in UTF-8 mode), and the byte in between belongs to the
        text between the matches. An empty match AT `behind` is not one of
        the list: the search goes on one position later, and finds nothing
        else that starts there, not even a match of lower priority (`|x`).
        The same goes for an empty match inside a character (`_refused`).
        Both are Rust's rules. An engine that gives up half-way hands
        `pos` and `behind` to the Pike VM, with everything `f` has seen so
        far still standing.

        With `ends_only` `f` reads neither its start nor its slots, and
        gets no true ones where they cost a walk of their own.

        `limited` and `steps_addr`: see `_try_steps`."""
        var input_len = len(input)
        # (The loops ask as well: most short texts end with their match, and
        # what the lanes set up for the next one costs more than the test.)
        comptime LEAST = max(Self._lengths[0], 0)
        comptime if LEAST > 0:
            if input_len - start < LEAST:
                return
        var pos = start
        var at = -1
        comptime if Self._use_runs:
            if start > input_len:
                return
            if self._run_absent(input, pos):
                return
        else:
            if start > input_len:
                return
            comptime if not Self._one_match:
                if self._listed_absent(input, pos, at):
                    return
        comptime if Self._one_match and not limited:
            if start == 0:
                var m = self._search_in[False](input, 0, Int.max)
                if m.matched:
                    _ = f(m.start, m.end, m.slots.copy())
            return
        var behind = -1
        var quiet = -1
        comptime if Self._each_mid and not limited:
            if start == 0:
                var slots = Array[Int, Self._num_slots](fill=-1)
                var end = self._at_text_start(input, slots)
                if end >= 0:
                    if not f(0, end, slots^):
                        return
                    pos = max(end, 1)
                elif end == -2:
                    return

            comptime M = Regex[Self._mid, Self.flags]

            @always_inline
            def tell(
                start: Int, end: Int, var slots: Array[Int, M._num_slots]
            ) {imm f} -> Bool:
                return f(
                    start, end, rebind_var[Array[Int, Self._num_slots]](slots^)
                )

            var mid = M()
            mid._each_match[ends_only=ends_only](input, pos, fill, tell)
            return
        elif Self._use_runs:
            var cur = RunCursor()
            Self._run_start(input, pos, cur)
            while True:
                var rng = Self._run_step(input, pos, cur)
                if rng[0] < 0:
                    return
                pos = rng[1]
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                Self._run_slots(input, rng, slots)
                if not f(rng[0], rng[1], slots^):
                    return
        elif Self._use_words:
            var gap = GapAt(Self._tracks_gap, True)
            while True:
                var rng = self._words_next(input, pos, Pointer(to=gap))
                if rng[0] < 0:
                    return
                pos = rng[1]
                if not f(rng[0], pos, Self._words_slots(rng)):
                    return
        elif Self._whole_input:
            if start == 0:
                var m = self._match_in[ranged=False, limited=limited](
                    input, 0, steps_addr
                )
                if m.matched:
                    _ = f(0, m.end, m.slots.copy())
        elif Self._strategy.use_simd_literal:
            var lit = self._simd_lit
            while True:
                pos = self._lit_find(input, lit, pos)
                if pos < 0:
                    return
                var at = pos
                pos += Self._strategy.prefix_len
                if not f(at, pos, Array[Int, Self._num_slots](fill=-1)):
                    return
        elif Self._use_lf_lane:
            # Per-walk state in this frame, see `_LFWalk`.
            var pike = Self._Pike(
                Self._lf_loops,
                Self._tracks_gap,
                Self._use_plan,
            )
            var walk = _LFWalk(Pointer(to=pike))
            comptime if ends_only and not Self._can_be_empty:
                walk.starts = False
            comptime if Self._use_plan:
                pike.gap.known = pos
            var near = Self._near_gate(input_len - pos, at - pos)
            var tok = TokWindow(input_len - pos)
            at = Self._hint(at)
            var far: Self._Ahead if Self._ahead else NoneType
            comptime if Self._ahead:
                comptime COUNTS = ends_only and not Self._can_be_empty
                far = Self._Ahead(AHEAD_COUNT_FIRST if COUNTS else AHEAD_FIRST)
            else:
                far = None
            while input_len - pos >= LEAST:
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                var rng = (-1, -1)
                comptime if Self._EMPTY_RUN[0]:
                    # (Not a call of `f` here: a second one takes code out of
                    # line that the first has in line.)
                    if pos < quiet:
                        rng = (pos, pos)
                        tok.leave()
                comptime if Self._ahead:
                    if rng[0] < 0 and far.asked():
                        at = -1
                        tok.leave()
                        comptime if ends_only and not Self._can_be_empty:
                            var r = self._ahead_walk[True](input, pos, far)
                            if r[1] == AHEAD_LATER:
                                continue
                            var go = r[1] >= 0
                            for _ in range(r[0]):
                                go = f(pos, r[1], slots.copy()) and go
                            if not go:
                                return
                            pos = r[1]
                            continue
                        # (Not `walk`, which would then live in memory.)
                        rng = self._ahead_next(
                            input, pos, far, slots, Pointer(to=pike), fill
                        )
                        if rng[0] < 0:
                            if rng[0] == AHEAD_LATER:
                                continue
                            return
                comptime if Self._TOK.ok:
                    if rng[0] < 0:
                        var since = pos
                        rng = self._tok_next(input, pos, tok, near, slots)
                        if pos > input_len:
                            return
                        if pos != since:
                            at = -1
                comptime if Self._near_walks:
                    # As in `_lf_next_match`: without slots to fill, only
                    # attempts that are a cheap bet.
                    if (
                        walk.speculate
                        and rng[0] < 0
                        and (fill or Self._attempts_linear)
                        and (Self._TOK.ok or near.asked())
                    ):
                        rng = self._near_match(
                            input, pos, slots, pike.loops, walk.speculate, at
                        )
                        comptime if not Self._TOK.ok:
                            near.answer(rng[0] >= 0)
                        if pos > input_len:
                            return
                elif Self._near_behind:
                    if walk.speculate and rng[0] < 0 and near.asked():
                        var before = pos
                        rng = self._near_token(
                            input,
                            pos,
                            slots,
                            pike.loops,
                            walk.speculate,
                            near,
                        )
                        if pos != before:
                            at = -1
                if rng[0] < 0:
                    rng = self._lf_next_match(
                        input, pos, walk, slots, fill=fill, lit_hint=at
                    )
                at = -1
                if rng[0] < 0:
                    return
                comptime if Self._EMPTY_RUN[0]:
                    if (
                        rng[0] == rng[1]
                        and rng[0] % QUIET_STEP == 0
                        and rng[0] >= quiet
                    ):
                        quiet = _quiet_until[Self._EMPTY_RUN[1]](input, rng[0])
                if Self._skip_empty(
                    input, rng[0] == rng[1], rng[1], pos, behind, start
                ):
                    continue
                if not f(rng[0], rng[1], slots^):
                    return
                pos = Self._go_on(input, rng[0], rng[1])
        elif Self._strategy.use_teddy:
            while input_len - pos >= LEAST:
                var rng = self._teddy_next(input, pos)
                if rng[0] < 0:
                    return
                if Self._skip_empty(
                    input, rng[0] == rng[1], rng[1], pos, behind, start
                ):
                    continue
                if not f(rng[0], rng[1], Array[Int, Self._num_slots](fill=-1)):
                    return
                pos = Self._go_on(input, rng[0], rng[1])
        else:
            # `else`, not a trailing fallthrough (see match()).
            #
            # One (state, pos) memo for this whole walk — see _sbt_run.
            var sbt_memo = SbtMemo()
            var sbt_loops = Self._Loops()
            var far_at = 0
            comptime if limited and Self._use_bt_far:
                # Its steps are not counted.
                far_at = FAR_OFF
            var gap = GapAt(Self._use_plan or Self._use_end, True)
            comptime if Self._use_plan:
                gap.known = at
            var near = Self._near_gate(input_len - pos, at - pos)
            var tok = TokWindow(input_len - pos)
            try:
                while input_len - pos >= LEAST:
                    var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                    var end = -1
                    var token = -1
                    comptime if Self._EMPTY_RUN[0]:
                        if pos < quiet:
                            token = pos
                            end = pos
                            tok.leave()
                    comptime if Self._TOK.ok and not limited:
                        if token < 0:
                            var rng = self._tok_next(
                                input, pos, tok, near, slots
                            )
                            if pos > input_len:
                                return
                            token = rng[0]
                            end = rng[1]
                    if token >= 0:
                        pos = token
                    else:
                        comptime if Self._bt_by_line:
                            var rng = self._bt_next_bol[
                                filtered=False, limited=limited
                            ](
                                input,
                                pos,
                                slots,
                                sbt_memo,
                                sbt_loops,
                                steps_addr,
                            )
                            if rng[0] < 0:
                                return
                            pos = rng[0]
                            end = rng[1]
                        else:
                            # `_search_general`'s loop, folded into this one:
                            # as a step returning a tuple it cost 5-10% on
                            # short inputs.
                            pos = self._bt_next[True](
                                input, input_len, pos, gap, far_at
                            )
                            if pos < 0:
                                return
                            end = self._bt_at[limited=limited](
                                input,
                                pos,
                                slots,
                                sbt_memo,
                                sbt_loops,
                                steps_addr=steps_addr,
                            )
                            if end < 0:
                                pos = self._bt_failed(
                                    input, pos, far_at, sbt_loops
                                )
                                continue
                            comptime if Self._use_plan:
                                gap.matched()
                    comptime if Self._EMPTY_RUN[0]:
                        if (
                            end == pos
                            and pos % QUIET_STEP == 0
                            and pos >= quiet
                        ):
                            quiet = _quiet_until[Self._EMPTY_RUN[1]](input, pos)
                    if Self._skip_empty(
                        input, end == pos, end, pos, behind, start
                    ):
                        continue
                    if not f(pos, end, slots^):
                        return
                    pos = Self._go_on(input, pos, end)
            except EngineGaveUp:
                # See match(): dead under `_never_raises`, gated so
                # the Pike VM is not elaborated into its binary.
                comptime if limited:
                    # `step_limit`: the counter says so to the verb.
                    pass
                elif Self._never_raises:
                    assert False, "a walk without a budget raised"
                elif Self._use_bt_far:
                    self._far_each(input, pos, f, start)
                else:
                    self._pike_each(input, pos, f, start, behind == pos)

    def _far_each[
        origin: Origin,
        //,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
    ](mut self, input: Span[Byte, origin], start: Int, f: F, first: Int):
        """The rest of `_each_match` from `start` on after the backtracker
        gave up: once more with `_bt_far` in front of it, and the Pike VM if
        it gives up again."""
        var memo = SbtMemo()
        var loops = Self._Loops()
        var far_at = FAR_NOW
        var pos = start
        try:
            while pos <= len(input):
                pos = self._bt_candidate(input, len(input), pos, far_at)
                if pos < 0:
                    return
                if far_at == FAR_GONE:
                    break
                var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
                var end = self._bt(input, pos, slots, memo, loops)
                if end < 0:
                    pos = self._bt_failed(input, pos, far_at, loops)
                    continue
                if not f(pos, end, slots^):
                    return
                pos = end
        except EngineGaveUp:
            pass
        self._pike_each(input, pos, f, first, False)

    @staticmethod
    @always_inline
    def _run_start(input: Span[Byte, _], start: Int, mut cur: RunCursor):
        """Puts `cur` where a search of the class-run lane starts."""
        cur.start[Self._RUN_PLAN, Self._RUN_FRONT](
            input, Self._RUN_TABLES.ptr(), start
        )

    @no_inline
    def _run_first[
        origin: Origin, //, start_only: Bool
    ](self, input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
        """The first match from `start` on, out of line: a text without the
        byte in front of the run has its answer before this frame."""
        var cur = RunCursor()
        Self._run_start(input, start, cur)
        return Self._run_step[start_only=start_only](input, start, cur)

    @staticmethod
    @always_inline
    def _run_step[
        start_only: Bool = False
    ](input: Span[Byte, _], pos: Int, mut cur: RunCursor) -> Tuple[Int, Int]:
        """The next match of the class-run lane, or (-1, -1)."""
        return run_next[Self._RUN_PLAN, start_only, Self._RUN_FRONT](
            input, Self._RUN_TABLES.ptr(), pos, cur
        )

    @staticmethod
    @always_inline
    def _run_slots(
        input: Span[Byte, _],
        rng: Tuple[Int, Int],
        mut slots: Array[Int, Self._num_slots],
    ):
        """The groups of a class-run pattern hold the whole match, or what
        lies between its first and its last byte."""
        comptime for g in range(Self._group_count):
            comptime INNER = (Self._RUN_PLAN.inner >> g) & 1
            slots.unsafe_get(2 * g) = rng[0]
            slots.unsafe_get(2 * g + 1) = rng[1]
            comptime if INNER == 1:
                if rng[0] >= 0:
                    var first = rng[0] + 1
                    comptime if Self._RUN_PLAN.front_at >= 0:
                        while input.unsafe_get(first) & 0xC0 == 0x80:
                            first += 1
                    slots.unsafe_get(2 * g) = first
                    slots.unsafe_get(2 * g + 1) = rng[1] - Int(
                        Self._RUN_PLAN.boxed
                    )

    @staticmethod
    @always_inline
    def _go_on(input: Span[Byte, _], start: Int, end: Int) -> Int:
        """Where the search behind a match begins (`_each_match`)."""
        comptime if Self._can_be_empty:
            if end > start:
                return end
            return _scan_bump[Self._scan_step](input, start)
        else:
            return end

    @staticmethod
    @always_inline
    def _skip_empty[
        origin: Origin, //
    ](
        input: Span[Byte, origin],
        empty: Bool,
        end: Int,
        mut pos: Int,
        mut behind: Int,
        first: Int,
    ) -> Bool:
        """Is the match found, ending at `end`, an empty one right behind
        the last match, or `_refused`? Then `pos` moves on past it;
        otherwise it is the last match from now on. No code at all for a
        pattern that cannot match empty. See `_each_match`."""
        comptime if Self._refuses:
            if empty and Self._refused(input, end, first):
                pos = end + 1
                return True
        comptime if Self._can_be_empty:
            if end == behind:
                # No match starts before `behind`, so this one is empty.
                pos = _scan_bump[Self._scan_step](input, end)
                return True
            behind = end
        return False

    @staticmethod
    @always_inline
    def _refused[
        origin: Origin, //
    ](input: Span[Byte, origin], at: Int, first: Int) -> Bool:
        """Is an empty match at `at` no match, because it is inside a
        character (`inside_char`, utf8.mojo)? One at `first`, the start the
        caller passed, always counts.

        Only patterns with a byte part ask (`_refuses`): the others never
        try a start there. The rule is Rust's (`utf8_empty`, and its `&str`
        API): a start whose PREFERRED match is empty is skipped altogether,
        so `(?u)(?:|(?-u:\\xa9))` finds nothing inside `é`, while
        `(?u)(?:(?-u:\\xa9)|)` finds its second byte. Every engine follows
        it: the verbs' loops, `_search_general` and the Pike VM."""
        return at != first and inside_char(input, at)

    def is_match(mut self, input: String, pos: Int = 0) -> Bool:
        """Is there a match anywhere in the window? `search(...).matched`,
        without the work that only the match's position needs: no start,
        no capture slots, and no walk to the END search() would report.
        The scan stops at the first byte at which some match is complete,
        so `ERROR.*` reads five bytes of a match and not its whole line.

        Three kinds of pattern answer from the match search() finds, end
        included. Those that need the backtracker because of a lookaround
        or a backreference; `(?m)^` patterns on that lane; and those where
        a loop comes before the last byte a match needs, which on the
        backtracker is walked as search() walks it."""
        return self._is_match_in[False](input.as_bytes(), pos, Int.max)

    def is_match[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int = 0) -> Bool:
        """`is_match` over a byte span."""
        return self._is_match_in[False](input, pos, Int.max)

    def is_match(mut self, input: String, pos: Int, endpos: Int) -> Bool:
        """`is_match` in a window of the input (see `search`)."""
        return self._is_match_in[True](input.as_bytes(), pos, endpos)

    def is_match[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> Bool:
        """`is_match` in a window of a byte span."""
        return self._is_match_in[True](input, pos, endpos)

    @always_inline
    def _is_match_in[
        origin: Origin, //, windowed: Bool
    ](mut self, whole: Span[Byte, origin], pos: Int, endpos: Int) -> Bool:
        var input = whole
        var start = _clamped(pos, len(whole))
        comptime if windowed:
            var w = _window(len(whole), pos, endpos)
            if start > w[1]:
                return False
            input = span_cut(whole, 0, w[1])
        comptime if Self._lengths[0] > 0:
            if len(input) - start < Self._lengths[0]:
                return False
        comptime if Self._mid.byte_length() > 0 and not Self._can_be_empty:
            if start == 0:
                var slots = Array[Int, Self._num_slots](fill=-1)
                var end = self._at_text_start(input, slots)
                if end != -1:
                    return end >= 0
            var mid = Regex[Self._mid, Self.flags]()
            return mid.is_match(input, start)
        elif Self._use_runs:
            if run_at_once[Self._RUN_PLAN](
                input, Self._RUN_TABLES.ptr(), start
            ):
                return True
            if self._run_absent(input, start):
                return False
            comptime if (
                Self._RUN_PLAN.left == RunEdge.lead
                and Self._RUN_PLAN.front_at < 0
            ):
                return (
                    run_at_once[Self._RUN_PLAN, behind=True](
                        input, Self._RUN_TABLES.ptr(), start + 1
                    )
                    > 0
                    or self._run_first[start_only=True](input, start)[0] >= 0
                )
            var cur = RunCursor()
            Self._run_start(input, start, cur)
            return Self._run_step[start_only=True](input, start, cur)[0] >= 0
        elif Self._use_words:
            var gap = GapAt(Self._tracks_gap, True)
            return self._words_next(input, start, Pointer(to=gap))[0] >= 0
        elif Self._whole_input:
            if start > 0:
                return False
            comptime if (
                Self._use_dfa_span
                and not _SbtSt[Self._pat, Self._start].info.one_way
            ):
                # Where the backtracker has choices to come back to, the
                # table walk without slots is the shorter one.
                return self._match_fits(input, 0) and self._lf_is_match(
                    input, 0
                )
            else:
                return self._match_in[ranged=False](input, 0).matched
        elif Self._bol_walk and (
            Self._im_plan[1] >= 0
            or not (Self._im_plan[0] and Self._use_lf_lane)
        ):
            if start > 0:
                return False
            # No further than a verdict needs (`_exists_plan`): `^foo.*` has
            # its answer after three bytes.
            comptime if Self._im_plan[1] >= 0 and not Self._refuses:
                input = span_cut(input, 0, min(len(input), Self._im_plan[1]))
            return self._walk_result[anchored_end=False](input, 0).matched
        elif Self._strategy.use_simd_literal:
            return self._lit_find(input, self._simd_lit, start) >= 0
        elif Self._use_lf_lane:
            # Not where a match may end in a loop: the attempt would walk it.
            # Nor for the one attempt of a `^` pattern that has choices to
            # come back to, which is no shorter than the table walk.
            comptime if (
                Self._by_window
                and not Self._im_plan[0]
                and (
                    Self._strategy.start_anchor != AnchorKind.bol
                    or _SbtSt[Self._pat, Self._start].info.one_way
                )
            ):
                var from_ = start
                var at = -1
                var speculate = True
                var slots = Array[Int, Self._num_slots](fill=-1)
                var end = self._first_match(input, from_, at, speculate, slots)
                if end >= -1:
                    return end >= 0
                if self._passed_absent(input, from_, at):
                    return False
                return self._lf_is_match(input, from_, Self._hint(at))
            else:
                var at = -1
                if self._asked_absent(input, start, at):
                    return False
                return self._lf_is_match(input, start, Self._hint(at))
        elif Self._strategy.use_teddy:
            return (
                teddy_search_forward[alt=Self._lit_alt_rt, want_end=False](
                    input, start
                )[0]
                >= 0
            )
        else:
            var at = -1
            if self._asked_absent(input, start, at):
                return False
            try:
                return self._bt_is_match(input, start, at)
            except EngineGaveUp:
                # Dead under `_never_raises`, as in _search_in().
                comptime if Self._never_raises:
                    assert False, "a walk without a budget raised"
                    return False
                else:
                    comptime if Self._use_bt_far:
                        var far_at = FAR_NOW
                        var at = self._bt_far(input, start, far_at)
                        if at < 0 or far_at != FAR_GONE:
                            return at >= 0
                    return self._pike_search(input, start, True).matched

    @always_inline
    def _bt_is_match[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], start: Int, known: Int
    ) raises EngineGaveUp -> Bool:
        """is_match() on the backtracker lane. An attempt runs its whole
        match, `ERROR.*` to the end of the line; where the pattern has the
        bound (`_exists_plan`), each attempt is given only as many bytes
        as decide whether there is one. A `(?m)^` pattern keeps search()'s
        loop: its match ends with the line, as a rule."""
        comptime WIN = Self._im_plan[1]
        # `_refuses`: whether a match is empty shows on the whole input only.
        comptime if (
            WIN < 0
            or Self._refuses
            or Self._strategy.start_anchor.is_bol_kind()
        ):
            comptime if WIN >= 0 and (
                Self._strategy.start_anchor == AnchorKind.bol
            ):
                return self._search_impl(
                    span_cut(input, 0, min(len(input), WIN)), start, known
                ).matched
            else:
                return self._search_impl(input, start, known).matched
        else:
            # `_search_general`, on a window per candidate.
            var n = len(input)
            var sbt_memo = SbtMemo()
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var gap = GapAt(Self._use_plan or Self._use_end, True)
            comptime if Self._use_plan:
                gap.known = known
            var pos = start
            var far_at = 0
            while pos <= n:
                pos = self._bt_next(input, n, pos, gap, far_at)
                comptime if Self._scan_is_match:
                    return pos >= 0
                if pos < 0:
                    return False
                # Not a slice: its bounds check costs a store and a load.
                var near = Span[Byte, origin](
                    unsafe_ptr=input.unsafe_ptr(), length=min(n, pos + WIN)
                )
                # Memos belong to one input, and every window is another one.
                var sbt_loops = Self._Loops()
                if self._bt(near, pos, slots, sbt_memo, sbt_loops) >= 0:
                    return True
                # Not `_bt_failed`: what the memo knows ends at the window.
                comptime if Self._use_bt_far:
                    far_at -= 1
                pos = self._bt_fail_next(input, pos)
                # An attempt that needed the memo had spent its whole budget
                # first, and would again in the next window. search()'s loop
                # shares one memo among all of its attempts.
                if len(sbt_memo) > 0:
                    return self._search_general(input, n, pos).matched
            return False

    @always_inline
    def _lf_is_match[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], start: Int, lit_hint: Int = -1
    ) -> Bool:
        """The leftmost-first lane's verdict: its forward walk meets a match
        end exactly when there is a match, so the walk from the first
        candidate, stopped at the first end it meets, is the whole answer.

        One case asks `_lf_next_match` instead (with `fill`, see
        `_count_in`): a UTF-8 pattern with an empty match beside a `\\B`
        has to refuse those inside a character (see `_lf_scan_match`)."""
        comptime if Self._use_end:
            if len(input) - start >= Self._end_min_rest:
                var open = True
                var m = self._end_next(input, start, open)
                if open:
                    return m[0] >= 0
        var from_ = start
        comptime if Self._use_plan and not Self._use_lazy_lf:
            if len(input) - start >= Self._plan_scan_rest:
                comptime if Self._im_plan[0] and not (
                    Self._fp_attempts
                    or Self._lf_anchored_classic
                    or Self._lf_anchored_sbt
                ):
                    # `_plan_near_match` makes no attempt for these, and a
                    # match in front needs no plan.
                    if self._plan_attempt[True](input, start) >= 0:
                        return True
                from_ = self._plan_first_stop(input, start)
                if from_ < 0:
                    return False
                # The verdict, or where to go on from.
                from_ = self._plan_is_match(input, from_)
                if from_ < 0:
                    return from_ == -2
        var lit_pos = -1
        comptime if (
            Self._use_rev_literal
            and not Self._use_lazy_lf
            and Self._strategy.start_anchor != AnchorKind.bol
        ):
            # Every match holds the literal, at least `min_offset` bytes
            # in; asked first, as in search().
            lit_pos = lit_hint
            if lit_pos < from_ + Self._inner_lit.min_offset:
                lit_pos = self._inner_find(
                    input, from_ + Self._inner_lit.min_offset
                )
                if lit_pos < 0:
                    return False
        comptime if (
            Self._is_unicode
            and Self.nfa.has_word_boundary
            and _min_match_len(Self.nfa, 1) == 0
        ):
            var pike = Self._Pike(
                Self._lf_loops,
                Self._tracks_gap,
                Self._use_plan,
            )
            var walk = _LFWalk(Pointer(to=pike))
            var slots = materialize[ALL_NEG_ONES[Self._num_slots]]()
            var rng = self._lf_next_match(
                input, start, walk, slots, fill=True, lit_hint=lit_pos
            )
            comptime if Self._refuses:
                rng = self._lf_unrefused(input, start, rng, walk, slots)
            return rng[0] >= 0
        elif Self._use_lazy_lf:
            var pike = Self._Pike(
                Self._lf_loops, Self._tracks_gap, Self._use_plan
            )
            return (
                self._llf_next_match[earliest=True](
                    input, start, False, Pointer(to=pike)
                )[0]
                >= 0
            )
        else:
            var p = from_
            var accel = True
            comptime if Self._strategy.start_anchor == AnchorKind.bol:
                if start > 0:
                    return False
            elif Self._use_rev_inner:
                p = self._ri_is_match(input, p, lit_pos)
                if p < 0:
                    return p == -2
            else:
                comptime if Self._use_rev_literal and (
                    Self._inner_lit.max_offset >= 0
                ):
                    p = max(p, lit_pos - Self._inner_lit.max_offset)
                p = self._lf_candidate(input, len(input), p)
                if p < 0:
                    return False
                comptime if Self._asks_part and not Self._plan_late:
                    # As in `_lf_next_match`: the walk from `p` may go to
                    # the end of the input for what is not in it.
                    var gap = GapAt()
                    if self._part_absent(input, p, gap):
                        return False
                comptime if Self._lf_anchored_classic:
                    comptime STARTS = SIMD[DType.int32, 4](
                        Int32(Self._lfdfa.start_other),
                        Int32(Self._lfdfa.start_after_nl),
                        Int32(Self._lfdfa.start_at_0),
                        Int32(Self._lfdfa.start_other_word),
                    )
                    comptime if (
                        _edfa_has_accel(Self._lfdfa)
                        and not _edfa_accel_beyond(Self._lfdfa, STARTS)
                        and not _edfa_has_accel(Self._edfa)
                    ):
                        # Only the scan's restart states have something to
                        # skip, and it asks at every byte. The classic table
                        # does not ask, and steps a long match at half the
                        # price. search() makes the same attempt.
                        if self._classic_probe(input, p) >= 0:
                            return True
                        if p >= len(input):
                            return False
                        p = self._lf_candidate(
                            input,
                            len(input),
                            _scan_bump[Self._scan_step](input, p),
                        )
                        if p < 0:
                            return False
                elif (
                    Self._lf_anchored_sbt
                    and not Self._use_dfa_span
                    and not Self._im_plan[0]
                ):
                    # As in `_lf_next_match`: a lazy pattern whose match
                    # ends where the attempt first succeeds, and whose
                    # loops the backtracker runs as vector scans.
                    var r = self._sbt_match_at(input, p)
                    if r >= 0:
                        return True
                    if r == -1:
                        # Decided: the scan starts at the next candidate.
                        if p >= len(input):
                            return False
                        p = self._lf_candidate(
                            input,
                            len(input),
                            _scan_bump[Self._scan_step](input, p),
                        )
                        if p < 0:
                            return False
            return self._lf_find_end[earliest=True](input, p, accel) >= 0

    @always_inline
    def _classic_probe[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """`edfa_earliest_probe` on the classic table: does a match start
        at `pos`?"""
        comptime if Self._strategy.use_sheng:
            return edfa_earliest_probe[
                d=Self._edfa,
                table=Self._SHENG_MASKS,
                flags=Self._EDFA_FLAGS,
                cap=Self._SHENG_CAP,
            ](input, pos)
        else:
            return edfa_earliest_probe[
                d=Self._edfa,
                table=Self._EDFA_TABLE,
                flags=Self._EDFA_FLAGS,
            ](input, pos)

    @no_inline
    def _ri_is_match[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, first_lit: Int) -> Int:
        """`_lf_next_match`'s reverse-inner loop (see there) for is_match():
        from each occurrence of the literal the reverse walk to where the
        pattern's prefix may begin, and a probe there that stops at the
        first match end it meets. -2: there is a match. -1: there is none.
        Otherwise the position the caller's scan has to decide from, the
        loop having lost its linear bound."""
        var lit_pos = first_lit
        var st = rdfa_find_start[
            d=Self._prdfa,
            table=Self._PRDFA_TABLE,
            flags=Self._PRDFA_FLAGS,
        ](input, lit_pos, pos)
        var min_pre = pos
        var probes = 0
        while True:
            if st >= 0:
                if st < min_pre:
                    return pos
                comptime if Self._ri_attempt:
                    # Failures this dense are left to the scan, after as
                    # many of them as in `_lf_next_match`.
                    if probes == LF_FAIL_ALLOWANCE // LF_FAIL_CHARGE:
                        return st
                    probes += 1
                if lit_pos - st < RI_PROBE_ACCEL_MIN:
                    var pr = edfa_anchored_probe[
                        d=Self._edfa,
                        table=Self._EDFA_TABLE,
                        flags=Self._EDFA_FLAGS,
                        earliest=True,
                    ](input, st)
                    if pr[0] >= 0:
                        return -2
                    min_pre = pr[1]
                else:
                    var r = self._classic_probe(input, st)
                    if r >= 0:
                        return -2
                    min_pre = -2 - r
            elif st == -2:
                return pos
            var floor = lit_pos + 1
            lit_pos = simd_find_literal_rare[
                lit=Self._IL_LIT,
                cl=Self._IL_CL,
                off_a=Self._IL_PROBES[0],
                off_b=Self._IL_PROBES[1],
                alt=Self._IL_PROBES[2],
            ](input, floor)
            if lit_pos < 0:
                return -1
            st = rdfa_find_start_lim[
                d=Self._prdfa,
                table=Self._PRDFA_TABLE,
                flags=Self._PRDFA_FLAGS,
            ](input, lit_pos, floor)

    def count(
        mut self, input: String, pos: Int = 0, endpos: Int = Int.max
    ) -> Int:
        """How many matches `finditer` would return, without building
        them."""
        return self._count_in(input.as_bytes(), pos, endpos)

    def count[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> Int:
        """`count` over a byte span."""
        return self._count_in(input, pos, endpos)

    @always_inline
    def _count_in[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> Int:
        comptime if Self._use_runs:
            var w = _window(len(input), pos, endpos)
            if w[1] - w[0] < Self._lengths[0]:
                return 0
            var text = input[: w[1]]
            var start = w[0]
            if self._run_absent(text, start):
                return 0
            return count_runs[Self._RUN_PLAN, Self._RUN_FRONT](
                text, Self._RUN_TABLES.ptr(), start
            )
        var n = 0

        # The slots are asked for although nobody reads them: they are
        # what lets the capture lane try its anchored attempt, without
        # which short dense matches take twice the time of finditer().
        comptime if Self._count_plan.valid:
            var w = _window(len(input), pos, endpos)
            var text = input[: w[1]]
            # Where the matches began that are looked at together, how many had
            # been counted there, at which one to look, and where they ended if
            # that was near.
            var mark = w[0]
            var since = 0
            var look = COUNT_ASK
            var dense = -1

            @always_inline
            def tell(
                start: Int, end: Int, var slots: Array[Int, Self._num_slots]
            ) {mut n, mut since, mut look, mut mark, mut dense} -> Bool:
                n += 1
                if n != look:
                    return True
                var near = (n - since) * Self._count_near
                since = n
                look = n + COUNT_ASK
                if end - mark <= near:
                    dense = end
                    return False
                mark = end
                return True

            while True:
                self._each_match[ends_only=True](text, mark, True, tell)
                if dense < 0:
                    return n
                var r = count_walk(
                    text,
                    dense,
                    Self._COUNT_MASKS.ptr().unsafe_bitcast[UInt8](),
                    Self._count_plan.start,
                    Self._count_plan.mark,
                    Self._count_plan.open,
                    Self._count_near,
                )
                n += r[0]
                mark = r[1]
                dense = -1
                if mark >= len(text):
                    return n
                since = n
                look = n + COUNT_ASK
        else:

            @always_inline
            def add(
                start: Int, end: Int, var slots: Array[Int, Self._num_slots]
            ) {mut n} -> Bool:
                n += 1
                return True

            self._each_in[True, ends_only=True](input, pos, endpos, True, add)
            return n

    @always_inline
    def _each_in[
        origin: Origin,
        //,
        windowed: Bool,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
        ends_only: Bool = False,
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int,
        endpos: Int,
        fill: Bool,
        f: F,
    ):
        """`_each_match` over the window `pos` .. `endpos`, or over the
        whole input when not `windowed`."""
        comptime if windowed:
            var w = _window(len(input), pos, endpos)
            self._each_match[ends_only=ends_only](input[: w[1]], w[0], fill, f)
        else:
            self._each_match[ends_only=ends_only](input, 0, fill, f)

    def finditer(mut self, input: String) -> List[MatchResult[Self._num_slots]]:
        """All non-overlapping matches as MatchResults (spans plus capture
        slots), eagerly collected.

        An empty match that starts where the last match ended is not one
        of them, as in Rust and unlike in Python: `a*` on "baac" gives
        (0, 0), (1, 3) and (4, 4). After an empty match at `p` the next
        one starts at `p + 1` or later. So for every verb that walks the
        matches: spans, findall, count, iter, replace, split.

        No per-match String allocation: slice lazily via span() /
        group_str()."""
        return self._finditer_in[False](input.as_bytes(), 0, Int.max)

    def finditer[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin]) -> List[
        MatchResult[Self._num_slots]
    ]:
        """`finditer` over a byte span."""
        return self._finditer_in[False](input, 0, Int.max)

    def finditer(
        mut self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[MatchResult[Self._num_slots]]:
        """`finditer` in a window of the input (see `search`)."""
        return self._finditer_in[True](input.as_bytes(), pos, endpos)

    def finditer[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max
    ) -> List[MatchResult[Self._num_slots]]:
        """`finditer` in a window of a byte span."""
        return self._finditer_in[True](input, pos, endpos)

    @always_inline
    def _finditer_in[
        origin: Origin, //, windowed: Bool
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> List[
        MatchResult[Self._num_slots]
    ]:
        var results = List[MatchResult[Self._num_slots]]()

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut results} -> Bool:
            results.append(
                MatchResult[Self._num_slots](
                    matched=True, start=start, end=end, slots=slots^
                )
            )
            return True

        self._each_in[windowed](input, pos, endpos, True, add)
        return results^

    # --- Verbs with a step limit --------------------------------------------
    #
    # A pattern whose fallback is the Pike VM cannot run away, and these
    # verbs are the plain ones for it. The others take the plain verbs'
    # loops with `limited` set: `_bt` then counts in the Int at
    # `steps_addr` (`_bt_limited`), and a call that ran out leaves it at
    # -1, whatever the loop returned.

    @staticmethod
    def _try_steps(max_steps: Int) raises MatchLimitExceeded -> Int:
        """The counter of a limited call. No steps means no attempt, not
        no limit."""
        if max_steps <= 0:
            raise MatchLimitExceeded.steps
        return max_steps

    def try_match(
        mut self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> MatchResult[Self._num_slots]:
        """`match`, or `MatchLimitExceeded` once the call has done
        `max_steps` steps of backtracking without an answer. See
        `try_search`."""
        return self.try_match(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_match[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> MatchResult[Self._num_slots]:
        """`try_match` over a byte span."""
        comptime if not Self._has_backref:
            return self._match_window(input, pos, endpos)
        else:
            var steps = Self._try_steps(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return MatchResult[Self._num_slots].no_match()
            var m = self._match_in[ranged=True, limited=True](
                input[: w[1]], w[0], Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return m^

    def try_search(
        mut self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> MatchResult[Self._num_slots]:
        """`search`, or `MatchLimitExceeded` once the call has done
        `max_steps` steps of backtracking without an answer: for untrusted
        input and a pattern with a backreference, whose worst case is
        exponential. An answer is always the one `search` gives, and a
        call that ran out never says "no match".

        `max_steps` covers the whole call, not one start position. A step
        is one state of the pattern visited; a run of `[a-z]*` is one step
        whatever its length. Give it room to grow with the input: a search
        spends at least one step per position it tries. A pattern without
        a backreference or an atomic group is bounded by itself, and never
        raises here."""
        return self.try_search(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_search[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> MatchResult[Self._num_slots]:
        """`try_search` over a byte span."""
        comptime if not Self._has_backref:
            return self._search_in[True](input, pos, endpos)
        else:
            var found = MatchResult[Self._num_slots].no_match()

            @always_inline
            def first(
                start: Int, end: Int, var slots: Array[Int, Self._num_slots]
            ) {mut found} -> Bool:
                found = MatchResult[Self._num_slots](
                    matched=True, start=start, end=end, slots=slots^
                )
                return False

            self._each_limited(input, pos, endpos, max_steps, first)
            return found^

    def try_finditer(
        mut self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[MatchResult[Self._num_slots]]:
        """`finditer`, or `MatchLimitExceeded` when all its matches
        together take more than `max_steps` steps of backtracking. See
        `try_search`."""
        return self.try_finditer(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_finditer[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[MatchResult[Self._num_slots]]:
        """`try_finditer` over a byte span."""
        comptime if not Self._has_backref:
            return self._finditer_in[True](input, pos, endpos)
        else:
            var results = List[MatchResult[Self._num_slots]]()

            @always_inline
            def add(
                start: Int, end: Int, var slots: Array[Int, Self._num_slots]
            ) {mut results} -> Bool:
                results.append(
                    MatchResult[Self._num_slots](
                        matched=True, start=start, end=end, slots=slots^
                    )
                )
                return True

            self._each_limited(input, pos, endpos, max_steps, add)
            return results^

    @always_inline
    def _each_limited[
        origin: Origin,
        //,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int,
        endpos: Int,
        max_steps: Int,
        f: F,
    ) raises MatchLimitExceeded:
        """`_each_match` over a window, on a counter of `max_steps`."""
        var steps = Self._try_steps(max_steps)
        var w = _window(len(input), pos, endpos)
        self._each_match[limited=True](
            input[: w[1]], w[0], True, f, Int(Pointer(to=steps))
        )
        if steps < 0:
            raise MatchLimitExceeded.steps

    def iter[
        captures: Bool = True
    ](
        mut self, input: String, pos: Int = 0, endpos: Int = Int.max
    ) -> MatchIter[
        Self.pattern,
        Self.flags,
        origin_of(self),
        ImmOrigin(type_of(input.as_bytes()).origin),
        captures,
    ]:
        """The matches of `finditer`, one at a time as they are found:
        `for m in re.iter(text)`. Leaving the loop leaves the rest of the
        input unread. See `MatchIter`.

        `re.iter[captures=False](text)` is for a loop that only reads where the
        matches are: they have no groups (`MatchResult[0]`), and a pattern with
        groups is not walked a second time to fill them."""
        return self._iter_in[captures](input.as_bytes(), pos, endpos)

    def iter[
        origin: Origin, //, captures: Bool = True
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> MatchIter[
        Self.pattern, Self.flags, origin_of(self), ImmOrigin(origin), captures
    ]:
        """`iter` over a byte span."""
        return self._iter_in[captures](
            Span[Byte, ImmOrigin(origin)](input), pos, endpos
        )

    def _iter_in[
        origin: ImmOrigin, //, captures: Bool
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> MatchIter[
        Self.pattern, Self.flags, origin_of(self), origin, captures
    ]:
        var w = _window(len(input), pos, endpos)
        var cut = span_cut(input, 0, w[1])
        var start = w[0]
        var at = -1
        # (Not for the class runs: a start that is not a constant costs them
        # 1.7 ns a match here.)
        comptime if not (Self._use_runs or Self._one_match):
            if start <= w[1] and self._listed_absent(cut, start, at):
                start = w[1] + 1
        return {Pointer(to=self), cut, start, at}

    def spans(mut self, input: String) -> List[Tuple[Int, Int]]:
        """All non-overlapping match spans `(start, end)`, leftmost-first
        — `finditer` without the capture slots. On the leftmost-first
        lane the slots are never computed (the span confirm is the whole
        cost of a capture pattern's match there); elsewhere the engine
        produces them anyway and they are dropped."""
        return self._spans_in[False](input.as_bytes(), 0, Int.max)

    def spans[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin]) -> List[Tuple[Int, Int]]:
        """`spans` over a byte span."""
        return self._spans_in[False](input, 0, Int.max)

    def spans(
        mut self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[Tuple[Int, Int]]:
        """`spans` in a window of the input (see `search`)."""
        return self._spans_in[True](input.as_bytes(), pos, endpos)

    def spans[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max
    ) -> List[Tuple[Int, Int]]:
        """`spans` in a window of a byte span."""
        return self._spans_in[True](input, pos, endpos)

    @always_inline
    def _spans_in[
        origin: Origin, //, windowed: Bool
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> List[
        Tuple[Int, Int]
    ]:
        var out = List[Tuple[Int, Int]]()
        var bytes = len(input)

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut out, var bytes} -> Bool:
            _first_reserve(out, bytes)
            out.append((start, end))
            return True

        self._each_in[windowed](input, pos, endpos, False, add)
        return out^

    def findall[
        origin: ImmOrigin, //
    ](mut self, input: StringSpan[origin]) -> List[StringSpan[origin]]:
        """The text of all non-overlapping matches, each a view into
        `input` (Rust's `find_iter` slices); `String(s)` copies one.

        With capture groups, returns group 1's text instead, and "" for
        a match in which group 1 did not participate (Python's rule for a
        one-group pattern; several groups do not yield tuples here). Use
        finditer() for full spans and slots."""
        return self._findall_in[False](input.as_bytes(), 0, Int.max)

    def findall[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin]) -> List[
        StringSpan[ImmOrigin(origin)]
    ]:
        """`findall` over a byte span."""
        return self._findall_in[False](
            Span[Byte, ImmOrigin(origin)](input), 0, Int.max
        )

    def findall[
        origin: ImmOrigin, //
    ](
        mut self, input: StringSpan[origin], pos: Int, endpos: Int = Int.max
    ) -> List[StringSpan[origin]]:
        """`findall` in a window of the input (see `search`)."""
        return self._findall_in[True](input.as_bytes(), pos, endpos)

    def findall[
        origin: Origin, //
    ](
        mut self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max
    ) -> List[StringSpan[ImmOrigin(origin)]]:
        """`findall` in a window of a byte span."""
        return self._findall_in[True](
            Span[Byte, ImmOrigin(origin)](input), pos, endpos
        )

    @always_inline
    def _findall_in[
        origin: ImmOrigin, //, windowed: Bool
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> List[
        StringSpan[origin]
    ]:
        # Not a wrapper over finditer(): materializing the intermediate
        # MatchResult list measured 1.3-1.9x on findall-heavy rows.
        var results = List[StringSpan[origin]]()

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut results, var input} -> Bool:
            # (No `_first_reserve`: this loop pays for it at every match, 1.6x
            # on 64 KB of `return ` with `\\breturn\\b`.)
            Self._findall_append(results, input, start, end, slots)
            return True

        self._each_in[windowed](input, pos, endpos, True, add)
        return results^

    def findall_groups[
        origin: ImmOrigin, //
    ](
        mut self, input: StringSpan[origin], pos: Int = 0, endpos: Int = Int.max
    ) -> List[List[StringSpan[origin]]]:
        """The text of every capture group of every match: one inner list
        per match with groups 1..N in order, "" for a group that did not
        participate — what Python's `findall` returns as tuples for a
        pattern with several groups. A pattern without groups gives the
        whole match as the only entry."""
        return self._findall_groups_in(input.as_bytes(), pos, endpos)

    def findall_groups[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> List[List[StringSpan[ImmOrigin(origin)]]]:
        """`findall_groups` over a byte span."""
        return self._findall_groups_in(
            Span[Byte, ImmOrigin(origin)](input), pos, endpos
        )

    @always_inline
    def _findall_groups_in[
        origin: ImmOrigin, //
    ](mut self, input: Span[Byte, origin], pos: Int, endpos: Int) -> List[
        List[StringSpan[origin]]
    ]:
        var results = List[List[StringSpan[origin]]]()

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut results, var input} -> Bool:
            var row = List[StringSpan[origin]](
                capacity=max(1, Self._group_count)
            )
            comptime if Self._group_count == 0:
                row.append(text_of(span_cut(input, start, end)))
            for g in range(Self._group_count):
                row.append(Self._group_text(input, slots, g))
            results.append(row^)
            return True

        self._each_in[True](input, pos, endpos, True, add)
        return results^

    @staticmethod
    @always_inline
    def _group_text[
        origin: ImmOrigin, //
    ](
        input: Span[Byte, origin],
        slots: Array[Int, Self._num_slots],
        g: Int,
    ) -> StringSpan[origin]:
        """Text of the capture group in slot pair `g` (group `g + 1`), ""
        when it did not participate."""
        var s = slots[2 * g]
        var e = slots[2 * g + 1]
        if s < 0 or e < 0:
            return StringSpan[origin]()
        return text_of(span_cut(input, s, e))

    @staticmethod
    @always_inline
    def _findall_append[
        origin: ImmOrigin, //
    ](
        mut results: List[StringSpan[origin]],
        input: Span[Byte, origin],
        pos: Int,
        end: Int,
        slots: Array[Int, Self._num_slots],
    ):
        """findall's per-match text: the whole span for a pattern
        without groups; with groups, group 1's text, and "" when group 1
        did not participate in this match (Python: `re.findall("(a)|b",
        "ab")` is `["a", ""]`)."""
        comptime if Self._num_slots >= 2:
            results.append(Self._group_text(input, slots, 0))
        else:
            results.append(text_of(span_cut(input, pos, end)))

    def replace(
        mut self, input: String, replacement: StringSpan[_], count: Int = 0
    ) -> String:
        """Replace the non-overlapping matches with replacement string:
        the first `count` of them, or all when `count` is 0 (none when it
        is negative, as in Python).

        The template references groups as `\\1`-`\\99`, `\\g<N>` (0 is the
        whole match) or `\\g<name>`; `\\\\` is one backslash. Anything
        else, a group the pattern does not have included, is copied as
        written: this never raises. `replace[template](input)` checks the
        template while the program is built, `check_template` at run time.
        """
        var output = String()
        if (
            self._replace_in[False](
                output, input.as_bytes(), replacement, count, 0, Int.max
            )
            == 0
        ):
            # Nothing was written: hand back the caller's String, no copy.
            return input
        return output^

    def replace[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        replacement: StringSpan[_],
        count: Int = 0,
    ) -> String:
        """`replace` over a byte span (valid UTF-8: the result is a
        `String`)."""
        var output = String()
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        if (
            self._replace_in[False](
                output, bytes, replacement, count, 0, Int.max
            )
            == 0
        ):
            return string_of(input)
        return output^

    def replace(
        mut self,
        input: String,
        replacement: StringSpan[_],
        count: Int = 0,
        *,
        pos: Int,
        endpos: Int = Int.max,
    ) -> String:
        """`replace` for the matches in a window of the input (see
        `search`); the text outside it is kept as it is."""
        var output = String()
        if (
            self._replace_in[True](
                output, input.as_bytes(), replacement, count, pos, endpos
            )
            == 0
        ):
            # Nothing was written: hand back the caller's String, no copy.
            return input
        return output^

    def replace[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        replacement: StringSpan[_],
        count: Int = 0,
        *,
        pos: Int,
        endpos: Int = Int.max,
    ) -> String:
        """`replace` in a window of a byte span (valid UTF-8: the result is a
        `String`)."""
        var output = String()
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        if (
            self._replace_in[True](
                output, bytes, replacement, count, pos, endpos
            )
            == 0
        ):
            return string_of(input)
        return output^

    def subn(
        mut self,
        input: String,
        replacement: StringSpan[_],
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> Tuple[String, Int]:
        """`replace`, and how many matches it replaced (Python's
        `subn`)."""
        var output = String()
        var n = self._replace_in[True](
            output, input.as_bytes(), replacement, count, pos, endpos
        )
        if n == 0:
            return (input, 0)
        return (output^, n)

    def subn[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        replacement: StringSpan[_],
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> Tuple[String, Int]:
        """`subn` over a byte span."""
        var output = String()
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        var n = self._replace_in[True](
            output, bytes, replacement, count, pos, endpos
        )
        if n == 0:
            return (string_of(input), 0)
        return (output^, n)

    def replace[
        template: String
    ](
        mut self,
        input: String,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> String:
        """`replace(input, template)` with the template a compile-time
        value: `re.replace["\\g<last>, \\g<first>"](s)`. It is parsed while
        the program is built, so it costs nothing per call, and a mistake
        in it (see `check_template`) is a COMPILE error."""
        var output = String()
        var n = self._replace_static[template](
            output, input.as_bytes(), count, pos, endpos
        )
        if n == 0:
            return input
        return output^

    def replace[
        origin: Origin, //, template: String
    ](
        mut self,
        input: Span[Byte, origin],
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> String:
        """`replace[template]` over a byte span."""
        var output = String()
        var n = self._replace_static[template](
            output, Span[Byte, ImmOrigin(origin)](input), count, pos, endpos
        )
        if n == 0:
            return string_of(input)
        return output^

    def subn[
        template: String
    ](
        mut self,
        input: String,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> Tuple[String, Int]:
        """`replace[template]`, and how many matches it replaced."""
        var output = String()
        var n = self._replace_static[template](
            output, input.as_bytes(), count, pos, endpos
        )
        if n == 0:
            return (input, 0)
        return (output^, n)

    def subn[
        origin: Origin, //, template: String
    ](
        mut self,
        input: Span[Byte, origin],
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> Tuple[String, Int]:
        """`subn[template]` over a byte span."""
        var output = String()
        var n = self._replace_static[template](
            output, Span[Byte, ImmOrigin(origin)](input), count, pos, endpos
        )
        if n == 0:
            return (string_of(input), 0)
        return (output^, n)

    def replace[
        E: AnyType, //, F: def(Self.Match) raises E -> String
    ](
        mut self,
        input: String,
        f: F,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) raises E -> String:
        """Replaces each match with what `f` returns for it.

        Python's `sub` with a function: `f` is called once per match, left to
        right, and its result goes in as it is, no template. It captures
        the input when it needs the text, as in

            def swap(m: R.Match) {imm s} -> String:
                return m.group_str(s, 2) + m.group_str(s, 1)

        An `f` that raises ends the replacement, and the call raises its
        error; with one that does not, neither does the call."""
        var output = String()
        var n = self._replace_call(
            output, input.as_bytes(), f, count, pos, endpos
        )
        if n == 0:
            return input
        return output^

    def replace[
        origin: ImmOrigin, E: AnyType, //, F: def(Self.Match) raises E -> String
    ](
        mut self,
        input: Span[Byte, origin],
        f: F,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) raises E -> String:
        """`replace` with a function, over a byte span."""
        var output = String()
        var n = self._replace_call(output, input, f, count, pos, endpos)
        if n == 0:
            return string_of(input)
        return output^

    def subn[
        E: AnyType, //, F: def(Self.Match) raises E -> String
    ](
        mut self,
        input: String,
        f: F,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) raises E -> Tuple[String, Int]:
        """`replace` with a function, and how many matches it replaced."""
        var output = String()
        var n = self._replace_call(
            output, input.as_bytes(), f, count, pos, endpos
        )
        if n == 0:
            return (input, 0)
        return (output^, n)

    def subn[
        origin: ImmOrigin, E: AnyType, //, F: def(Self.Match) raises E -> String
    ](
        mut self,
        input: Span[Byte, origin],
        f: F,
        count: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) raises E -> Tuple[String, Int]:
        """`subn` with a function, over a byte span."""
        var output = String()
        var n = self._replace_call(output, input, f, count, pos, endpos)
        if n == 0:
            return (string_of(input), 0)
        return (output^, n)

    def _replace_call[
        origin: ImmOrigin,
        E: AnyType,
        //,
        F: def(Self.Match) raises E -> String,
    ](
        mut self,
        mut output: String,
        input: Span[Byte, origin],
        f: F,
        limit: Int,
        pos: Int,
        endpos: Int,
    ) raises E -> Int:
        """`_replace_each` for a function of the caller's. It steps a
        `MatchIter` instead: `f` may raise anything, which must not meet
        the lanes' own `EngineGaveUp` handlers."""
        if limit < 0:
            return 0
        var prev_end = 0
        var left = limit
        var sheet = Sheet(len(input))
        var matches = self._iter_in[True](input, pos, endpos)
        while True:
            var m = matches._advance()
            if not m.matched:
                break
            if m.start > prev_end:
                sheet.put(input, prev_end, m.start)
            prev_end = m.end
            sheet.put(StringSpan(f(m)))
            left -= 1
            if left == 0:
                break
        if left != limit:
            sheet.put(input, prev_end, len(input))
            output = sheet.take()
        return limit - left

    @always_inline
    def _replace_static[
        origin: ImmOrigin, //, template: String
    ](
        mut self,
        mut output: String,
        input: Span[Byte, origin],
        limit: Int,
        pos: Int,
        endpos: Int,
    ) -> Int:
        """`_replace_each` with a compile-time template."""
        comptime T = static_template(
            template,
            Self._group_count,
            group_name_table(Self.pattern, Self.flags.value),
            Self.pattern,
        )
        comptime TEXT = static_bytes[template]()

        @always_inline
        def emit(
            mut out: Sheet,
            start: Int,
            end: Int,
            slots: Array[Int, Self._num_slots],
        ) {imm input}:
            comptime for k in range(0, len(T.pieces), 3):
                comptime at = T.pieces[k]
                comptime to = T.pieces[k + 1]
                comptime group = T.pieces[k + 2]
                comptime if to > at:
                    out.put(StringSpan(unsafe_from_utf8=TEXT.as_bytes()[at:to]))
                comptime if group >= 0:
                    append_group(out, input, start, end, slots, group)

        comptime fill = T.needs_slots()
        return self._replace_each[True](
            output, input, limit, pos, endpos, fill, emit
        )

    @staticmethod
    def check_template(t: String) raises:
        """Raises for a replacement template `replace` would not take as
        meant: a reference to a group the pattern does not have, an
        unfinished `\\g<`, an octal or unknown escape. `replace` itself
        copies such text as written and never raises; check a template
        from outside the program once, with this, before using it."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        var parsed = Template(t.as_bytes(), Self._group_count, NAMES.as_bytes())
        var error = template_error(parsed, t.as_bytes(), Self._group_count)
        if error.byte_length() > 0:
            raise Error(error)

    @always_inline
    def _replace_in[
        origin: ImmOrigin, //, windowed: Bool
    ](
        mut self,
        mut output: String,
        input: Span[Byte, origin],
        replacement: StringSpan[_],
        limit: Int,
        pos: Int,
        endpos: Int,
    ) -> Int:
        """`_replace_each` with a run-time template."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        # A template without a backslash is its own expansion, and needs
        # no capture slots.
        var literal = (
            simd_find_byte(replacement.as_bytes(), CHAR_BACKSLASH, 0) < 0
        )

        @always_inline
        def emit(
            mut out: Sheet,
            start: Int,
            end: Int,
            slots: Array[Int, Self._num_slots],
        ) {var input, imm replacement, var literal}:
            if literal:
                out.put(replacement)
            else:
                expand_template(
                    out,
                    replacement.as_bytes(),
                    NAMES.as_bytes(),
                    input,
                    start,
                    end,
                    slots,
                )

        return self._replace_each[windowed](
            output,
            input,
            limit,
            pos,
            endpos,
            not literal,
            emit,
        )

    @always_inline
    def _replace_each[
        origin: ImmOrigin,
        //,
        windowed: Bool,
        E: def(mut Sheet, Int, Int, Array[Int, Self._num_slots]),
    ](
        mut self,
        mut output: String,
        input: Span[Byte, origin],
        limit: Int,
        pos: Int,
        endpos: Int,
        fill: Bool,
        emit: E,
    ) -> Int:
        """Makes `output` `input` with its first `limit` matches (0: all of
        them) replaced by what `emit` appends for each, and returns how
        many were; 0 leaves `output` untouched. `fill`: `emit` reads
        the capture slots."""
        if limit < 0:
            return 0
        var prev_end = 0
        # Counts down to the last match allowed; from 0 it never gets there.
        var left = limit
        var sheet = Sheet(len(input))

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut sheet, mut prev_end, mut left, var input, imm emit} -> Bool:
            sheet.put(input, prev_end, start)
            emit(sheet, start, end, slots)
            # An empty match consumed nothing: the byte at `start` still
            # belongs to the text up to the next match (Python re.sub:
            # sub('a?', '-', 'xyz') == '-x-y-z-').
            prev_end = end
            left -= 1
            return left != 0

        self._each_in[windowed](input, pos, endpos, fill, add)
        if left != limit:
            sheet.put(input, prev_end, len(input))
            output = sheet.take()
        return limit - left

    def split[
        origin: ImmOrigin, //
    ](
        mut self,
        input: StringSpan[origin],
        maxsplit: Int = 0,
        *,
        keep_groups: Bool = False,
    ) -> List[StringSpan[origin]]:
        """Split input by matches of the pattern: at the first `maxsplit`
        of them, or at all when it is 0 (at none when it is negative, as
        in Python). The pieces are views into `input`.

        `keep_groups=True` also returns the text of every capture group
        between the pieces, as Python always does; a group that did not
        participate is "" (Python: None)."""
        var parts = List[StringSpan[origin]]()
        if (
            self._split_in[False](
                parts, input.as_bytes(), maxsplit, keep_groups, 0, Int.max
            )
            == 0
        ):
            # No match anywhere: one part, the input itself.
            parts.append(input)
        return parts^

    def split[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        maxsplit: Int = 0,
        *,
        keep_groups: Bool = False,
    ) -> List[StringSpan[ImmOrigin(origin)]]:
        """`split` over a byte span."""
        var parts = List[StringSpan[ImmOrigin(origin)]]()
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        if (
            self._split_in[False](
                parts, bytes, maxsplit, keep_groups, 0, Int.max
            )
            == 0
        ):
            parts.append(text_of(input))
        return parts^

    def split[
        origin: ImmOrigin, //
    ](
        mut self,
        input: StringSpan[origin],
        maxsplit: Int = 0,
        *,
        keep_groups: Bool = False,
        pos: Int,
        endpos: Int = Int.max,
    ) -> List[StringSpan[origin]]:
        """`split` in a window (see `search`): the pieces of
        `input[pos:endpos]`."""
        var parts = List[StringSpan[origin]]()
        if (
            self._split_in[True](
                parts, input.as_bytes(), maxsplit, keep_groups, pos, endpos
            )
            == 0
        ):
            parts.append(text_of(_window_bytes(input.as_bytes(), pos, endpos)))
        return parts^

    def split[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        maxsplit: Int = 0,
        *,
        keep_groups: Bool = False,
        pos: Int,
        endpos: Int = Int.max,
    ) -> List[StringSpan[ImmOrigin(origin)]]:
        """`split` in a window of a byte span."""
        var parts = List[StringSpan[ImmOrigin(origin)]]()
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        if (
            self._split_in[True](
                parts, bytes, maxsplit, keep_groups, pos, endpos
            )
            == 0
        ):
            parts.append(text_of(_window_bytes(bytes, pos, endpos)))
        return parts^

    def split_iter[
        origin: ImmOrigin, //
    ](
        mut self,
        input: StringSpan[origin],
        maxsplit: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> SplitIter[Self.pattern, Self.flags, origin_of(self), origin]:
        """The pieces of `split`, one at a time as they are found:
        `for piece in re.split_iter(text)`. No list is made, and leaving the
        loop leaves the rest of the input unread."""
        return self.split_iter(
            input.as_bytes(), maxsplit, pos=pos, endpos=endpos
        )

    def split_iter[
        origin: Origin, //
    ](
        mut self,
        input: Span[Byte, origin],
        maxsplit: Int = 0,
        *,
        pos: Int = 0,
        endpos: Int = Int.max,
    ) -> SplitIter[
        Self.pattern, Self.flags, origin_of(self), ImmOrigin(origin)
    ]:
        """`split_iter` over a byte span."""
        var w = _window(len(input), pos, endpos)
        return {
            self._iter_in[False](
                Span[Byte, ImmOrigin(origin)](input), pos, endpos
            ),
            min(w[0], w[1]),
            maxsplit,
        }

    @always_inline
    def _split_in[
        origin: ImmOrigin, //, windowed: Bool
    ](
        mut self,
        mut parts: List[StringSpan[origin]],
        whole: Span[Byte, origin],
        limit: Int,
        keep_groups: Bool,
        pos: Int,
        endpos: Int,
    ) -> Int:
        """Appends the pieces of the window between matches to `parts` and
        returns how many matches it split at; 0 appends nothing."""
        if limit < 0:
            return 0
        var input = whole
        var prev_end = 0
        comptime if windowed:
            var w = _window(len(whole), pos, endpos)
            input = span_cut(whole, 0, w[1])
            prev_end = w[0]
        var start = prev_end
        var left = limit

        @always_inline
        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {
            mut parts,
            mut prev_end,
            mut left,
            var input,
            var keep_groups,
        } -> Bool:
            _first_reserve(parts, len(input))
            parts.append(text_of(span_cut(input, prev_end, start)))
            comptime if Self._group_count > 0:
                if keep_groups:
                    for g in range(Self._group_count):
                        parts.append(Self._group_text(input, slots, g))
            # An empty match: the byte at `start` still belongs to the
            # next piece (Python re.split keeps it).
            prev_end = end
            left -= 1
            return left != 0

        # Without groups to report the spans are enough.
        self._each_match(input, start, keep_groups, add)
        if left != limit:
            parts.append(text_of(span_cut(input, prev_end, len(input))))
        return limit - left

    @always_inline
    def _scan_candidate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """Next possible match-start position >= pos according to the
        comptime-selected scanner (filter prefix or Teddy alternation
        prefix), or -1 when none remains. Only meaningful when
        Self._use_scan_filter."""
        comptime if Self._strategy.fprefix_len > 0:
            return self._find_prefix_candidate(input, input_len, pos)
        else:
            # Teddy is the faster one to start: the fingerprint is for the
            # far candidates.
            var near = input_len
            comptime if Self._prefix_fp.valid:
                if input_len - pos >= 4 * PREFIX_NEAR:
                    near = pos + PREFIX_NEAR
            var c = teddy_search_forward[
                alt=Self._alt_prefix_rt, want_end=False
            ](span_cut(input, 0, near), pos)[0]
            comptime if Self._prefix_fp.valid:
                if near < input_len:
                    comptime MOST = _alt_longest(Self._alt_prefix)
                    if c < 0:
                        c = max(pos, near - MOST + 1)
                    elif fingerprint_holds[fp=Self._prefix_fp](input, c):
                        return c
                    else:
                        c += 1
                    return fingerprint_find[fp=Self._prefix_fp](input, c)
            return c

    @always_inline
    def _lit_find[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        lit: TypeForPrefixLength[Self._strategy.prefix_len],
        pos: Int,
    ) -> Int:
        """Next occurrence of the pure literal at or after `pos` (SIMD-
        literal lane), or -1: the two-rarest-probe memmem when the filter
        prefix is the whole literal (always, for a pure literal of 2+
        bytes), else a first-byte scan. Probing `S` and `k` finds
        "Sherlock" where memchr on its first byte stopped at every
        sentence-initial capital."""
        comptime if (
            Self._strategy.fprefix_len == Self._strategy.prefix_len
            and Self._strategy.prefix_len >= 2
        ):
            return self._find_prefix_candidate(input, len(input), pos)
        else:
            return simd_find_literal(input, lit, pos)

    def _find_prefix_candidate[
        origin: Origin, //
    ](self, input: Span[Byte, origin], input_len: Int, start: Int) -> Int:
        """Find the next position >= start where the full filter prefix
        matches (exact bytes; caseless positions accept either case via
        the |0x20 fold). Returns the position or -1. Only meaningful when
        Self._strategy.fprefix_len > 0.

        For filters of length >= 2, uses a 4x-unrolled two-byte SIMD
        filter (Muła's vectorized memmem) probing the two *rarest* filter
        positions (background-frequency heuristic, memchr-style; caseless
        positions rank as the sum of both cases): each iteration processes
        4*W bytes, loading 4 chunks at the rarer probe offset,
        OR-combining their equality masks for a single early-out. When any
        chunk has a candidate, the hit path loads all 4 chunks at the
        second probe offset and combines both masks branch-free with a
        single reduction, so inputs where one probe byte is common stay
        near full scan speed.
        """
        comptime fpn = Self._strategy.fprefix_len
        comptime if fpn == 1:
            comptime b0 = Self._fpre.bytes[0]
            comptime if not Self._fpre.caseless[0]:
                return simd_find_byte(input, b0, start)
            else:
                comptime W = simd_width_of[DType.uint8]()
                var ptr = Pointer(input.unsafe_ptr())
                var pos = start
                while pos + W <= input_len:
                    var chunk = ptr.unsafe_offset(pos).unsafe_load[width=W]()
                    var bits = lane_bits((chunk | 0x20).eq(b0))
                    if bits != 0:
                        return pos + first_lane_index(bits)
                    pos += W
                while pos < input_len:
                    if (input.unsafe_get(pos) | 0x20) == b0:
                        return pos
                    pos += 1
                return -1
        else:
            # Delegates to the lifted Mula memmem (simd_scan.mojo): the
            # kernel probes the two rarest filter positions
            # (background-frequency heuristic, memchr-style; caseless
            # positions rank as the sum of both cases) with a
            # 4x-unrolled two-byte SIMD filter and verifies survivors
            # across the whole filter.
            comptime probes = select_probe_offsets(
                Self._fpre.bytes, Self._fpre.caseless
            )
            return simd_find_literal_rare[
                lit=Self._FPRE_LIT,
                cl=Self._FPRE_CL,
                off_a=probes[0],
                off_b=probes[1],
                alt=probes[2],
            ](input, start)

    @always_inline
    def _ask_required[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int, mut gap: GapAt) -> Bool:
        return self._ask_required_at(input, start, Pointer(to=gap))

    @no_inline
    def _ask_required_at[
        origin: Origin, go: MutOrigin, //
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
        gap_at: Pointer[GapAt, go],
    ) -> Bool:
        """Is something else that every match has not in the input from
        `start` on: the required byte, or the gap plan's second anchor?
        Asked once per walk, where the plan's candidates have stopped paying
        or one of them leads far: lines that all have the one part, and none
        the other."""
        ref gap = gap_at[]
        if gap.asked:
            return False
        gap.asked = True
        if self._required_byte_absent(input, start):
            return True
        comptime if Self._use_gap and Self._gaps.other.valid:
            return (
                fingerprint_find[fp=Self._gaps.other.fp](
                    input,
                    start + Self._gaps.other.min_off - Self._gaps.other.lead,
                )
                < 0
            )
        else:
            return False

    @always_inline
    def _plan_first[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Bool:
        """Does the start plan go before the question whether what every
        match contains is there? See PLAN_ASKS_FIRST."""
        comptime if Self._use_plan:
            return len(input) - start >= PLAN_ASKS_FIRST
        else:
            return False

    @always_inline
    def _near_token[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        mut pos: Int,
        mut slots: Array[Int, Self._num_slots],
        mut loops: Self._Loops,
        mut speculate: Bool,
        mut near: _NearGate,
    ) -> Tuple[Int, Int]:
        """The match that begins at the first byte that can start one, if
        that is one of the next LF_TOKEN_NEAR; else (-1, -1), with `pos`
        behind an attempt that failed. Where none of those bytes can start
        one `pos` stays: the lane is quicker from the match's end than from
        a few bytes behind it (21 against 64 ns for the last call).

        A text that is all matches (numbers, dates, codes with a separator
        between them) is read in the verb's own loop then: the lane's call
        costs as much as a short match."""
        var n = len(input)
        comptime FB = Self._first_byte_bitmap
        comptime FB1 = _sbt_single_byte(FB)
        comptime LOW = max(Self._lengths[0], 1)
        var p = pos
        var stop = min(pos + LF_TOKEN_NEAR, n - LOW + 1)
        while p < stop:
            if _sbt_first_byte_test[FB, FB1](input.unsafe_get(p)):
                var budget = LF_TRY_BUDGET
                var end = self._sbt_match_at(input, p, slots, budget, loops)
                if end >= 0:
                    near.answer(True)
                    return (p, end)
                near.failed(LF_TRY_BUDGET - budget)
                pos = p
                if end == -2:
                    speculate = False
                else:
                    pos = p + 1
                return (-1, -1)
            p += 1
        near.answer(False)
        return (-1, -1)

    @always_inline
    def _tok_next[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        mut pos: Int,
        mut w: TokWindow,
        mut near: _NearGate,
        mut slots: Array[Int, Self._num_slots],
    ) -> Tuple[Int, Int]:
        """`tok_next` for this pattern."""
        return tok_next[
            Self._pat,
            Self._TOK,
            Self._start,
            Self._num_slots,
            allowed=Self._tok_allowed,
            far=not Self._tok_second,
            least=_lane_tok_least[Self.pattern, Self.flags]()[0],
            strict=_lane_tok_least[Self.pattern, Self.flags]()[1],
            scanned=Self._tok_second
            or Self._use_plan
            or Self._strategy.fprefix_len > 0,
        ](input, pos, w, near, slots)

    @staticmethod
    @always_inline
    def _tok_all(rest: Int) -> Bool:
        """Does the token lane have a text of `rest` bytes to itself? One window
        holds all of it then: reading it takes no longer than the set-up of any
        scan for a first match."""
        return comptime (Self._TOK.ok) and rest < 63

    @staticmethod
    @always_inline
    def _near_gate(rest: Int, ahead: Int) -> _NearGate:
        """A list verb's gate for the attempts in its own code: `rest` bytes to
        go, and what every match contains (`_ask`) is `ahead` bytes on."""
        var gate = _NearGate()
        comptime if Self._TOK.ok:
            # In a longer text the search lane finds the first match, and in
            # any where it has a scan for something rare. Behind that match it
            # is the tokens' turn.
            if (
                rest > TOK_FIRST
                or Self._tok_second
                and (comptime (Self._tok_scans) or not Self._tok_all(rest))
            ):
                gate.answer(False)
        else:
            # An attempt would walk that far for nothing.
            if ahead > Self._near_ahead:
                gate.answer(False)
        return gate^

    # `_ask`: the plan's scan may stop often in a text that the byte or literal
    # asked for is missing from. Not where it looks for that byte itself.
    comptime _ask_may_go_on = (
        Self._ask_kind == _Ask.literal
        or Self._ask_kind == _Ask.byte
        and Int((Self._fp if Self._use_fp else Self._gap.fp).only[0])
        != Self._strategy.required_byte
    )

    @always_inline
    def _ask[
        origin: Origin, //, later: Bool = False
    ](self, input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
        """Where a search from `start` on begins, and where the thing is that
        every match contains; (-1, -1) when it is not there, and nothing
        matches. The one question that every verb asks, and asks once, before
        it sets anything up.

        It is one scan for the thing that says most (`_Ask`): a literal
        prefix, else the literal or the byte that every match contains.
        Behind a prefix that was found the byte is asked for as well, from
        there on. A match contains it all, so a search with a match never
        reads past the end of the first one here, and one without pays one
        scan, which costs what memchr does.

        With a start plan and ASK_WHOLE bytes to go only the next
        NEAR_REQUIRED are looked at: the plan's scan is as long as this one,
        and it asks the rest when it stops paying (`_ask_required`). ASK_FAR
        is the position then. But where these bytes have the one the plan's scan
        looks for first, and not the one asked for, that is the rarer one in
        this text, and it is looked for to the end. `later`: this question is
        not the verb's first, and is asked with less code."""
        comptime K = Self._ask_kind
        comptime if K == _Ask.pivot:
            if self._short_absent_from(input, start):
                return (-1, -1)
        var end = len(input)
        comptime if Self._strategy.start_anchor == AnchorKind.bol:
            # There is one attempt, which may end in the first line.
            if start < len(input) and not self._first_byte_hit(
                input.unsafe_get(start)
            ):
                return (-1, -1)
            end = min(end, start + NEAR_REQUIRED)
        elif Self._use_plan and not Self._plan_late:
            if len(input) - start >= ASK_WHOLE:
                comptime if Self._ask_may_go_on:
                    return self._ask_long(input, start)
                end = start + NEAR_REQUIRED
        return self._ask_in[later=later](input, end, start)

    @no_inline
    def _ask_long[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
        """`_ask` for one byte or literal in a long text with a start plan."""
        var end = start + NEAR_REQUIRED
        comptime LEAD = Self._fp if Self._use_fp else Self._gap.fp
        var r = self._ask_in(input, end, start)
        if r[1] == ASK_FAR and fp_lead_in[fp=LEAD](
            span_cut(input, 0, end), start
        ):
            return self._ask_in(input, len(input), start)
        return r

    @always_inline
    def _ask_in[
        origin: Origin, //, later: Bool = False
    ](self, input: Span[Byte, origin], end: Int, start: Int) -> Tuple[Int, Int]:
        """The scan of `_ask`, over the text before `end`."""
        comptime K = Self._ask_kind
        var text = span_cut(input, 0, end)
        var none = -1 if end == len(input) else start
        var far = -1 if none < 0 else ASK_FAR
        var from_ = start
        var at = start
        comptime if K == _Ask.pivot:
            var run = pivot_first_run[d=Self._edfa, hops=PIVOT_HOPS](
                text, start
            )
            if run[0] < 0:
                return (none, far)
            from_ = run[0]
            at = run[1] if run[1] >= 0 else ASK_FAR
        elif K == _Ask.literal:
            at = self._inner_find[later](
                text, start + Self._inner_lit.min_offset
            )
            if at < 0:
                return (none, far)
            comptime if Self._inner_lit.max_offset >= 0:
                from_ = max(start, at - Self._inner_lit.max_offset)
        else:
            comptime if K == _Ask.prefix:
                from_ = self._prefix_find(text, start)
                if from_ < 0:
                    return (none, far)
                at = from_
            comptime if Self._strategy.required_byte >= 0 and (
                K == _Ask.byte or Self._ask_behind
            ):
                at = self._required_find(text, from_)
                if at < 0:
                    return (-1 if none < 0 else from_, far)
                comptime if Self._must_back >= 0:
                    # (`at` may be the byte alone, or a part of the literal
                    # that begins behind the literal's first byte.)
                    comptime lits = extract_required_literals(
                        Self.nfa, Self._strategy.required_byte
                    )
                    comptime WHOLE = not (
                        Self._use_rev_literal
                        or Self._use_runs
                        or (
                            lits.valid
                            and len(lits.lits) >= 2
                            and HAS_FAST_BYTE_SHUFFLE
                        )
                    )
                    from_ = max(
                        from_,
                        at
                        - Self._must_back
                        - (0 if WHOLE else Self._MUST_N - 1),
                    )
        return (from_, at)

    @always_inline
    def _short_absent_from[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Bool:
        """Is the text shorter than a vector, and without the byte that every
        match contains from `start` on? One look, before the scans of `_ask`
        load what they need for a long text."""
        comptime ONE = Self._lf_pivot[1] if (
            Self._ask_kind == _Ask.pivot
        ) else Self._strategy.required_byte
        comptime if ONE >= 0:
            return (
                len(input) < simd_width_of[DType.uint8]()
                and find_byte_short(input, UInt8(ONE), start) < 0
            )
        else:
            return False

    @no_inline
    def _ask_on[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Tuple[Int, Int]:
        """`_ask` out of line, for a question that comes later."""
        return self._ask[later=True](input, start)

    @always_inline
    def _listed_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], mut start: Int, mut at: Int) -> Bool:
        """`_asked_absent` for a list verb. The token lane does not ask where
        the byte is: one look, at what its first window is made of."""
        comptime if _lane_tok_asks[Self.pattern, Self.flags]():
            if Self._tok_all(len(input) - start):
                comptime if Self._window_must.b.n > 0:
                    # A literal: `ms`, not its `m` alone.
                    if start >= len(input):
                        return True
                    var w = TokWindow(len(input) - start)
                    w.base = start
                    return _probe_bits[Self._window_must](w.read(input)) == 0
                else:
                    return tok_absent(
                        input, start, UInt8(Self._strategy.required_byte)
                    )
        elif Self._TOK.ok and Self._ask_kind == _Ask.nothing:
            comptime if Self._use_scan_filter and Self._strategy.fprefix_len > 0:
                # Nor of a scan for a prefix that is not there.
                if Self._tok_all(len(input) - start):
                    return (
                        start > len(input)
                        or self._find_prefix_candidate(input, len(input), start)
                        < 0
                    )
        return self._asked_absent(input, start, at)

    @always_inline
    def _asked_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], mut start: Int, mut at: Int) -> Bool:
        """Is there no match from `start` on? Else `start` goes to where the
        search begins, and `at` to where `_ask` found its thing. Where a pattern has no
        such place `start` is not written: as a constant it takes the test of
        a leading `^` with it (13 ns of 25 on a version number)."""
        comptime if Self._ask_kind == _Ask.nothing:
            return False
        else:
            var q = self._ask(input, start)
            at = q[1]
            comptime if (
                (Self._ask_kind != _Ask.byte or Self._must_back >= 0)
                and Self._strategy.start_anchor != AnchorKind.bol
            ):
                start = q[0]
            return q[0] < 0

    @always_inline
    def _passed_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], mut start: Int, mut at: Int) -> Bool:
        """`_asked_absent` behind `_near_match`: what it knew holds as long as
        its attempts have not gone past the place."""
        comptime if Self._ask_kind == _Ask.nothing:
            return False
        else:
            if at >= 0:
                return False
            var q = self._ask_on(input, start)
            start = q[0]
            at = q[1]
            return q[0] < 0

    @always_inline
    def _run_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], mut start: Int) -> Bool:
        """The same for the class runs, whose first look at a text takes in
        NEAR_ASK_FIRST bytes. In a long text they are as fast as the question,
        but for those that end in a literal. Those behind a byte look for
        that one first in any text."""
        comptime if Self._RUN_PLAN.left == RunEdge.lead:
            start = next_lead[Self._RUN_PLAN, Self._RUN_FRONT](input, start)
            return start >= len(input)
        elif Self._ask_kind == _Ask.nothing:
            return False
        else:
            if len(input) - start <= NEAR_ASK_FIRST:
                return False
            comptime if Self._RUN_PLAN.tail_n < 2:
                if len(input) - start >= PLAN_ASKS_FIRST:
                    return False
            comptime if Self._near_eager and not Self._short_asks:
                if self._first_byte_hit(input.unsafe_get(start)):
                    return False
            var at = -1
            return self._asked_absent(input, start, at)

    @staticmethod
    @always_inline
    def _hint(at: Int) -> Int:
        """What `_lf_next_match` can use of the place `_ask` found, or -1."""
        comptime if (
            Self._ask_kind == _Ask.literal
            and not Self._use_lazy_lf
            or Self._ask_kind == _Ask.pivot
        ):
            return at if at < ASK_FAR else -1
        return -1

    @always_inline
    def _ask_again[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, mut gap: GapAt) -> Bool:
        """`_ask` behind a match, before the start plan is asked: is what
        every match contains missing from `pos` on? Only once the search has
        passed the place where it was seen last."""
        comptime if Self._ask_kind == _Ask.nothing:
            return False
        else:
            if pos <= gap.known or len(input) - pos >= ASK_WHOLE:
                return False
            var q = self._ask_on(input, pos)
            gap.known = q[1]
            return q[0] < 0

    @always_inline
    def _inner_find[
        origin: Origin, //, later: Bool = False
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """The required literal's first occurrence from `pos` on, or -1."""
        comptime if later:
            return _rare_scan_far[
                lit=Self._IL_LIT,
                cl=Self._IL_CL,
                off_a=Self._IL_PROBES[0],
                off_b=Self._IL_PROBES[1],
                alt=Self._IL_PROBES[2],
            ](input, pos)
        return simd_find_literal_lone[
            lit=Self._IL_LIT,
            cl=Self._IL_CL,
            off_a=Self._IL_PROBES[0],
            off_b=Self._IL_PROBES[1],
            alt=Self._IL_PROBES[2],
        ](input, pos)

    @always_inline
    def _prefix_find[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """`_scan_candidate`, asked by a verb."""
        comptime if Self._strategy.fprefix_len >= 2:
            comptime probes = select_probe_offsets(
                Self._fpre.bytes, Self._fpre.caseless
            )
            return simd_find_literal_lone[
                lit=Self._FPRE_LIT,
                cl=Self._FPRE_CL,
                off_a=probes[0],
                off_b=probes[1],
                alt=probes[2],
            ](input, pos)
        else:
            return self._scan_candidate(input, len(input), pos)

    @always_inline
    def _required_byte_absent[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Bool:
        """Is something that every match contains missing from `start` on?
        Always False, at comptime, for a pattern without a required byte."""
        comptime if Self._strategy.required_byte >= 0:
            return self._required_find(input, start) < 0
        else:
            return False

    @always_inline
    def _required_find[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> Int:
        """The first place at or behind `start` of what every match contains:
        the required byte (see `_compute_strategy`) in the strictest form
        that one scan can look for. -1: no match."""
        comptime BYTE = UInt8(Self._strategy.required_byte)
        comptime lits_full = extract_required_literals(
            Self.nfa, Self._strategy.required_byte
        )
        comptime lits = literal_alt_unpack(
            static_bytes[literal_alt_pack(lits_full)]()
        )
        comptime if Self._use_rev_literal or Self._use_runs:
            # (The literal has its own question, and the class runs are as
            # fast as a stricter one.)
            return simd_find_byte(input, BYTE, start)
        elif lits.valid and len(lits.lits) >= 2 and HAS_FAST_BYTE_SHUFFLE:
            # The chains the byte sits in (see extract_required_literals).
            var at = simd_find_byte(input, BYTE, start)
            if at < 0:
                return -1
            comptime LONGEST = _alt_longest(lits)
            return teddy_search_forward[alt=lits, want_end=False](
                input, max(start, at - LONGEST + 1)
            )[0]
        elif Self._MUST_N > 1:
            comptime if Self._MUST_N == 2 and Self._ask_behind:
                # In a short text the byte alone says nearly as much.
                if len(input) - start <= NEAR_ASK_FIRST:
                    return simd_find_byte(input, BYTE, start)
            comptime probes = select_probe_offsets(
                Self._must.bytes, Self._must.caseless
            )
            return simd_find_literal_lone[
                lit=Self._MUST_LIT,
                cl=Self._MUST_CL,
                off_a=probes[0],
                off_b=probes[1],
                alt=probes[2],
            ](input, start)
        else:
            var at = simd_find_byte(input, BYTE, start)
            comptime nexts = extract_required_next(
                Self.nfa, Self._strategy.required_byte
            )
            comptime if nexts[0] > 0:
                if at >= 0:
                    at = simd_find_then[first=BYTE, n=nexts[0], nexts=nexts[1]](
                        input, at
                    )
            return at

    @always_inline
    def _first_byte_hit(self, b: Byte) -> Bool:
        """Is `b` in the pattern's first-byte set?"""
        comptime FB = Self._first_byte_bitmap
        return _sbt_first_byte_test[FB, _sbt_single_byte(FB)](b)

    @no_inline
    def _bt_plan_next[
        origin: Origin, go: MutOrigin, //
    ](
        mut self,
        input: Span[Byte, origin],
        pos: Int,
        gap_at: Pointer[GapAt, go],
        mut far_at: Int,
    ) -> Int:
        """`_bt_next` where the start plan is asked. Out of line, with the
        walk's `GapAt` behind a pointer: a short text pays for neither."""
        ref gap = gap_at[]
        gap.begin()
        _ = gap.near_now()
        var c = self._plan_candidate(input, pos, gap, PLAN_ATTEMPT_COST // 4)
        if c >= 0 and not gap.seen and self._plan_first(input, pos):
            # An attempt may walk far before it misses what is not there.
            gap.seen = True
            if self._ask_required(input, c, gap):
                return -1
        if c < 0 or gap.credit >= 0:
            return c
        return self._bt_candidate(input, len(input), c, far_at)

    @always_inline
    def _bt_next[
        origin: Origin, //, close: Bool = False
    ](
        mut self,
        input: Span[Byte, origin],
        input_len: Int,
        pos: Int,
        mut gap: GapAt,
        mut far_at: Int,
    ) -> Int:
        """`_bt_candidate` behind the pattern's start plan, while that pays.
        A candidate is one more start the backtracker steps through either
        way, so it costs a quarter of an attempt on a table. Before both, the
        match from the end of a pattern that has one (`_use_end`). `close`:
        nobody has looked at the next bytes yet (`_near_match` does)."""
        comptime if Self._use_end:
            if gap.end_open and input_len - pos >= Self._end_min_rest:
                var m = self._end_next(input, pos, gap.end_open)
                if gap.end_open:
                    return m[0]
        comptime if Self._use_plan:
            if self._plan_worth(input, pos) and gap.on(pos):
                # The lane's own candidate first, however far: a match is very
                # often there, found at the price it always had. In a long text
                # it may spend its whole budget on a run before it misses what
                # every match contains, if that is not close by (`_ask`).
                if (
                    gap.near + gap.near_skip != 0
                    or self._plan_first(input, pos)
                    and not gap.seen
                    and gap.known - pos > NEAR_REQUIRED
                ):
                    return self._bt_plan_next(
                        input, pos, Pointer(to=gap), far_at
                    )
                gap.seen = True
                gap.near = 1
        return self._bt_candidate[close](input, input_len, pos, far_at)

    @always_inline
    def _bt_candidate[
        origin: Origin, //, close: Bool = False
    ](
        mut self,
        input: Span[Byte, origin],
        input_len: Int,
        pos: Int,
        mut far_at: Int,
    ) -> Int:
        """The backtracker search loops' next start candidate >= `pos`, or
        -1 when none remains: where a byte repeats (`_leading_repeat`),
        else the filter-prefix / Teddy scanner, else the required-literal
        window (`_use_bt_window`), else the first-byte class (this and the
        first answer `input_len` rather than -1, so the end position is
        still attempted), else `pos` itself.

        `far_at` belongs to one walk through `input`, 0 at its start. For
        `_use_bt_far` it goes down by one with every failed attempt
        (`_bt_failed`)."""
        comptime if Self._leading_repeat > 0:
            comptime K = Self._leading_repeat
            var c = find_repeated_byte[count=K](input, pos)
            comptime if Self._strategy.first_byte_useful:
                # Runs of a byte no match starts with (the blanks between
                # words, for `(\\w)\\1`) are stepped over whole.
                while c < input_len and not self._first_byte_hit(
                    input.unsafe_get(c)
                ):
                    c = self._next_candidate_pos(input, input_len, c)
                    c = find_repeated_byte[count=K](input, c)
            return c
        elif Self._use_scan_filter:
            return self._scan_candidate(input, input_len, pos)
        elif Self._use_bt_window:
            var from_ = pos + Self._bt_lit.min_offset
            var lit_pos: Int
            comptime if Self._BTL_N == 1:
                comptime b0 = Self._BTL_LIT[0]
                comptime if Self._BTL_CL[0]:
                    lit_pos = simd_find_any[n=2, targets={b0, b0 ^ 0x20, 0, 0}](
                        input, from_
                    )
                else:
                    lit_pos = simd_find_byte(input, b0, from_)
            else:
                lit_pos = simd_find_literal_rare[
                    lit=Self._BTL_LIT,
                    cl=Self._BTL_CL,
                    off_a=Self._BTL_PROBES[0],
                    off_b=Self._BTL_PROBES[1],
                    alt=Self._BTL_PROBES[2],
                ](input, from_)
            if lit_pos < 0:
                return -1
            var c = lit_pos - Self._bt_lit.max_offset
            return c if c > pos else pos
        elif Self._use_bt_far:
            if far_at > -FAR_FAILS:
                return self._bt_first_byte[close](input, input_len, pos)
            return self._bt_far(input, pos, far_at)
        else:
            return self._bt_first_byte[close](input, input_len, pos)

    @always_inline
    def _bt_failed[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int,
        mut far_at: Int,
        mut loops: Self._Loops,
    ) -> Int:
        """`_bt_fail_next` in a loop over `_bt_candidate`. What the attempts
        found out about a leading lookahead rules out more than one start."""
        comptime if Self._use_bt_far:
            far_at -= 1
        comptime if Self._loop_rows > 0:
            comptime ROWS = sbt_look_rows[Self._pat]()
            comptime if ROWS[0] >= 0:
                var p = pos
                comptime for i in range(SBT_LOOK_ROWS):
                    comptime if ROWS[2 * i] >= 0:
                        p = sbt_look_skip[ROWS[2 * i], ROWS[2 * i + 1]](
                            loops.addr(), p
                        )
                loops.alive()
                if p > pos:
                    return _scan_bump[Self._scan_step](input, p)
        return self._bt_fail_next(input, pos)

    @no_inline
    def _bt_far[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], pos: Int, mut far_at: Int) -> Int:
        """`_bt_candidate` for `_use_bt_far` after many failures: the start
        of the next match, from the lazy leftmost-first DFA, or -1."""
        var n = len(input)
        comptime if Self._has_far:
            if self._far_lf.at == 0:
                # Counted over all searches: short inputs add up.
                self._far_lf.asked += 1
                if self._far_lf.asked <= FAR_FAILS_COLD and far_at != FAR_NOW:
                    return self._bt_first_byte(input, n, pos)
                self._far_lf.build(runtime_nfa[Self._pat]())
        try:
            var p = self._llf_candidate(input, n, pos)
            var read = self._rt_llf().fwd.bytes
            var gap = GapAt(Self._use_plan)
            var quiet = QuietNotes()
            var end = self._llf_find_end(
                input, p, Pointer(to=gap), Pointer(to=quiet)
            )[0]
            if end < 0:
                return -1
            read = self._rt_llf().fwd.bytes - read
            var start = self._rt_llf().rev_find_start(
                self._rt_nfa(), input, end, p
            )
            assert start >= 0, "lazy reverse DFA lost the match start"
            if read > 4 * (start - pos) + FAR_SLACK:
                far_at = FAR_OFF
            elif start - pos < FAR_NEAR:
                far_at = 0
            return start
        except EngineGaveUp:
            # Not on this input. The candidates are what they were.
            far_at = FAR_GONE
            return self._bt_first_byte(input, n, pos)

    @always_inline
    def _bt_first_byte[
        origin: Origin, //, close: Bool = False
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """`_bt_candidate` without a literal to look for."""
        comptime if Self._use_word_start:
            return self._next_word_start(input, pos)
        elif Self._strategy.first_byte_useful:
            return self._next_candidate_pos[close](input, input_len, pos)
        else:
            return pos

    @always_inline
    def _next_word_start[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """`_next_candidate_pos` for `_use_word_start` patterns: the next
        of those positions that begins a word."""
        comptime km = class_masks(
            bitcast[DType.uint64, 4](Self._first_byte_bitmap)
        )
        comptime wm = class_masks(WORD_BITS)
        return find_word_start[
            kind=km[0], t0=km[1], t1=km[2], wkind=wm[0], w0=wm[1], w1=wm[2]
        ](input, pos)

    @always_inline
    def _bt_fail_next[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int) -> Int:
        """Where the backtracker search loops resume after the attempt at
        `pos` failed: past `pos`'s run of the pattern's leading loop class
        when it has one (`_lead_loop_class` — every later start in the run
        fails too; `(?m)\\w+$` tries each word once, not each letter),
        else the next position."""
        comptime lead = Self._lead_loop
        comptime if lead[0]:
            comptime if not lead[2]:
                # The loop is behind a narrower first byte: the skip needs
                # an attempt that got past it (`[a-z]\\w*=` on `1a=`).
                if pos >= len(input) or not self._first_byte_hit(
                    input.unsafe_get(pos)
                ):
                    return _scan_bump[Self._scan_step](input, pos)
            var p = _past_run[lead[1]](input, pos)
            if p == pos:
                return _scan_bump[Self._scan_step](input, pos)
            return p
        else:
            return _scan_bump[Self._scan_step](input, pos)

    def _next_candidate_pos[
        origin: Origin, //, close: Bool = False
    ](self, input: Span[Byte, origin], input_len: Int, pos: Int) -> Int:
        """Next position >= pos whose byte is in the pattern's first-byte
        set, or input_len when none remains (the end position is still
        attempted, mirroring the DFA search prefilter's contract).

        Vectorized shufti/truffle class scan where the target has a native
        byte shuffle; scalar bitmap walk elsewhere. Only meaningful when
        Self._strategy.first_byte_useful is True.
        """
        comptime fb = bitcast[DType.uint64, 4](Self._first_byte_bitmap)
        comptime FN = bits_count(fb)
        comptime if FN == 0:
            # No byte can start a match — the pattern leads with a class
            # that holds nothing (`[^\\s\\S]`). Only the end position is
            # left for the caller to try.
            return input_len
        elif FN <= 3:
            # A set of one to three bytes: direct compares (memchr2/3),
            # four vectors per iteration, instead of nibble shuffles.
            var from_ = pos
            comptime if close and bits_prob(fb) >= CLOSE_COMMON:
                # Common ones are close by, and the scan is a call.
                while from_ < min(input_len, pos + NEAR_CLOSE):
                    if _sbt_first_byte_test[Self._first_byte_bitmap, -1](
                        input.unsafe_get(from_)
                    ):
                        return from_
                    from_ += 1
            var r = simd_find_any[n=FN, targets=few_bytes(fb)](input, from_)
            return r if r >= 0 else input_len
        elif HAS_FAST_BYTE_SHUFFLE:
            comptime km = class_masks(fb)
            # Scalar peek first (same rationale as the DFA search
            # prefilters): on dense-candidate text the byte at pos already
            # qualifies almost every call, and the peek resolves that in a
            # few instructions versus the vector kernel's fixed cost.
            if pos < input_len and not _class_contains[
                kind=km[0], t0=km[1], t1=km[2]
            ](input.unsafe_get(pos)):
                return find_in_class[kind=km[0], t0=km[1], t1=km[2]](
                    input, pos + 1
                )
            return pos
        else:
            var p = pos
            while p < input_len:
                var b = input.unsafe_get(p)
                var byte_idx = Int(b) >> 3
                var bit_idx = UInt8(Int(b) & 7)
                if (
                    Self._first_byte_bitmap[byte_idx] & (UInt8(1) << bit_idx)
                ) != 0:
                    return p
                p += 1
            return input_len

    # --- Groups by name ---------------------------------------------------
    #
    # `MatchResult[num_slots]` knows how many groups there are and nothing
    # else, so everything about NAMES lives here, on the type that has the
    # pattern. All of it is static and reads `group_name_table` — the
    # table replace() templates resolve `\\g<name>` with — inside the
    # method that needs it: a program that never asks for a name
    # elaborates none of this and carries no table.

    comptime Match = MatchResult[Self._num_slots]
    """What the verbs return for one match. The type a callback of
    `replace` takes: `def f(m: Regex[p].Match) -> String`."""

    comptime group_count = Self._group_count
    """Number of capture groups in the pattern, named or not (Python's
    `Pattern.groups`)."""

    @staticmethod
    def group_index[name: String]() -> Int:
        """The number of the group called `name`, resolved at compile
        time: `Regex[p].group_index["year"]()` is a constant, and a name
        the pattern does not define is a COMPILE error."""
        comptime TABLE = group_name_table(Self.pattern, Self.flags.value)
        comptime idx = named_group_index(TABLE, name, Self.pattern)
        return idx

    @staticmethod
    def group_index(name: String) -> Int:
        """The number of the group called `name`, looked up at run time;
        -1 when the pattern has no such group. -1 is an index every
        `MatchResult` accessor already answers for ("", `(-1, -1)`,
        False), so `m.group_str(input, R.group_index(name))` needs no
        check, and like the verbs this does not raise."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        return group_table_find(NAMES.as_bytes(), name.as_bytes())

    @staticmethod
    def group_names() -> List[String]:
        """The name of every group, indexed by group NUMBER: entry `n` is
        group `n`'s name, "" when it has none. Entry 0 is the whole match
        and always "", so the list has `group_count + 1` entries and
        lines up with the indexes `MatchResult`'s accessors take."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        var names = List[String](capacity=Self._group_count + 1)
        for _ in range(Self._group_count + 1):
            names.append(String())
        var table = NAMES.as_bytes()
        var p = 0
        while p + 4 <= len(table):
            var name_len = Int(table[p]) | (Int(table[p + 1]) << 8)
            var index = Int(table[p + 2]) | (Int(table[p + 3]) << 8)
            names[index] = string_of(span_cut(table, p + 4, p + 4 + name_len))
            p += 4 + name_len
        return names^

    @staticmethod
    def groupdict[
        origin: ImmOrigin, //
    ](m: MatchResult[Self._num_slots], input: StringSpan[origin]) -> Dict[
        String, StringSpan[origin]
    ]:
        """Python's `Match.groupdict()`: the text of every NAMED group of
        match `m` over `input`, by name, as views into `input` (the names
        are owned). A group that did not participate maps to "" (as
        `group_str` reads it; Python's default is None) — ask
        `group_matched` to tell that from an empty capture. Empty for a
        failed match or a pattern without named groups."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        var out = Dict[String, StringSpan[origin]]()
        if not m.matched:
            return out^
        var table = NAMES.as_bytes()
        var bytes = input.as_bytes()
        var p = 0
        while p + 4 <= len(table):
            var name_len = Int(table[p]) | (Int(table[p + 1]) << 8)
            var index = Int(table[p + 2]) | (Int(table[p + 3]) << 8)
            out[
                string_of(span_cut(table, p + 4, p + 4 + name_len))
            ] = m.group_str(bytes, index)
            p += 4 + name_len
        return out^

    @staticmethod
    def group_str[
        origin: ImmOrigin, //, name: String
    ](m: MatchResult[Self._num_slots], input: StringSpan[origin]) -> StringSpan[
        origin
    ]:
        """`m.group_str(input, n)` for the group called `name`. The name
        is a compile-time parameter — `re.group_str["year"](m, input)` —
        so it costs what the number costs and a typo does not compile."""
        return m.group_str(input.as_bytes(), Self.group_index[name]())

    @staticmethod
    def group_str[
        origin: Origin, //, name: String
    ](m: MatchResult[Self._num_slots], input: Span[Byte, origin]) -> StringSpan[
        ImmOrigin(origin)
    ]:
        """`group_str[name]` over a byte span."""
        return m.group_str(input, Self.group_index[name]())

    @staticmethod
    def group_span[
        name: String
    ](m: MatchResult[Self._num_slots]) -> Tuple[Int, Int]:
        """`m.group_span(n)` for the group called `name` (compile-time
        name, see `group_str`)."""
        return m.group_span(Self.group_index[name]())

    @staticmethod
    def group_matched[name: String](m: MatchResult[Self._num_slots]) -> Bool:
        """`m.group_matched(n)` for the group called `name` (compile-time
        name, see `group_str`)."""
        return m.group_matched(Self.group_index[name]())

    # --- Introspection -------------------------------------------------------

    @staticmethod
    def _explain_bytes(
        bytes: List[UInt8], caseless: List[Bool] = List[Bool]()
    ) -> String:
        """`bytes` between double quotes: printable ASCII as itself, a
        quote or backslash escaped, anything else as `\\xHH`; followed by
        " (caseless)" when a position matches both ASCII cases."""
        var digits = "0123456789abcdef".as_bytes()
        var out = String('"')
        for b in bytes:
            if b == 34 or b == 92:
                out += "\\"
                out += chr(Int(b))
            elif b >= 32 and b < 127:
                out += chr(Int(b))
            else:
                out += "\\x"
                out += chr(Int(digits[Int(b) >> 4]))
                out += chr(Int(digits[Int(b) & 15]))
        out += '"'
        for c in caseless:
            if c:
                out += " (caseless)"
                break
        return out^

    @staticmethod
    def _explain_text() -> String:
        """Comptime: the text of `explain()`. Mirrors the `comptime if`
        chains of `match()` and `search()` and the candidate scanners —
        when a lane is added or reordered there, change it here (the
        `explain()` pins in test_explain fail otherwise)."""
        var out = String("pattern: ")
        # One line whatever the pattern holds: the newlines and tabs of a
        # (?x) pattern are written as escapes.
        var pat = materialize[Self.pattern]()
        var pat_bytes = pat.as_bytes()
        var chunk = 0
        for i in range(len(pat_bytes)):
            var b = pat_bytes[i]
            if b == 10 or b == 13 or b == 9:
                out += StringSpan(
                    unsafe_from_utf8=span_cut(pat_bytes, chunk, i)
                )
                out += "\\n" if b == 10 else ("\\r" if b == 13 else "\\t")
                chunk = i + 1
        out += StringSpan(
            unsafe_from_utf8=span_cut(pat_bytes, chunk, len(pat_bytes))
        )
        out += "\n"

        var letters = String()
        comptime if Self.flags.ignorecase():
            letters += "i"
        comptime if Self.flags.multiline():
            letters += "m"
        comptime if Self.flags.dotall():
            letters += "s"
        comptime if Self.flags.verbose():
            letters += "x"
        comptime if Self.flags.unicode():
            letters += "u"
        comptime if Self.flags.crlf():
            letters += "R"
        out += "flags: " + (letters if letters.byte_length() > 0 else "none")
        out += "\n"
        comptime if Self._is_unicode:
            out += "mode: UTF-8\n"
        else:
            out += "mode: bytes\n"

        out += String("groups: ", Self._group_count, "\n")
        var names = Self.group_names()
        var named = String()
        for i in range(len(names)):
            if names[i].byte_length() > 0:
                if named.byte_length() > 0:
                    named += " "
                named += String(i, "=", names[i])
        out += "group names: " + (named if named.byte_length() > 0 else "none")
        out += "\n"
        comptime nfa_states = len(Self.nfa.states)
        out += String("nfa states: ", nfa_states, "\n")

        # match(): the chain of `match()` and `_dfa_full_match`.
        comptime walk = "heap-stack backtracker" if (
            Self._wide
        ) else "backtracker"
        var match_engine = String(walk)
        var match_fallback = String("none")
        comptime if Self._strategy.use_sandwich_match:
            match_engine = "literal sandwich"
        elif Self._strategy.use_simd_literal:
            match_engine = "SIMD literal"
        elif Self._whole_run == 1:
            match_engine = "class run"
        elif Self._strategy.use_dfa:
            comptime if Self._strategy.use_teddy:
                match_engine = "Teddy"
            elif Self._strategy.use_sheng:
                match_engine = String("Sheng DFA (", Self._SHENG_CAP, " lanes)")
            elif Self._strategy.use_eager_dfa:
                match_engine = "eager DFA"
            else:
                match_engine = "lazy DFA"
                match_fallback = "Pike VM"
        elif Self._has_backref:
            match_fallback = "heap-stack backtracker"
        elif not Self._one_walk:
            match_fallback = "Pike VM"
        comptime if Self._whole_run == 2:
            match_engine += String(
                ", class run from ", WHOLE_WIDE_MIN, " bytes"
            )
        out += "match engine: " + match_engine + "\n"
        out += "match fallback: " + match_fallback + "\n"

        comptime if Self._mid.byte_length() > 0:
            out += "searches: at the start, then without the arm `^`\n"

        # The search-family verbs: the chain of `search()`.
        var search_engine = String(walk)
        var search_fallback = String("none")
        comptime if Self._use_runs:
            search_engine = "class runs"
        elif Self._use_words:
            search_engine = String(
                "word list (" if Self._LIST_PLAN.words else "literal list (",
                Self._LIST_PLAN.n,
                ")",
            )
        elif Self._strategy.use_simd_literal:
            search_engine = "SIMD literal"
        elif Self._use_lf_lane:
            comptime if Self._use_lazy_lf:
                search_engine = "lazy leftmost-first DFA"
                search_fallback = "Pike VM"
            elif Self._use_dfa_span:
                search_engine = "leftmost-first DFA + backtracker captures"
                comptime if not Self._one_walk:
                    search_fallback = "Pike VM"
            else:
                search_engine = "leftmost-first DFA"
            comptime if Self._use_lf_sheng:
                search_engine += String(
                    " (Sheng, ", Self._LF_SHENG_CAP, " lanes)"
                )
        elif Self._strategy.use_teddy:
            search_engine = "Teddy"
        elif Self._has_backref:
            search_fallback = "heap-stack backtracker"
        elif Self._never_raises:
            pass
        elif Self._use_bt_far:
            search_engine += " + lazy leftmost-first DFA"
            search_fallback = "Pike VM"
        else:
            search_fallback = "Pike VM"

        # How those verbs find the positions worth an attempt: the
        # candidate scanners of `_lf_next_match` / `_lf_candidate`,
        # `_llf_find_end`, `_search_impl` / `_bt_candidate` and the
        # Teddy / lazy-DFA loops, in the order each lane consults them.
        var prefilter = List[String]()
        var prefix_scan = String("Teddy prefix")
        comptime if Self._strategy.fprefix_len > 0:
            prefix_scan = "literal prefix " + Self._explain_bytes(
                materialize[Self._fpre.bytes](),
                materialize[Self._fpre.caseless](),
            )
        elif Self._prefix_fp.valid:
            prefix_scan = "fingerprint"
        comptime if (
            Self._use_runs
            or Self._strategy.use_simd_literal
            or Self._strategy.start_anchor == AnchorKind.bol
        ):
            # The literal scan is the engine; a `^` pattern is tried at
            # offset 0 only.
            pass
        elif Self._use_end:
            prefilter.append("from the end")
        comptime if (
            Self._strategy.use_simd_literal
            or Self._strategy.start_anchor == AnchorKind.bol
        ):
            pass
        elif Self._use_words:
            pass
        elif Self._use_fp:
            prefilter.append("fingerprint")
            comptime if Self._use_bits:
                prefilter.append("start masks")
        elif Self._use_bits:
            prefilter.append("start masks")
        elif Self._use_gap:
            prefilter.append("gap before a rare part")
        # ...and the scan of the lane behind it.
        comptime if Self._use_words:
            prefilter.append(
                "bucket masks" if Self._LIST_PLAN.k > 0 else "grams"
            )
        elif (
            Self._strategy.use_simd_literal
            or Self._strategy.start_anchor == AnchorKind.bol
        ):
            pass
        elif Self._use_lazy_lf:
            comptime if Self._use_scan_filter:
                prefilter.append(prefix_scan)
            elif Self._strategy.start_anchor == AnchorKind.bol_multiline:
                prefilter.append("line starts")
            elif Self._strategy.first_byte_useful:
                prefilter.append("first-byte set")
        elif Self._use_lf_lane:
            comptime if Self._use_scan_filter:
                prefilter.append(prefix_scan)
            else:
                comptime if Self._use_rev_inner:
                    prefilter.append(
                        "reverse-inner literal "
                        + Self._explain_bytes(
                            materialize[Self._inner_lit.bytes](),
                            materialize[Self._inner_lit.caseless](),
                        )
                    )
                elif Self._use_rev_literal:
                    prefilter.append(
                        "inner literal "
                        + Self._explain_bytes(
                            materialize[Self._inner_lit.bytes](),
                            materialize[Self._inner_lit.caseless](),
                        )
                    )
                comptime if (
                    Self._strategy.start_anchor == AnchorKind.bol_multiline
                ):
                    prefilter.append("line starts")
                elif Self._lf_pivot[0] >= 0:
                    prefilter.append("pivot byte")
                elif (
                    Self._use_dfa_span and Self._strategy.first_byte_useful
                ) or Self._lf_restart_stops[0] >= 0:
                    prefilter.append("first-byte set")
        elif Self._strategy.use_teddy:
            pass
        else:
            comptime if Self._bt_by_line:
                prefilter.append("line starts")
                comptime if Self._use_scan_filter:
                    prefilter.append(prefix_scan)
            elif Self._leading_repeat > 0:
                prefilter.append("repeated byte")
            elif Self._use_scan_filter:
                prefilter.append(prefix_scan)
            elif Self._use_bt_window:
                prefilter.append(
                    "literal window "
                    + Self._explain_bytes(
                        materialize[Self._bt_lit.bytes](),
                        materialize[Self._bt_lit.caseless](),
                    )
                )
            elif Self._use_word_start:
                prefilter.append("word starts")
            elif Self._strategy.first_byte_useful:
                prefilter.append("first-byte set")
        out += "search engine: " + search_engine + "\n"
        out += "search fallback: " + search_fallback + "\n"
        out += "prefilter: "
        if len(prefilter) == 0:
            out += "none"
        for i in range(len(prefilter)):
            if i > 0:
                out += ", "
            out += prefilter[i]
        out += "\n"

        comptime if Self._strategy.required_byte >= 0:
            comptime required = Self._strategy.required_byte
            var one = List[UInt8]()
            one.append(UInt8(required))
            out += "required byte: " + Self._explain_bytes(one) + "\n"
        else:
            out += "required byte: none\n"

        comptime if Self._strategy.start_anchor == AnchorKind.bol:
            out += "start anchor: ^\n"
        elif Self._strategy.start_anchor == AnchorKind.bol_multiline:
            out += "start anchor: (?m)^\n"
        elif Self._strategy.start_anchor == AnchorKind.bol_crlf:
            out += "start anchor: (?mR)^\n"
        else:
            out += "start anchor: none\n"

        # Table sizes; "-" for a table this pattern does not build (the
        # shape is not a DFA's, or the determinization passed its cap).
        out += "dfa states: classic="
        comptime if Self._edfa.valid:
            comptime classic_states = Self._edfa.num_states
            out += String(classic_states)
        else:
            out += "-"
        out += " leftmost-first="
        comptime if Self._lfdfa.valid:
            comptime lf_states = Self._lfdfa.num_states
            out += String(lf_states)
        else:
            out += "-"
        out += " reverse="
        comptime if Self._rdfa.valid:
            comptime reverse_states = Self._rdfa.num_states
            out += String(reverse_states)
        else:
            out += "-"
        out += "\n"
        return out^

    @staticmethod
    def explain() -> String:
        """Which engines this pattern resolved to, as text: one
        `key: value` line per fact, built at compile time from the
        selection flags and stored as a string constant. A program that
        does not call it pays nothing for it; one that does elaborates
        every table the lines mention.

            pattern: (\\d+)-(\\d+)
            flags: none                    the RegexFlags parameter,
                                           less UCP and VERSION1
            mode: bytes                    or UTF-8, for (?u) / (*UTF8)
            groups: 2
            group names: none              or 1=year 2=month
            nfa states: 10
            match engine: backtracker
            match fallback: none
            search engine: leftmost-first DFA + backtracker captures
            search fallback: none
            prefilter: pivot byte
            required byte: "-"             a byte every match contains
            start anchor: none             or ^, (?m)^, (?mR)^
            dfa states: classic=4 leftmost-first=4 reverse=4

        (the comments are not part of the text; on a target with a byte
        shuffle the search engine line ends " (Sheng, 16 lanes)"). Every
        line ends with a newline, the last one included.

        `match engine` (what `match()` runs) is one of: literal sandwich,
        SIMD literal, Teddy, Sheng DFA (N lanes), eager DFA, lazy DFA,
        backtracker. `search engine` (search, finditer, findall, spans,
        replace, split) is one of: SIMD literal, leftmost-first DFA,
        leftmost-first DFA + backtracker captures, lazy leftmost-first
        DFA — each optionally followed by "(Sheng, N lanes)" — Teddy,
        backtracker. A fallback is the engine a verb continues
        on when its first one gives up (budget, state cap, stack guard).
        `prefilter` lists how the search verbs find candidate starts:
        literal prefix "..", Teddy prefix, inner literal "..",
        reverse-inner literal "..", pivot byte, line starts, literal
        window "..", word starts, first-byte set, or none; a literal is
        followed by " (caseless)" when it matches both ASCII cases.

        The keys, their order and these value names are stable; the
        numbers and the choice of engine are whatever this build of the
        library makes of the pattern (the Sheng and Teddy lanes exist
        only on targets with a native byte shuffle). New lines are added
        at the end. To pin a lane in a test, look for a whole line:
        `"search engine: leftmost-first DFA\\n" in R.explain()`.
        """
        comptime TEXT = static_bytes[Self._explain_text()]()
        return String(TEXT)

    def _pike_match(
        self, input: String, start: Int = 0
    ) -> MatchResult[Self._num_slots]:
        """`_pike_match` for a String (the tests call it with literals)."""
        return self._pike_match(input.as_bytes(), start)

    @no_inline
    def _pike_match[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int = 0) -> MatchResult[
        Self._num_slots
    ]:
        """PikeVM fallback for match when backtracker exhausts budget."""
        return pike_run[Self._num_slots, Self._may_look](
            nfa_bytes[Self._pat](), input, start, full=True
        )

    @no_inline
    def _pike_prefix[
        origin: Origin, //
    ](self, input: Span[Byte, origin], start: Int) -> MatchResult[
        Self._num_slots
    ]:
        """`match_prefix` on the Pike VM."""
        return pike_run[Self._num_slots, Self._may_look](
            nfa_bytes[Self._pat](), input, start
        )

    def _pike_search(
        self, input: String, start_pos: Int = 0
    ) -> MatchResult[Self._num_slots]:
        """`_pike_search` for a String (the tests call it with literals)."""
        return self._pike_search(input.as_bytes(), start_pos)

    @no_inline
    def _pike_search[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        start_pos: Int = 0,
        earliest: Bool = False,
    ) -> MatchResult[Self._num_slots]:
        """PikeVM fallback for search when backtracker exhausts budget;
        `earliest`: for is_match(), see `_execute_with_bufs`."""
        return pike_run[Self._num_slots, Self._may_look](
            nfa_bytes[Self._pat](),
            input,
            start_pos,
            unanchored=True,
            earliest=earliest,
        )

    @always_inline
    def _pike_each[
        origin: Origin,
        //,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
    ](
        self,
        input: Span[Byte, origin],
        start: Int,
        f: F,
        first: Int,
        after_match: Bool,
    ):
        """`_each_match` on the Pike VM, from `start`: what an engine that
        gave up continues on. `after_match`: the last match ended there;
        `first` is where the verb started."""
        # As the sign of `start`, not as one more argument of the call: a
        # pattern that cannot match empty has no use for it, and its loops
        # keep the registers they had.
        var at = start
        comptime if Self._can_be_empty:
            if after_match:
                at = ~start
        # Nor does an empty match count there if `_refused` says so.
        comptime if Self._refuses:
            if Self._refused(input, start, first):
                at = ~start
        self._pike_each_from(input, at, f)

    @no_inline
    def _pike_each_from[
        origin: Origin,
        //,
        F: def(Int, Int, var Array[Int, Self._num_slots]) -> Bool,
    ](self, input: Span[Byte, origin], start: Int, f: F):
        """`_pike_each`; `~p` for a `start` at `p` where an empty match does
        not count."""
        var nfa = runtime_nfa[Self._pat]()
        var num_states = len(nfa.states)
        var vm = PikeVM[Self._num_slots, Self._may_look](nfa^)
        var bufs = _VMBuffers(num_states, Self._num_slots)
        # One input for the whole loop: lookahead tables last it.
        bufs.look.keep = True
        var pos = start
        var behind = -1
        comptime if Self._can_be_empty:
            if start < 0:
                pos = ~start
                behind = pos
        while pos <= len(input):
            var result = vm._execute_with_bufs(
                input, pos, bufs, unanchored=True
            )
            if not result.matched:
                # Unanchored: a miss covers every start >= pos.
                return
            var s = result.start
            var e = result.end
            # `start` as `first`: an empty match there counts, unless it is
            # the negative form, which is no position.
            if Self._skip_empty(input, s == e, e, pos, behind, start):
                continue
            if not f(s, e, result.slots.copy()):
                return
            pos = e if e > s else _scan_bump[Self._scan_step](input, e)

    # The list verbs on the Pike VM alone: the reference the tests compare
    # the lanes with. No verb calls them.

    def _pike_finditer(
        self, input: StringSpan[_]
    ) -> List[MatchResult[Self._num_slots]]:
        """`finditer` on the Pike VM."""
        var results = List[MatchResult[Self._num_slots]]()

        def add(
            start: Int, end: Int, var slots: Array[Int, Self._num_slots]
        ) {mut results} -> Bool:
            results.append(
                MatchResult[Self._num_slots](
                    matched=True, start=start, end=end, slots=slots^
                )
            )
            return True

        self._pike_each(input.as_bytes(), 0, add, 0, False)
        return results^

    def _pike_findall[
        origin: ImmOrigin, //
    ](self, input: StringSpan[origin]) -> List[StringSpan[origin]]:
        """`findall` on the Pike VM."""
        var results = List[StringSpan[origin]]()
        for m in self._pike_finditer(input):
            Self._findall_append(
                results, input.as_bytes(), m.start, m.end, m.slots
            )
        return results^

    def _pike_replace(
        self, input: String, replacement: StringSpan[_]
    ) -> String:
        """`replace` on the Pike VM."""
        comptime NAMES = static_bytes[
            group_name_table(Self.pattern, Self.flags.value)
        ]()
        var output = Sheet(input.byte_length())
        var bytes = input.as_bytes()
        var prev_end = 0
        for m in self._pike_finditer(input):
            output.put(bytes, prev_end, m.start)
            expand_template(
                output,
                replacement.as_bytes(),
                NAMES.as_bytes(),
                bytes,
                m.start,
                m.end,
                m.slots,
            )
            prev_end = m.end
        output.put(bytes, prev_end, len(bytes))
        return output.take()

    def _pike_split[
        origin: ImmOrigin, //
    ](self, input: StringSpan[origin]) -> List[StringSpan[origin]]:
        """`split` on the Pike VM."""
        var parts = List[StringSpan[origin]]()
        var bytes = input.as_bytes()
        var prev_end = 0
        for m in self._pike_finditer(input):
            parts.append(text_of(span_cut(bytes, prev_end, m.start)))
            prev_end = m.end
        parts.append(text_of(span_cut(bytes, prev_end, len(bytes))))
        return parts^
