"""Pike VM executor for NFA-based regex matching.

Simulates the NFA in parallel: at each input position, all active
states are advanced simultaneously. Each thread carries its own
capture group slots. Uses a generation counter for O(1) duplicate
detection without per-step reset.

Slots are stored in a flat array (stride = num_slots) to avoid
per-state heap allocations. SAVE states use in-place modification
with restore-on-return to eliminate slot copying.
"""

from .raw import Raw
from .constants import (
    CHAR_NEWLINE,
    ascii_to_lower,
    is_crlf_line_end,
    is_crlf_line_start,
    is_word_byte,
)
from .fallback import SBT_BACKREF_CREDIT, SbtMemo
from .utf8 import backref_icase_unicode, inside_char, word_sides_in
from .nfa import NFA, NFAState, NFAStateKind, nfa_unpack
from .ast import AnchorKind
from .result import MatchResult
from std.collections import Array
from std.memory import unsafe_memset
from std.memory.alloc import unsafe_alloc


# What the walks of lookaheads may spend per byte of the input before a table
# is built, which costs about as much.
comptime LOOK_STEPS = 8
comptime LOOK_STEPS_MIN = 4096


struct _LookTab(Copyable):
    """The answers of one lookahead over one input (`PikeVM._look_tab`)."""

    var state: Int
    var supported: Bool
    var saves: Bool
    """The body writes a slot."""
    var ok: List[UInt8]
    """A byte per position: does the body match starting there."""
    var slots: List[Int]
    """With `saves`, a row per position: the slots that match writes, and -1."""

    def __init__(out self, state: Int):
        self.state = state
        self.supported = False
        self.saves = False
        self.ok = List[UInt8]()
        self.slots = List[Int]()


struct _LookMemo(Copyable):
    """What a `_VMBuffers` remembers about lookaround bodies whose
    heap-stack walk ran out of its allowance (`hbt_look_steps`) — the
    pathological lane, where the Pike VM used to pay, at EVERY position,
    for the abandoned walk and then for a nested simulation over the rest
    of the input: quadratic per search (`(?=(a+)+b)a` over 5000 `a`s took
    0.94 s).

    `state` — the lookaround state whose walk last gave up: its next
    evaluations skip the walk. `tabs` — the tables of the lookaheads that
    were asked for one, for the input at (`addr`, `len`). They answer the
    assertion outright, with what it captures.

    `spent` — the steps of the walks of lookaheads so far. Each may be cheap
    and all of them together quadratic (`\\d(?=(?:\\d{3})+(?!\\d))` on one long
    number walks to its end from every digit), so past LOOK_STEPS a byte the
    table is asked first.

    The tables are dropped at the start of every top-level execution
    unless `keep` is set: a verb that runs several executions over ONE
    input with one `_VMBuffers` (the finditer / replace / split loops)
    sets it, and they then last the verb. They are still keyed by the
    input's address and length, but that is not a licence to keep them
    across inputs — another input can sit at the same address with the
    same length.
    """

    var state: Int
    var keep: Bool
    var addr: Int
    var len: Int
    var spent: Int
    var tabs: List[_LookTab]

    def __init__(out self):
        self.state = -1
        self.keep = False
        self.addr = 0
        self.len = 0
        self.spent = 0
        self.tabs = List[_LookTab]()


struct _VMBuffers(Copyable):
    """Pre-allocated buffers for Pike VM execution.

    Avoids re-allocating Lists on every `_execute_with_bufs` call. The generation
    counter makes gen array reusable without clearing.
    """

    var current_states: List[Int]
    var current_slot_data: List[Int]
    var next_states: List[Int]
    var next_slot_data: List[Int]
    var gen: List[Int]
    var gen_counter: Int
    var temp_slots: List[Int]
    var best_slots: List[Int]
    var init_slots: List[Int]
    var work: List[Int]
    """`PikeVM._add_state`'s explicit stack (empty between calls)."""
    var snaps: List[Int]
    """Slot rows `_add_state` saved across a kept lookaround."""
    var look: _LookMemo
    var num_states: Int
    var num_slots: Int
    var stride: Int
    """Per-thread slot stride: num_slots capture slots plus one extra slot
    carrying the thread's match START position, so unanchored execution can
    report where the winning thread began."""

    def __init__(out self, num_states: Int, num_slots: Int):
        var stride = num_slots + 1
        self.current_states = List[Int](capacity=num_states)
        self.current_slot_data = List[Int](capacity=num_states * stride)
        self.next_states = List[Int](capacity=num_states)
        self.next_slot_data = List[Int](capacity=num_states * stride)
        self.gen = List[Int](length=num_states, fill=0)
        self.gen_counter = 0
        self.temp_slots = List[Int](length=stride, fill=-1)
        self.best_slots = List[Int](length=stride, fill=-1)
        self.init_slots = List[Int](length=stride, fill=-1)
        self.work = List[Int]()
        self.snaps = List[Int]()
        self.look = _LookMemo()
        self.num_states = num_states
        self.num_slots = num_slots
        self.stride = stride

    def reset(mut self):
        """Reset buffers for a new _execute call. O(1) — no clearing needed."""
        self.current_states.clear()
        self.current_slot_data.clear()
        self.next_states.clear()
        self.next_slot_data.clear()
        unsafe_memset(self.best_slots.unsafe_ptr(), -1, self.stride)

    @always_inline
    def swap(mut self):
        """The threads for the next position become the current ones."""
        swap(self.current_states, self.next_states)
        swap(self.current_slot_data, self.next_slot_data)


struct _LatePike[num_slots: Int, looks: Bool = True](Movable):
    """A `PikeVM` with its buffers that is built when it is first needed:
    an address, 0 until then.

    Two empty `List`s in its place cost every verb call two out-of-line
    destructor calls (~40 instructions, on calls of 100), and an `Optional`
    more. Here a call that builds nothing pays one store and one test."""

    var _at: Int

    @always_inline
    def __init__(out self):
        self._at = 0

    @always_inline
    def __deinit__(deinit self):
        if self._at != 0:
            _late_pike_free[Self.num_slots, Self.looks](self._at)

    @always_inline
    def built(self) -> Bool:
        return self._at != 0

    def build(mut self, var nfa: NFA, keep_look: Bool):
        """Builds the VM (once). `keep_look`: all its runs are over one
        input, so the lookahead tables last (`_LookMemo.keep`)."""
        assert self._at == 0, "the Pike VM is already built"
        var bufs = _VMBuffers(len(nfa.states), Self.num_slots)
        bufs.look.keep = keep_look
        var p = unsafe_alloc[_PikeStore[Self.num_slots, Self.looks]](1)
        # (In place, as `FarLF.build` does.)
        Pointer(to=p[].vm).unsafe_write(
            PikeVM[Self.num_slots, Self.looks](nfa^)
        )
        Pointer(to=p[].bufs).unsafe_write(bufs^)
        self._at = Int(p)

    def run(
        mut self,
        input: Span[Byte, _],
        pos: Int,
        end_at: Int = -1,
        unanchored: Bool = False,
    ) -> MatchResult[Self.num_slots]:
        """`PikeVM._execute_with_bufs` on the built VM."""
        assert self._at != 0, "the Pike VM is not built"
        ref store = Pointer[
            _PikeStore[Self.num_slots, Self.looks], MutAnyOrigin
        ](unsafe_from_address=self._at)[]
        return store.vm._execute_with_bufs(
            input, pos, store.bufs, end_at=end_at, unanchored=unanchored
        )


struct _PikeStore[num_slots: Int, looks: Bool]:
    """What `_LatePike` points at."""

    var vm: PikeVM[Self.num_slots, Self.looks]
    var bufs: _VMBuffers

    def __init__(out self, *, deinit move: Self):
        """See `FarLFStore`."""
        self.vm = move.vm^
        self.bufs = move.bufs^


@no_inline
def _late_pike_free[num_slots: Int, looks: Bool](at: Int):
    var p = Pointer[_PikeStore[num_slots, looks], MutAnyOrigin](
        unsafe_from_address=at
    )
    p.unsafe_deinit_pointee()
    p.unsafe_free()


struct PikeVM[num_slots: Int, looks: Bool = True](Copyable):
    """Parallel NFA simulation (Pike VM) with capture group support.

    Parameterised on `num_slots` (= 2 * group_count) so the returned
    `MatchResult` carries an `Array` whose length is fixed at compile
    time. The NFA's runtime `group_count` must equal `num_slots // 2`.

    `looks`: the NFA may have a lookaround. Without one the VM is a third of
    the code, since each body is a walk of its own (the heap walk, its table
    of lookahead answers, a nested simulation).
    """

    # Per-thread slot stride: capture slots + the thread's start position
    # (see _VMBuffers.stride).
    comptime _stride = Self.num_slots + 1

    var nfa: NFA

    def __init__(out self, var nfa: NFA):
        self.nfa = nfa^

    def full_match_with_bufs(
        self, input: String, mut bufs: _VMBuffers
    ) -> MatchResult[Self.num_slots]:
        """Match the entire input string against the pattern.

        Runs the VM in fullmatch mode: MATCH only accepts at end of input,
        so alternatives that would win a leftmost-first search with a
        shorter match (e.g. `a` in `a|ab`) don't mask a valid full match.
        """
        var result = self._execute_with_bufs(
            input.as_bytes(), 0, bufs, full=True
        )
        if result.matched and result.end == input.byte_length():
            return result^
        return MatchResult[Self.num_slots].no_match()

    def search_with_bufs(
        self, input: String, mut bufs: _VMBuffers
    ) -> MatchResult[Self.num_slots]:
        """Search for the first match anywhere in the input.

        Single unanchored pass: fresh start-state threads are injected at
        every position at lowest priority, so the leftmost match wins —
        O(n * states) instead of the O(n^2) per-position restart."""
        return self._execute_with_bufs(
            input.as_bytes(), 0, bufs, unanchored=True
        )

    def _execute_with_bufs[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        start_pos: Int,
        mut bufs: _VMBuffers,
        full: Bool = False,
        unanchored: Bool = False,
        end_at: Int = -1,
        start_state: Int = -1,
        earliest: Bool = False,
    ) -> MatchResult[Self.num_slots]:
        """Core NFA simulation using pre-allocated buffers.

        If full is True, MATCH only accepts at end of input (fullmatch);
        otherwise the VM implements leftmost-first (Python re) semantics.
        If unanchored is True, a fresh start-state thread is injected at
        every position (at lowest priority) until a match is recorded, so
        one pass finds the leftmost match anywhere >= start_pos.

        If end_at >= 0, MATCH accepts only at exactly that position (the
        first thread in priority order there wins, as in fullmatch) and
        the simulation stops there — but anchors and word boundaries
        still see the REAL input: truncating it at the pin would make `$`
        hold there and leave `\b` no byte after it, which is wrong for
        the DFA-span capture lane (engine.mojo `_span_fill_slots`), whose
        span ends mid-input.

        `start_state >= 0` runs a sub-automaton — a lookaround body
        (`_look_pike`) — from that state instead of the pattern's start,
        and seeds its thread with the capture slots the caller left in
        `bufs.init_slots` rather than with -1s.

        `earliest` stops at the first position where any thread matches:
        whether there is a match, not which (is_match()).
        """
        var input_len = len(input)
        # Where the simulation stops and fullmatch-style acceptance
        # applies: the end pin, else the input end.
        var stop = input_len
        var pinned = full
        if end_at >= 0 and end_at <= input_len:
            stop = end_at
            pinned = True
        var num_states = bufs.num_states
        assert num_states > 0, "there is a MATCH"

        var ptr = Pointer(input.unsafe_ptr())
        bufs.reset()
        if not bufs.look.keep:
            # See `_LookMemo`: without the verb's word that this is the
            # same input as last time, the lookahead tables go.
            bufs.look.tabs.clear()
            bufs.look.spent = 0

        # Seed with start state. init_slots holds -1 capture slots; its
        # extra stride slot carries the thread's start position.
        bufs.gen_counter += 1
        self._seed(
            start_state if start_state >= 0 else self.nfa.start,
            input,
            start_pos,
            bufs,
        )
        bufs.swap()

        var best_match_end = -1
        var matched = False

        var pos = start_pos
        while True:
            # Check for match states. Fullmatch / end pin: MATCH only
            # accepts at `stop`, where the first (highest-priority) thread
            # that reached it wins. Otherwise leftmost-first (Python re
            # semantics): the first thread in priority order to reach
            # MATCH beats every lower-priority thread, so record it and cut
            # those threads. Surviving higher-priority threads may still
            # override with a match they reach later (e.g. the greedy arm
            # of `a*`).
            if not pinned or pos >= stop:
                for i in range(len(bufs.current_states)):
                    if (
                        self.nfa.states.unsafe_get(
                            bufs.current_states.unsafe_get(i)
                        ).kind
                        == NFAStateKind.match
                    ):
                        if (
                            self.nfa.byte_part
                            and unanchored
                            and pos > start_pos
                            and bufs.current_slot_data.unsafe_get(
                                i * Self._stride + Self.num_slots
                            )
                            == pos
                            and inside_char(input, pos)
                        ):
                            # Empty, and inside a character: not a match, and
                            # nothing of lower priority starts here either
                            # (the threads after this one all start here).
                            # See `Regex._refused`.
                            bufs.current_states.resize(i, 0)
                            bufs.current_slot_data.resize(i * Self._stride, 0)
                            break
                        matched = True
                        best_match_end = pos
                        for s in range(Self._stride):
                            bufs.best_slots.unsafe_set(
                                s,
                                bufs.current_slot_data.unsafe_get(
                                    i * Self._stride + s
                                ),
                            )
                        if not pinned:
                            bufs.current_states.resize(i, 0)
                            bufs.current_slot_data.resize(i * Self._stride, 0)
                        break

            if pos >= stop or (earliest and matched):
                break

            var ch = UInt32(ptr.unsafe_offset(pos).unsafe_load())

            # Advance each thread
            bufs.gen_counter += 1
            var next_gen = bufs.gen_counter
            for i in range(len(bufs.current_states)):
                var state_idx = bufs.current_states.unsafe_get(i)
                ref state = self.nfa.states.unsafe_get(state_idx)
                var kind = state.kind
                var out1 = state.out1

                # Copy current slots to temp buffer
                var base = i * Self._stride
                for s in range(Self._stride):
                    bufs.temp_slots.unsafe_set(
                        s, bufs.current_slot_data.unsafe_get(base + s)
                    )

                var ok = False
                match kind:
                    case .char:
                        ok = ch == state.char_value
                    case .any:
                        ok = ch != UInt32(CHAR_NEWLINE)
                    case .charset:
                        ok = self.nfa.charsets.unsafe_get(
                            state.charset_index
                        ).contains(ch)
                    case _:
                        pass
                if ok:
                    self._add_state(
                        bufs.next_states,
                        bufs.next_slot_data,
                        bufs.gen,
                        next_gen,
                        out1,
                        bufs.temp_slots,
                        input,
                        input_len,
                        pos + 1,
                        bufs.work,
                        bufs.snaps,
                        bufs.look,
                    )

            # Unanchored: seed a fresh lowest-priority thread at the next
            # position while no match is recorded (earlier-start threads
            # already in the list outrank it, so leftmost-first holds).
            # In UTF-8 mode a match starts at a character boundary, as
            # in the verbs' own scans (`_scan_bump`): without this an
            # assertion that holds inside a character gave the fallback
            # an empty match there — `(?u)\B` on "aé" at 2, between the
            # two bytes of é, where every lane (and Python) says 3. With a
            # byte part something non-empty can start there: the match
            # test above refuses the empty ones.
            if (
                unanchored
                and not matched
                and (
                    not self.nfa.is_unicode
                    or self.nfa.byte_part
                    or not inside_char(input, pos + 1)
                )
            ):
                self._seed(self.nfa.start, input, pos + 1, bufs)

            bufs.swap()
            bufs.next_states.clear()
            bufs.next_slot_data.clear()

            pos += 1

            # An empty thread list only ends the scan when no later start
            # position could revive it. In unanchored mode a fresh start
            # thread is injected at every position until a match is
            # recorded, and that injection dies here whenever a leading
            # assertion fails — `(?m)^`, `\b`, lookaround — so breaking out
            # would strand every later line start (e.g. `(?m)^abc$` on
            # "xx\nabc"). Keep stepping: the per-position seeding above is
            # all the work that remains, so the pass stays O(n).
            # A leading non-multiline `^` is the one assertion that cannot be
            # revived: it dominates every match path (see
            # `_detect_start_anchor`) and holds only at position 0, so the
            # fast exit stays available for `^...` patterns.
            if len(bufs.current_states) == 0 and (
                matched
                or not unanchored
                or self.nfa.start_anchor == AnchorKind.bol
            ):
                break

        if matched:
            var result_slots = Array[Int, Self.num_slots](fill=-1)
            for s in range(Self.num_slots):
                result_slots[s] = bufs.best_slots.unsafe_get(s)
            return MatchResult[Self.num_slots](
                matched=True,
                start=bufs.best_slots.unsafe_get(Self.num_slots),
                end=best_match_end,
                slots=result_slots^,
            )
        return MatchResult[Self.num_slots].no_match()

    @no_inline
    def _seed[
        origin: Origin, //
    ](
        self,
        state: Int,
        input: Span[Byte, origin],
        pos: Int,
        mut bufs: _VMBuffers,
    ):
        """A thread that starts at `pos`, behind the next position's threads.
        Out of line: only the step of a live thread is worth a copy of
        `_add_state`."""
        bufs.init_slots.unsafe_set(Self.num_slots, pos)
        self._add_state(
            bufs.next_states,
            bufs.next_slot_data,
            bufs.gen,
            bufs.gen_counter,
            state,
            bufs.init_slots,
            input,
            len(input),
            pos,
            bufs.work,
            bufs.snaps,
            bufs.look,
        )

    @always_inline
    def _add_state[
        origin: Origin, //
    ](
        self,
        mut state_list: List[Int],
        mut slot_data: List[Int],
        mut gen: List[Int],
        gen_val: Int,
        start_idx: Int,
        mut slots: List[Int],
        input: Span[Byte, origin],
        input_len: Int,
        pos: Int,
        mut work: List[Int],
        mut snaps: List[Int],
        mut look: _LookMemo,
    ):
        """Add a state, following epsilon transitions (SPLIT, SAVE, ANCHOR,
        lookaround) in priority order: `out1` and everything under it
        before `out2`.

        Uses generation counter for O(1) dedup without reset.
        SAVE states use in-place modify + restore to avoid slot copies.
        Consuming states append slots to the flat slot_data array.

        The walk keeps its own stack in `work` (`_VMBuffers.work`), not
        the thread's. It used to recurse on every SPLIT's first arm and
        on every SAVE, so its depth was the pattern's longest epsilon
        chain — and this is the engine the backtracker concedes to when
        the native stack is what ran out (SBT_STACK_RESERVE budgets a
        handful of frames for it). Under `-D ASSERT=all` on a 128 KiB
        stack, `(?:x|xy)*(?:a??){150}c` (150 lazy SPLITs in a row)
        overflowed it from here.

        `work` holds three frame kinds, told apart by the top Int:

        - `< 0`: explore state `-1 - top` (a SPLIT's second arm);
        - `_ADD_SNAP`: put back the whole slot row saved in `snaps` from
          the base index under it (the undo of a kept lookaround);
        - anything else: a slot index, with its old value under it (the
          undo of a SAVE).

        Popping in LIFO order is the recursion's order: every frame
        pushed inside a subtree sits above the frame that resumes after
        it, so `slots` are back as the caller left them on return.

        The entry state is walked without touching `work`: most calls
        land on a consuming state at once, and a push and a pop around
        that measured +19% on `(?:ab)+c` (the per-byte call of a
        capture-free loop).
        """
        var num_st = len(self.nfa.states)
        var base = len(work)
        var state_idx = start_idx
        while True:
            # Follow the chain; `break` ends this path and pops the next
            # frame.
            while state_idx >= 0 and state_idx < num_st:
                if gen.unsafe_get(state_idx) == gen_val:
                    break
                gen.unsafe_set(state_idx, gen_val)

                ref state = self.nfa.states.unsafe_get(state_idx)
                var kind = state.kind

                match kind:
                    case .split:
                        # out1 (higher priority) now, out2 after it.
                        if state.out2 >= 0:
                            work.append(-1 - state.out2)
                        state_idx = state.out1

                    case .save:
                        var slot = state.save_slot
                        if slot >= 0 and slot < Self.num_slots:
                            work.append(slots.unsafe_get(slot))
                            work.append(slot)
                            slots.unsafe_set(slot, pos)
                        state_idx = state.out1

                    case .anchor:
                        if not _nfa_anchor_holds(
                            self.nfa, state, input, input_len, pos
                        ):
                            break
                        state_idx = state.out1

                    case .lookahead | .lookbehind:
                        comptime if not Self.looks:
                            assert False, "a lookaround was not announced"
                            break
                        else:
                            var matched = False
                            var sub_slots = slots.copy()
                            var is_ahead = kind == NFAStateKind.lookahead
                            # Where the body may start: here for a lookahead,
                            # every width back for a lookbehind, the longest
                            # first (Perl's order; it decides the captures
                            # only). A body of several widths is pinned to
                            # end here: its first match may end elsewhere.
                            var sub_pos = pos
                            var last_pos = pos
                            var pin = -1
                            if not is_ahead:
                                last_pos = pos - state.lookbehind_len
                                sub_pos = max(pos - state.lookbehind_max, 0)
                                if state.lookbehind_max != state.lookbehind_len:
                                    pin = pos
                            while sub_pos <= last_pos and not matched:
                                # A state whose walk already gave up in this
                                # run skips it: the walk would spend its
                                # allowance again at every position.
                                # ...and a lookahead first asks the reverse
                                # table whether the body matches here at all.
                                var sub_end = HBT_GAVE_UP
                                var known = -1
                                if is_ahead and (
                                    look.state == state_idx
                                    or look.spent
                                    > LOOK_STEPS * input_len + LOOK_STEPS_MIN
                                ):
                                    ref tab = look.tabs[
                                        self._look_tab(input, state_idx, look)
                                    ]
                                    if tab.supported:
                                        known = Int(tab.ok.unsafe_get(sub_pos))
                                        if known == 1 and tab.saves:
                                            comptime NS = Self.num_slots
                                            for s in range(NS):
                                                var v = tab.slots.unsafe_get(
                                                    sub_pos * NS + s
                                                )
                                                if v >= 0:
                                                    sub_slots.unsafe_set(s, v)
                                if known >= 0:
                                    sub_end = sub_pos if known == 1 else -1
                                elif look.state != state_idx:
                                    sub_end = _bt_try_match(
                                        self.nfa,
                                        input,
                                        state.sub_start,
                                        sub_pos,
                                        sub_slots,
                                        look.spent,
                                        pin,
                                    )
                                    if sub_end == HBT_GAVE_UP:
                                        look.state = state_idx
                                        # The abandoned walk left its SAVE
                                        # writes in `sub_slots`: start from
                                        # the thread's again.
                                        sub_slots = slots.copy()
                                if sub_end == HBT_GAVE_UP:
                                    # The body is re-exploring (state, position)
                                    # pairs: decide it in polynomial time
                                    # instead.
                                    sub_end = self._look_pike(
                                        input,
                                        state.sub_start,
                                        sub_pos,
                                        -1 if is_ahead else pos,
                                        sub_slots,
                                    )
                                matched = (
                                    sub_end >= 0 if is_ahead else sub_end == pos
                                )
                                sub_pos += 1
                            if matched == state.negated:
                                break
                            if matched:
                                # Successful POSITIVE assertion: the continuation
                                # sees its capture writes; the snapshot puts the
                                # row back after the subtree so sibling threads
                                # are unaffected (mirrors the SAVE branch above).
                                work.append(len(snaps))
                                work.append(_ADD_SNAP)
                                for s in range(Self._stride):
                                    snaps.append(slots.unsafe_get(s))
                                    slots.unsafe_set(s, sub_slots.unsafe_get(s))
                            state_idx = state.out1

                    case .char | .charset | .any | .match | .backref | .atomic | .cut:
                        # Commit to the flat array. (A BACKREF or an
                        # ATOMIC never gets here in a pattern this engine
                        # is given, see `sbt_fallback`: a thread's own
                        # captures would decide the one, and the other
                        # resumes at a later position. As a listed state
                        # it just dies.)
                        state_list.append(state_idx)
                        for s in range(Self._stride):
                            slot_data.append(slots.unsafe_get(s))
                        break

            # This path is done: undo down to the next state to explore.
            state_idx = -1
            while len(work) > base:
                var top = work.pop()
                if top < 0:
                    state_idx = -1 - top
                    break
                if top == _ADD_SNAP:
                    var at = work.pop()
                    for s in range(Self._stride):
                        slots.unsafe_set(s, snaps.unsafe_get(at + s))
                    snaps.resize(at, 0)
                else:
                    slots.unsafe_set(top, work.pop())
            if state_idx < 0:
                return

    @no_inline
    def _look_tab[
        origin: Origin, //
    ](
        self, input: Span[Byte, origin], look_idx: Int, mut look: _LookMemo
    ) -> Int:
        """The index in `look.tabs` of the table for the lookahead state
        `look_idx` over this input, built on the first question."""
        var addr = Int(input.unsafe_ptr())
        if look.addr != addr or look.len != len(input):
            look.addr = addr
            look.len = len(input)
            look.tabs.clear()
        for i in range(len(look.tabs)):
            if look.tabs.unsafe_get(i).state == look_idx:
                return i
        var tab = _LookTab(look_idx)
        tab.supported = self._look_build(input, tab, look)
        look.tabs.append(tab^)
        return len(look.tabs) - 1

    @no_inline
    def _look_build[
        origin: Origin, //
    ](
        self, input: Span[Byte, origin], mut tab: _LookTab, mut look: _LookMemo
    ) -> Bool:
        """`tab.ok[q] = 1` iff the body of the lookahead `tab.state` matches
        starting at `q`, for every `q` in `[0, len(input)]`, and `tab.slots`
        what that match captures: one pass from the end of the input to its
        start, O(states) per byte, where asking position by position costs a
        walk over the rest of the input each time.

        Whether MATCH is reached from a state entered at `q` follows from the
        same question for its successors: at `q + 1` behind a state that takes
        a byte, at `q` behind the others, which are therefore answered in an
        order where a successor comes first (the builder makes no cycle that
        takes nothing). A SPLIT goes on through `out1` where that leads to
        MATCH, as the walk does, and a group keeps the last write of the way.

        A lookahead inside the body is answered by a table of its own.
        Returns False, with `ok` unspecified, for a body that holds a
        lookbehind or a backreference: the caller keeps the nested
        simulation for those.
        """
        var ns = len(self.nfa.states)
        var n = len(input)
        var sub_start = self.nfa.states.unsafe_get(tab.state).sub_start
        # The states of the body, each behind those it reaches without a byte.
        # `seen`: 1 on the stack, 2 in `order`.
        var seen = List[UInt8](length=ns, fill=0)
        var order = List[Int]()
        var roots = List[Int]()
        roots.append(sub_start)
        var stack = List[Int]()
        while len(roots) > 0:
            stack.append(roots.pop())
            while len(stack) > 0:
                var s = stack[len(stack) - 1]
                if seen.unsafe_get(s) != 0:
                    _ = stack.pop()
                    if seen.unsafe_get(s) == 1:
                        seen.unsafe_set(s, 2)
                        order.append(s)
                    continue
                seen.unsafe_set(s, 1)
                ref st = self.nfa.states.unsafe_get(s)
                match st.kind:
                    case .lookbehind | .backref | .atomic | .cut:
                        return False
                    case .lookahead:
                        ref inner = look.tabs[self._look_tab(input, s, look)]
                        if not inner.supported:
                            return False
                        tab.saves = tab.saves or inner.saves and not st.negated
                        stack.append(st.out1)
                    case .match:
                        pass
                    case .split:
                        stack.append(st.out1)
                        if st.out2 >= 0:
                            stack.append(st.out2)
                    case .save:
                        tab.saves = True
                        stack.append(st.out1)
                    case .anchor:
                        stack.append(st.out1)
                    case .char | .charset | .any:
                        roots.append(st.out1)

        comptime NS = Self.num_slots
        var width = NS if tab.saves else 0
        tab.ok.resize(n + 1, 0)
        tab.slots.resize((n + 1) * width, -1)
        # Per state its answer and slots at `q`, and at `q + 1`.
        var here = List[Bool](length=ns, fill=False)
        var behind = here.copy()
        var row = List[Int](length=ns * width, fill=-1)
        var row_behind = row.copy()
        # Each state and, where it takes a byte, the one behind it, else -1:
        # nearly all states of a wide body are out of it by that.
        var steps = List[Int](capacity=2 * len(order))
        for s in order:
            ref st = self.nfa.states.unsafe_get(s)
            steps.append(s)
            steps.append(st.out1 if st.kind.is_consuming() else -1)
        for q in range(n, -1, -1):
            swap(here, behind)
            swap(row, row_behind)
            var sp = Raw(steps.unsafe_ptr())
            var hp = Raw(here.unsafe_ptr())
            var bp = Raw(behind.unsafe_ptr())
            for i in range(0, len(steps), 2):
                var s = sp[unsafe_offset=i]
                var to = sp[unsafe_offset=i + 1]
                if to >= 0 and not bp[unsafe_offset=to]:
                    hp[unsafe_offset=s] = False
                    continue
                ref st = self.nfa.states.unsafe_get(s)
                var next = st.out1
                var ok = False
                var takes = False
                var inner = -1
                match st.kind:
                    case .match:
                        for k in range(width):
                            row.unsafe_set(s * width + k, -1)
                        hp[unsafe_offset=s] = True
                        continue
                    case .split:
                        if not hp[unsafe_offset=next]:
                            next = st.out2
                        ok = next >= 0
                    case .save:
                        ok = True
                    case .anchor:
                        ok = _nfa_anchor_holds(self.nfa, st, input, n, q)
                    case .lookahead:
                        inner = self._look_tab(input, s, look)
                        ref t = look.tabs[inner]
                        ok = (t.ok.unsafe_get(q) != 0) != st.negated
                        if st.negated or not t.saves:
                            inner = -1
                    case .char:
                        takes = True
                        ok = q < n and st.char_value == UInt32(
                            input.unsafe_get(q)
                        )
                    case .any:
                        takes = True
                        ok = q < n and input.unsafe_get(q) != CHAR_NEWLINE
                    case .charset:
                        takes = True
                        ok = q < n and self.nfa.charsets.unsafe_get(
                            st.charset_index
                        ).contains(UInt32(input.unsafe_get(q)))
                    case _:
                        assert False, "the order holds no such state"
                ok = ok and (takes or hp[unsafe_offset=next])
                hp[unsafe_offset=s] = ok
                if not ok:
                    continue
                for k in range(width):
                    var v = (row_behind if takes else row).unsafe_get(
                        next * width + k
                    )
                    if v < 0 and inner >= 0:
                        v = look.tabs[inner].slots.unsafe_get(q * width + k)
                    row.unsafe_set(s * width + k, v)
                if st.kind == NFAStateKind.save and st.save_slot < width:
                    var at = s * width + st.save_slot
                    if row.unsafe_get(at) < 0:
                        row.unsafe_set(at, q)
            if hp[unsafe_offset=sub_start]:
                tab.ok.unsafe_set(q, 1)
                for k in range(width):
                    tab.slots.unsafe_set(
                        q * width + k, row.unsafe_get(sub_start * width + k)
                    )
        return True

    @no_inline
    def _look_pike[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        sub_start: Int,
        sub_pos: Int,
        end_at: Int,
        mut sub_slots: List[Int],
    ) -> Int:
        """A lookaround body decided by a nested Pike simulation: the
        polynomial fallback of `_bt_try_match`, reached only when that
        walk exhausted its step allowance (`hbt_look_steps`).

        Runs the body's sub-automaton from `sub_start` at `sub_pos`,
        anchored there, seeded with the thread's capture slots, and
        returns the leftmost-first match end (or -1) with the winning
        thread's slots written back to `sub_slots` — what the heap-stack
        walk returns, in O(states * bytes) instead of exponential time.
        `end_at >= 0` pins the end (a lookbehind body must end where the
        assertion stands).

        Its buffers are allocated per call. That is deliberate: this is
        the pathological lane, entered after a walk that already spent a
        budget proportional to the remaining input, and it recurses once
        per nesting level of the PATTERN (a lookaround inside the body
        lands in `_add_state` again), never per input byte.
        """
        var bufs = _VMBuffers(len(self.nfa.states), Self.num_slots)
        for i in range(Self.num_slots):
            bufs.init_slots.unsafe_set(i, sub_slots.unsafe_get(i))
        var r = self._execute_with_bufs(
            input, sub_pos, bufs, end_at=end_at, start_state=sub_start
        )
        if not r.matched:
            return -1
        for i in range(Self.num_slots):
            sub_slots.unsafe_set(i, r.slots[i])
        return r.end


# `PikeVM._add_state`'s work-stack tag for a slot-row snapshot. Never a
# slot index (those are < num_slots) and never negative (those are
# states to explore).
comptime _ADD_SNAP = Int.max


# `_heapbt_core`'s answer when it ran out of its step allowance: neither
# a match end (>= 0) nor a refutation (-1).
comptime HBT_GAVE_UP = -2


@always_inline
def hbt_look_steps(remaining: Int) -> Int:
    """SPLIT visits a lookaround body's heap-stack walk may spend before
    the Pike VM decides the body with a nested simulation instead
    (`PikeVM._look_pike`).

    The walk is the fast path — no buffers to allocate — and every body
    that is not pathological stays on it: `(?=.*x)` visits one SPLIT per
    remaining byte, a body with a nested loop one or two. The allowance
    is linear in the bytes the body can see, so a walk that trips it has
    cost about what the simulation that replaces it costs (O(states) per
    byte), and the total stays polynomial. Without it the fallback engine
    itself was exponential: `(?=(a+)+b)a` on 24 `a`s took 2.5 s per
    search, quadrupling every two bytes (0.4 ms now).

    4 per byte, not more: every position of a search pays for the
    abandoned walk before the simulation runs. On 5000 `a`s that pattern
    measured 1.0-2.1 s with no walk at all, 1.6-3.1 s at 4 per byte and
    3.3-7.5 s at 16 (a shared core; minima are the comparison).
    """
    return 4 * (remaining + 1) + 256


def _bt_try_match[
    origin: Origin, //
](
    nfa: NFA,
    input: Span[Byte, origin],
    state_idx: Int,
    pos: Int,
    mut slots: List[Int],
    mut spent: Int,
    end_at: Int = -1,
) -> Int:
    """The backtracking sub-match the Pike VM runs for a lookaround body:
    the heap-stack walk (`_heapbt_core`) over the thread's slot row,
    anchored at `pos`, MATCH accepting anywhere, or only at `end_at` when
    that is not -1. Returns the match end, -1, or
    `HBT_GAVE_UP` when the walk spent `hbt_look_steps` without an answer
    (what it spends is added to `spent`)
    — the caller then decides the body with `PikeVM._look_pike`, and
    `slots` hold whatever the abandoned walk last wrote.

    This used to be its own recursive walker with a silent
    `depth > 10000 -> -1` cap — a WRONG answer on a body longer than
    that, and under `-D ASSERT=all` a native stack overflow well before
    the cap (`(?:ab)+c` over 6000 iterations). `slots` is a Pike thread's
    row: the capture slots plus the trailing start slot, which no state
    ever indexes, so passing the whole row is harmless."""
    var most = hbt_look_steps((end_at if end_at >= 0 else len(input)) - pos)
    var steps = most
    var end = _heapbt_core(
        nfa,
        input,
        state_idx,
        pos,
        Int(slots.unsafe_ptr()),
        len(slots),
        steps,
        anchored_end=end_at >= 0,
        end_at=end_at,
    )
    spent += most - steps
    return end


# --- Heap-stack backtracker -------------------------------------------------


union _HbtFrame:
    """A frame of `_heapbt_core`'s explicit stack: a place the walk can
    come back to. 24 bytes as of Mojo 1.3 (two Ints and a tag byte),
    moved bitwise.

    It declares no traits on purpose: a frame is pushed once and popped
    once, never copied, and a `List` only needs its elements `Movable`.
    """

    case try_(Int, Int)
    """Explore a state (first) at an input position (second)."""
    case restore(Int, Int)
    """Undo of a SAVE: put the old value (second) back in a slot (first)."""
    case snapshot(Int)
    """Undo of a kept lookaround: put back the slots saved in `snapshots`
    from this base index on, and drop them."""
    case leave(Int, Int)
    """Undo of a SPLIT entry mark: put the old position (second) back in
    `entry_pos` for a state (first)."""


# The SPLITs a heap walk with `reads` makes before it writes down what failed
# (and a few per byte: a linear walk that only ran out of stack never does),
# how many failures it keeps, a power of two, and how many places of the table
# one of them may lie behind its own.
comptime HBT_FAILS_FROM = 1 << 12
comptime HBT_FAILS_MAX = 1 << 19
comptime HBT_FAILS_PROBES = 16


struct _HbtFails(Movable):
    """The failure memo of a heap walk whose way on reads captures: a set of
    (SPLIT and position, the slots that decide). Two walks that come to one
    place with the same groups captured go on alike, so no such pair is
    explored twice, and what was exponential in the input
    (`(["'])(?:\\.|(?!\\1).)*\\1` on an open quote and backslashes) is bounded
    by the places times the captures that reach them.

    The set lies in the search's `SbtMemo`, for its later attempts: behind the
    header a table of entries by hash, each the place plus one and the slots.
    A full one forgets, which costs time only: what a walk asks for next is
    what it wrote last."""

    comptime HEAD = 4
    """`memo.word(0)`: what the search's walks may still spend (see
    `sbt_backref_budget`). 1: so many SPLITs yet without the set. 2: its
    members. 3: the places of the table, less one."""

    var reads: List[Int]
    """The slots of the groups that a BACKREF reads, and the hidden ones."""
    var _memo_addr: Int

    def __init__(
        out self, nfa: NFA, num_slots: Int, input_len: Int, memo_addr: Int
    ):
        self.reads = List[Int]()
        self._memo_addr = memo_addr
        for slot in range(num_slots):
            var wanted = slot >= num_slots - nfa.hidden_slots
            for i in range(len(nfa.states)):
                ref st = nfa.states.unsafe_get(i)
                if st.kind == NFAStateKind.backref:
                    wanted = wanted or st.backref_group == (slot >> 1) + 1
            if wanted:
                self.reads.append(slot)
        if len(self.memo()) == 0:
            self._table(1024)
            self.memo().word(0) = SBT_BACKREF_CREDIT * input_len
            self.memo().word(1) = HBT_FAILS_FROM + 8 * input_len

    @always_inline
    def memo(self) -> ref[MutAnyOrigin] SbtMemo:
        return Pointer[SbtMemo, MutAnyOrigin](
            unsafe_from_address=self._memo_addr
        )[]

    def _table(self, places: Int):
        self.memo().fill(Self.HEAD + places * (1 + len(self.reads)))
        self.memo().word(3) = places - 1

    @always_inline
    def due(self) -> Bool:
        """Is what fails written down? Asked once per SPLIT."""
        ref wait = self.memo().word(1)
        wait -= 1
        return wait < 0

    def holds(
        self, place: Int, sl: Pointer[Int, MutAnyOrigin], add: Bool
    ) -> Bool:
        """Is `place` with these slots a member; with `add` it is one from now
        on."""
        var n = len(self.reads)
        ref memo = self.memo()
        var mask = memo.word(3)
        var bits = UInt64(place) * 0x9E3779B97F4A7C15
        for r in self.reads:
            bits ^= bits >> 29
            bits = (bits + UInt64(sl[unsafe_offset=r] + 1)) * 0xBF58476D1CE4E5B9
        var home = Int(bits >> 32)
        var at = -1
        for i in range(HBT_FAILS_PROBES):
            var e = Self.HEAD + ((home + i) & mask) * (1 + n)
            var key = memo.word(e)
            if key == 0:
                at = e
                break
            var same = key == place + 1
            for k in range(n):
                var slot = self.reads.unsafe_get(k)
                same = same and memo.word(e + 1 + k) == sl[unsafe_offset=slot]
            if same:
                return True
        if not add:
            return False
        if at < 0:
            at = Self.HEAD + (home & mask) * (1 + n)
        else:
            memo.word(2) += 1
        memo.word(at) = place + 1
        for k in range(n):
            memo.word(at + 1 + k) = sl[unsafe_offset=self.reads.unsafe_get(k)]
        if 2 * memo.word(2) > mask and mask + 1 < HBT_FAILS_MAX:
            # Half full: the members go over into one of four times the size.
            var old = SbtMemo()
            swap(old, memo)
            self._table(4 * mask + 4)
            for k in range(2):
                self.memo().word(k) = old.word(k)
            var row = List[Int](
                length=self.reads[n - 1] + 1 if n > 0 else 1, fill=-1
            )
            for m in range(mask + 1):
                var e = Self.HEAD + m * (1 + n)
                if old.word(e) == 0:
                    continue
                for k in range(n):
                    row[self.reads[k]] = old.word(e + 1 + k)
                _ = self.holds(
                    old.word(e) - 1,
                    row.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                    add=True,
                )
        return False


@always_inline
def heapbt_match[
    origin: Origin, //, num_slots: Int, reads: Bool = False
](
    nfa: NFA,
    input: Span[Byte, origin],
    start_state: Int,
    start_pos: Int,
    mut slots: Array[Int, num_slots],
    anchored_end: Bool = False,
    end_at: Int = -1,
    memo_addr: Int = 0,
) -> Int:
    """`heapbt_match_limited` without a limit: there is no engine behind
    it to concede to. This is the entry `_sbt_run` continues a
    backreference pattern on when the specialized walk's stack guard
    trips. Returns the match end, or -1."""
    var steps = Int.max
    return heapbt_match_limited[num_slots=num_slots, reads=reads](
        nfa,
        input,
        start_state,
        start_pos,
        slots,
        steps,
        anchored_end,
        end_at,
        memo_addr,
    )


def heapbt_match_limited[
    origin: Origin,
    //,
    num_slots: Int,
    every_state: Bool = False,
    reads: Bool = False,
](
    nfa: NFA,
    input: Span[Byte, origin],
    start_state: Int,
    start_pos: Int,
    mut slots: Array[Int, num_slots],
    mut steps: Int,
    anchored_end: Bool = False,
    end_at: Int = -1,
    memo_addr: Int = 0,
) -> Int:
    """Leftmost-first backtracking over the runtime NFA with an explicit,
    heap-allocated stack, on a `Regex` verb's `Array` slots. See
    `_heapbt_core` for the walk. Returns the match end, -1, or
    `HBT_GAVE_UP` when `steps` ran out; `steps` is what is left of it. An
    NFA with hidden slots (`NFA.hidden_slots`) walks a wider copy of
    `slots`. `reads`: the pattern has a BACKREF, and the walk writes down what
    failed (`_HbtFails`); `memo_addr` is then the search's `SbtMemo`, or 0."""
    var memo = memo_addr
    var own = SbtMemo()
    var fails: _HbtFails if reads else NoneType
    comptime if reads:
        fails = _HbtFails(
            nfa,
            num_slots + nfa.hidden_slots,
            len(input),
            memo_addr if memo_addr != 0 else Int(Pointer(to=own)),
        )
        memo = Int(Pointer(to=fails))
    else:
        fails = None
    var end: Int
    if nfa.hidden_slots > 0:
        var wide = List[Int](length=num_slots + nfa.hidden_slots, fill=-1)
        for i in range(num_slots):
            wide[i] = slots[i]
        end = _heapbt_core[every_state=every_state, reads=reads](
            nfa,
            input,
            start_state,
            start_pos,
            Int(wide.unsafe_ptr()),
            len(wide),
            steps,
            anchored_end,
            end_at,
            memo if reads else 0,
        )
        for i in range(num_slots):
            slots[i] = wide[i]
    else:
        end = _heapbt_core[every_state=every_state, reads=reads](
            nfa,
            input,
            start_state,
            start_pos,
            Int(slots.unsafe_ptr()),
            num_slots,
            steps,
            anchored_end,
            end_at,
            memo,
        )
    # (The walk had its address.)
    _ = fails^
    _ = own^
    return end


# Bits the failure memo of `_heapbt_core` may take: 32 MB. A walk over more
# (states times positions) runs without it, and is then only as good as
# plain backtracking.
comptime HBT_MEMO_BITS = 1 << 28


@always_inline
def hbt_memo_words(num_states: Int, input_len: Int) -> Int:
    """Words of the failure memo for a walk over `input_len` bytes, or 0
    when it would pass HBT_MEMO_BITS."""
    var bits = num_states * (input_len + 1)
    return 0 if bits > HBT_MEMO_BITS else (bits + 63) >> 6


def _heapbt_core[
    origin: Origin, //, every_state: Bool = False, reads: Bool = False
](
    nfa: NFA,
    input: Span[Byte, origin],
    start_state: Int,
    start_pos: Int,
    slots_addr: Int,
    num_slots: Int,
    mut steps: Int,
    anchored_end: Bool = False,
    end_at: Int = -1,
    memo_addr: Int = 0,
) -> Int:
    """Leftmost-first backtracking over the runtime NFA with an explicit,
    heap-allocated stack. Returns the match end, or -1 — or `HBT_GAVE_UP`
    once the walk (lookaround sub-walks included: they draw on the same
    counter) has visited more SPLITs than `steps` allowed (more states, with
    `every_state`: the unit of the specialized walk's budget, never fewer
    than it charges for the same work, so that a `max_steps` that ran out
    there does not turn into an answer here), with the slots left as the
    walk last wrote them. A caller with no engine to concede
    to passes `Int.max`. The slots live at
    `slots_addr` (`num_slots` Ints) — an address rather than a container
    so the same walk serves a verb's `Array` (`heapbt_match`) and a
    Pike thread's `List` row (`_bt_try_match`) without a copy.

    The walk is the one `_sbt_try_match` makes — `out1` before `out2`, a
    SAVE restored when its subtree fails, a positive lookaround keeping
    its capture writes until its continuation fails, MATCH accepting only
    at `end_at`/end of input when `anchored_end` — with its frames on a
    `List` instead of the native stack, so it is bounded by memory rather
    than by the thread's stack, and by `steps` only when the caller sets
    one. It is the engine a
    backreference pattern continues on when the specialized walk's stack
    guard trips: the Pike VM cannot run a BACKREF (a thread's own
    captures decide the match, so threads cannot be merged by state) and
    no table can, so before this the only alternatives were a wrong
    answer or an abort. It is also the Pike VM's lookaround sub-matcher.

    Frames are pushed only where the walk can come back: the alternative
    of a SPLIT, the undo of a SAVE, the undo of a kept lookaround, and
    the undo of a SPLIT's entry mark. Popping in LIFO order reproduces
    the recursive engine's order exactly — every frame pushed inside a
    subtree sits above the frame that resumes after it.

    The builder emits no cycle that can be walked without consuming: an
    empty iteration leaves its loop (`_wrap_nullable_loop`), so this walk
    and the specialized one need no rule of their own and agree. A SPLIT
    re-entered at the position it is already active at on the current
    path still fails that path, so that an NFA built by hand with an
    empty cycle ends too.

    Lookaround sub-matches and atomic bodies recurse natively once per
    nesting level of the PATTERN (each level with its own frame list),
    never per input byte.

    `memo_addr`, when not 0, is a bitset of `hbt_memo_words` words: one bit
    per (SPLIT, position) that was explored to the end and failed, so no
    pair is explored twice. The caller answers for what makes a failure
    repeatable: no BACKREF in the pattern, and one bitset per input, end
    pin and `anchored_end`. A failure inside an atomic body means "no way
    to the CUT", which does not depend on the rest either. A walk that
    succeeds leaves no bits for what was still open. The body of a
    lookbehind of several widths is pinned to a different end each time,
    so it runs without the bitset. With `reads` it is the address of an
    `_HbtFails`, which also knows what was captured.
    """
    var sl = Pointer[Int, MutAnyOrigin](unsafe_from_address=slots_addr)
    var input_len = len(input)
    var num_states = len(nfa.states)
    var target = end_at if end_at >= 0 else input_len
    var stack = List[_HbtFrame]()
    var snapshots = List[Int]()
    # The position each SPLIT is active at on the current path, or -1.
    var entry_pos = List[Int](length=num_states, fill=-1)
    stack.append(.try_(start_state, start_pos))
    while len(stack) > 0:
        var s: Int
        var pos: Int
        match stack.pop():
            case .restore(slot, old):
                sl[unsafe_offset=slot] = old
                continue
            case .leave(split, old):
                if memo_addr != 0:
                    # Both arms failed from where this SPLIT was entered.
                    var bit = split * (input_len + 1) + entry_pos[split]
                    comptime if reads:
                        ref fails = Pointer[_HbtFails, MutAnyOrigin](
                            unsafe_from_address=memo_addr
                        )[]
                        if fails.memo().word(1) < 0:
                            _ = fails.holds(bit, sl, add=True)
                        entry_pos[split] = old
                        continue
                    var mp = Pointer[UInt64, MutAnyOrigin](
                        unsafe_from_address=memo_addr
                    )
                    mp[unsafe_offset=bit >> 6] |= UInt64(1) << UInt64(bit & 63)
                entry_pos[split] = old
                continue
            case .snapshot(base):
                for i in range(num_slots):
                    sl[unsafe_offset=i] = snapshots[base + i]
                for _ in range(num_slots):
                    _ = snapshots.pop()
                continue
            case .try_(state_idx, at):
                s = state_idx
                pos = at
        # Follow the chain; `break` fails this path and pops the next
        # frame.
        while s >= 0 and s < num_states:
            ref state = nfa.states.unsafe_get(s)
            var kind = state.kind
            comptime if every_state:
                steps -= 1
                if steps < 0:
                    return HBT_GAVE_UP
            match kind:
                case .match:
                    if anchored_end and pos != target:
                        break
                    return pos
                case .char:
                    if (
                        pos >= input_len
                        or UInt32(input.unsafe_get(pos)) != state.char_value
                    ):
                        break
                    pos += 1
                    s = state.out1
                case .any:
                    if (
                        pos >= input_len
                        or input.unsafe_get(pos) == CHAR_NEWLINE
                    ):
                        break
                    pos += 1
                    s = state.out1
                case .charset:
                    if pos >= input_len or not nfa.charsets.unsafe_get(
                        state.charset_index
                    ).contains(UInt32(input.unsafe_get(pos))):
                        break
                    pos += 1
                    s = state.out1
                case .split:
                    if entry_pos[s] == pos:
                        # Re-entered without consuming: an empty iteration.
                        break
                    if memo_addr != 0:
                        var bit = s * (input_len + 1) + pos
                        comptime if reads:
                            ref fails = Pointer[_HbtFails, MutAnyOrigin](
                                unsafe_from_address=memo_addr
                            )[]
                            if fails.due() and fails.holds(bit, sl, add=False):
                                break
                        else:
                            var mp = Pointer[UInt64, MutAnyOrigin](
                                unsafe_from_address=memo_addr
                            )
                            if (
                                mp[unsafe_offset=bit >> 6] >> UInt64(bit & 63)
                            ) & 1 != 0:
                                break
                    # Every unbounded stretch of the walk passes a SPLIT
                    # (the states between two are a straight chain), so
                    # this one counter bounds all of it.
                    comptime if not every_state:
                        steps -= 1
                        if steps < 0:
                            return HBT_GAVE_UP
                    stack.append(.leave(s, entry_pos[s]))
                    entry_pos[s] = pos
                    stack.append(.try_(state.out2, pos))
                    s = state.out1
                case .save:
                    var slot = state.save_slot
                    if slot >= 0 and slot < num_slots:
                        var hidden = state.backref_group
                        if hidden >= 0 and hidden < num_slots:
                            # Closes a group read from inside itself: its
                            # start leaves the hidden slot together with
                            # the write of its end.
                            stack.append(
                                .restore(slot - 1, sl[unsafe_offset=slot - 1])
                            )
                            sl[unsafe_offset=slot - 1] = sl[
                                unsafe_offset=hidden
                            ]
                        stack.append(.restore(slot, sl[unsafe_offset=slot]))
                        sl[unsafe_offset=slot] = pos
                    s = state.out1
                case .anchor:
                    if not _nfa_anchor_holds(nfa, state, input, input_len, pos):
                        break
                    s = state.out1
                case .lookahead | .lookbehind:
                    # The sub-walk gets its own copy of the slots (its own
                    # frame list too — one native level per nesting level
                    # of the pattern).
                    var sub = List[Int](capacity=num_slots)
                    for i in range(num_slots):
                        sub.append(sl[unsafe_offset=i])
                    var matched = False
                    var is_ahead = kind == NFAStateKind.lookahead
                    # A lookbehind body starts any of its widths back, the
                    # longest first, and with several widths it is pinned
                    # to end here (see `PikeVM._add_state`).
                    var sub_pos = pos
                    var last_pos = pos
                    var pin = -1
                    if not is_ahead:
                        last_pos = pos - state.lookbehind_len
                        sub_pos = max(pos - state.lookbehind_max, 0)
                        if state.lookbehind_max != state.lookbehind_len:
                            pin = pos
                    while sub_pos <= last_pos and not matched:
                        var sub_end = _heapbt_core[
                            every_state=every_state, reads=reads
                        ](
                            nfa,
                            input,
                            state.sub_start,
                            sub_pos,
                            Int(sub.unsafe_ptr()),
                            num_slots,
                            steps,
                            anchored_end=pin >= 0,
                            end_at=pin,
                            memo_addr=memo_addr if pin < 0 else 0,
                        )
                        if sub_end == HBT_GAVE_UP:
                            return HBT_GAVE_UP
                        matched = sub_end >= 0 if is_ahead else sub_end == pos
                        sub_pos += 1
                    if matched == state.negated:
                        break
                    if matched:
                        # A successful positive assertion keeps its capture
                        # writes (Python/PCRE semantics); the snapshot puts
                        # the old slots back if the continuation fails.
                        var base = len(snapshots)
                        for i in range(num_slots):
                            snapshots.append(sl[unsafe_offset=i])
                        stack.append(.snapshot(base))
                        for i in range(num_slots):
                            sl[unsafe_offset=i] = sub[i]
                    s = state.out1
                case .cut:
                    # The end of an atomic body: the walk that ran it.
                    return pos
                case .atomic:
                    # The body on its own, up to the CUT; then on behind
                    # it, from where the body ended, with no way back in.
                    var before = List[Int](capacity=num_slots)
                    for i in range(num_slots):
                        before.append(sl[unsafe_offset=i])
                    var sub_end = _heapbt_core[
                        every_state=every_state, reads=reads
                    ](
                        nfa,
                        input,
                        state.out1,
                        pos,
                        slots_addr,
                        num_slots,
                        steps,
                        memo_addr=memo_addr,
                    )
                    if sub_end == HBT_GAVE_UP:
                        return HBT_GAVE_UP
                    if sub_end < 0:
                        break
                    if num_slots > 0:
                        # Its captures stay until the continuation fails.
                        stack.append(.snapshot(len(snapshots)))
                        snapshots.extend(before^)
                    ref cut = nfa.states.unsafe_get(state.sub_start)
                    s = cut.out1
                    if cut.negated:
                        # A join (`NFAState.join_state`).
                        ref join = nfa.states.unsafe_get(s)
                        s = join.out1 if sub_end > pos else join.out2
                    pos = sub_end
                case .backref:
                    var group = state.backref_group
                    var s0 = 2 * group - 2
                    var s1 = 2 * group - 1
                    if s0 < 0 or s1 >= num_slots:
                        break
                    var gs = sl[unsafe_offset=s0]
                    var ge = sl[unsafe_offset=s1]
                    if gs < 0 or ge < 0:
                        break
                    var n = ge - gs
                    # Past a join (`NFAState.join_state`) the way on
                    # depends on whether the reference consumed anything;
                    # an empty group is an empty match under every flag.
                    var next = state.out1
                    if state.negated:
                        ref join = nfa.states.unsafe_get(next)
                        next = join.out1 if n > 0 else join.out2
                    if state.icase_unicode:
                        var bend = backref_icase_unicode(input, gs, ge, pos)
                        if bend < 0:
                            break
                        pos = bend
                        s = next
                        continue
                    if pos + n > input_len:
                        break
                    var same = True
                    if state.icase:
                        for i in range(n):
                            if ascii_to_lower(
                                input.unsafe_get(gs + i)
                            ) != ascii_to_lower(input.unsafe_get(pos + i)):
                                same = False
                                break
                    else:
                        for i in range(n):
                            if input.unsafe_get(gs + i) != input.unsafe_get(
                                pos + i
                            ):
                                same = False
                                break
                    if not same:
                        break
                    pos += n
                    s = next
    return -1


@always_inline
def _bt_check_anchor[
    origin: Origin, //
](
    anchor_type: AnchorKind,
    input: Span[Byte, origin],
    input_len: Int,
    pos: Int,
) -> Bool:
    match anchor_type:
        case .bol:
            return pos == 0
        case .bol_multiline:
            return pos == 0 or input.unsafe_get(pos - 1) == CHAR_NEWLINE
        case .eol:
            return pos == input_len
        case .eol_multiline:
            return pos == input_len or input.unsafe_get(pos) == CHAR_NEWLINE
        case .bol_crlf:
            return is_crlf_line_start(input, input_len, pos)
        case .eol_crlf:
            return is_crlf_line_end(input, input_len, pos)
        case (
            .word_boundary
            | .not_word_boundary
            | .word_start
            | .word_end
            | .word_start_half
            | .word_end_half
            | .word_boundary_u
            | .not_word_boundary_u
            | .word_start_u
            | .word_end_u
            | .word_start_half_u
            | .word_end_half_u
            | .none
        ):
            assert (
                anchor_type.under_ucp() != anchor_type
            ), "needs the NFA's word set: _nfa_anchor_holds"
            var left = pos > 0 and is_word_byte(input.unsafe_get(pos - 1))
            var right = pos < input_len and is_word_byte(input.unsafe_get(pos))
            var sides = 2 * Int(left) + Int(right)
            return (anchor_type.word_table() >> sides) & 1 != 0


@always_inline
def _nfa_anchor_holds[
    origin: Origin, //
](
    nfa: NFA,
    state: NFAState,
    input: Span[Byte, origin],
    input_len: Int,
    pos: Int,
) -> Bool:
    """Does the ANCHOR `state` of `nfa` hold at `pos`? Word anchors under
    UCP come with the word set they test (`NFAState.charset_index`); the
    others are a matter of the bytes around `pos`."""
    if state.charset_index < 0:
        return _bt_check_anchor(state.anchor_type, input, input_len, pos)
    ref words = nfa.charsets.unsafe_get(state.charset_index).ranges
    var sides = word_sides_in(
        words.unsafe_ptr().unsafe_bitcast[Int32](),
        len(words),
        input,
        input_len,
        pos,
    )
    return (state.anchor_type.word_table() >> sides) & 1 != 0


@no_inline
def pike_run[
    origin: Origin, //, num_slots: Int, looks: Bool
](
    nfa: Pointer[Byte, ImmStaticOrigin],
    input: Span[Byte, origin],
    start: Int,
    full: Bool = False,
    unanchored: Bool = False,
    earliest: Bool = False,
) -> MatchResult[num_slots]:
    """One run of the Pike VM on the NFA behind `nfa_bytes`: what a search
    comes to when its own engine gave up. It knows no pattern, so all of
    those with as many slots share the code."""
    var vm = PikeVM[num_slots, looks](nfa_unpack(nfa))
    var bufs = _VMBuffers(len(vm.nfa.states), num_slots)
    return vm._execute_with_bufs(
        input, start, bufs, full=full, unanchored=unanchored, earliest=earliest
    )
