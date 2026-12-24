"""Lazy DFA engine for O(n) regex matching.

Builds DFA states on demand from NFA state sets. Each DFA state
corresponds to an epsilon closure of NFA states. Transitions are
computed lazily and cached in a 256-entry table per state.

Handles simple line anchors (BOL, EOL, BOL_MULTILINE, EOL_MULTILINE)
inline. BOL anchors are resolved during epsilon closure (context is
determined by the consumed byte and start position), while EOL anchors
are kept in the state set and checked at newline positions and end of input.
"""

from .constants import CHAR_NEWLINE
from .nfa import NFA, NFAStateKind
from .fallback import EngineGaveUp


comptime DFA_STATE_CAP = 4096
"""Cached DFA states allowed before the cache is cleared (or the walk ends).
"""

comptime MIN_CACHE_CLEARS = 3
"""Clears to tolerate before the efficiency check may end the walk."""

comptime MIN_BYTES_PER_STATE = 10
"""Input bytes each state minted since the last clear has to be paying for.

Below this the cache is churning -- states are being built faster than
input is consumed -- so the DFA gives up and the caller re-runs the match
on the Pike VM.
"""


struct _DFAState(Copyable, Movable):
    """A single DFA state: a set of NFA states with a cached transition table.
    """

    var transitions: Array[
        Int, 256
    ]  # 256 entries: byte -> DFA state idx (-1=uncomputed, -2=dead)
    var is_match: Bool
    var eol_at_end: Bool  # True if resolving EOL/EOL_MULTILINE anchors leads to MATCH
    var eol_at_newline: Bool  # True if resolving EOL_MULTILINE anchors leads to MATCH
    var nfa_states: List[Int]  # sorted NFA state indices

    def __init__(
        out self,
        var nfa_states: List[Int],
        is_match: Bool,
        eol_at_end: Bool = False,
        eol_at_newline: Bool = False,
    ):
        self.transitions = Array[Int, 256](fill=-1)
        self.is_match = is_match
        self.eol_at_end = eol_at_end
        self.eol_at_newline = eol_at_newline
        self.nfa_states = nfa_states^


struct LazyDFA(Copyable, Movable):
    """Persistent lazy DFA with cached state transitions.

    A full state cache does not end the walk. The DFA drops every cached
    state, re-derives the three start states and the state the walk is
    standing in, and carries on (regex-automata's hybrid strategy). Only
    once clearing has stopped paying for itself does it raise
    `EngineGaveUp.dfa_state_cap` for the caller to re-run on the Pike VM
    -- see `_cache_full_gives_up`.
    """

    var states: List[_DFAState]
    var state_map: Dict[String, Int]
    var _initialized: Bool
    var _init_start: Int  # initial state at position 0 (BOL + BOL_MULTILINE hold)
    var _init_after_nl: Int  # initial state after '\n' (only BOL_MULTILINE holds)
    var _init_other: Int  # initial state at mid-line (no BOL anchors hold)

    # --- cache-clearing bookkeeping ---
    var clear_count: Int
    """How many times the state cache has been cleared."""
    var states_since_clear: Int
    """States minted since the last clear (or since construction)."""
    var bytes_since_clear: Int
    """Bytes stepped since the last clear, as of the last full-cache hit."""
    var _run_start: Int
    """Input position the current uninterrupted walk started at."""
    var _bytes_before_run: Int
    """Bytes stepped since the last clear by walks that already finished."""

    def __init__(out self):
        self.states = List[_DFAState]()
        self.state_map = Dict[String, Int]()
        self._initialized = False
        self._init_start = 0
        self._init_after_nl = 0
        self._init_other = 0
        self.clear_count = 0
        self.states_since_clear = 0
        self.bytes_since_clear = 0
        self._run_start = 0
        self._bytes_before_run = 0

    def _ensure_init(mut self, nfa: NFA):
        if self._initialized:
            return
        self._initialized = True
        self._build_init_states(nfa)

    def _build_init_states(mut self, nfa: NFA):
        """(Re-)create the three start-context states."""
        # State 1: no BOL context (mid-line start)
        self._init_other = self._make_init_state(
            nfa, at_start=False, after_newline=False
        )

        # State 2: after newline (BOL_MULTILINE holds, BOL does not)
        self._init_after_nl = self._make_init_state(
            nfa, at_start=False, after_newline=True
        )

        # State 3: at string start (both BOL and BOL_MULTILINE hold)
        self._init_start = self._make_init_state(
            nfa, at_start=True, after_newline=True
        )

    def _make_init_state(
        mut self, nfa: NFA, at_start: Bool, after_newline: Bool
    ) -> Int:
        var seeds: List[Int] = [nfa.start]
        var init_states = List[Int]()
        var init_match = _epsilon_closure(
            nfa, seeds^, init_states, at_start, after_newline
        )
        var key = _state_key(init_states)
        var eol_end = _check_eol_match(nfa, init_states, at_end=True)
        var eol_nl = _check_eol_match(nfa, init_states, at_end=False)
        return self._intern(key^, init_states^, init_match, eol_end, eol_nl)

    def _intern(
        mut self,
        var key: String,
        var nfa_states: List[Int],
        is_match: Bool,
        eol_end: Bool,
        eol_nl: Bool,
    ) -> Int:
        """Look up a state set by key, appending it when it isn't cached."""
        if case .some(hit) = self.state_map.get(key):
            return hit
        var idx = len(self.states)
        var dfa_state = _DFAState(nfa_states^, is_match, eol_end, eol_nl)
        self.states.append(dfa_state^)
        self.state_map[key^] = idx
        self.states_since_clear += 1
        return idx

    # --- byte accounting -------------------------------------------------
    # The efficiency heuristic needs "bytes stepped since the last clear",
    # but paying for it with a counter bump inside the per-byte loop would
    # tax every walk. Instead each uninterrupted walk records where it
    # started and folds its length in when it ends, so the hot loop is
    # untouched and `_step` only reconstructs the number on the cold
    # cache-full path.

    @always_inline
    def _begin_run(mut self, pos: Int):
        self._run_start = pos

    @always_inline
    def _end_run(mut self, pos: Int):
        self._bytes_before_run += pos - self._run_start
        self._run_start = pos

    @always_inline
    def _cache_full_gives_up(mut self, pos: Int) -> Bool:
        """Decide whether a full cache means clearing or giving up.

        Clearing pays while the DFA consumes a decent number of input
        bytes per state it builds. Once it has cleared `MIN_CACHE_CLEARS`
        times and is still minting states faster than
        `MIN_BYTES_PER_STATE`, the cache is thrashing and another clear
        would only buy more of the same.
        """
        var bytes = self._bytes_before_run + (pos - self._run_start)
        self.bytes_since_clear = bytes
        if self.clear_count < MIN_CACHE_CLEARS:
            return False
        return bytes < self.states_since_clear * MIN_BYTES_PER_STATE

    def _clear_cache(mut self, nfa: NFA, current: Int, pos: Int) -> Int:
        """Drop every cached state, keeping the walk where it stands.

        Returns the id `current` holds in the fresh cache: a walk is
        identified by its NFA state set, which survives the clear and is
        re-interned here, so stepping continues from the same set with an
        empty transition cache.
        """
        var cur_states = self.states.unsafe_get(current).nfa_states.copy()
        var cur_is_match = self.states.unsafe_get(current).is_match
        var cur_eol_end = self.states.unsafe_get(current).eol_at_end
        var cur_eol_nl = self.states.unsafe_get(current).eol_at_newline

        self.states.clear()
        self.state_map.clear()
        self.clear_count += 1
        self.states_since_clear = 0
        self._bytes_before_run = 0
        self._run_start = pos

        # Start states first: search_forward re-reads _init_* for every
        # start position it tries, so they have to be live after a clear.
        self._build_init_states(nfa)

        var key = _state_key(cur_states)
        return self._intern(
            key^, cur_states^, cur_is_match, cur_eol_end, cur_eol_nl
        )

    def full_match(
        mut self, nfa: NFA, input: String
    ) raises EngineGaveUp -> Bool:
        """`full_match` over `input`'s bytes."""
        return self.full_match(nfa, input.as_bytes())

    def full_match[
        origin: Origin, //
    ](
        mut self, nfa: NFA, input: Span[Byte, origin]
    ) raises EngineGaveUp -> Bool:
        """Full match using lazy DFA. Returns True if entire input matches.

        Raises `EngineGaveUp.dfa_state_cap` when the state cache is thrashing; callers
        should fall back to the Pike VM.
        """
        self._ensure_init(nfa)
        var current = self._init_start  # full_match starts at pos 0
        var ptr = Pointer(input.unsafe_ptr())
        var length = len(input)
        self._begin_run(0)

        for i in range(length):
            # Inline the cache-hit path to avoid _step call overhead
            var byte_idx = Int(UInt8(ptr[unsafe_offset=i]))
            var cached = self.states.unsafe_get(current).transitions.unsafe_get(
                byte_idx
            )
            if cached >= 0:
                current = cached
            elif cached == -2:
                self._end_run(i)
                return False
            else:
                current = self._step(nfa, current, UInt8(byte_idx), i)
                if current < 0:
                    self._end_run(i)
                    return False

        self._end_run(length)
        ref final_state = self.states.unsafe_get(current)
        return final_state.is_match or final_state.eol_at_end

    def match_at[
        origin: Origin, //, earliest: Bool = False
    ](
        mut self, nfa: NFA, input: Span[Byte, origin], start: Int
    ) raises EngineGaveUp -> Int:
        """Try to match at start position. Returns end position or -1.

        The returned end is leftmost-longest; callers that need Python's
        leftmost-first end must re-resolve it (see Regex._lf_end_at). The
        eager search lane avoids that by determinizing in priority order
        (static_lfdfa.mojo); this engine only backs patterns whose
        comptime tables overflowed. With `earliest`, the first end the walk
        meets.
        """
        self._ensure_init(nfa)
        comptime if earliest:
            return self._first_end(nfa, input, start)
        else:
            return self._longest_end(nfa, input, start)

    @always_inline
    def _longest_end[
        origin: Origin, //
    ](
        mut self, nfa: NFA, input: Span[Byte, origin], start: Int
    ) raises EngineGaveUp -> Int:
        """`match_at`'s walk, without the init check: inlined into it and
        into `search_forward`'s per-start loop."""
        var input_len = len(input)

        # Select initial state based on position context
        var current: Int
        if start == 0:
            current = self._init_start
        elif start > 0 and input.unsafe_get(start - 1) == CHAR_NEWLINE:
            current = self._init_after_nl
        else:
            current = self._init_other
        var last_match = -1

        if self.states.unsafe_get(current).is_match:
            last_match = start

        self._begin_run(start)
        var pos = start
        while pos < input_len:
            var byte = input.unsafe_get(pos)

            # Check EOL_MULTILINE anchors before consuming '\n'
            if byte == CHAR_NEWLINE:
                if self.states.unsafe_get(current).eol_at_newline:
                    last_match = pos
            current = self._step(nfa, current, byte, pos)
            if current < 0:
                break
            pos += 1
            if self.states.unsafe_get(current).is_match:
                last_match = pos
        self._end_run(pos)

        # At end of input, check EOL/EOL_MULTILINE anchors
        if current >= 0 and self.states.unsafe_get(current).eol_at_end:
            last_match = pos

        return last_match

    @always_inline
    def _first_end[
        origin: Origin, //
    ](
        mut self, nfa: NFA, input: Span[Byte, origin], start: Int
    ) raises EngineGaveUp -> Int:
        """`_longest_end`'s walk stopped at the first match end it meets, or
        -1: is_match()'s question. The runs are reported to the cache like
        any other (`_end_run`), whose give-up rule counts their bytes. The
        step that builds a state is out of line here, which leaves the
        cached ones the registers."""
        var input_len = len(input)
        var current = self._init_other
        if start == 0:
            current = self._init_start
        elif input.unsafe_get(start - 1) == CHAR_NEWLINE:
            current = self._init_after_nl
        if self.states.unsafe_get(current).is_match:
            return start
        self._begin_run(start)
        var pos = start
        while pos < input_len:
            var byte = input.unsafe_get(pos)
            if (
                byte == CHAR_NEWLINE
                and self.states.unsafe_get(current).eol_at_newline
            ):
                self._end_run(pos)
                return pos
            var next = self.states.unsafe_get(current).transitions[Int(byte)]
            if next < 0:
                if next == -1:
                    next = self._step_uncached(nfa, current, byte, pos)
                if next < 0:
                    self._end_run(pos)
                    return -1
            current = next
            pos += 1
            if self.states.unsafe_get(current).is_match:
                self._end_run(pos)
                return pos
        self._end_run(pos)
        return pos if self.states.unsafe_get(current).eol_at_end else -1

    @no_inline
    def _step_uncached(
        mut self, nfa: NFA, current: Int, byte: UInt8, pos: Int
    ) raises EngineGaveUp -> Int:
        """`_step`, out of line."""
        return self._step(nfa, current, byte, pos)

    def search_forward[
        origin: Origin, //, earliest: Bool = False
    ](
        mut self,
        nfa: NFA,
        input: Span[Byte, origin],
        start: Int,
        first_byte_bitmap: SIMD[DType.uint8, 32],
        bitmap_useful: Bool,
    ) raises EngineGaveUp -> Tuple[Int, Int]:
        """Search for first match from start. Returns (match_start, match_end).

        match_start is the leftmost possible start; match_end is
        leftmost-longest (see match_at), or with `earliest` the first end
        met.
        """
        self._ensure_init(nfa)
        var input_len = len(input)
        var pos = start

        while pos <= input_len:
            # Bitmap skip: advance to first byte that could start a match
            if bitmap_useful and pos < input_len:
                while pos < input_len:
                    var b = input.unsafe_get(pos)
                    var byte_idx = Int(b >> 3)
                    var bit_idx = UInt8(b & 7)
                    if (
                        first_byte_bitmap[byte_idx] & (UInt8(1) << bit_idx)
                    ) != 0:
                        break
                    pos += 1

            var last_match: Int
            comptime if earliest:
                last_match = self._first_end(nfa, input, pos)
            else:
                last_match = self._longest_end(nfa, input, pos)
            if last_match >= 0:
                return (pos, last_match)

            # No skip-ahead: this DFA is anchored per start position, so
            # the run dying at p says nothing about runs started in
            # (pos, p] — e.g. `aab|x` on "aaab" dies at 2 from start 0,
            # but the match starts at 1. Only pos itself is ruled out.
            pos += 1

        return (-1, -1)

    @always_inline
    def _step(
        mut self,
        nfa: NFA,
        current: Int,
        byte: UInt8,
        pos: Int,
    ) raises EngineGaveUp -> Int:
        """Compute or look up DFA transition for the given byte.

        `pos` is the input offset of `byte`; it only feeds the
        bytes-per-state accounting on the cache-full path.
        """
        assert current >= 0, "a step from the dead state"
        var byte_idx = Int(byte)
        var cached = self.states.unsafe_get(current).transitions[byte_idx]
        if cached != -1:
            if cached == -2:
                return -1  # dead state
            return cached

        # Compute next NFA states by advancing consuming states
        var next_nfa = List[Int]()
        ref cur_nfa_states = self.states.unsafe_get(current).nfa_states
        for i in range(len(cur_nfa_states)):
            var s = cur_nfa_states.unsafe_get(i)
            var kind = nfa.states.unsafe_get(s).kind
            match kind:
                case .char:
                    if UInt32(byte) == nfa.states.unsafe_get(s).char_value:
                        next_nfa.append(nfa.states.unsafe_get(s).out1)
                case .any:
                    if UInt32(byte) != UInt32(CHAR_NEWLINE):
                        next_nfa.append(nfa.states.unsafe_get(s).out1)
                case .charset:
                    var cs_idx = nfa.states.unsafe_get(s).charset_index
                    if nfa.charsets.unsafe_get(cs_idx).contains(UInt32(byte)):
                        next_nfa.append(nfa.states.unsafe_get(s).out1)
                case _:
                    pass
            # ANCHOR and MATCH states: not consuming, skip in byte step

        if len(next_nfa) == 0:
            self.states.unsafe_get(current).transitions.unsafe_get(
                byte_idx
            ) = -2  # dead
            return -1

        # Epsilon closure of next states.
        # After consuming '\n', the next position is after a newline (BOL_MULTILINE holds).
        # at_start is always False in step (only True for initial state).
        var after_nl = byte == CHAR_NEWLINE
        var closed = List[Int]()
        var has_match = _epsilon_closure(
            nfa, next_nfa^, closed, at_start=False, after_newline=after_nl
        )
        var key = _state_key(closed)

        if case .some(hit) = self.state_map.get(key):
            self.states.unsafe_get(current).transitions.unsafe_get(
                byte_idx
            ) = hit
            return hit

        # A new state is needed. A full cache doesn't end the walk: clear
        # it and carry on, which costs the cached transitions but not the
        # answer. Giving up raises (instead of returning the dead-state
        # sentinel) so callers fall back to the Pike VM rather than
        # silently reporting "no match".
        var src = current
        if len(self.states) >= DFA_STATE_CAP:
            if self._cache_full_gives_up(pos):
                raise EngineGaveUp.dfa_state_cap
            src = self._clear_cache(nfa, current, pos)

        var eol_end = _check_eol_match(nfa, closed, at_end=True)
        var eol_nl = _check_eol_match(nfa, closed, at_end=False)
        var next_idx = self._intern(key^, closed^, has_match, eol_end, eol_nl)

        self.states.unsafe_get(src).transitions.unsafe_get(byte_idx) = next_idx
        return next_idx


# --- Helper functions ---


def _epsilon_closure(
    nfa: NFA,
    var seeds: List[Int],
    mut out: List[Int],
    at_start: Bool = False,
    after_newline: Bool = False,
) -> Bool:
    """Compute epsilon closure of seed states.

    Follows SPLIT, SAVE, and resolved anchor transitions.
    BOL anchors are followed based on at_start/after_newline context.
    EOL anchors are kept in the state set for runtime resolution.
    Returns True if any state in the closure is a MATCH state.
    """
    var visited = List[Bool](fill=False, length=len(nfa.states))

    var has_match = False
    var stack_top = len(seeds)

    while stack_top > 0:
        stack_top -= 1
        var s = seeds.unsafe_get(stack_top)
        if s < 0 or s >= len(nfa.states) or visited.unsafe_get(s):
            continue
        visited.unsafe_get(s) = True
        var kind = nfa.states.unsafe_get(s).kind
        match kind:
            case .split:
                seeds.append(nfa.states.unsafe_get(s).out1)
                seeds.append(nfa.states.unsafe_get(s).out2)
                stack_top = len(seeds)
            case .save:
                seeds.append(nfa.states.unsafe_get(s).out1)
                stack_top = len(seeds)
            case .anchor:
                match nfa.states.unsafe_get(s).anchor_type:
                    case .bol:
                        # Non-multiline ^: only at string start
                        if at_start:
                            seeds.append(nfa.states.unsafe_get(s).out1)
                            stack_top = len(seeds)
                    case .bol_multiline:
                        # Multiline ^: at string start or after newline
                        if at_start or after_newline:
                            seeds.append(nfa.states.unsafe_get(s).out1)
                            stack_top = len(seeds)
                    case .eol | .eol_multiline:
                        # EOL anchors: keep in state set for runtime resolution
                        out.append(s)
                    case (
                        .word_boundary
                        | .not_word_boundary
                        | .word_start
                        | .word_end
                        | .word_start_half
                        | .word_end_half
                        | .bol_crlf
                        | .eol_crlf
                        | .word_boundary_u
                        | .not_word_boundary_u
                        | .word_start_u
                        | .word_end_u
                        | .word_start_half_u
                        | .word_end_half_u
                        | .none
                    ):
                        # Word anchors are not modelled by the LazyDFA;
                        # engine selection keeps word-anchor patterns off it
                        # (they need the eager tables, which carry the
                        # look-behind class per state).
                        pass
            case .match:
                has_match = True
                out.append(s)
            case _:
                # CHAR, CHARSET, ANY — consuming states
                out.append(s)

    sort(out)
    return has_match


def _check_eol_match(nfa: NFA, nfa_states: List[Int], at_end: Bool) -> Bool:
    """Check if resolving EOL anchors in the state set leads to MATCH.

    at_end=True checks both EOL and EOL_MULTILINE (end of input).
    at_end=False checks only EOL_MULTILINE (before newline).
    """
    for s in nfa_states:
        var kind = nfa.states.unsafe_get(s).kind
        if kind == NFAStateKind.anchor:
            var applicable = False
            match nfa.states.unsafe_get(s).anchor_type:
                case .eol:
                    applicable = at_end
                case .eol_multiline:
                    applicable = True
                case _:
                    pass
            if applicable:
                if _reaches_match(nfa, nfa.states.unsafe_get(s).out1, at_end):
                    return True
    return False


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


def _state_key(states: List[Int]) -> String:
    """Generate a string key from a sorted list of state indices."""
    var result = String()
    for i in range(len(states)):
        if i > 0:
            result += ","
        result += String(states.unsafe_get(i))
    return result^
