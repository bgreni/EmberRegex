"""Leftmost-first lazy DFA: the search verbs of DFA patterns whose comptime
tables overflowed (regex-automata's hybrid DFA, forward and reverse).

The classic LazyDFA (dfa.mojo) tracks which NFA states are live and runs
ANCHORED from every start position it tries, reporting the leftmost-
LONGEST end — so the search verbs re-ran the backtracker per match for
Python's leftmost-first end (`Regex._lf_end_at`), and a pattern whose
anchored walk runs far (`Holmes(?:\\s*.+\\s*){0,10}Watson`) paid that walk
from every candidate. This module is the runtime twin of static_lfdfa +
static_rdfa, built on demand:

- Forward: a state is an ORDERED list of NFA states (thread priority =
  DFS order of the epsilon closure, `out1` before `out2`) plus a
  `restart` bit. A step follows the members in order; the first
  successor closure that reaches MATCH truncates every lower-priority
  thread and clears the restart bit, and while no match has been seen
  the start closure is re-appended as the LOWEST-priority threads (a
  later start never beats an earlier one). One unanchored walk from the
  first candidate therefore stops at the leftmost-first END. The walker
  (Regex._llf_find_end) drops to the candidate scanner whenever it sits
  in the bare restart state — nothing is live there, so no match can
  begin before the next candidate.
- Reverse: a plain set DFA over the reversed NFA, seeded with every state
  that reaches MATCH through epsilon edges; walking left from the end it
  accepts wherever the NFA start is in the set. The smallest accepting
  position at or above the scan's start is the match start (a match
  further left would have been the leftmost-first match).

Only anchor-free patterns ride it (`lazy_lf_eligible`): no line or word
anchors, no lookaround, no backreferences — the forward closure never
needs a position context, so there is one start state.

Construction cost is what this engine lives or dies by — a bounded
repeat like `[\\s\\S]{0,100}` mints a new state every few dozen bytes — so
states are cheap to build and to find: transitions are per BYTE CLASS
(bytes no consuming state tells apart share a column, so a state computes
each behaviour once instead of once per distinct byte it meets), member
lists live in one flat Int32 pool, and interning is an open-addressing
table over a member hash, verified against the pool. A full cache is
cleared and the walk carries on from its re-interned state, as in
dfa.mojo; clearing that stops paying (fewer than
`LLF_MIN_BYTES_PER_STATE` bytes consumed per state built after
`LLF_MIN_CLEARS` clears) raises, and the caller re-runs on the Pike VM.
"""

from std.memory import bitcast

from .charset import BITMAP_WIDTH, CharSet
from .nfa import NFA, NFAStateKind
from .fallback import EngineGaveUp

# The start state's prefilter jumps are judged over this many, and kept
# while they average this many skipped bytes (`LazyLF.f_jump_skipped`).
comptime LLF_JUMP_PROBATION = 64
comptime LLF_JUMP_MIN_AVG = 16
comptime LLF_STATE_CAP = 16384
"""Cached states per direction before the cache is cleared."""

comptime LLF_MIN_CLEARS = 3
comptime LLF_MIN_BYTES_PER_STATE = 10

comptime LLF_UNKNOWN: Int32 = -1
comptime LLF_DEAD: Int32 = -2

# A computed forward transition is the target's row as a BYTE offset
# (`id * ncls * 4`, LLF_ROW_BYTES) with tag bits the walker tests on the
# value it already loaded: MATCH (the target is a match state) and START
# (the target is the bare restart state). A byte offset lets the walker
# form `row(class) + state` as one register-offset load, the class half
# computed ahead from the input alone — the state chain is a bare load,
# not a load after an add. The reverse cache's values are encoded the
# same way, with ACCEPT in the MATCH bit.
#
# FRESH is set only for a cache that tracks it (`LazyLF.track_fresh`): the
# byte ended every thread that was inside a multi-byte character and only
# threads STARTED on this byte live on (see `f_step`). The largest row
# offset is LLF_STATE_CAP * 256 classes * 4 = 2^24, well under the tags.
comptime LLF_MATCH_TAG = 1 << 29
comptime LLF_START_TAG = 1 << 28
comptime LLF_FRESH_TAG = 1 << 27
comptime LLF_ID_MASK = LLF_FRESH_TAG - 1
# Bytes per transition entry: the forward values' row scale.
comptime LLF_ROW_BYTES = 4

comptime _TABLE_FIRST = 256
"""Slots of a cache's hash table at first: a power of two. It grows with the
states, at a load of 1/4, because most walks build a handful."""


def lazy_lf_eligible(nfa: NFA) -> Bool:
    """Comptime: True when the NFA has no ANCHOR, lookaround or BACKREF
    state — nothing whose outcome depends on a position context the
    lazy leftmost-first states do not carry."""
    var states = nfa.states.unsafe_ptr()
    for i in range(len(nfa.states)):
        match states[unsafe_offset=i].kind:
            case .anchor | .lookahead | .lookbehind | .backref:
                return False
            case .atomic | .cut:
                return False
            case .char | .charset | .any | .split | .save | .match:
                pass
    return True


@always_inline
def _consumes(nfa: NFA, s: Int, b: UInt8) -> Bool:
    ref st = nfa.states.unsafe_get(s)
    match st.kind:
        case .char:
            return UInt32(b) == st.char_value
        case .any:
            return b != 10
        case .charset:
            return nfa.charsets.unsafe_get(st.charset_index).contains(UInt32(b))
        case _:
            pass
    return False


def _only_continuation_bytes(cs: CharSet) -> Bool:
    """The set takes at least one UTF-8 continuation byte (0x80-0xBF) and
    no other byte value."""
    assert cs.bitmap_valid, "a consuming state's set has no bitmap"
    var cont = False
    # Bit `b` of the 256-bit bitmap is byte `b >> 3`, so the continuation
    # range is bytes 16..23.
    for i in range(BITMAP_WIDTH):
        var v = cs.bitmap[i]
        if cs.negated:
            v = ~v
        if v != 0:
            if i < 16 or i >= 24:
                return False
            cont = True
    return cont


def _bit(b: Int) -> SIMD[DType.uint64, 4]:
    """Bit `b` of 256; none for 256."""
    var out = SIMD[DType.uint64, 4](0)
    if b < 256:
        out[b >> 6] = UInt64(1) << UInt64(b & 63)
    return out


def _boundaries(cs: CharSet) -> SIMD[DType.uint64, 4]:
    """The bytes that are in the set where the one before is not, or the other
    way round; bit 0 says nothing."""
    var words = SIMD[DType.uint64, 4](0)
    if cs.bitmap_valid:
        words = bitcast[DType.uint64, 4](cs.bitmap)
    else:
        for b in range(256):
            if cs.contains(UInt32(b)):
                words |= _bit(b)
    var last = words >> 63
    return words ^ (
        (words << 1) | SIMD[DType.uint64, 4](0, last[0], last[1], last[2])
    )


def byte_classes(nfa: NFA, mut cls: List[UInt8], sides: Bool) -> Int:
    """The bytes that no consuming state of `nfa` tells apart, as a class
    number per byte in `cls`; how many there are. `sides`: nor may an anchor
    beside one (`\n`, word characters)."""
    # Bit b: some state's membership changes between bytes b - 1 and b.
    var boundary = SIMD[DType.uint64, 4](0)
    if sides:
        boundary |= _bit(10) | _bit(11) | _bit(95) | _bit(96)
        boundary |= _bit(48) | _bit(58) | _bit(65) | _bit(91)
        boundary |= _bit(97) | _bit(123)
    var seen = List[Bool](fill=False, length=len(nfa.charsets))
    for s in range(len(nfa.states)):
        ref st = nfa.states.unsafe_get(s)
        match st.kind:
            case .char:
                var c = Int(st.char_value)
                if c < 256:
                    boundary |= _bit(c) | _bit(c + 1)
            case .any:
                boundary |= _bit(10) | _bit(11)
            case .charset:
                var ci = st.charset_index
                if not seen[ci]:
                    seen[ci] = True
                    boundary |= _boundaries(nfa.charsets.unsafe_get(ci))
            case _:
                pass
    cls = List[UInt8](fill=0, length=256)
    var c = 0
    for b in range(256):
        if b > 0 and (boundary[b >> 6] >> UInt64(b & 63)) & 1 != 0:
            c += 1
        cls[b] = UInt8(c)
    return c + 1


def sort_ids(mut ids: List[Int]):
    """Sorts state numbers, in place: a few to a few thousand of them. A
    shell sort, because std's `sort` is 3000 lines of IR (after inlining)
    that every program with a `search()` compiled."""
    var n = len(ids)
    var p = ids.unsafe_ptr()
    var gap = 1
    while 3 * gap < n:
        gap = 3 * gap + 1
    while gap > 0:
        for i in range(gap, n):
            var x = p[unsafe_offset=i]
            var j = i
            while j >= gap and p[unsafe_offset=j - gap] > x:
                p[unsafe_offset=j] = p[unsafe_offset=j - gap]
                j -= gap
            p[unsafe_offset=j] = x
        gap //= 3


struct _Cache(Copyable, Movable):
    """One direction's states: transitions by byte class, a flag per state,
    member lists in a flat pool, and the intern table."""

    var trans: List[Int32]
    var flag: List[Bool]  # forward: is_match; reverse: accepts
    var restart: List[Bool]  # forward only
    var off: List[Int]
    var cnt: List[Int]
    var pool: List[Int32]
    var hash: List[UInt64]
    var table: List[Int32]  # id + 1, 0 = empty
    var clears: Int
    var built: Int
    var bytes: Int

    def __init__(out self):
        self.trans = List[Int32]()
        self.flag = List[Bool]()
        self.restart = List[Bool]()
        self.off = List[Int]()
        self.cnt = List[Int]()
        self.pool = List[Int32]()
        self.hash = List[UInt64]()
        self.table = List[Int32]()
        self.clears = 0
        self.built = 0
        self.bytes = 0

    def count(self) -> Int:
        return len(self.flag)

    def reset(mut self):
        self.trans.clear()
        self.flag.clear()
        self.restart.clear()
        self.off.clear()
        self.cnt.clear()
        self.pool.clear()
        self.hash.clear()
        for i in range(len(self.table)):
            self.table.unsafe_get(i) = 0
        self.clears += 1
        self.built = 0
        self.bytes = 0

    @always_inline
    def _hash(self, members: List[Int], restart: Bool) -> UInt64:
        var h: UInt64 = 0x9E3779B97F4A7C15 if restart else 0x2545F4914F6CDD1D
        for i in range(len(members)):
            h = (h ^ UInt64(members.unsafe_get(i))) * 0x100000001B3
        return h ^ (h >> 29)

    @always_inline
    def _find(
        self, h: UInt64, members: List[Int], restart: Bool, mut slot: Int
    ) -> Int:
        """The id of the state with these members (and restart bit), whose
        hash is `h`, or -1 and in `slot` where it goes. The table must have
        room."""
        var mask = len(self.table) - 1
        slot = Int(h & UInt64(mask))
        while True:
            var e = Int(self.table.unsafe_get(slot))
            if e == 0:
                return -1
            var id = e - 1
            if (
                self.hash.unsafe_get(id) == h
                and self.cnt.unsafe_get(id) == len(members)
                and self.restart.unsafe_get(id) == restart
            ):
                var o = self.off.unsafe_get(id)
                var same = True
                for i in range(len(members)):
                    if Int(self.pool.unsafe_get(o + i)) != members.unsafe_get(
                        i
                    ):
                        same = False
                        break
                if same:
                    return id
            slot = (slot + 1) & mask

    def lookup(self, members: List[Int]) -> Int:
        """The id of the state with these members, or -1."""
        if len(self.table) == 0:
            return -1
        var slot = 0
        return self._find(self._hash(members, False), members, False, slot)

    def intern(
        mut self, members: List[Int], restart: Bool, flag: Bool, ncls: Int
    ) -> Int:
        """The id of the state with these members (and restart bit),
        adding it when new."""
        var h = self._hash(members, restart)
        if 4 * len(self.flag) >= len(self.table):
            self._grow()
        var slot = 0
        var hit = self._find(h, members, restart, slot)
        if hit >= 0:
            return hit
        var id = len(self.flag)
        self.table.unsafe_get(slot) = Int32(id + 1)
        self.hash.append(h)
        self.off.append(len(self.pool))
        self.cnt.append(len(members))
        for i in range(len(members)):
            self.pool.append(Int32(members.unsafe_get(i)))
        self.flag.append(flag)
        self.restart.append(restart)
        self.trans.resize(len(self.trans) + ncls, LLF_UNKNOWN)
        self.built += 1
        return id

    @no_inline
    def _grow(mut self):
        var size = max(_TABLE_FIRST, 4 * len(self.table))
        self.table = List[Int32](fill=0, length=size)
        for id in range(len(self.hash)):
            var slot = Int(self.hash.unsafe_get(id) & UInt64(size - 1))
            while self.table.unsafe_get(slot) != 0:
                slot = (slot + 1) & (size - 1)
            self.table.unsafe_get(slot) = Int32(id + 1)


trait Backwards:
    """A lazy automaton that can tell how a match got to its end."""

    def back(ref self) -> ref[self] _Cache:
        """Its reverse states."""
        ...

    def rev_trace(
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        end: Int,
        start: Int,
        mut trace: List[Int32],
    ) raises EngineGaveUp -> Bool:
        """See `LazyLF.rev_trace`."""
        ...


struct StartJumps(Copyable, Movable):
    """Transitions into the start state carry LLF_START_TAG, the walk's
    prefilter hook, until the jumps stop paying; then the tag is stripped
    for good.

    A first-byte class that holds most bytes (`\\p{L}` over Cyrillic prose)
    jumps at every word boundary to about the next byte, and each jump costs
    a trip out of the walk's fast loop: once LLF_JUMP_PROBATION jumps have
    averaged under LLF_JUMP_MIN_AVG bytes the start state stops being
    tagged, as Rust regex drops a prefilter it finds ineffective."""

    var pay: Bool
    var count: Int
    var bytes: Int

    def __init__(out self):
        self.pay = True
        self.count = 0
        self.bytes = 0

    def record(mut self, mut fwd: _Cache, skipped: Int):
        """One prefilter jump from the start state."""
        self.count += 1
        self.bytes += skipped
        if self.count < LLF_JUMP_PROBATION:
            return
        if self.bytes >= LLF_JUMP_PROBATION * LLF_JUMP_MIN_AVG:
            self.count = 0
            self.bytes = 0
            return
        self.pay = False
        var tr = fwd.trans.unsafe_ptr()
        for i in range(len(fwd.trans)):
            var t = Int(tr[unsafe_offset=i])
            if t >= 0 and (t & LLF_START_TAG) != 0:
                tr[unsafe_offset=i] = Int32(t & ~LLF_START_TAG)


struct LazyLF(Backwards, Copyable, Movable):
    """Forward leftmost-first and reverse set caches for one NFA."""

    var ready: Bool
    var asked: Int
    """`Regex._bt_far`: how often it was called without being used yet."""
    # Byte class of each byte, and the class count.
    var cls: List[UInt8]
    var ncls: Int
    # Visit stamps shared by both directions' closures.
    var mark: List[Int]
    var stamp: Int
    var stack: List[Int]
    var scratch: List[Int]
    var members: List[Int]
    # Reversed edges, as lists threaded through `*_next`: the epsilon edges
    # into a state (edge 2 * s + k is the k-th way out of state s), and the
    # consuming states whose out1 it is; and the MATCH states.
    var eps_head: List[Int32]
    var eps_next: List[Int32]
    var con_head: List[Int32]
    var con_next: List[Int32]
    var matches: List[Int]

    var fwd: _Cache
    var f_start: Int
    var f_run_start: Int
    var jumps: StartJumps

    var rev: _Cache
    var r_seed: Int
    var r_run_start: Int

    # `Regex._llf_start_from_walk` in UTF-8 mode: tag the transitions on
    # which a thread born on that very byte replaces every older one
    # (LLF_FRESH_TAG). `mid_char[s]`: consuming state `s` takes only
    # continuation bytes, i.e. a thread sitting in it is inside a
    # multi-byte character.
    var track_fresh: Bool
    var mid_char: List[Bool]

    def __init__(out self, track_fresh: Bool = False):
        self.track_fresh = track_fresh
        self.mid_char = List[Bool]()
        self.ready = False
        self.asked = 0
        self.cls = List[UInt8]()
        self.ncls = 1
        self.mark = List[Int]()
        self.stamp = 0
        self.stack = List[Int]()
        self.scratch = List[Int]()
        self.members = List[Int]()
        self.eps_head = List[Int32]()
        self.eps_next = List[Int32]()
        self.con_head = List[Int32]()
        self.con_next = List[Int32]()
        self.matches = List[Int]()
        self.fwd = _Cache()
        self.f_start = 0
        self.f_run_start = 0
        self.jumps = StartJumps()
        self.rev = _Cache()
        self.r_seed = 0
        self.r_run_start = 0

    @always_inline
    def _eps_edge(mut self, edge: Int, to: Int):
        if to >= 0 and to < len(self.eps_head):
            self.eps_next[edge] = self.eps_head[to]
            self.eps_head[to] = Int32(edge)

    def back(ref self) -> ref[self] _Cache:
        return self.rev

    def ensure_init(mut self, nfa: NFA):
        if self.ready:
            return
        self.ready = True
        var n = len(nfa.states)
        self.mark = List[Int](fill=0, length=n)
        self.eps_head = List[Int32](fill=-1, length=n)
        self.eps_next = List[Int32](fill=-1, length=2 * n)
        self.con_head = List[Int32](fill=-1, length=n)
        self.con_next = List[Int32](fill=-1, length=n)
        for s in range(n):
            ref st = nfa.states.unsafe_get(s)
            match st.kind:
                case .split:
                    self._eps_edge(2 * s, st.out1)
                    self._eps_edge(2 * s + 1, st.out2)
                case .save:
                    self._eps_edge(2 * s, st.out1)
                case .match:
                    self.matches.append(s)
                case _:
                    if st.out1 >= 0 and st.out1 < n:
                        self.con_next[s] = self.con_head[st.out1]
                        self.con_head[st.out1] = Int32(s)
        self.ncls = byte_classes(nfa, self.cls, False)
        if self.track_fresh:
            # Once per distinct charset, from its bitmap: the per-state
            # 256-byte `_consumes` loop this replaces was most of a fresh
            # Regex's first search (a UTF-8 property class is a trie of
            # ~1000 consuming states).
            self.mid_char = List[Bool](fill=False, length=n)
            var cs_mid = List[Int8](fill=-1, length=len(nfa.charsets))
            for s in range(n):
                ref st = nfa.states.unsafe_get(s)
                match st.kind:
                    case .charset:
                        var ci = st.charset_index
                        if cs_mid[ci] < 0:
                            cs_mid[ci] = Int8(1) if _only_continuation_bytes(
                                nfa.charsets.unsafe_get(ci)
                            ) else Int8(0)
                        self.mid_char[s] = cs_mid[ci] == 1
                    case _:
                        # CHAR and ANY take ASCII (the bytes of a longer
                        # character are sets); the rest consume nothing.
                        pass
        self._f_build_start(nfa)
        self._r_build_seed(nfa)

    # --- forward ---------------------------------------------------------

    def _closure(mut self, nfa: NFA, seed: Int) -> Bool:
        """Ordered epsilon closure of `seed` appended to `self.members`,
        skipping states already stamped this step. Stops at MATCH
        (appended): whatever is still on the stack ranks below a finished
        thread. Returns True when MATCH was reached."""
        var n = len(nfa.states)
        self.stack.clear()
        self.stack.append(seed)
        while len(self.stack) > 0:
            var s = self.stack.pop()
            if s < 0 or s >= n or self.mark.unsafe_get(s) == self.stamp:
                continue
            self.mark.unsafe_get(s) = self.stamp
            ref st = nfa.states.unsafe_get(s)
            match st.kind:
                case .split:
                    self.stack.append(st.out2)
                    self.stack.append(st.out1)
                case .save:
                    self.stack.append(st.out1)
                case .match:
                    self.members.append(s)
                    return True
                case _:
                    self.members.append(s)
        return False

    def _f_build_start(mut self, nfa: NFA):
        self.stamp += 1
        self.members.clear()
        var matched = self._closure(nfa, nfa.start)
        # A start closure that already matches has nothing below it to
        # restart: truncation clears the bit, as on every other step.
        self.f_start = self.fwd.intern(
            self.members, not matched, matched, self.ncls
        )

    @always_inline
    def f_begin(mut self, pos: Int):
        self.f_run_start = pos

    @always_inline
    def f_end(mut self, pos: Int):
        self.fwd.bytes += pos - self.f_run_start
        self.f_run_start = pos

    @always_inline
    def f_is_match(self, id: Int) -> Bool:
        return self.fwd.flag.unsafe_get(id)

    @always_inline
    def _f_tag(self, id: Int) -> Int:
        """The tagged premultiplied value a transition into `id` stores."""
        var t = id * self.ncls * LLF_ROW_BYTES
        if self.fwd.flag.unsafe_get(id):
            t |= LLF_MATCH_TAG
        if id == self.f_start and self.jumps.pay:
            t |= LLF_START_TAG
        return t

    @no_inline
    def f_step(
        mut self, nfa: NFA, cur: Int, b: UInt8, pos: Int
    ) raises EngineGaveUp -> Int:
        """The transition of state `cur` (a plain id) on `b`, computed and
        cached on a miss (the walker reads a hit from the table itself), as
        the TAGGED premultiplied value the walker reads from the table; -1
        when the walk is dead. `pos` is `b`'s input offset (for the
        cache-thrash accounting). A clear re-interns `cur`, so the returned
        value is always valid in the current cache."""
        var col = Int(self.cls.unsafe_get(Int(b)))
        if self.fwd.trans.unsafe_get(cur * self.ncls + col) == LLF_DEAD:
            return -1
        self.stamp += 1
        self.members.clear()
        var matched = False
        var o = self.fwd.off.unsafe_get(cur)
        # A byte that is not a continuation byte, read while some thread
        # is inside a multi-byte character: that thread dies (valid UTF-8
        # never gets here), and so does every other older thread — they
        # run the same class automaton in step — so whatever survives was
        # started on this byte, from the restart closure. Only a
        # truncated sequence directly followed by a character the class
        # takes produces it.
        var fresh = False
        if self.track_fresh and (Int(b) & 0xC0) != 0x80:
            for i in range(self.fwd.cnt.unsafe_get(cur)):
                if self.mid_char.unsafe_get(
                    Int(self.fwd.pool.unsafe_get(o + i))
                ):
                    fresh = True
                    break
        for i in range(self.fwd.cnt.unsafe_get(cur)):
            var m = Int(self.fwd.pool.unsafe_get(o + i))
            if nfa.states.unsafe_get(m).kind == NFAStateKind.match:
                break
            if _consumes(nfa, m, b):
                if self._closure(nfa, nfa.states.unsafe_get(m).out1):
                    matched = True
                    break
        var restart = self.fwd.restart.unsafe_get(cur) and not matched
        if restart:
            if self._closure(nfa, nfa.start):
                matched = True
                restart = False
        if len(self.members) == 0 and not restart:
            self.fwd.trans.unsafe_get(cur * self.ncls + col) = LLF_DEAD
            return -1
        var src = cur
        if self.fwd.count() >= LLF_STATE_CAP:
            var bytes = self.fwd.bytes + (pos - self.f_run_start)
            if (
                self.fwd.clears >= LLF_MIN_CLEARS
                and bytes < self.fwd.built * LLF_MIN_BYTES_PER_STATE
            ):
                raise EngineGaveUp.llf_state_cap
            # Keep the walk: re-intern `cur` (and the start) after the
            # clear; the successor list is safe in `scratch`.
            self.scratch.clear()
            for i in range(len(self.members)):
                self.scratch.append(self.members.unsafe_get(i))
            self.members.clear()
            var o2 = self.fwd.off.unsafe_get(cur)
            for i in range(self.fwd.cnt.unsafe_get(cur)):
                self.members.append(Int(self.fwd.pool.unsafe_get(o2 + i)))
            var cur_restart = self.fwd.restart.unsafe_get(cur)
            var cur_match = self.fwd.flag.unsafe_get(cur)
            self.fwd.reset()
            self.f_run_start = pos
            src = self.fwd.intern(
                self.members, cur_restart, cur_match, self.ncls
            )
            self._f_build_start(nfa)
            self.members = self.scratch.copy()
        var id = self.fwd.intern(self.members, restart, matched, self.ncls)
        var t = self._f_tag(id)
        if fresh and len(self.members) > 0:
            t |= LLF_FRESH_TAG
        self.fwd.trans.unsafe_get(src * self.ncls + col) = Int32(t)
        return t

    # --- reverse ---------------------------------------------------------

    def _r_close(mut self):
        """Backward epsilon closure of `self.members` (already stamped), in
        place; sorted for a canonical identity."""
        var i = 0
        while i < len(self.members):
            var t = self.members.unsafe_get(i)
            i += 1
            var e = Int(self.eps_head.unsafe_get(t))
            while e >= 0:
                var p = e >> 1
                e = Int(self.eps_next.unsafe_get(e))
                if self.mark.unsafe_get(p) != self.stamp:
                    self.mark.unsafe_get(p) = self.stamp
                    self.members.append(p)
        sort_ids(self.members)

    def _r_accepts(self, nfa: NFA) -> Bool:
        for i in range(len(self.members)):
            if self.members.unsafe_get(i) == nfa.start:
                return True
        return False

    def _r_build_seed(mut self, nfa: NFA):
        self.stamp += 1
        self.members.clear()
        for i in range(len(self.matches)):
            var m = self.matches[i]
            self.mark.unsafe_get(m) = self.stamp
            self.members.append(m)
        self._r_close()
        self.r_seed = self.rev.intern(
            self.members, False, self._r_accepts(nfa), self.ncls
        )

    @no_inline
    def _r_step(
        mut self, nfa: NFA, cur: Int, b: UInt8, pos: Int
    ) raises EngineGaveUp -> Int:
        """`f_step` for the reverse cache, called for a transition that is
        not there yet: `b` is the byte that ends at `pos`."""
        var col = Int(self.cls.unsafe_get(Int(b)))
        self.stamp += 1
        self.members.clear()
        var o = self.rev.off.unsafe_get(cur)
        for i in range(self.rev.cnt.unsafe_get(cur)):
            var t = Int(self.rev.pool.unsafe_get(o + i))
            var c = Int(self.con_head.unsafe_get(t))
            while c >= 0:
                if self.mark.unsafe_get(c) != self.stamp and _consumes(
                    nfa, c, b
                ):
                    self.mark.unsafe_get(c) = self.stamp
                    self.members.append(c)
                c = Int(self.con_next.unsafe_get(c))
        if len(self.members) == 0:
            self.rev.trans.unsafe_get(cur * self.ncls + col) = LLF_DEAD
            return -1
        self._r_close()
        var src = cur
        if self.rev.count() >= LLF_STATE_CAP:
            var bytes = self.rev.bytes + (self.r_run_start - pos)
            # A reverse state of a wide pattern lists hundreds of members,
            # and building one costs by the member: the stored members set a
            # floor of their own, or going on is dearer than the Pike VM.
            if self.rev.clears >= LLF_MIN_CLEARS and bytes < max(
                self.rev.built * LLF_MIN_BYTES_PER_STATE,
                len(self.rev.pool) // 4,
            ):
                raise EngineGaveUp.llf_state_cap
            self.scratch = self.members.copy()
            self.members.clear()
            var o2 = self.rev.off.unsafe_get(cur)
            for i in range(self.rev.cnt.unsafe_get(cur)):
                self.members.append(Int(self.rev.pool.unsafe_get(o2 + i)))
            var cur_accept = self.rev.flag.unsafe_get(cur)
            self.rev.reset()
            self.r_run_start = pos
            src = self.rev.intern(self.members, False, cur_accept, self.ncls)
            self._r_build_seed(nfa)
            self.members = self.scratch.copy()
        var id = self.rev.intern(
            self.members, False, self._r_accepts(nfa), self.ncls
        )
        var t = id * self.ncls * LLF_ROW_BYTES
        if self.rev.flag.unsafe_get(id):
            t |= LLF_MATCH_TAG
        self.rev.trans.unsafe_get(src * self.ncls + col) = Int32(t)
        return t

    def rev_find_start(
        mut self, nfa: NFA, input: Span[Byte, _], end: Int, floor: Int
    ) raises EngineGaveUp -> Int:
        """Smallest position >= `floor` from which a match ends exactly at
        `end` (walking left until the set dies or `floor`), or -1."""
        var row = self.ncls * LLF_ROW_BYTES
        var cur = self.r_seed * row
        var pos = end
        var best = end if self.rev.flag.unsafe_get(self.r_seed) else -1
        var tb = self.rev.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
        var cls = self.cls.unsafe_ptr()
        self.r_run_start = end
        while pos > floor:
            var b = input.unsafe_get(pos - 1)
            # Byte-offset rows, as in the forward walk (LLF_ROW_BYTES).
            var c = Int(cls[unsafe_offset=Int(b)]) << 2
            var t = Int(tb.unsafe_offset(c + cur).unsafe_bitcast[Int32]()[])
            if t < 0:
                if t == Int(LLF_DEAD):
                    break
                t = self._r_step(nfa, cur // row, b, pos)
                if t < 0:
                    break
                tb = self.rev.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                cls = self.cls.unsafe_ptr()
            pos -= 1
            cur = t & LLF_ID_MASK
            if (t & LLF_MATCH_TAG) != 0:
                best = pos
        self.rev.bytes += self.r_run_start - pos
        return best

    def rev_trace(
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        end: Int,
        start: Int,
        mut trace: List[Int32],
    ) raises EngineGaveUp -> Bool:
        """The states of the walk back from a match's end to its start, by
        the distance from the start: `trace[i]` lists the NFA states that go
        on to that end from `start + i`. False when the cache was emptied on
        the way, and the ids are of no use."""
        var clears = self.rev.clears
        trace.resize(end - start + 1, 0)
        var id = self.r_seed
        self.r_run_start = end
        trace[end - start] = Int32(id)
        for pos in range(end - 1, start, -1):
            var b = input.unsafe_get(pos)
            var t = Int(
                self.rev.trans.unsafe_get(
                    id * self.ncls + Int(self.cls.unsafe_get(Int(b)))
                )
            )
            if t == Int(LLF_UNKNOWN):
                t = self._r_step(nfa, id, b, pos + 1)
            if t < 0:
                return False
            id = (t & LLF_ID_MASK) // (self.ncls * LLF_ROW_BYTES)
            trace[pos - start] = Int32(id)
        return self.rev.clears == clears
