"""Lazy DFAs: the patterns whose comptime tables overflowed, or that are too
wide for any (regex-automata's hybrid DFA, forward and reverse).

The runtime twin of static_lfdfa + static_rdfa, built on demand:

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
- `match()` asks a forward automaton of its own (`whole`), which starts once
  and drops nothing: its states are sets, as those of the classic table.

`^`, `$`, their multiline forms, `\\b` and the other ASCII word anchors: whether
one holds is a matter of the bytes on both sides, so a state keeps those that
the byte behind it leaves open, at their place in the order, with the kind
of that byte (`_CTX_*`); the transition knows the byte in front too, and
follows them or drops them. A match that such an anchor ends is therefore
found on the byte after it (LLK_BEFORE): the end of the input has a column
of its own. No lookaround and no backreferences (`lazy_eligible`).

Construction cost is what this engine lives or dies by — a bounded
repeat like `[\\s\\S]{0,100}` mints a new state every few dozen bytes — so
states are cheap to build and to find: transitions are per BYTE CLASS
(bytes no consuming state tells apart share a column, so a state computes
each behaviour once instead of once per distinct byte it meets), member
lists live in one flat Int32 pool, and interning is an open-addressing
table over a member hash, verified against the pool. A full cache is
emptied and the walk goes on from the state it was about to build; emptying
that stops paying (fewer than `LLF_MIN_BYTES_PER_STATE` bytes consumed per
state built after `LLF_MIN_CLEARS` times) raises, and the caller re-runs on
the Pike VM.
"""

from std.collections import Array
from std.memory import bitcast
from std.memory.alloc import unsafe_alloc

from .raw import max, min, range
from .ast import AnchorKind
from .charset import CharSet
from .constants import is_word_byte
from .nfa import NFA, NFAStateKind
from .fallback import EngineGaveUp
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    _POW2_HI,
    nibble_lookup,
)
from .simd_scan import first_lane_index, lane_bits
from std.sys.info import simd_width_of

# The start state's prefilter jumps are judged over this many, and kept
# while they average this many skipped bytes (`StartJumps`).
comptime LLF_JUMP_PROBATION = 64
comptime LLF_JUMP_MIN_AVG = 16
comptime LLF_STATE_CAP = 16384
"""Cached states per direction before the cache is cleared."""
# `QuietNotes`: every NOTE_STEP bytes up to NOTE_NEAR behind the match, every
# NOTE_FAR further on.
comptime NOTE_STEP = 256
comptime NOTE_NEAR = 8192
comptime NOTE_FAR = 4096
comptime NOTE_WAYS = 8
comptime NOTE_FROM = 4096
# So many walks in a row that met no note, and there are none for a while.
comptime NOTE_MISSES = 32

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
# The largest row offset is LLF_STATE_CAP * 256 classes * 4 = 2^24, well under
# the tags.
comptime LLF_MATCH_TAG = 1 << 29
comptime LLF_START_TAG = 1 << 28
comptime LLF_ID_MASK = LLF_START_TAG - 1
# Bytes per transition entry: the forward values' row scale.
comptime LLF_ROW_BYTES = 4

comptime LLK_BEFORE = 1 << 30
"""Tag of a transition: a match ends (backwards: may begin) in front of the
byte it is about."""
comptime LLK_DEAD_BEFORE: Int32 = -3
"""The same when nothing lives on."""

# A state that a walk stays in (`Rests`): how many are remembered at a time (the
# bits of `_rest_slot`), what a scan costs in bytes walked, what is given in
# advance, and how long the walk goes on without scans when that is spent, at
# first and at most.
comptime REST_SLOTS = 64
comptime REST_COST = 24
comptime REST_CREDIT = 128
comptime REST_WAIT = 64
comptime REST_WAIT_MAX = 4096

comptime _TABLE_FIRST = 256
"""Slots of a cache's hash table at first: a power of two. It grows with the
states, at a load of 1/4, because most walks build a handful."""


def has_anchor(nfa: NFA) -> Bool:
    var states = nfa.states.unsafe_ptr()
    for i in range(len(nfa.states)):
        if states[unsafe_offset=i].kind == NFAStateKind.anchor:
            return True
    return False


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


def _bit(b: Int) -> SIMD[DType.uint64, 4]:
    """Bit `b` of 256; none for 256."""
    var out = SIMD[DType.uint64, 4](0)
    if b < 256:
        out[b >> 6] = UInt64(1) << UInt64(b & 63)
    return out


def _boundaries(cs: CharSet) -> SIMD[DType.uint64, 4]:
    """The bytes that are in the set where the one before is not, or the other
    way round; bit 0 says nothing."""
    assert cs.bitmap_valid, "a consuming state's set has no bitmap"
    var words = bitcast[DType.uint64, 4](cs.bitmap)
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
                var i = 0
                while i < len(members) and (
                    Int(self.pool.unsafe_get(o + i)) == members.unsafe_get(i)
                ):
                    i += 1
                if i == len(members):
                    return id
            slot = (slot + 1) & mask

    def lookup(self, members: List[Int]) -> Int:
        """The id of the state with these members, or -1. The cache holds
        one state at least."""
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


comptime _CTX_EDGE = 0
comptime _CTX_NEWLINE = 1
comptime _CTX_WORD = 2
comptime _CTX_OTHER = 3


def lazy_eligible(nfa: NFA) -> Bool:
    """Comptime: every state is one that `LazyLF` knows: no lookaround,
    BACKREF or atomic group, and of the anchors those that one byte on each
    side decides."""
    var states = nfa.states.unsafe_ptr()
    for i in range(len(nfa.states)):
        ref st = states[unsafe_offset=i]
        var k = st.kind
        if k == NFAStateKind.anchor:
            if (
                st.anchor_type == AnchorKind.bol_crlf
                or st.anchor_type == AnchorKind.eol_crlf
                or st.charset_index >= 0
            ):
                return False
        elif not (
            k.is_consuming()
            or k == NFAStateKind.split
            or k == NFAStateKind.save
            or k == NFAStateKind.`match`
        ):
            return False
    return True


@always_inline
def _ctx_of(b: Int) -> Int:
    """The kind of a byte, or of none (-1), beside an anchor."""
    if b < 0:
        return _CTX_EDGE
    if b == 10:
        return _CTX_NEWLINE
    return _CTX_WORD if is_word_byte(UInt8(b)) else _CTX_OTHER


@always_inline
def left_ctx(input: Span[Byte, _], pos: Int) -> Int:
    """The kind of what is in front of `pos`."""
    return _ctx_of(-1 if pos == 0 else Int(input.unsafe_get(pos - 1)))


def _holds(kind: AnchorKind, left: Int, right: Int) -> Bool:
    """Does the anchor hold between bytes of these kinds?"""
    match kind:
        case .bol:
            return left == _CTX_EDGE
        case .bol_multiline:
            return left <= _CTX_NEWLINE
        case .eol:
            return right == _CTX_EDGE
        case .eol_multiline:
            return right <= _CTX_NEWLINE
        case _:
            var sides = 2 * Int(left == _CTX_WORD) + Int(right == _CTX_WORD)
            return (kind.word_table() >> sides) & 1 != 0


def _held(kind: AnchorKind, known: Int, left: Bool) -> Int:
    """For how many of the four kinds of byte on the other side does the
    anchor hold? `known` is on its left if `left`."""
    var n = 0
    for other in range(4):
        if left:
            n += Int(_holds(kind, known, other))
        else:
            n += Int(_holds(kind, other, known))
    return n


struct Rests(Copyable, Movable):
    """States that most bytes lead back to: `foo(?:\\s*.+){0,9}bar` reads a line
    without going anywhere. When four bytes have not moved it the walker asks
    here, for the next byte that does leave the state, and that is a vector scan
    where the table takes a load per byte that waits for the last. What the
    compile-time tables know of their states (`accel`) a table that is built on
    the way has to find out: the bytes that leave are a 16x16 bitmap
    (`AccelKind.truffle`), the union of those of the byte classes that do.

    A transition that is not computed yet counts as one that leaves. A state is
    named by its row offset, so all is forgotten when the cache is cleared."""

    # The bitmap of each byte class, 32 bytes, then REST_SLOTS of states.
    var maps: List[UInt8]
    var keys: List[Int32]
    var clears: Int
    # Bytes skipped, less REST_COST for every scan and one for each class
    # looked at.
    var credit: Int
    # Where the walker may ask again, and how far into a walk it may ask first.
    var next: Int
    var wait: Int

    def __init__(out self):
        self.maps = List[UInt8]()
        self.keys = List[Int32]()
        self.clears = 0
        self.credit = REST_CREDIT
        self.next = 0
        self.wait = REST_WAIT

    @no_inline
    def skip(
        mut self,
        fwd: _Cache,
        cls: List[UInt8],
        ncls: Int,
        input: Span[Byte, _],
        pos: Int,
        cur: Int,
    ) -> Int:
        """The first position from `pos` on with a byte that leaves the state at
        row offset `cur`, or one near the end of the input."""
        if self.clears != fwd.clears or len(self.keys) == 0:
            if len(self.keys) == 0:
                self.maps = List[UInt8](fill=0, length=32 * (ncls + REST_SLOTS))
                for b in range(256):
                    self.maps.unsafe_get(
                        32 * Int(cls.unsafe_get(b)) + (b >> 3 & 16) + (b & 15)
                    ) |= UInt8(1) << UInt8(b >> 4 & 7)
            self.keys = List[Int32](fill=-1, length=REST_SLOTS)
            self.clears = fwd.clears
        var trans = fwd.trans.unsafe_ptr().unsafe_offset(cur // LLF_ROW_BYTES)
        var key = Int32(cur)
        # (The top bits of a product: REST_SLOTS of them.)
        var k = Int((UInt32(key) * 0x9E3779B1) >> 26)
        var maps = self.maps.unsafe_ptr()
        var map = maps.unsafe_offset(32 * (ncls + k))
        if self.keys.unsafe_get(k) != key:
            var leaves = SIMD[DType.uint8, 32](0)
            for c in range(ncls):
                if trans[unsafe_offset=c] != key:
                    leaves |= maps.unsafe_offset(32 * c).unsafe_load[width=32]()
            self.credit -= ncls
            self.keys.unsafe_get(k) = key
            map.unsafe_store(leaves)
        comptime W = simd_width_of[DType.uint8]()
        var low = map.unsafe_load[width=16]()
        var high = map.unsafe_offset(16).unsafe_load[width=16]()
        var ip = Pointer(input.unsafe_ptr())
        var p = pos
        while p + W <= len(input):
            var v = ip.unsafe_offset(p).unsafe_load[width=W]()
            var lo = v & 0x0F
            var hi = v >> 4
            var rows = (
                (hi & 8)
                .eq(0)
                .select(nibble_lookup(low, lo), nibble_lookup(high, lo))
            )
            var bits = lane_bits((rows & nibble_lookup(_POW2_HI, hi)).ne(0))
            if bits != 0:
                p += first_lane_index(bits)
                # A transition that was missing may lead back here by now.
                var c = Int(cls.unsafe_get(Int(input.unsafe_get(p))))
                if trans[unsafe_offset=c] == key:
                    self.keys.unsafe_get(k) = -1
                break
            p += W
        self.credit = min(self.credit + p - pos - REST_COST, REST_CREDIT)
        self.next = p
        if self.credit < 0:
            self.next += self.wait
            self.wait = min(2 * self.wait, REST_WAIT_MAX)
            self.credit = 0
        elif self.credit == REST_CREDIT:
            self.wait = REST_WAIT
        return p


struct QuietNotes(Movable):
    """What the walks of a list verb found out behind their matches: from this
    state at this place no match end is to come. `(?:a[^;]*;){1,200}x|\\w` reads
    to the end of the text behind every letter, which was quadratic. The
    compile-time tables have `Ahead` for it.

    A walk is asked at every NOTE_STEP-th position, further on at every
    NOTE_FAR-th, and ends where an earlier one came by in the same state.
    Nothing is asked, and nothing allocated, before the walks of the verb that
    go so far have read NOTE_FROM bytes in vain. Where the walks come by in more
    states than a place has room for no note is ever met, and to ask cuts the
    long scans of `Rests` in pieces: the notes go, each time for four times
    as long."""

    # Of the `_Notes`, 0 as long as there are none.
    var at: Int
    var waste: Int
    var pause: Int

    @always_inline
    def __init__(out self):
        self.at = 0
        self.waste = 0
        self.pause = 4

    @always_inline
    def __deinit__(deinit self):
        if self.at != 0:
            _notes_free(self.at)

    @always_inline
    def begin(self, pos: Int) -> Int:
        """The first place at which a walk from `pos` is to ask."""
        if self.at == 0:
            return Int.max
        _notes(self.at)[].trail.clear()
        return (pos // NOTE_STEP + 1) * NOTE_STEP

    @always_inline
    def done(mut self, fwd: _Cache, last: Int, q: Int, length: Int):
        """A walk that found the match end `last` is over at `q`."""
        if q - last >= NOTE_STEP:
            self._note(fwd, last, q, length)

    @no_inline
    def _note(mut self, fwd: _Cache, last: Int, q: Int, length: Int):
        if self.at == 0:
            self.waste += q - last
            if self.waste > NOTE_FROM + length // 64:
                var p = unsafe_alloc[_Notes](1)
                p.unsafe_write(_Notes(length, fwd.clears))
                self.at = Int(p)
            return
        ref notes = _notes(self.at)[]
        notes.misses += 1
        if notes.misses > NOTE_MISSES:
            _notes_free(self.at)
            self.at = 0
            self.waste = -self.pause * length
            self.pause *= 4
            return
        notes.fresh(fwd)
        for i in range(len(notes.trail) - 1, -1, -1):
            var t = notes.trail.unsafe_get(i)
            if (t >> 32) * NOTE_STEP <= last:
                break
            var p = notes.cells.unsafe_ptr().unsafe_offset(
                (t >> 32) * NOTE_WAYS
            )
            # The oldest one goes.
            for k in range(NOTE_WAYS - 1):
                p[unsafe_offset=k] = p[unsafe_offset=k + 1]
            p[unsafe_offset=NOTE_WAYS - 1] = Int32(t & 0xFFFFFFFF)

    @no_inline
    def ask(self, fwd: _Cache, at: Int, cur: Int, since: Int) -> Int:
        """The walk is in state `cur` at the place `at`, `since` its start or
        its last match end: where it asks next, or -1, there is no match end
        to come."""
        ref notes = _notes(self.at)[]
        notes.fresh(fwd)
        var cell = at // NOTE_STEP
        var p = notes.cells.unsafe_ptr().unsafe_offset(cell * NOTE_WAYS)
        if p.unsafe_load[width=NOTE_WAYS]().eq(Int32(cur)).reduce_or():
            notes.misses = -1
            return -1
        notes.trail.append(cell << 32 | cur)
        var step = NOTE_STEP if at - since < NOTE_NEAR else NOTE_FAR
        return (at // step + 1) * step


struct _Notes(Movable):
    """What `QuietNotes` points at."""

    # NOTE_WAYS states for each place, by their row offset.
    var cells: List[Int32]
    # The places of the current walk: the cell, and the state in 32 bits.
    var trail: List[Int]
    var clears: Int
    # The walks since one met a note.
    var misses: Int

    def __init__(out self, length: Int, clears: Int):
        self.cells = List[Int32](
            fill=-1, length=(length // NOTE_STEP + 1) * NOTE_WAYS
        )
        self.trail = List[Int]()
        self.clears = clears
        self.misses = 0

    def fresh(mut self, fwd: _Cache):
        """Forgets it all where the states of before are no more."""
        if self.clears != fwd.clears:
            for i in range(len(self.cells)):
                self.cells.unsafe_get(i) = -1
            self.trail.clear()
            self.clears = fwd.clears


@always_inline
def _notes(at: Int) -> Pointer[_Notes, MutAnyOrigin]:
    return Pointer[_Notes, MutAnyOrigin](unsafe_from_address=at)


@no_inline
def _notes_free(at: Int):
    var p = _notes(at)
    p.unsafe_deinit_pointee()
    p.unsafe_free()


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


struct FarLF(Copyable, Movable):
    """The automaton of `Regex._bt_far`, for which hardly any pattern that may
    ask it does: the address of what `build` made, 0 until then. Setting up an
    empty one and taking it down was more code than the match() of such a
    pattern. A copy has none yet."""

    var at: Int
    var asked: Int
    """How often it was called without being used yet."""
    var free: def(Int) thin -> None
    """The way back, known to those only that call `build`."""
    var room: Array[Int, 32]
    """Never read. A `mut` argument of up to 256 bytes is passed by value and
    handed back, field by field, by every out-of-line function that takes it:
    with this a `Regex` is larger and goes by address."""

    @always_inline
    def __init__(out self):
        self.at = 0
        self.asked = 0
        self.free = _far_none
        self.room = Array[Int, 32](uninitialized=True)

    @always_inline
    def __init__(out self, *, copy: Self):
        self = Self()

    @always_inline
    def __deinit__(deinit self):
        if self.at != 0:
            self.free(self.at)

    def build(mut self, var nfa: NFA):
        assert self.at == 0, "the lazy automaton is already built"
        var p = unsafe_alloc[FarLFStore](1)
        # (In place, field by field.)
        Pointer(to=p[].nfa).unsafe_write(nfa^)
        Pointer(to=p[].llf).unsafe_write(LazyLF())
        self.at = Int(p)
        self.free = _far_free

    @always_inline
    def store(self) -> Pointer[FarLFStore, MutAnyOrigin]:
        assert self.at != 0, "the lazy automaton is not built"
        return Pointer[FarLFStore, MutAnyOrigin](unsafe_from_address=self.at)


struct FarLFStore:
    """What `FarLF` points at."""

    var nfa: NFA
    var llf: LazyLF

    def __init__(out self, *, deinit move: Self):
        """Nobody moves one. Mojo's own goes through the fields of the fields:
        540 lines of IR in every program that searches."""
        self.nfa = move.nfa^
        self.llf = move.llf^


def _far_none(at: Int):
    pass


def _far_free(at: Int):
    var p = Pointer[FarLFStore, MutAnyOrigin](unsafe_from_address=at)
    p.unsafe_deinit_pointee()
    p.unsafe_free()


struct LazyLF(Copyable, Movable):
    """Forward and reverse lazy automata of one NFA.

    The members of a forward state are NFA states in priority order:
    consuming ones, MATCH as the last, and anchors that the byte in front
    will decide. Those of a reverse state are the NFA states from which the
    match goes on to its end, and `n + a` for an anchor `a` that would lead
    into them if the byte behind allows it. Where there is such an anchor a
    last member, `-1 - ctx`, names the byte the state came by."""

    var whole: Bool
    """For `match()`: a forward state is a sorted set of NFA states, nothing
    starts later, and nothing is dropped behind a MATCH."""
    var ready: Bool
    var sides: Bool
    """There are anchors."""
    var cls: List[UInt8]
    var ncls: Int
    """The byte classes, and the end of the input as the last one."""
    var mark: List[Int]
    var now: List[Int]
    """Visit stamps: of the position behind the byte, and in front of it."""
    var stamp: Int
    var stack: List[Int]
    var todo: List[Int]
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
    var rev: _Cache
    var starts: Array[Int, 8]
    """The forward start states by the byte in front, -1 where not built, and
    behind them those of `match_prefix()` (`f_start`'s `once`)."""
    var seeds: Array[Int, 4]
    """The reverse ones by the byte behind."""
    var run_start: Int
    var jumps: StartJumps
    var rests: Rests

    def __init__(out self, whole: Bool = False):
        self.whole = whole
        self.ready = False
        self.sides = False
        self.jumps = StartJumps()
        self.rests = Rests()
        self.cls = List[UInt8]()
        self.ncls = 1
        self.mark = List[Int]()
        self.now = List[Int]()
        self.stamp = 0
        self.stack = List[Int]()
        self.todo = List[Int]()
        self.members = List[Int]()
        self.eps_head = List[Int32]()
        self.eps_next = List[Int32]()
        self.con_head = List[Int32]()
        self.con_next = List[Int32]()
        self.matches = List[Int]()
        self.fwd = _Cache()
        self.rev = _Cache()
        self.starts = Array[Int, 8](fill=-1)
        self.seeds = Array[Int, 4](fill=-1)
        self.run_start = 0

    def __init__(out self, *, copy: Self):
        """A copy has built nothing yet."""
        self = Self(copy.whole)

    def _eps_edge(mut self, edge: Int, to: Int):
        if to >= 0 and to < len(self.eps_head):
            self.eps_next[edge] = self.eps_head[to]
            self.eps_head[to] = Int32(edge)

    def ensure_init(mut self, nfa: NFA):
        if self.ready:
            return
        self.ready = True
        var n = len(nfa.states)
        self.mark = List[Int](fill=0, length=n)
        self.now = List[Int](fill=0, length=n)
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
                case .anchor:
                    self.sides = True
                    self._eps_edge(2 * s, st.out1)
                case .match:
                    self.matches.append(s)
                case _:
                    if st.out1 >= 0 and st.out1 < n:
                        self.con_next[s] = self.con_head[st.out1]
                        self.con_head[st.out1] = Int32(s)
        self.ncls = byte_classes(nfa, self.cls, self.sides) + 1

    # --- forward ---------------------------------------------------------

    def _close(mut self, nfa: NFA, seed: Int, left: Int) -> Bool:
        """The ordered closure of `seed` at the position behind a byte of
        the kind `left`, appended to `members`. True: it reached MATCH,
        which is then the last one: whatever is still on the stack ranks
        below a finished thread. (`whole` keeps it.)"""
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
                case .anchor:
                    var held = _held(st.anchor_type, left, True)
                    if held == 4:
                        self.stack.append(st.out1)
                    elif held > 0:
                        self.members.append(s)
                case .match:
                    self.members.append(s)
                    if not self.whole:
                        return True
                case _:
                    self.members.append(s)
        return False

    def _named(mut self, nfa: NFA, ctx: Int):
        """The last member of a state with an open anchor."""
        if not self.sides:
            return
        var n = len(nfa.states)
        for i in range(len(self.members)):
            var m = self.members.unsafe_get(i)
            if m >= n or nfa.states.unsafe_get(m).kind == NFAStateKind.anchor:
                self.members.append(-1 - ctx)
                return

    def _f_intern(
        mut self, nfa: NFA, ctx: Int, restart: Bool, matched: Bool
    ) -> Int:
        if self.whole:
            sort_ids(self.members)
        self._named(nfa, ctx)
        return self.fwd.intern(self.members, restart, matched, self.ncls)

    def f_start(mut self, nfa: NFA, left: Int, once: Bool = False) -> Int:
        """The state in which a search begins behind a byte of this kind, or
        (`once`) a match that starts nowhere else."""
        var at = left + 4 * Int(once)
        var id = self.starts.unsafe_get(at)
        if id >= 0:
            return id
        self.stamp += 1
        self.members.clear()
        var matched = self._close(nfa, nfa.start, left)
        # A start closure that already matches has nothing below it to
        # restart.
        id = self._f_intern(
            nfa,
            left,
            not (matched or self.whole or once)
            and nfa.start_anchor != AnchorKind.bol,
            matched,
        )
        self.starts[at] = id
        return id

    @staticmethod
    def _room(
        mut cache: _Cache, walked: Int, by_member: Int
    ) raises EngineGaveUp -> Bool:
        """Make room for one more state. False: by emptying the cache, and
        no id of before is one any more. `walked`: the bytes of the current
        walk. A state of a wide pattern lists hundreds of members, and
        building one costs by the member: the stored members, over
        `by_member`, set a floor of their own, or going on is dearer than
        the Pike VM."""
        if cache.count() < LLF_STATE_CAP:
            return True
        if cache.clears >= LLF_MIN_CLEARS and cache.bytes + walked < max(
            cache.built * LLF_MIN_BYTES_PER_STATE,
            len(cache.pool) // by_member,
        ):
            raise EngineGaveUp.llf_state_cap
        cache.reset()
        return False

    @no_inline
    def f_step(
        mut self, nfa: NFA, cur: Int, b: Int, pos: Int
    ) raises EngineGaveUp -> Int:
        """The transition of state `cur` (an id) on the byte `b` at `pos`, or
        on the end of the input (-1): the row offset of the next state with
        its tags, or LLF_DEAD, or LLK_DEAD_BEFORE."""
        var col = self.ncls - 1
        if b >= 0:
            col = Int(self.cls.unsafe_get(b))
        self.stamp += 1
        self.members.clear()
        var o = self.fwd.off.unsafe_get(cur)
        var cnt = self.fwd.cnt.unsafe_get(cur)
        var left = 0
        if cnt > 0:
            var last = Int(self.fwd.pool.unsafe_get(o + cnt - 1))
            if last < 0:
                left = -1 - last
                cnt -= 1
        var right = _ctx_of(b)
        var before = False
        var matched = False
        for i in range(cnt):
            # What the anchors among them lead to stands in their place.
            var m = Int(self.fwd.pool.unsafe_get(o + i))
            if not self.whole and (
                nfa.states.unsafe_get(m).kind == NFAStateKind.match
            ):
                # The tag of the transition to this state has said so, and
                # it does not restart.
                break
            self.todo.append(m)
            while len(self.todo) > 0:
                var s = self.todo.pop()
                if s < 0 or self.now.unsafe_get(s) == self.stamp:
                    continue
                self.now.unsafe_get(s) = self.stamp
                ref st = nfa.states.unsafe_get(s)
                match st.kind:
                    case .split:
                        self.todo.append(st.out2)
                        self.todo.append(st.out1)
                    case .save:
                        self.todo.append(st.out1)
                    case .anchor:
                        if _holds(st.anchor_type, left, right):
                            self.todo.append(st.out1)
                    case .match:
                        before = b < 0 or not self.whole
                    case _:
                        if b >= 0 and _consumes(nfa, s, UInt8(b)):
                            matched = self._close(nfa, st.out1, right)
                if before or matched:
                    self.todo.clear()
            if before or matched:
                break
        var restart = self.fwd.restart.unsafe_get(cur) and not (
            before or matched
        )
        if restart and b >= 0 and self._close(nfa, nfa.start, right):
            matched = True
            restart = False
        var t = Int(LLK_DEAD_BEFORE) if before else Int(LLF_DEAD)
        var kept = True
        if b >= 0 and (len(self.members) > 0 or restart):
            if not self._room(self.fwd, pos - self.run_start, 16):
                self.run_start = pos
                self.starts = Array[Int, 8](fill=-1)
                kept = False
            var id = self._f_intern(nfa, right, restart, matched)
            t = id * self.ncls * LLF_ROW_BYTES
            if matched:
                t |= LLF_MATCH_TAG
            if before:
                t |= LLK_BEFORE
            if restart and self.jumps.pay:
                # A bare start state? Building it is what tells.
                var bare = self.f_start(nfa, right)
                if id == bare:
                    t |= LLF_START_TAG
        if kept:
            self.fwd.trans.unsafe_get(cur * self.ncls + col) = Int32(t)
        return t

    # --- reverse ---------------------------------------------------------

    def _r_close(mut self, nfa: NFA, left: Int, right: Int):
        """The states with an epsilon path into `members`, which are stamped
        in `mark`, at a position in front of a byte of the kind `right`.
        `left` is the kind of the one behind it, or -1: not known yet."""
        var n = len(nfa.states)
        var i = 0
        while i < len(self.members):
            var t = self.members.unsafe_get(i)
            i += 1
            if t >= n:
                continue
            var e = Int(self.eps_head.unsafe_get(t))
            while e >= 0:
                var p = e >> 1
                e = Int(self.eps_next.unsafe_get(e))
                if self.mark.unsafe_get(p) == self.stamp:
                    continue
                self.mark.unsafe_get(p) = self.stamp
                ref st = nfa.states.unsafe_get(p)
                if st.kind == NFAStateKind.anchor:
                    if left >= 0:
                        if not _holds(st.anchor_type, left, right):
                            continue
                    else:
                        var held = _held(st.anchor_type, right, False)
                        if held == 0:
                            continue
                        if held < 4:
                            p += n
                self.members.append(p)

    def _r_intern(mut self, nfa: NFA, right: Int) -> Int:
        var starts = self.mark.unsafe_get(nfa.start) == self.stamp
        if (
            starts
            and nfa.states.unsafe_get(nfa.start).kind == NFAStateKind.anchor
        ):
            # Marked, but dropped or open.
            starts = False
            for i in range(len(self.members)):
                starts = starts or self.members.unsafe_get(i) == nfa.start
        sort_ids(self.members)
        self._named(nfa, right)
        return self.rev.intern(self.members, False, starts, self.ncls)

    def r_seed(mut self, nfa: NFA, right: Int) -> Int:
        """The state in which the walk back from a match's end begins, in
        front of a byte of this kind."""
        var id = self.seeds.unsafe_get(right)
        if id >= 0:
            return id
        self.stamp += 1
        self.members.clear()
        for i in range(len(self.matches)):
            var m = self.matches[i]
            self.mark.unsafe_get(m) = self.stamp
            self.members.append(m)
        self._r_close(nfa, -1, right)
        id = self._r_intern(nfa, right)
        self.seeds[right] = id
        return id

    @no_inline
    def _r_step(
        mut self, nfa: NFA, cur: Int, b: Int, pos: Int
    ) raises EngineGaveUp -> Int:
        """`f_step` of the reverse automaton, for the byte `b` that ends at
        `pos`, or the start of the input (-1)."""
        var n = len(nfa.states)
        var col = self.ncls - 1
        if b >= 0:
            col = Int(self.cls.unsafe_get(b))
        var o = self.rev.off.unsafe_get(cur)
        var cnt = self.rev.cnt.unsafe_get(cur)
        var before = False
        self.stamp += 1
        self.members.clear()
        for i in range(cnt):
            var m = Int(self.rev.pool.unsafe_get(o + i))
            if m >= 0 and m < n:
                self.mark.unsafe_get(m) = self.stamp
                self.members.append(m)
        var left = _ctx_of(b)
        if cnt > 0 and Int(self.rev.pool.unsafe_get(o + cnt - 1)) < 0:
            # The open anchors, and all that comes in front of them.
            var right = -1 - Int(self.rev.pool.unsafe_get(o + cnt - 1))
            self._r_close(nfa, left, right)
            for i in range(len(self.members)):
                before = before or self.members.unsafe_get(i) == nfa.start
        var t = Int(LLK_DEAD_BEFORE) if before else Int(LLF_DEAD)
        var kept = True
        if b >= 0:
            var here = self.members.copy()
            self.stamp += 1
            self.members.clear()
            for i in range(len(here)):
                var c = Int(self.con_head.unsafe_get(here.unsafe_get(i)))
                while c >= 0:
                    if self.mark.unsafe_get(c) != self.stamp and _consumes(
                        nfa, c, UInt8(b)
                    ):
                        self.mark.unsafe_get(c) = self.stamp
                        self.members.append(c)
                    c = Int(self.con_next.unsafe_get(c))
            if len(self.members) > 0:
                self._r_close(nfa, -1, left)
                if not self._room(self.rev, self.run_start - pos, 4):
                    self.run_start = pos
                    self.seeds = Array[Int, 4](fill=-1)
                    kept = False
                var id = self._r_intern(nfa, left)
                t = id * self.ncls * LLF_ROW_BYTES
                if self.rev.flag.unsafe_get(id):
                    t |= LLF_MATCH_TAG
                if before:
                    t |= LLK_BEFORE
        if kept:
            self.rev.trans.unsafe_get(cur * self.ncls + col) = Int32(t)
        return t

    def rev_find_start(
        mut self, nfa: NFA, input: Span[Byte, _], end: Int, floor: Int
    ) raises EngineGaveUp -> Int:
        """Smallest position >= `floor` from which a match ends exactly at
        `end`, or -1."""
        var row = self.ncls * LLF_ROW_BYTES
        var right = -1
        if end < len(input):
            right = Int(input.unsafe_get(end))
        var id = self.r_seed(nfa, _ctx_of(right))
        var best = end if self.rev.flag.unsafe_get(id) else -1
        var cur = id * row
        var pos = end
        self.run_start = end
        var tb = self.rev.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
        var cls = self.cls.unsafe_ptr()
        var live = True
        while pos > floor:
            var b = Int(input.unsafe_get(pos - 1))
            # Byte-offset rows, as in the forward walk (LLF_ROW_BYTES).
            var c = Int(cls[unsafe_offset=b]) * LLF_ROW_BYTES
            var t = Int(tb.unsafe_offset(cur + c).unsafe_bitcast[Int32]()[])
            if t < 0:
                if t == Int(LLF_UNKNOWN):
                    t = self._r_step(nfa, cur // row, b, pos)
                    tb = self.rev.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                    cls = self.cls.unsafe_ptr()
                if t < 0:
                    if t == Int(LLK_DEAD_BEFORE):
                        best = pos
                    live = False
                    break
            pos -= 1
            cur = t & LLF_ID_MASK
            if (t & LLK_BEFORE) != 0:
                best = pos + 1
            # (No branch: this one is a toss-up at every capital.)
            best = pos if (t & LLF_MATCH_TAG) != 0 else best
        if live and self.sides:
            # In front of the first byte asked about, an anchor may be open.
            var b = Int(input.unsafe_get(pos - 1)) if pos > 0 else -1
            var c = Int(cls[unsafe_offset=b]) if b >= 0 else self.ncls - 1
            var t = Int(self.rev.trans.unsafe_get(cur // LLF_ROW_BYTES + c))
            if t == Int(LLF_UNKNOWN):
                t = self._r_step(nfa, cur // row, b, pos)
            if t == Int(LLK_DEAD_BEFORE) or (t >= 0 and (t & LLK_BEFORE) != 0):
                best = pos
        self.rev.bytes += self.run_start - pos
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
        the way, and the ids are of no use. Where a state has open anchors
        its list is not the whole answer."""
        var clears = self.rev.clears
        trace.resize(end - start + 1, 0)
        var right = -1
        if end < len(input):
            right = Int(input.unsafe_get(end))
        var id = self.r_seed(nfa, _ctx_of(right))
        self.run_start = end
        trace[end - start] = Int32(id)
        for pos in range(end - 1, start, -1):
            var b = Int(input.unsafe_get(pos))
            var t = Int(
                self.rev.trans.unsafe_get(
                    id * self.ncls + Int(self.cls.unsafe_get(b))
                )
            )
            if t == Int(LLF_UNKNOWN):
                t = self._r_step(nfa, id, b, pos + 1)
            if t < 0:
                return False
            id = (t & LLF_ID_MASK) // (self.ncls * LLF_ROW_BYTES)
            trace[pos - start] = Int32(id)
        return self.rev.clears == clears

    def whole_match(
        mut self, nfa: NFA, input: Span[Byte, _], start: Int
    ) raises EngineGaveUp -> Bool:
        """Does a match span exactly `[start, len(input))`? Of an automaton
        that is `whole`."""
        self.ensure_init(nfa)
        var n = len(input)
        var row = self.ncls * LLF_ROW_BYTES
        var cur = row * self.f_start(nfa, left_ctx(input, start))
        var q = start
        self.run_start = start
        var tb = self.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
        var cls = self.cls.unsafe_ptr()
        while True:
            var b = -1
            var c = row - LLF_ROW_BYTES
            if q < n:
                b = Int(input.unsafe_get(q))
                c = Int(cls[unsafe_offset=b]) * LLF_ROW_BYTES
            var t = Int(tb.unsafe_offset(cur + c).unsafe_bitcast[Int32]()[])
            if t >= 0:
                q += 1
                cur = t
                continue
            if t == Int(LLF_UNKNOWN):
                t = self.f_step(nfa, cur // row, b, q)
                tb = self.fwd.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                cls = self.cls.unsafe_ptr()
            if t < 0:
                self.fwd.bytes += q - self.run_start
                return t == Int(LLK_DEAD_BEFORE)
            q += 1
            cur = t
