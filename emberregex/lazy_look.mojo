"""The lazy engines of a pattern that is too wide for the backtracker.

`Regex._wide`: past WALK_MAX_STATES the specialized walk, a function per
NFA state, takes LLVM longer than anyone waits. Such a pattern runs on
engines that are data at run time. Without anchors its searches are those
of `LazyLF`. The two structs here are the rest of what it needs.

`LookLF` is that same pair of walks, leftmost-first forward for the end and
a set automaton back for the start, for a pattern with `^`, `$`, their
multiline forms, `\\b` and the other ASCII word anchors. Whether an anchor
holds is a matter of the bytes on both sides, so a state keeps those that
the byte behind it leaves open, at their place in the order, with the kind
of that byte (`_CTX_*`); the transition knows the byte in front too, and
follows them or drops them. A match that such an anchor ends is therefore
found on the byte after it (LLK_BEFORE): the end of the input has a column
of its own.

`LazySlots` writes the slots of a match whose span is known. For an NFA
state and the byte in front it keeps the ways on, in priority order: the
SAVEs on the path and the state behind the byte. Where there is one the
walk just goes on; a wide alternation is one table read, and not a visit to
each arm.
"""

from std.collections import Array

from .ast import AnchorKind
from .constants import is_word_byte
from .fallback import EngineGaveUp
from .lazy_lf import (
    LLF_DEAD,
    LLF_ID_MASK,
    LLF_MATCH_TAG,
    LLF_MIN_BYTES_PER_STATE,
    LLF_MIN_CLEARS,
    LLF_ROW_BYTES,
    LLF_START_TAG,
    LLF_STATE_CAP,
    Backwards,
    StartJumps,
    _Cache,
    _consumes,
    byte_classes,
    sort_ids,
)
from .nfa import NFA, NFAStateKind

comptime LLK_BEFORE = 1 << 30
"""Tag of a transition: a match ends (backwards: may begin) in front of the
byte it is about."""
comptime LLK_DEAD_BEFORE: Int32 = -3
"""The same when nothing lives on."""

comptime LSL_STEPS = 64
"""What `LazySlots.fill` may try per byte of the span, on top of
LSL_STEPS_MIN, before it leaves the span to the caller."""
comptime LSL_STEPS_MIN = 4096
comptime LSL_CELLS = 1 << 22
"""Cells of `LazySlots`' tables before they are emptied: 16 MB."""

comptime LSL_PICKS = 1024
"""Entries of `LazySlots.picks`, a power of two."""

comptime _CTX_EDGE = 0
comptime _CTX_NEWLINE = 1
comptime _CTX_WORD = 2
comptime _CTX_OTHER = 3


def lazy_look_eligible(nfa: NFA) -> Bool:
    """Comptime: every state is one that `LookLF` knows: no lookaround,
    BACKREF or atomic group, and of the anchors those that one byte on each
    side decides."""
    var states = nfa.states.unsafe_ptr()
    for i in range(len(nfa.states)):
        ref st = states[unsafe_offset=i]
        match st.kind:
            case .anchor:
                match st.anchor_type:
                    case .bol_crlf | .eol_crlf:
                        return False
                    case _:
                        if st.charset_index >= 0:
                            return False
            case .lookahead | .lookbehind | .backref | .atomic | .cut:
                return False
            case .char | .charset | .any | .split | .save | .match:
                pass
    return True


@always_inline
def _ctx_of(b: Int) -> Int:
    """The kind of a byte, or of none (-1), beside an anchor."""
    if b < 0:
        return _CTX_EDGE
    if b == 10:
        return _CTX_NEWLINE
    return _CTX_WORD if is_word_byte(UInt8(b)) else _CTX_OTHER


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


struct LookLF(Backwards, Copyable, Movable):
    """Forward and reverse lazy automata of an NFA with anchors.

    The members of a forward state are NFA states in priority order:
    consuming ones, MATCH as the last, and anchors that the byte in front
    will decide. Those of a reverse state are the NFA states from which the
    match goes on to its end, and `n + a` for an anchor `a` that would lead
    into them if the byte behind allows it. Where there is such an anchor a
    last member, `-1 - ctx`, names the byte the state came by."""

    var ready: Bool
    var cls: List[UInt8]
    var ncls: Int
    """The byte classes, and the end of the input as the last one."""
    var mark: List[Int]
    var now: List[Int]
    """Visit stamps: of the position behind the byte, and in front of it."""
    var stamp: Int
    var stack: List[Int]
    var members: List[Int]
    var eps_head: List[Int32]
    var eps_next: List[Int32]
    var con_head: List[Int32]
    var con_next: List[Int32]
    var matches: List[Int]
    var fwd: _Cache
    var rev: _Cache
    var starts: Array[Int, 4]
    """The forward start states by the byte in front, -1 where not built."""
    var seeds: Array[Int, 4]
    """The reverse ones by the byte behind."""
    var run_start: Int
    var jumps: StartJumps

    def __init__(out self):
        self.ready = False
        self.jumps = StartJumps()
        self.cls = List[UInt8]()
        self.ncls = 1
        self.mark = List[Int]()
        self.now = List[Int]()
        self.stamp = 0
        self.stack = List[Int]()
        self.members = List[Int]()
        self.eps_head = List[Int32]()
        self.eps_next = List[Int32]()
        self.con_head = List[Int32]()
        self.con_next = List[Int32]()
        self.matches = List[Int]()
        self.fwd = _Cache()
        self.rev = _Cache()
        self.starts = Array[Int, 4](fill=-1)
        self.seeds = Array[Int, 4](fill=-1)
        self.run_start = 0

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
                case .save | .anchor:
                    self._eps_edge(2 * s, st.out1)
                case .match:
                    self.matches.append(s)
                case _:
                    if st.out1 >= 0 and st.out1 < n:
                        self.con_next[s] = self.con_head[st.out1]
                        self.con_head[st.out1] = Int32(s)
        self.ncls = byte_classes(nfa, self.cls, True) + 1

    # --- forward ---------------------------------------------------------

    def _close(mut self, nfa: NFA, seed: Int, left: Int) -> Bool:
        """The ordered closure of `seed` at the position behind a byte of
        the kind `left`, appended to `members`. True: it reached MATCH,
        which is then the last one."""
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
                    return True
                case _:
                    self.members.append(s)
        return False

    def _named(mut self, nfa: NFA, ctx: Int):
        """The last member of a state with an open anchor."""
        var n = len(nfa.states)
        for i in range(len(self.members)):
            var m = self.members.unsafe_get(i)
            if m >= n or nfa.states.unsafe_get(m).kind == NFAStateKind.anchor:
                self.members.append(-1 - ctx)
                return

    def f_start(mut self, nfa: NFA, left: Int) -> Int:
        """The state in which a search begins behind a byte of this kind."""
        var id = self.starts[left]
        if id >= 0:
            return id
        self.stamp += 1
        self.members.clear()
        var matched = self._close(nfa, nfa.start, left)
        self._named(nfa, left)
        id = self.fwd.intern(
            self.members,
            not matched and nfa.start_anchor != AnchorKind.bol,
            matched,
            self.ncls,
        )
        self.starts[left] = id
        return id

    @staticmethod
    def _room(mut cache: _Cache, walked: Int) raises EngineGaveUp -> Bool:
        """Make room for one more state. False: by emptying the cache, and
        no id of before is one any more. `walked`: the bytes of the current
        walk."""
        if cache.count() < LLF_STATE_CAP:
            return True
        if cache.clears >= LLF_MIN_CLEARS and cache.bytes + walked < max(
            cache.built * LLF_MIN_BYTES_PER_STATE, len(cache.pool) // 4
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
        var todo = List[Int]()
        for i in range(cnt):
            # What the anchors among them lead to stands in their place.
            todo.append(Int(self.fwd.pool.unsafe_get(o + i)))
            while len(todo) > 0 and not (before or matched):
                var s = todo.pop()
                if s < 0 or self.now.unsafe_get(s) == self.stamp:
                    continue
                self.now.unsafe_get(s) = self.stamp
                ref st = nfa.states.unsafe_get(s)
                match st.kind:
                    case .split:
                        todo.append(st.out2)
                        todo.append(st.out1)
                    case .save:
                        todo.append(st.out1)
                    case .anchor:
                        if _holds(st.anchor_type, left, right):
                            todo.append(st.out1)
                    case .match:
                        before = True
                    case _:
                        if b >= 0 and _consumes(nfa, s, UInt8(b)):
                            matched = self._close(nfa, st.out1, right)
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
            self._named(nfa, right)
            if not self._room(self.fwd, pos - self.run_start):
                self.run_start = pos
                self.starts = Array[Int, 4](fill=-1)
                kept = False
            var id = self.fwd.intern(self.members, restart, matched, self.ncls)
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
        var id = self.seeds[right]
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
                if not self._room(self.rev, self.run_start - pos):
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
        while True:
            var b = -1
            var col = self.ncls - 1
            if pos > 0:
                b = Int(input.unsafe_get(pos - 1))
                col = Int(cls[unsafe_offset=b])
            var t = Int(
                tb.unsafe_offset(cur + col * LLF_ROW_BYTES).unsafe_bitcast[
                    Int32
                ]()[]
            )
            if t == -1:
                t = self._r_step(nfa, cur // row, b, pos)
                tb = self.rev.trans.unsafe_ptr().unsafe_bitcast[UInt8]()
                cls = self.cls.unsafe_ptr()
            if t < 0:
                if t == Int(LLK_DEAD_BEFORE):
                    best = pos
                break
            if (t & LLK_BEFORE) != 0:
                best = pos
            if pos <= floor:
                break
            pos -= 1
            cur = t & LLF_ID_MASK
            if (t & LLF_MATCH_TAG) != 0:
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
        """`LazyLF.rev_trace`. Where a state has open anchors its list is
        not the whole answer."""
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
            if t == -1:
                t = self._r_step(nfa, id, b, pos + 1)
            if t < 0:
                return False
            id = (t & LLF_ID_MASK) // (self.ncls * LLF_ROW_BYTES)
            trace[pos - start] = Int32(id)
        return self.rev.clears == clears


struct LazySlots(Copyable, Movable):
    """The ways on from the NFA states of a wide pattern, for the slots of a
    match whose span is known.

    `rows` has the row of (state, kind of the byte behind); a row has a cell
    per byte class, for the ways that take such a byte, and four more for
    those to MATCH, by the kind of the byte in front. A cell is where the
    ways stand in `ways`, or -1 while nobody has asked: their number, then
    for each the state behind the byte, the number of SAVEs on the path, and
    their slots. Two ways into one state are one, the first: from there on
    they are the same."""

    var ready: Bool
    var cls: List[UInt8]
    var ncls: Int
    var rows: List[Int32]
    var cells: List[Int32]
    var ways: List[Int32]
    var sides: Bool
    """There are anchors."""
    var mark: List[Int]
    var stamp: Int
    var open: List[Int]
    var undo: List[Int]
    var trace: List[Int32]
    var picks: List[Int]
    """What came of asking the trace: LSL_PICKS times a cell in `ways`, a
    reverse state, and there the first way on and how many are left. For as
    long as neither table is emptied (`clears`)."""
    var clears: Int
    var asks: Bool
    """The last match had a way that led nowhere: the next one is traced
    from the outset."""
    var forked: Bool
    """The last `fill` without a trace had more than one way on somewhere:
    that it found none to the end is not final."""

    def __init__(out self):
        self.ready = False
        self.sides = False
        self.open = List[Int]()
        self.undo = List[Int]()
        self.trace = List[Int32]()
        self.picks = List[Int]()
        self.clears = 0
        self.asks = False
        self.forked = False
        self.cls = List[UInt8]()
        self.ncls = 1
        self.rows = List[Int32]()
        self.cells = List[Int32]()
        self.ways = List[Int32]()
        self.mark = List[Int]()
        self.stamp = 0

    def ensure_init(mut self, nfa: NFA):
        if self.ready:
            return
        self.ready = True
        for i in range(len(nfa.states)):
            if nfa.states.unsafe_get(i).kind == NFAStateKind.anchor:
                self.sides = True
        self.ncls = byte_classes(nfa, self.cls, self.sides)
        self.rows = List[Int32](fill=-1, length=4 * len(nfa.states))
        self.mark = List[Int](fill=0, length=len(nfa.states))

    def _add_row(mut self, state: Int, left: Int) -> Int:
        var at = len(self.cells)
        self.cells.resize(at + self.ncls + 4, -1)
        self.rows.unsafe_get(4 * state + left) = Int32(at)
        return at

    @no_inline
    def _find_ways(
        mut self, nfa: NFA, state: Int, left: Int, b: Int, right: Int
    ) -> Int:
        """What a cell says: from `state`, on the byte `b`, or to MATCH in
        front of a byte of the kind `right` if `b` is -1."""
        var at = len(self.ways)
        self.ways.append(0)
        var count = 0
        self.stamp += 1
        var saves = List[Int32]()
        # Pairs: a state, and how many of `saves` are on the path to it.
        var stack = List[Int]()
        stack.append(state)
        stack.append(0)
        while len(stack) > 0:
            var depth = stack.pop()
            var s = stack.pop()
            if s < 0 or self.mark.unsafe_get(s) == self.stamp:
                continue
            self.mark.unsafe_get(s) = self.stamp
            saves.shrink(depth)
            ref st = nfa.states.unsafe_get(s)
            match st.kind:
                case .split:
                    stack.append(st.out2)
                    stack.append(depth)
                    stack.append(st.out1)
                    stack.append(depth)
                case .save:
                    saves.append(Int32(st.save_slot))
                    stack.append(st.out1)
                    stack.append(depth + 1)
                case .anchor:
                    if _holds(st.anchor_type, left, right):
                        stack.append(st.out1)
                        stack.append(depth)
                case _:
                    var to = -1
                    if st.kind == NFAStateKind.match:
                        if b >= 0:
                            continue
                    else:
                        if b < 0 or not _consumes(nfa, s, UInt8(b)):
                            continue
                        # A target twice, from two states, is one way.
                        to = st.out1
                        var seen = False
                        var w = at + 1
                        for _ in range(count):
                            if Int(self.ways.unsafe_get(w)) == to:
                                seen = True
                                break
                            w += 2 + Int(self.ways.unsafe_get(w + 1))
                        if seen:
                            continue
                    count += 1
                    self.ways.append(Int32(to))
                    self.ways.append(Int32(depth))
                    for i in range(depth):
                        self.ways.append(saves.unsafe_get(i))
        self.ways.unsafe_get(at) = Int32(count)
        return at

    @staticmethod
    def _may_end(rev: _Cache, id: Int, state: Int) -> Bool:
        """Does the match still reach its end from the NFA state? `id` is
        the reverse state (`rev_trace`) at this position."""
        var lo = rev.off.unsafe_get(id)
        var hi = lo + rev.cnt.unsafe_get(id)
        if hi > lo and rev.pool.unsafe_get(hi - 1) < 0:
            # Open anchors: nobody knows.
            return True
        while lo < hi:
            var mid = (lo + hi) >> 1
            var m = Int(rev.pool.unsafe_get(mid))
            if m == state:
                return True
            if m < state:
                lo = mid + 1
            else:
                hi = mid
        return False

    def fill[
        traced: Bool
    ](
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        start: Int,
        end: Int,
        slots_addr: Int,
        num_slots: Int,
        rev: _Cache,
    ) -> Bool:
        """The slots at `slots_addr` (all -1) of the leftmost-first match
        over exactly `[start, end)`. False when it was not found: they are -1
        again.

        Without a trace the walk takes the first way everywhere, and gives
        up where there is none on. With one it takes the first way that the
        reverse states in `trace` say leads to the end. An open anchor there
        leaves the matter to trying: that is what the steps are for."""
        var slots = Pointer[Int, MutAnyOrigin](unsafe_from_address=slots_addr)
        var steps = LSL_STEPS_MIN + LSL_STEPS * (end - start)
        # What there is to come back to, four cells each: where the next way
        # stands, how many are left, the position, and the height of `undo`.
        self.open.clear()
        self.undo.clear()
        var state = nfa.start
        var pos = start
        # The kinds of the bytes around `pos` matter beside an anchor only.
        var left = _CTX_EDGE
        if self.sides and start > 0:
            left = _ctx_of(Int(input.unsafe_get(start - 1)))
        while True:
            var row = Int(self.rows.unsafe_get(4 * state + left))
            if row < 0:
                row = self._add_row(state, left)
            var right = _CTX_EDGE
            var col: Int
            if pos < end:
                col = Int(self.cls.unsafe_get(Int(input.unsafe_get(pos))))
            else:
                if self.sides and pos < len(input):
                    right = _ctx_of(Int(input.unsafe_get(pos)))
                col = self.ncls + right
            var way = Int(self.cells.unsafe_get(row + col))
            if way < 0:
                var b = -1
                if pos < end:
                    b = Int(input.unsafe_get(pos))
                    if self.sides:
                        right = _ctx_of(b)
                way = self._find_ways(nfa, state, left, b, right)
                self.cells.unsafe_get(row + col) = Int32(way)
            var ways = Int(self.ways.unsafe_get(way))
            way += 1
            steps -= 1
            comptime if traced:
                if ways > 1 and pos < end:
                    # The cell and the reverse state decide it: looked up
                    # before the lists are.
                    var id = Int(self.trace.unsafe_get(pos + 1 - start))
                    var first = way
                    var slot = 3 * (
                        ((way * 0x9E3779B1) ^ (id * 0x85EBCA77)) >> 7
                        & (LSL_PICKS - 1)
                    )
                    if (
                        Int(self.picks.unsafe_get(slot)) == way
                        and Int(self.picks.unsafe_get(slot + 1)) == id
                    ):
                        var pick = Int(self.picks.unsafe_get(slot + 2))
                        way = pick >> 32
                        ways = pick & 0xFFFFFFFF
                    else:
                        while ways > 0 and not Self._may_end(
                            rev, id, Int(self.ways.unsafe_get(way))
                        ):
                            way += 2 + Int(self.ways.unsafe_get(way + 1))
                            ways -= 1
                        self.picks.unsafe_get(slot) = first
                        self.picks.unsafe_get(slot + 1) = id
                        self.picks.unsafe_get(slot + 2) = (way << 32) | ways
                    if way != first:
                        self.asks = True
            else:
                if ways > 1:
                    self.forked = True
            if ways == 0 or steps < 0:
                if len(self.open) == 0 or steps < 0:
                    for i in range(num_slots):
                        slots[unsafe_offset=i] = -1
                    return False
                var height = self.open.pop()
                pos = self.open.pop()
                ways = self.open.pop()
                way = self.open.pop()
                while len(self.undo) > height:
                    var old = self.undo.pop()
                    slots[unsafe_offset=self.undo.pop()] = old
            var saves = Int(self.ways.unsafe_get(way + 1))
            comptime if traced:
                if ways > 1 and self.sides:
                    self.open.append(way + 2 + saves)
                    self.open.append(ways - 1)
                    self.open.append(pos)
                    self.open.append(len(self.undo))
            for i in range(saves):
                var slot = Int(self.ways.unsafe_get(way + 2 + i))
                if len(self.open) > 0:
                    self.undo.append(slot)
                    self.undo.append(slots[unsafe_offset=slot])
                slots[unsafe_offset=slot] = pos
            state = Int(self.ways.unsafe_get(way))
            if state < 0:
                return True
            if self.sides:
                left = _ctx_of(Int(input.unsafe_get(pos)))
            pos += 1

    def _trim(mut self):
        """Empty tables that have grown too big."""
        if len(self.cells) + len(self.ways) > LSL_CELLS:
            self.cells.clear()
            self.ways.clear()
            self.picks.clear()
            for i in range(len(self.rows)):
                self.rows.unsafe_get(i) = -1

    def whole(
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        start: Int,
        slots_addr: Int,
        num_slots: Int,
        rev: _Cache,
    ) -> Int:
        """Does a match span exactly `[start, len(input))`? 1 with its slots,
        0 for no, and -1 if the first way at every byte does not tell. `rev`
        is not looked at."""
        self._trim()
        self.forked = False
        if self.fill[False](
            nfa, input, start, len(input), slots_addr, num_slots, rev
        ):
            return 1
        return -1 if self.forked else 0

    def write[
        T: Backwards
    ](
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        start: Int,
        end: Int,
        slots_addr: Int,
        num_slots: Int,
        mut lf: T,
    ) -> Bool:
        """`fill`, with a trace once it needs one. False: the Pike VM has to
        do it."""
        self._trim()
        if not self.asks and self.fill[False](
            nfa, input, start, end, slots_addr, num_slots, lf.back()
        ):
            return True
        self.asks = False
        try:
            if not lf.rev_trace(nfa, input, end, start, self.trace):
                return False
        except EngineGaveUp:
            return False
        if len(self.picks) == 0 or self.clears != lf.back().clears:
            self.clears = lf.back().clears
            self.picks = List[Int](fill=-1, length=3 * LSL_PICKS)
        return self.fill[True](
            nfa, input, start, end, slots_addr, num_slots, lf.back()
        )
