"""The slots of a match whose span is known, for a pattern on the lazy lane.

`LazySlots` keeps, for an NFA state and the byte in front, the ways on, in
priority order: the SAVEs on the path and the state behind the byte. Where
there is one the walk just goes on; a wide alternation is one table read, and
not a visit to each arm.
"""

from .raw import range
from .fallback import EngineGaveUp
from .lazy_lf import (
    LazyLF,
    _Cache,
    _CTX_EDGE,
    _consumes,
    _ctx_of,
    _holds,
    byte_classes,
    left_ctx,
)
from .nfa import NFA, NFAStateKind

comptime LSL_STEPS = 64
"""What `LazySlots.fill` may try per byte of the span, on top of
LSL_STEPS_MIN, before it leaves the span to the caller."""
comptime LSL_STEPS_MIN = 4096
comptime LSL_CELLS = 1 << 22
"""Cells of `LazySlots`' tables before they are emptied: 16 MB."""

comptime LSL_PICKS = 1024
"""Entries of `LazySlots.picks`, a power of two."""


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

    def __init__(out self, *, copy: Self):
        """A copy has found nothing yet."""
        self = Self()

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
        if self.sides:
            left = left_ctx(input, start)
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

    def write(
        mut self,
        nfa: NFA,
        input: Span[Byte, _],
        start: Int,
        end: Int,
        slots_addr: Int,
        num_slots: Int,
        mut lf: LazyLF,
    ) -> Bool:
        """`fill`, with a trace once it needs one. False: the Pike VM has to
        do it."""
        self._trim()
        if not self.asks and self.fill[False](
            nfa, input, start, end, slots_addr, num_slots, lf.rev
        ):
            return True
        self.asks = False
        try:
            if not lf.rev_trace(nfa, input, end, start, self.trace):
                return False
        except EngineGaveUp:
            return False
        if len(self.picks) == 0 or self.clears != lf.rev.clears:
            self.clears = lf.rev.clears
            self.picks = List[Int](fill=-1, length=3 * LSL_PICKS)
        return self.fill[True](
            nfa, input, start, end, slots_addr, num_slots, lf.rev
        )
