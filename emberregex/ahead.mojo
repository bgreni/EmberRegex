"""The list verbs where a walk reads far beyond its match.

`.*;|\\w+` finds the words of a line without a semicolon, but the walk that finds
the first one has read the line to its end: the statement was still open. The
next word's walk reads the same bytes again, and so does every one behind that,
so listing the matches is quadratic in the length of the line.

But what such a walk finds out is a fact about places: from this state at this
position no match end is to come. So a walk writes down every (state, position)
it has been through, one bit each, and a later one stops where it comes to a
pair that is marked. No pair is walked from twice.

This is one walker for all patterns, and it costs a match some 15 ns that the
lane does not need. So the verbs' loop lets it find a match now and then, which
costs a counter, and it stays only where those walks read far behind their
matches.
"""

from std.bit import count_trailing_zeros
from std.math import max, min
from std.sys import size_of
from std.sys.intrinsics import unlikely

from .constants import CHAR_NEWLINE, is_word_byte
from .raw import Raw
from .static_dfa import (
    EDFA_EOL_AT_END,
    EDFA_EOL_AT_NEWLINE,
    EDFA_MATCH_IF_NONWORD,
    EDFA_MATCH_IF_WORD,
    EagerDFA,
)

# The walk that is asked now and then stays when those that it made have read
# AHEAD_FAR bytes behind their matches together, less AHEAD_NEAR for each.
# It is asked first after AHEAD_FIRST matches, and then less and less often.
comptime AHEAD_FIRST = 32
comptime AHEAD_SELDOM = 512
comptime AHEAD_NEAR = 192
comptime AHEAD_FAR = 1024
# Until then it steps a table through what the lane may cross with one scan for a
# byte (`ERROR.*took \\d+` in a log), so it goes no further for a match than this
# many bytes for each that it has waited: 2 or 3 ns a match. Behind a distance
# that is too long for it the next one may be twice as long.
comptime AHEAD_REACH = 2
# `Ahead.walk`: no match so near.
comptime AHEAD_LATER = -2
# count() has the matches of this walk in bulk, for half the lane's price where
# they lie side by side (`.*[^A-Z]|[A-Z]` over a hundred capitals): it is asked
# after the 8th match, and one walk that read AHEAD_COUNT_NEAR bytes is enough.
comptime AHEAD_COUNT_FIRST = 8
comptime AHEAD_COUNT_NEAR = 48
# What a match earns and costs, in bytes: it spends some 20 ns on one, and the
# lane reads that many times as fast as a table is walked. (AHEAD_SCAN is a
# shift.)
comptime AHEAD_MATCH = 8
comptime AHEAD_SCAN = 4
comptime AHEAD_CREDIT = 256
# So many bytes are marked at least, at most what takes as many bytes of memory
# as the text has: with 128 states a text needs no more than 16 long walks for
# each then, with 8 it needs one.
comptime AHEAD_ROOM = 4096
# What makes a state one where a match ends in front of some bytes only.
comptime AHEAD_IF = Int(
    EDFA_EOL_AT_END
    | EDFA_EOL_AT_NEWLINE
    | EDFA_MATCH_IF_WORD
    | EDFA_MATCH_IF_NONWORD
)


def ahead_cell(num_states: Int) -> DType:
    """Comptime: the element that holds a bit per state."""
    if num_states <= 8:
        return DType.uint8
    if num_states <= 32:
        return DType.uint32
    return DType.uint128


def looks_ahead(d: EagerDFA) -> Bool:
    """Comptime: can a walk go any distance beyond the end of its match?"""
    if not d.valid or d.num_states > 128:
        return False
    # The states behind one in which a match has ended that are none
    # themselves. A state that is one only in front of some bytes ends it with
    # these: no letter is behind a match of `\\bERROR\\b`.
    var n = d.num_states
    var table = Raw(d.table.unsafe_ptr())
    var here = UInt128(0)
    var next_l = List[UInt128](unsafe_uninit_length=n)
    var next = Raw(next_l.unsafe_ptr())
    var todo = List[Int](unsafe_uninit_length=2 * n)
    var tp = Raw(todo.unsafe_ptr())
    var top = 0
    for s in range(n):
        if s < d.num_match_states or Int(d.flags.unsafe_get(s)) & AHEAD_IF != 0:
            tp[unsafe_offset=top] = s
            top += 1
    while top > 0:
        top -= 1
        var s = tp[unsafe_offset=top]
        var inside = here >> UInt128(s) & 1 != 0
        var fl = AHEAD_IF
        if s >= d.num_match_states and not inside:
            fl = Int(d.flags.unsafe_get(s))
        var to = UInt128(0)
        var before = -1
        for b in range(256):
            var t = table[unsafe_offset=s * 256 + b]
            if t != before and t >= d.num_match_states:
                # (Where this byte ends none, the next one may.)
                var need = Int(EDFA_MATCH_IF_NONWORD)
                if is_word_byte(UInt8(b)):
                    need = Int(EDFA_MATCH_IF_WORD)
                elif Byte(b) == CHAR_NEWLINE:
                    need |= Int(EDFA_EOL_AT_NEWLINE)
                if fl & need == 0:
                    continue
                to |= UInt128(1) << UInt128(t)
            before = t
        next[unsafe_offset=s] = to
        to &= ~here
        here |= to
        while to != 0:
            var t = Int(count_trailing_zeros(to))
            to &= to - 1
            tp[unsafe_offset=top] = t
            top += 1
    # ...and whether some of them go round in a circle: what leads nowhere is
    # taken out, until nothing is left or no more goes.
    while here != 0:
        var left = here
        for t in range(d.num_match_states, n):
            var bit = UInt128(1) << UInt128(t)
            if left & bit != 0 and next[unsafe_offset=t] & left == 0:
                left &= ~bit
        if left == here:
            return True
        here = left
    return False


struct AheadTable(TrivialRegisterPassable):
    """What the walker has to know of a leftmost-first table."""

    var starts: SIMD[DType.uint8, 4]
    """Where a walk begins: at 0, behind a newline, behind another byte that
    is none of a word, behind one that is."""
    var matches: Int
    """Below it a state is one where a match ends."""
    var flagged: Bool
    """Some state is one only in front of some bytes, or of the end."""

    def __init__(out self, d: EagerDFA):
        self.starts = SIMD[DType.uint8, 4](
            UInt8(d.start_at_0),
            UInt8(d.start_after_nl),
            UInt8(d.start_other),
            UInt8(d.start_other_word),
        )
        self.matches = d.num_match_states
        self.flagged = d.any_eol_nl or d.any_eol_end or d.any_wb


struct Ahead[cell: DType](Movable):
    """One list verb's walk over one input."""

    var wait: Int
    """So many matches the lane finds before this one is asked."""
    var every: Int
    """And so many the next time."""
    var read: Int
    """What the walks have read behind their matches, until they stay."""
    var credit: Int
    var stop: Int
    """The furthest place that a walk has come to."""
    var seen: List[Scalar[Self.cell]]
    """The states behind each byte from `base` to `room` from which no match
    ends any more. Empty while the lane finds the matches."""
    var base: Int
    var room: Int

    @always_inline
    def __init__(out self, first: Int):
        self.wait = first
        self.every = first
        self.read = 0
        self.credit = 0
        self.stop = 0
        self.seen = List[Scalar[Self.cell]]()
        self.base = 0
        self.room = 0

    @always_inline
    def asked(mut self) -> Bool:
        """Is the next match for this walk to find?"""
        self.wait -= 1
        return unlikely(self.wait < 0)

    def _mark(mut self, pos: Int, n: Int, far: Int, least: Int = 0):
        """Room for the marks from `pos` on, for walks that read `far`, if that
        is `least` or more."""
        var rest = n - pos
        var room = min(
            rest, max(AHEAD_ROOM, min(2 * far, rest // size_of[Self.cell]()))
        )
        if room < least:
            return
        self.base = pos
        self.room = pos + room
        self.seen = List[Scalar[Self.cell]](fill=0, length=room)

    @no_inline
    def walk[
        all: Bool
    ](
        mut self,
        input: Span[Byte, _],
        start_at: Int,
        table: Pointer[UInt8, _],
        flags: Pointer[UInt8, _],
        d: AheadTable,
    ) -> Tuple[Int, Int]:
        """The next match at or after `start_at`: (1, its end), or (0, -1)
        where there is none. With `all` the matches from there on, for a
        pattern without an empty one: how many, and where the last one ended,
        or -1 where none is behind them; it gives up where the lane is faster.
        AHEAD_LATER for an end: the lane is to look for this match.
        `table` has a byte per state and input byte, 128 or more for none."""
        comptime NEAR = AHEAD_COUNT_NEAR if all else AHEAD_NEAR
        comptime FAR = 1 if all else AHEAD_FAR
        var n = len(input)
        var ip = input.unsafe_ptr()
        var count = 0
        var pos = start_at
        while pos <= n:
            # (Close to the end of the marks the next ones: a walk that comes
            # to a marked pair only behind them reads on.)
            if (
                self.room != 0
                and self.room < n
                and pos + (AHEAD_ROOM >> 4) > self.room
            ):
                self._mark(pos, n, self.room - self.base)
            var at = 0
            if pos > 0:
                var b = ip[unsafe_offset=pos - 1]
                at = 1 if b == CHAR_NEWLINE else 2 + Int(is_word_byte(b))
            var cur = Int(d.starts[at])
            var end = pos if cur < d.matches else -1
            var p = pos
            # (Locals: a store through `seen` may be one to `self`.)
            var room = self.room
            var seen = self.seen.unsafe_ptr().unsafe_offset(-self.base)
            var known = False
            var reach = -1
            if room == 0:
                reach = pos + AHEAD_REACH * self.every
            while p < n:
                if p == reach and end < 0:
                    self.every *= 2
                    self.wait = self.every
                    return (0, AHEAD_LATER)
                var b = ip[unsafe_offset=p]
                if d.flagged:
                    var f = flags[unsafe_offset=cur]
                    if f & EDFA_EOL_AT_NEWLINE != 0 and b == CHAR_NEWLINE:
                        end = p
                    if f & (EDFA_MATCH_IF_WORD | EDFA_MATCH_IF_NONWORD) != 0:
                        if (f & EDFA_MATCH_IF_WORD != 0) == is_word_byte(b):
                            end = p
                var t = Int(table[unsafe_offset=cur * 256 + Int(b)])
                if t >= 128:
                    break
                cur = t
                if p < room:
                    var bit = Scalar[Self.cell](1) << Scalar[Self.cell](cur)
                    var marks = seen[unsafe_offset=p]
                    if marks & bit != 0:
                        known = True
                        break
                    seen[unsafe_offset=p] = marks | bit
                p += 1
                if cur < d.matches:
                    end = p
            if p == n and d.flagged:
                if flags[unsafe_offset=cur] & EDFA_EOL_AT_END != 0:
                    end = n
            if end < 0:
                return (count, -1)
            count += 1
            # (The walk that made the mark went on, to the furthest place yet
            # for all that is known.)
            self.stop = max(self.stop, p)
            var far = (self.stop if known else p) - end
            if self.room == 0:
                self.read = max(self.read + far - NEAR, 0)
                if self.read < FAR:
                    # (No fixed number: the far walks may be every other one.)
                    self.wait = pos & 3
                    if self.read == 0:
                        self.every = min(2 * self.every, AHEAD_SELDOM)
                        self.wait = self.every + (pos & 15)
                    return (count, end)
                self.credit = AHEAD_CREDIT
                self._mark(end, n, far)
            else:
                self.credit = min(
                    self.credit
                    + AHEAD_MATCH
                    + (far >> AHEAD_SCAN)
                    - 3 * (end - pos),
                    2 * n,
                )
                if self.credit < 0:
                    self.wait = self.every
                    self.read = 0
                    self.room = 0
                    self.seen = List[Scalar[Self.cell]]()
                    return (count, end)
                if p > self.room:
                    # Further than there is room for: is there more by now?
                    self._mark(end, n, p - end, 2 * (self.room - self.base))
            comptime if not all:
                return (count, end)
            pos = end
        return (count, -1)
