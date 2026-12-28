"""`count()` where a walk reads far beyond its match.

`.*;|\\w+` finds the words of a line without a semicolon, but the walk that finds
the first one has read the line to its end: the statement was still open. The
next word's walk reads the same bytes again, and so does every one behind that,
so counting the matches is quadratic in the length of the line.

But the walks agree: a DFA that is in the same state at the same place goes on
in the same way. So a walk writes its states down (the trace), and the next one
stops at the first place where it is in the state that is written there: what
the last walk found behind it, which is no match, is what this one would find.
Bytes are walked again only as long as the two differ.

The automaton of counting.mojo has no answer to such a pattern: whether a match
was one is only known when the walk has gone on. Like that automaton this is one
walker for all patterns, takes over from the lane where matches lie close
together, and gives back what is not for it.
"""

from std.math import max, min

from .raw import Raw
from .static_dfa import EagerDFA

# How many bytes behind their matches all walks may read together, less those
# that they earn, when `count()` comes here for the first time.
comptime AHEAD_ALLOW = 1024
# What a match earns and costs, in bytes read by the lane: it spends some 20 ns
# on one with something behind it, and reads that many times as fast as a table
# is walked. Where there is nothing behind it a match of one or two bytes is still
# found faster here, a longer one is not. (AHEAD_SCAN is a shift.)
comptime AHEAD_MATCH = 8
comptime AHEAD_SCAN = 4
comptime AHEAD_FAR = 8
comptime AHEAD_CREDIT = 96
# A trace has room for the 16th part of the text, at least for so many bytes: a
# text needs no more than 16 long walks then.
comptime AHEAD_ROOM = 8192
# Walks that agree with none before them would read the text again and again. So
# many walks have to agree for each that does not, and three in a row are enough.
comptime AHEAD_AGREE = 16


def looks_ahead(d: EagerDFA) -> Bool:
    """Comptime: can a walk go any distance beyond the end of its match, on a
    table without anchors whose matches are never empty?"""
    if (
        not d.valid
        or d.num_states > 64
        or d.num_cond_states > 0
        or d.any_eol_nl
        or d.any_eol_end
        or d.any_wb
        or d.start_at_0 != d.start_other
        or d.start_after_nl != d.start_other
        or d.start_other_word != d.start_other
        or d.start_other < d.num_match_states
    ):
        return False
    # The states behind a match state that are none themselves...
    var table = Raw(d.table.unsafe_ptr())
    var here = UInt64(0)
    var next = SIMD[DType.uint64, 64](0)
    var todo = List[Int](unsafe_uninit_length=64 + d.num_match_states)
    var tp = Raw(todo.unsafe_ptr())
    var top = 0
    for s in range(d.num_match_states):
        tp[unsafe_offset=top] = s
        top += 1
    while top > 0:
        top -= 1
        var s = tp[unsafe_offset=top]
        var to = UInt64(0)
        var before = -1
        for b in range(256):
            var t = table[unsafe_offset=s * 256 + b]
            if t != before and t >= d.num_match_states:
                to |= UInt64(1) << UInt64(t)
            before = t
        next[s] = to
        for t in range(d.num_match_states, d.num_states):
            var bit = UInt64(1) << UInt64(t)
            if to & bit != 0 and here & bit == 0:
                here |= bit
                tp[unsafe_offset=top] = t
                top += 1
    # ...and whether some of them go round in a circle: what leads nowhere is
    # taken out, until nothing is left or no more goes.
    while here != 0:
        var left = here
        for t in range(d.num_match_states, d.num_states):
            var bit = UInt64(1) << UInt64(t)
            if left & bit != 0 and next[t] & left == 0:
                left &= ~bit
        if left == here:
            return True
        here = left
    return False


@no_inline
def ahead_count(
    input: Span[Byte, _],
    start_at: Int,
    table: Pointer[UInt8, _],
    start: Int,
    matches: Int,
    allow: Int,
) -> Tuple[Int, Int]:
    """The matches from `start_at` on, and where the last one ended, or the end
    of the input where none is behind them. It gives up where the lane is
    faster, or where it has to read more than `allow` bytes behind the matches.
    `table` has a byte per state and input byte, 128 or more for none; `start`
    is where a walk begins, and below `matches` a match ends."""
    var n = len(input)
    var ip = input.unsafe_ptr()
    # The state behind each byte from `base` to `upto`: of the last walk, and
    # further on of those before that it agreed with. None from `pos` on is one
    # where a match ends.
    var trace = List[UInt8]()
    var tp = trace.unsafe_ptr()
    var base = 0
    var room = 0
    var upto = 0
    # Where the walk of the trace came to its end.
    var stop = 0
    var count = 0
    var credit = AHEAD_CREDIT
    var left = allow
    var alone = 0
    var pos = start_at
    while pos < n:
        # (Close to the end of the trace the next one: a walk that agrees with
        # the last one only behind it reads the text to the end.)
        if pos + (AHEAD_ROOM >> 4) > room and room < n:
            base = pos
            upto = pos
            room = pos + min(n - pos, max(AHEAD_ROOM, (n - pos) >> 4))
            trace.resize(unsafe_uninit_length=room - pos)
            tp = trace.unsafe_ptr()
        var cur = start
        var end = -1
        var p = pos
        var agreed = False
        var limit = min(n, pos + left)
        while True:
            if p == limit:
                if p < n:
                    return (count, pos)
                break
            var t = Int(
                table[unsafe_offset=cur * 256 + Int(ip[unsafe_offset=p])]
            )
            if t >= 128:
                break
            cur = t
            if p < room:
                var cell = tp.unsafe_offset(p - base)
                if p < upto and Int(cell[]) == cur:
                    agreed = True
                    break
                cell[] = UInt8(cur)
            p += 1
            if cur < matches:
                end = p
                limit = min(n, p + left)
        if agreed:
            alone = max(alone - 1, 0)
        else:
            if upto - pos > AHEAD_ROOM >> 5:
                alone += AHEAD_AGREE
            stop = p
            upto = min(p, room)
        if end < 0:
            return (count, n)
        count += 1
        var far = stop - end
        var earned = AHEAD_MATCH
        if far >= AHEAD_FAR:
            earned += AHEAD_MATCH + (far >> AHEAD_SCAN)
        left = min(allow, left - (p - end) + earned)
        credit += earned - 3 * (end - pos)
        credit = min(credit, 2 * AHEAD_CREDIT)
        pos = end
        if credit < 0 or alone > 2 * AHEAD_AGREE:
            return (count, pos)
    return (count, n)
