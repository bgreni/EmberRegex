"""`count()` over text where matches lie close together: one automaton that
never stops at a match.

The search lanes come back at every match, for its start and its end, and each
return is a branch that dense text mispredicts. Nobody reads those positions
when matches are only counted. In a leftmost-first DFA a match is over at the
byte on which its match state dies, and what begins there begins in the start
state: so that transition is replaced by the start state's own on the same
byte, and marked. The automaton that results has no dead state and no
decision, and the matches are the marked transitions that were taken. Every
marked target is a state of its own with an id >= `mark`; the ids are walked as
Sheng does (sheng.mojo), one byte shuffle a step, and the tally is beside that
chain, not in it.

`Regex._count_in` goes over to it once matches have come close enough, and it
hands back where they have become rare (`near`). The tables are data and
there is one walker for all patterns.
"""

from .raw import Raw, min, range
from .simd_kernels import NIBBLE_TABLE_SIZE
from .static_bytes import filled_string
from .static_dfa import EagerDFA

# States of the counting automaton: one shuffle register.
comptime COUNT_LANES = NIBBLE_TABLE_SIZE
# So many matches are looked at together, and the walk takes over where they
# take up no more than so many bytes each: what the lanes spend on a match, in
# steps of the walk. It is less where a scan for one byte names the next start
# (`Mr\.? [A-Z]`), more behind a class (`[0-9]+-[A-Z]{2}`).
comptime COUNT_ASK = 32
comptime COUNT_NEAR_BYTE = 16
comptime COUNT_NEAR = 36
# The walk ends where the matches have been half as far apart again: each one
# earns so many bytes, up to COUNT_STRETCH ahead. It begins with COUNT_FIRST, so
# that 32 matches in a row and nothing behind them do not cost a long one.
comptime COUNT_STRETCH = 1920
comptime COUNT_FIRST = 480


struct CountPlan(Copyable, Movable):
    """Comptime: the automaton (see the module's docstring). `masks` holds one
    shuffle mask per input byte, `COUNT_LANES` bytes each."""

    var valid: Bool
    var num_states: Int
    var start: Int
    """The state in front of the text; unmarked."""
    var mark: Int
    """Ids from here on: a match ended in front of the byte just read."""
    var open: Int
    """A bit per state: a match ends here if the text does."""
    var masks: String

    def __init__(out self):
        self.valid = False
        self.num_states = 0
        self.start = 0
        self.mark = 0
        self.open = 0
        self.masks = String()


def build_count_plan(d: EagerDFA, enabled: Bool) -> CountPlan:
    """Comptime: the counting automaton of the leftmost-first DFA `d`; not
    valid for one with anchors, one that takes nothing, one with a match that
    may still grow where it has just stopped being one (`\\d+(?:\\.\\d+)?`
    behind the dot), or one of too many states."""
    var out = CountPlan()
    if (
        not enabled
        or not d.valid
        or d.num_cond_states > 0
        or d.any_eol_nl
        or d.any_eol_end
        or d.any_wb
        or d.start_at_0 != d.start_other
        or d.start_after_nl != d.start_other
        or d.start_other_word != d.start_other
        or d.start_other < d.num_match_states
        or d.num_states > COUNT_LANES
    ):
        return out^
    var table = Raw(d.table.unsafe_ptr())
    # State `s` of `d`, and whether a match ended on the way, as `2 * s + m`.
    var ids = SIMD[DType.int, 2 * COUNT_LANES](-1)
    var order = SIMD[DType.int, COUNT_LANES](0)
    var cells = List[UInt8](unsafe_uninit_length=COUNT_LANES * 256)
    var cp = cells.unsafe_ptr()
    var n = 1
    ids[2 * d.start_other] = 0
    order[0] = 2 * d.start_other
    var i = 0
    while i < n:
        var s = Int(order[i]) >> 1
        for b in range(256):
            var t = table[unsafe_offset=s * 256 + b]
            var m = 0
            if s < d.num_match_states:
                if t < 0:
                    t = table[unsafe_offset=d.start_other * 256 + b]
                    m = 1
                elif t >= d.num_match_states:
                    return out^
            if t < 0:
                return out^
            var key = 2 * t + m
            if ids[key] < 0:
                if n == COUNT_LANES:
                    return out^
                ids[key] = n
                order[n] = key
                n += 1
            cp[unsafe_offset=i * 256 + b] = UInt8(ids[key])
        i += 1
    # The marked ones last.
    var place = SIMD[DType.int, COUNT_LANES](0)
    var c = 0
    for m in range(2):
        if m == 1:
            out.mark = c
        for k in range(n):
            if Int(order[k]) & 1 == m:
                place[k] = c
                if Int(order[k]) >> 1 < d.num_match_states:
                    out.open |= 1 << c
                c += 1
    out.masks = filled_string(256 * COUNT_LANES, 0)
    var mp = out.masks.unsafe_ptr_mut()
    for k in range(n):
        var at = Int(place[k])
        for b in range(256):
            mp[unsafe_offset=b * COUNT_LANES + at] = UInt8(
                place[Int(cp[unsafe_offset=k * 256 + b])]
            )
    out.num_states = n
    out.valid = True
    return out^


@no_inline
def count_walk[
    origin: Origin, mo: Origin, //
](
    input: Span[Byte, origin],
    pos: Int,
    masks: Pointer[UInt8, mo],
    start: Int,
    mark: Int,
    open: Int,
    near: Int,
) -> Tuple[Int, Int]:
    """The matches from `pos` on, and where the walk ended: at the end of the
    input, or behind a stretch with few of them, where nothing that began
    before is open."""
    comptime V = SIMD[DType.uint8, COUNT_LANES]
    # A tally in bytes is emptied before a lane can overflow.
    comptime ROUND = 240
    var ptr = Pointer(input.unsafe_ptr())
    var n = len(input)
    var cur = V(UInt8(start))
    var marks = V(UInt8(mark))
    var total = 0
    var i = pos

    @always_inline
    def step(at: Int, cur: V) {imm ptr, imm masks} -> V:
        return (
            masks.unsafe_offset(Int(ptr[unsafe_offset=at]) * COUNT_LANES)
            .unsafe_load[width=COUNT_LANES]()
            ._dynamic_shuffle(cur)
        )

    # The last place seen where nothing was open, and the matches before it.
    var back = pos
    var before = 0
    var credit = COUNT_FIRST
    while n - i >= ROUND and credit >= 0:
        var tally = V(0)
        for _ in range(ROUND // 16):
            comptime for k in range(16):
                cur = step(i + k, cur)
                tally += cur.ge(marks).cast[DType.uint8]()
            i += 16
        var found = Int(tally[0])
        total += found
        credit += found * (near + near // 2)
        credit = min(credit, COUNT_STRETCH) - ROUND
        if Int(cur[0]) == start:
            back = i
            before = total
    # The rest, or back to where nothing was open, or on to there: a run of
    # word bytes may go on for long, and the lanes scan it.
    var last = credit >= 0
    if not last and i - back <= 2 * COUNT_STRETCH:
        return (before, back)
    while i < n:
        if not last and Int(cur[0]) == start:
            return (total, i)
        cur = step(i, cur)
        total += Int(Int(cur[0]) >= mark)
        i += 1
    return (total + ((open >> Int(cur[0])) & 1), n)
