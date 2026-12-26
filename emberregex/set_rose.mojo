"""Rose lane: sets whose patterns contain literals.

A set of a hundred signatures is a hundred automata, but a match of nearly
every one of them has to contain one of a few literals: `AKIA` or `ASIA`,
`password`, `level=`. This lane looks for all of those at once with the
literal index (set_index.mojo) and runs a pattern's automaton only around
the places where one of its literals is. Hyperscan's Rose does the same;
here both halves are tables, built once per set and read by a few walkers
that do not depend on the patterns, so a set costs little more to compile
than its union NFA.

**Factors** (`_PatternScan`). A *cut* is an NFA state that every match goes
through. From each cut, the literals that can follow it are spelled out
(`_spell`): alternations, optional parts and small classes give several.
Every match then contains one of them, at a distance from its start that the
part of the pattern before the cut decides: between `min_pre` and `max_pre`
bytes, or, behind a loop, any distance over bytes that loop can consume
(`back`). The cut whose literals are the least likely in text wins. A
pattern that IS a handful of literals needs nothing else: finding them is
matching it.

**Confirm** (`_emit_tables`, `_run`). A literal found says where a match can
start. The pattern's position automaton (Glushkov's: one state per consumed
byte, sets of them as bits) runs from there, with a thread for every
possible start, until no thread is left. What an anchor or `\\b` needs is
the kind of the byte on either side, so the automaton has one set of
transitions per answer to its anchors (`variants`), and both sides are
known when it steps.

**Margin** (`_margin_bytes`). Before that, one vector compare of the eight
bytes on either side of the literal with the classes the pattern wants there:
a literal that is common in the text (`x[a-z]needle` in a text of `needle`)
costs a few nanoseconds a time, not an automaton's start. For a pattern that
is all inside the margin (`needle[0-9]`) that is the whole confirm.

The automaton is exact and runs each start at most once, so reports are
right whatever the literals say, and a pattern's confirm reads no input
byte twice: the lane is linear in the input for any set.

Patterns without a usable literal are the caller's business (`residual`).
"""

from std.bit import count_leading_zeros, count_trailing_zeros, pop_count
from std.math import max, min
from std.sys.intrinsics import unlikely

from .raw import filled
from .ast import AnchorKind
from .nfa import NFA, NFAStateKind
from .set_index import (
    BYTE_FREQ,
    HitSink,
    IndexCursor,
    IndexShape,
    IndexShapes,
    LitIndex,
    LitPool,
    build_lit_index,
    lit_index_fill,
    _cell_freq,
    _get,
    _nibble_share,
    _put,
    _put_row,
)
from .set_pike import (
    HEAD_MARGIN,
    ReportGate,
    SetMatch,
    order_reports,
    push_report,
)
from .simd_kernels import HAS_FAST_BYTE_SHUFFLE, nibble_lookup
from .simd_scan import any_nonzero_lane
from .static_bytes import filled_string

comptime ROSE_LEN = 8
"""Bytes of a literal that are looked for: what one compare checks."""
comptime ROSE_STRINGS = 24
"""Literals one pattern may contribute."""
comptime ROSE_POSITIONS = 2048
"""Consuming states a pattern may have: 32 words of thread bits."""
comptime ROSE_RATE = 0.004
"""Largest estimated share of text positions a pattern's literals may be
found at. A confirm costs tens of nanoseconds, a DFA step two."""
comptime EXACT_LEN = 64
"""Longest literal of a pattern that needs no automaton."""

comptime _CASELESS = 0x100
comptime _Bytes = SIMD[DType.uint64, 4]
"""A set of byte values."""


# --- Comptime: what follows a cut -------------------------------------------


def _state_bytes(nfa: NFA, s: Int) -> _Bytes:
    """The bytes a consuming state accepts."""
    ref st = nfa.states.unsafe_ptr()[unsafe_offset=s]
    var out = _Bytes(0)
    match st.kind:
        case .char:
            var c = Int(st.char_value)
            if c < 256:
                out[c >> 6] = UInt64(1) << UInt64(c & 63)
        case .any:
            out = ~out
            out[0] = out[0] & ~(UInt64(1) << 10)
        case .charset:
            ref cs = nfa.charsets.unsafe_ptr()[unsafe_offset=st.charset_index]
            if cs.bitmap_valid:
                var bitmap = cs.bitmap
                out = (
                    Pointer(to=bitmap)
                    .unsafe_bitcast[UInt64]()
                    .unsafe_load[width=4]()
                )
                if cs.negated:
                    out = ~out
            else:
                for b in range(256):
                    if cs.contains(UInt32(b)):
                        out[b >> 6] = out[b >> 6] | (
                            UInt64(1) << UInt64(b & 63)
                        )
        case _:
            pass
    return out


comptime _CELLS = 6
"""Literal positions a class may stand for."""


comptime _SPELL_STEPS = 600
"""States `_spell` visits before it gives up."""


def _work_size(states: Int) -> Int:
    """Entries of one of the six buffers in `_PatternScan.work`: `_around`
    comes to a state with up to four kinds of bytes, and leaves a pair for
    each of its two edges."""
    return 16 * states + 64


struct _PatternScan(Movable):
    """One pattern of a union NFA: its states, its cuts and what the
    literals behind each cut are. The lists over all states of the union
    are shared by every pattern (each state belongs to one)."""

    # Over the union's states.
    var place: List[Int]  # 1 + place on `path`, or 0
    var seen: List[Int]  # stamp of the last walk that was here
    var region: List[Int]
    var cell_n: List[Int]  # cells of a consuming state; -1 = not asked
    var cells: List[Int]  # _CELLS per state
    var pos_of: List[Int]  # position number of a consuming state
    # The edges before a cut, turned round (`_before_cut`), and which kinds of
    # bytes a walk along them, or forward, came to a state with.
    var turned: List[Int]  # per state: its first one, or -1
    var turned_next: List[Int]
    var turned_from: List[Int]
    var sides: List[Int]
    var stamp: Int
    # Stacks and lists of a walk, as buffers with a top of their own.
    var work: List[Int]
    # Of the pattern at hand.
    var path: List[Int]
    var order: List[Int]  # its states, by region
    var is_cut: List[Bool]  # over `path`
    # `_spell`'s result: strings one after the other.
    var lits: List[Int]
    var lit_off: List[Int]
    var word: List[Int]  # the one it is at
    var complete: Bool

    def __init__(out self, n: Int):
        self.place = List[Int](fill=0, length=n)
        self.seen = List[Int](fill=0, length=n)
        self.region = List[Int](unsafe_uninit_length=n)
        self.cell_n = List[Int](fill=-1, length=n)
        self.cells = List[Int](unsafe_uninit_length=n * _CELLS)
        self.pos_of = List[Int](unsafe_uninit_length=n)
        self.turned = List[Int](unsafe_uninit_length=n)
        self.turned_next = List[Int]()
        self.turned_from = List[Int]()
        self.sides = List[Int](unsafe_uninit_length=n)
        self.stamp = 0
        self.work = List[Int](unsafe_uninit_length=6 * _work_size(n))
        self.path = List[Int]()
        self.order = List[Int]()
        self.is_cut = List[Bool]()
        self.lits = List[Int](
            unsafe_uninit_length=(ROSE_STRINGS + 1) * (EXACT_LEN + 8)
        )
        self.lit_off = List[Int]()
        self.word = List[Int](fill=0, length=EXACT_LEN + 8)
        self.complete = False


def _succ(nfa: NFA, s: Int, mut second: Int) -> Int:
    """The one or two states behind `s` (-1: none)."""
    ref st = nfa.states.unsafe_ptr()[unsafe_offset=s]
    second = -1
    match st.kind:
        case .match:
            return -1
        case .split:
            second = st.out2
            return st.out1
        case _:
            return st.out1


def _find_path(nfa: NFA, start: Int, mut ps: _PatternScan) -> Bool:
    """A shortest path (in consumed bytes) from `start` to a MATCH, as
    `ps.path`; False for states this lane does not run."""
    ps.stamp += 1
    var seen = ps.seen.unsafe_ptr()
    var states = nfa.states.unsafe_ptr()
    # Two levels: states at this distance, and at the next; (state, index of
    # its parent) pairs. `parent`: such pairs too, of all levels.
    var size = _work_size(len(nfa.states))
    var parent = ps.work.unsafe_ptr()
    var level = parent.unsafe_offset(size)
    var later = level.unsafe_offset(size)
    var known = 0
    level[unsafe_offset=0] = start
    level[unsafe_offset=1] = -1
    var top = 2
    var goal = -1
    while top > 0 and goal < 0:
        var next = 0
        while top > 0:
            top -= 2
            var s = level[unsafe_offset=top]
            if s < 0:
                return False
            if seen[unsafe_offset=s] == ps.stamp:
                continue
            seen[unsafe_offset=s] = ps.stamp
            var me = known
            parent[unsafe_offset=me] = s
            parent[unsafe_offset=me + 1] = level[unsafe_offset=top + 1]
            known += 2
            ref st = states[unsafe_offset=s]
            match st.kind:
                case .match:
                    goal = me
                    break
                case .split:
                    if st.out2 >= 0:
                        level[unsafe_offset=top] = st.out2
                        level[unsafe_offset=top + 1] = me
                        top += 2
                    level[unsafe_offset=top] = st.out1
                    level[unsafe_offset=top + 1] = me
                    top += 2
                case .save | .anchor:
                    if st.kind == .anchor and st.charset_index >= 0:
                        return False
                    level[unsafe_offset=top] = st.out1
                    level[unsafe_offset=top + 1] = me
                    top += 2
                case .char | .charset | .any:
                    later[unsafe_offset=next] = st.out1
                    later[unsafe_offset=next + 1] = me
                    next += 2
                case .lookahead | .lookbehind | .backref | .atomic | .cut:
                    return False
        var was = level
        level = later
        later = was
        top = next
    if goal < 0:
        return False
    var n = 0
    var at = goal
    while at >= 0:
        n += 1
        at = parent[unsafe_offset=at + 1]
    ps.path = List[Int](unsafe_uninit_length=n)
    var pp = ps.path.unsafe_ptr()
    at = goal
    while at >= 0:
        n -= 1
        pp[unsafe_offset=n] = parent[unsafe_offset=at]
        at = parent[unsafe_offset=at + 1]
    return True


def _find_cuts(nfa: NFA, mut ps: _PatternScan) -> Bool:
    """Which states of the path no match can avoid. Everything off the path
    is walked once, from the first path state that leads there; a path state
    is a cut when nothing from before it lands behind it.

    `ps.order` gets every state, those of one region (from a cut to just
    before the next) together; `ps.region` its number, from 1. False for a
    state the lane does not run, or too many positions."""
    ps.stamp += 1
    var stamp = ps.stamp
    var seen = ps.seen.unsafe_ptr()
    var place = ps.place.unsafe_ptr()
    var region = ps.region.unsafe_ptr()
    var states = nfa.states.unsafe_ptr()
    var n = len(ps.path)
    var pp = ps.path.unsafe_ptr()
    for i in range(n):
        place[unsafe_offset=pp[unsafe_offset=i]] = i + 1
    ps.order.resize(unsafe_uninit_length=len(nfa.states))
    var op = ps.order.unsafe_ptr()
    var ordered = 0
    ps.is_cut = List[Bool](capacity=n)
    var furthest = 0
    var regions = 0
    var positions = 0
    var stack = ps.work.unsafe_ptr()
    for i in range(n):
        ps.is_cut.append(furthest <= i)
        if furthest <= i:
            regions += 1
        stack[unsafe_offset=0] = pp[unsafe_offset=i]
        var top = 1
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0:
                return False
            var at = place[unsafe_offset=s] - 1
            if at >= 0 and at != i:
                furthest = max(furthest, at)
                continue
            # Several MATCH states are one end.
            var kind = states[unsafe_offset=s].kind
            if kind == .match and at < 0:
                furthest = n - 1
            if seen[unsafe_offset=s] == stamp:
                continue
            seen[unsafe_offset=s] = stamp
            region[unsafe_offset=s] = regions
            op[unsafe_offset=ordered] = s
            ordered += 1
            match kind:
                case .match:
                    pass
                case .split:
                    if states[unsafe_offset=s].out2 >= 0:
                        stack[unsafe_offset=top] = states[unsafe_offset=s].out2
                        top += 1
                    stack[unsafe_offset=top] = states[unsafe_offset=s].out1
                    top += 1
                case .save:
                    stack[unsafe_offset=top] = states[unsafe_offset=s].out1
                    top += 1
                case .anchor:
                    if states[unsafe_offset=s].charset_index >= 0:
                        return False
                    stack[unsafe_offset=top] = states[unsafe_offset=s].out1
                    top += 1
                case .char | .charset | .any:
                    positions += 1
                    stack[unsafe_offset=top] = states[unsafe_offset=s].out1
                    top += 1
                case _:
                    return False
    ps.order.shrink(ordered)
    return positions <= ROSE_POSITIONS


def _cells_of[
    o1: MutOrigin, o2: MutOrigin, //
](nfa: NFA, s: Int, asked: Pointer[Int, o1], cells: Pointer[Int, o2]) -> Int:
    """How many literal positions (`LitPool` cells) stand for what the
    consuming state `s` accepts; 0 when more than _CELLS would have to.
    `asked` and `cells`: `_PatternScan.cell_n` and `.cells`."""
    var known = asked[unsafe_offset=s]
    if known >= 0:
        return known
    var set = _state_bytes(nfa, s)
    var count = 0
    var total = 0
    for w in range(4):
        total += Int(pop_count(set[w]))
    if total <= 2 * _CELLS:
        for w in range(4):
            var bits = set[w]
            while bits != 0:
                var b = 64 * w + Int(count_trailing_zeros(bits))
                bits &= bits - 1
                # The upper half of a pair stands for both.
                if b & 0x20 != 0 and (
                    (set[(b - 32) >> 6] >> UInt64((b - 32) & 63)) & 1 != 0
                ):
                    continue
                if count == _CELLS:
                    count = 0
                    total = -1
                    break
                var both = b & 0x20 == 0 and (
                    (set[(b + 32) >> 6] >> UInt64((b + 32) & 63)) & 1 != 0
                )
                cells[unsafe_offset=s * _CELLS + count] = (
                    b + 32 + _CASELESS
                ) if both else b
                count += 1
            if total < 0:
                break
    asked[unsafe_offset=s] = count
    return count


def _spell(nfa: NFA, start: Int, longest: Int, mut ps: _PatternScan) -> Bool:
    """Every literal of up to `longest` bytes that can come next at
    `start`: `ps.lits`. A literal stops where the pattern goes on with a
    wide class, or ends. False when there are too many, or nothing.
    `ps.complete`: each of them went to a MATCH, over no anchor."""
    var states = nfa.states.unsafe_ptr()
    assert longest <= EXACT_LEN, "no room for the literal"
    var lp = ps.lits.unsafe_ptr()
    var end = 0
    ps.lit_off.clear()
    ps.lit_off.append(0)
    ps.complete = True
    var bp = ps.word.unsafe_ptr()
    var asked = ps.cell_n.unsafe_ptr()
    var cp = ps.cells.unsafe_ptr()
    # (state, depth, cell) each.
    if len(ps.work) < 3 * _SPELL_STEPS * _CELLS:
        ps.work.resize(unsafe_uninit_length=3 * _SPELL_STEPS * _CELLS)
    var stack = ps.work.unsafe_ptr()
    stack[unsafe_offset=0] = start
    stack[unsafe_offset=1] = 0
    stack[unsafe_offset=2] = 0
    var top = 3
    var steps = 0
    while top > 0:
        top -= 3
        var s = stack[unsafe_offset=top]
        var depth = stack[unsafe_offset=top + 1]
        var cell = stack[unsafe_offset=top + 2]
        if depth > 0:
            bp[unsafe_offset=depth - 1] = cell
        while True:
            steps += 1
            if steps > _SPELL_STEPS or s < 0:
                return False
            ref st = states[unsafe_offset=s]
            var ends = False
            match st.kind:
                case .match:
                    ends = True
                case .split:
                    if st.out2 >= 0:
                        stack[unsafe_offset=top] = st.out2
                        stack[unsafe_offset=top + 1] = depth
                        stack[unsafe_offset=top + 2] = bp[
                            unsafe_offset=max(depth - 1, 0)
                        ]
                        top += 3
                    s = st.out1
                case .save:
                    s = st.out1
                case .anchor:
                    ps.complete = False
                    s = st.out1
                case .char | .charset | .any:
                    var n = 0
                    if depth < longest:
                        n = _cells_of(nfa, s, asked, cp)
                    if n == 0:
                        ends = True
                        ps.complete = False
                    else:
                        for j in range(1, n):
                            stack[unsafe_offset=top] = st.out1
                            stack[unsafe_offset=top + 1] = depth + 1
                            stack[unsafe_offset=top + 2] = cp[
                                unsafe_offset=s * _CELLS + j
                            ]
                            top += 3
                        bp[unsafe_offset=depth] = cp[unsafe_offset=s * _CELLS]
                        depth += 1
                        s = st.out1
                case _:
                    return False
            if ends:
                if depth == 0 or len(ps.lit_off) > ROSE_STRINGS:
                    return False
                # Eight at a time, over the end: the next one goes there.
                var j = 0
                while j < depth:
                    lp.unsafe_offset(end + j).unsafe_store(
                        bp.unsafe_offset(j).unsafe_load[width=8]()
                    )
                    j += 8
                end += depth
                ps.lit_off.append(end)
                break
    return True


def _drop_prefixed(mut ps: _PatternScan):
    """Leave out a literal that starts with another of the same cut: the
    shorter one is found wherever the longer one is."""
    var lp = ps.lits.unsafe_ptr()
    var op = ps.lit_off.unsafe_ptr()
    var n = len(ps.lit_off) - 1
    if n == 1:
        return
    # Bit i: literal i stays.
    var keep = 0
    var kept = 0
    for i in range(n):
        var a = op[unsafe_offset=i]
        var size = op[unsafe_offset=i + 1] - a
        var covered = False
        for j in range(n):
            var b = op[unsafe_offset=j]
            var other = op[unsafe_offset=j + 1] - b
            if j == i or other > size or (other == size and j > i):
                continue
            var same = True
            for k in range(other):
                if lp[unsafe_offset=a + k] != lp[unsafe_offset=b + k]:
                    same = False
                    break
            if same:
                covered = True
                break
        if not covered:
            keep |= 1 << i
            kept += 1
    if kept == n:
        return
    var end = 0
    var a = 0
    kept = 0
    for i in range(n):
        var b = op[unsafe_offset=i + 1]
        if (keep >> i) & 1 != 0:
            for k in range(a, b):
                lp[unsafe_offset=end] = lp[unsafe_offset=k]
                end += 1
            kept += 1
            op[unsafe_offset=kept] = end
        a = b
    ps.lit_off.shrink(kept + 1)


def _spelled_rate(ps: _PatternScan) -> Float64:
    """The estimated share of text positions with one of the literals:
    each counted by its rarest 4 bytes, which is what is looked up."""
    var freq = BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    var lp = ps.lits.unsafe_ptr()
    var total = 0.0
    for i in range(len(ps.lit_off) - 1):
        var a = ps.lit_off[i]
        var size = ps.lit_off[i + 1] - a
        var gram = min(4, size)
        var least = 1.0
        for at in range(size - gram + 1):
            var p = 1.0
            for j in range(gram):
                p *= _cell_freq(fp, lp[unsafe_offset=a + at + j])
            least = min(least, p)
        total += least
    return total


@fieldwise_init
struct _Reach(ImplicitlyCopyable, Movable):
    """How far before a cut a match can start."""

    var least: Int
    var most: Int  # -1: any distance, over `back`
    var back: _Bytes


def _reach_of(nfa: NFA, cut: Int, ps: _PatternScan) -> _Reach:
    """The distances from the pattern's start to `ps.path[cut]`, over the
    regions before it: each region's longest way, or any distance once one
    of them can loop."""
    var states = nfa.states.unsafe_ptr()
    var region = ps.region.unsafe_ptr()
    var out = _Reach(0, 0, _Bytes(0))
    for i in range(cut):
        if states[unsafe_offset=ps.path[i]].kind.is_consuming():
            out.least += 1
    var last = region[unsafe_offset=ps.path[cut]]
    # Kahn's order over the states of the regions before the cut.
    var count = 0
    var op = ps.order.unsafe_ptr()
    while (
        count < len(ps.order)
        and region[unsafe_offset=op[unsafe_offset=count]] < last
    ):
        count += 1
    var number = List[Int](unsafe_uninit_length=len(nfa.states))
    var np = number.unsafe_ptr()
    var waits = List[Int](fill=0, length=count)
    var most = List[Int](fill=0, length=count)
    var wp = waits.unsafe_ptr()
    var mp = most.unsafe_ptr()
    for k in range(count):
        np[unsafe_offset=op[unsafe_offset=k]] = k
    var second = -1
    for k in range(count):
        var s = op[unsafe_offset=k]
        var a = _succ(nfa, s, second)
        if a >= 0 and region[unsafe_offset=a] < last:
            wp[unsafe_offset=np[unsafe_offset=a]] += 1
        if second >= 0 and region[unsafe_offset=second] < last:
            wp[unsafe_offset=np[unsafe_offset=second]] += 1
        if states[unsafe_offset=s].kind.is_consuming():
            out.back |= _state_bytes(nfa, s)
    var ready = List[Int]()
    if count > 0:
        if wp[unsafe_offset=0] != 0:
            out.most = -1
            return out
        ready.append(0)
    var done = 0
    while len(ready) > 0:
        var k = ready.pop()
        done += 1
        var s = op[unsafe_offset=k]
        var d = mp[unsafe_offset=k] + Int(
            states[unsafe_offset=s].kind.is_consuming()
        )
        var a = _succ(nfa, s, second)
        for turn in range(2):
            var t = a if turn == 0 else second
            if t < 0:
                continue
            if region[unsafe_offset=t] >= last:
                out.most = max(out.most, d)
                continue
            var j = np[unsafe_offset=t]
            mp[unsafe_offset=j] = max(mp[unsafe_offset=j], d)
            wp[unsafe_offset=j] -= 1
            if wp[unsafe_offset=j] == 0:
                ready.append(j)
    if done != count:
        out.most = -1
    return out


# --- Comptime: the confirm tables -------------------------------------------

# What the byte on one side of a position is, for the anchors.
comptime _SIDE_OTHER = 0
comptime _SIDE_NEWLINE = 1
comptime _SIDE_WORD = 2
comptime _SIDE_EDGE = 3  # no byte: an end of the input


def _anchor_holds(kind: AnchorKind, sides: Int) -> Bool:
    """Does `kind` hold between the bytes `sides` (4 * left + right)?"""
    var left = sides >> 2
    var right = sides & 3
    match kind:
        case .bol:
            return left == _SIDE_EDGE
        case .bol_multiline:
            return left == _SIDE_EDGE or left == _SIDE_NEWLINE
        case .eol:
            return right == _SIDE_EDGE
        case .eol_multiline:
            return right == _SIDE_EDGE or right == _SIDE_NEWLINE
        case _:
            var w = 2 * Int(left == _SIDE_WORD) + Int(right == _SIDE_WORD)
            return (kind.word_table() >> w) & 1 != 0


def _runs_anchor(kind: AnchorKind) -> Bool:
    """Is `kind` one that two neighbouring bytes decide?"""
    match kind:
        case .bol | .bol_multiline | .eol | .eol_multiline:
            return True
        case .word_boundary | .not_word_boundary | .word_start | .word_end:
            return True
        case .word_start_half | .word_end_half:
            return True
        case _:
            return False


# A pattern's tables: these Int32 cells, 16 variant numbers (one per `sides`),
# the byte -> class map, then 64-bit words.
comptime _C_WORDS = 0
comptime _C_VARIANTS = 1
comptime _C_LEAST = 2
comptime _C_MOST = 3
comptime _C_REACH = 4  # offset: per class, the positions that accept it
comptime _C_VAR = 5  # offset: per variant, five sets of positions
comptime _C_EXIDX = 6  # offset: per variant and position, a row (UInt16)
comptime _C_ROWS = 7  # offset: rows, sets of positions
comptime _C_POSITIONS = 8
comptime _C_STATE = 9  # its place among the thread sets of all patterns
# Offset, per variant and position (UInt8): the last of the positions from here
# on, in one word, that all jump to this one's row. On the ladder of `x{2,200}`
# one step does for them all.
comptime _C_LADDER = 10
comptime _C_BACK = 64  # 32 bytes
comptime _C_SIDES = 96  # 16 bytes
comptime _C_CLASS = 128
comptime _C_BYTES = _C_CLASS + 256

comptime _BEHIND_FIRST: UInt64 = 0xFFFFFFFFFFFFFFFE
"""Shifted by `b`: what is behind bit `b` of a word."""

# The five sets of a variant, in order.
comptime _V_SHIFT = 0  # goes on at the next position
comptime _V_LOOP = 1  # goes on at itself
comptime _V_JUMP = 2  # goes on elsewhere: a row
comptime _V_ACCEPT = 3
comptime _V_FIRST = 4  # where a match can begin


def _split_classes[
    o1: MutOrigin, o2: MutOrigin, o3: MutOrigin, //
](
    b: _Bytes,
    clp: Pointer[Int, o1],
    size: Pointer[Int, o2],
    into: Pointer[Int, o3],
    count: Int,
) -> Int:
    """Refine the byte classes `clp`, `count` of them with `size` bytes each,
    by the set `b`: those it cuts get a second half. How many there are then.
    Reads the bytes of the set only; `into` is scratch."""
    var classes = count
    for c in range(classes):
        into[unsafe_offset=c] = 0  # its bytes in the set
    for w in range(4):
        var bits = b[w]
        while bits != 0:
            var c = 64 * w + Int(count_trailing_zeros(bits))
            bits &= bits - 1
            into[unsafe_offset=clp[unsafe_offset=c]] += 1
    for c in range(count):
        var some = into[unsafe_offset=c]
        var had = size[unsafe_offset=c]
        into[unsafe_offset=c] = c
        if some != 0 and some != had:
            into[unsafe_offset=c] = classes
            size[unsafe_offset=classes] = some
            size[unsafe_offset=c] = had - some
            classes += 1
    for w in range(4):
        var bits = b[w]
        while bits != 0:
            var c = 64 * w + Int(count_trailing_zeros(bits))
            bits &= bits - 1
            clp[unsafe_offset=c] = into[unsafe_offset=clp[unsafe_offset=c]]
    return classes


def _emit_tables(
    nfa: NFA, start: Int, reach: _Reach, state_at: Int, mut ps: _PatternScan
) -> String:
    """The confirm tables of the pattern `_find_cuts` walked last."""
    var states = nfa.states.unsafe_ptr()
    var pos_of = ps.pos_of.unsafe_ptr()
    # Positions: the path's first, so that a run of them is a shift.
    var n_order = len(ps.order)
    var at = List[Int](unsafe_uninit_length=n_order + 1)
    var atp = at.unsafe_ptr()
    var n = 0
    var pp = ps.path.unsafe_ptr()
    for i in range(len(ps.path)):
        var s = pp[unsafe_offset=i]
        if states[unsafe_offset=s].kind.is_consuming():
            pos_of[unsafe_offset=s] = n
            atp[unsafe_offset=n] = s
            n += 1
    var place = ps.place.unsafe_ptr()
    var kinds = List[AnchorKind]()
    var op = ps.order.unsafe_ptr()
    for i in range(n_order):
        var s = op[unsafe_offset=i]
        if (
            states[unsafe_offset=s].kind.is_consuming()
            and place[unsafe_offset=s] == 0
        ):
            pos_of[unsafe_offset=s] = n
            atp[unsafe_offset=n] = s
            n += 1
        elif states[unsafe_offset=s].kind == .anchor:
            var kind = states[unsafe_offset=s].anchor_type
            if not _runs_anchor(kind):
                return String()
            var known = False
            for k in kinds:
                known = known or k == kind
            if not known:
                kinds.append(kind)
    var words = (n + 63) // 64

    # A variant per different answer of the anchors.
    var sides_of = List[Int]()  # one `sides` value per variant
    var answer = List[Int]()
    var variant = List[Int]()  # per `sides`
    for sides in range(16):
        var a = 0
        for k in range(len(kinds)):
            a |= Int(_anchor_holds(kinds[k], sides)) << k
        var v = 0
        while v < len(answer) and answer[v] != a:
            v += 1
        if v == len(answer):
            answer.append(a)
            sides_of.append(sides)
        variant.append(v)
    var variants = len(answer)

    # Byte classes: refined by one accepted set after the other.
    var class_of = filled(256, 0)
    var clp = class_of.unsafe_ptr()
    var size_l = List[Int](unsafe_uninit_length=257)
    var size = size_l.unsafe_ptr()
    size[unsafe_offset=0] = 256
    var into_l = List[Int](unsafe_uninit_length=257)
    var into = into_l.unsafe_ptr()
    var classes = 1
    var sets = List[_Bytes]()
    var set_l = List[Int](unsafe_uninit_length=n)  # per position
    var set_of = set_l.unsafe_ptr()
    # The set a kind of state had last time.
    var known_l = filled(257 + len(nfa.charsets), -1)
    var known = known_l.unsafe_ptr()
    for k in range(n):
        ref st = states[unsafe_offset=atp[unsafe_offset=k]]
        var name = 256
        if st.kind == .char:
            name = Int(st.char_value) & 255
        elif st.kind == .charset:
            name = 257 + st.charset_index
        if known[unsafe_offset=name] >= 0:
            set_of[unsafe_offset=k] = known[unsafe_offset=name]
            continue
        var b = _state_bytes(nfa, atp[unsafe_offset=k])
        var j = len(sets) - 1
        while j >= 0 and (sets[j] ^ b).reduce_or() != 0:
            j -= 1
        if j < 0:
            j = len(sets)
            sets.append(b)
            classes = _split_classes(b, clp, size, into, classes)
        known[unsafe_offset=name] = j
        set_of[unsafe_offset=k] = j

    # Transitions.
    var sets_len = variants * 5 * words
    var masks = filled(sets_len, 0)
    var mp = masks.unsafe_ptr().unsafe_bitcast[UInt64]()
    var row_of = filled(variants * n, 0)
    var rop = row_of.unsafe_ptr()
    var rows_l = List[UInt64](unsafe_uninit_length=variants * n * words + words)
    var rows = rows_l.unsafe_ptr()
    var n_rows = 0
    var row = List[UInt64](fill=0, length=words)
    var rp = row.unsafe_ptr()
    var seen = ps.seen.unsafe_ptr()
    var stack = ps.work.unsafe_ptr()
    for k in range(-1, n):
        var from_ = start
        if k >= 0:
            from_ = states[unsafe_offset=atp[unsafe_offset=k]].out1
        var v = 0
        while v < variants:
            var anchored = False
            var jumps = False
            var base = mp.unsafe_offset(v * 5 * words)
            var kw = max(k, 0) >> 6
            var kb = UInt64(1) << UInt64(max(k, 0) & 63)
            ps.stamp += 1
            stack[unsafe_offset=0] = from_
            var top = 1
            while top > 0:
                top -= 1
                var s = stack[unsafe_offset=top]
                if s < 0 or seen[unsafe_offset=s] == ps.stamp:
                    continue
                seen[unsafe_offset=s] = ps.stamp
                ref st = states[unsafe_offset=s]
                match st.kind:
                    case .match:
                        if k >= 0:
                            base[unsafe_offset=_V_ACCEPT * words + kw] |= kb
                    case .split:
                        stack[unsafe_offset=top] = st.out2
                        stack[unsafe_offset=top + 1] = st.out1
                        top += 2
                    case .save:
                        stack[unsafe_offset=top] = st.out1
                        top += 1
                    case .anchor:
                        anchored = True
                        if _anchor_holds(st.anchor_type, sides_of[v]):
                            stack[unsafe_offset=top] = st.out1
                            top += 1
                    case _:
                        var t = pos_of[unsafe_offset=s]
                        var tb = UInt64(1) << UInt64(t & 63)
                        if k < 0:
                            base[
                                unsafe_offset=_V_FIRST * words + (t >> 6)
                            ] |= tb
                        elif t == k + 1:
                            base[unsafe_offset=_V_SHIFT * words + kw] |= kb
                        elif t == k:
                            base[unsafe_offset=_V_LOOP * words + kw] |= kb
                        else:
                            jumps = True
                            rp[unsafe_offset=t >> 6] |= tb
            if jumps:
                base[unsafe_offset=_V_JUMP * words + kw] |= kb
                # Neighbours on a ladder jump to the same place.
                var r = n_rows - 1
                var last = max(r - 8, -1)
                while r > last:
                    var same = True
                    for w in range(words):
                        if (
                            rows[unsafe_offset=r * words + w]
                            != rp[unsafe_offset=w]
                        ):
                            same = False
                            break
                    if same:
                        break
                    r -= 1
                if r == last:
                    r = n_rows
                    n_rows += 1
                    for w in range(words):
                        rows[unsafe_offset=r * words + w] = rp[unsafe_offset=w]
                for w in range(words):
                    rp[unsafe_offset=w] = 0
                rop[unsafe_offset=v * n + max(k, 0)] = r
            if not anchored and v == 0:
                # The anchors have no say here: every variant is the same.
                for u in range(1, variants):
                    var other = mp.unsafe_offset(u * 5 * words)
                    for j in range(5):
                        if k < 0 and j == _V_FIRST:
                            for w in range(words):
                                other[unsafe_offset=j * words + w] = base[
                                    unsafe_offset=j * words + w
                                ]
                        elif k >= 0 and j != _V_FIRST:
                            other[unsafe_offset=j * words + kw] |= (
                                base[unsafe_offset=j * words + kw] & kb
                            )
                    if k >= 0:
                        rop[unsafe_offset=u * n + k] = rop[unsafe_offset=k]
                break
            v += 1

    var reach_at = _C_BYTES
    var var_at = reach_at + 8 * words * classes
    var rows_at = var_at + 8 * sets_len
    var exidx_at = rows_at + 8 * n_rows * words
    var ladder_at = exidx_at + 2 * variants * n
    var out = filled_string((ladder_at + variants * n + 63) & ~63, 0)
    var p = out.unsafe_ptr_mut()
    _put[DType.int32](p, 4 * _C_WORDS, Int32(words))
    _put[DType.int32](p, 4 * _C_VARIANTS, Int32(variants))
    _put[DType.int32](p, 4 * _C_LEAST, Int32(reach.least))
    _put[DType.int32](p, 4 * _C_MOST, Int32(reach.most))
    _put[DType.int32](p, 4 * _C_REACH, Int32(reach_at))
    _put[DType.int32](p, 4 * _C_VAR, Int32(var_at))
    _put[DType.int32](p, 4 * _C_EXIDX, Int32(exidx_at))
    _put[DType.int32](p, 4 * _C_LADDER, Int32(ladder_at))
    _put[DType.int32](p, 4 * _C_ROWS, Int32(rows_at))
    _put[DType.int32](p, 4 * _C_POSITIONS, Int32(n))
    _put[DType.int32](p, 4 * _C_STATE, Int32(state_at))
    for w in range(4):
        _put[DType.uint64](p, _C_BACK + 8 * w, reach.back[w])
    for sides in range(16):
        p[unsafe_offset=_C_SIDES + sides] = UInt8(variant[sides])
    for c in range(256):
        p[unsafe_offset=_C_CLASS + c] = UInt8(clp[unsafe_offset=c])
    # Which classes each different set holds, then every position's.
    var holds = List[Int](unsafe_uninit_length=len(sets) * classes)
    var hp = holds.unsafe_ptr()
    var end_l = List[Int](unsafe_uninit_length=len(sets))
    var ends = end_l.unsafe_ptr()
    var had_l = filled(classes, -1)
    var had = had_l.unsafe_ptr()
    for j in range(len(sets)):
        var end = j * classes
        for w in range(4):
            var bits = sets[j][w]
            while bits != 0:
                var c = clp[
                    unsafe_offset=64 * w + Int(count_trailing_zeros(bits))
                ]
                bits &= bits - 1
                if had[unsafe_offset=c] != j:
                    had[unsafe_offset=c] = j
                    hp[unsafe_offset=end] = c
                    end += 1
        ends[unsafe_offset=j] = end
    var reach_p = p.unsafe_offset(reach_at).unsafe_bitcast[UInt64]()
    for k in range(n):
        var j = set_of[unsafe_offset=k]
        var bit = UInt64(1) << UInt64(k & 63)
        for i in range(j * classes, ends[unsafe_offset=j]):
            var c = hp[unsafe_offset=i]
            reach_p[unsafe_offset=c * words + (k >> 6)] |= bit
    var masks_p = p.unsafe_offset(var_at).unsafe_bitcast[UInt64]()
    for i in range(sets_len):
        masks_p[unsafe_offset=i] = mp[unsafe_offset=i]
    var rows_p = p.unsafe_offset(rows_at).unsafe_bitcast[UInt64]()
    for i in range(n_rows * words):
        rows_p[unsafe_offset=i] = rows[unsafe_offset=i]
    for v in range(variants):
        var jumps = mp.unsafe_offset((5 * v + _V_JUMP) * words)
        for w in range(words):
            var bits = jumps[unsafe_offset=w]
            # Down from the last: each looks at the one behind it.
            var behind = 64
            var row_behind = -1
            var last = 0
            while bits != 0:
                var b = 63 - Int(count_leading_zeros(bits))
                bits &= ~(UInt64(1) << UInt64(b))
                var i = v * n + 64 * w + b
                var r = rop[unsafe_offset=i]
                if b + 1 != behind or r != row_behind:
                    last = b
                behind = b
                row_behind = r
                _put[DType.uint16](p, exidx_at + 2 * i, UInt16(r))
                p[unsafe_offset=ladder_at + i] = UInt8(last)
    return out^


# --- Comptime: what is around a literal ------------------------------------

# A margin: per position a class of bytes, as the rectangles of nibbles it is
# made of. Eight positions before the literal and eight behind it, so 16 lanes;
# `lo[b & 15] & hi[b >> 4] & sel[lane]` is 0 for a byte that no match has there.
# Then a bit per lane whose place may be an end of the input as well, and, if
# what fits is certain to begin like a match, the positions it is at behind the
# literal: the automaton starts from there.
comptime MARGIN = 8
"""Bytes looked at on either side of a literal."""
comptime _G_LO = 0
comptime _G_HI = 16
comptime _G_SEL = 32
comptime _G_EDGE = 48  # UInt16
comptime _G_JUMP = 56  # UInt64: see `_Around.jump`
comptime _G_BYTES = 64

comptime _WORD_BYTES = _Bytes(0x03FF000000000000, 0x07FFFFFE87FFFFFE, 0, 0)


def _side_bytes(sides: Int) -> _Bytes:
    """The bytes of the kinds (`_SIDE_*`) in the bit set `sides`."""
    var newline = _Bytes(1 << 10, 0, 0, 0)
    var out = _Bytes(0)
    if sides & (1 << _SIDE_OTHER) != 0:
        out |= ~(_WORD_BYTES | newline)
    if sides & (1 << _SIDE_NEWLINE) != 0:
        out |= newline
    if sides & (1 << _SIDE_WORD) != 0:
        out |= _WORD_BYTES
    return out


def _sides_of(b: _Bytes) -> Int:
    """The kinds of the bytes in `b`."""
    var out = 0
    if (b & _WORD_BYTES).reduce_or() != 0:
        out |= 1 << _SIDE_WORD
    if b[0] & (1 << 10) != 0:
        out |= 1 << _SIDE_NEWLINE
    if (b & _side_bytes(1 << _SIDE_OTHER)).reduce_or() != 0:
        out |= 1 << _SIDE_OTHER
    return out


def _cell_bytes(c: Int) -> _Bytes:
    """The bytes a literal position stands for."""
    var out = _Bytes(0)
    var b = c & 0xFF
    out[b >> 6] = UInt64(1) << UInt64(b & 63)
    if c >= _CASELESS:
        out[(b - 32) >> 6] = out[(b - 32) >> 6] | (
            UInt64(1) << UInt64((b - 32) & 63)
        )
    return out


struct _Around(Movable):
    """The classes on one side of a literal, nearest first: `count` of them.
    Behind those anything goes. `edge`: a bit for each where a match may also
    have its end, so that the input may."""

    var sets: SIMD[DType.uint64, 4 * MARGIN]
    var count: Int
    var edge: Int
    var ends_here: Bool
    """Can a match end where the literal does?"""
    var exact: Bool
    """Do any bytes of these classes do, whatever the others are? And there is
    one of each: nothing on this side is optional."""
    var finish: Int
    """Behind a literal: how many bytes on every match ends, if `exact`; or
    -1."""
    var jump: UInt64
    """The positions of the automaton that take the last byte of the literal,
    if they are those whatever else is there; 0 for "not known"."""

    def __init__(out self):
        self.sets = SIMD[DType.uint64, 4 * MARGIN](0)
        self.count = 0
        self.edge = 0
        self.ends_here = False
        self.exact = True
        self.finish = -1
        self.jump = 0

    def add(mut self, b: _Bytes, edge: Bool):
        for w in range(4):
            self.sets[4 * self.count + w] = b[w]
        self.edge |= Int(edge) << self.count
        self.count += 1

    def at(self, k: Int) -> _Bytes:
        var b = _Bytes(0)
        for w in range(4):
            b[w] = self.sets[4 * k + w]
        return b


def _next_sides(kind: AnchorKind, near: Int, far: Int, forward: Bool) -> Int:
    """Of the kinds `far` that a byte may have, those with which `kind` can
    hold beside a byte of one of the kinds `near`, which is the left one when
    `forward`."""
    var out = 0
    for a in range(4):
        if (near >> a) & 1 == 0:
            continue
        for b in range(4):
            var sides = 4 * a + b if forward else 4 * b + a
            if _anchor_holds(kind, sides):
                out |= 1 << b
    return out & far


def _around(
    nfa: NFA,
    goal: Int,
    var near: _Bytes,
    var n_here: Int,
    mut ps: _PatternScan,
) -> _Around:
    """The classes that can come next, on and on, from `n_here` states, the
    first ones in `ps.work`: along the pattern (`goal` < 0) up to a MATCH, or back from there to its
    first state `goal`, over the edges `ps.turned`. `near`: the byte before."""
    var states = nfa.states.unsafe_ptr()
    var forward = goal < 0
    var seen = ps.seen.unsafe_ptr()
    var came = ps.sides.unsafe_ptr()
    var out = _Around()
    var size = _work_size(len(nfa.states))
    var here = ps.work.unsafe_ptr()
    var other = here.unsafe_offset(size)
    var stack = other.unsafe_offset(size)
    while out.count < MARGIN:
        var beside = _sides_of(near)
        # More than one kind beside an anchor, or more than one state: what
        # is allowed here depends on what is there.
        var one_side = beside & (beside - 1) == 0
        var ways = 0
        ps.stamp += 1
        # (state, kinds the next byte may have)
        for i in range(n_here):
            stack[unsafe_offset=2 * i] = here[unsafe_offset=i]
            stack[unsafe_offset=2 * i + 1] = 15
        var top = 2 * n_here
        n_here = 0
        var was = here
        here = other
        other = was
        var set = _Bytes(0)
        var edge = False
        var over = False
        while top > 0:
            top -= 2
            var s = stack[unsafe_offset=top]
            var sides = stack[unsafe_offset=top + 1]
            if s < 0:
                continue
            if seen[unsafe_offset=s] != ps.stamp:
                seen[unsafe_offset=s] = ps.stamp
                came[unsafe_offset=s] = 0
            if sides & ~came[unsafe_offset=s] == 0:
                continue
            came[unsafe_offset=s] |= sides
            sides = came[unsafe_offset=s]
            ref st = states[unsafe_offset=s]
            if forward:
                match st.kind:
                    case .match:
                        set |= _side_bytes(sides)
                        edge = edge or sides >> _SIDE_EDGE != 0
                        # Whatever is behind it.
                        here[unsafe_offset=n_here] = -1
                        n_here += 1
                        ways += 1
                        over = True
                    case .char | .charset | .any:
                        var b = _state_bytes(nfa, s) & _side_bytes(sides)
                        ways += 1
                        if b.reduce_or() != 0:
                            set |= b
                            here[unsafe_offset=n_here] = st.out1
                            n_here += 1
                    case .split:
                        stack[unsafe_offset=top] = st.out1
                        stack[unsafe_offset=top + 1] = sides
                        top += 2
                        stack[unsafe_offset=top] = st.out2
                        stack[unsafe_offset=top + 1] = sides
                        top += 2
                    case .anchor:
                        sides = _next_sides(st.anchor_type, beside, sides, True)
                        out.exact = out.exact and one_side
                        if sides != 0:
                            stack[unsafe_offset=top] = st.out1
                            stack[unsafe_offset=top + 1] = sides
                            top += 2
                    case _:
                        stack[unsafe_offset=top] = st.out1
                        stack[unsafe_offset=top + 1] = sides
                        top += 2
            else:
                if s == goal:
                    ways += 1
                    set |= _side_bytes(sides)
                    edge = edge or sides >> _SIDE_EDGE != 0
                    here[unsafe_offset=n_here] = -1
                    n_here += 1
                var e = ps.turned.unsafe_ptr()[unsafe_offset=s]
                while e >= 0:
                    var q = ps.turned_from.unsafe_ptr()[unsafe_offset=e]
                    e = ps.turned_next.unsafe_ptr()[unsafe_offset=e]
                    ref sq = states[unsafe_offset=q]
                    if sq.kind.is_consuming():
                        var b = _state_bytes(nfa, q) & _side_bytes(sides)
                        ways += 1
                        if b.reduce_or() != 0:
                            set |= b
                            here[unsafe_offset=n_here] = q
                            n_here += 1
                        continue
                    var left = sides
                    if sq.kind == .anchor:
                        left = _next_sides(sq.anchor_type, beside, sides, False)
                        out.exact = out.exact and one_side
                    if left != 0:
                        stack[unsafe_offset=top] = q
                        stack[unsafe_offset=top + 1] = left
                        top += 2
        out.exact = out.exact and ways == 1
        if over and out.exact:
            out.finish = out.count
        var ends = False
        for i in range(n_here):
            ends = ends or here[unsafe_offset=i] < 0
        if ends and out.count == 0:
            out.ends_here = True
        if (~set).reduce_or() == 0 and edge:
            break
        out.add(set, edge)
        if ends:
            break
        near = set
    return out^


def _before_cut(
    nfa: NFA, start: Int, cut: Int, near: _Bytes, mut ps: _PatternScan
) -> _Around:
    """The classes before `ps.path[cut]`, where a literal starts with one of
    the bytes `near`."""
    var region = ps.region.unsafe_ptr()
    var last = region[unsafe_offset=ps.path[cut]]
    var first = ps.turned.unsafe_ptr()
    first[unsafe_offset=ps.path[cut]] = -1
    var count = 0
    var op = ps.order.unsafe_ptr()
    while (
        count < len(ps.order)
        and region[unsafe_offset=op[unsafe_offset=count]] < last
    ):
        first[unsafe_offset=op[unsafe_offset=count]] = -1
        count += 1
    if len(ps.turned_from) < 2 * count:
        ps.turned_next.resize(unsafe_uninit_length=2 * count)
        ps.turned_from.resize(unsafe_uninit_length=2 * count)
    var next = ps.turned_next.unsafe_ptr()
    var from_ = ps.turned_from.unsafe_ptr()
    var edges = 0
    var second = -1
    for k in range(count):
        var s = op[unsafe_offset=k]
        var a = _succ(nfa, s, second)
        for turn in range(2):
            var t = a if turn == 0 else second
            if t < 0:
                continue
            next[unsafe_offset=edges] = first[unsafe_offset=t]
            from_[unsafe_offset=edges] = s
            first[unsafe_offset=t] = edges
            edges += 1
    ps.work.unsafe_ptr()[] = ps.path[cut]
    return _around(nfa, start, near, 1, ps)


def _behind_literal(
    nfa: NFA, cut: Int, a: Int, b: Int, mut ps: _PatternScan
) -> _Around:
    """The classes behind the literal `ps.lits[a:b]` of the state `cut`, and
    where the automaton is there (`jump`)."""
    var states = nfa.states.unsafe_ptr()
    var seen = ps.seen.unsafe_ptr()
    var pos_of = ps.pos_of.unsafe_ptr()
    var here = ps.work.unsafe_ptr()
    var next = here.unsafe_offset(_work_size(len(nfa.states)))
    here[] = cut
    var top = 1
    var set = _Bytes(0)
    var jump = UInt64(0)
    var certain = True
    for k in range(a, b):
        set = _cell_bytes(ps.lits[k])
        jump = 0
        ps.stamp += 1
        var n_next = 0
        while top > 0:
            top -= 1
            var s = here[unsafe_offset=top]
            if s < 0 or seen[unsafe_offset=s] == ps.stamp:
                continue
            seen[unsafe_offset=s] = ps.stamp
            ref st = states[unsafe_offset=s]
            match st.kind:
                case .char | .charset | .any:
                    var both = _state_bytes(nfa, s) & set
                    if both.reduce_or() != 0:
                        next[unsafe_offset=n_next] = st.out1
                        n_next += 1
                        # Takes one case only, or no word holds its bit.
                        certain = (
                            certain
                            and (both ^ set).reduce_or() == 0
                            and pos_of[unsafe_offset=s] < 64
                        )
                        jump |= UInt64(1) << UInt64(
                            pos_of[unsafe_offset=s] & 63
                        )
                case .match:
                    pass
                case .split:
                    here[unsafe_offset=top] = st.out1
                    top += 1
                    here[unsafe_offset=top] = st.out2
                    top += 1
                case .anchor:
                    certain = False
                    here[unsafe_offset=top] = st.out1
                    top += 1
                case _:
                    here[unsafe_offset=top] = st.out1
                    top += 1
        var was = here
        here = next
        next = was
        top = n_next
    var first = ps.work.unsafe_ptr()
    if (b - a) & 1 != 0:
        for i in range(top):
            first[unsafe_offset=i] = here[unsafe_offset=i]
    var out = _around(nfa, -1, set, top, ps)
    if not certain:
        out.finish = -1
    elif not out.ends_here:
        out.jump = jump
    return out^


def _margin_bytes(
    before: _Around, behind: _Around, reach: _Reach, mut finish: Int
) -> SIMD[DType.uint8, 64]:
    """The margin of a literal; all zeros when it says nothing. `finish`: how
    many bytes behind the literal a match ends that has passed the margin; -1
    when the automaton has to say."""
    # A literal at one distance from the start, all of it in the margin.
    var certain = (
        before.exact and reach.least == reach.most and reach.least < MARGIN
    )
    finish = behind.finish if certain else -1
    var freq = BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    var out = SIMD[DType.uint8, 64](0)
    var boxes = List[Int]()  # low nibbles, and the high ones above
    var mine_l = List[Int](unsafe_uninit_length=16)
    var mine = mine_l.unsafe_ptr()
    var edge = 0
    for i in range(2 * MARGIN):
        # Nearest first, one side after the other.
        var k = i >> 1
        var lane = MARGIN + k
        if i & 1 != 0:
            lane = MARGIN - 1 - k
        if k >= (before.count if i & 1 != 0 else behind.count):
            continue
        var set = before.at(k) if i & 1 != 0 else behind.at(k)
        if Int(pop_count(set).reduce_add()) > 224:
            # `.` and `[^"]` reject next to nothing.
            certain = certain and (i & 1 == 0 or (~set).reduce_or() == 0)
            # Not even that there is a byte.
            finish = -1
            continue
        var ends = before.edge if i & 1 != 0 else behind.edge
        edge |= ((ends >> k) & 1) << lane
        # Rows of the byte table with the same low nibbles are one box.
        var n_mine = 0
        for w in range(4):
            var word = set[w]
            var row = 4 * w
            while word != 0:
                var lo = Int(word & 0xFFFF)
                word >>= 16
                row += 1
                if lo == 0:
                    continue
                var j = 0
                while j < n_mine and mine[unsafe_offset=j] & 0xFFFF != lo:
                    j += 1
                if j == n_mine:
                    mine[unsafe_offset=j] = lo
                    n_mine += 1
                mine[unsafe_offset=j] |= 1 << (15 + row)
        if n_mine == 0:
            # Only an end of the input will do.
            mine[] = 0
            n_mine = 1
        var sel = 0
        for m in range(n_mine):
            var box = mine[unsafe_offset=m]
            var at = 0
            while at < len(boxes) and boxes[at] != box:
                at += 1
            if at == len(boxes):
                if at < 8:
                    boxes.append(box)
                else:
                    # Eight are all: into the one that grows least.
                    var least = 1.0e30
                    for j in range(8):
                        var more = _nibble_share(
                            fp, boxes[j] | box
                        ) - _nibble_share(fp, boxes[j])
                        if more < least:
                            least = more
                            at = j
                    boxes[at] = boxes[at] | box
                    certain = False
                    finish = -1
            sel |= 1 << at
        out[_G_SEL + lane] = UInt8(sel)
    for j in range(len(boxes)):
        var bits = UInt64(boxes[j])
        while bits != 0:
            var v = Int(count_trailing_zeros(bits))
            bits &= bits - 1
            out[v] = out[v] | UInt8(1 << j)
    out[_G_EDGE] = UInt8(edge & 255)
    out[_G_EDGE + 1] = UInt8(edge >> 8)
    if certain:
        for k in range(8):
            out[_G_JUMP + k] = UInt8((behind.jump >> UInt64(8 * k)) & 255)
    return out


# --- Comptime: the set ------------------------------------------------------

# The set's blob: Int32 cells, then the tables of the patterns.
comptime _S_LITS = 0  # offset: per literal, its first use (one more at the end)
comptime _S_USES = 1  # offset: (pattern, literal length, margin) each
comptime _S_TABLES = 2  # offset: per pattern, the offset of its tables
comptime _S_STATE = 3  # words all thread sets take together
comptime _S_IDS = 4  # how many pattern ids there are
comptime _U_BYTES = 12  # a use; its margin is the offset of one, or 0
comptime _U_FINISH = 16
"""Above so many bits of the literal's length: 0, or 1 + how many bytes behind
the literal a match ends for certain, once the margin fits."""
comptime _S_BYTES = 64


struct RoseSet(Movable):
    """What `build_rose` found: the literal index, the confirm tables,
    and the ids of the patterns that are not in it."""

    var valid: Bool
    var index: LitIndex
    var blob: String
    var residual: List[Int]
    var covered: Int
    var direct: Int
    """How many of the covered patterns are literals and nothing else."""

    def __init__(out self):
        self.valid = False
        self.index = LitIndex()
        self.blob = String()
        self.residual = List[Int]()
        self.covered = 0
        self.direct = 0


struct _LitUses(Movable):
    """Different literals, and which patterns use each: the same literal in
    twenty patterns is looked for once."""

    var pool: LitPool
    var table: List[Int]  # hash -> 1 + literal
    var next: List[Int]  # per use: the next one of the same literal, or -1
    var head: List[Int]  # per literal: its last use
    var pattern: List[Int]
    var size: List[Int]  # and `finish` + 1 above `_U_FINISH`
    var margin: List[SIMD[DType.uint8, 64]]

    comptime SLOTS = 1 << 13

    def __init__(out self):
        self.pool = LitPool()
        self.table = List[Int](fill=0, length=Self.SLOTS)
        self.next = List[Int]()
        self.head = List[Int]()
        self.pattern = List[Int]()
        self.size = List[Int]()
        self.margin = List[SIMD[DType.uint8, 64]]()

    def add(
        mut self,
        lits: Pointer[Int, _],
        a: Int,
        b: Int,
        id: Int,
        finish: Int,
        margin: SIMD[DType.uint8, 64] = SIMD[DType.uint8, 64](0),
    ) -> Bool:
        """Pattern `id` uses the literal `lits[a:b]` (`finish`: see
        `_margin_bytes`); False when the table is full."""
        var h = 0
        for k in range(a, b):
            h = (h * 31 + lits[unsafe_offset=k] + 1) & 0xFFFFFF
        h = ((h * 0x9E3779B1) >> 11) % Self.SLOTS
        var lit = -1
        while self.table[h] != 0:
            var i = self.table[h] - 1
            var at = self.pool.off[i]
            var same = self.pool.off[i + 1] - at == b - a
            if same:
                var cp = self.pool.cells.unsafe_ptr()
                for k in range(b - a):
                    if cp[unsafe_offset=at + k] != lits[unsafe_offset=a + k]:
                        same = False
                        break
            if same:
                lit = i
                break
            h = (h + 1) % Self.SLOTS
        if lit < 0:
            lit = self.pool.count()
            if 2 * lit > Self.SLOTS:
                return False
            for k in range(a, b):
                self.pool.cells.append(lits[unsafe_offset=k])
            self.pool.off.append(len(self.pool.cells))
            self.pool.ids.append(lit)
            self.head.append(-1)
            self.table[h] = lit + 1
        self.next.append(self.head[lit])
        self.head[lit] = len(self.pattern)
        self.pattern.append(id)
        self.size.append(b - a | (finish + 1) << _U_FINISH)
        self.margin.append(margin)
        return True


def build_rose(
    nfa: NFA,
    sel: List[Int],
    num_patterns: Int,
    enabled: Bool,
    most_left: Int,
    out result: RoseSet,
):
    """Comptime: factor every pattern of `sel` that has a usable literal; the
    others are `residual`. Invalid when disabled, or when that is more than
    `most_left` of them."""
    result = RoseSet()
    if not enabled or len(sel) == 0:
        return
    var uses = _LitUses()
    var ps = _PatternScan(len(nfa.states))
    var tables = List[String]()
    var table_of = List[Int](fill=-1, length=num_patterns)
    var state_words = 0
    for id in sel:
        if len(result.residual) > most_left:
            return
        var start = nfa.pattern_starts[id]
        if not _find_path(nfa, start, ps) or not _find_cuts(nfa, ps):
            result.residual.append(id)
            continue
        # The whole pattern, if it is a few literals.
        if (
            _spell(nfa, start, EXACT_LEN, ps)
            and ps.complete
            and _worth_it(ps) >= 0.0
        ):
            for i in range(len(ps.lit_off) - 1):
                if not uses.add(
                    ps.lits.unsafe_ptr(),
                    ps.lit_off[i],
                    ps.lit_off[i + 1],
                    id,
                    0,
                ):
                    return
            result.direct += 1
            result.covered += 1
            continue
        var best = -1
        var least = 1.0e30
        var best_len = ROSE_LEN
        var consumed = 0
        for i in range(len(ps.path) - 1):
            ref st = nfa.states.unsafe_ptr()[unsafe_offset=ps.path[i]]
            var here = consumed
            var consuming = st.kind.is_consuming()
            consumed += Int(consuming)
            if not ps.is_cut[i]:
                continue
            if consuming:
                if (
                    _cells_of(
                        nfa,
                        ps.path[i],
                        ps.cell_n.unsafe_ptr(),
                        ps.cells.unsafe_ptr(),
                    )
                    == 0
                ):
                    continue
            elif st.kind != .split or st.out2 < 0:
                continue
            var size = ROSE_LEN
            while size > 1 and not _spell(nfa, ps.path[i], size, ps):
                size = size // 2 if size > 4 else size - 1
            if size == 1:
                continue
            _drop_prefixed(ps)
            var rate = _worth_it(ps)
            if rate < 0.0:
                continue
            # A literal found is worth what the automaton then runs over.
            if rate * _confirm_price(here) >= least:
                continue
            var reach = _reach_of(nfa, i, ps)
            var far = here
            if reach.most < 0:
                far += _run_length(reach.back)
            rate *= _confirm_price(far)
            if rate < least and rate <= ROSE_RATE:
                least = rate
                best = i
                best_len = size
        if best < 0:
            result.residual.append(id)
            continue
        var reach = _reach_of(nfa, best, ps)
        _ = _spell(nfa, ps.path[best], best_len, ps)
        _drop_prefixed(ps)
        var table = _emit_tables(nfa, start, reach, state_words, ps)
        if table.byte_length() == 0:
            result.residual.append(id)
            continue
        var near = _Bytes(0)
        for i in range(len(ps.lit_off) - 1):
            near |= _cell_bytes(ps.lits[ps.lit_off[i]])
        var before = _before_cut(nfa, start, best, near, ps)
        for i in range(len(ps.lit_off) - 1):
            var a = ps.lit_off[i]
            var b = ps.lit_off[i + 1]
            var behind = _behind_literal(nfa, ps.path[best], a, b, ps)
            var finish = -1
            var margin = _margin_bytes(before, behind, reach, finish)
            if not uses.add(ps.lits.unsafe_ptr(), a, b, id, finish, margin):
                return
        state_words += Int(
            _get[DType.int32](table.as_bytes().unsafe_ptr(), 4 * _C_WORDS)
        )
        table_of[id] = len(tables)
        tables.append(table^)
        result.covered += 1

    if result.covered == 0 or len(result.residual) > most_left:
        return
    result.index = build_lit_index(uses.pool)
    if not result.index.valid:
        return
    # The set's own tables.
    var n_lits = uses.pool.count()
    var lits_at = _S_BYTES
    var uses_at = lits_at + 4 * (n_lits + 1)
    var tables_at = uses_at + _U_BYTES * len(uses.pattern)
    var margins_at = (tables_at + 4 * num_patterns + 63) & ~63
    var at = margins_at
    for k in range(len(uses.margin)):
        if uses.margin[k].reduce_or() != 0:
            at += _G_BYTES
    var total = at
    for t in tables:
        total += t.byte_length()
    result.blob = filled_string(total, 0)
    var p = result.blob.unsafe_ptr_mut()
    _put[DType.int32](p, 4 * _S_LITS, Int32(lits_at))
    _put[DType.int32](p, 4 * _S_USES, Int32(uses_at))
    _put[DType.int32](p, 4 * _S_TABLES, Int32(tables_at))
    _put[DType.int32](p, 4 * _S_STATE, Int32(state_words))
    _put[DType.int32](p, 4 * _S_IDS, Int32(num_patterns))
    var u = 0
    for i in range(n_lits):
        _put[DType.int32](p, lits_at + 4 * i, Int32(u))
        var k = uses.head[i]
        while k >= 0:
            var use = uses_at + _U_BYTES * u
            _put[DType.int32](p, use, Int32(uses.pattern[k]))
            _put[DType.int32](p, use + 4, Int32(uses.size[k]))
            var margin = uses.margin[k]
            if margin.reduce_or() != 0:
                _put[DType.int32](p, use + 8, Int32(margins_at))
                p.unsafe_offset(margins_at).unsafe_store(margin)
                margins_at += _G_BYTES
            u += 1
            k = uses.next[k]
    _put[DType.int32](p, lits_at + 4 * n_lits, Int32(u))
    var offs = List[Int]()
    for t in range(len(tables)):
        offs.append(at)
        var src = tables[t].as_bytes().unsafe_ptr()
        var n = tables[t].byte_length()
        var i = 0
        while i + 256 <= n:
            _put_row(p, at + i, src, i)
            i += 256
        while i < n:
            _put[DType.uint64](p, at + i, _get[DType.uint64](src, i))
            i += 8
        at += n
    for id in range(num_patterns):
        var t = table_of[id]
        _put[DType.int32](
            p, tables_at + 4 * id, Int32(offs[t] if t >= 0 else 0)
        )
    result.valid = True


def _confirm_price(far: Int) -> Float64:
    """What a confirm that begins `far` bytes before the literal costs, as
    a multiple of one that begins there."""
    return 1.0 + Float64(far) / 16.0


def _run_length(back: _Bytes) -> Int:
    """The estimated length of a run of these bytes in text."""
    var other = 0.0
    for w in range(2):
        var bits = ~back[w]
        while bits != 0:
            other += BYTE_FREQ[64 * w + Int(count_trailing_zeros(bits))]
            bits &= bits - 1
    return Int(1.0 / max(other, 1.0e-3))


def _worth_it(ps: _PatternScan) -> Float64:
    """The rate of the literals spelled out last, or -1 when they are not
    worth looking for: one is a single byte, or they are too common."""
    for i in range(len(ps.lit_off) - 1):
        if ps.lit_off[i + 1] - ps.lit_off[i] < 2:
            return -1.0
    var rate = _spelled_rate(ps)
    if rate > ROSE_RATE:
        return -1.0
    return rate


# --- Runtime ----------------------------------------------------------------

comptime _Static = Pointer[Byte, ImmStaticOrigin]

comptime _ROUND = 1 << 16
"""Input bytes searched for literals before the confirms run: what bounds
the memory the hits take."""
comptime _FIRST_ROUND = 256
"""The first round of a scan that may stop early."""
comptime _TRIAL_ROUND = 1 << 10
"""And of one that may leave the input to an automaton."""
comptime DENSE_EVERY = 64
"""One pattern started in so many bytes is too many: that costs tens of
nanoseconds, a byte of an automaton for the whole set half of one."""
comptime _LOOKS = 8
"""This many literals found, or looked at for a pattern, cost what starting
one pattern does."""


@always_inline
def _too_many(seen: Int, n: Int) -> Int:
    """With more patterns than this started in the first `seen` of `n` bytes,
    an automaton takes over. It starts from the first byte again, so not before
    the confirms would have cost a quarter of what it will: a head full of
    literals does not decide about a long text, and what is wasted is
    bounded."""
    return max(seen // DENSE_EVERY, n // (4 * DENSE_EVERY) + 2)


@always_inline
def _side(b: Byte) -> Int:
    """The kind of a byte, as the anchors see it."""
    if b == 10:
        return _SIDE_NEWLINE
    var letter = (b | 0x20) - 97
    return _SIDE_WORD if (letter < 26 or b - 48 < 10 or b == 95) else 0


@always_inline
def _variant_at(
    tables: _Static, input: Pointer[Byte, _], n: Int, at: Int
) -> Int:
    var left = _side(input[unsafe_offset=at - 1]) if at > 0 else _SIDE_EDGE
    var right = _side(input[unsafe_offset=at]) if at < n else _SIDE_EDGE
    return Int(tables[unsafe_offset=_C_SIDES + 4 * left + right])


@fieldwise_init
struct _Run(TrivialRegisterPassable):
    """Where a pattern's automaton is."""

    var pos: Int
    """The next byte to read, or, with no thread alive, the first start not
    decided yet."""
    var alive: Bool
    var listed: Bool
    """Is it in `_Confirms.alive`?"""


@no_inline
def _run[
    G: ReportGate, //, one_word: Bool, anchored: Bool
](
    tables: _Static,
    id: Int,
    input: Pointer[Byte, _],
    n: Int,
    threads: Pointer[UInt64, MutUntrackedOrigin],
    mut run: _Run,
    to: Int,
    starts: Bool,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """Step the pattern's automaton up to `to`, with a new thread at every
    position when `starts`; without, it stops early once no thread is left.
    Reports go to `out`. True when `gate` wants no more of this pattern."""
    var words = 1
    comptime if not one_word:
        words = Int(_get[DType.int32](tables, 4 * _C_WORDS))
    var reach = tables.unsafe_offset(
        Int(_get[DType.int32](tables, 4 * _C_REACH))
    ).unsafe_bitcast[UInt64]()
    var sets = tables.unsafe_offset(
        Int(_get[DType.int32](tables, 4 * _C_VAR))
    ).unsafe_bitcast[UInt64]()
    var rows = tables.unsafe_offset(
        Int(_get[DType.int32](tables, 4 * _C_ROWS))
    ).unsafe_bitcast[UInt64]()
    var exidx = tables.unsafe_offset(
        Int(_get[DType.int32](tables, 4 * _C_EXIDX))
    ).unsafe_bitcast[UInt16]()
    var ladder = tables.unsafe_offset(
        Int(_get[DType.int32](tables, 4 * _C_LADDER))
    )
    var positions = Int(_get[DType.int32](tables, 4 * _C_POSITIONS))
    var pos = run.pos
    var v = 0
    comptime if anchored:
        v = _variant_at(tables, input, n, pos)
    var one = UInt64(0)
    var next = Array[UInt64, 1 if one_word else ROSE_POSITIONS // 64](
        uninitialized=True
    )
    comptime if one_word:
        one = threads[]
    var alive = run.alive
    while pos < to:
        var b = Int(input[unsafe_offset=pos])
        var c = Int(tables[unsafe_offset=_C_CLASS + b])
        var set = sets.unsafe_offset(v * 5 * words)
        comptime if one_word:
            var t = (one & set[unsafe_offset=_V_SHIFT]) << 1
            t |= one & set[unsafe_offset=_V_LOOP]
            var jump = one & set[unsafe_offset=_V_JUMP]
            while jump != 0:
                var k = v * positions + Int(count_trailing_zeros(jump))
                jump &= _BEHIND_FIRST << UInt64(ladder[unsafe_offset=k])
                t |= rows[unsafe_offset=Int(exidx[unsafe_offset=k])]
            if starts:
                t |= set[unsafe_offset=_V_FIRST]
            one = t & reach[unsafe_offset=c]
            alive = one != 0
        else:
            var carry = UInt64(0)
            for w in range(words):
                var s = threads[unsafe_offset=w]
                var go = s & set[unsafe_offset=_V_SHIFT * words + w]
                var t = (go << 1) | carry
                carry = go >> 63
                t |= s & set[unsafe_offset=_V_LOOP * words + w]
                if starts:
                    t |= set[unsafe_offset=_V_FIRST * words + w]
                next.unsafe_get(w) = t
            for w in range(words):
                var jump = (
                    threads[unsafe_offset=w]
                    & set[unsafe_offset=_V_JUMP * words + w]
                )
                while jump != 0:
                    var k = (
                        v * positions + 64 * w + Int(count_trailing_zeros(jump))
                    )
                    jump &= _BEHIND_FIRST << UInt64(ladder[unsafe_offset=k])
                    var r = Int(exidx[unsafe_offset=k])
                    for u in range(words):
                        next.unsafe_get(u) |= rows[unsafe_offset=r * words + u]
            var any = UInt64(0)
            for w in range(words):
                var t = next.unsafe_get(w) & reach[unsafe_offset=c * words + w]
                threads[unsafe_offset=w] = t
                any |= t
            alive = any != 0
        pos += 1
        if not alive:
            if not starts:
                break
            comptime if anchored:
                v = _variant_at(tables, input, n, pos)
            continue
        comptime if anchored:
            v = _variant_at(tables, input, n, pos)
            set = sets.unsafe_offset(v * 5 * words)
        var accepts: Bool
        comptime if one_word:
            accepts = one & set[unsafe_offset=_V_ACCEPT] != 0
        else:
            var any = UInt64(0)
            for w in range(words):
                any |= (
                    threads[unsafe_offset=w]
                    & set[unsafe_offset=_V_ACCEPT * words + w]
                )
            accepts = any != 0
        if unlikely(accepts):
            var m = SetMatch(id, pos)
            comptime if G.EARLY:
                if not gate.offer(m):
                    push_report(out, m)
                if gate.enough(out) or not gate.wants(id):
                    return True
            else:
                push_report(out, m)
    comptime if one_word:
        threads[] = one
    run.pos = pos
    run.alive = alive
    return False


@always_inline
def _run_any[
    G: ReportGate, //
](
    tables: _Static,
    id: Int,
    input: Pointer[Byte, _],
    n: Int,
    threads: Pointer[UInt64, MutUntrackedOrigin],
    mut run: _Run,
    to: Int,
    starts: Bool,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    if to <= run.pos:
        return False
    var one = _get[DType.int32](tables, 4 * _C_WORDS) == 1
    if _get[DType.int32](tables, 4 * _C_VARIANTS) > 1:
        if one:
            return _run[one_word=True, anchored=True](
                tables, id, input, n, threads, run, to, starts, gate, out
            )
        return _run[one_word=False, anchored=True](
            tables, id, input, n, threads, run, to, starts, gate, out
        )
    if one:
        return _run[one_word=True, anchored=False](
            tables, id, input, n, threads, run, to, starts, gate, out
        )
    return _run[one_word=False, anchored=False](
        tables, id, input, n, threads, run, to, starts, gate, out
    )


@always_inline
def _confirm_literal[
    G: ReportGate, //
](
    tables: _Static,
    id: Int,
    input: Pointer[Byte, _],
    n: Int,
    lit: Int,
    size: Int,
    jump: UInt64,
    next: Int,
    more: Bool,
    threads: Pointer[UInt64, MutUntrackedOrigin],
    mut run: _Run,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """Run pattern `id` around its literal at `lit`, found with room for `jump`
    (`_Around`), after those before it. The next one is at `next` or, unless
    `more`, no earlier. True when `gate` wants no more of this pattern."""
    var least = Int(_get[DType.int32](tables, 4 * _C_LEAST))
    var most = Int(_get[DType.int32](tables, 4 * _C_MOST))
    # The starts a match around this literal can have.
    var last = lit - least
    if last >= run.pos:
        var first: Int
        if most >= 0:
            first = max(lit - most, run.pos)
        else:
            var back = tables.unsafe_offset(_C_BACK)
            first = last
            while first > run.pos:
                var b = input[unsafe_offset=first - 1]
                if (back[unsafe_offset=Int(b >> 3)] >> (b & 7)) & 1 == 0:
                    break
                first -= 1
        if run.alive:
            if _run_any(
                tables, id, input, n, threads, run, first, False, gate, out
            ):
                return True
        if jump != 0 and not run.alive and next - most >= lit + size:
            # The bytes up to the end of the literal are read already.
            threads[] = jump
            run.pos = lit + size
            run.alive = True
        else:
            run.pos = first
            if _run_any(
                tables, id, input, n, threads, run, last + 1, True, gate, out
            ):
                return True
    if not run.alive or (more and most < 0):
        return False
    return _run_on(tables, id, input, n, next, threads, run, gate, out)


@always_inline
def _run_on[
    G: ReportGate, //
](
    tables: _Static,
    id: Int,
    input: Pointer[Byte, _],
    n: Int,
    safe: Int,
    threads: Pointer[UInt64, MutUntrackedOrigin],
    mut run: _Run,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """Take the threads of a pattern on to where a literal at `safe`, or later,
    could still ask for a start."""
    if safe > n:
        return _run_any(tables, id, input, n, threads, run, n, False, gate, out)
    var most = Int(_get[DType.int32](tables, 4 * _C_MOST))
    if most >= 0:
        return _run_any(
            tables, id, input, n, threads, run, safe - most, False, gate, out
        )
    # It could be anywhere back from there: starts all the way.
    var least = Int(_get[DType.int32](tables, 4 * _C_LEAST))
    return _run_any(
        tables, id, input, n, threads, run, safe - least, True, gate, out
    )


comptime _USE_BITS = 20
"""Uses of literals a set may have, as bits."""
comptime _FEW_BYTES = 1 << 28
"""The longest input `_confirm_few` takes: the pattern goes above the place
in its numbers."""
comptime _FEW = 64
"""Literals (one for each pattern that has it) sorted on the stack."""


@always_inline
def _load8(p: Pointer[Byte, _]) -> SIMD[DType.uint8, 8]:
    return p.unsafe_load[width=8]()


@no_inline
def _fits_near_edge(
    margin: _Static, input: Pointer[Byte, _], n: Int, at: Int, end: Int
) -> Bool:
    """`_fits`, a byte at a time and with what the ends of the input say."""
    var edge = Int(_get[DType.uint16](margin, _G_EDGE))
    for lane in range(MARGIN, 2 * MARGIN):
        var sel = margin[unsafe_offset=_G_SEL + lane]
        if sel == 0:
            continue
        var pos = end + lane - MARGIN
        if pos >= n:
            if pos > n or (edge >> lane) & 1 == 0:
                return False
            break
        var b = Int(input[unsafe_offset=pos])
        if (
            margin[unsafe_offset=_G_LO + (b & 15)]
            & margin[unsafe_offset=_G_HI + (b >> 4)]
            & sel
        ) == 0:
            return False
    for k in range(MARGIN):
        var lane = MARGIN - 1 - k
        var sel = margin[unsafe_offset=_G_SEL + lane]
        if sel == 0:
            continue
        var pos = at - 1 - k
        if pos < 0:
            return pos == -1 and (edge >> lane) & 1 != 0
        var b = Int(input[unsafe_offset=pos])
        if (
            margin[unsafe_offset=_G_LO + (b & 15)]
            & margin[unsafe_offset=_G_HI + (b >> 4)]
            & sel
        ) == 0:
            return False
    return True


@always_inline
def _fits(
    margin: _Static, input: Pointer[Byte, _], n: Int, at: Int, end: Int
) -> Bool:
    """Can the bytes around the literal `input[at:end]` be a match's?"""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        if at >= MARGIN and end + MARGIN <= n:
            var v = _load8(input.unsafe_offset(at - MARGIN)).join(
                _load8(input.unsafe_offset(end))
            )
            var lo = margin.unsafe_load[width=16]()
            var hi = margin.unsafe_offset(_G_HI).unsafe_load[width=16]()
            var sel = margin.unsafe_offset(_G_SEL).unsafe_load[width=16]()
            var same = nibble_lookup(lo, v & 15) & nibble_lookup(hi, v >> 4)
            var out = (same & sel).eq(0) & sel.ne(0)
            return not any_nonzero_lane[W=16](out.cast[DType.uint8]())
    return _fits_near_edge(margin, input, n, at, end)


struct _Starts[G: ReportGate, gate_o: MutOrigin, stack_o: MutOrigin](HitSink):
    """Turns the literals found into patterns to start, each one number: the
    literal's place above the use. A pattern that is a literal and nothing
    else is there with the place of its end. What the bytes around a literal
    rule out is dropped: many a literal is all over a text without its
    pattern."""

    comptime STOPS = False
    comptime EARLY = Self.G.EARLY

    var lit_uses: _Static
    var uses: _Static
    var blob: _Static
    var input: Pointer[Byte, ImmUntrackedOrigin]
    var n: Int
    var gate: Pointer[Self.G, Self.gate_o]
    var to: Pointer[Int, Self.stack_o]
    """The stack, or `heap`."""
    var room: Int
    var count: Int
    var looks: Int
    """Literals found, and patterns looked at for them."""
    var heap: List[Int]

    @always_inline
    def __init__(
        out self,
        blob: _Static,
        input: Span[Byte, _],
        gate: Pointer[Self.G, Self.gate_o],
        stack: Pointer[Int, Self.stack_o],
        var heap: List[Int],
    ):
        """`heap` has what waits from the last round; if nothing does, `stack`
        takes the first `_FEW`."""
        self.lit_uses = blob.unsafe_offset(
            Int(_get[DType.int32](blob, 4 * _S_LITS))
        )
        self.uses = blob.unsafe_offset(
            Int(_get[DType.int32](blob, 4 * _S_USES))
        )
        self.blob = blob
        self.input = Pointer[Byte, ImmUntrackedOrigin](
            unsafe_from_address=Int(input.unsafe_ptr())
        )
        self.n = len(input)
        self.gate = gate
        self.to = stack
        self.room = _FEW
        self.count = len(heap)
        self.looks = 0
        self.heap = heap^
        if self.count > 0:
            self.grow(0)

    @no_inline
    def grow(mut self, more: Int):
        var from_ = self.to
        var was = len(self.heap)
        self.room = max(self.heap.capacity(), 2 * (self.count + more))
        self.heap.resize(unsafe_uninit_length=self.room)
        self.to = self.heap.unsafe_ptr().unsafe_origin_cast[Self.stack_o]()
        if was == 0:
            for i in range(self.count):
                self.to[unsafe_offset=i] = from_[unsafe_offset=i]

    @always_inline
    def over(self) -> Bool:
        return False

    @always_inline
    def reserve(mut self, more: Int):
        pass

    @always_inline
    def flush(mut self):
        pass

    @always_inline
    def put(mut self, id: Int, end: Int, holds: Bool):
        if holds:
            self.found(id, end)

    @always_inline
    def found(mut self, lit: Int, end: Int):
        var u = Int(_get[DType.int32](self.lit_uses, 4 * lit))
        var stop = Int(_get[DType.int32](self.lit_uses, 4 * lit + 4))
        if unlikely(self.count + stop - u > self.room):
            self.grow(stop - u)
        self.looks += 1 + stop - u
        while u < stop:
            var use = self.uses.unsafe_offset(_U_BYTES * u)
            comptime if Self.G.EARLY:
                if not self.gate[].wants(Int(_get[DType.int32](use, 0))):
                    u += 1
                    continue
            var size = Int(_get[DType.int32](use, 4))
            var margin = Int(_get[DType.int32](use, 8))
            var at = end - (size & ((1 << _U_FINISH) - 1))
            size >>= _U_FINISH
            var place = at if size == 0 else end + size - 1
            self.to[unsafe_offset=self.count] = place << _USE_BITS | u
            self.count += Int(
                margin == 0
                or _fits(
                    self.blob.unsafe_offset(margin), self.input, self.n, at, end
                )
            )
            u += 1


@no_inline
def _confirm_few[
    G: ReportGate, o: MutOrigin, //
](
    blob: _Static,
    input: Span[Byte, _],
    op: Pointer[Int, o],
    count: Int,
    mut gate: G,
    mut out: List[SetMatch],
) -> Bool:
    """`_Confirms.take` for all there is to start in an input, `op[:count]`:
    nothing is kept for later, so it all fits on the stack. False when bytes
    behind the input could make a difference."""
    var table_at = blob.unsafe_offset(
        Int(_get[DType.int32](blob, 4 * _S_TABLES))
    )
    var uses = blob.unsafe_offset(Int(_get[DType.int32](blob, 4 * _S_USES)))
    if count > 1:
        # Pattern by pattern.
        for i in range(count):
            var s = op[unsafe_offset=i]
            var u = s & ((1 << _USE_BITS) - 1)
            op[unsafe_offset=i] = (
                s | Int(_get[DType.int32](uses, _U_BYTES * u)) << 48
            )
        _sort_lits(op, count)
    var threads_a = Array[UInt64, ROSE_POSITIONS // 64](uninitialized=True)
    var threads = Pointer(to=threads_a.unsafe_get(0)).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var run = _Run(0, False, False)
    var last = -1
    var i = 0
    var n = len(input)
    var complete = True
    while i < count:
        var s = op[unsafe_offset=i]
        var use = uses.unsafe_offset(_U_BYTES * (s & ((1 << _USE_BITS) - 1)))
        var id = Int(_get[DType.int32](use, 0))
        var place = (s & ((1 << 48) - 1)) >> _USE_BITS
        var size = Int(_get[DType.int32](use, 4))
        i += 1
        if size >> _U_FINISH != 0:
            var m = SetMatch(id, place)
            complete = complete and place <= n - HEAD_MARGIN
            comptime if G.EARLY:
                if gate.offer(m):
                    continue
            push_report(out, m)
            continue
        var tables = blob.unsafe_offset(
            Int(_get[DType.int32](table_at, 4 * id))
        )
        if id != last:
            last = id
            run = _Run(0, False, False)
            for w in range(Int(_get[DType.int32](tables, 4 * _C_WORDS))):
                threads[unsafe_offset=w] = 0
        comptime if G.EARLY:
            if not gate.wants(id):
                continue
        var more = i < count and op[unsafe_offset=i] >> 48 == id
        var next = Int.max
        if more:
            next = (op[unsafe_offset=i] & ((1 << 48) - 1)) >> _USE_BITS
        if _confirm_literal(
            tables,
            id,
            input.unsafe_ptr(),
            n,
            place,
            size,
            _jump_of(blob, use),
            next,
            more,
            threads,
            run,
            gate,
            out,
        ):
            if gate.enough(out):
                break
        elif not more:
            complete = complete and not run.alive and run.pos <= n - HEAD_MARGIN
    # `threads` does not keep it alive.
    _ = threads_a^
    return complete


@always_inline
def _jump_of(blob: _Static, use: _Static) -> UInt64:
    var margin = Int(_get[DType.int32](use, 8))
    if margin == 0:
        return 0
    return _get[DType.uint64](blob, margin + _G_JUMP)


struct _Confirms(Movable):
    """The confirm half of a scan: what every pattern's automaton keeps from
    round to round. Allocated at the first pattern started."""

    var runs: List[_Run]
    var threads: List[UInt64]
    var done: List[Bool]
    var place: List[Int]  # per pattern: scratch, -1 between rounds
    var next: List[Int]  # per start: that of the same pattern after it
    var alive: List[Int]  # patterns with threads left at the end of a round
    var starts: List[Int]
    """Patterns to start, from `_Starts`; between rounds, those that wait for
    the next."""

    def __init__(out self, blob: _Static):
        var ids = Int(_get[DType.int32](blob, 4 * _S_IDS))
        self.runs = List[_Run](fill=_Run(0, False, False), length=ids)
        self.threads = List[UInt64](
            fill=0, length=Int(_get[DType.int32](blob, 4 * _S_STATE)) + 1
        )
        self.done = List[Bool](fill=False, length=ids)
        self.place = List[Int](fill=-1, length=ids)
        self.next = List[Int]()
        self.alive = List[Int]()
        self.starts = List[Int]()

    @no_inline
    def take[
        G: ReportGate, //
    ](
        mut self,
        blob: _Static,
        input: Span[Byte, _],
        safe: Int,
        mut gate: G,
        mut out: List[SetMatch],
    ) -> Bool:
        """Run what `starts` has, in the order of the text, so that the
        reports nearly are. Literals from `safe` on stay there: a pattern may
        still get an earlier one. True when `gate` has enough."""
        var n = len(input)
        var ip = input.unsafe_ptr()
        var table_at = blob.unsafe_offset(
            Int(_get[DType.int32](blob, 4 * _S_TABLES))
        )
        var uses = blob.unsafe_offset(Int(_get[DType.int32](blob, 4 * _S_USES)))
        var all_threads = self.threads.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var sp = self.starts.unsafe_ptr()
        var total = len(self.starts)
        _sort_lits(sp, total)
        var ready = total
        while ready > 0 and sp[unsafe_offset=ready - 1] >> _USE_BITS >= safe:
            ready -= 1
        # Where each pattern's next literal is, from the back.
        self.next.resize(unsafe_uninit_length=ready)
        var np = self.next.unsafe_ptr()
        var pp = self.place.unsafe_ptr()
        for i in range(ready - 1, -1, -1):
            var s = sp[unsafe_offset=i]
            var u = s & ((1 << _USE_BITS) - 1)
            var id = Int(_get[DType.int32](uses, _U_BYTES * u))
            if _get[DType.int32](uses, _U_BYTES * u + 4) >> _U_FINISH != 0:
                continue
            np[unsafe_offset=i] = pp[unsafe_offset=id]
            pp[unsafe_offset=id] = s >> _USE_BITS
        for i in range(ready):
            var s = sp[unsafe_offset=i]
            var use = uses.unsafe_offset(
                _U_BYTES * (s & ((1 << _USE_BITS) - 1))
            )
            var id = Int(_get[DType.int32](use, 0))
            var size = Int(_get[DType.int32](use, 4))
            if size >> _U_FINISH != 0:
                var m = SetMatch(id, s >> _USE_BITS)
                comptime if G.EARLY:
                    if gate.offer(m):
                        continue
                push_report(out, m)
                continue
            pp[unsafe_offset=id] = -1
            comptime if G.EARLY:
                if self.done.unsafe_get(id) or not gate.wants(id):
                    continue
            ref run = self.runs.unsafe_get(id)
            var tables = blob.unsafe_offset(
                Int(_get[DType.int32](table_at, 4 * id))
            )
            var next = np[unsafe_offset=i]
            var more = next >= 0
            if not more:
                next = safe
            if _confirm_literal(
                tables,
                id,
                ip,
                n,
                s >> _USE_BITS,
                size,
                _jump_of(blob, use),
                next,
                more,
                all_threads.unsafe_offset(
                    Int(_get[DType.int32](tables, 4 * _C_STATE))
                ),
                run,
                gate,
                out,
            ):
                if gate.enough(out):
                    return True
                self.done.unsafe_get(id) = True
                run.alive = False
            elif run.alive and not run.listed:
                run.listed = True
                self.alive.append(id)
        # What waits, to the front.
        for i in range(ready, total):
            sp[unsafe_offset=i - ready] = sp[unsafe_offset=i]
        self.starts.shrink(total - ready)

        var kept = 0
        for k in range(len(self.alive)):
            var id = self.alive.unsafe_get(k)
            ref run = self.runs.unsafe_get(id)
            if not run.alive:
                run.listed = False
                continue
            var tables = blob.unsafe_offset(
                Int(_get[DType.int32](table_at, 4 * id))
            )
            if _run_on(
                tables,
                id,
                ip,
                n,
                safe,
                all_threads.unsafe_offset(
                    Int(_get[DType.int32](tables, 4 * _C_STATE))
                ),
                run,
                gate,
                out,
            ):
                if gate.enough(out):
                    return True
                self.done.unsafe_get(id) = True
                run.alive = False
            run.listed = run.alive
            if run.alive:
                self.alive.unsafe_get(kept) = id
                kept += 1
        self.alive.shrink(kept)
        return False


def _sort_lits[o: MutOrigin, //](p: Pointer[Int, o], n: Int):
    """Ascending. Literals come in the order of the windows they were found
    by, a few bytes off."""
    for i in range(1, n):
        var v = p[unsafe_offset=i]
        var j = i - 1
        while j >= 0 and p[unsafe_offset=j] > v:
            p[unsafe_offset=j + 1] = p[unsafe_offset=j]
            j -= 1
        p[unsafe_offset=j + 1] = v


struct RoseScan[shapes: IndexShapes, or_leave: Bool = False](Movable):
    """A scan of the Rose lane, a stretch at a time (`advance`)."""

    var index: _Static
    var blob: _Static
    var confirms: Optional[_Confirms]
    """Most inputs have nothing to confirm."""
    var first: IndexCursor
    var second: IndexCursor
    var work: Int
    """The patterns started so far, and what else cost as much."""
    var left: Bool
    """With `or_leave`: the text is full of literals. The caller has an engine
    that suits it better, and starts over with that (`_too_many`)."""
    var over: Bool

    @always_inline
    def __init__(out self, index: _Static, blob: _Static):
        self.index = index
        self.blob = blob
        self.confirms = None
        self.first = IndexCursor(0)
        self.second = IndexCursor(1)
        comptime if Self.shapes.count < 2:
            self.second.done = True
        self.work = 0
        self.left = False
        self.over = False

    @always_inline
    def advance[
        G: ReportGate, //
    ](
        mut self,
        input: Span[Byte, _],
        limit: Int,
        mut gate: G,
        mut out: List[SetMatch],
    ):
        """Search a little further than `limit` for literals and append the
        reports of the patterns around them. Nothing more to come once
        `over`: the input is done, or `gate` has enough, or `left`."""
        var n = len(input)
        var enough = 0
        comptime if Self.or_leave:
            enough = _too_many(min(max(limit, _TRIAL_ROUND), n), n)
            # Most candidates start no pattern, but so many are not cheap.
            self.first.most = 4 * enough
            self.second.most = self.first.most
        var stack = Array[Int, _FEW](uninitialized=True)
        var waits = List[Int]()
        if self.confirms:
            swap(waits, self.confirms.unsafe_value().starts)
        var starts = _Starts(
            self.blob, input, Pointer(to=gate), stack.unsafe_ptr(), waits^
        )
        while (
            not self.first.done
            and self.first.pos <= limit
            and not self.first.crowded
        ):
            lit_index_fill[Self.shapes.first](
                self.index, input, self.first, limit, starts
            )
        comptime if Self.shapes.count > 1:
            var split = starts.count
            while (
                not self.second.done
                and self.second.pos <= limit
                and not self.second.crowded
            ):
                lit_index_fill[Self.shapes.second](
                    self.index, input, self.second, limit, starts
                )
            if split > 0 and split < starts.count:
                # Two sorted halves: `_sort_lits` wants one.
                sort(Span(unsafe_ptr=starts.to, length=starts.count))
        var count = starts.count
        comptime if Self.or_leave:
            self.work += count + starts.looks // _LOOKS
            if self.first.crowded or self.second.crowded or self.work > enough:
                self.left = True
                self.over = True
                return
        var safe = Int.max
        if not self.first.done:
            safe = self.first.pos - 2 * ROSE_LEN
        if not self.second.done:
            safe = min(safe, self.second.pos - 2 * ROSE_LEN)
        safe = max(safe, 0)  # (The first stretch is a few bytes.)
        if (
            safe == Int.max
            and count <= _FEW
            and not self.confirms
            and n < _FEW_BYTES
        ):
            # All of a short input: no state to keep.
            if count > 0:
                _ = _confirm_few(self.blob, input, starts.to, count, gate, out)
                # `to` may point into its heap, and does not keep it.
                _ = starts^
        elif count > 0 or self.confirms:
            comptime if G.EARLY:
                if count <= _FEW and not self.confirms:
                    # Mostly the bytes searched so far say all there is to
                    # say about these: then there is no state yet.
                    var head = max(self.first.pos, self.second.pos)
                    head = min(n, head + 2 * ROSE_LEN + HEAD_MARGIN)
                    if head < min(n, _FEW_BYTES):
                        gate.only_until(head - HEAD_MARGIN)
                        var complete = _confirm_few(
                            self.blob, input[:head], starts.to, count, gate, out
                        )
                        self.over = gate.enough(out)
                        gate.only_until(Int.max)
                        if self.over or complete:
                            _ = starts^
                            return
                        for i in range(count):
                            starts.to[unsafe_offset=i] &= (1 << 48) - 1
            if len(starts.heap) == 0:
                starts.grow(0)
            if not self.confirms:
                self.confirms = _Confirms(self.blob)
            ref confirms = self.confirms.unsafe_value()
            swap(starts.heap, confirms.starts)
            confirms.starts.shrink(count)
            if confirms.take(self.blob, input, safe, gate, out):
                self.over = True
        comptime if G.EARLY:
            self.over = self.over or gate.enough(out)
        if safe == Int.max:
            self.over = True


@always_inline
def _scan_short[
    G: ReportGate, //, shapes: IndexShapes, or_leave: Bool
](
    index: _Static,
    blob: _Static,
    input: Span[Byte, _],
    mut gate: G,
    mut left: Bool,
    mut out: List[SetMatch],
) -> Bool:
    """`rose_scan_until` for an input that one look at its literals covers, a
    log line mostly: `RoseScan` in memory would take longer than the look.
    False, and nothing done, when there are too many of them."""
    var n = len(input)
    var stack = Array[Int, _FEW](uninitialized=True)
    var starts = _Starts(
        blob, input, Pointer(to=gate), stack.unsafe_ptr(), List[Int]()
    )
    var enough = _too_many(n, n)
    var crowded = False
    comptime for segment in range(min(shapes.count, 2)):
        var cur = IndexCursor(segment)
        comptime if or_leave:
            cur.most = 4 * enough
        while not cur.done and not cur.crowded:
            lit_index_fill[shapes.second if segment else shapes.first](
                index, input, cur, n, starts
            )
        crowded = crowded or cur.crowded
    var count = starts.count
    comptime if or_leave:
        if crowded or count + starts.looks // _LOOKS > enough:
            left = True
            return True
    if count > _FEW:
        return False
    if count > 0:
        _ = _confirm_few(blob, input, starts.to, count, gate, out)
        comptime if not G.EARLY:
            order_reports(out)
        # `to` may point into its heap, and does not keep it.
        _ = starts^
    return True


@always_inline
def rose_scan_until[
    G: ReportGate,
    //,
    shapes: IndexShapes,
    round: Int = _ROUND,
    or_leave: Bool = False,
](
    index: _Static,
    blob: _Static,
    input: Span[Byte, _],
    mut gate: G,
    mut left: Bool,
) -> List[SetMatch]:
    """Every report of the factored patterns, in contract order, or what is
    left once `gate` has enough. `left`: see `RoseScan`."""
    var out = List[SetMatch]()
    if len(input) <= min(round, _FIRST_ROUND if G.EARLY else _TRIAL_ROUND):
        if _scan_short[shapes, or_leave](index, blob, input, gate, left, out):
            return out^
    var scan = RoseScan[shapes, or_leave](index, blob)
    var limit = round
    comptime if G.EARLY:
        # What the first bytes start may do.
        scan.first.eager = True
        scan.second.eager = True
        scan.advance(input, 0, gate, out)
        limit = min(_FIRST_ROUND, round)
    elif or_leave:
        limit = min(_TRIAL_ROUND, round)
    while not scan.over:
        scan.advance(input, limit, gate, out)
        comptime if G.EARLY:
            limit = min(2 * limit, limit + round)
        elif or_leave:
            limit = min(4 * limit, limit + round)
        else:
            limit += round
    comptime if or_leave:
        if scan.left:
            left = True
            return List[SetMatch]()
    comptime if not G.EARLY:
        order_reports(out)
    return out^
