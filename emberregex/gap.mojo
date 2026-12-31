"""The gap prefilter: the start of a match looked for from what must
follow it.

`[a-z]+ing`, `(?m)^[ \\t]*#.*?coding[:=]` and `[a-z]+[0-9]` begin with
something that is everywhere, but every match runs through one part that
is not. `build_gap_plan` finds the states each match has to pass
(dominators of MATCH), takes the one whose bytes, with those behind it,
are rarest (the anchor, tested by a `Fingerprint` of its own) and collects
which bytes can stand between the start of a match and the anchor. So

- no anchor at or after `pos + min_off`: no match from `pos` on;
- the first one at L: no match starts before L - `max_off`, nor at or
  before the last byte ahead of L that the part before the anchor cannot
  contain. For `[a-z]+ing` that is where the word begins, for a `.*` the
  line.

Rust's reverse-suffix and reverse-inner searches walk a reverse automaton
from the literal, and have to fall back when the walks overlap. The byte
set gives a start that is only a lower bound, in one backward scan, is as
good where the text has such bytes often enough, and works for engines
without a reverse automaton."""

from .raw import Raw
from .nfa import NFA, NFAStateKind
from .fingerprint import (
    ByteBits,
    Fingerprint,
    _collect_offsets,
    _fingerprint_of,
    _state_set,
    bits_prob,
    fingerprint_find,
)
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    class_masks,
    rfind_in_class,
)

# Offsets behind the anchor's first byte that its fingerprint may use.
comptime GAP_SPAN = 24
# Anchors compared in full.
comptime GAP_TRIES = 4
# More estimated anchors per byte than this are no filter.
comptime GAP_MAX_DENSITY = 0.08
# Share of the bytes in text that end the search for a start, at least.
comptime GAP_MIN_OUTSIDE = 0.004
# What counts against an anchor that does not limit where a match starts.
comptime GAP_OPEN_COST = 1e6
# See `gap_part_absent`.
comptime GAP_ASK = 256
comptime GAP_ASK_REST = 512
# See `GapAt.credit`: at the start, and at most.
comptime GAP_CREDIT = 128
comptime GAP_CREDIT_MAX = 4096
# Bytes a walk goes on without its plan once the credit is spent: at first,
# and twice as many each time after (`GapAt.on`).
comptime GAP_WAIT = 2048
# Failed attempts from the second best kind of anchor before it is compared
# with the first (`GapAt.turn`).
comptime GAP_TRIAL = 2
# `GapAt.credit` of a walk that has not asked its plan yet.
comptime GAP_NOT_BEGUN = Int.max
# Longest bounded gap, in bytes, that is followed to its end, and the states
# that may be stepped for it.
comptime GAP_LEVELS = 256
comptime GAP_VISITS = 4096
# Alternations weighed as anchors, and what makes one the last resort of its
# kind, behind any other anchor that bounds the start (or does not). It stands
# behind that one as a rule, with more starts to try in front of it:
# `\w{4,20}\s+\d+\s*(?:kg|lb|oz)` has one ahead of a blank and a digit.
comptime GAP_SPLITS = 4
comptime GAP_SPLIT_COST = 1e3


@fieldwise_init
struct GapPlan(Copyable, Movable, TrivialRegisterPassable):
    """The plan, free of pointers."""

    var valid: Bool
    var fp: Fingerprint
    """The anchor, `lead` bytes ahead of it included: a hit at h is an
    anchor at h + lead."""
    var lead: Int
    """1, or 0 when a match can begin at the anchor."""
    var min_off: Int
    """A match has at least this many bytes ahead of the anchor..."""
    var max_off: Int
    """...and at most this many, or -1."""
    var inside: ByteBits
    """The bytes the part ahead of the anchor can contain..."""
    var near: ByteBits
    """...and those of its last stretch, when that is another set and tells
    more by itself: in `\\w+\\s+foo` a word and then blanks."""
    var bounded: Bool
    """`inside` leaves out bytes that text has."""
    var run: ByteBits
    """Of a gap that has one loop, of a single byte set, and is not
    `bounded`: the loop's bytes (`\\s+` in `\\w{9}\\s+(?s:.){0,99}foo`)..."""
    var ahead: Int
    """...the most bytes ahead of the loop..."""
    var behind: Int
    """...and between it and the anchor, or -1 for a gap of another kind."""

    def __init__(out self):
        self = Self(
            False,
            Fingerprint(),
            1,
            0,
            -1,
            ByteBits(~UInt64(0)),
            ByteBits(0),
            False,
            ByteBits(0),
            0,
            -1,
        )

    def narrows(self) -> Bool:
        """An anchor says from where on a match can begin."""
        return self.bounded or self.max_off >= 0 or self.behind >= 0


@fieldwise_init
struct GapPlans(Copyable, Movable, TrivialRegisterPassable):
    """The pattern's best anchor and the second best, or an invalid one. A
    scan whose attempts from the one keep failing goes over to the other
    (`GapAt.failed`): lines that look right and lack one part."""

    var first: GapPlan
    var other: GapPlan


struct _Stretch(Copyable, Movable, TrivialRegisterPassable):
    """See `build_gap_plan`: from place `start` on, the bytes the states
    consume, and those with what is in front of them."""

    var start: Int
    var set: ByteBits
    var upto: ByteBits

    @always_inline
    def __init__(out self, start: Int, set: ByteBits, upto: ByteBits):
        self.start = start
        self.set = set
        self.upto = upto

    def take(mut self, more: ByteBits):
        self.set |= more
        self.upto |= more


comptime GAP_WAYS = 4


struct _Ways(Copyable, Movable):
    """The ways to read what lies ahead of an anchor: way 0 as one set
    (`far[0]`), way t as bytes of `near[t]` behind bytes of `far[t]`."""

    var n: Int
    var near: Array[ByteBits, GAP_WAYS]
    var far: Array[ByteBits, GAP_WAYS]

    def __init__(out self):
        self.n = 1
        self.near = Array[ByteBits, GAP_WAYS](fill=ByteBits(0))
        self.far = Array[ByteBits, GAP_WAYS](fill=ByteBits(0))

    def __init__[o: MutOrigin](out self, part: Raw[_Stretch, o], parts: Int):
        self = Self()
        assert parts > 0, "an anchor with nothing ahead of it"
        var all = part[unsafe_offset=parts - 1].upto
        self.far[0] = all
        var tail = ByteBits(0)
        var i = parts - 1
        while i > 0 and self.n < GAP_WAYS:
            var more = tail | part[unsafe_offset=i].set
            i -= 1
            if more.eq(tail).reduce_and():
                continue
            tail = more
            if tail.eq(all).reduce_and():
                break
            self.near[self.n] = tail
            self.far[self.n] = part[unsafe_offset=i].upto
            self.n += 1

    def outside(self, t: Int) -> Float64:
        """The share of the bytes in text that end the way back: one over
        the bytes it is expected to go over."""
        var o = bits_prob(~self.far[t])
        if t == 0:
            return o
        var o2 = bits_prob(~self.near[t])
        return o * o2 / max(o + o2, 1e-9)


def build_gap_plan(
    nfa: NFA,
    cyclic: List[Bool],
    enabled: Bool,
    taken: Int = -1,
    absent: Bool = False,
    past: Int = 1,
) -> GapPlan:
    """Comptime: the first of `build_gap_plans`."""
    return build_gap_plans(nfa, cyclic, enabled, taken, absent, past).first


def build_gap_plans(
    nfa: NFA,
    cyclic: List[Bool],
    enabled: Bool,
    taken: Int = -1,
    absent: Bool = False,
    past: Int = 1,
) -> GapPlans:
    """Comptime: the pattern's gap plan, or an invalid one: when no state
    that every match passes, other than the first, is rare enough. `taken`:
    a byte another scan looks for already, whose state is no anchor.
    `absent`: the plan is for `gap_part_absent`, which does not ask where a
    match starts, and without `taken` only for a part of several bytes: one
    byte is what the required byte is for. `past`: the anchor has at least this many bytes ahead of
    it."""
    var plans = GapPlans(GapPlan(), GapPlan())
    var n = len(nfa.states)
    if not enabled or not HAS_FAST_BYTE_SHUFFLE or n == 0:
        return plans
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())

    # A path from the start to MATCH with as few bytes as possible:
    # breadth first over the bytes, depth first over what takes none.
    var parent_l = List[Int](unsafe_uninit_length=n + 1)
    var parent = Raw(parent_l.unsafe_ptr())
    var level_l = List[Int](unsafe_uninit_length=n + 1)
    var level = Raw(level_l.unsafe_ptr())
    for i in range(n):
        parent[unsafe_offset=i] = -2
    var stack_l = List[Int](unsafe_uninit_length=4 * n + 4)
    var stack = Raw(stack_l.unsafe_ptr())
    var queue_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var queue = Raw(queue_l.unsafe_ptr())
    var q_from_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var q_from = Raw(q_from_l.unsafe_ptr())
    var from_l = List[Int](unsafe_uninit_length=4 * n + 4)
    var frm = Raw(from_l.unsafe_ptr())
    var head = 0
    var tail = 1
    queue[unsafe_offset=0] = nfa.start
    q_from[unsafe_offset=0] = -1
    var goal = -1
    while head < tail and goal < 0:
        var q0 = q_from[unsafe_offset=head]
        var lv = 0 if q0 < 0 else level[unsafe_offset=q0] + 1
        var top = 1
        stack[unsafe_offset=0] = queue[unsafe_offset=head]
        frm[unsafe_offset=0] = q0
        head += 1
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0 or s >= n or parent[unsafe_offset=s] != -2:
                continue
            parent[unsafe_offset=s] = frm[unsafe_offset=top]
            level[unsafe_offset=s] = lv
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .char | .charset | .any:
                    queue[unsafe_offset=tail] = st.out1
                    q_from[unsafe_offset=tail] = s
                    tail += 1
                case .match:
                    goal = s
                    break
                case .split:
                    stack[unsafe_offset=top] = st.out2
                    frm[unsafe_offset=top] = s
                    stack[unsafe_offset=top + 1] = st.out1
                    frm[unsafe_offset=top + 1] = s
                    top += 2
                case _:
                    stack[unsafe_offset=top] = st.out1
                    frm[unsafe_offset=top] = s
                    top += 1
    assert goal >= 0, "no way to a match"
    # The path front to back, and each state's place on it.
    var place_l = List[Int](unsafe_uninit_length=n + 1)
    var place = Raw(place_l.unsafe_ptr())
    for i in range(n):
        place[unsafe_offset=i] = -1
    var path = queue_l^
    var pp = Raw(path.unsafe_ptr())
    var k = 0
    var at = goal
    while at >= 0:
        pp[unsafe_offset=k] = at
        k += 1
        at = parent[unsafe_offset=at]
    for i in range(k // 2):
        var t = pp[unsafe_offset=i]
        pp[unsafe_offset=i] = pp[unsafe_offset=k - 1 - i]
        pp[unsafe_offset=k - 1 - i] = t
    for i in range(k):
        place[unsafe_offset=pp[unsafe_offset=i]] = i

    # Every state between: what is reached from the path before place i
    # without passing it. When nothing gets beyond i, place i is on every
    # path. What those states consume is kept in stretches (a stack): the
    # places the states were first met from, those between which there is a
    # way back in one. No path returns to a stretch it has left.
    var seen_l = List[Int](unsafe_uninit_length=n + 1)
    var seen = Raw(seen_l.unsafe_ptr())
    for i in range(n):
        seen[unsafe_offset=i] = -1
    var far = 0
    var part_l = List[_Stretch](unsafe_uninit_length=k + 1)
    var part = Raw(part_l.unsafe_ptr())
    var parts = 0
    var loops = False
    var best_l = List[Int](unsafe_uninit_length=GAP_TRIES)
    var best = Raw(best_l.unsafe_ptr())
    var best_p = SIMD[DType.float64, 4](1e30)
    var best_ways = List[_Ways](unsafe_uninit_length=GAP_TRIES)
    var best_loops = SIMD[DType.bool, 4](fill=False)
    var found = 0
    # The chain the walk is in: anchors that follow each other byte for
    # byte, which the fingerprint of the first one tests together. It is
    # worth what its two rarest sets are.
    var chain = 0
    var chain_at = -1
    var chain_low = SIMD[DType.float64, 2](1.0)
    var chain_ways = _Ways()
    var chain_loops = False
    # Consuming states met since the last anchor, itself included.
    var met = 0
    var splits = 0

    @always_inline
    def close() {
        mut best_p,
        mut best_loops,
        mut best_ways,
        mut found,
        mut chain,
        imm,
    } -> None:
        """Keeps the chain if it is one of the best."""
        if chain == 0:
            return
        var short = absent and taken < 0 and chain < 2
        chain = 0
        if short:
            return
        var worst = 0
        if found < GAP_TRIES:
            worst = found
            found += 1
        else:
            for j in range(1, GAP_TRIES):
                if best_p[j] > best_p[worst]:
                    worst = j
        # (The second set's share is an estimate: no less than 0.05.)
        var p = chain_low[0] * max(chain_low[1], 0.05)
        if p < best_p[worst]:
            best[unsafe_offset=worst] = chain_at
            best_p[worst] = p
            Raw(best_ways.unsafe_ptr())[unsafe_offset=worst] = chain_ways.copy()
            best_loops[worst] = chain_loops

    for i in range(k - 1):
        var v = pp[unsafe_offset=i]
        if sp[unsafe_offset=v].kind.is_consuming():
            if far > i or met != 1 or chain == GAP_SPAN:
                close()
            if (
                far <= i
                and (
                    level[unsafe_offset=v] >= past
                    or (not absent and _has_bytes(part, parts))
                )
                and not (
                    sp[unsafe_offset=v].kind == NFAStateKind.char
                    and Int(sp[unsafe_offset=v].char_value) == taken
                )
            ):
                var p = bits_prob(_state_set(nfa, v))
                if chain == 0:
                    chain_at = v
                    chain_low = SIMD[DType.float64, 2](1.0)
                    chain_ways = _Ways(part, parts)
                    chain_loops = loops
                chain += 1
                if p < chain_low[0]:
                    chain_low[1] = chain_low[0]
                    chain_low[0] = p
                elif p < chain_low[1]:
                    chain_low[1] = p
            else:
                close()
            met = 0
        elif (
            sp[unsafe_offset=v].kind == NFAStateKind.split
            and far <= i
            and not absent
            and splits < GAP_SPLITS
            and not cyc[unsafe_offset=v]
            and (level[unsafe_offset=v] >= past or _has_bytes(part, parts))
        ):
            # `(?:Tom|Finn)`: no state of it is on every path, but the byte
            # sets of its branches say as much as a literal's.
            close()
            var offs = _collect_offsets(nfa, v, ByteBits(0), GAP_SPAN)
            if offs.ok and offs.branches > 1:
                splits += 1
                chain_low = SIMD[DType.float64, 2](
                    _fingerprint_of(offs, False, 1, 1.0).density, 1.0
                )
                chain_at = v
                chain_ways = _Ways(part, parts)
                chain_loops = loops
                chain = 1
                close()
        # From here on, past the state.
        part[unsafe_offset=parts] = _Stretch(
            i,
            ByteBits(0),
            part[unsafe_offset=parts - 1].upto if parts > 0 else ByteBits(0),
        )
        parts += 1
        var top = 1
        stack[unsafe_offset=0] = v
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0 or s >= n:
                continue
            var pl = place[unsafe_offset=s]
            if pl > i:
                far = max(far, pl)
                continue
            if seen[unsafe_offset=s] >= 0:
                # A way back into a loop ends a chain.
                met += 1
                while (
                    part[unsafe_offset=parts - 1].start > seen[unsafe_offset=s]
                ):
                    parts -= 1
                    part[unsafe_offset=parts - 1].take(
                        part[unsafe_offset=parts].set
                    )
                continue
            seen[unsafe_offset=s] = i
            loops = loops or cyc[unsafe_offset=s]
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .match:
                    # There is one, and it ends the path.
                    pass
                case .char | .charset | .any:
                    part[unsafe_offset=parts - 1].take(_state_set(nfa, s))
                    met += 1
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case .split:
                    stack[unsafe_offset=top] = st.out2
                    stack[unsafe_offset=top + 1] = st.out1
                    top += 2
                case .backref:
                    part[unsafe_offset=parts - 1].take(ByteBits(~UInt64(0)))
                    loops = True
                    met = 2
                    stack[unsafe_offset=top] = st.out1
                    top += 1
                case _:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
    close()

    var full = SIMD[DType.float64, 4](1e30)
    var costs = SIMD[DType.float64, 4](1e30)
    var lengths = SIMD[DType.int, 4](0)
    var way = SIMD[DType.int, 4](0)
    var out = SIMD[DType.float64, 4](0.0)
    for j in range(found):
        var fp = _fingerprint_of(
            _collect_offsets(nfa, best[unsafe_offset=j], ByteBits(0), GAP_SPAN),
            False,
            1,
            1.0,
        )
        assert fp.valid, "a consuming state without a byte"
        # An anchor that leaves the start open only says that there is no
        # match, or none yet: every start up to it has to be tried.
        var cost = fp.full
        if not absent:
            ref ways = Raw(best_ways.unsafe_ptr())[unsafe_offset=j]
            for t in range(ways.n):
                var o = ways.outside(t)
                if o > out[j]:
                    out[j] = o
                    way[j] = t
            if best_loops[j] and out[j] <= GAP_MIN_OUTSIDE:
                cost *= GAP_OPEN_COST
            if (
                sp[unsafe_offset=best[unsafe_offset=j]].kind
                == NFAStateKind.split
            ):
                cost *= GAP_SPLIT_COST
        full[j] = fp.full
        costs[j] = cost
        lengths[j] = fp.last() + 1

    @always_inline
    def fill(mut plan: GapPlan, j: Int) {imm} -> None:
        """The plan of the anchor `j`."""
        var v = best[unsafe_offset=j]
        plan.lead = 1 if level[unsafe_offset=v] > 0 else 0
        plan.fp = _fingerprint_of(
            _collect_offsets(
                nfa,
                v,
                _bytes_before(nfa, v) if plan.lead > 0 else ByteBits(0),
                GAP_SPAN,
            ),
            False,
            2,
            GAP_MAX_DENSITY,
        )
        if not plan.fp.valid or (absent and taken < 0 and plan.fp.n < 2):
            return
        plan.valid = True
        plan.min_off = level[unsafe_offset=v]
        ref ways = Raw(best_ways.unsafe_ptr())[unsafe_offset=j]
        plan.inside = ways.far[way[j]]
        if way[j] != 0:
            plan.near = ways.near[way[j]]
        plan.max_off = -1 if best_loops[j] else _longest_gap(nfa, nfa.start, v)
        plan.bounded = out[j] > GAP_MIN_OUTSIDE
        if best_loops[j] and not plan.bounded and not absent:
            _one_loop_gap(nfa, cyc, v, plan)

    # The cheapest that is a filter: `(\\w)\\w* \\1\\w*mes` has a blank, too.
    var chosen = 0
    while not plans.first.valid:
        chosen = 0
        for j in range(1, found):
            if costs[j] < costs[chosen]:
                chosen = j
        if found == 0 or costs[chosen] >= 1e30:
            return plans
        costs[chosen] = 1e30
        fill(plans.first, chosen)
    if absent:
        return plans
    # The other: the best of those that share no byte with it.
    var second = -1
    var from_ = plans.first.min_off
    for j in range(found):
        var lv = level[unsafe_offset=best[unsafe_offset=j]]
        if (
            lv >= from_ + Int(lengths[chosen]) or lv + Int(lengths[j]) <= from_
        ) and (second < 0 or full[j] < full[second]):
            second = j
    if second >= 0:
        fill(plans.other, second)
    return plans


def _has_bytes[o: MutOrigin](part: Raw[_Stretch, o], parts: Int) -> Bool:
    """Comptime: some byte may stand ahead of the place the walk is at."""
    return parts > 0 and part[unsafe_offset=parts - 1].upto.ne(0).reduce_or()


def _one_loop_gap[
    o: Origin
](nfa: NFA, cyc: Raw[Bool, o], v: Int, mut plan: GapPlan):
    """Comptime: `plan.run`, `.ahead` and `.behind`, when what is ahead of
    the anchor `v` has one loop, over one consuming state, and no way leads
    round it: `(?:.{1,3}\\s+|.{40})foo` begins where its second arm says."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    # 1: seen, 2: seen on a way that has not come by the loop.
    var seen_l = List[UInt8](fill=0, length=n)
    var seen = Raw(seen_l.unsafe_ptr())
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stack = Raw(stack_l.unsafe_ptr())
    var top = 1
    stack[unsafe_offset=0] = nfa.start
    var loop = -1
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s < 0 or s >= n or s == v or seen[unsafe_offset=s] != 0:
            continue
        seen[unsafe_offset=s] = 1
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                if cyc[unsafe_offset=s]:
                    if loop >= 0:
                        return
                    loop = s
                stack[unsafe_offset=top] = st.out2
                stack[unsafe_offset=top + 1] = st.out1
                top += 2
            case .match | .backref:
                return
            case _:
                stack[unsafe_offset=top] = st.out1
                top += 1
    if loop < 0:
        return
    top = 1
    stack[unsafe_offset=0] = nfa.start
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s == v:
            return
        if s < 0 or s >= n or s == loop or seen[unsafe_offset=s] == 2:
            continue
        seen[unsafe_offset=s] = 2
        ref st = sp[unsafe_offset=s]
        if st.kind == NFAStateKind.split:
            stack[unsafe_offset=top] = st.out2
            top += 1
        stack[unsafe_offset=top] = st.out1
        top += 1
    ref lp = sp[unsafe_offset=loop]
    var body = lp.out1
    var exit = lp.out2
    if body < 0 or not (
        sp[unsafe_offset=body].kind.is_consuming()
        and sp[unsafe_offset=body].out1 == loop
    ):
        swap(body, exit)
        if body < 0 or not (
            sp[unsafe_offset=body].kind.is_consuming()
            and sp[unsafe_offset=body].out1 == loop
        ):
            return
    var ahead = max(
        _longest_gap(nfa, nfa.start, body, loop),
        _longest_gap(nfa, nfa.start, loop, body),
    )
    var behind = _longest_gap(nfa, exit, v)
    if ahead < 0 or behind < 0:
        return
    plan.run = _state_set(nfa, body)
    plan.ahead = ahead
    plan.behind = behind


def _bytes_before(nfa: NFA, v: Int) -> ByteBits:
    """Comptime: the bytes that can stand right ahead of state `v`."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var leads_l = List[Bool](unsafe_uninit_length=n + 1)
    var leads = Raw(leads_l.unsafe_ptr())
    for i in range(n):
        leads[unsafe_offset=i] = i == v
    # Thompson's states are numbered inside out, so that a pass or two
    # settles which of them reach `v` without a byte.
    var again = True
    while again:
        again = False
        for i in range(n - 1, -1, -1):
            if leads[unsafe_offset=i]:
                continue
            ref st = sp[unsafe_offset=i]
            var o = st.out1
            var yes = False
            match st.kind:
                case .char | .charset | .any | .match:
                    pass
                case .split:
                    var o2 = st.out2
                    yes = (o >= 0 and o < n and leads[unsafe_offset=o]) or (
                        o2 >= 0 and o2 < n and leads[unsafe_offset=o2]
                    )
                case _:
                    yes = o >= 0 and o < n and leads[unsafe_offset=o]
            if yes:
                leads[unsafe_offset=i] = True
                again = True
    var out = ByteBits(0)
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .char | .charset | .any:
                var o = st.out1
                if o >= 0 and o < n and leads[unsafe_offset=o]:
                    out |= _state_set(nfa, i)
            case .backref:
                if leads[unsafe_offset=i]:
                    return ByteBits(~UInt64(0))
            case _:
                pass
    return out


def _longest_gap(nfa: NFA, frm: Int, v: Int, never: Int = -1) -> Int:
    """Comptime: the most bytes a path from `frm` to `v` takes that does not
    pass `never`, or -1: there is none, or one of more than GAP_LEVELS. No
    loop is on the way."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var stamp_l = List[Int](unsafe_uninit_length=n + 1)
    var stamp = Raw(stamp_l.unsafe_ptr())
    for i in range(n):
        stamp[unsafe_offset=i] = -1
    # What the current level starts from, on top of what the next one does.
    var work_l = List[Int](unsafe_uninit_length=4 * n + 4)
    var stack = Raw(work_l.unsafe_ptr())
    var next_l = List[Int](unsafe_uninit_length=n + 1)
    var nxt = Raw(next_l.unsafe_ptr())
    var longest = -1
    var top = 1
    var visits = 0
    stack[unsafe_offset=0] = frm
    for lv in range(GAP_LEVELS + 1):
        var count = 0
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s == v:
                longest = lv
                continue
            if s < 0 or s >= n or s == never or stamp[unsafe_offset=s] == lv:
                continue
            visits += 1
            stamp[unsafe_offset=s] = lv
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .char | .charset | .any:
                    nxt[unsafe_offset=count] = st.out1
                    count += 1
                case .match:
                    pass
                case .split:
                    stack[unsafe_offset=top] = st.out2
                    stack[unsafe_offset=top + 1] = st.out1
                    top += 2
                case _:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
        if count == 0:
            return longest
        if visits > GAP_VISITS:
            return -1
        for i in range(count):
            stack[unsafe_offset=i] = nxt[unsafe_offset=i]
        top = count
    return -1


# --- The scan ---------------------------------------------------------------


struct GapAt(TrivialRegisterPassable):
    """The anchor a scan is at, kept from one call to the next: the part
    between a start and its anchor is then looked at once, however many
    starts are tried there."""

    var anchor: Int
    var lo: Int
    """No match that begins behind the caller's position begins before."""
    var ask: Int
    """See `gap_part_absent`."""
    var asked: Bool
    """`Regex._ask_required` has had its turn in this walk."""
    var seen: Bool
    """What every match contains is there: asked for, or in a match."""
    var credit: Int
    """Whether the candidates of a fingerprint or a gap plan still pay, in
    steps of the scan without them: a scan earns the bytes it skips and
    pays for each candidate and what it leads to (`earn`). Below 0 the
    walk goes on without them: where every other word is a candidate it is
    then as fast as it was before. Some lanes ask again further on (`on`)."""
    var again: Int
    """The position where they do."""
    var wait: Int
    """How many bytes further on they do the time after that."""
    var rate: Int
    """What a skipped byte earns under `(?m)^`, once that is known
    (`Regex._line_rate`), or -1."""

    var masks: Bool
    """The candidates come from bit_starts.mojo, behind a fingerprint whose
    own were too many."""

    var near: Int
    """Whether the first candidate behind the last match is the next one
    (`Regex._plan_near`): 0 to be asked, 1 tried, 2 not any more."""
    var near_skip: Int
    """Matches still to pass without that question, which costs one attempt
    where they lie far apart: `near_backoff` of them behind each that it
    did not find, up to 63, and half as many behind each that it did."""
    var near_backoff: Int
    var known: Int
    """What every match contains was seen here, or looked for from here on
    (`Regex._ask_again`)."""
    var second: Bool
    """The anchors looked for are those of `GapPlans.other`."""
    var fails: Int
    """Failed attempts from this kind of anchor (`turn`)..."""
    var since: Int
    """...from this position on..."""
    var other_way: Int
    """...and the bytes one of them led on with the other kind."""
    var turns: Int
    """So many of them, and the other kind is tried..."""
    var next_turns: Int
    """...and so many after that."""
    var trial: Bool
    """The kind looked for is on trial."""
    var end_open: Bool
    """The walk from the end of the input (end_anchor.mojo) has not run into
    its limit."""

    @always_inline
    def __init__(out self, tracks: Bool = True, later: Bool = False):
        """`tracks`: the pattern has a plan that uses this; nothing is
        written otherwise. `later`: `begin` is called before anything but
        `credit`, or `end_open`, is read."""
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))
        if not tracks:
            return
        self.near = 0
        self.near_skip = 0
        self.near_backoff = 0
        self.seen = False
        self.known = -1
        self.end_open = True
        self.credit = GAP_NOT_BEGUN
        if not later:
            self.begin()

    @always_inline
    def begin(mut self):
        """The rest of the set-up, once per walk: a short text, on which the
        plan is not asked, does not pay for it."""
        if self.credit != GAP_NOT_BEGUN:
            return
        self.anchor = -1
        self.lo = 0
        self.ask = GAP_ASK
        self.asked = False
        self.credit = GAP_CREDIT
        self.again = 0
        self.wait = GAP_WAIT
        self.rate = -1
        self.masks = False
        self.second = False
        self.fails = 0
        self.since = -1
        self.turns = 1
        self.next_turns = 16
        self.trial = False

    @always_inline
    def turn(mut self, pos: Int):
        """An attempt from an anchor has failed, and the scan goes on at
        `pos`: is it time to look for the other kind of anchor? Behind the
        second failure it is, and what is left of the text is read for that one
        once if it is not there. The kind whose failures lie further apart
        stays until the next trial, twice as many failures on as the last."""
        if self.since < 0:
            self.since = pos
            return
        self.fails += 1
        if self.fails < self.turns:
            return
        var way = (pos - self.since) // self.fails
        self.fails = 0
        self.since = pos
        self.trial = not self.trial
        if self.trial:
            self.turns = GAP_TRIAL
        else:
            self.turns = self.next_turns
            self.next_turns *= 2
            if way >= self.other_way:
                return
        self.other_way = way
        self.second = not self.second
        self.anchor = -1
        self.credit = max(self.credit, GAP_CREDIT)

    @always_inline
    def earn(mut self, skipped: Int, cost: Int):
        if self.credit >= 0:
            self.credit = min(self.credit + skipped - cost, GAP_CREDIT_MAX)
            if self.credit == GAP_CREDIT_MAX:
                self.wait = GAP_WAIT

    @always_inline
    def pause(mut self, pos: Int):
        """The credit was spent at `pos`. The candidates that cost it may
        stand close together, in one table of a long text: the plan gets
        another GAP_CREDIT behind `wait` bytes, which doubles while the plan
        does not fill it, so all these together cost next to nothing."""
        self.credit = -1
        self.again = pos + self.wait
        self.wait *= 2

    @always_inline
    def stop(mut self):
        """The walk goes on without the plan, for good."""
        self.credit = -1
        self.again = Int.max

    @always_inline
    def on(mut self, pos: Int) -> Bool:
        """Is the plan asked at `pos`?"""
        if self.credit >= 0:
            return True
        if pos < self.again:
            return False
        self.credit = GAP_CREDIT
        return True

    @always_inline
    def near_now(mut self) -> Bool:
        """Is it time to look right behind the last match?"""
        if self.near != 0:
            if self.near == 1:
                self.near = 2
                self.near_backoff = min(2 * self.near_backoff + 1, 63)
                self.near_skip = self.near_backoff
            return False
        if self.near_skip != 0:
            self.near_skip -= 1
            self.near = 2
            return False
        return True

    @always_inline
    def matched(mut self):
        if self.near == 1:
            self.near_backoff >>= 1
        self.near = 0


@always_inline
def gap_seek[
    origin: Origin, //, plan: GapPlan
](input: Span[Byte, origin], pos: Int, mut at: GapAt) -> Int:
    """The first position >= `pos` where the gap plan lets a match begin,
    or -1; -2, with the credit spent, when the anchors fail their own check
    too often to be a filter. `at` belongs to the scan, whose positions only
    grow."""
    if at.anchor < pos + plan.min_off:
        var h = fingerprint_find[fp=plan.fp, concede=True](
            input, pos + plan.min_off - plan.lead
        )
        if h < -1:
            at.credit = -1
            return -2
        if h < 0:
            return -1
        at.anchor = h + plan.lead
        at.lo = pos
        comptime if plan.max_off >= 0:
            at.lo = max(at.lo, at.anchor - plan.max_off)
        comptime if plan.bounded:
            var from_ = at.anchor
            comptime if plan.near.ne(0).reduce_or():
                comptime nm = class_masks(~plan.near)
                from_ = rfind_in_class[kind=nm[0], t0=nm[1], t1=nm[2]](
                    input, from_, at.lo
                )
            comptime km = class_masks(~plan.inside)
            at.lo = rfind_in_class[kind=km[0], t0=km[1], t1=km[2]](
                input, from_, at.lo
            )
        elif plan.behind >= 0:
            # The loop ends within `behind` bytes of the anchor, and the
            # match begins at most `ahead` bytes ahead of the loop.
            comptime rm = class_masks(~plan.run)
            if at.anchor - plan.behind > at.lo:
                at.lo = max(
                    at.lo,
                    rfind_in_class[kind=rm[0], t0=rm[1], t1=rm[2]](
                        input, at.anchor - plan.behind, at.lo
                    )
                    - plan.ahead,
                )
    return max(pos, at.lo)


@always_inline
def gap_part_absent[
    origin: Origin, //, plan: GapPlan
](input: Span[Byte, origin], pos: Int, mut at: GapAt) -> Bool:
    """For a pattern whose candidates come from another scan: True when the
    anchor that every match beginning at or after `pos` contains is not in
    the input any more. Asked while the scan is past the last anchor found
    and past `at.lo`, and with GAP_ASK_REST bytes or more to go, so that a
    match that is close does not wait for it: all these scans of a walk
    together read the input once. Each answer that the part is there moves
    `at.lo` twice as far on as the one before, from GAP_ASK bytes: where
    every candidate matches, asking costs next to nothing."""
    var h = fingerprint_find[fp=plan.fp, concede=True](
        input, pos + plan.min_off - 1
    )
    if h < -1:
        # No way to tell: not asked again.
        at.lo = Int.max
        return False
    at.anchor = h + 1
    at.lo = pos + at.ask
    at.ask *= 2
    return h < 0
