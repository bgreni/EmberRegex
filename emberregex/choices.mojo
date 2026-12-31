"""What the next byte decides: comptime analyses that let the specialized
backtracker (backtrack.mojo) run a pattern without choice points.

A backtracker tries an alternative, and what is behind it, and comes back for
the next one. Where at most one alternative can lead to a match, given the
byte that comes next, there is nothing to come back for, and some things
follow that this module finds out, once per pattern:

- an alternation picks its arm and is done with it. The arms then need not
  walk the rest of the pattern themselves, each its own copy of it: they are
  walked up to the state where they meet (`join`), and the walk goes on there,
  once;
- a loop with any body becomes a loop (`CH_LOOP`): its body is walked up to
  the loop's own SPLIT, and the walk starts over from where that ended. The
  recursion per iteration, its frames and the stack guard go;
- where two arms can go on at the same byte, but each has one way to the state
  where they meet, a walk without a budget still walks what is behind it in one
  place, for the one arm and then for the other (`CH_TRIES`);
- a SAVE no alternative can be tried behind writes its slot and is done
  (`CH_COMMIT`): there is nobody to put the old value back for.

All of it rests on one table, `SbtChoices.search` / `.pinned`: for every state,
the bytes at which a walk from that state can still lead to a match of the
whole pattern. It reads through everything of zero width, MATCH included, which
`first_byte_bitmap_of` has to give up on.
"""

from std.memory import bitcast

from .raw import Raw, filled, max, min, range
from .ast import AnchorKind
from .charset import BITMAP_WIDTH
from .constants import CHAR_CR, CHAR_NEWLINE
from .nfa import NFA, NFAStateKind
from .fingerprint import bits_prob
from .optimize import _state_bytes, loop_body_bitmap
from .simd_kernels import ByteBits


comptime _Set = SIMD[DType.uint8, BITMAP_WIDTH]

comptime CH_AT_END = 1 << 0
"""The state can lead to a match without taking another byte."""
comptime CH_SURE = 1 << 1
"""A walk for a match with no end pin cannot fail from this state."""
comptime CH_EXCL_SEARCH = 1 << 2
"""A general SPLIT: at most one of its arms can lead to a match, at any
position, in a walk with no end pin."""
comptime CH_EXCL_PINNED = 1 << 3
"""The same in a walk pinned to an end."""
comptime CH_LOOP = 1 << 4
"""A general loop that can be walked as one (see `_loop_ok`)."""
comptime CH_PIN_LOOP = 1 << 7
"""The same in a walk pinned to an end only: `(?:(a)|b)+\\b`, whose exit
without a pin may be in front of any byte."""
comptime CH_SAVES = 1 << 5
"""A CH_LOOP's body, or an arm in front of `join`, writes a slot
(`SbtChoices.kept`)."""
comptime CH_COMMIT = 1 << 6
"""No alternative is tried after a walk from this state has failed."""

comptime CH_OWN_SEARCH = 1 << 8
"""A greedy single-byte loop that gives nothing back, though what is behind it
may take the bytes it took: only its own body does, as in `(?:(\\d+)|;)+`. A
second run would end where this one did."""
comptime CH_OWN_PINNED = 1 << 9
"""The same in a walk pinned to an end."""

comptime CH_TRIES = 1 << 10
"""A general SPLIT on no cycle both of whose arms can lead to a match at the
same byte, but each with one way to the state where they meet (`join`). A walk
that is free tries the one and then the other as far as that, and what is behind
it stands in the code once."""

# `lead_run`: how often its set may grow, and the states it looks at.
comptime LEAD_RUN_TRIES = 3
comptime LEAD_RUN_STATES = 64
# States a walk over a loop's body, or over the arms of an alternation, may
# visit before the shape is left to the general code.
comptime CH_REGION_MAX = 128
comptime KEPT_BITS = 30
# Rounds the table may take to settle. One that needs more says nothing.
comptime _ROUNDS_MAX = 12


struct SbtChoices(Movable):
    """The answers of `sbt_choices`, one entry per state."""

    var search: List[_Set]
    """Bytes at which a walk from the state can lead to a match, where there
    is a byte: a superset. For walks without an end pin."""
    var pinned: List[_Set]
    """The same for a walk pinned to an end, at positions in front of it: at
    the end itself CH_AT_END answers."""
    var flags: List[Int]
    """`CH_*` bits."""
    var join: List[Int]
    """A general SPLIT whose arms are walked up to the state they meet at:
    that state. -1 for every other one. With CH_TRIES only a free walk
    does it."""
    var enters: List[Int]
    """A state that is the first of the body of CH_LOOPs or CH_PIN_LOOPs, as in
    `(?:ab)+`, whose first pass begins behind the SPLIT: the outermost of
    them."""
    var inner: List[Int]
    """The SPLIT of such a loop: the next one inside it with the same first state."""
    var body: List[Int]
    """A SPLIT the walker takes a decision at: the body of its single-byte
    loop, or -1 when it is no such loop. Any other state has -2, a no-op
    SPLIT too, and a join (`NFAState.join_state`), whose way on is known when
    it is reached."""
    var kept: List[Int]
    """With CH_SAVES: the slots written there, as bits, the last one of which
    (`KEPT_BITS`) stands for every slot from its number on."""
    var decisions: List[Int]
    """The states with a `body` other than -2, the last one first."""
    var plain: Bool
    """No lookaround, backreference or atomic group."""
    var segments: Bool
    """Some state has CH_LOOP, CH_PIN_LOOP or a `join`."""
    var one_way: Bool
    """In a walk pinned to an end at most one way on can lead to a match, at
    every state and position: it goes over the input once."""
    var single: Bool
    """`one_way`, whatever the number of arms."""
    var one_loop: Bool
    """The same as `one_way` but for one counted single-byte repetition
    (`\\d{1,3}\\d{3}`): no more ways than it has counts."""
    var meet: List[Int]
    """`_meeting_points`, if somebody has asked."""
    var settled: Bool
    """In a walk with no end pin no way is tried again behind a state that it
    shares with another one: such a walk goes over the input once as well."""

    def __init__(out self, n: Int):
        self.search = List[_Set](unsafe_uninit_length=n + 1)
        self.pinned = List[_Set](unsafe_uninit_length=n + 1)
        self.flags = List[Int](unsafe_uninit_length=n + 1)
        self.join = List[Int](unsafe_uninit_length=n + 1)
        self.enters = List[Int](unsafe_uninit_length=n + 1)
        self.inner = List[Int](unsafe_uninit_length=n + 1)
        self.body = List[Int](unsafe_uninit_length=n + 1)
        self.kept = List[Int](unsafe_uninit_length=n + 1)
        self.decisions = List[Int]()
        self.plain = True
        self.segments = False
        self.one_way = False
        self.one_loop = False
        self.single = False
        self.settled = False
        self.meet = List[Int]()


def _fill_sets(nfa: NFA, mut ch: SbtChoices) -> Bool:
    """The byte sets, CH_AT_END and CH_SURE: the least solution of "what a
    state's ways on admit", state by state until nothing changes. False when
    it has not settled after `_ROUNDS_MAX` rounds."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var fu = Raw(ch.search.unsafe_ptr())
    var fp = Raw(ch.pinned.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var jn = Raw(ch.join.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    var eps_l = List[Int](unsafe_uninit_length=n + 1)
    var eps = Raw(eps_l.unsafe_ptr())
    var ne = 0
    for i in range(n):
        var s = n - 1 - i
        ref st = sp[unsafe_offset=s]
        jn[unsafe_offset=s] = -1
        bd[unsafe_offset=s] = -2
        var u = _Set(0)
        var p = _Set(0)
        var f = 0
        match st.kind:
            case .char | .any | .charset:
                u = loop_body_bitmap(nfa, s)
                p = u
            case .match:
                u = _Set(0xFF)
                f = CH_AT_END | CH_SURE
            case .cut:
                # The body has succeeded, whatever comes behind it.
                u = _Set(0xFF)
                p = u
                f = CH_AT_END | CH_SURE
            case .backref:
                u = _Set(0xFF)
                p = u
                f = CH_AT_END
                ch.plain = False
            case .lookahead | .lookbehind | .atomic:
                eps[unsafe_offset=ne] = s
                ne += 1
                ch.plain = False
            case .split:
                eps[unsafe_offset=ne] = s
                ne += 1
                if st.out1 >= 0 and st.out2 >= 0 and not st.negated:
                    ch.decisions.append(s)
                    var b = st.out1 if st.greedy else st.out2
                    if not (
                        b < n
                        and sp[unsafe_offset=b].out1 == s
                        and sp[unsafe_offset=b].kind.is_consuming()
                    ):
                        b = -1
                    bd[unsafe_offset=s] = b
            case _:
                eps[unsafe_offset=ne] = s
                ne += 1
        fu[unsafe_offset=s] = u
        fp[unsafe_offset=s] = p
        fl[unsafe_offset=s] = f
    # Every other round goes the other way: a concatenation's next state
    # comes later in the NFA and the next SPLIT of an alternation's chain
    # comes earlier. One way alone, the 57 ways that `\\p{L}` begins with
    # took as many rounds and counted as unsettled.
    for r in range(_ROUNDS_MAX):
        var changed = False
        for i in range(ne):
            var s = eps[unsafe_offset=i if r & 1 == 0 else ne - 1 - i]
            ref st = sp[unsafe_offset=s]
            var o1 = st.out1
            assert 0 <= o1 < n, "a way on that leads nowhere"
            var u = fu[unsafe_offset=o1]
            var p = fp[unsafe_offset=o1]
            var f = fl[unsafe_offset=o1] & (CH_AT_END | CH_SURE)
            match st.kind:
                case .split:
                    var o2 = st.out2
                    assert o2 < n, "a way on that leads nowhere"
                    if o2 >= 0:
                        u |= fu[unsafe_offset=o2]
                        p |= fp[unsafe_offset=o2]
                        var f2 = fl[unsafe_offset=o2] & (CH_AT_END | CH_SURE)
                        if st.negated:
                            # A join: which way it is does not depend on
                            # what the other one can do.
                            f = (f & f2 & CH_SURE) | ((f | f2) & CH_AT_END)
                        else:
                            f |= f2
                case .anchor:
                    f &= ~CH_SURE
                    match st.anchor_type:
                        case .eol:
                            u = _Set(0)
                            p = u
                        case .eol_multiline | .eol_crlf:
                            var nl = _Set(0)
                            nl[Int(CHAR_NEWLINE) >> 3] = UInt8(1) << (
                                CHAR_NEWLINE & 7
                            )
                            nl[Int(CHAR_CR) >> 3] |= UInt8(1) << (CHAR_CR & 7)
                            u &= nl
                            p &= nl
                        case _:
                            pass
                case .lookahead:
                    f &= ~CH_SURE
                    var b = st.sub_start
                    assert 0 <= b < n, "a lookahead without a body"
                    if not st.negated:
                        u &= fu[unsafe_offset=b]
                        p &= fu[unsafe_offset=b]
                    elif sp[unsafe_offset=b].kind.is_consuming():
                        # `(?!\\d)`: one class and nothing else.
                        match sp[unsafe_offset=sp[unsafe_offset=b].out1].kind:
                            case .match:
                                u &= ~fu[unsafe_offset=b]
                                p &= ~fu[unsafe_offset=b]
                            case _:
                                pass
                case .lookbehind | .atomic:
                    f &= ~CH_SURE
                case _:
                    pass
            if (
                f != fl[unsafe_offset=s]
                or u.ne(fu[unsafe_offset=s]).reduce_or()
                or p.ne(fp[unsafe_offset=s]).reduce_or()
            ):
                changed = True
                fu[unsafe_offset=s] = u
                fp[unsafe_offset=s] = p
                fl[unsafe_offset=s] = f
        if not changed:
            return True
    return False


struct _Marks:
    """A visited set for many walks over one NFA, and the walks' stack."""

    var seen: List[Int]
    var stack: List[Int]
    var mark: Int

    def __init__(out self, n: Int):
        self.seen = List[Int](unsafe_uninit_length=n + 1)
        self.stack = List[Int](unsafe_uninit_length=3 * n + 4)
        self.mark = 0
        var p = Raw(self.seen.unsafe_ptr())
        for i in range(n):
            p[unsafe_offset=i] = 0


def _nullable(nfa: NFA, start: Int, stop: Int, mut m: _Marks) -> Bool:
    """Can a walk get from `start` to `stop` without taking a byte?"""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var seen = Raw(m.seen.unsafe_ptr())
    var stk = Raw(m.stack.unsafe_ptr())
    m.mark += 1
    var mark = m.mark
    stk[unsafe_offset=0] = start
    var top = 1
    while top > 0:
        top -= 1
        var s = stk[unsafe_offset=top]
        if s == stop:
            return True
        if s < 0 or s >= n or seen[unsafe_offset=s] == mark:
            continue
        seen[unsafe_offset=s] = mark
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset | .any | .match | .cut:
                pass
            case .atomic:
                # The group may match empty.
                stk[unsafe_offset=top] = sp[unsafe_offset=st.sub_start].out1
                top += 1
            case _:
                stk[unsafe_offset=top] = st.out1
                stk[unsafe_offset=top + 1] = st.out2
                top += 2
    return False


def _region(
    nfa: NFA,
    ch: SbtChoices,
    start: Int,
    stop: Int,
    excl: Int,
    mut m: _Marks,
    mut left: Int,
    mut kept: Int,
) -> Int:
    """The states between `start` and `stop`, as a sum: 1 when every way from
    `start` comes to `stop`, + 2 when some state between them writes a slot,
    and + 4 when at every state between them at most one way on can lead to a
    match (`excl`: CH_EXCL_SEARCH or CH_EXCL_PINNED, the kind of walk). The
    walk from `start` then has one way to get to `stop`, if any. `left` is
    the number of states it may look at; `kept` gets the slots (`SbtChoices`).
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    var sets = (ch.search if excl == CH_EXCL_SEARCH else ch.pinned).unsafe_ptr()
    var seen = Raw(m.seen.unsafe_ptr())
    var stk = Raw(m.stack.unsafe_ptr())
    m.mark += 1
    var mark = m.mark
    var saves = False
    var single = True
    stk[unsafe_offset=0] = start
    var top = 1
    while top > 0:
        top -= 1
        var s = stk[unsafe_offset=top]
        if s < 0 or s == stop or seen[unsafe_offset=s] == mark:
            continue
        seen[unsafe_offset=s] = mark
        left -= 1
        if left < 0:
            return 0
        ref st = sp[unsafe_offset=s]
        var next = st.out1
        match st.kind:
            case .match | .cut:
                return 0
            case .save:
                saves = True
                kept |= 1 << min(st.save_slot, KEPT_BITS)
            case .lookahead | .lookbehind:
                # An assertion that holds hands its captures on.
                saves = True
                kept = -1
            case .atomic:
                # Its body has one way through as it is.
                saves = True
                kept = -1
                next = sp[unsafe_offset=st.sub_start].out1
            case _:
                pass
        if st.out2 >= 0:
            var b = bd[unsafe_offset=s]
            var exit = st.out2 if st.greedy else next
            if b >= 0:
                var own = excl * (CH_OWN_SEARCH // CH_EXCL_SEARCH)
                single = single and (
                    fl[unsafe_offset=s] & own != 0
                    or not (sets[unsafe_offset=b] & sets[unsafe_offset=exit])
                    .ne(0)
                    .reduce_or()
                )
            elif b == -1 and fl[unsafe_offset=s] & excl < 1:
                single = False
        stk[unsafe_offset=top] = next
        stk[unsafe_offset=top + 1] = st.out2
        top += 2
    return 1 + 2 * Int(saves) + 4 * Int(single)


def _own_loop(nfa: NFA, ch: SbtChoices, d: Int, mut m: _Marks) -> Int:
    """CH_OWN_SEARCH and CH_OWN_PINNED for the greedy single-byte loop `d`."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var pins = Raw(ch.pinned.unsafe_ptr())
    var stk = Raw(m.stack.unsafe_ptr())
    var seen = Raw(m.seen.unsafe_ptr())
    var body = sp[unsafe_offset=d].out1
    var eats = pins[unsafe_offset=body]
    m.mark += 1
    var ends = False
    stk[unsafe_offset=0] = sp[unsafe_offset=d].out2
    var top = 1
    while top > 0:
        top -= 1
        var s = stk[unsafe_offset=top]
        if s < 0 or s == body or seen[unsafe_offset=s] == m.mark:
            continue
        seen[unsafe_offset=s] = m.mark
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset | .any:
                if (eats & pins[unsafe_offset=s]).reduce_or() != 0:
                    return 0
            case .match:
                ends = True
            case _:
                stk[unsafe_offset=top] = st.out1
                stk[unsafe_offset=top + 1] = st.out2
                top += 2
    # A match may end behind any byte of the run: the first one ends it where
    # nothing can keep that from being one.
    var sure = ch.flags.unsafe_get(sp[unsafe_offset=d].out2) & CH_SURE != 0
    return CH_OWN_PINNED | (0 if ends and not sure else CH_OWN_SEARCH)


def _meeting_points(nfa: NFA) -> List[Int]:
    """Per state, the first state behind it that every way on from it comes
    to (its immediate postdominator), or -1. Cooper, Harvey and Kennedy's
    iteration, over the states in the order a depth-first walk along the
    edges backwards, from behind every end of a walk, comes to them."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    # Edges by the state they lead to; `n` stands behind every end.
    var head_l = List[Int](unsafe_uninit_length=n + 1)
    var next_l = List[Int](unsafe_uninit_length=2 * n + 1)
    var rank_l = List[Int](unsafe_uninit_length=n + 1)
    var order_l = List[Int](unsafe_uninit_length=n + 1)
    var ip = List[Int](unsafe_uninit_length=n + 1)
    var out_l = List[Int](unsafe_uninit_length=2 * n + 1)
    var fs_l = List[Int](unsafe_uninit_length=n + 1)
    var fe_l = List[Int](unsafe_uninit_length=n + 1)
    var head = Raw(head_l.unsafe_ptr())
    var next = Raw(next_l.unsafe_ptr())
    var out = Raw(out_l.unsafe_ptr())
    var rank = Raw(rank_l.unsafe_ptr())  # -1 = not reached
    var order = Raw(order_l.unsafe_ptr())
    var idom = Raw(ip.unsafe_ptr())
    var fs = Raw(fs_l.unsafe_ptr())  # DFS frame: state
    var fe = Raw(fe_l.unsafe_ptr())  # DFS frame: its next edge, or -1
    for s in range(n + 1):
        head[unsafe_offset=s] = -1
        rank[unsafe_offset=s] = -1
        idom[unsafe_offset=s] = -1
    for s in range(n):
        ref st = sp[unsafe_offset=s]
        var a = st.out1
        var b = -1
        match st.kind:
            case .match | .cut:
                a = n
            case .split:
                b = st.out2
            case .atomic:
                a = sp[unsafe_offset=st.sub_start].out1
            case _:
                pass
        if a < 0:
            a = n
        out[unsafe_offset=2 * s] = a
        next[unsafe_offset=2 * s] = head[unsafe_offset=a]
        head[unsafe_offset=a] = 2 * s
        out[unsafe_offset=2 * s + 1] = b
        if b >= 0:
            next[unsafe_offset=2 * s + 1] = head[unsafe_offset=b]
            head[unsafe_offset=b] = 2 * s + 1
    var count = 0
    rank[unsafe_offset=n] = 0
    fs[unsafe_offset=0] = n
    fe[unsafe_offset=0] = head[unsafe_offset=n]
    var nf = 1
    while nf > 0:
        var v = fs[unsafe_offset=nf - 1]
        var e = fe[unsafe_offset=nf - 1]
        if e < 0:
            rank[unsafe_offset=v] = count
            order[unsafe_offset=count] = v
            count += 1
            nf -= 1
            continue
        fe[unsafe_offset=nf - 1] = next[unsafe_offset=e]
        var c = e >> 1
        if rank[unsafe_offset=c] != -1:
            continue
        rank[unsafe_offset=c] = 0
        fs[unsafe_offset=nf] = c
        fe[unsafe_offset=nf] = head[unsafe_offset=c]
        nf += 1
    # The sink has the highest rank.
    idom[unsafe_offset=n] = n
    var changed = True
    while changed:
        changed = False
        for i in range(1, count):
            var v = order[unsafe_offset=count - 1 - i]
            var new = -1
            for k in range(2):
                var c = out[unsafe_offset=2 * v + k]
                if c < 0 or idom[unsafe_offset=c] < 0:
                    continue
                if new < 0:
                    new = c
                    continue
                var a = new
                var b = c
                while a != b:
                    while rank[unsafe_offset=a] < rank[unsafe_offset=b]:
                        a = idom[unsafe_offset=a]
                    while rank[unsafe_offset=b] < rank[unsafe_offset=a]:
                        b = idom[unsafe_offset=b]
                new = a
            if new != idom[unsafe_offset=v]:
                idom[unsafe_offset=v] = new
                changed = True
    for s in range(n):
        if idom[unsafe_offset=s] >= n:
            idom[unsafe_offset=s] = -1
    return ip^


def _commit(nfa: NFA, mut ch: SbtChoices):
    """Sets CH_COMMIT: every state, but those reached after a decision that
    can be taken back, up to where it cannot be any more."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var jn = Raw(ch.join.unsafe_ptr())
    var sets = Raw(ch.search.unsafe_ptr())
    var pins = Raw(ch.pinned.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    if not ch.plain:
        # Lookaround, an atomic group and a backreference read the slots, or
        # walk copies of them.
        return
    var open_l = List[Bool](length=n + 1, fill=False)
    var open = Raw(open_l.unsafe_ptr())
    var m = _Marks(n)
    var seen = Raw(m.seen.unsafe_ptr())
    var stk = Raw(m.stack.unsafe_ptr())
    # The decisions that are open to the end first, all their walks under
    # one mark; then those whose outcome is settled at some state.
    m.mark = 1
    ch.settled = True
    for settled in range(2):
        for d in ch.decisions:
            ref st = sp[unsafe_offset=d]
            var from_ = st.out1
            var stop = -1
            var b = bd[unsafe_offset=d]
            if b >= 0:
                from_ = st.out2 if st.greedy else st.out1
                var eats = sets[unsafe_offset=b]
                if (
                    (eats & sets[unsafe_offset=from_]).reduce_or() == 0
                    or fl[unsafe_offset=d] & CH_OWN_SEARCH != 0
                    or (
                        st.greedy
                        and fl[unsafe_offset=from_] & CH_SURE != 0
                        and (eats & pins[unsafe_offset=from_]).reduce_or() == 0
                    )
                ):
                    continue
            elif fl[unsafe_offset=d] & CH_EXCL_SEARCH != 0:
                continue
            elif fl[unsafe_offset=d] & CH_LOOP != 0:
                # A greedy one: a lazy loop is one only by CH_EXCL_SEARCH.
                stop = d
            elif (
                jn[unsafe_offset=d] >= 0 and fl[unsafe_offset=d] & CH_TRIES == 0
            ):
                stop = jn[unsafe_offset=d]
            if (stop >= 0) != (settled == 1):
                continue
            if settled == 1:
                m.mark += 1
            else:
                ch.settled = False
            var mark = m.mark
            stk[unsafe_offset=0] = from_
            var top = 1
            while top > 0:
                top -= 1
                var s = stk[unsafe_offset=top]
                if s < 0 or s == stop or seen[unsafe_offset=s] == mark:
                    continue
                seen[unsafe_offset=s] = mark
                open[unsafe_offset=s] = True
                stk[unsafe_offset=top] = sp[unsafe_offset=s].out1
                stk[unsafe_offset=top + 1] = sp[unsafe_offset=s].out2
                top += 2
    for s in range(n):
        if not open[unsafe_offset=s]:
            fl[unsafe_offset=s] |= CH_COMMIT


def sbt_choices(nfa: NFA, cyclic: List[Bool]) -> SbtChoices:
    """Comptime, once per pattern: what the next byte decides at each state
    of `nfa` (see the module comment). `cyclic` is `split_cycle_flags(nfa)`."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var ch = SbtChoices(n)
    var settled = _fill_sets(nfa, ch)
    var fu = Raw(ch.search.unsafe_ptr())
    var fp = Raw(ch.pinned.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var jn = Raw(ch.join.unsafe_ptr())
    var en = Raw(ch.enters.unsafe_ptr())
    var nn = Raw(ch.inner.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    var kp = Raw(ch.kept.unsafe_ptr())
    if not settled:
        for s in range(n):
            kp[unsafe_offset=s] = 0
            en[unsafe_offset=s] = -1
            nn[unsafe_offset=s] = -1
            fu[unsafe_offset=s] = _Set(0xFF)
            fp[unsafe_offset=s] = _Set(0xFF)
            fl[unsafe_offset=s] = CH_AT_END
            jn[unsafe_offset=s] = -1
        return ch^
    for s in range(n):
        en[unsafe_offset=s] = -1
        nn[unsafe_offset=s] = -1
        kp[unsafe_offset=s] = 0
    var general = 0
    for s in ch.decisions:
        if bd[unsafe_offset=s] >= 0:
            continue
        general += 1
        ref st = sp[unsafe_offset=s]
        if (
            fl[unsafe_offset=st.out1] & fl[unsafe_offset=st.out2] & CH_AT_END
            != 0
        ):
            continue
        if (
            fu[unsafe_offset=st.out1] & fu[unsafe_offset=st.out2]
        ).reduce_or() == 0:
            fl[unsafe_offset=s] |= CH_EXCL_SEARCH
        if (
            fp[unsafe_offset=st.out1] & fp[unsafe_offset=st.out2]
        ).reduce_or() == 0:
            fl[unsafe_offset=s] |= CH_EXCL_PINNED
    if general > 0:
        var m = _Marks(n)
        var cyc = Raw(cyclic.unsafe_ptr())
        if ch.plain:
            for s in ch.decisions:
                ref st = sp[unsafe_offset=s]
                if (
                    bd[unsafe_offset=s] >= 0
                    and st.greedy
                    and (
                        fp[unsafe_offset=st.out1] & fp[unsafe_offset=st.out2]
                    ).reduce_or()
                    != 0
                ):
                    fl[unsafe_offset=s] |= _own_loop(nfa, ch, s, m)
        for s in ch.decisions:
            if bd[unsafe_offset=s] >= 0:
                continue
            ref st = sp[unsafe_offset=s]
            if fl[unsafe_offset=s] & CH_EXCL_PINNED == 0:
                if ch.plain and not cyc[unsafe_offset=s]:
                    # Each arm by itself.
                    if len(ch.meet) == 0:
                        ch.meet = _meeting_points(nfa)
                    var j = Raw(ch.meet.unsafe_ptr())[unsafe_offset=s]
                    if j < 0 or j == s:
                        continue
                    var left = CH_REGION_MAX
                    var kept = 0
                    var r = _region(
                        nfa, ch, st.out1, j, CH_EXCL_SEARCH, m, left, kept
                    )
                    var q = _region(
                        nfa, ch, st.out2, j, CH_EXCL_SEARCH, m, left, kept
                    )
                    if r & q & 5 == 5:
                        jn[unsafe_offset=s] = j
                        kp[unsafe_offset=s] = kept
                        fl[unsafe_offset=s] |= CH_TRIES | (
                            CH_SAVES if (r | q) & 2 != 0 else 0
                        )
                continue
            var both = fl[unsafe_offset=s] & CH_EXCL_SEARCH != 0
            var left = CH_REGION_MAX
            var kept = 0
            if cyc[unsafe_offset=s]:
                # A loop: its body comes back to it on every way, and takes
                # a byte before that. A pass through the body then has one
                # way to go, and the exit cannot begin where the body does.
                # Or, without a pin, the exit cannot fail, and the first way
                # through the body is as good as any.
                var body = st.out1 if st.greedy else st.out2
                var exit = st.out2 if st.greedy else st.out1
                var r = _region(nfa, ch, body, s, CH_EXCL_PINNED, m, left, kept)
                if r & 1 != 0:
                    var sure = (
                        st.greedy and fl[unsafe_offset=exit] & CH_SURE != 0
                    )
                    if not sure and both and r & 4 != 0:
                        sure = (
                            _region(
                                nfa, ch, body, s, CH_EXCL_SEARCH, m, left, kept
                            )
                            & 4
                            != 0
                        )
                    if r & 4 != 0 and not _nullable(nfa, body, s, m):
                        fl[unsafe_offset=s] |= CH_LOOP if sure else CH_PIN_LOOP
                        if r & 2 != 0:
                            fl[unsafe_offset=s] |= CH_SAVES
                        kp[unsafe_offset=s] = kept
                        ch.segments = True
                    continue
            # An alternation.
            if len(ch.meet) == 0:
                ch.meet = _meeting_points(nfa)
            var j = Raw(ch.meet.unsafe_ptr())[unsafe_offset=s]
            if j < 0 or j == s:
                continue
            left = CH_REGION_MAX
            var r1 = _region(nfa, ch, st.out1, j, CH_EXCL_PINNED, m, left, kept)
            if r1 & 5 != 5:
                continue
            var r2 = _region(nfa, ch, st.out2, j, CH_EXCL_PINNED, m, left, kept)
            if r2 & 5 != 5:
                continue
            if fl[unsafe_offset=j] & CH_SURE == 0 and not (
                both
                and _region(nfa, ch, st.out1, j, CH_EXCL_SEARCH, m, left, kept)
                & _region(nfa, ch, st.out2, j, CH_EXCL_SEARCH, m, left, kept)
                & 4
                != 0
            ):
                continue
            jn[unsafe_offset=s] = j
            if (r1 | r2) & 2 != 0:
                fl[unsafe_offset=s] |= CH_SAVES
            kp[unsafe_offset=s] = kept
            ch.segments = True
        # The loops by their first state, the outermost first: the states of
        # an inner loop are built before the outer one's SPLIT.
        for i in range(n):
            var s = n - 1 - i
            if fl[unsafe_offset=s] & (CH_LOOP | CH_PIN_LOOP) == 0:
                continue
            ref st = sp[unsafe_offset=s]
            var b = st.out1 if st.greedy else st.out2
            var at = en[unsafe_offset=b]
            if at < 0:
                en[unsafe_offset=b] = s
                continue
            while nn[unsafe_offset=at] >= 0:
                at = nn[unsafe_offset=at]
            nn[unsafe_offset=at] = s
    _commit(nfa, ch)
    var open = _open_ways(nfa, cyclic, ch)
    ch.one_way = open == 0
    ch.single = open <= 0
    ch.one_loop = open == 1
    return ch^


# Arms an alternation may test one after the other in a walk that is to
# stand in for a table's one step.
comptime _ONE_WAY_ARMS = 4


def _open_ways(nfa: NFA, cyclic: List[Bool], ch: SbtChoices) -> Int:
    """0 for `SbtChoices.one_way`, -1 where some alternation has more than
    `_ONE_WAY_ARMS` arms (`single` all the same), 1 for `one_loop`, else 2:
    for lookaround, backreferences and atomic groups too."""
    if not ch.plain:
        return 2
    var open_exit = -1
    var many = False
    var sp = Raw(nfa.states.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    var pins = Raw(ch.pinned.unsafe_ptr())
    for s in ch.decisions:
        ref st = sp[unsafe_offset=s]
        var b = bd[unsafe_offset=s]
        if b >= 0:
            var exit = st.out2 if st.greedy else st.out1
            if (
                pins[unsafe_offset=b] & pins[unsafe_offset=exit]
            ).reduce_or() != 0 and fl[unsafe_offset=s] & CH_OWN_PINNED == 0:
                return 2
            continue
        if fl[unsafe_offset=s] & CH_EXCL_PINNED == 0:
            # Every SPLIT of `x{n,m}` steps over one byte or goes
            # to the one exit.
            if (
                not st.greedy
                or cyc[unsafe_offset=s]
                or not sp[unsafe_offset=st.out1].kind.is_consuming()
                or (open_exit >= 0 and open_exit != st.out2)
            ):
                return 2
            open_exit = st.out2
            continue
        var arms = 2
        var t = st.out2
        while (
            bd[unsafe_offset=t] == -1
            and not cyc[unsafe_offset=t]
            and sp[unsafe_offset=t].out2 != st.out2
        ):
            arms += 1
            if arms > _ONE_WAY_ARMS:
                many = True
                break
            t = sp[unsafe_offset=t].out2
    if many:
        return -1 if open_exit < 0 else 2
    return 0 if open_exit < 0 else 1


# A walk that takes no more steps than this, whatever the text, needs no
# budget. (The attempts of the search lane have LF_SBT_ATTEMPT_BUDGET.)
comptime FREE_STEPS = 1024
# And one of its loops may try its exit at every byte, if that takes no more.
comptime FREE_EXIT_STEPS = 24
# Larger patterns are not looked at.
comptime FREE_MAX_STATES = 256


def walk_is_free(
    nfa: NFA, cyclic: List[Bool], ch: SbtChoices, pin: Bool
) -> Bool:
    """Comptime: does every walk from the start (pinned to an end: `pin`)
    end after a number of steps that the pattern alone bounds, or a pass
    over the input? It needs no budget then, and nobody behind it for when
    that is spent."""
    if ch.single if pin else ch.settled:
        return True
    var n = len(nfa.states)
    if n > FREE_MAX_STATES:
        return False
    # For the ways through a loop: a walk that has one.
    comptime LOOP = 1 << 24
    var sp = Raw(nfa.states.unsafe_ptr())
    var fl = Raw(ch.flags.unsafe_ptr())
    var bd = Raw(ch.body.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    var sets = Raw((ch.pinned if pin else ch.search).unsafe_ptr())
    var excl = CH_EXCL_PINNED if pin else CH_EXCL_SEARCH
    var loops = CH_LOOP | (CH_PIN_LOOP if pin else 0)
    # -1: not seen, -2: its ways on are being looked at.
    var cost_l = filled(n + 1, -1)
    var cost = Raw(cost_l.unsafe_ptr())
    var stk_l = List[Int](unsafe_uninit_length=3 * n + 4)
    var stk = Raw(stk_l.unsafe_ptr())
    stk[unsafe_offset=0] = nfa.start
    var top = 1
    while top > 0:
        var s = stk[unsafe_offset=top - 1]
        if cost[unsafe_offset=s] >= 0:
            top -= 1
            continue
        ref st = sp[unsafe_offset=s]
        var a = st.out1
        # A SPLIT's other arm, or what an assertion looks at.
        var b = st.out2 if st.out2 >= 0 else st.sub_start
        var body = bd[unsafe_offset=s]
        if body >= 0:
            a = st.out2 if st.greedy else st.out1
            b = -1
        elif st.out2 >= 0 and cyc[unsafe_offset=s]:
            if fl[unsafe_offset=s] & loops == 0:
                return False
            # (One way through its body, and one time out of it.)
            a = st.out2 if st.greedy else st.out1
            b = -1
        if a < 0:
            cost[unsafe_offset=s] = 1
            continue
        if cost[unsafe_offset=s] > -2:
            cost[unsafe_offset=s] = -2
            stk[unsafe_offset=top] = a
            stk[unsafe_offset=top + 1] = b
            top += 1 if b < 0 else 2
            continue
        top -= 1
        var ca = cost[unsafe_offset=a]
        var cb = cost[unsafe_offset=b] if b >= 0 else 0
        var loop = (ca | cb) & LOOP
        ca &= LOOP - 1
        cb &= LOOP - 1
        # The first way it takes from here is as good as any.
        var one = (not pin and fl[unsafe_offset=a] & CH_SURE > 0) or (
            fl[unsafe_offset=s] & excl > 0
        )
        if body >= 0:
            one = one or not (
                (sets[unsafe_offset=body] & sets[unsafe_offset=a])
                .ne(_Set(0))
                .reduce_or()
            )
        # (A lookbehind looks from every place it may begin at.)
        var c = 1 + ca + cb * (1 + st.lookbehind_max - st.lookbehind_len)
        if body >= 0:
            c = 8 + ca
            if not one:
                # It hands bytes back.
                if loop > 0 or ca > FREE_EXIT_STEPS:
                    return False
                c = 8 + 4 * ca
            loop = LOOP
        elif b < 0 and cyc[unsafe_offset=s] and st.out2 >= 0:
            loop = LOOP
        elif one:
            c = 1 + max(ca, cb)
        if c > FREE_STEPS:
            return False
        cost[unsafe_offset=s] = c | loop
    return True


# `match_lengths` counts no further.
comptime MATCH_LEN_MAX = 64


def _min_match_len(
    nfa: NFA, cap: Int, start: Int = -1, nonempty: Bool = False
) -> Int:
    """Comptime: the fewest bytes a match consumes, or `cap` when that is
    at least `cap`. Breadth-first by bytes consumed; zero-width states
    (anchors, lookaround, backreferences, SAVEs) cost nothing. `start`: the
    entry of one pattern in a union NFA. `nonempty`: `shortest_nonempty`."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var seen_l = filled(2 * n + 2, 0)
    # This layer from the bottom of the buffer, the next one from its top:
    # one entry per edge into a state.
    var room = 2 * n + 4
    var layer_l = List[Int](unsafe_uninit_length=2 * room)
    var layer = Raw(layer_l.unsafe_ptr())
    var next = layer.unsafe_offset(room)
    layer[unsafe_offset=0] = start if start >= 0 else nfa.start
    var top = 1
    var empty = not nonempty
    for d in range(cap):
        # With `nonempty` the states of a walk that has taken something count
        # for themselves.
        var seen = Raw(seen_l.unsafe_ptr()).unsafe_offset(
            n if nonempty and d > 0 else 0
        )
        var ntop = 0
        while top > 0:
            top -= 1
            var s = layer[unsafe_offset=top]
            if s < 0 or seen[unsafe_offset=s] > 0:
                continue
            seen[unsafe_offset=s] = 1
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .match:
                    if d > 0 or not nonempty:
                        return d if empty else 0
                    empty = True
                case .char | .charset | .any:
                    next[unsafe_offset=ntop] = st.out1
                    ntop += 1
                case .split | .save:
                    layer[unsafe_offset=top] = st.out1
                    layer[unsafe_offset=top + 1] = st.out2
                    top += 2
                case _:
                    if nonempty:
                        return 0
                    layer[unsafe_offset=top] = st.out1
                    top += 1
        for i in range(ntop):
            layer[unsafe_offset=i] = next[unsafe_offset=i]
        top = ntop
    return 0 if nonempty else cap


def shortest_nonempty(nfa: NFA) -> Int:
    """Comptime: the fewest bytes that a match takes which is not empty, or 0
    when an empty match depends on where it is (or there is no other): with
    fewer bytes to go than this, `(?:A+){200}|` matches the empty string."""
    return _min_match_len(nfa, len(nfa.states) + 1, nonempty=True)


def match_lengths(nfa: NFA, cyclic: List[Bool]) -> Tuple[Int, Int]:
    """Comptime: (a match takes at least so many bytes, at most so many).
    The first is no more than MATCH_LEN_MAX, the second -1 when there is no
    bound or none is known."""
    return (_min_match_len(nfa, MATCH_LEN_MAX), most_bytes(nfa, cyclic))


def most_bytes(nfa: NFA, cyclic: List[Bool], before: Int = -1) -> Int:
    """Comptime: a match takes at most so many bytes, or at most so many
    before the first byte `before` that it takes. -1: no bound, or none is
    known, or a match need not take that byte (it may have to stand in a
    lookahead: `(?=(\\w*1)x)a`)."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    # 2 = on the stack, 3 = `most` is final.
    var seen_l = filled(n + 1, 0)
    var now_l = List[Int](unsafe_uninit_length=n + 2)
    var seen = Raw(seen_l.unsafe_ptr())
    var now = Raw(now_l.unsafe_ptr())
    var top = 1
    # The most: the longest way to a MATCH, from the back, in depth-first
    # postorder.
    var most_l = List[Int](unsafe_uninit_length=n + 1)
    var most = Raw(most_l.unsafe_ptr())
    now[unsafe_offset=0] = nfa.start
    while top > 0:
        var s = now[unsafe_offset=top - 1]
        ref st = sp[unsafe_offset=s]
        var o1 = st.out1
        var o2 = st.out2
        if seen[unsafe_offset=s] < 2:
            seen[unsafe_offset=s] = 2
            if st.kind == NFAStateKind.char and Int(st.char_value) == before:
                seen[unsafe_offset=s] = 3
                most[unsafe_offset=s] = 0
                top -= 1
                continue
            if cyc[unsafe_offset=s] or st.backref_group >= 0:
                return -1
            if o1 >= 0 and seen[unsafe_offset=o1] < 2:
                now[unsafe_offset=top] = o1
                top += 1
                continue
        if o2 >= 0 and seen[unsafe_offset=o2] < 2:
            now[unsafe_offset=top] = o2
            top += 1
            continue
        top -= 1
        seen[unsafe_offset=s] = 3
        var len = -1
        if o1 >= 0:
            len = most[unsafe_offset=o1]
        if o2 >= 0:
            len = max(len, most[unsafe_offset=o2])
        match st.kind:
            case .match:
                if before >= 0:
                    return -1
                len = 0
            case .char | .charset | .any:
                if len >= 0:
                    len += 1
            case _:
                pass
        most[unsafe_offset=s] = len
    return most[unsafe_offset=nfa.start]


def lead_run(nfa: NFA, first: ByteBits) -> Tuple[ByteBits, ByteBits]:
    """Comptime: sets C and E such that every match begins with bytes of C, one
    at the least, and has a byte of E behind the last of them that stands in a
    row (`\\b(\\w+): `: word bytes and the colon). They do not meet, so that
    the byte behind the run of C that a match begins in is of E. E is empty
    where there is no such pair. `first`: what a match can begin with."""
    var none = (first, ByteBits(0))
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var run = first
    # A set that has a part of C makes C bigger: once more then.
    for _ in range(LEAD_RUN_TRIES):
        var more = run
        var ends = ByteBits(0)
        var seen = List[Bool](length=n + 1, fill=False)
        var stack: List[Int] = [nfa.start]
        var steps = 0
        while len(stack) > 0:
            var s = stack.pop()
            if s < 0 or seen[s]:
                continue
            seen[s] = True
            steps += 1
            if steps > LEAD_RUN_STATES:
                return none
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .match | .backref | .atomic:
                    return none
                case .char | .charset | .any:
                    var set = bitcast[DType.uint64, 4](loop_body_bitmap(nfa, s))
                    if (set & run).reduce_or() == 0:
                        ends |= set
                        continue
                    more |= set
                    stack.append(st.out1)
                case _:
                    # (An anchor or a lookaround may hold.)
                    stack.append(st.out1)
                    stack.append(st.out2)
        if (more ^ run).reduce_or() == 0:
            return (run, ends)
        run = more
    return none


def ends_with_input(nfa: NFA) -> Bool:
    """Comptime: does every match end where the input does? True when no way
    to MATCH avoids a `$` that holds nowhere else."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var seen = List[Bool](length=n + 1, fill=False)
    var stack: List[Int] = [nfa.start]
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or seen[s]:
            continue
        seen[s] = True
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .match:
                return False
            case .split:
                stack.append(st.out1)
                stack.append(st.out2)
            case .anchor:
                if st.anchor_type == AnchorKind.eol:
                    continue
                stack.append(st.out1)
            case _:
                stack.append(st.out1)
    return True


# A byte this common is on most lines.
comptime LINE_NEEDS_MAX = 0.1
# How many lookaheads are asked for one.
comptime LINE_NEEDS = 3


def line_needs(nfa: NFA) -> Array[_Set, LINE_NEEDS]:
    """Comptime: sets of bytes, of each of which every match has one on the
    line it starts on, at its start or behind it: what the lookaheads at its
    front ask for behind a loop. `(?m)^(?=.*[A-Z])(?=.*\\d).{8,}$`: a capital
    and a digit. Only rare ones (LINE_NEEDS_MAX), the others are all zero.

    The loop and the byte behind it must not take a newline."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var n = len(nfa.states)
    var out = Array[_Set, LINE_NEEDS](fill=_Set(0))
    var found = 0
    var s = nfa.start
    for _ in range(n):
        if s < 0 or s >= n or found == LINE_NEEDS:
            break
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .save | .anchor | .lookbehind:
                pass
            case .split if st.out2 < 0:
                pass
            case .lookahead if st.negated:
                pass
            case .lookahead:
                # Greedy or lazy: one way of the SPLIT is the body, the other
                # goes on.
                var b = st.sub_start
                if b >= 0 and sp[unsafe_offset=b].kind == NFAStateKind.split:
                    var body = sp[unsafe_offset=b].out1
                    var exit = sp[unsafe_offset=b].out2
                    if exit >= 0 and sp[unsafe_offset=exit].out1 == b:
                        swap(body, exit)
                    if (
                        body >= 0
                        and exit >= 0
                        and sp[unsafe_offset=body].out1 == b
                        and sp[unsafe_offset=body].kind.is_consuming()
                        and sp[unsafe_offset=exit].kind.is_consuming()
                    ):
                        var need = _state_bytes(nfa, exit)
                        var over = need | _state_bytes(nfa, body)
                        # (A newline is bit 2 of byte 1.)
                        if (over[1] >> 2) & 1 == 0 and (
                            bits_prob(bitcast[DType.uint64, 4](need))
                            < LINE_NEEDS_MAX
                        ):
                            out[found] = need
                            found += 1
            case _:
                break
        s = st.out1
    return out^
