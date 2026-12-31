"""Tagged Pike VM in all-match mode: the multi-pattern reference engine.

Parallel NFA simulation over the tagged union NFA (set_nfa.mojo). Unlike
the single-pattern Pike VM it carries no capture slots and never
terminates on a match: the start closure is re-seeded at every position
and every MATCH state visited emits its report_id. This makes it the
exact implementation of the set semantics contract — report (id, end)
for every position where some match of pattern id ends — and the
differential oracle for every faster set engine.

Duplicate (id, end) reports collapse for free: one MATCH state exists
per pattern and the generation counter dedups state visits per position.
Report order is nondecreasing end (positions are processed in order)
with ties in ascending id (per-position ids are sorted before flushing).

All anchors — including word boundaries — resolve exactly at closure
time, so this engine has no capability gaps against the pattern surface
the union builder accepts.
"""

from std.sys.intrinsics import unlikely

from std.math import max
from .raw import range
from .constants import CHAR_NEWLINE
from .executor import _bt_check_anchor
from .utf8 import inside_char
from .nfa import NFA, NFAStateKind


@fieldwise_init
struct SetMatch(Equatable, TrivialRegisterPassable, Writable):
    """One report from a set scan: pattern `id` has a match ending at
    byte offset `end`."""

    var id: Int
    var end: Int

    def __eq__(self, other: Self) -> Bool:
        return self.id == other.id and self.end == other.end

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SetMatch(id=", self.id, ", end=", self.end, ")")


@fieldwise_init
struct SetSpan(Equatable, TrivialRegisterPassable, Writable):
    """One report from a start-of-match scan: pattern `id` has a match
    spanning `[start, end)`. `start` is the LEFTMOST start of any match of
    `id` ending at `end` (Hyperscan's SOM_LEFTMOST)."""

    var id: Int
    var start: Int
    var end: Int

    def __eq__(self, other: Self) -> Bool:
        return (
            self.id == other.id
            and self.start == other.start
            and self.end == other.end
        )

    def __ne__(self, other: Self) -> Bool:
        return not (self == other)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "SetSpan(id=", self.id, ", ", self.start, "..", self.end, ")"
        )


comptime HEAD_MARGIN = 8
"""How far a report has to be from the end of a part of an input for that end
not to matter (`ReportGate.only_until`). Anchors look one character ahead."""


trait ReportGate:
    """Whether a scan may stop. `scan` never does (`KeepScanning`);
    `RegexSet.is_match` and `matched_ids` stop as soon as they have seen
    what they are asked for (`_WantedIds`, set_engine.mojo)."""

    comptime EARLY: Bool
    """Every use sits behind `comptime if G.EARLY`, so the scan loops of
    the ordinary verbs carry no trace of it."""

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        """Take the reports made since the last call out of `out`, in any
        order and with duplicates; True to stop. Called where every report
        in `out` is a real one of the engine's patterns."""
        ...

    def wants(self, id: Int) -> Bool:
        """Can a further report of pattern `id` tell anything new?"""
        ...

    def offer(mut self, m: SetMatch) -> Bool:
        """Take a report at once, instead of from the list. False when it
        has to go into the list."""
        ...

    def only_until(mut self, end: Int):
        """From here on, forget reports that end behind `end`: the engine has
        only a part of the input, whose own end they may owe themselves to."""
        ...


struct KeepScanning(ReportGate, TrivialRegisterPassable):
    comptime EARLY = False

    def __init__(out self):
        pass

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        return False

    @always_inline
    def wants(self, id: Int) -> Bool:
        return True

    @always_inline
    def offer(mut self, m: SetMatch) -> Bool:
        return False

    def only_until(mut self, end: Int):
        pass


# Capacity a scan's report list reserves at its first report. Grown from
# empty, a dense 16 KB scan (~500 reports) spent ~0.5 us of ~4 in ten
# reallocations; reserved up front instead, a scan that finds nothing paid
# ~35 ns for the allocation (a 16 B miss went from 3.5 to 41 ns). The
# `unlikely` matters: without it the check cost teddy64_dense 17%.
comptime REPORT_INIT_CAP = 64


@always_inline
def push_report(mut out: List[SetMatch], m: SetMatch):
    """`out.append(m)`, reserving REPORT_INIT_CAP at the first report."""
    if unlikely(out.capacity() == 0):
        out.reserve(REPORT_INIT_CAP)
    out.append(m)


@always_inline
def _before(a: SetMatch, b: SetMatch) -> Bool:
    """Contract order: nondecreasing end, ties ascending id."""
    return a.end < b.end or (a.end == b.end and a.id <= b.id)


def sort_reports(mut r: List[SetMatch]):
    """Order reports by (end, id).

    The Teddy and Rose scans emit reports grouped by candidate start, and
    candidates advance monotonically, so displacement is bounded — by the
    literal length spread, or by how far one Rose confirm walk can reach
    past the next candidate (`_conf_dfa_ok` keeps the far-walking ones off
    that lane). Insertion sort is near-linear there and allocates nothing,
    which matters: on dense input this runs over thousands of reports per
    scan.
    """
    if len(r) < 2:
        return
    # The running maximum stays in a register: comparing against r[i - 1]
    # instead reloads what the previous iteration may have just stored,
    # and that store-forwarding stall set the pace on in-order input.
    var top = r.unsafe_get(0)
    for i in range(1, len(r)):
        var key = r.unsafe_get(i)
        if _before(top, key):
            top = key
            continue
        # Out of order: shift it down. The maximum (`top`) only moves up
        # one slot, so it stays the maximum.
        var j = i - 1
        while j >= 0 and not _before(r.unsafe_get(j), key):
            r.unsafe_set(j + 1, r.unsafe_get(j))
            j -= 1
        r.unsafe_set(j + 1, key)


def dedup_reports(mut r: List[SetMatch]):
    """Collapse duplicate (id, end) pairs in a sorted report list, which has
    at least one."""
    # `last` in a register for the same reason as `sort_reports`' `top`.
    var last = r.unsafe_get(0)
    var w = 1
    for i in range(1, len(r)):
        var m = r.unsafe_get(i)
        if m == last:
            continue
        r.unsafe_set(w, m)
        last = m
        w += 1
    r.resize(w, SetMatch(0, 0))


@always_inline
def _report_key(m: SetMatch) -> UInt64:
    """`m` as a number: contract order is its order. For ids under 2^20
    (each is a pattern in a comptime list) and texts under 16 TB."""
    return (UInt64(m.end) << 20) | UInt64(m.id)


@always_inline
def _key_report(key: UInt64) -> SetMatch:
    return SetMatch(Int(key & 0xFFFFF), Int(key >> 20))


def merge_reports(var a: List[SetMatch], b: List[SetMatch]) -> List[SetMatch]:
    """Merge two contract-ordered report lists, collapsing duplicates."""
    var na = len(a)
    var nb = len(b)
    if nb == 0:
        return a^
    # From the back, into the room behind `a`.
    if a.capacity() < na + nb:
        a.reserve(na + nb)
    a.resize(unsafe_uninit_length=na + nb)
    var pa = a.unsafe_ptr()
    var pb = b.unsafe_ptr()
    var i = na - 1
    var j = nb - 1
    var k = na + nb - 1
    while i >= 0 and j >= 0:
        # Which side is next is a coin toss: arithmetic on one number per
        # report, so that no branch depends on it.
        var x = _report_key(pa[unsafe_offset=i])
        var y = _report_key(pb[unsafe_offset=j])
        pa[unsafe_offset=k] = _key_report(max(x, y))
        k -= 1
        i -= Int(x >= y)
        j -= Int(y >= x)
    while j >= 0:
        pa[unsafe_offset=k] = pb[unsafe_offset=j]
        k -= 1
        j -= 1
    if k > i:
        # Duplicates left a gap.
        var to = i + 1
        for at in range(k + 1, na + nb):
            pa[unsafe_offset=to] = pa[unsafe_offset=at]
            to += 1
        a.shrink(to)
    return a^


def order_reports(mut r: List[SetMatch]):
    """Put reports in contract order, (end, id) ascending, without
    duplicates. For lists made of many sorted stretches, as the lanes that
    confirm pattern by pattern leave them: O(n log n) at worst, where
    `sort_reports` is quadratic, and one look when there is nothing to do.
    """
    var n = len(r)
    var p = r.unsafe_ptr()
    # A report a few places out of order is moved there; one that is further
    # off starts a new run.
    var runs = List[Int]()
    var at = 1
    var base = 0
    var clean = True
    while at < n:
        var m = p[unsafe_offset=at]
        var last = p[unsafe_offset=at - 1]
        if last.end < m.end or (last.end == m.end and last.id < m.id):
            at += 1
            continue
        clean = False
        var j = at - 1
        var stop = max(base, at - 16)
        while j >= stop and not _before(p[unsafe_offset=j], m):
            j -= 1
        if j < stop and stop > base:
            if len(runs) == 0:
                runs.append(0)
            runs.append(at)
            base = at
        else:
            for k in range(at, j + 1, -1):
                p[unsafe_offset=k] = p[unsafe_offset=k - 1]
            p[unsafe_offset=j + 1] = m
        at += 1
    if clean:
        return
    if len(runs) > 0:
        runs.append(n)
        var other = List[SetMatch](unsafe_uninit_length=n)
        while len(runs) > 2:
            var merged: List[Int] = [0]
            var from_ = r.unsafe_ptr()
            var to = other.unsafe_ptr()
            for k in range(0, len(runs) - 1, 2):
                var a = runs[k]
                var mid = runs[k + 1]
                var end = runs[k + 2] if k + 2 < len(runs) else mid
                var b = mid
                for w in range(runs[k], end):
                    if b >= end or (
                        a < mid
                        and _before(
                            from_[unsafe_offset=a], from_[unsafe_offset=b]
                        )
                    ):
                        to[unsafe_offset=w] = from_[unsafe_offset=a]
                        a += 1
                    else:
                        to[unsafe_offset=w] = from_[unsafe_offset=b]
                        b += 1
                merged.append(end)
            swap(r, other)
            runs = merged^
    dedup_reports(r)


def _set_add_state[
    origin: Origin, //
](
    nfa: NFA,
    mut state_list: List[Int],
    mut gen: List[Int],
    gen_val: Int,
    start_idx: Int,
    input: Span[Byte, origin],
    input_len: Int,
    pos: Int,
    mut ids: List[Int],
    mut work: List[Int],
):
    """Add a state at `pos`, following epsilon transitions.

    SPLIT/SAVE pass through, anchors resolve exactly against (input,
    pos), MATCH states emit their report_id into `ids`, and consuming
    states land in `state_list`. The generation counter dedups visits
    without per-position clearing.

    A SPLIT's first arm is followed at once and its second arm waits in
    `work` (the scan's own list, empty between calls), so the order is
    the recursion's — `out1` and everything under it first — without the
    native stack growing with the pattern's longest epsilon chain
    (mirrors PikeVM._add_state, where that depth was reproduced
    overflowing a small thread stack).
    """
    var idx = start_idx
    var num_st = len(nfa.states)
    var base = len(work)
    while True:
        while idx >= 0 and idx < num_st:
            if gen.unsafe_get(idx) == gen_val:
                break
            gen.unsafe_set(idx, gen_val)

            ref state = nfa.states.unsafe_get(idx)
            var kind = state.kind

            match kind:
                case .split:
                    if state.out2 >= 0:
                        work.append(state.out2)
                    idx = state.out1
                case .save:
                    idx = state.out1
                case .anchor:
                    if not _bt_check_anchor(
                        state.anchor_type, input, input_len, pos
                    ):
                        break
                    idx = state.out1
                case .match:
                    ids.append(state.report_id)
                    break
                case .char | .charset | .any:
                    state_list.append(idx)
                    break
                case .lookahead | .lookbehind | .backref | .atomic | .cut:
                    # Widened out of a union NFA (set_prefilter.mojo).
                    break
        if len(work) == base:
            return
        idx = work.pop()


@always_inline
def _mid_codepoint[
    origin: Origin, //
](nfa: NFA, input: Span[Byte, origin], end: Int) -> Bool:
    """True when a UTF-8-mode gate applies at `end`: the set carries
    unicode patterns and `end` is inside a character (`inside_char`, the
    one rule of all engines). No engine (PCRE2/utf, Hyperscan, Python,
    Rust) reports such an offset for an empty match, and only an empty
    match of a UTF-8-mode pattern can end there; ids in byte mode, or with
    a byte part, stay untouched."""
    if len(nfa.pattern_unicode) == 0:
        return False
    return inside_char(input, end)


@always_inline
def _keep_id_at(nfa: NFA, id: Int) -> Bool:
    return id >= len(nfa.pattern_unicode) or not nfa.pattern_unicode[id]


def _drop_unicode_ids(nfa: NFA, mut ids: List[Int], mut id_som: List[Int]):
    """Drop the UTF-8-mode ids from one position's reports. On the SOM lane
    the starts of the ones kept move along; `id_som` may stay longer."""
    var w = 0
    for i in range(len(ids)):
        if _keep_id_at(nfa, ids[i]):
            ids[w] = ids[i]
            if len(id_som) > 0:
                id_som[w] = id_som[i]
            w += 1
    ids.shrink(w)


comptime _PikeOut[som: Bool] = SetSpan if som else SetMatch


@always_inline
def _pike_add[
    origin: Origin, //, som: Bool
](
    nfa: NFA,
    mut state_list: List[Int],
    mut state_som: List[Int],
    mut gen: List[Int],
    gen_val: Int,
    start_idx: Int,
    start: Int,
    input: Span[Byte, origin],
    input_len: Int,
    pos: Int,
    mut ids: List[Int],
    mut id_som: List[Int],
    mut work: List[Int],
):
    """`_set_add_state`, plus (SOM lane only) the start offset of every
    thread and report it added: one closure carries one start throughout,
    so the parallel lists just extend to their partners' lengths. The
    plain lane never touches them."""
    _set_add_state(
        nfa,
        state_list,
        gen,
        gen_val,
        start_idx,
        input,
        input_len,
        pos,
        ids,
        work,
    )
    comptime if som:
        state_som.resize(len(state_list), start)
        id_som.resize(len(ids), start)


def _flush_spans(
    ids: List[Int], som: List[Int], end: Int, mut out: List[SetSpan]
):
    """Emit this position's reports in ascending id order, one per id
    with its leftmost start. An exact pattern has one MATCH state and so
    one entry; an approximate one can reach the MATCH of several layers
    at once, each with a start of its own."""
    var base = len(out)
    for i in range(len(ids)):
        out.append(SetSpan(ids[i], som[i], end))

    @always_inline
    def by_id(a: SetSpan, b: SetSpan) -> Bool:
        return a.id < b.id or (a.id == b.id and a.start < b.start)

    if len(ids) < 2:
        return
    sort(Span(out)[base:], by_id)
    var w = base + 1
    for i in range(base + 1, len(out)):
        if out[i].id != out[w - 1].id:
            out[w] = out[i]
            w += 1
    out.shrink(w)


def _flush_reports(mut ids: List[Int], end: Int, mut out: List[SetMatch]):
    """Emit this position's reports in ascending id order, one per id
    (see `_flush_spans`)."""
    for i in range(1, len(ids)):
        var key = ids[i]
        var j = i - 1
        while j >= 0 and ids[j] > key:
            ids[j + 1] = ids[j]
            j -= 1
        ids[j + 1] = key
    for i in range(len(ids)):
        if i == 0 or ids[i] != ids[i - 1]:
            out.append(SetMatch(ids[i], end))


@always_inline
def _flush[
    som: Bool
](
    mut ids: List[Int],
    mut id_som: List[Int],
    end: Int,
    mut out: List[_PikeOut[som]],
):
    comptime if som:
        _flush_spans(ids, id_som, end, rebind[List[SetSpan]](out))
    else:
        _flush_reports(ids, end, rebind[List[SetMatch]](out))


def _pike_scan[
    origin: Origin, G: ReportGate, //, som: Bool
](
    nfa: NFA, input: Span[Byte, origin], mut gate: G, lo: Int = 0, hi: Int = -1
) -> List[_PikeOut[som]]:
    """The all-match scan behind `set_pike_scan` (som=False) and
    `set_pike_som_scan` (som=True). The SOM lane carries a start per
    thread and per report in lists parallel to `current` / `ids`; the
    plain lane instantiates none of that bookkeeping.

    `lo` / `hi` restrict the scan to matches that START at or after `lo`
    and END at or before `hi` (the whole input by default). The bytes
    outside the window are still context: anchors resolve against the
    full input.

    Threads are expanded in nondecreasing start order — the previous list
    is walked in order and the start closure re-seeded last — so the
    generation counter, which lets the FIRST claimant of a state win,
    hands every state its leftmost reachable start.

    Non-mutating: all working buffers are local to the call.
    """
    var out = List[_PikeOut[som]]()
    var num_states = len(nfa.states)
    if num_states == 0:
        return out^
    var input_len = len(input)

    var gen = List[Int](length=num_states, fill=0)
    var gen_counter = 0
    var current = List[Int](capacity=num_states)
    var next_states = List[Int](capacity=num_states)
    var ids = List[Int]()
    var current_som = List[Int]()
    var next_som = List[Int]()
    var id_som = List[Int]()
    var work = List[Int]()
    comptime if som:
        current_som.reserve(num_states)
        next_som.reserve(num_states)

    var stop = input_len if hi < 0 or hi > input_len else hi
    gen_counter += 1
    _pike_add[som](
        nfa,
        current,
        current_som,
        gen,
        gen_counter,
        nfa.start,
        lo,
        input,
        input_len,
        lo,
        ids,
        id_som,
        work,
    )
    if _mid_codepoint(nfa, input, lo):
        _drop_unicode_ids(nfa, ids, id_som)
    _flush[som](ids, id_som, lo, out)

    var pos = lo
    while pos < stop:
        var ch = UInt32(input.unsafe_get(pos))
        gen_counter += 1
        next_states.clear()
        ids.clear()
        comptime if som:
            next_som.clear()
            id_som.clear()

        for i in range(len(current)):
            var s = current.unsafe_get(i)
            ref state = nfa.states.unsafe_get(s)
            var kind = state.kind
            var ok: Bool
            match kind:
                case .char:
                    ok = ch == state.char_value
                case .any:
                    ok = ch != UInt32(CHAR_NEWLINE)
                case .charset:
                    ok = nfa.charsets.unsafe_get(state.charset_index).contains(
                        ch
                    )
                case _:
                    ok = False
            if ok:
                var start = 0
                comptime if som:
                    start = current_som.unsafe_get(i)
                _pike_add[som](
                    nfa,
                    next_states,
                    next_som,
                    gen,
                    gen_counter,
                    state.out1,
                    start,
                    input,
                    input_len,
                    pos + 1,
                    ids,
                    id_som,
                    work,
                )

        # All-match, unanchored: re-seed the start closure at the next
        # position so matches may begin anywhere.
        _pike_add[som](
            nfa,
            next_states,
            next_som,
            gen,
            gen_counter,
            nfa.start,
            pos + 1,
            input,
            input_len,
            pos + 1,
            ids,
            id_som,
            work,
        )

        var tmp = current^
        current = next_states^
        next_states = tmp^
        comptime if som:
            var tmp2 = current_som^
            current_som = next_som^
            next_som = tmp2^
        pos += 1
        if _mid_codepoint(nfa, input, pos):
            _drop_unicode_ids(nfa, ids, id_som)
        _flush[som](ids, id_som, pos, out)
        comptime if G.EARLY and not som:
            if len(ids) > 0 and gate.enough(rebind[List[SetMatch]](out)):
                return out^

    return out^


@always_inline
def set_pike_scan[
    origin: Origin, //
](nfa: NFA, input: Span[Byte, origin], lo: Int = 0) -> List[SetMatch]:
    """Scan the whole input, reporting every (id, end) per the contract —
    of the matches that start at or after `lo` (see `_pike_scan`)."""
    var gate = KeepScanning()
    return _pike_scan[som=False](nfa, input, gate, lo)


@always_inline
def set_pike_scan_until[
    origin: Origin, G: ReportGate, //
](nfa: NFA, input: Span[Byte, origin], mut gate: G, lo: Int = 0) -> List[
    SetMatch
]:
    """`set_pike_scan`, stopping when `gate` has enough. What is left in
    the result is for the caller to hand to `gate`."""
    return _pike_scan[som=False](nfa, input, gate, lo)


@always_inline
def set_pike_som_scan[
    origin: Origin, //
](nfa: NFA, input: Span[Byte, origin], lo: Int = 0, hi: Int = -1) -> List[
    SetSpan
]:
    """All-ends scan carrying start-of-match, for sets the reverse DFA
    cannot build (word boundaries, cap blowups).

    Same contract as `set_pike_scan` plus a leftmost `start` per report.
    `lo` / `hi` window the scan (see `_pike_scan`): the starts are then
    the leftmost ones that are `>= lo`.
    """
    var gate = KeepScanning()
    return _pike_scan[som=True](nfa, input, gate, lo, hi)


struct PikeReverse(Movable):
    """Leftward simulation of the union NFA from one pattern's MATCH
    state: `starts` answers "where can a match of `id` ending at `end`
    begin?" for sets the reverse DFA cannot serve (word boundaries, cap
    blowups).

    The mirror of `_pike_scan` with no starts to carry: the state set at
    position `p` holds every state from which MATCH is reachable over
    `input[p:end]`, so `p` is a start exactly when the pattern's fragment
    entry is in it. Anchors — word boundaries included — resolve exactly
    against `(input, p)`, as in the forward closure. `scan_spans` builds
    one per call, on its first question; the predecessor lists and the
    working buffers are then shared by every walk of that call.
    """

    var ready: Bool
    var pred_off: List[Int]
    var pred: List[Int]
    # The MATCH states of each id, chained: `match_of[id]`, then
    # `match_next[s]` until -1. An exact pattern has one; an approximate
    # one has a MATCH per layer (set_approx.mojo), and each accepts.
    var match_of: List[Int]
    var match_next: List[Int]
    var gen: List[Int]
    var gen_val: Int
    var cur: List[Int]
    var work: List[Int]

    def __init__(out self):
        self.ready = False
        self.pred_off = List[Int]()
        self.pred = List[Int]()
        self.match_of = List[Int]()
        self.match_next = List[Int]()
        self.gen = List[Int]()
        self.gen_val = 0
        self.cur = List[Int]()
        self.work = List[Int]()

    def _prepare(mut self, nfa: NFA):
        """Predecessors of every state (flat: counted, then filled) and
        the MATCH states of every id. LOOKAHEAD/LOOKBEHIND/BACKREF never
        reach a union NFA (set_prefilter.mojo widens them away)."""
        var n = len(nfa.states)
        self.match_of = List[Int](fill=-1, length=len(nfa.pattern_starts))
        self.match_next = List[Int](fill=-1, length=n)
        self.pred_off = List[Int](fill=0, length=n + 1)
        for s in range(n):
            ref st = nfa.states.unsafe_get(s)
            if st.kind == NFAStateKind.match:
                if st.report_id >= 0 and st.report_id < len(self.match_of):
                    self.match_next[s] = self.match_of[st.report_id]
                    self.match_of[st.report_id] = s
                continue
            if st.out1 >= 0 and st.out1 < n:
                self.pred_off[st.out1 + 1] += 1
            if st.kind == NFAStateKind.split and st.out2 >= 0 and st.out2 < n:
                self.pred_off[st.out2 + 1] += 1
        for t in range(n):
            self.pred_off[t + 1] += self.pred_off[t]
        self.pred = List[Int](fill=0, length=self.pred_off[n])
        # `gen` is the fill cursor here, and zeroed again below.
        self.gen = List[Int](fill=0, length=n)
        for s in range(n):
            ref st = nfa.states.unsafe_get(s)
            if st.kind == NFAStateKind.match:
                continue
            if st.out1 >= 0 and st.out1 < n:
                self.pred[self.pred_off[st.out1] + self.gen[st.out1]] = s
                self.gen[st.out1] += 1
            if st.kind == NFAStateKind.split and st.out2 >= 0 and st.out2 < n:
                self.pred[self.pred_off[st.out2] + self.gen[st.out2]] = s
                self.gen[st.out2] += 1
        for t in range(n):
            self.gen[t] = 0
        self.gen_val = 0
        self.ready = True

    def starts[
        origin: Origin, //
    ](
        mut self,
        nfa: NFA,
        input: Span[Byte, origin],
        id: Int,
        end: Int,
        floor: Int,
        mut bits: List[UInt64],
        off: Int,
    ):
        """`reverse_starts`' contract (set_reverse.mojo): set bit
        `p - floor` of the words at `bits[off...]` for every start
        `p >= floor` of a match of `id` ending at `end`."""
        if not self.ready:
            self._prepare(nfa)
        if id >= len(self.match_of) or self.match_of[id] < 0:
            return
        var entry = nfa.pattern_starts[id]
        var input_len = len(input)
        self.work.clear()
        var accept = self.match_of[id]
        while accept >= 0:
            self.work.append(accept)
            accept = self.match_next[accept]
        var pos = end
        while True:
            # Reverse epsilon closure at `pos`.
            self.gen_val += 1
            self.cur.clear()
            while len(self.work) > 0:
                var s = self.work.pop()
                if self.gen.unsafe_get(s) == self.gen_val:
                    continue
                self.gen.unsafe_set(s, self.gen_val)
                self.cur.append(s)
                if s == entry:
                    var bit = pos - floor
                    bits[off + (bit >> 6)] |= UInt64(1) << UInt64(bit & 63)
                for k in range(
                    self.pred_off.unsafe_get(s), self.pred_off.unsafe_get(s + 1)
                ):
                    var q = self.pred.unsafe_get(k)
                    ref qs = nfa.states.unsafe_get(q)
                    match qs.kind:
                        case .split | .save:
                            self.work.append(q)
                        case .anchor:
                            if _bt_check_anchor(
                                qs.anchor_type, input, input_len, pos
                            ):
                                self.work.append(q)
                        case _:
                            pass
            if pos <= floor:
                return
            # One byte to the left: the consuming predecessors that take
            # `input[pos - 1]`.
            var ch = UInt32(input.unsafe_get(pos - 1))
            for i in range(len(self.cur)):
                var t = self.cur.unsafe_get(i)
                for k in range(
                    self.pred_off.unsafe_get(t), self.pred_off.unsafe_get(t + 1)
                ):
                    var q = self.pred.unsafe_get(k)
                    ref qs = nfa.states.unsafe_get(q)
                    var ok: Bool
                    match qs.kind:
                        case .char:
                            ok = ch == qs.char_value
                        case .any:
                            ok = ch != UInt32(CHAR_NEWLINE)
                        case .charset:
                            ok = nfa.charsets.unsafe_get(
                                qs.charset_index
                            ).contains(ch)
                        case _:
                            ok = False
                    if ok:
                        self.work.append(q)
            if len(self.work) == 0:
                return
            pos -= 1
