"""Streaming search for one pattern: `Regex.spans()` over text that
arrives in pieces.

    var st = RegexStream["[a-z]+@[a-z]+"]()
    var a = st.scan("mail bob@exa")   # []
    var b = st.scan("mple, or not")   # [(5, 16)]
    var c = st.close()                # []

Offsets are global. However the text is cut, the spans of all the calls
together are those of `spans()` on the whole of it.

**One forward walk, resumable.** The scan is the search verbs' own
leftmost-first table (static_lfdfa.mojo), walked in this file's loop so
that it can stop at the end of a write and go on in the next: a state, a
pending end and an offset are all it has to carry. Where the walk dies
with an end seen, that end is final; the reverse table recovers the
start, and the walk goes on behind the match. `$` and `\\b` are decided by
the byte that comes next, or by `close()`.

**The start is why a stream keeps text.** The reverse walk reads back over
the match, so the bytes a match could still begin at have to stay. Which
they are is asked of a third table: the reverse automaton of the pattern's
PREFIXES (`_prefix_nfa`). Walked back from the end of a write it accepts
at each position from which the bytes read so far begin a match, and the
leftmost of them is where the kept text starts. "The scan is back in its
start state" is not that question, although it looks like it: in `a*b`
the state after an `a` IS the start state, the same threads in the same
order, and the match began at the first `a`.

That walk is made when as much text has arrived as the last one left
behind, so all of them together read a constant multiple of the text.

**What cannot stream** is refused at compile time, by name, in
`_check_regex_streamable`.
"""

from std.memory import unsafe_memcpy
from std.os import abort

from .raw import max, min, range, span_cut
from .ast import AnchorKind
from .constants import CHAR_NEWLINE, is_word_byte
from .choices import _min_match_len
from .flags import RegexFlags
from .nfa import NFA, NFAState, NFAStateKind, _build_static_nfa
from .static_bytes import int_arr, static_bytes, table_bytes
from .static_dfa import (
    ACCEL_MIN_AVG,
    ACCEL_PROBATION,
    EDFA_EOL_AT_END,
    EDFA_EOL_AT_NEWLINE,
    EDFA_MATCH_IF_WORD,
    EDFA_PM_DEAD,
    EDFA_PM_SHIFT,
    EagerDFA,
    _edfa_accel_skip,
    _edfa_has_accel,
    _edfa_has_region,
    _edfa_region_skip,
    _edfa_skip_state,
    _edfa_start_after,
    _eol_continuation_crosses_anchor,
    _eol_ml_continuation_consumes,
    _wb_cont_reaches_bol,
    build_eager_dfa,
    edfa_id_dtype,
    edfa_pm_bytes,
)
from .static_lfdfa import build_lf_dfa
from .static_rdfa import RDFA, build_reverse_dfa, rdfa_find_start


enum StreamError(Writable):
    """Why a `RegexStream` or a `SetStream` took no more text."""

    case hold_exceeded
    """`RegexStream` only: a match could still begin more than `max_hold`
    bytes back. The stream gave that text up, so nothing it said from there
    on would be sure. `reset()` starts it over."""
    case closed
    """`close()` was called: the text had ended there. `reset()` starts
    the stream over."""

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .hold_exceeded:
                writer.write(
                    "RegexStream: a match could still begin more than"
                    " max_hold bytes back; the stream dropped that text."
                    " reset() starts it over"
                )
            case .closed:
                writer.write(
                    "RegexStream or SetStream: scan() or close() after"
                    " close(); reset() starts the stream over"
                )


def _stream_refusal(nfa: NFA) -> String:
    """Why the tables of a stream cannot run this NFA, or "". States and
    anchors are listed by what IS known to work, so a kind added later is
    refused until someone decides otherwise."""
    var has_wb = False
    for i in range(len(nfa.states)):
        match nfa.states[i].kind:
            case .char | .charset | .any | .split | .save | .match:
                pass
            case .anchor:
                match nfa.states[i].anchor_type:
                    case .bol | .eol | .bol_multiline | .eol_multiline:
                        pass
                    case (
                        .word_boundary
                        | .not_word_boundary
                        | .word_start
                        | .word_end
                        | .word_start_half
                        | .word_end_half
                    ):
                        has_wb = True
                    case _:
                        return (
                            "it uses an anchor the streaming tables do not"
                            " model"
                        )
            case .backref:
                return "it contains a backreference"
            case .lookahead | .lookbehind:
                return "it contains a lookaround"
            case .atomic | .cut:
                return "it contains an atomic group or a possessive quantifier"
    if not nfa.can_use_dfa:
        return "no DFA can run it"
    if _min_match_len(nfa, 1) == 0:
        return "it can match the empty string"
    if _eol_ml_continuation_consumes(nfa):
        return "it goes on matching behind a multiline '$'"
    if _eol_continuation_crosses_anchor(nfa):
        return "it has a '^' or a word boundary right behind a '$'"
    if has_wb and _wb_cont_reaches_bol(nfa):
        return "it has a '^' right behind a word boundary"
    return ""


def _check_regex_streamable(pattern: String, why: String) -> Bool:
    """Comptime gate for RegexStream: True, or a compile error that names
    the pattern and the reason."""
    if why.byte_length() > 0:
        abort(
            String(
                "RegexStream: '",
                pattern,
                "' cannot stream: ",
                why,
                ". Use Regex on the whole text.",
            )
        )
    return True


def _table_refusal(fits: Bool, starts_fit: Bool) -> String:
    """Why the tables did not build, or ""."""
    if not fits:
        return "its search tables have more states than the compile-time limit"
    if not starts_fit:
        return (
            "the table of its prefixes, which says how much text to keep, has"
            " more states than the compile-time limit"
        )
    return ""


def _prefix_nfa(nfa: NFA) -> NFA:
    """Comptime: an NFA for the texts that BEGIN some match of `nfa`, with
    every anchor taken to hold. A SPLIT to a MATCH goes in front of each
    consuming state: a thread that got there read such a text. Anchors
    become one-armed SPLITs, which admits more texts than can really go on
    to match; to keep a byte too many is safe, and a table without anchors
    needs neither the byte in front of a position nor the one behind."""
    var out = nfa.copy()
    var n = len(nfa.states)
    var accept = -1
    for i in range(n):
        if nfa.states.unsafe_ptr()[unsafe_offset=i].kind == NFAStateKind.match:
            accept = i
            break
    if accept < 0:
        accept = len(out.states)
        out.states.append(NFAState.match_state())
    for i in range(n):
        ref st = nfa.states.unsafe_ptr()[unsafe_offset=i]
        match st.kind:
            case .char | .charset | .any:
                out.states.append(st.copy())
                out.states.unsafe_ptr()[unsafe_offset=i] = NFAState.split_state(
                    len(out.states) - 1, accept
                )
            case .anchor:
                out.states.unsafe_ptr()[unsafe_offset=i] = NFAState.split_state(
                    st.out1, -1
                )
            case _:
                pass
    out.has_word_boundary = False
    return out^


def _flag_bytes(d: EagerDFA) -> String:
    """Comptime: one byte per state of `d`: its EDFA_* flags, with bit 7
    (`_FINAL`) on a match state no byte leads out of."""
    var out = String(unsafe_uninit_length=d.num_states)
    var p = out.unsafe_ptr_mut()
    for s in range(d.num_states):
        var f = d.flags[s] & 0x7F
        if s < d.num_match_states:
            var row = (
                Pointer(to=d.table[s * 256])
                .unsafe_bitcast[Int64]()
                .unsafe_load[width=256]()
            )
            if not row.ge(SIMD[DType.int64, 256](0)).reduce_or():
                f |= Int(_FINAL)
        Pointer(to=p[unsafe_offset=s]).unsafe_store(UInt8(f))
    return out^


comptime _FINAL: UInt8 = 0x80


struct _Walk(Copyable, Movable):
    """What the scan carries from one write to the next. Offsets are
    global."""

    var cur: Int
    """The state, as its row's byte offset in the walk table."""
    var last: Int
    """The end of the best match so far, not final yet, or -1."""
    var floor: Int
    """No match still to come begins before this."""
    var kept: Int
    """How much text the last look for the floor left."""
    var since: Int
    """How much has come in since then."""
    var done: Bool
    """Nothing can match any more: a `^` pattern behind its line."""

    def __init__(out self, start_state: Int):
        self.cur = start_state << EDFA_PM_SHIFT
        self.last = -1
        self.floor = 0
        self.kept = 0
        self.since = 0
        self.done = False


struct RegexStream[
    pattern: String,
    flags: RegexFlags = RegexFlags(),
    max_hold: Int = 64 << 20,
](Copyable, Movable):
    """`Regex[pattern, flags].spans()` over a text delivered in pieces.

    A match is reported by the call that makes it certain: at once where
    nothing could make it longer ("ERROR"), with the next byte where that
    decides (`\\\\d+`, or `$` and `\\\\b` at the end of a pattern), and by
    `close()` at the latest.

    The stream keeps the text from the first byte at which a match could
    still begin: nothing between matches, the current word for `\\\\w+@`,
    and everything behind an `a` for `(?s)a.*z`. When that is more than
    `max_hold` bytes after a write, the stream lets go of it (what is in
    memory, `held()`, can be up to twice that: see `_let_go`). `scan()`
    still returns what it found, and every later call raises
    `StreamError.hold_exceeded` until `reset()`: a match is never dropped
    in silence.

    Copying a stream forks it.
    """

    comptime _nfa = _build_static_nfa(Self.pattern, Self.flags.value)
    comptime _shape_ok = _check_regex_streamable(
        Self.pattern, _stream_refusal(Self._nfa)
    )
    # The classic table is not walked. Its determinization is the one with
    # a work budget, so it goes first and keeps a counted ladder
    # (`a{1,2000}b`) from the others, as in `Regex`.
    comptime _fwd = build_lf_dfa(
        Self._nfa,
        Self._shape_ok and build_eager_dfa(Self._nfa, Self._shape_ok).valid,
    )
    comptime _rev = build_reverse_dfa(Self._nfa, Self._fwd.valid)
    comptime _pre = build_reverse_dfa(
        _prefix_nfa(Self._nfa) if Self._rev.valid else NFA(), Self._rev.valid
    )
    comptime _stream_ok = _check_regex_streamable(
        Self.pattern, _table_refusal(Self._rev.valid, Self._pre.valid)
    )

    comptime _FWD = static_bytes[edfa_pm_bytes(Self._fwd)]()
    comptime _FWD_FLAGS = static_bytes[_flag_bytes(Self._fwd)]()
    comptime _REV = static_bytes[
        table_bytes[edfa_id_dtype(Self._rev.num_states)](
            Self._rev.table, Self._rev.num_states * 256
        )
    ]()
    comptime _REV_FLAGS = int_arr[DType.uint8, Self._rev.num_states](
        Self._rev.flags, 0
    )
    comptime _PRE = static_bytes[
        table_bytes[edfa_id_dtype(Self._pre.num_states)](
            Self._pre.table, Self._pre.num_states * 256
        )
    ]()
    comptime _PRE_FLAGS = int_arr[DType.uint8, Self._pre.num_states](
        Self._pre.flags, 0
    )

    # Does a match's start not depend on the byte behind its end? Then the
    # end of a write is no different from any other place to end at.
    comptime _end_free = (
        Self._rev.seed_at_end == Self._rev.seed_other
        and Self._rev.seed_at_nl == Self._rev.seed_other
        and Self._rev.seed_other_word == Self._rev.seed_other
    )
    # Does no position depend on the byte in front of it? Then a write that
    # finds nothing kept is walked where it lies, and only what has to stay
    # of it is copied.
    comptime _start_free = (
        not (Self._rev.any_bol0 or Self._rev.any_bolnl or Self._rev.any_wb)
        and Self._fwd.start_at_0 == Self._fwd.start_other
        and Self._fwd.start_after_nl == Self._fwd.start_other
        and Self._fwd.start_other_word == Self._fwd.start_other
    )

    var _walk_state: _Walk
    # The text kept, `_buf[0]` at global offset `_base`: from the floor on,
    # and one byte more in front of it unless `_start_free`.
    var _buf: List[Byte]
    var _base: Int
    var _offset: Int
    var _closed: Bool
    var _failed: Bool

    def __init__(out self):
        """A stream at offset 0."""
        comptime assert Self._stream_ok, "diagnosed at compile time"
        self._walk_state = _Walk(Self._fwd.start_at_0)
        self._buf = List[Byte]()
        self._base = 0
        self._offset = 0
        self._closed = False
        self._failed = False

    def reset(mut self):
        """Back to offset 0, with no text behind it."""
        self = Self()

    def offset(self) -> Int:
        """How much text the stream has been given."""
        return self._offset

    def held(self) -> Int:
        """How many bytes of it the stream keeps a copy of: up to twice
        `max_hold`, because text is only moved once half of it can go."""
        return len(self._buf)

    def scan(
        mut self, chunk: String
    ) raises StreamError -> List[Tuple[Int, Int]]:
        """Take the next piece of the text. Returns the (start, end) of
        each match it completes, as offsets into the whole text."""
        return self.scan(chunk.as_bytes())

    def scan[
        origin: Origin, //
    ](mut self, chunk: Span[Byte, origin]) raises StreamError -> List[
        Tuple[Int, Int]
    ]:
        """`scan` of a byte span, which may end inside a character."""
        self._check_open()
        var out = List[Tuple[Int, Int]]()
        var at = self._offset
        self._offset += len(chunk)
        if self._walk_state.done or len(chunk) == 0:
            return out^
        self._walk_state.since += len(chunk)
        var direct = False
        comptime if Self._start_free:
            direct = len(self._buf) == 0
        if direct:
            self._base = at
            Self._walk(self._walk_state, chunk, at, 0, out)
            Self._settle(self._walk_state, chunk, at, out)
            var keep = span_cut(chunk, self._walk_state.floor - at, len(chunk))
            if len(keep) <= Self.max_hold and not self._walk_state.done:
                self._buf.extend(keep)
            self._base = self._walk_state.floor
        else:
            var old = len(self._buf)
            self._buf.extend(chunk)
            Self._walk(self._walk_state, Span(self._buf), self._base, old, out)
            Self._settle(self._walk_state, Span(self._buf), self._base, out)
            self._let_go()
        if self._walk_state.done:
            self._buf = List[Byte]()
        elif self._offset - self._walk_state.floor > Self.max_hold:
            self._failed = True
            self._buf = List[Byte]()
        return out^

    def close(mut self) raises StreamError -> List[Tuple[Int, Int]]:
        """The text ends here. Returns the matches that only its end
        decides."""
        self._check_open()
        self._closed = True
        var out = List[Tuple[Int, Int]]()
        var text = Span(self._buf)
        ref w = self._walk_state
        while not w.done:
            comptime if Self._fwd.any_eol_end:
                var f = Self._FWD_FLAGS.ptr()[
                    unsafe_offset=w.cur >> EDFA_PM_SHIFT
                ]
                if (f & EDFA_EOL_AT_END) != 0:
                    w.last = self._offset
            if w.last < 0:
                break
            var pos = w.last - self._base
            Self._report(w, text, self._base, out)
            Self._walk(w, text, self._base, pos, out)
        self._buf = List[Byte]()
        return out^

    def _check_open(self) raises StreamError:
        if self._failed:
            raise StreamError.hold_exceeded
        if self._closed:
            raise StreamError.closed

    def _let_go(mut self):
        """Drop the kept text in front of the floor, once it is half of
        what there is: the moves then add up to less than the text."""
        var drop = self._walk_state.floor - self._base
        comptime if not Self._start_free:
            drop -= 1
        var n = len(self._buf)
        if drop <= 0 or drop * 2 < n:
            return
        # The part that stays is no longer than the part it moves over.
        var p = self._buf.unsafe_ptr()
        var rest = Pointer[Byte, ImmAnyOrigin](
            unsafe_from_address=Int(p) + drop
        )
        unsafe_memcpy(dest=p, src=rest, count=n - drop)
        self._buf.shrink(n - drop)
        self._base += drop

    @staticmethod
    @always_inline
    def _report[
        origin: Origin, //
    ](
        mut w: _Walk,
        text: Span[Byte, origin],
        base: Int,
        mut out: List[Tuple[Int, Int]],
    ):
        """The match that ends at `w.last` is final: find its start, and
        put the scan behind it."""
        var end = w.last - base
        var start = rdfa_find_start[
            d=Self._rev, table=Self._REV, flags=Self._REV_FLAGS
        ](text, end, max(w.floor - base, 0))
        debug_assert(start >= 0, "a match without a start")
        out.append((base + start, w.last))
        w.floor = w.last
        w.last = -1
        w.cur = (
            _edfa_start_after[Self._fwd](text.unsafe_get(end - 1))
            << EDFA_PM_SHIFT
        )

    @staticmethod
    @always_inline
    def _begins_at[
        origin: Origin, //
    ](text: Span[Byte, origin], end: Int, floor: Int) -> Int:
        """The leftmost position from `floor` on from which the text up to
        `end` begins a match."""
        return rdfa_find_start[
            d=Self._pre, table=Self._PRE, flags=Self._PRE_FLAGS
        ](text, end, floor)

    @staticmethod
    def _settle[
        origin: Origin, //
    ](
        mut w: _Walk,
        text: Span[Byte, origin],
        base: Int,
        mut out: List[Tuple[Int, Int]],
    ):
        """At the end of a write, `text` walked to its end: report a match
        nothing can change any more, and move the floor up."""
        if w.done:
            return
        var n = len(text)
        comptime if Self._end_free:
            if w.last == base + n:
                var f = Self._FWD_FLAGS.ptr()[
                    unsafe_offset=w.cur >> EDFA_PM_SHIFT
                ]
                if (f & _FINAL) != 0:
                    Self._report(w, text, base, out)
        var held = base + n - w.floor
        if held == 0:
            w.kept = 0
            w.since = 0
        elif w.since >= w.kept or held > Self.max_hold:
            var floor = max(w.floor - base, 0)
            var p = Self._begins_at(text, n, floor)
            if w.last >= 0:
                # The pending match, and the text behind its end that the
                # scan goes over again, stay as well.
                p = min(p, Self._begins_at(text, w.last - base, floor))
            w.floor = base + p
            w.kept = n - p
            w.since = 0

    @staticmethod
    def _walk[
        origin: Origin, //
    ](
        mut w: _Walk,
        text: Span[Byte, origin],
        base: Int,
        start: Int,
        mut out: List[Tuple[Int, Int]],
    ):
        """Scan `text` from `start` to its end, reporting what becomes
        certain on the way. `_edfa_walk_from`'s loops, except that a dead
        walk with an end seen is a match and not the end of the walk."""
        comptime d = Self._fwd
        comptime SH = EDFA_PM_SHIFT
        comptime accel = _edfa_has_accel(d) or _edfa_has_region(d)
        var tbl = Self._FWD.ptr()
        var flg = Self._FWD_FLAGS.ptr()
        var n = len(text)
        var pos = start
        var cur = w.cur
        var last = w.last - base if w.last >= 0 else -1
        var skips = 0
        var skipped = 0
        comptime for phase in range(2):
            comptime if phase == 1 or accel:
                while pos < n:
                    comptime if phase == 0:
                        var p0 = pos
                        var id = cur >> SH
                        if _edfa_skip_state[d](id):
                            pos = _edfa_accel_skip[d=d](text, id, pos, last)
                            comptime if _edfa_has_region(d):
                                pos = _edfa_region_skip[d=d](text, id, pos)
                                cur = id << SH
                            skips += 1
                            skipped += pos - p0
                            if (
                                skips >= ACCEL_PROBATION
                                and skipped < skips * ACCEL_MIN_AVG
                            ):
                                break
                            if pos >= n:
                                break
                    var b = text.unsafe_get(pos)
                    comptime if d.any_eol_nl:
                        if (
                            b == CHAR_NEWLINE
                            and (
                                flg[unsafe_offset=cur >> SH]
                                & EDFA_EOL_AT_NEWLINE
                            )
                            != 0
                        ):
                            last = pos
                    comptime if d.any_wb:
                        var id = cur >> SH
                        if UInt(id - d.num_match_states) < UInt(
                            d.num_cond_states
                        ):
                            var f = flg[unsafe_offset=id]
                            if ((f & EDFA_MATCH_IF_WORD) != 0) == is_word_byte(
                                b
                            ):
                                last = pos
                    var nxt = Int(
                        tbl.unsafe_offset((Int(b) << 1) + cur).unsafe_bitcast[
                            UInt16
                        ]()[]
                    )
                    if nxt == EDFA_PM_DEAD:
                        if last < 0:
                            w.done = True
                            return
                        w.last = base + last
                        Self._report(w, text, base, out)
                        pos = last
                        last = -1
                        cur = w.cur
                        continue
                    cur = nxt
                    pos += 1
                    if cur < (d.num_match_states << SH):
                        last = pos
        w.cur = cur
        w.last = base + last if last >= 0 else -1
