"""Streaming and vectored scanning for pattern sets.

Comptime-only costs nothing here: the tables are already baked, and the
only runtime state is the automaton's own — which is exactly what a
stream has to carry between writes.

    var st = SetStream[PATTERNS]()
    var r1 = st.scan(chunk_a)        # offsets are GLOBAL
    var r2 = st.scan(chunk_b)
    var r3 = st.close()              # resolves end-of-stream anchors

**The stream runs on the bit-parallel NFA** regardless of which lane
block mode picks. That is a deliberate choice: the LimEx construction is
linear, so every set that can ride a DFA at all can also stream without
paying determinization, and the measured per-byte cost is at parity with
the multi-accept DFA anyway. One streaming implementation beats two.

**What cannot stream** (all refused at COMPILE time — a streaming API that
silently under- or over-reports would be worse than one that refuses):

- sets whose patterns use word boundaries, which keep them off the
  automaton lanes entirely (`can_use_dfa`);
- sets containing backreferences, lookaround, atomic groups, the line
  anchors of CRLF mode or `\\b` under UCP: block mode confirms the
  widened superset's candidates on the exact engine, and a stream has no
  confirm pass, so it would report unconfirmed superset matches;
- sets with a pattern that can match the empty string (`allow_empty`
  admits them to block mode only: the bit-parallel NFA has no position
  for a match that consumes nothing);
- sets whose union exceeds `BITNFA_POS_CAP` positions.

**Hyperscan's zero-width caveat, reproduced exactly — but only where it
applies.** A report's `nl` and `end` slices resolve against the byte
*after* the match ends, so for a set containing `$` or `(?m)$` a match
ending on the final byte of a write is held until the next write or
`close()`. Sets with no such anchor are detected at compile time and pay
no latency: their reports arrive in the write where the match ends.
Either way `close()` is what makes a stream's total output identical to
block mode's — which test_set_phase6 checks exhaustively over every 2-
and 3-way split.
"""

from std.os import abort

from .raw import range
from .set_bitnfa import (
    BitStreamState,
    bitnfa_stream_chunk,
    bitnfa_stream_close,
    bitnfa_stream_open,
)
from .parser import parse
from .set_engine import RegexSet
from .set_nfa import build_union_subset_nfa, matches_empty_buffer
from .set_pike import SetMatch
from .set_prefilter import widened_constructs
from .stream import StreamError


def _check_streamable(
    patterns: List[String],
    can_use_dfa: Bool,
    can_stream: Bool,
    needs_confirm: Bool,
    confirm_ids: List[Int],
) -> Bool:
    """Comptime gate for SetStream: returns True or aborts compilation
    with a diagnostic naming the offending pattern where possible.

    Runs entirely at compile time (referenced from a comptime decl); the
    per-pattern NFA rebuilds in the word-boundary branch only execute on
    the failure path, so streamable sets pay nothing.
    """
    if needs_confirm:
        var ids = String("")
        for k in range(len(confirm_ids)):
            var id = confirm_ids[k]
            if k > 0:
                ids += "; "
            ids += "pattern " + String(id) + " uses "
            var names = String()
            try:
                names = widened_constructs(parse(patterns[id]))
            except:
                pass
            # Otherwise `_open_byte_part` (set_nfa.mojo) put it on the list.
            ids += names if names else "(?-u:...) and can match empty"
        abort(
            String(
                "SetStream: ",
                ids,
                (
                    ". Streaming would report the unconfirmed widened superset."
                    " Use scan() in block mode, which confirms candidates"
                    " exactly."
                ),
            )
        )
    if not can_use_dfa:
        for i in range(len(patterns)):
            try:
                var one = build_union_subset_nfa(
                    patterns, [i], True, List[Int]()
                )
                if not one.can_use_dfa:
                    abort(
                        String(
                            "SetStream: pattern ",
                            i,
                            " ('",
                            patterns[i],
                            (
                                "') uses \\b/\\B, which keeps the set off the"
                                " automaton lanes; it cannot stream. Use"
                                " scan() in block mode."
                            ),
                        )
                    )
            except e:
                pass
        abort(
            "SetStream: this set cannot stream (word boundaries keep it"
            " off the automaton lanes). Use scan() in block mode."
        )
    if not can_stream:
        # A pattern that can match the empty string keeps the set off the
        # bit-parallel NFA whatever its size; say so instead of blaming
        # the position cap. Failure path only, like the rebuilds above.
        for i in range(len(patterns)):
            try:
                var one = build_union_subset_nfa(
                    patterns, [i], True, List[Int]()
                )
                if matches_empty_buffer(one, one.start):
                    abort(
                        String(
                            "SetStream: pattern ",
                            i,
                            " ('",
                            patterns[i],
                            (
                                "') can match the empty string, which keeps"
                                " the set off the streaming automaton; it"
                                " cannot stream. Use scan() in block mode."
                            ),
                        )
                    )
            except e:
                pass
        abort(
            "SetStream: this set cannot stream — its union exceeds"
            " BITNFA_POS_CAP positions. Split the set or use scan() in"
            " block mode."
        )
    return True


struct SetStream[patterns: List[String], allow_empty: Bool = False](
    Copyable, Movable
):
    """A resumable scan over a byte stream delivered in pieces.

    Copying a stream forks it (Hyperscan's `hs_copy_stream`); assigning a
    fresh one resets it (`hs_reset_stream`).
    """

    comptime _db = RegexSet[Self.patterns, Self.allow_empty]
    comptime _bn = Self._db._bitnfa
    comptime _K = Self._bn.lanes
    comptime _stream_ok = _check_streamable(
        Self.patterns,
        Self._db.nfa.can_use_dfa,
        Self._db._bitnfa.valid,
        Self._db._needs_confirm,
        Self._db._confirm_ids,
    )

    var _st: BitStreamState[Self._K]
    var _closed: Bool

    def __init__(out self):
        """Open a stream at global offset 0."""
        comptime assert Self._stream_ok, "diagnosed in _check_streamable"
        self._st = bitnfa_stream_open[d=Self._bn]()
        self._closed = False

    def reset(mut self):
        """Rewind to offset 0, discarding all stream state."""
        self._st = bitnfa_stream_open[d=Self._bn]()
        self._closed = False

    def offset(self) -> Int:
        """Global offset of the next byte the stream expects."""
        return self._st.offset

    def scan(mut self, input: String) raises StreamError -> List[SetMatch]:
        """Consume one write; report `(id, end)` at GLOBAL offsets. Raises
        `StreamError.closed` after `close()`."""
        return self.scan(input.as_bytes())

    def scan[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin]) raises StreamError -> List[SetMatch]:
        """Span overload of scan()."""
        self._check_open()
        var out = List[SetMatch]()
        bitnfa_stream_chunk[
            d=Self._bn,
            reach=Self._db._BN_REACH,
            ex_data=Self._db._BN_EX,
            ex_idx=Self._db._BN_EXIDX,
            pool=Self._db._BN_POOL,
            slices=Self._db._BN_SLICES,
        ](self._st, input, out)
        return out^

    def scan_vectored[
        origin: Origin, //
    ](mut self, chunks: List[Span[Byte, origin]]) raises StreamError -> List[
        SetMatch
    ]:
        """Scan a list of spans as if they were contiguous — Hyperscan's
        `hs_scan_vector`. Falls straight out of streaming."""
        self._check_open()
        var out = List[SetMatch]()
        for c in chunks:
            bitnfa_stream_chunk[
                d=Self._bn,
                reach=Self._db._BN_REACH,
                ex_data=Self._db._BN_EX,
                ex_idx=Self._db._BN_EXIDX,
                pool=Self._db._BN_POOL,
                slices=Self._db._BN_SLICES,
            ](self._st, c, out)
        return out^

    def close(mut self) raises StreamError -> List[SetMatch]:
        """Finish the stream: resolve end-of-stream anchors and flush the
        held step. A stream is only equivalent to block mode once this
        has been called. The text ends here: every later `scan()`,
        `scan_vectored()` or `close()` raises `StreamError.closed`, until
        `reset()`."""
        self._check_open()
        self._closed = True
        var out = List[SetMatch]()
        bitnfa_stream_close[
            d=Self._bn,
            pool=Self._db._BN_POOL,
            slices=Self._db._BN_SLICES,
        ](self._st, out)
        return out^

    @always_inline
    def _check_open(self) raises StreamError:
        if self._closed:
            raise StreamError.closed
