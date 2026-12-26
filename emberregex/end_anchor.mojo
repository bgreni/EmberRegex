"""Patterns that every match leaves through `$`: found from the end.

A match of `[ \\t]+$` ends where the input does, and one of `(?m)[ \\t]+$`
where a line does. The forward engines try every blank; from the end there
is one place to look, or one per line, and the reverse automaton says at
the first byte whether anything ends there (Rust regex searches the first
kind this way too).

`$` alone: one reverse walk from the end of the input, of at most
END_WINDOW bytes, after which the forward engines take over (`a[^b]*$` in
a text without an `a` is their `memchr`, not a walk over all of it).

`(?m)$`: only when no match holds a newline, so that a walk ends with its
line, and when the bytes a match ends with are not what most lines end
with. The line ends are then looked for together with such a byte in front
of them (a two-byte `Fingerprint`)."""

from .raw import Raw
from .ast import AnchorKind
from .constants import CHAR_NEWLINE
from .fingerprint import (
    ByteBits,
    Fingerprint,
    _Offsets,
    _fingerprint_of,
    _state_set,
    bits_prob,
)
from .nfa import NFA, NFAStateKind
from .simd_kernels import HAS_FAST_BYTE_SHUFFLE

# Bytes a walk from the end of the input may take.
comptime END_WINDOW = 256
# Largest share in text of the bytes that a line's match may end with.
comptime END_MAX_LAST = 0.3


@fieldwise_init
struct EndPlan(Copyable, Movable, TrivialRegisterPassable):
    """Free of pointers. `kind` is `none` when the pattern is not one of
    these, else `eol` or `eol_multiline`."""

    var kind: AnchorKind
    var fp: Fingerprint
    """`eol_multiline`: a byte a match can end with, then a newline."""

    def __init__(out self):
        self = Self(AnchorKind.none, Fingerprint())


def build_end_plan(nfa: NFA, enabled: Bool) -> EndPlan:
    """Comptime: does every match end at the same `$`? Not for a pattern
    that can match empty, nor one no DFA can run."""
    var plan = EndPlan()
    var n = len(nfa.states)
    if not enabled or not HAS_FAST_BYTE_SHUFFLE or not nfa.can_use_dfa:
        return plan
    var sp = Raw(nfa.states.unsafe_ptr())
    # 1: MATCH is reached from here without a byte; 2: ...through a `$`.
    var mark_l = List[UInt8](unsafe_uninit_length=n + 1)
    var mark = Raw(mark_l.unsafe_ptr())
    for i in range(n):
        mark[unsafe_offset=i] = (
            1 if sp[unsafe_offset=i].kind == NFAStateKind.`match` else 0
        )

    @always_inline
    def at(s: Int) {imm mark, imm n} -> UInt8:
        return mark[unsafe_offset=s] if s >= 0 and s < n else 0

    var kind = AnchorKind.none
    var again = True
    while again:
        again = False
        for i in range(n - 1, -1, -1):
            ref st = sp[unsafe_offset=i]
            var m: UInt8
            match st.kind:
                case .char | .charset | .any | .`match`:
                    continue
                case .split:
                    m = at(st.out1) | at(st.out2)
                case .anchor:
                    m = at(st.out1)
                    if m & 1 != 0:
                        var k = st.anchor_type
                        if k == AnchorKind.eol or (
                            k == AnchorKind.eol_multiline
                        ):
                            if kind != AnchorKind.none and kind != k:
                                return plan
                            kind = k
                            m = 2
                case .save:
                    m = at(st.out1)
                case .backref | .lookahead | .lookbehind | .atomic | .cut:
                    return plan
            if m & ~mark[unsafe_offset=i] != 0:
                mark[unsafe_offset=i] |= m
                again = True
    if kind == AnchorKind.none or at(nfa.start) != 0:
        return plan
    var last = ByteBits(0)
    var any = ByteBits(0)
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        if not st.kind.is_consuming():
            continue
        var set = _state_set(nfa, i)
        any |= set
        var m = at(st.out1)
        if m & 1 != 0:
            return plan
        if m != 0:
            last |= set
    if kind == AnchorKind.eol_multiline:
        if (any[0] >> UInt64(CHAR_NEWLINE)) & 1 != 0 or (
            bits_prob(last) > END_MAX_LAST
        ):
            return plan
        var offs = _Offsets()
        offs.ok = True
        offs.branches = 1
        offs.length = 2
        offs.span = 2
        offs.sets.append(last)
        offs.sets.append(ByteBits(UInt64(1) << UInt64(CHAR_NEWLINE), 0, 0, 0))
        offs.probs.append(bits_prob(last))
        offs.probs.append(bits_prob(offs.sets[1]))
        plan.fp = _fingerprint_of(offs, False, 2, 1.0)
        if not plan.fp.valid:
            return plan
    plan.kind = kind
    return plan
