"""A comptime copy of an NFA that is cheap to read from.

The specialized backtracker is instantiated once per NFA state, and every
instantiation reads the comptime NFA several times at decl level
(`nfa.states[state_idx]`, `nfa.charsets[...]`, `_sbt_counted_shape(nfa,
state_idx)`, ...). Each of those is an interpreter call that takes the NFA
(or a List projected out of it) as an operand, and what such a call pays
for is not the size of the value: it is the size of the interpreter heap
of the evaluation that PRODUCED the value. `_build_static_nfa` runs the
parser and, for `\\p{..}` classes, walks the Unicode tables, and its
result drags all of that along. Measured on Mojo 1.3.0, one
`nfa.states[i]` read:

    a fresh 462-state List[NFAState]              0.11 ms
    `([a-c]{150})([d-f]{150})` (305 states)        5.3 ms
    `(?u)(\\p{Lu})(\\p{Ll}+)` (462 states)        107 ms

and a copy made by a function that takes the NFA (`nfa.copy()`, a struct
holding only `nfa.states.copy()`) costs the same 107 ms, because its
producing evaluation had the heavy operand in its heap. On that last
pattern the reads were 191 s of 219 s of interpreter time.

What does cut the chain is a value with no pointers in it. `nfa_pack`
flattens the NFA to `Int64` cells in a `String`, `static_bytes` turns that
into a string literal (a plain constant), and `nfa_unpack` rebuilds the NFA
from the literal in an evaluation whose heap holds nothing else. Reads
from the result cost what the fresh list does. The copy is field-for-field
equal to the original (`test_nfa_runtime.mojo` round-trips it), so the
backtracker's comptime helpers take it unchanged.

Use, at decl level (each step is a memoized apply, so a pattern pays for
the round trip once however many states are instantiated):

    comptime nfa_full = _build_static_nfa(pattern)
    comptime nfa = nfa_unpack(static_bytes[nfa_pack(nfa_full)]())

Whole-NFA analyses that are already memoized on the original
(`split_cycle_flags`, `sbt_depth_plan`) keep taking `nfa_full`: a cache
hit costs nothing, and re-running them on the copy would.
"""

from .ast import AnchorKind
from .charset import BITMAP_WIDTH, CharRange, CharSet
from .nfa import NFA, NFAState, NFAStateKind
from .static_bytes import table_bytes

comptime _HEADER_CELLS = 13
comptime _STATE_CELLS = 15
# negated, bitmap_valid, range count, then the bitmap one byte per cell.
comptime _CHARSET_FIXED_CELLS = 3 + BITMAP_WIDTH


def _kind_of_code(code: Int) -> NFAStateKind:
    """Inverse of `NFAStateKind.code()`."""
    match code:
        case 0:
            return .char
        case 1:
            return .charset
        case 2:
            return .any
        case 3:
            return .split
        case 4:
            return .match
        case 5:
            return .save
        case 6:
            return .anchor
        case 7:
            return .lookahead
        case 8:
            return .lookbehind
        case _:
            return .backref


def _anchor_of_code(code: Int) -> AnchorKind:
    """Inverse of `AnchorKind.code()`."""
    match code:
        case 0:
            return .bol
        case 1:
            return .eol
        case 2:
            return .word_boundary
        case 3:
            return .not_word_boundary
        case 4:
            return .bol_multiline
        case 5:
            return .eol_multiline
        case _:
            return .none


def nfa_pack(nfa: NFA) -> String:
    """Comptime: every field of `nfa` as little-endian `Int64` cells.

    Layout: `_HEADER_CELLS` header cells, `_STATE_CELLS` per state, then
    per charset `_CHARSET_FIXED_CELLS` plus two per range, then the three
    id lists.
    """
    var ns = len(nfa.states)
    var nc = len(nfa.charsets)
    var c = List[Int](capacity=_HEADER_CELLS + ns * _STATE_CELLS)
    c.append(ns)
    c.append(nc)
    c.append(nfa.start)
    c.append(nfa.group_count)
    c.append(Int(nfa.has_lazy))
    c.append(Int(nfa.can_use_dfa))
    c.append(Int(nfa.has_word_boundary))
    c.append(Int(nfa.is_unicode))
    c.append(nfa.start_anchor.code())
    c.append(nfa.start_after_leading_anchor)
    c.append(len(nfa.confirm_ids))
    c.append(len(nfa.pattern_starts))
    c.append(len(nfa.pattern_unicode))
    for i in range(ns):
        ref st = nfa.states[i]
        c.append(st.kind.code())
        c.append(Int(st.char_value))
        c.append(st.charset_index)
        c.append(st.out1)
        c.append(st.out2)
        c.append(Int(st.greedy))
        c.append(st.save_slot)
        c.append(st.anchor_type.code())
        c.append(st.sub_start)
        c.append(Int(st.negated))
        c.append(st.lookbehind_len)
        c.append(st.backref_group)
        c.append(Int(st.icase))
        c.append(Int(st.icase_unicode))
        c.append(st.report_id)
    for i in range(nc):
        ref cs = nfa.charsets[i]
        var nr = len(cs.ranges)
        c.append(Int(cs.negated))
        c.append(Int(cs.bitmap_valid))
        c.append(nr)
        var bm = cs.bitmap
        for b in range(BITMAP_WIDTH):
            c.append(Int(bm[b]))
        for r in range(nr):
            c.append(Int(cs.ranges[r].lo))
            c.append(Int(cs.ranges[r].hi))
    for i in range(len(nfa.confirm_ids)):
        c.append(nfa.confirm_ids[i])
    for i in range(len(nfa.pattern_starts)):
        c.append(nfa.pattern_starts[i])
    for i in range(len(nfa.pattern_unicode)):
        c.append(Int(nfa.pattern_unicode[i]))
    return table_bytes[DType.int64](c, len(c))


def nfa_unpack_from[origin: Origin, //](p: Pointer[Int64, origin]) -> NFA:
    """The NFA `nfa_pack` flattened, rebuilt from its cells."""
    var nfa = NFA()
    var ns = Int(p[unsafe_offset=0])
    var nc = Int(p[unsafe_offset=1])
    nfa.start = Int(p[unsafe_offset=2])
    nfa.group_count = Int(p[unsafe_offset=3])
    nfa.has_lazy = p[unsafe_offset=4] != 0
    nfa.can_use_dfa = p[unsafe_offset=5] != 0
    nfa.has_word_boundary = p[unsafe_offset=6] != 0
    nfa.is_unicode = p[unsafe_offset=7] != 0
    nfa.start_anchor = _anchor_of_code(Int(p[unsafe_offset=8]))
    nfa.start_after_leading_anchor = Int(p[unsafe_offset=9])
    var n_confirm = Int(p[unsafe_offset=10])
    var n_starts = Int(p[unsafe_offset=11])
    var n_unicode = Int(p[unsafe_offset=12])
    var i = _HEADER_CELLS
    nfa.states.reserve(ns)
    for _ in range(ns):
        var st = NFAState(_kind_of_code(Int(p[unsafe_offset=i])))
        st.char_value = UInt32(p[unsafe_offset=i + 1])
        st.charset_index = Int(p[unsafe_offset=i + 2])
        st.out1 = Int(p[unsafe_offset=i + 3])
        st.out2 = Int(p[unsafe_offset=i + 4])
        st.greedy = p[unsafe_offset=i + 5] != 0
        st.save_slot = Int(p[unsafe_offset=i + 6])
        st.anchor_type = _anchor_of_code(Int(p[unsafe_offset=i + 7]))
        st.sub_start = Int(p[unsafe_offset=i + 8])
        st.negated = p[unsafe_offset=i + 9] != 0
        st.lookbehind_len = Int(p[unsafe_offset=i + 10])
        st.backref_group = Int(p[unsafe_offset=i + 11])
        st.icase = p[unsafe_offset=i + 12] != 0
        st.icase_unicode = p[unsafe_offset=i + 13] != 0
        st.report_id = Int(p[unsafe_offset=i + 14])
        nfa.states.append(st^)
        i += _STATE_CELLS
    nfa.charsets.reserve(nc)
    for _ in range(nc):
        var cs = CharSet()
        cs.negated = p[unsafe_offset=i] != 0
        cs.bitmap_valid = p[unsafe_offset=i + 1] != 0
        var nr = Int(p[unsafe_offset=i + 2])
        # The 32 bitmap bytes are 32 cells: one vector load, one cast.
        cs.bitmap = (
            p.unsafe_offset(i + 3)
            .unsafe_load[width=BITMAP_WIDTH]()
            .cast[DType.uint8]()
        )
        i += _CHARSET_FIXED_CELLS
        cs.ranges.reserve(nr)
        for _ in range(nr):
            cs.ranges.append(
                CharRange(
                    UInt32(p[unsafe_offset=i]), UInt32(p[unsafe_offset=i + 1])
                )
            )
            i += 2
        nfa.charsets.append(cs^)
    for _ in range(n_confirm):
        nfa.confirm_ids.append(Int(p[unsafe_offset=i]))
        i += 1
    for _ in range(n_starts):
        nfa.pattern_starts.append(Int(p[unsafe_offset=i]))
        i += 1
    for _ in range(n_unicode):
        nfa.pattern_unicode.append(p[unsafe_offset=i] != 0)
        i += 1
    return nfa^


def nfa_unpack(cells: StringLiteral) -> NFA:
    """Comptime: the light copy, from the literal `static_bytes` made of
    `nfa_pack`'s cells."""
    return nfa_unpack_from(cells.ptr().unsafe_bitcast[Int64]())
