"""A comptime copy of an NFA that is cheap to read from.

A decl-level `comptime x = f(value, ...)` that the interpreter actually
runs pays twice for `value`. Once for the size of the interpreter heap of
the evaluation that PRODUCED it: `_build_static_nfa` runs the parser and,
for `\\p{..}` classes, walks the Unicode tables, and its result drags all
of that along. Measured on Mojo 1.3.0, one `nfa.states[i]` read:

    a fresh 462-state List[NFAState]              0.11 ms
    `([a-c]{150})([d-f]{150})` (305 states)        5.3 ms
    `(?u)(\\p{Lu})(\\p{Ll}+)` (462 states)        107 ms

and a copy made by a function that takes the NFA (`nfa.copy()`, a struct
holding only `nfa.states.copy()`) costs the same 107 ms, because its
producing evaluation had the heavy operand in its heap.

What cuts that chain is a value with no pointers in it. `nfa_pack`
flattens the NFA to `Int64` cells in a `String`, `static_bytes` turns that
into a string literal (a plain constant), and `nfa_unpack` rebuilds the NFA
from the literal in an evaluation whose heap holds nothing else. The copy
is field-for-field equal to the original (`test_nfa_runtime.mojo`
round-trips it).

The second bill is for the operand itself, and the light copy does not
remove it: ~25 us per NFA state per interpreted call, charged to
elaboration rather than to the interpreter's clock. That is why the
specialized backtracker no longer reads an NFA per state at all — it
reads one small record of the per-state plan (`sbt_state_plan`,
backtrack.mojo), which is cut out of the plan through a tree of literals
so that no read takes more than a few records. The light copy remains
what the plan's rare fallback (`_SbtSt.counted_direct`) hands to the
reference helpers, at decl level:

    comptime light = nfa_unpack(static_bytes[nfa_pack(nfa_full)]())

Whole-NFA analyses that are memoized on the original
(`split_cycle_flags`, `sbt_depth_plan`, `sbt_state_plan`) take the
original: one evaluation per pattern, and a cache hit costs nothing.
"""

from .ast import AnchorKind
from .charset import BITMAP_WIDTH, CharRange, CharSet
from .nfa import NFA, NFAState, NFAStateKind
from .static_bytes import table_bytes
from std.os import abort

comptime _HEADER_CELLS = 15
comptime _STATE_CELLS = 16
# negated, bitmap_valid, range count, then the bitmap one byte per cell.
comptime _CHARSET_FIXED_CELLS = 3 + BITMAP_WIDTH


def _kind_of_code(code: Int) -> NFAStateKind:
    """Inverse of `NFAStateKind.code()`. A code no kind has aborts: read
    as some default kind, a new kind missing here would be a silently
    wrong automaton."""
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
        case 9:
            return .backref
        case 10:
            return .atomic
        case 11:
            return .cut
        case _:
            abort(String("nfa_light: no NFAStateKind has code ", code))


def _anchor_of_code(code: Int) -> AnchorKind:
    """Inverse of `AnchorKind.code()`; aborts like `_kind_of_code`."""
    match code:
        case -1:
            return .none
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
        case 8:
            return .bol_crlf
        case 9:
            return .eol_crlf
        case 6:
            return .word_boundary_u
        case 7:
            return .not_word_boundary_u
        case 10:
            return .word_start
        case 11:
            return .word_end
        case 12:
            return .word_start_half
        case 13:
            return .word_end_half
        case 14:
            return .word_start_u
        case 15:
            return .word_end_u
        case 16:
            return .word_start_half_u
        case 17:
            return .word_end_half_u
        case _:
            abort(String("nfa_light: no AnchorKind has code ", code))


def nfa_pack(nfa: NFA) -> String:
    """Comptime: every field of `nfa` as little-endian `Int64` cells.

    Layout: `_HEADER_CELLS` header cells, `_STATE_CELLS` per state, then
    per charset `_CHARSET_FIXED_CELLS` plus two per range, then the three
    id lists.
    """
    var ns = len(nfa.states)
    var nc = len(nfa.charsets)
    # Sized up front and written through a raw pointer: an append costs
    # the comptime interpreter ~16 us and a `list[i]` read ~50, against
    # ~0.5 us for a pointer access — a property class's NFA has ~450
    # states and charsets with hundreds of ranges.
    var sp = nfa.states.unsafe_ptr()
    var cp = nfa.charsets.unsafe_ptr()
    var total = _HEADER_CELLS + ns * _STATE_CELLS
    for i in range(nc):
        total += _CHARSET_FIXED_CELLS + 2 * len(cp[unsafe_offset=i].ranges)
    total += (
        len(nfa.confirm_ids)
        + len(nfa.pattern_starts)
        + len(nfa.pattern_unicode)
    )
    var c = List[Int](unsafe_uninit_length=total)
    var p = c.unsafe_ptr()
    p[unsafe_offset=0] = ns
    p[unsafe_offset=1] = nc
    p[unsafe_offset=2] = nfa.start
    p[unsafe_offset=3] = nfa.group_count
    p[unsafe_offset=4] = Int(nfa.has_lazy)
    p[unsafe_offset=5] = Int(nfa.can_use_dfa)
    p[unsafe_offset=6] = Int(nfa.has_word_boundary)
    p[unsafe_offset=7] = Int(nfa.is_unicode)
    p[unsafe_offset=8] = nfa.start_anchor.code()
    p[unsafe_offset=9] = nfa.start_after_leading_anchor
    p[unsafe_offset=10] = len(nfa.confirm_ids)
    p[unsafe_offset=11] = len(nfa.pattern_starts)
    p[unsafe_offset=12] = len(nfa.pattern_unicode)
    p[unsafe_offset=13] = nfa.hidden_slots
    p[unsafe_offset=14] = Int(nfa.byte_part)
    var at = _HEADER_CELLS
    for i in range(ns):
        ref st = sp[unsafe_offset=i]
        p[unsafe_offset=at] = st.kind.code()
        p[unsafe_offset=at + 1] = Int(st.char_value)
        p[unsafe_offset=at + 2] = st.charset_index
        p[unsafe_offset=at + 3] = st.out1
        p[unsafe_offset=at + 4] = st.out2
        p[unsafe_offset=at + 5] = Int(st.greedy)
        p[unsafe_offset=at + 6] = st.save_slot
        p[unsafe_offset=at + 7] = st.anchor_type.code()
        p[unsafe_offset=at + 8] = st.sub_start
        p[unsafe_offset=at + 9] = Int(st.negated)
        p[unsafe_offset=at + 10] = st.lookbehind_len
        p[unsafe_offset=at + 11] = st.backref_group
        p[unsafe_offset=at + 12] = Int(st.icase)
        p[unsafe_offset=at + 13] = Int(st.icase_unicode)
        p[unsafe_offset=at + 14] = st.report_id
        p[unsafe_offset=at + 15] = st.lookbehind_max
        at += _STATE_CELLS
    for i in range(nc):
        ref cs = cp[unsafe_offset=i]
        var nr = len(cs.ranges)
        var rp = cs.ranges.unsafe_ptr()
        p[unsafe_offset=at] = Int(cs.negated)
        p[unsafe_offset=at + 1] = Int(cs.bitmap_valid)
        p[unsafe_offset=at + 2] = nr
        # The 32 bitmap bytes as 32 cells: one cast, one vector store.
        p.unsafe_bitcast[Int64]().unsafe_offset(at + 3).unsafe_store(
            cs.bitmap.cast[DType.int64]()
        )
        at += _CHARSET_FIXED_CELLS
        for r in range(nr):
            p[unsafe_offset=at] = Int(rp[unsafe_offset=r].lo)
            p[unsafe_offset=at + 1] = Int(rp[unsafe_offset=r].hi)
            at += 2
    for i in range(len(nfa.confirm_ids)):
        p[unsafe_offset=at] = nfa.confirm_ids[i]
        at += 1
    for i in range(len(nfa.pattern_starts)):
        p[unsafe_offset=at] = nfa.pattern_starts[i]
        at += 1
    for i in range(len(nfa.pattern_unicode)):
        p[unsafe_offset=at] = Int(nfa.pattern_unicode[i])
        at += 1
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
    nfa.hidden_slots = Int(p[unsafe_offset=13])
    nfa.byte_part = p[unsafe_offset=14] != 0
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
        st.lookbehind_max = Int(p[unsafe_offset=i + 15])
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
