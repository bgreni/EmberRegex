"""Pattern optimization: literal prefix extraction.

Extracts constant byte prefixes from NFA patterns for fast search
skip-ahead. A literal prefix is the sequence of bytes that every
match must start with.
"""

from .raw import Raw
from .constants import CHAR_NEWLINE
from .nfa import NFA, NFAStateKind, split_cycle_flags
from .charset import BITMAP_WIDTH
from .flags import RegexFlags
from .static_bytes import pack_int_lists, table_bytes, unpack_int_lists
from std.collections import Array
from std.memory import bitcast


def extract_literal_prefix(nfa: NFA) -> List[UInt8]:
    """Extract the literal byte prefix from the NFA start state.

    Follows the unique path from the start state, collecting CHAR states.
    Stops at any branch (SPLIT), variable-width match (ANY, CHARSET),
    or end of pattern. No-op SPLITs (out2 == -1, e.g. from empty inline
    flag groups like `(?s)`) are treated as epsilon transitions.
    """
    var prefix = List[UInt8]()
    var n = len(nfa.states)
    # States through a raw pointer (see CLAUDE.md, comptime cost rules):
    # every walk in this file runs in the comptime interpreter once per
    # pattern, where `nfa.states[i]` costs ~50 us and a pointer read 0.5.
    var sp = Raw(nfa.states.unsafe_ptr())
    var state_idx = nfa.start
    while state_idx >= 0 and state_idx < n:
        ref st = sp[unsafe_offset=state_idx]
        match st.kind:
            case .char:
                prefix.append(UInt8(st.char_value))
                state_idx = st.out1
            case .save:
                # Skip capture markers, follow through
                state_idx = st.out1
            case .anchor:
                # Skip anchors, follow through
                state_idx = st.out1
            case .split if st.out2 == -1:
                # No-op SPLIT — single live arm, follow it
                state_idx = st.out1
            case _:
                # SPLIT, ANY, CHARSET, MATCH, LOOKAHEAD, etc. — stop
                break
    return prefix^


struct FilterPrefix(Copyable, Movable):
    """Longest known per-position byte filter at the pattern start: exact
    bytes plus ASCII case-pair positions (the shape (?i) literals compile
    to) and single-byte charsets.

    A superset of the exact literal prefix — used only for candidate
    SCANNING (the engine verifies at every candidate), never for the
    verification-free literal paths (simd literal, sandwich), which keep
    the exact prefix."""

    var bytes: List[UInt8]  # lowercase byte at caseless positions
    var caseless: List[Bool]

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.caseless = List[Bool]()


def _charset_filter_byte(nfa: NFA, cs_idx: Int) -> Tuple[Int, Bool]:
    """Comptime: classify a charset as a filterable position — (byte,
    False) for a single member, (upper byte, True) for a pair differing
    only in bit 0x20 (the shape (?i) literals compile to), (-1, False)
    otherwise.

    Member bytes come from the bitmap (ranges aren't reliably readable at
    comptime); bails past two members."""
    ref cs = nfa.charsets[cs_idx]
    if cs.negated:
        return (-1, False)
    var b0 = -1
    var b1 = -1
    var count = 0
    for b in range(256):
        if (cs.bitmap[b >> 3] & (UInt8(1) << UInt8(b & 7))) != 0:
            count += 1
            if count == 1:
                b0 = b
            elif count == 2:
                b1 = b
            else:
                break
    if count == 1:
        return (b0, False)
    if count == 2 and b1 == b0 + 32 and (b0 & 0x20) == 0:
        # Any pair differing only in bit 0x20 folds exactly via |0x20:
        # ASCII case pairs, and the continuation bytes of Cyrillic ones
        # (`(?iu)и` is D0 {98, B8}).
        return (b1, True)  # the lowercase member
    return (-1, False)


def extract_filter_prefix(nfa: NFA) -> FilterPrefix:
    """Comptime: walk the unique path from the start collecting filterable
    positions. CHAR contributes an exact byte; a non-negated CHARSET
    contributes an exact byte (single member) or a caseless position
    (exactly {C, c} for an ASCII letter); SAVE/ANCHOR/no-op SPLITs pass
    through. A two-armed SPLIT contributes the longest prefix COMMON to
    both arms (`(?m)^Sherlock Holmes|Sherlock Holmes$` starts with
    "Sherlock Holmes" either way: anchors are zero-width), and ends the
    walk. Anything else ends the filter."""
    var fp = FilterPrefix()
    _filter_prefix_from(nfa, nfa.start, _FILTER_SPLIT_DEPTH, fp)
    return fp^


# Nested alternations the common-prefix rule descends into. Also what
# bounds the walk into a loop body, which re-enters its own SPLIT.
comptime _FILTER_SPLIT_DEPTH = 3


def _filter_prefix_from(nfa: NFA, start: Int, depth: Int, mut fp: FilterPrefix):
    """`extract_filter_prefix` from `start`, appending to `fp`."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var state_idx = start
    while state_idx >= 0 and state_idx < n:
        ref st = sp[unsafe_offset=state_idx]
        match st.kind:
            case .char:
                if st.char_value >= 256:
                    break
                fp.bytes.append(UInt8(st.char_value))
                fp.caseless.append(False)
                state_idx = st.out1
            case .charset:
                var fb = _charset_filter_byte(nfa, st.charset_index)
                if fb[0] < 0:
                    break
                fp.bytes.append(UInt8(fb[0]))
                fp.caseless.append(fb[1])
                state_idx = st.out1
            case .save | .anchor | .atomic | .cut:
                state_idx = st.out1
            case .split if st.out2 == -1:
                state_idx = st.out1
            case .split if depth > 0:
                var a = FilterPrefix()
                var b = FilterPrefix()
                _filter_prefix_from(nfa, st.out1, depth - 1, a)
                _filter_prefix_from(nfa, st.out2, depth - 1, b)
                var k = 0
                while (
                    k < len(a.bytes)
                    and k < len(b.bytes)
                    and a.bytes[k] == b.bytes[k]
                    and a.caseless[k] == b.caseless[k]
                ):
                    fp.bytes.append(a.bytes[k])
                    fp.caseless.append(a.caseless[k])
                    k += 1
                break
            case _:
                break


def is_pure_literal(nfa: NFA) -> Bool:
    """Return True if the entire pattern is a fixed literal string with no
    alternation, quantifiers, anchors, or other constructs."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var state_idx = nfa.start
    while state_idx >= 0 and state_idx < n:
        ref st = sp[unsafe_offset=state_idx]
        match st.kind:
            case .char | .save:
                state_idx = st.out1
            case .match:
                return True
            case _:
                return False
    return False


def is_byte_chain(nfa: NFA, n: Int) -> Bool:
    """Comptime: is a match `n` bytes, one state after the other, and nothing
    else? With `extract_filter_prefix` of that length what the filter admits
    is a match (`(?i)hello`; its positions are exactly the states' bytes)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = nfa.start
    var left = n
    while True:
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset:
                left -= 1
                s = st.out1
            case .split if st.out2 == -1:
                s = st.out1
            case .match:
                return left == 0
            case _:
                return False


# Teddy verifies every literal at each candidate position, and the masks
# carry one bucket bit per literal — 8 bits bounds the set.
comptime TEDDY_MAX_LITERALS = 8


struct LiteralAlt(Copyable, Movable):
    """A pattern that is exactly an alternation of plain literals
    (`cat|dog|bird`), extracted for the Teddy multi-literal engine.

    A position may fold one bit (`fold`, 0 when exact): it admits the
    stored byte, which has that bit set, and the byte with it clear —
    0x20 for (?i) case pairs, and in a prefilter any single-bit pair.
    Masks admit both, verification tests `(x | fold) == byte`."""

    var valid: Bool
    var lits: List[List[Int]]  # byte values per literal, pattern order
    var fold: List[List[Int]]  # parallel per-byte fold bits
    var min_len: Int

    def __init__(out self):
        self.valid = False
        self.lits = List[List[Int]]()
        self.fold = List[List[Int]]()
        self.min_len = 0


def literal_alt_pack(alt: LiteralAlt) -> String:
    """Comptime: every field of `alt` as little-endian `Int64` cells, the
    form `static_bytes` turns into a literal (see `literal_alt_unpack`)."""
    var c = List[Int]()
    c.append(Int(alt.valid))
    c.append(alt.min_len)
    pack_int_lists(c, alt.lits)
    pack_int_lists(c, alt.fold)
    return table_bytes[DType.int64](c, len(c))


def literal_alt_unpack(cells: StringLiteral) -> LiteralAlt:
    """Comptime: a field-for-field copy of the `LiteralAlt` that
    `literal_alt_pack` flattened, for the Teddy walkers to read.

    They unroll per literal and per byte (`_lit_at`), each step a
    decl-level read, and such a read costs as much as the heap of the
    evaluation that PRODUCED the value: the extractors
    take the NFA, so every `lit[j]` paid for the whole NFA again — 25-55 ms
    each behind a set's union NFA. The copy is rebuilt from a literal, in
    an evaluation with nothing else in its heap. Use at decl level:

        comptime alt = literal_alt_unpack(
            static_bytes[literal_alt_pack(alt_full)]()
        )
    """
    return literal_alt_unpack_from(cells.ptr().unsafe_bitcast[Int64]())


def literal_alt_unpack_from[
    origin: Origin, //
](p: Pointer[Int64, origin]) -> LiteralAlt:
    """The `LiteralAlt` `literal_alt_pack` flattened, rebuilt from its
    cells."""
    var alt = LiteralAlt()
    alt.valid = p[unsafe_offset=0] != 0
    alt.min_len = Int(p[unsafe_offset=1])
    var at = 2
    alt.lits = unpack_int_lists(p, at)
    alt.fold = unpack_int_lists(p, at)
    return alt^


def _alt_heads(nfa: NFA) -> List[Int]:
    """Comptime: the branch heads of the SPLIT tree the start expands into
    (through no-op SPLITs and SAVEs), when every leaf is a CHAR or a
    filterable CHARSET and there are 2..TEDDY_MAX_LITERALS of them; empty
    otherwise. The expansion budget rejects quantifier cycles (which
    revisit SPLITs indefinitely)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var num_states = len(nfa.states)
    var heads = List[Int]()
    var stack: List[Int] = [nfa.start]
    var budget = 4 * TEDDY_MAX_LITERALS
    while len(stack) > 0:
        budget -= 1
        if budget < 0:
            return List[Int]()
        var s = stack.pop()
        if s < 0 or s >= num_states:
            return List[Int]()
        var kind = sp[unsafe_offset=s].kind
        match kind:
            case .split:
                if sp[unsafe_offset=s].out2 == -1:
                    stack.append(sp[unsafe_offset=s].out1)
                else:
                    stack.append(sp[unsafe_offset=s].out2)
                    stack.append(sp[unsafe_offset=s].out1)
            case .save:
                stack.append(sp[unsafe_offset=s].out1)
            case .char:
                heads.append(s)
            case .charset if (
                _charset_filter_byte(nfa, sp[unsafe_offset=s].charset_index)[0]
                >= 0
            ):
                heads.append(s)  # (?i) case pair or single-member charset
            case _:
                return List[Int]()
    if len(heads) < 2 or len(heads) > TEDDY_MAX_LITERALS:
        return List[Int]()
    return heads^


def _chain_byte(nfa: NFA, s: Int) -> Tuple[Int, Int]:
    """Comptime: (byte, fold) of a CHAR / filterable-CHARSET state, or
    (-1, 0)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var kind = sp[unsafe_offset=s].kind
    if kind == NFAStateKind.char and sp[unsafe_offset=s].char_value < 256:
        return (Int(sp[unsafe_offset=s].char_value), 0)
    if kind == NFAStateKind.charset:
        var fb = _charset_filter_byte(nfa, sp[unsafe_offset=s].charset_index)
        if fb[0] >= 0:
            return (fb[0], 0x20 if fb[1] else 0)
    return (-1, 0)


def _lit_chain[
    lossy: Bool = False
](
    nfa: NFA, head: Int, cap: Int, mut bytes: List[Int], mut fold: List[Int]
) -> Bool:
    """Comptime: append to `bytes` (and the parallel fold bits) the
    literal bytes of the CHAR / filterable-CHARSET chain from `head`,
    through SAVEs and no-op SPLITs, stopping at the first other state or
    at `cap` bytes. True when the chain stopped at MATCH and is exact.

    `lossy` (prefilters only) also crosses a two-armed SPLIT whose arms
    are equal-length byte runs meeting at one state and differing per
    position in at most one bit — the (?iu) orbit of `р`, D0 A0 | D1 80,
    becomes D1/0x01, A0/0x20 — at the price of admitting the cross
    product (D0 80); such a chain never reports MATCH."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var num_states = len(nfa.states)
    var s = head
    var steps = 0
    var exact = True
    var ended_at_match = False
    while len(bytes) < cap:
        steps += 1
        if steps > num_states or s < 0 or s >= num_states:
            break
        var kind = sp[unsafe_offset=s].kind
        var cb = _chain_byte(nfa, s)
        if cb[0] >= 0:
            bytes.append(cb[0])
            fold.append(cb[1])
            s = sp[unsafe_offset=s].out1
        elif kind == NFAStateKind.save:
            s = sp[unsafe_offset=s].out1
        elif kind == NFAStateKind.split and sp[unsafe_offset=s].out2 == -1:
            s = sp[unsafe_offset=s].out1
        elif lossy and kind == NFAStateKind.split:
            var a = sp[unsafe_offset=s].out1
            var b = sp[unsafe_offset=s].out2
            var rb = List[Int]()
            var rf = List[Int]()
            while a != b and len(rb) < 4 and a >= 0 and b >= 0:
                var x = _chain_byte(nfa, a)
                var y = _chain_byte(nfa, b)
                if x[0] < 0 or y[0] < 0:
                    break
                var d = x[0] ^ y[0]
                if x[1] == y[1] and d == 0:
                    rb.append(x[0])
                    rf.append(x[1])
                elif x[1] == 0 and y[1] == 0 and (d & (d - 1)) == 0:
                    rb.append(x[0] | y[0])
                    rf.append(d)
                else:
                    break
                a = sp[unsafe_offset=a].out1
                b = sp[unsafe_offset=b].out1
            if a != b or len(rb) == 0:
                break
            for i in range(len(rb)):
                if len(bytes) < cap:
                    bytes.append(rb[i])
                    fold.append(rf[i])
            exact = False
            s = a
        else:
            ended_at_match = kind == NFAStateKind.match
            break
    return ended_at_match and exact


def extract_literal_alternation(nfa: NFA) -> LiteralAlt:
    """Comptime: detect a pure alternation of 2..TEDDY_MAX_LITERALS plain
    literals.

    The start must expand (through no-op SPLITs and SAVEs) into a SPLIT
    tree whose leaves are CHAR chains ending at MATCH. Anything else —
    anchors, charsets, quantifier cycles, empty branches, nested
    alternation mid-chain — invalidates the extraction.
    """
    var result = LiteralAlt()
    var num_states = len(nfa.states)
    var heads = _alt_heads(nfa)
    if len(heads) == 0:
        return result^

    var min_len = num_states  # any literal is shorter than the NFA
    for h in heads:
        # A chain has fewer bytes than the NFA has states, so this cap
        # never cuts one short of MATCH.
        var bytes = List[Int]()
        var fold = List[Int]()
        if not _lit_chain(nfa, h, num_states, bytes, fold) or len(bytes) == 0:
            return result^
        if len(bytes) < min_len:
            min_len = len(bytes)
        result.lits.append(bytes^)
        result.fold.append(fold^)
    result.min_len = min_len
    result.valid = True
    return result^


def extract_alt_prefix(nfa: NFA) -> LiteralAlt:
    """Comptime: detect a *required* alternation-of-literals prefix — the
    pattern starts with a SPLIT tree whose every arm begins with >= 2
    literal CHAR bytes (`(?:GET|POST|PUT) /...`). Unlike
    extract_literal_alternation the chains need not reach MATCH: they are
    truncated at the first non-literal state (or at 8 bytes) and serve as
    a Teddy *prefilter* — every match must start with one of the chains,
    and the engine verifies at each candidate.

    Invalid when the whole pattern is already a literal alternation (the
    full Teddy engine owns that), when any arm starts with a non-CHAR
    state, or when more than TEDDY_MAX_LITERALS arms exist."""
    var result = LiteralAlt()
    var heads = _alt_heads(nfa)
    if len(heads) == 0:
        return result^

    comptime CHAIN_CAP = 8  # verification cost bound per candidate
    var min_len = CHAIN_CAP
    var all_end_at_match = True
    for h in heads:
        var bytes = List[Int]()
        var fold = List[Int]()
        var at_match = _lit_chain[lossy=True](nfa, h, CHAIN_CAP, bytes, fold)
        if len(bytes) < 2:
            return result^  # a 1-byte arm filters no better than the bitmap
        if not at_match:
            all_end_at_match = False
        if len(bytes) < min_len:
            min_len = len(bytes)
        result.lits.append(bytes^)
        result.fold.append(fold^)
    if all_end_at_match:
        # Whole-pattern literal alternation: the full Teddy engine's
        # territory (extract_literal_alternation), not a prefilter.
        return LiteralAlt()
    result.min_len = min_len
    result.valid = True
    return result^


def _match_unreachable_without_byte(
    nfa: NFA, byte: Int, mut stamp: List[Int], mut stack: List[Int]
) -> Bool:
    """DFS from start, treating CHAR(byte) states as blocked.

    Returns True if no MATCH state is reachable from start when every
    CHAR state matching `byte` is removed from the NFA. The caller owns
    the scratch: `stamp` (one entry per state, none equal to `byte`
    on entry — it is the visited mark of this call) and `stack` (two
    entries per state plus one: a state is expanded once and pushes at
    most two).

    What a positive lookahead asks for lies behind the match's start too:
    a path goes on past one only when its body has a way around the byte.
    """
    return not _match_reachable_from(
        nfa, nfa.start, byte, stamp.unsafe_ptr(), stack.unsafe_ptr(), 0
    )


def _match_reachable_from[
    o1: MutOrigin, o2: MutOrigin, //
](
    nfa: NFA,
    start: Int,
    byte: Int,
    seen: Pointer[Int, o1],
    st: Pointer[Int, o2],
    base: Int,
) -> Bool:
    """`_match_unreachable_without_byte`'s walk from `start`, on the stack
    from `base` up. A lookahead's body shares no state with what is around
    it, so one visited mark serves both."""
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    st[unsafe_offset=base] = start
    var top = base + 1
    while top > base:
        top -= 1
        var s = st[unsafe_offset=top]
        if s < 0 or s >= num_states or seen[unsafe_offset=s] == byte:
            continue
        ref x = sp[unsafe_offset=s]
        match x.kind:
            case .char:
                # Block CHAR states matching the candidate byte
                if Int(x.char_value) == byte:
                    continue
                seen[unsafe_offset=s] = byte
                st[unsafe_offset=top] = x.out1
                top += 1
            case .match:
                return True
            case .split:
                seen[unsafe_offset=s] = byte
                st[unsafe_offset=top] = x.out1
                st[unsafe_offset=top + 1] = x.out2
                top += 2
            case .lookahead if not x.negated:
                seen[unsafe_offset=s] = byte
                if _match_reachable_from(nfa, x.sub_start, byte, seen, st, top):
                    st[unsafe_offset=top] = x.out1
                    top += 1
            case _:
                # ANY/CHARSET/SAVE/ANCHOR/LOOKAHEAD/LOOKBEHIND/BACKREF
                # all have a single out1 successor in the control-flow
                # graph.
                seen[unsafe_offset=s] = byte
                st[unsafe_offset=top] = x.out1
                top += 1
    return False


def _char_behind(nfa: NFA, start: Int) -> Int:
    """The one byte that is consumed next from `start`, looking through
    SAVEs, or -1."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var s = start
    while True:
        assert 0 <= s < len(nfa.states), "a way on that leads nowhere"
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char:
                return Int(st.char_value) if st.char_value < 256 else -1
            case .save:
                s = st.out1
            case _:
                return -1


def extract_required_byte(
    nfa: NFA,
    skip: SIMD[DType.uint8, BITMAP_WIDTH] = SIMD[DType.uint8, BITMAP_WIDTH](0),
) -> Int:
    """Return a byte value that must appear in the input for any match,
    or -1 if no such byte can be determined.

    A byte b is required when every path from the NFA start state to a
    MATCH state must traverse at least one CHAR state whose char_value
    equals b. When found, callers can SIMD-scan for b and fast-fail if
    absent. Bytes in `skip` are not candidates (a caller's other scan
    already fails fast on them). Of several, the rarest in text
    (PROBE_RANKS): the likeliest one to be missing.

    With a `skip` the caller has a literal prefix, no scan for a literal
    further on, and looks for the byte with what follows it
    (extract_required_next). A byte with one other always behind it then
    counts as the pair: `<(\\w+)[^>]*/>` asks for the `/` of `/>`, not for
    the `>`, which is rarer and which every tag has.
    """
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var pairs = skip.reduce_or() != 0
    var score_l = List[Int](unsafe_uninit_length=256)
    var score = Raw(score_l.unsafe_ptr())
    var ranks = PROBE_RANKS
    # Collect candidate bytes from CHAR states (skip non-ASCII codepoints)
    var seen = SIMD[DType.uint8, BITMAP_WIDTH](0)
    for i in range(num_states):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .char:
                if st.char_value < 256:
                    var ch = Int(st.char_value)
                    var bit = UInt8(1) << UInt8(ch & 7)
                    var rank = Int(ranks[ch])
                    if pairs:
                        var next = _char_behind(nfa, st.out1)
                        if next >= 0:
                            rank += Int(ranks[next]) - PROBE_RANK_ALL
                    # (Of the places a byte has, the least telling.)
                    if seen[ch >> 3] & bit == 0 or (
                        rank > score[unsafe_offset=ch]
                    ):
                        score[unsafe_offset=ch] = rank
                    seen[ch >> 3] = seen[ch >> 3] | bit
            case _:
                pass
    # Scratch for the per-candidate walks, shared: the visited mark of a
    # walk is its byte, so nothing is cleared in between.
    var stamp = List[Int](unsafe_uninit_length=num_states + 1)
    var stack = List[Int](unsafe_uninit_length=2 * num_states + 2)
    var mp = Raw(stamp.unsafe_ptr())
    for i in range(num_states):
        mp[unsafe_offset=i] = -1
    # Test each candidate byte, the rarest first.
    var left_l = List[Int](unsafe_uninit_length=257)
    var left = Raw(left_l.unsafe_ptr())
    var count = 0
    for b in range(256):
        if (seen[b >> 3] & ~skip[b >> 3] & (UInt8(1) << UInt8(b & 7))) != 0:
            left[unsafe_offset=count] = b
            count += 1
    while count > 0:
        var at = 0
        for k in range(1, count):
            if (
                score[unsafe_offset=left[unsafe_offset=k]]
                < score[unsafe_offset=left[unsafe_offset=at]]
            ):
                at = k
        var b = left[unsafe_offset=at]
        count -= 1
        left[unsafe_offset=at] = left[unsafe_offset=count]
        if _match_unreachable_without_byte(nfa, b, stamp, stack):
            return b
    return -1


def extract_required_next(
    nfa: NFA, byte: Int
) -> Tuple[Int, SIMD[DType.uint8, 4]]:
    """Comptime: the bytes that can follow the required `byte`
    (extract_required_byte) in a match, as (how many, which), when they
    are 1 to 4: every match then contains `byte` with one of them behind
    it. (0, _) when there are more, when a match can end right behind the
    byte, or when what follows is not a byte set (a lookaround, a
    backreference). `(\\w*)a(b|c)`: `a`, then `b` or `c`."""
    var res = SIMD[DType.uint8, 4](0)
    var n = len(nfa.states)
    if byte < 0 or n == 0:
        return (0, res)
    var sp = Raw(nfa.states.unsafe_ptr())
    var cp = Raw(nfa.charsets.unsafe_ptr())
    # `first_byte_bitmap_of` from behind every state of the byte at once:
    # one walk, one visited mark per state.
    var seen_l = List[Bool](unsafe_uninit_length=n)
    var stack_l = List[Int](unsafe_uninit_length=3 * n + 2)
    var seen = Raw(seen_l.unsafe_ptr())
    var stack = Raw(stack_l.unsafe_ptr())
    var top = 0
    for s in range(n):
        seen[unsafe_offset=s] = False
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char:
                if Int(st.char_value) == byte:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
            case _:
                pass
    var after = SIMD[DType.uint8, BITMAP_WIDTH](0)
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        assert 0 <= s < n, "a way on that leads nowhere"
        if seen[unsafe_offset=s]:
            continue
        seen[unsafe_offset=s] = True
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                stack[unsafe_offset=top] = st.out1
                top += 1
                if st.out2 >= 0:
                    stack[unsafe_offset=top] = st.out2
                    top += 1
            case .save | .anchor | .atomic:
                stack[unsafe_offset=top] = st.out1
                top += 1
            case .char:
                var ch = Int(st.char_value)
                assert ch < 256, "a CHAR state takes a byte"
                after[ch >> 3] = after[ch >> 3] | (UInt8(1) << UInt8(ch & 7))
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                after = after | (~cs.bitmap if cs.negated else cs.bitmap)
            case _:
                return (0, res)
    var k = 0
    for b in range(256):
        if (after[b >> 3] >> UInt8(b & 7)) & 1 != 0:
            if k == 4:
                return (0, res)
            res[k] = UInt8(b)
            k += 1
    return (k, res)


def extract_required_literals(nfa: NFA, byte: Int) -> LiteralAlt:
    """Comptime: a set of literals (2..8 bytes, at most
    TEDDY_MAX_LITERALS of them) one of which every match contains, from
    the required `byte` (extract_required_byte): its CHAR states cut
    every path to MATCH, and each sits inside a forced chain — CHAR
    states joined through single-successor / single-predecessor links —
    that a match through it consumes whole. The chains of all of them
    are the set (`ASIA|AKIA|AROA|AIDA` for the aws-keys pattern, where
    `A` alone is in every other line). Invalid when some chain is a
    single byte or there are too many."""
    var res = LiteralAlt()
    var n = len(nfa.states)
    if byte < 0 or n == 0:
        return res^
    var sp = Raw(nfa.states.unsafe_ptr())
    # One predecessor per state (-2 none yet), or -1 for several.
    var pred_l = List[Int](unsafe_uninit_length=n + 1)
    var pred = Raw(pred_l.unsafe_ptr())
    for i in range(n):
        pred[unsafe_offset=i] = -2
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        var o1 = st.out1
        var o2 = -1
        match st.kind:
            case .split:
                o2 = st.out2
            case .match:
                o1 = -1
            case _:
                pass
        if o1 >= 0 and o1 < n:
            pred[unsafe_offset=o1] = i if pred[unsafe_offset=o1] == -2 else -1
        if o2 >= 0 and o2 < n:
            pred[unsafe_offset=o2] = i if pred[unsafe_offset=o2] == -2 else -1
    comptime CAP = 8
    for s in range(n):
        ref ss = sp[unsafe_offset=s]
        match ss.kind:
            case .char:
                if Int(ss.char_value) != byte:
                    continue
            case _:
                continue
        # Back to the chain's first CHAR, through SAVEs.
        var first = s
        var p = s
        while p != nfa.start and pred[unsafe_offset=p] >= 0:
            var q = pred[unsafe_offset=p]
            ref sq = sp[unsafe_offset=q]
            var stop = False
            match sq.kind:
                case .char:
                    if sq.char_value < 256:
                        first = q
                    else:
                        stop = True
                case .save:
                    pass
                case _:
                    stop = True
            if stop:
                break
            p = q
        var lit = List[Int]()
        var cur = first
        while len(lit) < CAP and cur >= 0 and cur < n:
            ref sc = sp[unsafe_offset=cur]
            var stop = False
            match sc.kind:
                case .char:
                    if sc.char_value < 256:
                        lit.append(Int(sc.char_value))
                    else:
                        stop = True
                case .save:
                    pass
                case _:
                    stop = True
            if stop:
                break
            cur = sc.out1
        if len(lit) < 2:
            return LiteralAlt()
        var dup = False
        for l in res.lits:
            if l == lit:
                dup = True
        if dup:
            continue
        if len(res.lits) == TEDDY_MAX_LITERALS:
            return LiteralAlt()
        res.fold.append(List[Int](length=len(lit), fill=0))
        res.lits.append(lit^)
    assert len(res.lits) > 0, "the required byte is no state's"
    res.min_len = CAP
    for l in res.lits:
        res.min_len = min(res.min_len, len(l))
    res.valid = True
    return res^


@fieldwise_init
struct MatchSandwich(Copyable, Movable):
    """Description of a `prefix + greedy any-byte loop + suffix` pattern.

    When `valid` is True, a full-input match() can be answered in
    O(prefix + suffix) by verifying input.startswith(prefix) and
    input.endswith(suffix), skipping the per-byte DFA walk.
    """

    var valid: Bool
    var suffix: List[UInt8]


def _is_full_byte_charset(nfa: NFA, state_idx: Int) -> Bool:
    """True if state_idx is a CHARSET state whose bitmap matches every byte."""
    var sp = Raw(nfa.states.unsafe_ptr())
    if state_idx < 0 or state_idx >= len(nfa.states):
        return False
    if sp[unsafe_offset=state_idx].kind != NFAStateKind.charset:
        return False
    var cs_idx = sp[unsafe_offset=state_idx].charset_index
    ref cs = nfa.charsets[cs_idx]
    if cs.negated:
        return False
    return cs.bitmap.eq(UInt8(0xFF)).reduce_and()


def extract_match_sandwich(nfa: NFA) -> MatchSandwich:
    """Detect pattern of the form `literal-prefix + greedy any-byte loop + literal-suffix`.

    The literal prefix is whatever `extract_literal_prefix` already collects;
    after that we must see a greedy SPLIT whose loop body is a CHARSET that
    accepts every byte (i.e. `(?s).` produces a CHARSET with a full bitmap),
    looping back to the SPLIT, with the SPLIT's exit branch leading through
    only literal CHAR / SAVE states (plus a trailing $) to MATCH.

    When valid, full-input match() reduces to startswith(prefix) and
    endswith(suffix) checks.
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var info = MatchSandwich(False, List[UInt8]())
    var state_idx = nfa.start

    # Walk the prefix: skip SAVE and no-op SPLITs; collect CHAR.
    # Stop when we reach the loop SPLIT (the real two-armed greedy SPLIT
    # produced by `*` or `+`).
    #
    # Anchors are only skipped when the sandwich check itself guarantees
    # them: a leading ^ (BOL/BOL_MULTILINE before any CHAR) is implied by
    # the full-input match starting at 0. Any other anchor (word boundary,
    # $ mid-prefix, ^ after a CHAR) cannot be verified by a startswith/
    # endswith check, so the sandwich is invalid.
    var consumed_prefix_char = False
    while state_idx >= 0 and state_idx < len(nfa.states):
        var kind = sp[unsafe_offset=state_idx].kind
        match kind:
            case .char:
                consumed_prefix_char = True
                state_idx = sp[unsafe_offset=state_idx].out1
            case .save:
                state_idx = sp[unsafe_offset=state_idx].out1
            case .anchor:
                var is_bol = sp[
                    unsafe_offset=state_idx
                ].anchor_type.is_bol_kind()
                if not is_bol or consumed_prefix_char:
                    return info^
                state_idx = sp[unsafe_offset=state_idx].out1
            case .split if sp[unsafe_offset=state_idx].out2 == -1:
                state_idx = sp[unsafe_offset=state_idx].out1
            case _:
                break

    if state_idx < 0 or state_idx >= len(nfa.states):
        return info^
    if sp[unsafe_offset=state_idx].kind != NFAStateKind.split:
        return info^
    if not sp[unsafe_offset=state_idx].greedy:
        return info^

    var split_idx = state_idx
    var loop_body = sp[unsafe_offset=split_idx].out1
    var continuation = sp[unsafe_offset=split_idx].out2

    if not _is_full_byte_charset(nfa, loop_body):
        return info^
    if sp[unsafe_offset=loop_body].out1 != split_idx:
        return info^

    # Walk the suffix: CHAR collects, SAVE/no-op SPLIT pass through,
    # MATCH ends successfully.
    #
    # Only a trailing $ (EOL/EOL_MULTILINE with no CHAR after it) is safe
    # to skip — it is implied by the match ending at input end. Any other
    # anchor invalidates the sandwich (see prefix walk above).
    state_idx = continuation
    var seen_trailing_eol = False
    while state_idx >= 0 and state_idx < len(nfa.states):
        var kind = sp[unsafe_offset=state_idx].kind
        match kind:
            case .char:
                if seen_trailing_eol:
                    return info^
                info.suffix.append(
                    UInt8(sp[unsafe_offset=state_idx].char_value)
                )
                state_idx = sp[unsafe_offset=state_idx].out1
            case .save:
                state_idx = sp[unsafe_offset=state_idx].out1
            case .anchor:
                if not sp[unsafe_offset=state_idx].anchor_type.is_eol_kind():
                    return info^
                seen_trailing_eol = True
                state_idx = sp[unsafe_offset=state_idx].out1
            case .split if sp[unsafe_offset=state_idx].out2 == -1:
                state_idx = sp[unsafe_offset=state_idx].out1
            case .match:
                info.valid = True
                return info^
            case _:
                return info^
    return info^


def extract_literal_suffix(nfa: NFA) -> List[UInt8]:
    """Extract the literal byte suffix every match must end with.

    Locates the main MATCH state by forward reachability from the start
    state (lookaround sub-NFAs contain their own MATCH states but are not
    part of the main control flow), then walks backward through unique
    predecessors: CHAR states contribute bytes; SAVE, ANCHOR, and SPLIT
    states consume nothing and pass through. A state with zero or several
    predecessors, a variable-width state (CHARSET/ANY/BACKREF), or a
    lookaround stops the walk.

    The result is a necessary condition only — callers may fast-fail a
    full-input match when the input does not end with these bytes, but a
    passing check proves nothing.
    """
    var suffix = List[UInt8]()
    var num_states = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    # Scratch behind raw pointers: `reach` doubles as the backward walk's
    # visited flag (2), the DFS stack holds at most two entries per
    # expanded state plus the root.
    var reach_l = List[Int](unsafe_uninit_length=num_states + 1)
    var pred_l = List[Int](unsafe_uninit_length=num_states + 1)
    var pcount_l = List[Int](unsafe_uninit_length=num_states + 1)
    var stack_l = List[Int](unsafe_uninit_length=2 * num_states + 2)
    var reach = Raw(reach_l.unsafe_ptr())
    var pred = Raw(pred_l.unsafe_ptr())
    var pred_count = Raw(pcount_l.unsafe_ptr())
    var stack = Raw(stack_l.unsafe_ptr())
    for i in range(num_states):
        reach[unsafe_offset=i] = 0
        pred[unsafe_offset=i] = -1
        pred_count[unsafe_offset=i] = 0

    # Forward reachability over the main control flow (out1/out2 only —
    # never sub_start, so lookaround sub-graphs stay excluded).
    stack[unsafe_offset=0] = nfa.start
    var top = 1
    var match_idx = -1
    var match_count = 0
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s < 0 or s >= num_states or reach[unsafe_offset=s] != 0:
            continue
        reach[unsafe_offset=s] = 1
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .match:
                match_idx = s
                match_count += 1
            case .split:
                stack[unsafe_offset=top] = st.out1
                stack[unsafe_offset=top + 1] = st.out2
                top += 2
            case _:
                stack[unsafe_offset=top] = st.out1
                top += 1
    if match_count != 1:
        return suffix^

    # Predecessor map restricted to reachable states: pred[t] is t's sole
    # predecessor, or -1 when t has zero or several.
    for s in range(num_states):
        if reach[unsafe_offset=s] == 0:
            continue
        ref st = sp[unsafe_offset=s]
        var t2 = -1
        match st.kind:
            case .match:
                continue
            case .split:
                t2 = st.out2
            case _:
                pass
        var t1 = st.out1
        if t1 >= 0 and t1 < num_states:
            pred_count[unsafe_offset=t1] += 1
            pred[unsafe_offset=t1] = s
        if t2 >= 0 and t2 < num_states:
            pred_count[unsafe_offset=t2] += 1
            pred[unsafe_offset=t2] = s

    # Backward walk from MATCH. The visited flag guards quantifier cycles
    # (e.g. `a+`, whose SPLIT and CHAR are mutual predecessors). The walk
    # stops at the start state: execution enters there without traversing
    # any edge, so predecessors say nothing about paths beginning at it
    # (e.g. `a*?`, whose start SPLIT reaches MATCH consuming nothing).
    var rev = List[UInt8]()
    var cur = match_idx
    while (
        cur != nfa.start
        and pred_count[unsafe_offset=cur] == 1
        and reach[unsafe_offset=cur] != 2
    ):
        reach[unsafe_offset=cur] = 2
        var p = pred[unsafe_offset=cur]
        ref sq = sp[unsafe_offset=p]
        var stop = False
        match sq.kind:
            case .char:
                if sq.char_value >= 256:
                    stop = True
                else:
                    rev.append(UInt8(sq.char_value))
                    cur = p
            case .save | .anchor | .split:
                cur = p
            case _:
                stop = True
        if stop:
            break
    for i in range(len(rev) - 1, -1, -1):
        suffix.append(rev[i])
    return suffix^


# --- Inner (reverse-suffix / reverse-inner) required-literal extraction -----

# extract_inner_literal understands NFAs up to this many states (its
# bitsets are fixed-width); larger ones report no literal. EDFA_STATE_CAP
# keeps the consuming lanes far below this.
comptime INNER_LIT_MAX_STATES = 512
# Longest literal kept. Any prefix of a required run is itself required,
# so truncation is sound.
comptime INNER_LIT_MAX_LEN = 16
# Alternation nesting the walk resolves before giving up.
comptime _INNER_MAX_DEPTH = 12
# ...and the states it may step through: an alternation is walked more than
# once with everything behind it, so one after the other they multiply. (One
# to two seconds in the interpreter.)
comptime _INNER_MAX_WORK = 1 << 16

comptime _INNER_BITS = INNER_LIT_MAX_STATES // 8


struct InnerLiteral(Copyable, Movable):
    """A REQUIRED literal byte run: every match contains `bytes`
    contiguously (caseless positions store the lowercase byte and match
    both ASCII cases), preceded by at least `min_offset` and at most
    `max_offset` consumed bytes (`max_offset == -1` = unbounded). Runs at
    fixed offset 0 are excluded — those belong to the prefix scanners
    (extract_literal_prefix / extract_filter_prefix / extract_alt_prefix).

    `valid` requires a run of >= 2 bytes: a single required byte is
    already covered by extract_required_byte.

    The engine uses this as a prefilter (Rust regex's ReverseSuffix /
    ReverseInner, effects (a)+(b)): no occurrence of `bytes` at or after
    `pos + min_offset` proves there is no match starting at or after
    `pos`; and when `max_offset` is bounded, no match starts before
    `lit_pos - max_offset`."""

    var valid: Bool
    var bytes: List[UInt8]
    var caseless: List[Bool]
    var min_offset: Int
    var max_offset: Int
    # The NFA state that consumes the literal's first byte, on the
    # mandatory spine — every match path passes through it — so the part
    # of the pattern before the literal is the NFA with this state made
    # its MATCH (`prefix_nfa`, the reverse-inner prefilter).
    var lit_state: Int

    def __init__(out self):
        self.valid = False
        self.bytes = List[UInt8]()
        self.caseless = List[Bool]()
        self.min_offset = 0
        self.max_offset = 0
        self.lit_state = -1


@always_inline
def _inner_bit(bits: SIMD[DType.uint8, _INNER_BITS], s: Int) -> Bool:
    return (bits[s >> 3] & (UInt8(1) << UInt8(s & 7))) != 0


@always_inline
def _inner_set(mut bits: SIMD[DType.uint8, _INNER_BITS], s: Int):
    bits[s >> 3] = bits[s >> 3] | (UInt8(1) << UInt8(s & 7))


def _arm_reaches(
    nfa: NFA, arm: Int, target: Int, never: Int = -1, nor: Int = -1
) -> Bool:
    """Comptime: does the subgraph entered at `arm` reach `target`, or MATCH
    for -1 (following out1/out2), without `never` and `nor`? Distinguishes a
    quantifier SPLIT's looping arm from its exit arm — seeded per arm."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var n = len(nfa.states)
    # A Bool per state, not a bit in an `_INNER_BITS` vector: a lane write
    # costs the interpreter in proportion to the lane count.
    var visited_l = List[Bool](unsafe_uninit_length=n + 1)
    var visited = Raw(visited_l.unsafe_ptr())
    for i in range(n):
        visited[unsafe_offset=i] = False
    # A state is expanded once and pushes at most two.
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stack = Raw(stack_l.unsafe_ptr())
    stack[unsafe_offset=0] = arm
    var top = 1
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s < 0 or s >= n:
            continue
        if s == target:
            return True
        if visited[unsafe_offset=s] or s == never or s == nor:
            continue
        visited[unsafe_offset=s] = True
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .match:
                if target < 0:
                    return True
            case .split:
                stack[unsafe_offset=top] = st.out1
                stack[unsafe_offset=top + 1] = st.out2
                top += 2
            case _:
                stack[unsafe_offset=top] = st.out1
                top += 1
    return False


def _leaves_loop(nfa: NFA, split: Int, body: Int, exit: Int) -> Bool:
    """Comptime: does a way lead out of the loop at `split` beside its exit?
    Then the exit is on no path for sure. `_lower_conditionals` builds such
    loops: `(a)?(?:(?(1)b|c)(a)?)*(?(2)a|b)` goes on in the copy of the
    pattern that has group 2, in the middle of a round."""
    return _arm_reaches(nfa, body, -1, split, exit)


@fieldwise_init
struct _SegRes(Copyable, Movable, TrivialRegisterPassable):
    """Result of _seg_walk: the state it stopped at, min/max bytes
    consumed on the way (`maxb == -1` = unbounded), and the directly
    stepped states (for alternation join discovery)."""

    var ok: Bool
    var end: Int
    var minb: Int
    var maxb: Int
    var spine: SIMD[DType.uint8, _INNER_BITS]


def _seg_fail() -> _SegRes:
    return _SegRes(False, -1, 0, 0, SIMD[DType.uint8, _INNER_BITS](0))


def _seg_walk(
    nfa: NFA,
    s0: Int,
    stops: SIMD[DType.uint8, _INNER_BITS],
    oncycle: List[Bool],
    depth: Int,
    mut work: Int,
) -> _SegRes:
    """Comptime: walk the mandatory spine from `s0` until reaching MATCH
    or a state in `stops` (the walk stops ON a stop state without
    accounting it), summing min/max consumed bytes. Quantifier SPLITs are
    skipped via their exit arm (max becomes unbounded); alternation
    SPLITs are resolved through _alt_join. `ok == False` means the
    subgraph was not understood — callers must treat the segment as
    unknown."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var res = _SegRes(True, -1, 0, 0, SIMD[DType.uint8, _INNER_BITS](0))
    var unbounded = False
    var n = len(nfa.states)
    var s = s0
    var steps = 0
    while True:
        steps += 1
        work -= 1
        if steps > 2 * n + 8 or work < 0 or s < 0 or s >= n:
            return _seg_fail()
        if _inner_bit(stops, s):
            res.end = s
            break
        if _inner_bit(res.spine, s):
            return _seg_fail()  # a cycle the SPLIT logic did not explain
        _inner_set(res.spine, s)
        var kind = sp[unsafe_offset=s].kind
        match kind:
            case .match:
                res.end = s
                break
            case .char | .charset | .any:
                res.minb += 1
                res.maxb += 1
                s = sp[unsafe_offset=s].out1
            case .save | .anchor | .lookahead | .lookbehind | .atomic | .cut:
                s = sp[unsafe_offset=s].out1
            case .backref:
                unbounded = True
                s = sp[unsafe_offset=s].out1
            case .split:
                var o1 = sp[unsafe_offset=s].out1
                var o2 = sp[unsafe_offset=s].out2
                if o2 < 0:
                    s = o1
                elif o1 < 0:
                    s = o2
                else:
                    var l1 = False
                    var l2 = False
                    if oncycle[s]:
                        l1 = _arm_reaches(nfa, o1, s)
                        l2 = _arm_reaches(nfa, o2, s)
                    if l1 and l2:
                        # An alternation inside a loop body: neither arm is
                        # mandatory and there is no single exit to follow.
                        return _seg_fail()
                    elif l1 or l2:
                        unbounded = True
                        var exit = o2 if l1 else o1
                        if _leaves_loop(nfa, s, o1 if l1 else o2, exit):
                            return _seg_fail()
                        s = exit
                    else:
                        var j = _alt_join(nfa, s, stops, oncycle, depth, work)
                        if not j.ok:
                            return _seg_fail()
                        res.minb += j.minb
                        if j.maxb < 0:
                            unbounded = True
                        else:
                            res.maxb += j.maxb
                        s = j.end
    if unbounded:
        res.maxb = -1
    return res


def _alt_join(
    nfa: NFA,
    split_idx: Int,
    stops: SIMD[DType.uint8, _INNER_BITS],
    oncycle: List[Bool],
    depth: Int,
    mut work: Int,
) -> _SegRes:
    """Comptime: resolve an alternation SPLIT to (join state, min/max
    bytes across both arms). Thompson arms are disjoint subgraphs patched
    to a common continuation, so the first arm-1 spine state that arm 2
    reaches is the join; arm 1 is then re-walked bounded at it for its
    own byte counts. An option (`x?`, and each step of `x{0,9}`) joins where
    arm 2 begins, and one walk of arm 1 says so. `end` is the join; `spine`
    is left empty."""
    var sp = Raw(nfa.states.unsafe_ptr())
    if depth <= 0:
        return _seg_fail()
    var o1 = sp[unsafe_offset=split_idx].out1
    var o2 = sp[unsafe_offset=split_idx].out2
    var ends = stops
    _inner_set(ends, o2)
    var r1 = _seg_walk(nfa, o1, ends, oncycle, depth - 1, work)
    if not r1.ok:
        return _seg_fail()
    if r1.end == o2:
        return _SegRes(True, o2, 0, r1.maxb, SIMD[DType.uint8, _INNER_BITS](0))
    var r2 = _seg_walk(nfa, o2, stops | r1.spine, oncycle, depth - 1, work)
    if not r2.ok:
        return _seg_fail()
    var join = r2.end
    var jstops = stops
    _inner_set(jstops, join)
    var r1b = _seg_walk(nfa, o1, jstops, oncycle, depth - 1, work)
    if not r1b.ok or r1b.end != join:
        return _seg_fail()
    var minb = min(r1b.minb, r2.minb)
    var maxb = -1
    if r1b.maxb >= 0 and r2.maxb >= 0:
        maxb = max(r1b.maxb, r2.maxb)
    return _SegRes(True, join, minb, maxb, SIMD[DType.uint8, _INNER_BITS](0))


def extract_inner_literal[
    min_len: Int = 2
](nfa: NFA, cyclic: List[Bool]) -> InnerLiteral:
    """Comptime: the best REQUIRED literal run that does not sit at fixed
    offset 0 (see InnerLiteral). Walks the NFA's mandatory spine from the
    start: CHAR and filterable CHARSET states (exact byte or ASCII case
    pair) extend the open run; SAVE/ANCHOR/no-op SPLITs are zero-width
    and keep it open (the bytes on both sides stay adjacent in the
    input); any other consuming or variable-width state closes it and
    advances the min/max gap; quantifier loops make the gap unbounded;
    alternations contribute min/max over both arms (_alt_join). The walk
    stops — keeping the runs already established, which remain sound —
    at anything it does not understand.

    Among the collected runs, positions at fixed offset 0 are dropped and
    the rarest run of length >= `min_len` (2 unless a caller can use a
    single rare byte) wins (score = the run's rarest byte by
    PROBE_RANKS, caseless positions counting both cases; ties
    prefer the longer run)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var res = InnerLiteral()
    var n = len(nfa.states)
    if n == 0 or n > INNER_LIT_MAX_STATES:
        return res^
    ref oncycle = cyclic

    # Completed runs.
    var run_bytes = List[List[UInt8]]()
    var run_cl = List[List[Bool]]()
    var run_min = List[Int]()
    var run_max = List[Int]()  # -1 = unbounded
    var run_state = List[Int]()  # first state of the run

    # Walk state: gap consumed so far, and the open run buffer.
    var cur_min = 0
    var cur_max = 0
    var unbounded = False
    var buf_b = List[UInt8]()
    var buf_c = List[Bool]()
    var buf_min = 0
    var buf_max = 0
    var buf_state = -1

    var visited_l = List[Bool](unsafe_uninit_length=n)
    var visited = Raw(visited_l.unsafe_ptr())
    for i in range(n):
        visited[unsafe_offset=i] = False
    var s = nfa.start
    var steps = 0
    var work = _INNER_MAX_WORK
    while True:
        steps += 1
        if steps > 2 * n + 8 or s < 0 or s >= n:
            break  # bail; the runs found so far stay sound
        if visited[unsafe_offset=s]:
            break
        visited[unsafe_offset=s] = True
        var kind = sp[unsafe_offset=s].kind

        # Literal-extendable states.
        var ext_byte = -1
        var ext_cl = False
        match kind:
            case .char if sp[unsafe_offset=s].char_value < 256:
                ext_byte = Int(sp[unsafe_offset=s].char_value)
            case .charset:
                var fb = _charset_filter_byte(
                    nfa, sp[unsafe_offset=s].charset_index
                )
                ext_byte = fb[0]
                ext_cl = fb[1]
            case _:
                pass
        if ext_byte >= 0:
            if len(buf_b) == 0:
                buf_min = cur_min
                buf_max = -1 if unbounded else cur_max
                buf_state = s
            buf_b.append(UInt8(ext_byte))
            buf_c.append(ext_cl)
            s = sp[unsafe_offset=s].out1
            continue

        # Zero-width pass-throughs that keep the run open.
        if kind == NFAStateKind.save or kind == NFAStateKind.anchor:
            s = sp[unsafe_offset=s].out1
            continue
        if kind == NFAStateKind.atomic or kind == NFAStateKind.cut:
            s = sp[unsafe_offset=s].out1
            continue
        if kind == NFAStateKind.split and (
            sp[unsafe_offset=s].out1 < 0 or sp[unsafe_offset=s].out2 < 0
        ):
            var o1 = sp[unsafe_offset=s].out1
            s = o1 if o1 >= 0 else sp[unsafe_offset=s].out2
            continue

        # Everything else closes the open run.
        if len(buf_b) > 0:
            cur_min += len(buf_b)
            if not unbounded:
                cur_max += len(buf_b)
            run_min.append(buf_min)
            run_max.append(buf_max)
            run_state.append(buf_state)
            run_bytes.append(buf_b^)
            run_cl.append(buf_c^)
            buf_b = List[UInt8]()
            buf_c = List[Bool]()

        match kind:
            case .match:
                break
            case .char | .charset | .any:
                # Consuming but not literal-extendable (multi-member charset,
                # ANY, CHAR >= 256 — the last can never match a byte, so any
                # accounting is vacuously sound).
                cur_min += 1
                cur_max += 1
                s = sp[unsafe_offset=s].out1
            case .lookahead | .lookbehind:
                s = sp[unsafe_offset=s].out1
            case .backref:
                unbounded = True
                s = sp[unsafe_offset=s].out1
            case .split:
                var o1 = sp[unsafe_offset=s].out1
                var o2 = sp[unsafe_offset=s].out2
                var l1 = False
                var l2 = False
                if oncycle[s]:
                    l1 = _arm_reaches(nfa, o1, s)
                    l2 = _arm_reaches(nfa, o2, s)
                if l1 and l2:
                    break  # alternation inside a loop body
                elif l1 or l2:
                    unbounded = True
                    var exit = o2 if l1 else o1
                    if _leaves_loop(nfa, s, o1 if l1 else o2, exit):
                        break
                    s = exit
                else:
                    var j = _alt_join(
                        nfa,
                        s,
                        SIMD[DType.uint8, _INNER_BITS](0),
                        oncycle,
                        _INNER_MAX_DEPTH,
                        work,
                    )
                    if not j.ok:
                        break
                    cur_min += j.minb
                    if j.maxb < 0:
                        unbounded = True
                    else:
                        cur_max += j.maxb
                    s = j.end
            case _:
                break

    # A bailed walk can leave a run open; its bytes were established from
    # mandatory states, so keep it.
    if len(buf_b) > 0:
        run_min.append(buf_min)
        run_max.append(buf_max)
        run_state.append(buf_state)
        run_bytes.append(buf_b^)
        run_cl.append(buf_c^)

    # Selection: drop fixed-offset-0 runs, require length >= 2, prefer
    # the rarest (then the longer) run.
    var ranks = PROBE_RANKS
    var best = -1
    var best_score = 1 << 30
    for i in range(len(run_bytes)):
        if run_max[i] == 0:
            continue
        if len(run_bytes[i]) < min_len:
            continue
        var score = 1 << 29
        for k in range(len(run_bytes[i])):
            var r = Int(ranks[Int(run_bytes[i][k])])
            if run_cl[i][k]:
                r += Int(ranks[Int(run_bytes[i][k]) - 32])
            if r < score:
                score = r
        var better = False
        if best < 0:
            better = True
        elif score < best_score:
            better = True
        elif score == best_score and len(run_bytes[i]) > len(run_bytes[best]):
            better = True
        if better:
            best = i
            best_score = score
    if best < 0:
        return res^

    var m = min(len(run_bytes[best]), INNER_LIT_MAX_LEN)
    for k in range(m):
        res.bytes.append(run_bytes[best][k])
        res.caseless.append(run_cl[best][k])
    res.min_offset = run_min[best]
    res.max_offset = run_max[best]
    res.lit_state = run_state[best]
    res.valid = True
    return res^


def prefix_nfa(nfa: NFA, lit_state: Int) -> NFA:
    """Comptime: the part of `nfa` before the spine literal — `lit_state`
    becomes the MATCH and every original MATCH a dead end — whose reverse
    DFA, walked left from a literal occurrence, finds where a match
    using that occurrence can start (the reverse-inner prefilter)."""
    var p = nfa.copy()
    var sp = Raw(p.states.unsafe_ptr())
    for i in range(len(p.states)):
        ref st = sp[unsafe_offset=i]
        if i == lit_state:
            st.kind = NFAStateKind.match
        elif st.kind == NFAStateKind.match:
            st.kind = NFAStateKind.split
        else:
            continue
        st.out1 = -1
        st.out2 = -1
    return p^


def _state_bytes(nfa: NFA, s: Int) -> SIMD[DType.uint8, 32]:
    """The bytes a consuming state accepts, as a 256-bit set."""
    return loop_body_bitmap(nfa, s)


def rev_inner_safe(nfa: NFA, lit: InnerLiteral) -> Bool:
    """Comptime: can the leftmost start of the prefix walked back from the
    FIRST literal occurrence that has one be taken as the leftmost match
    start? Rust regex's `has_no_earlier_match`, over the NFA.

    The danger is a match that starts earlier but uses a LATER occurrence
    of the literal as its spine literal: its prefix would then span the
    earlier occurrence. Either condition rules that out:

    - Some literal byte is one no prefix state can consume: the prefix
      cannot contain the literal (`[a-z]+://`, `(\\w+)@(\\w+)\\.com`).
    - Every consuming state that leads into the literal through epsilon
      edges alone consumes one class C, C shares no byte with the literal
      and none with any other prefix state, and the literal cannot start
      the match (`\\w+\\s+Holmes`): the separator run before the literal
      cannot be slid across either the literal or the rest of the prefix.

    Prefix states are those reachable from the start without passing the
    literal state (a superset of the co-reachable ones: conservative).
    Lookaround and backreferences answer False.
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    var n = len(nfa.states)
    var ls = lit.lit_state
    if not lit.valid or ls < 0 or ls >= n:
        return False
    comptime Set = SIMD[DType.uint64, 4]
    var own = Set(0)
    for k in range(len(lit.bytes)):
        var b = Int(lit.bytes[k])
        for u in range(b - 32 * Int(lit.caseless[k]), b + 1, 32):
            own[u >> 6] |= UInt64(1) << UInt64(u & 63)

    # The consuming states of the prefix: those that the match starts with,
    # and then those behind them.
    var takes_l = List[Int](unsafe_uninit_length=n + 1)
    var takes = Raw(takes_l.unsafe_ptr())
    var sets_l = List[Set](unsafe_uninit_length=n + 1)
    var sets = Raw(sets_l.unsafe_ptr())
    # 1: a state of the prefix, 2: no byte is between it and the literal.
    var mark_l = List[Int](fill=0, length=n)
    var mark = Raw(mark_l.unsafe_ptr())
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stack = Raw(stack_l.unsafe_ptr())
    stack[unsafe_offset=0] = nfa.start
    var top = 1
    var count = 0
    var done = 0
    var first = -1
    var opens = False
    var all = Set(0)
    while True:
        if top == 0:
            if first < 0:
                first = count
            if done == count:
                break
            stack[unsafe_offset=0] = sp[
                unsafe_offset=takes[unsafe_offset=done]
            ].out1
            done += 1
            top = 1
        top -= 1
        var s = stack[unsafe_offset=top]
        if s == ls:
            opens = opens or first < 0
            continue
        if s < 0 or s >= n or mark[unsafe_offset=s] != 0:
            continue
        mark[unsafe_offset=s] = 1
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char | .charset | .any:
                var set = bitcast[DType.uint64, 4](_state_bytes(nfa, s))
                takes[unsafe_offset=count] = s
                sets[unsafe_offset=count] = set
                all |= set
                count += 1
            case .split | .save | .anchor:
                stack[unsafe_offset=top] = st.out1
                stack[unsafe_offset=top + 1] = st.out2
                top += 2
            case .match:
                pass
            case _:
                return False  # lookaround / backreference
    if (own & ~all).reduce_or() != 0:
        return True
    if opens:
        return False  # the literal can start the match
    mark[unsafe_offset=ls] = 2

    @always_inline
    def leads(o: Int) {imm} -> Bool:
        return 0 <= o < n and mark[unsafe_offset=o] == 2

    var again = True
    while again:
        again = False
        for s in range(n):
            ref st = sp[unsafe_offset=s]
            if (
                mark[unsafe_offset=s] == 1
                and not st.kind.is_consuming()
                and (leads(st.out1) or leads(st.out2))
            ):
                mark[unsafe_offset=s] = 2
                again = True
    # The separator: the states that lead into the literal, or those that the
    # match starts with (`\\s[a-zA-Z]{0,12}ing`). They take one class, which
    # has no byte of the literal and none of any other state's: the run of it
    # cannot be slid across the literal or the rest of the prefix.
    for way in range(2):
        var sep = Set(0)
        var others = own
        var ok = True
        for i in range(count):
            var set = sets[unsafe_offset=i]
            if (
                i
                < first if way
                == 1 else leads(sp[unsafe_offset=takes[unsafe_offset=i]].out1)
            ):
                ok = ok and (
                    sep.reduce_or() == 0 or sep.ne(set).reduce_or() == False
                )
                sep = set
            else:
                others |= set
        if ok and sep.reduce_or() != 0 and (sep & others).reduce_or() == 0:
            return True
    return False


comptime _RANKS_HIGH = (
    "BBBBBBBBBNPBBMBBBBBBBBBBBBBBBBBBPHKFDGEKJIHGLLLKKKKKKKKKKKJIIJHD"
    "EKFHIKGGIJFFIHJJGEIJKHFHEGEGCFDKCPKMNPLLNOKKNMOOLJNOPMKMJLJFEFCB"
    "NNNNOMKJIKGFGGGFMJHHJIJHGIGGHGFGHIHIHHKHFGFEGFEEKOKMLONMMNNMOPJO"
    "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP"
)
comptime _RANKS_LOW = (
    "EEEEEEEEECAEEIEEEEEEEEEEEEEEEEEEPDFAHJGKBMIOJEOAPPPPPPPPPPLHCGNM"
    "BCOOGKOKOKCGCGGOCKKCGKKCOGGEDPCPICOOGKOKOKCGCGGOCKKCGKKCOGGKLFNE"
    "EDCFEFJPDMJACABBPBEDACJJLENOMPCMGNBBHNFFMKDIDNBPGNDHOBBLGJLOKIOP"
    "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP"
)


def _probe_ranks() -> SIMD[DType.int32, 256]:
    """Approximate background byte frequency (0 = rarest, 255 = most
    common) over typical text and code, for prefilter probe selection. Only
    the order counts, and even a rough one beats always probing the first
    and the last byte (the memchr crate's heuristic).

    The ranks are written down, a letter from `A` on for each half byte: made
    from their rules at compile time (`test_probe_ranks` has these) they cost
    every program 13 ms and 1000 lines of IR."""
    comptime V = SIMD[DType.uint8, 256]
    comptime HI = _RANKS_HIGH.ptr().unsafe_load[width=256]()
    comptime LO = _RANKS_LOW.ptr().unsafe_load[width=256]()
    return (((HI - V(65)) << V(4)) | (LO - V(65))).cast[DType.int32]()


comptime PROBE_RANKS = _probe_ranks()
# The rank that a byte in every place of the text would have. A rank is a
# logarithm (`RANK_SHARES`), so two bytes in a row have the
# sum of theirs less this one.
comptime PROBE_RANK_ALL = 305


def _rank_shares() -> SIMD[DType.float64, 256]:
    """exp((rank - 255) / 25) of every byte's rank: how often it is in text,
    against the most common one."""
    comptime V = SIMD[DType.float64, 256]
    var d = SIMD[DType.int32, 256](255) - PROBE_RANKS
    var f = V(1.0)
    var step = 0.9607894391523232  # exp(-1 / 25)
    for bit in range(8):
        f = ((d >> Int32(bit)) & 1).ne(0).select(f * V(step), f)
        step *= step
    return f


comptime RANK_SHARES = _rank_shares()


def _probe_rank_table() -> List[Int]:
    """`PROBE_RANKS` as a List, for callers that thread it through
    List-typed helpers (one vector store, not 256 element writes)."""
    var t = List[Int](fill=0, length=256)
    Pointer(to=t[0]).unsafe_bitcast[Int64]().unsafe_store(
        PROBE_RANKS.cast[DType.int64]()
    )
    return t^


def select_probe_offsets(
    prefix: List[UInt8], caseless: List[Bool]
) -> Tuple[Int, Int, Int]:
    """Comptime: offsets of the two rarest prefix positions for the
    two-byte candidate filter, per PROBE_RANKS. A caseless position
    matches both cases, so its rank is the sum of both cases' frequencies.
    Ties: the gate takes the later offset, the second probe the offset
    FARTHEST from the gate. The spread is what rejects a run of a repeated
    byte: with both probes at the end of `aaaa...` (n - 1 and n - 2, what
    "the later offset" gave twice), each of the n - 2 positions before a
    real occurrence passes both and is verified in vain — 62 of them for
    a 64-byte run, most of a 2 KB search for it.
    Requires len(prefix) >= 2; returns (gate, second, alt):
    the rarest offset (the kernel's gate probe), the second rarest, and
    the rarest offset whose byte is neither probe byte — the gate the
    kernel falls back to when the static ranks guessed wrong for the
    haystack at hand — or -1 when every byte is a probe byte."""
    var ranks = PROBE_RANKS
    var n = len(prefix)
    var pr = List[Int]()
    for i in range(n):
        var r = Int(ranks[Int(prefix[i])])
        if caseless[i]:
            r += Int(ranks[Int(prefix[i]) - 32])
        pr.append(r)
    var best1 = 0
    for i in range(1, n):
        if pr[i] <= pr[best1]:
            best1 = i
    var best2 = 1 if best1 == 0 else 0
    for i in range(n):
        if i == best1:
            continue
        if pr[i] < pr[best2] or (
            pr[i] == pr[best2] and abs(i - best1) > abs(best2 - best1)
        ):
            best2 = i
    var alt = -1
    for i in range(n):
        if prefix[i] == prefix[best1] or prefix[i] == prefix[best2]:
            continue
        if alt < 0 or pr[i] <= pr[alt]:
            alt = i
    return (best1, best2, alt)


def extract_first_byte_bitmap(nfa: NFA) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """Extract a 256-bit bitmap of possible first bytes from the NFA.

    Follows epsilon transitions from the start state, collecting all
    byte values that consuming states can accept. Used for fast search
    skip-ahead when no literal prefix is available.

    Returns all-ones if the pattern can match any first byte, or empty:
    unless a lookahead then asks for a byte, which is the byte at the
    match's start as much as one it takes (`(?<=\\d)(?=[A-Z])`).
    """
    return _first_bytes_from(nfa, nfa.start, True)


def _first_bytes_from(
    nfa: NFA, start: Int, look: Bool
) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """`extract_first_byte_bitmap` from any state. `look` False: no
    lookahead is asked, so this goes one call deep (a loop can lead back to
    a lookahead without a byte, `(?:(?=a)|b)*`)."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var bitmap = SIMD[DType.uint8, BITMAP_WIDTH](0)
    var n = len(nfa.states)
    var visited_l = List[Bool](unsafe_uninit_length=n + 1)
    var visited = Raw(visited_l.unsafe_ptr())
    for i in range(n):
        visited[unsafe_offset=i] = False
    # A state is expanded once and pushes at most two.
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var stack = Raw(stack_l.unsafe_ptr())
    stack[unsafe_offset=0] = start
    var top = 1

    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        if s < 0 or s >= n or visited[unsafe_offset=s]:
            continue
        visited[unsafe_offset=s] = True

        var kind = sp[unsafe_offset=s].kind
        match kind:
            case .split:
                stack[unsafe_offset=top] = sp[unsafe_offset=s].out1
                top += 1
                stack[unsafe_offset=top] = sp[unsafe_offset=s].out2
                top += 1
            case .save:
                stack[unsafe_offset=top] = sp[unsafe_offset=s].out1
                top += 1
            case .anchor:
                stack[unsafe_offset=top] = sp[unsafe_offset=s].out1
                top += 1
            case .lookahead if look and not sp[unsafe_offset=s].negated:
                # Both what it looks at and what follows it.
                bitmap |= _first_bytes_from(
                    nfa, sp[unsafe_offset=s].sub_start, False
                ) & _first_bytes_from(nfa, sp[unsafe_offset=s].out1, False)
            case .lookahead | .lookbehind | .atomic | .cut:
                # (Through a CUT to what follows: a superset.)
                stack[unsafe_offset=top] = sp[unsafe_offset=s].out1
                top += 1
            case .char:
                var ch = Int(sp[unsafe_offset=s].char_value)
                if ch < 256:
                    var byte_idx = ch >> 3
                    var bit_idx = ch & 7
                    bitmap[byte_idx] = bitmap[byte_idx] | (
                        UInt8(1) << UInt8(bit_idx)
                    )
            case .charset:
                var cs_idx = sp[unsafe_offset=s].charset_index
                # Use the pre-built bitmap field — it is a SIMD value that
                # survives comptime evaluation correctly, whereas the ranges
                # List is not reliably accessible at comptime.
                var cs_bitmap = nfa.charsets[cs_idx].bitmap
                if nfa.charsets[cs_idx].negated:
                    cs_bitmap = ~cs_bitmap
                bitmap = bitmap | cs_bitmap
            case .any:
                # ANY matches everything except \n — almost all bytes
                return SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
            case .backref:
                # A backreference can match empty (empty or unset group), in
                # which case the continuation supplies the first byte. Be
                # conservative: allow any first byte.
                return SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
            case .match:
                # Empty pattern — can match at any position
                return SIMD[DType.uint8, BITMAP_WIDTH](0xFF)

    return bitmap


struct FirstByteSet(Copyable, Movable, TrivialRegisterPassable):
    """The bytes a state can consume FIRST, plus whether it can be left
    without consuming anything at all.

    `bitmap` is always a SUPERSET of the truly acceptable first bytes, so a
    caller may use "this byte is absent" as proof that the state cannot match
    here — never the converse.

    `can_be_empty` is the stop-reasoning flag: it is set when MATCH, a
    lookaround or a backreference is reachable through zero-width states, i.e.
    when the state might succeed (or might consume bytes that are only known
    at run time) without eating a byte. Every "the next byte must be in
    `bitmap`" inference is invalid when it is set.

    Invariant: `can_be_empty` always comes with an all-ones `bitmap`, so a
    caller that forgets to check the flag still cannot narrow anything. The
    flag is what callers should test — the redundancy is a safety net, not a
    licence to skip it.
    """

    var bitmap: SIMD[DType.uint8, BITMAP_WIDTH]
    var can_be_empty: Bool

    def __init__(
        out self, bitmap: SIMD[DType.uint8, BITMAP_WIDTH], can_be_empty: Bool
    ):
        self.bitmap = bitmap
        self.can_be_empty = can_be_empty


def _any_byte_bitmap() -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """The bytes ANY accepts: everything but `\\n` (DOTALL `.` is compiled to
    a CHARSET, not ANY, so this stays exact)."""
    var m = SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
    var nl = Int(CHAR_NEWLINE)
    m[nl >> 3] = m[nl >> 3] & ~(UInt8(1) << UInt8(nl & 7))
    return m


def _unknown_first_bytes() -> FirstByteSet:
    return FirstByteSet(SIMD[DType.uint8, BITMAP_WIDTH](0xFF), True)


def first_byte_bitmap_of(nfa: NFA, state_idx: Int) -> FirstByteSet:
    """Bytes that can be consumed FIRST once execution enters `state_idx`.

    The same epsilon walk as `extract_first_byte_bitmap`, but rooted at an
    arbitrary state and reporting whether the walk found a way out that
    consumes nothing. SPLIT (both arms), SAVE and ANCHOR are transparent:
    anchors are zero-width and may hold at the position under test, so a
    conservative walk passes straight through them. CHAR/CHARSET/ANY
    contribute their byte set and stop the walk. MATCH, LOOKAHEAD,
    LOOKBEHIND and BACKREF end the analysis with `can_be_empty` — the first
    because it consumes nothing, the rest because what they accept is not a
    fixed byte set.

    Used by the backtracker to auto-possessify simple loops (PCRE2's
    `auto_possessify`) and to skip giveback positions that cannot start the
    loop's continuation.
    """
    if state_idx < 0 or state_idx >= len(nfa.states):
        return _unknown_first_bytes()

    var bitmap = SIMD[DType.uint8, BITMAP_WIDTH](0)
    var visited = List[Bool](fill=False, length=len(nfa.states))
    var stack = List[Int]()
    stack.append(state_idx)

    while len(stack) > 0:
        var s = stack.pop()
        if visited[s]:
            continue
        visited[s] = True

        var kind = nfa.states[s].kind
        match kind:
            case .split:
                stack.append(nfa.states[s].out1)
                # out2 == -1 marks a no-op SPLIT (single live arm).
                if nfa.states[s].out2 >= 0:
                    stack.append(nfa.states[s].out2)
            case .save | .anchor | .atomic:
                stack.append(nfa.states[s].out1)
            case .char:
                var ch = Int(nfa.states[s].char_value)
                if ch >= 256:
                    # Not nameable in a byte bitmap — stay conservative.
                    bitmap = SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
                else:
                    bitmap[ch >> 3] = bitmap[ch >> 3] | (
                        UInt8(1) << UInt8(ch & 7)
                    )
            case .charset:
                var cs_idx = nfa.states[s].charset_index
                var cs_bitmap = nfa.charsets[cs_idx].bitmap
                if nfa.charsets[cs_idx].negated:
                    cs_bitmap = ~cs_bitmap
                bitmap = bitmap | cs_bitmap
            case .any:
                bitmap = bitmap | _any_byte_bitmap()
            case _:
                # MATCH / LOOKAHEAD / LOOKBEHIND / BACKREF (and any kind added
                # later): reachable without consuming a nameable byte. A CUT
                # too: an atomic body that got there has succeeded, whatever
                # byte comes next.
                return _unknown_first_bytes()

    return FirstByteSet(bitmap, False)


# `leading_repeat` counts no further: the copies behind the fourth rule out
# little that the first four leave.
comptime LEADING_REPEAT_MAX = 4


def leading_repeat(nfa: NFA) -> Int:
    """Comptime: how many equal bytes in a row every match starts with,
    because it starts with a group of one byte and backreferences to it
    (`(.)\\1{3,}`: 4), or 0. Whatever takes no byte may come before the group
    or lie between."""
    var opened = List[Int]()
    var closed = List[Int]()
    var count = 0
    var s = nfa.start
    while s >= 0 and count < LEADING_REPEAT_MAX:
        ref st = nfa.states[s]
        match st.kind:
            case .save:
                if count == 0:
                    opened.append(st.save_slot)
                elif count == 1:
                    closed.append(st.save_slot)
            case .char | .charset | .any:
                if count > 0:
                    break
                count = 1
            case .backref:
                var slot = 2 * st.backref_group - 2
                if st.icase or slot not in opened or slot + 1 not in closed:
                    break
                count += 1
            case .anchor:
                pass
            case .split if st.out2 < 0:
                # No choice: an empty group.
                pass
            case _:
                break
        s = st.out1
    return count if count > 1 else 0


def loop_body_bitmap(
    nfa: NFA, state_idx: Int
) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """The byte set of a single consuming state — the body of a simple
    quantifier loop (`a*`, `\\d+`, `.*?`).

    Empty for every other kind, which reads as "nothing known" to callers
    and disables the optimizations built on it.
    """
    var out = SIMD[DType.uint8, BITMAP_WIDTH](0)
    if not 0 <= state_idx < len(nfa.states):
        return out
    ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=state_idx]
    match st.kind:
        case .char:
            var ch = Int(st.char_value)
            assert ch < 256, "a CHAR state takes a byte"
            out[ch >> 3] = UInt8(1) << UInt8(ch & 7)
        case .charset:
            ref cs = Raw(nfa.charsets.unsafe_ptr())[
                unsafe_offset=st.charset_index
            ]
            out = ~cs.bitmap if cs.negated else cs.bitmap
        case .any:
            out = _any_byte_bitmap()
        case _:
            pass
    return out


def without_bol_arm(
    pattern: String, flags: RegexFlags, only: Bool = False
) -> String:
    """Comptime: a pattern that begins with a group of which one arm is `^`
    (`(?:^|/)x`, `(,|^)x`), without that arm, or "". Behind the start of the
    text the two match alike; without the arm there is a prefix or a class to
    look for. With `only` it is the pattern without the other arms.

    It reads the text of the pattern, and says "" to what it does not know:
    flags that move `^` or change on the way, white space that is not one, and
    a class with a `[` in it."""
    if flags.multiline() or flags.verbose():
        return ""
    var p = pattern.as_bytes()
    var n = len(p)
    var i = 0
    # `(?i)`, `(?su)`.
    if n > 3 and p[0] == 0x28 and p[1] == 0x3F:
        var j = 2
        while j < n and (p[j] == 0x69 or p[j] == 0x73 or p[j] == 0x75):
            j += 1
        if j > 2 and j < n and p[j] == 0x29:
            i = j + 1
    if i >= n or p[i] != 0x28:
        return ""
    i += 1
    if i + 1 < n and p[i] == 0x3F:
        # `(?:` and `(?P<name>`.
        if p[i + 1] == 0x3A:
            i += 2
        elif p[i + 1] == 0x50:
            while i < n and p[i] != 0x3E:
                i += 1
            i += 1
        else:
            return ""
    var arm = i
    var depth = 0
    var from_ = -1
    var to = -1
    var at = -1
    var head = i
    var bars = 0
    while i < n:
        var c = p[i]
        if c == 0x5C:
            if i + 1 < n and p[i + 1] == 0x51:  # `\\Q`
                return ""
            i += 2
            continue
        if c == 0x5B:
            # A class: a `]` right behind its head is one of its bytes.
            i += 1
            if i < n and p[i] == 0x5E:
                i += 1
            if i < n and p[i] == 0x5D:
                i += 1
            while i < n and p[i] != 0x5D:
                if p[i] == 0x5B or p[i : min(i + 2, n)] == "\\Q".as_bytes():
                    return ""
                i += 2 if p[i] == 0x5C else 1
        elif c == 0x28:
            depth += 1
            if i + 2 < n and p[i + 1] == 0x3F:
                var k = p[i + 2]
                # Only `:`, `=`, `!`, `<`, `>` and `P`.
                if not (
                    k == 0x3A
                    or k == 0x21
                    or (k >= 0x3C and k <= 0x3E)
                    or k == 0x50
                ):
                    return ""
        elif depth == 0 and (c == 0x7C or c == 0x29):
            var last = c == 0x29
            if i == arm + 1 and p[arm] == 0x5E and from_ < 0:
                # The arm and one bar: the one behind it, or in front of it.
                from_ = arm - 1 if last else arm
                at = arm
                to = i if last else i + 1
            if last:
                break
            bars += 1
            arm = i + 1
        elif c == 0x29:
            depth -= 1
        i += 1
    if from_ < 0 or bars == 0 or i >= n:
        return ""
    if i + 1 < n:
        # `*`, `+`, `?` and `{`: the group has more passes, or none.
        var q = p[i + 1]
        if q == 0x2A or q == 0x2B or q == 0x3F or q == 0x7B:
            return ""
    if only:
        return String(
            StringSpan(unsafe_from_utf8=p[0:head]),
            StringSpan(unsafe_from_utf8=p[at : at + 1]),
            StringSpan(unsafe_from_utf8=p[i:n]),
        )
    return String(
        StringSpan(unsafe_from_utf8=p[0:from_]),
        StringSpan(unsafe_from_utf8=p[to:n]),
    )
