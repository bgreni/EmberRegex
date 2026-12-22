"""Compile-time specialized backtracking engine.

Each NFA state index becomes a distinct function instantiation via comptime
parameters. The body is an exhaustive `comptime match` over the state kind,
so every arm belonging to the other kinds is eliminated and what remains is
straight-line code for that one state with its fields baked in — no runtime
dispatch on kind. The leaf helpers below are `@always_inline` and fold into
that code, and the acyclic parts of the call graph are small and terminating,
so chains inline aggressively.

`_sbt_try_match` is deliberately NOT `@always_inline`, and the interpreter is
not flattened into one function: a cyclic SPLIT can reach its own
instantiation, so the general-SPLIT branch is real recursion. Hence the two
independent caps — SBT_BUDGET for total work, SBT_STACK_BUDGET for stack —
and the simple-loop / simple-lazy rewrites that turn single-character
quantifiers into iteration. The stack cap counts BYTES, not calls: a frame
measures ~120 B in a release build and 600-1500 B under `-D ASSERT=all`, so
any call count that is safe in one is either a crash or a needless
concession in the other. See the comments on those constants.

That same branch carries the (state, pos) memo (RE2's BitState, Davis et
al.'s selective memoization): one bit per (general cyclic SPLIT, position),
set when a subtree has been explored to completion and failed. Only
completed failures are recorded, so a memoized walk returns exactly what
the unmemoized one would — it just stops re-deriving the same "no".

It costs the ordinary walk nothing because it is a different walk:
`memo_on` selects a second instantiation of everything below, and
`_sbt_run` only reaches for it after an attempt has already blown
SBT_BUDGET — the point at which the caller would otherwise concede the
pattern to the Pike VM. The bitset then belongs to the whole search, not
to one attempt, so later candidate positions start with the bits the
first one paid for.

Charset membership uses the precomputed 256-bit bitmap extracted at compile
time: each distinct bitmap becomes 32 bytes of static data
(`_sbt_bitmap_check`), so a membership test is one byte load and a bit
test.
"""

from std.collections import Array
from std.ffi import external_call
from std.sys.info import CompilationTarget
from std.sys.intrinsics import llvm_intrinsic

from .constants import CHAR_NEWLINE, ascii_to_lower, is_word_byte
from .utf8 import backref_icase_unicode
from .nfa import (
    _build_static_nfa,
    split_cycle_flags,
    NFA,
    NFAStateKind,
)
from .charset import BITMAP_WIDTH
from .ast import AnchorKind
from .optimize import (
    _any_byte_bitmap,
    _state_bytes,
    first_byte_bitmap_of,
    loop_body_bitmap,
)
from .nfa_light import nfa_pack, nfa_unpack
from .static_bytes import static_bytes
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    build_class_masks,
    find_in_class,
    stops_from_bitmap,
    _class_contains,
)


def _sbt_bitmap_bytes(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> String:
    """Comptime: the bitmap's bytes as a String (one vector store), the
    form `static_bytes` turns into static data."""
    var out = String(unsafe_uninit_length=BITMAP_WIDTH)
    Pointer(to=out.unsafe_ptr_mut()[unsafe_offset=0]).unsafe_store(bitmap)
    return out^


@always_inline
def _sbt_bitmap_check[
    bitmap: SIMD[DType.uint8, BITMAP_WIDTH]
](negated: Bool, ch: UInt32) -> Bool:
    """Check charset membership using the 256-bit bitmap.

    The bitmap is read as a static byte table, not as a SIMD value: a
    dynamic lane read of a vector constant (`bitmap[byte_idx]`) has no
    register form, so every test stored the whole 32-byte constant to the
    stack and loaded one byte back, and under Mojo 1.3 it also masks the
    index first (`and $31` plus a register copy per test, +8-12 % on a
    three-class capture match). The table form is one byte load."""
    if ch >= 256:
        return negated
    comptime table = static_bytes[_sbt_bitmap_bytes(bitmap)]()
    var byte_idx = Int(ch) >> 3
    var bit_idx = Int(ch) & 7
    var mask = UInt8(1) << UInt8(bit_idx)
    var result = (table.ptr()[unsafe_offset=byte_idx] & mask) != 0
    if negated:
        return not result
    return result


@always_inline
def _sbt_check_anchor[
    origin: Origin,
    //,
    anchor_type: AnchorKind,
](input: Span[Byte, origin], input_len: Int, pos: Int,) -> Bool:
    """Check anchor with compile-time known anchor type."""
    comptime match anchor_type:
        case .bol:
            return pos == 0
        case .bol_multiline:
            return pos == 0 or input.unsafe_get(pos - 1) == CHAR_NEWLINE
        case .eol:
            return pos == input_len
        case .eol_multiline:
            return pos == input_len or input.unsafe_get(pos) == CHAR_NEWLINE
        case .word_boundary | .not_word_boundary:
            comptime want_boundary = anchor_type == AnchorKind.word_boundary
            var left = pos > 0 and is_word_byte(input.unsafe_get(pos - 1))
            var right = pos < input_len and is_word_byte(input.unsafe_get(pos))
            return (left != right) == want_boundary
        case .none:
            return False


def _exit_is_match(nfa: NFA, out2: Int) -> Bool:
    """Compile-time helper: True if `out2` is a valid MATCH state."""
    if out2 < 0 or out2 >= len(nfa.states):
        return False
    return nfa.states[out2].kind == NFAStateKind.match


def _exit_is_eol_then_match(nfa: NFA, out2: Int) -> Bool:
    """Compile-time helper: True if `out2` is ANCHOR(EOL/EOL_MULTILINE) → MATCH.
    """
    if out2 < 0 or out2 >= len(nfa.states):
        return False
    ref s = nfa.states[out2]
    if s.kind != NFAStateKind.anchor:
        return False
    if not s.anchor_type.is_eol_kind():
        return False
    var nxt = s.out1
    if nxt < 0 or nxt >= len(nfa.states):
        return False
    return nfa.states[nxt].kind == NFAStateKind.match


def _sbt_is_simple_body(nfa: NFA, split_idx: Int, body_idx: Int) -> Bool:
    """Compile-time helper: True when `body_idx` is a single consuming state
    that loops straight back to the SPLIT at `split_idx`.

    This is the shape the backtracker compiles to iteration instead of
    recursion (`a*`, `\\d+`, `.*?`), so it is also the shape the depth guard
    can ignore and the shape auto-possessification applies to.
    """
    return (
        body_idx >= 0
        and body_idx < len(nfa.states)
        and nfa.states[body_idx].out1 == split_idx
        and nfa.states[body_idx].kind.is_consuming()
    )


enum SbtGiveback(Writable):
    """How much of a simple loop's giveback can be skipped, from comparing
    the bytes the body eats with the bytes that can START the loop's
    continuation (PCRE2 calls this auto_possessify)."""

    case all
    """Try the exit at every position — nothing can be proven about it."""
    case filter
    """Skip positions whose byte cannot start the exit."""
    case possessive
    """The exit's first bytes are disjoint from the body's, so no position
    the body consumed can ever start it: the loop never gives anything
    back."""


@fieldwise_init
struct SbtLoopFilter(Copyable, Movable):
    """Comptime analysis of one simple loop: how far its giveback can be
    skipped, and the byte sets the walkers test against."""

    var mode: SbtGiveback
    var exit_bits: SIMD[DType.uint8, BITMAP_WIDTH]
    """Bytes that can start the loop's continuation (greedy giveback test)."""
    var stop_bits: SIMD[DType.uint8, BITMAP_WIDTH]
    """`exit_bits | ~body`: bytes at which a lazy loop must stop scanning —
    either the exit could start there or the body can no longer consume."""


def _sbt_loop_filter(nfa: NFA, body_idx: Int, exit_idx: Int) -> SbtLoopFilter:
    """Compile-time: derive a simple loop's giveback mode and byte sets.

    Every position the loop hands back holds a byte the body consumed. If the
    continuation cannot even START on such a byte, trying it there is provably
    wasted work — and if that holds for the whole body class, the loop is
    possessive and only its last position can match.

    Requires `not can_be_empty` for any filtering: an exit that reaches MATCH
    (or a lookaround/backref) without consuming may succeed on a byte that is
    in no first-byte set at all, end of input included.
    """
    var off = SbtLoopFilter(
        SbtGiveback.all,
        SIMD[DType.uint8, BITMAP_WIDTH](0xFF),
        SIMD[DType.uint8, BITMAP_WIDTH](0xFF),
    )
    var exit_fb = first_byte_bitmap_of(nfa, exit_idx)
    if exit_fb.can_be_empty:
        return off^
    var body = loop_body_bitmap(nfa, body_idx)
    if (body & ~exit_fb.bitmap).reduce_or() == 0:
        # Every byte the body eats can also start the exit (and an unknown
        # body reads as empty here): no position could ever be skipped, so
        # don't pay for the test.
        return off^
    var stop_bits = exit_fb.bitmap | ~body
    if (body & exit_fb.bitmap).reduce_or() == 0:
        return SbtLoopFilter(SbtGiveback.possessive, exit_fb.bitmap, stop_bits)
    return SbtLoopFilter(SbtGiveback.filter, exit_fb.bitmap, stop_bits)


# Epsilon states `_sbt_arm_filter` may visit from one SPLIT arm before it
# gives up (an arm that is itself a long alternation chain is not worth
# its walk: every SPLIT of the chain filters its own first arm).
comptime SBT_ARM_VISITS = 24
# The same for a SPLIT's SECOND arm, which in an alternation chain is the
# rest of the chain: only a short last arm is analysed.
comptime SBT_ARM_VISITS_REST = 8


@fieldwise_init
struct SbtArm(Copyable, Movable):
    """Comptime: what a general SPLIT knows about one of its arms."""

    var prune: Bool
    """The arm must consume a byte first, and not every byte will do: it
    is skipped, without a call, at a position whose byte is not in `bits`
    (and at end of input)."""
    var bits: SIMD[DType.uint8, BITMAP_WIDTH]
    var single: Int
    """The only byte in `bits`, or -1 (see `_sbt_first_byte_test`)."""


def _sbt_arm_filter(nfa: NFA, idx: Int, max_visits: Int) -> SbtArm:
    """Comptime: the first-byte set of the SPLIT arm rooted at `idx`, when
    a bounded epsilon walk can prove the arm consumes a byte before
    anything else — `first_byte_bitmap_of`'s rules (SPLIT, SAVE and ANCHOR
    are transparent; MATCH, a lookaround or a BACKREF ends the analysis),
    capped at `max_visits` states so an alternation of N arms costs N
    short walks, not N walks over the whole chain."""
    var off = SbtArm(False, SIMD[DType.uint8, BITMAP_WIDTH](0xFF), -1)
    var n = len(nfa.states)
    if idx < 0 or idx >= n:
        return off^
    var bitmap = SIMD[DType.uint8, BITMAP_WIDTH](0)
    var seen = List[Int]()
    var stack = List[Int]()
    stack.append(idx)
    # The arm's single first byte while every contribution so far is that
    # one CHAR: -1 none yet, -2 more than one byte.
    var single = -1
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n:
            return off^
        var dup = False
        for v in seen:
            if v == s:
                dup = True
        if dup:
            continue
        if len(seen) >= max_visits:
            return off^
        seen.append(s)
        match nfa.states[s].kind:
            case .split:
                stack.append(nfa.states[s].out1)
                if nfa.states[s].out2 >= 0:
                    stack.append(nfa.states[s].out2)
            case .save | .anchor:
                stack.append(nfa.states[s].out1)
            case .char:
                var ch = Int(nfa.states[s].char_value)
                if ch >= 256:
                    return off^
                bitmap[ch >> 3] = bitmap[ch >> 3] | (UInt8(1) << UInt8(ch & 7))
                single = ch if (single == -1 or single == ch) else -2
            case .charset:
                var ci = nfa.states[s].charset_index
                var cb = nfa.charsets[ci].bitmap
                if nfa.charsets[ci].negated:
                    cb = ~cb
                bitmap = bitmap | cb
                single = -2
            case .any:
                bitmap = bitmap | _any_byte_bitmap()
                single = -2
            case _:
                return off^
    if bitmap.reduce_and() == 0xFF:
        return off^
    return SbtArm(True, bitmap, single if single >= 0 else -1)


def sbt_loop_modes(nfa: NFA) -> List[SbtGiveback]:
    """Compile-time introspection: the giveback mode of every simple loop in
    `nfa`, in state order.

    Only tests read this — the walkers compute the same value inline, per
    instantiation. It exists so a regression that silently stops
    possessifying a loop fails a test instead of only a benchmark.
    """
    var modes = List[SbtGiveback]()
    for i in range(len(nfa.states)):
        ref s = nfa.states[i]
        if s.kind != NFAStateKind.split or s.out2 == -1:
            continue
        # Greedy loops carry the body in out1 and the exit in out2; lazy
        # loops the other way round.
        var body = s.out1 if s.greedy else s.out2
        var exit_idx = s.out2 if s.greedy else s.out1
        if not _sbt_is_simple_body(nfa, i, body):
            continue
        modes.append(_sbt_loop_filter(nfa, body, exit_idx).mode)
    return modes^


@fieldwise_init
struct SbtCounted(Copyable, Movable):
    """Comptime description of a counted repetition (`x{n,m}`) whose body is
    a single consuming state, rooted at one NFA state.

    `hi == -1` means unbounded (`x{n,}`). `body` is any one of the chain's
    interchangeable body copies — the walker only ever needs its byte set.
    `exit` is the state the chain hands control to once it has committed to
    a count.
    """

    var ok: Bool
    """True when the shape was recognised AND is worth compiling to a loop
    (see `_sbt_counted_shape` for the gate)."""
    var lo: Int
    var hi: Int
    var body: Int
    var exit: Int
    var greedy: Bool


def _sbt_is_body_state(nfa: NFA, idx: Int) -> Bool:
    """Compile-time: True when `idx` is a single consuming state — the only
    kind of body a counted chain can be compiled from."""
    if idx < 0 or idx >= len(nfa.states):
        return False
    var k = nfa.states[idx].kind
    return k.is_consuming()


def _sbt_body_eq(nfa: NFA, a: Int, b: Int, kind: NFAStateKind) -> Bool:
    """Compile-time: True when two states of the SAME `kind` consume exactly
    the same byte set. The caller has already compared kinds.

    Charsets are compared by CONTENT, not by pool index: `_build_repetition`
    calls `_build_fragment` once per copy, and each copy interns its own
    entry in the charset pool, so `[a-z]{3}`'s three states carry three
    different `charset_index` values for the same 256-bit set.
    """
    if kind == NFAStateKind.char:
        return nfa.states[a].char_value == nfa.states[b].char_value
    if kind == NFAStateKind.charset:
        var ia = nfa.states[a].charset_index
        var ib = nfa.states[b].charset_index
        if ia == ib:
            return True
        if nfa.charsets[ia].negated != nfa.charsets[ib].negated:
            return False
        return (
            nfa.charsets[ia].bitmap ^ nfa.charsets[ib].bitmap
        ).reduce_or() == 0
    return True  # ANY


def _sbt_body_bits(nfa: NFA, idx: Int) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """Compile-time: the charset bitmap a CHARSET body tests against, or an
    empty one for CHAR/ANY bodies (which the walker tests differently)."""
    if _sbt_is_body_state(nfa, idx):
        if nfa.states[idx].kind == NFAStateKind.charset:
            return nfa.charsets[nfa.states[idx].charset_index].bitmap
    return SIMD[DType.uint8, BITMAP_WIDTH](0)


def _sbt_body_negated(nfa: NFA, idx: Int) -> Bool:
    """Compile-time companion to `_sbt_body_bits`."""
    if _sbt_is_body_state(nfa, idx):
        if nfa.states[idx].kind == NFAStateKind.charset:
            return nfa.charsets[nfa.states[idx].charset_index].negated
    return False


def _sbt_counted_shape(nfa: NFA, state_idx: Int) -> SbtCounted:
    """Compile-time: recognise the chain `_build_repetition` emits for
    `x{n,m}` with a single-state body, rooted at `state_idx`.

    The NFA keeps the expansion — the DFA lanes need it, and it costs them
    nothing: determinizing a counted repeat over ONE byte class is linear,
    `m+1` states, so it stays under EDFA_STATE_CAP for m up to ~100 and
    falls to the lazy DFA above that. Only the backtracker, which pays a
    function instantiation and a stack frame per copy, needs the chain
    read back as a count.

    The shape (nfa.mojo `_build_repetition`) is `n` required copies of the
    body concatenated, followed by either

    - a star loop over the same body (`{n,}`): a SPLIT whose body arm loops
      straight back to it, or
    - `(m-n)` optional copies (`{n,m}`), each a `?` SPLIT whose body arm is
      one copy whose `out1` is the SPLIT's other arm — a ladder.

    Both are recognised locally: "consume one body byte, go to `next`" and
    "optionally consume one body byte, go to `next`" mean exactly that
    wherever they appear, so the walk needs no assumption about which
    surface syntax produced them (`a?a?b` is `a{0,2}b` and is compiled as
    one). What it does need is that the whole chain is INTERCHANGEABLE:
    every copy consumes the same byte set and none of them writes a capture
    slot. Then every path through the chain that consumes k bytes leaves
    exactly the same (position, slots), and the recursive enumeration —
    which visits subsets of the optional copies in binary order — reduces
    to visiting counts in order: `hi` down to `lo` for a greedy chain,
    `lo` up to `hi` for a lazy one. That is what makes the iterative form
    exact rather than merely equivalent-up-to-reordering.

    A SAVE anywhere in the chain (`(a){3}`) fails `_sbt_is_body_state`, so
    captured bodies drop out here and keep the general path.

    Mixed greediness (`a{0,2}?a{0,2}`) stops the ladder at the change: the
    two runs enumerate independently, exactly as the recursion does, and
    each gets its own instantiation.

    **Callers must not ask unless `_sbt_needs_depth_guard(nfa)` is False.**
    That is the first gate, and it is on the NFA rather than the chain: a
    pattern with a general cyclic SPLIT recurses to a depth that grows with
    the INPUT rather than with the pattern. The counted loop calls its exit
    from inside the giveback loop, which is not a tail position, while the
    body copies it replaces are states whose own recursive call IS a tail
    call and therefore costs no frame. Collapsing `m-n` real SPLIT frames
    into one is a large win when the depth is bounded by the pattern; in a
    walk that already recurses per input byte it trades free frames for
    real ones. Measured: `(?:a|a{2,3})+b` on 2000 `a`s went from
    completing to overflowing the stack — the cap of the day counted
    CALLS rather than the bytes they cost, so it could not catch that
    (the guard counts bytes now, but the trade is still a bad one, and
    the frames are still real). Excluding those NFAs also makes `GUARD`
    False everywhere this branch runs, since the guard and the branch
    key off the same predicate.

    The gate lives in the CALLERS (`_sbt_try_match`'s short-circuited
    `comptime guard`, and `sbt_counted_shapes`) rather than here, and every
    walk below is written out instead of delegated to the
    `_sbt_is_body_state` / `_sbt_body_eq` predicates. Both are comptime
    cost, not style: `_sbt_needs_depth_guard` runs a whole Tarjan pass, a
    call inside a function body is NOT memoized (only `comptime` decls
    are), and any call passing the NFA copies it — ~0.7 ms per 100 states.
    Measured on the ~2100-state NFAs the UTF-8 property classes build
    (`(?u)\\p{L}+`, `(?u)\\p{Han}+`, `(?u)\\p{Greek}`): asking here cost 149 s
    of compile CPU against 135 s for the unmodified engine; asking in the
    caller, short-circuited, brings it to 144 s.

    The second gate is `hi != lo and (lo >= 2 or hi > lo + 1)`, where an
    unbounded `hi` does not satisfy `hi > lo + 1` on its own. What it
    rejects:

    - `a+`, `a*`, `a?`, `a{1,2}` — already iterative in the SPLIT branch,
      which additionally carries folded-exit specialisations this one
      would have to duplicate.
    - **Every fixed chain** (`hi == lo`: `a{3}`, and any literal run of
      the same byte). There is no giveback to collapse — one end position
      is reachable — so all the counted form could buy is instantiations,
      and it would replace a chain of tail-position recursive calls with
      a loop body that its callers can inline. What was actually measured
      is the outcome, not the mechanism: with fixed chains admitted,
      `(a|aa)+b` and `(?:a|aa)+b` on 2000 `a`s stopped conceding to the
      Pike VM and started overflowing the stack instead.
    """
    var none = SbtCounted(False, 0, 0, -1, -1, True)
    var n = len(nfa.states)
    if state_idx < 0 or state_idx >= n:
        return none^
    var k0 = nfa.states[state_idx].kind

    var body = -1
    # Meaningful only once `body >= 0`; `k0` is just a typed placeholder.
    var body_kind = k0
    var lo = 0
    var cur = state_idx

    if k0.is_consuming():
        body = state_idx
        body_kind = k0
        # Required copies: a straight out1-chain of identical body states.
        # The ladder's copies hang off SPLIT.out1 and so are never walked
        # into here. Both walks are bounded by the state count: they only
        # ever move forward through distinct states, but a malformed NFA
        # must not be able to hang the compiler.
        while cur >= 0 and cur < n and lo < n:
            if nfa.states[cur].kind != body_kind:
                break
            if not _sbt_body_eq(nfa, cur, body, body_kind):
                break
            lo += 1
            cur = nfa.states[cur].out1
    elif k0 != NFAStateKind.split:
        return none^

    if cur < 0 or cur >= n:
        return none^

    var hi = lo
    var greedy = True
    var have_greedy = False
    # Nested `{n,m}` chains (nfa.mojo `_build_repetition`): every skip
    # edge reaches this one state and each body leads into the next
    # copy's SPLIT. Written `?` runs (`a?a?`) chain instead — each skip
    # into the next SPLIT — and either shape is one counted loop.
    var exit = -1
    var steps = 0
    while (
        cur >= 0
        and cur < n
        and steps < n
        and nfa.states[cur].kind == NFAStateKind.split
    ):
        steps += 1
        var sg = nfa.states[cur].greedy
        # Greedy SPLITs carry the body in out1 and the continuation in
        # out2; lazy ones the other way round.
        var arm = nfa.states[cur].out1 if sg else nfa.states[cur].out2
        var nxt = nfa.states[cur].out2 if sg else nfa.states[cur].out1
        if nxt < 0 or nxt >= n or arm < 0 or arm >= n:
            break
        var ka = nfa.states[arm].kind
        if not ka.is_consuming():
            break
        if body < 0:
            body = arm
            body_kind = ka
        elif ka != body_kind or not _sbt_body_eq(nfa, arm, body, body_kind):
            break
        if have_greedy and sg != greedy:
            break
        if nfa.states[arm].out1 == cur:
            # Star loop over the same body: the tail is unbounded and this
            # SPLIT is the end of the chain.
            if exit >= 0:
                break
            greedy = sg
            hi = -1
            cur = nxt
            break
        if nfa.states[arm].out1 == nxt and exit < 0:
            # Chained link: skipping this copy tries the next one. (A
            # nested chain's LAST copy also has body and skip meeting —
            # both at the exit — and is taken by the nested branch.)
            greedy = sg
            have_greedy = True
            hi += 1
            cur = nxt
            continue
        # Nested link: the skip is the shared exit, the body the next copy.
        if exit < 0:
            exit = nxt
        elif nxt != exit:
            break
        greedy = sg
        have_greedy = True
        hi += 1
        cur = nfa.states[arm].out1
        if cur == exit:
            break

    # A nested chain only collapses whole: its early copies skip straight
    # to `exit`, so stopping part-way would send those skips to the wrong
    # continuation.
    if exit >= 0 and cur != exit:
        return none^

    if body < 0 or cur < 0 or cur >= n:
        return none^
    if hi == lo:
        return none^
    if not (lo >= 2 or (hi >= 0 and hi > lo + 1)):
        return none^
    return SbtCounted(True, lo, hi, body, cur, greedy)


struct SbtLastBytes(Copyable, Movable):
    """Per state: the bytes that can be the LAST byte consumed on a path
    from it to MATCH (`ne`, non-empty paths), whether it reaches MATCH
    consuming nothing (`ep`), and whether that set can rule anything out
    (`prunable`: `ne` is not every byte)."""

    var ne: List[SIMD[DType.uint8, 32]]
    var ep: List[Bool]
    var prunable: List[Bool]

    def __init__(out self, n: Int):
        self.ne = List[SIMD[DType.uint8, 32]]()
        self.ep = List[Bool](fill=False, length=n)
        self.prunable = List[Bool](fill=False, length=n)
        for _ in range(n):
            self.ne.append(SIMD[DType.uint8, 32](0))


# NFAs past this many states skip the last-byte analysis (no pruning).
comptime SBT_LAST_BYTES_MAX_STATES = 2048

# Bytes per state in the packed form: `prunable`, `ep`, then `ne`.
comptime _LB_STRIDE = 34


def sbt_last_bytes_pack(lb: SbtLastBytes) -> String:
    """Comptime: `lb` as `_LB_STRIDE` bytes per state, the form
    `static_bytes` turns into a literal.

    `_sbt_try_match` reads three of these per general SPLIT, and a
    decl-level read of a List costs as much as the heap of the evaluation
    that produced it (see nfa_light.mojo): 34-65 ms each from the
    `SbtLastBytes` lists on a `\\p{..}` pattern. A literal has no heap
    behind it."""
    var n = len(lb.ep)
    var out = String(unsafe_uninit_length=n * _LB_STRIDE)
    var p = out.unsafe_ptr_mut()
    for s in range(n):
        var base = s * _LB_STRIDE
        Pointer(to=p[unsafe_offset=base]).unsafe_store(UInt8(lb.prunable[s]))
        Pointer(to=p[unsafe_offset=base + 1]).unsafe_store(UInt8(lb.ep[s]))
        Pointer(to=p[unsafe_offset=base + 2]).unsafe_store(lb.ne[s])
    return out^


def _lb_prunable(lb: StringLiteral, s: Int) -> Bool:
    """Comptime: `SbtLastBytes.prunable[s]` from the packed form."""
    return lb.ptr()[unsafe_offset=s * _LB_STRIDE] != 0


def _lb_ep(lb: StringLiteral, s: Int) -> Bool:
    """Comptime: `SbtLastBytes.ep[s]` from the packed form."""
    return lb.ptr()[unsafe_offset=s * _LB_STRIDE + 1] != 0


def _lb_ne(lb: StringLiteral, s: Int) -> SIMD[DType.uint8, 32]:
    """Comptime: `SbtLastBytes.ne[s]` from the packed form."""
    return lb.ptr().unsafe_offset(s * _LB_STRIDE + 2).unsafe_load[width=32]()


def sbt_last_bytes(nfa: NFA) -> SbtLastBytes:
    """Comptime: `SbtLastBytes` for every state, by a monotone backward
    fixpoint. A pinned-end walk (`anchored_end`: match() and the capture
    lane's span confirm) knows the byte before its end, so a SPLIT arm
    whose paths can never consume that byte last is dead before it is
    walked: `(a|aa)+c|a+b` confirming a span ending in `b` skips the
    whole first alternative instead of exhausting it."""
    var n = len(nfa.states)
    var lb = SbtLastBytes(n)
    if n > SBT_LAST_BYTES_MAX_STATES:
        return lb^
    comptime ALL = SIMD[DType.uint8, 32](0xFF)
    var changed = True
    var forward = True
    while changed:
        changed = False
        for step in range(n):
            var s = step if forward else n - 1 - step
            ref st = nfa.states[s]
            var ne = SIMD[DType.uint8, 32](0)
            var ep = False
            match st.kind:
                case .match:
                    ep = True
                case .split:
                    for o in [st.out1, st.out2]:
                        if o >= 0 and o < n:
                            ne |= lb.ne[o]
                            ep = ep or lb.ep[o]
                case .save | .anchor:
                    if st.out1 >= 0 and st.out1 < n:
                        ne = lb.ne[st.out1]
                        ep = lb.ep[st.out1]
                case .char | .charset | .any:
                    var o = st.out1
                    if o >= 0 and o < n:
                        ne = lb.ne[o]
                        if lb.ep[o]:
                            ne |= _state_bytes(nfa, s)
                case _:
                    # Lookaround, backreference: unknown.
                    ne = ALL
                    ep = True
            if ne.ne(lb.ne[s]).reduce_or() or ep != lb.ep[s]:
                lb.ne[s] = ne | lb.ne[s]
                lb.ep[s] = ep or lb.ep[s]
                changed = True
        forward = not forward
    for s in range(n):
        lb.prunable[s] = lb.ne[s].ne(ALL).reduce_or()
    return lb^


@always_inline
def _sbt_arm_admits[
    origin: Origin, //, ne: SIMD[DType.uint8, 32], ep: Bool
](input: Span[Byte, origin], end: Int, pos: Int) -> Bool:
    """Can a path from an arm with last-byte set `ne` (and `ep`: it can
    end without consuming) end exactly at `end` from `pos`?"""
    comptime if ep:
        if pos == end:
            return True
    if end <= pos:
        return False
    # A static byte table, not a dynamic SIMD lane read (see
    # `_sbt_bitmap_check`).
    comptime table = static_bytes[_sbt_bitmap_bytes(ne)]()
    var b = Int(input.unsafe_get(end - 1))
    return ((table.ptr()[unsafe_offset=b >> 3] >> UInt8(b & 7)) & 1) != 0


def sbt_counted_shapes(nfa: NFA, needs_guard: Bool) -> List[Int]:
    """Compile-time introspection: flat `[state, lo, hi, ...]` triples for
    every state at which the walker is instantiated AND takes the counted
    branch, in state order.

    Only tests read this — the walker derives the same shape inline, per
    instantiation. It exists so a regression that silently stops
    recognising a counted chain fails a test instead of only a benchmark.

    `needs_guard` is the pattern's `Regex._sbt_plan.needs_guard`, threaded
    in for the reason `sbt_depth_plan` takes `cyclic`: asking
    `_sbt_needs_depth_guard(nfa)` here re-ran the Tarjan pass and the plan
    inside this body, where nothing is memoized — 14 s of interpreter
    time on the ~4000 states of `(x)a{1,2000}b`, whose `Regex` had
    already computed both.
    """
    if needs_guard:
        # The walker never takes the branch in these NFAs — see
        # `_sbt_counted_shape`. Asked once here, not once per state.
        return List[Int]()
    var n = len(nfa.states)
    var seen = List[Bool](fill=False, length=n)
    var fired = List[Bool](fill=False, length=n)
    var los = List[Int](fill=0, length=n)
    var his = List[Int](fill=0, length=n)
    var stack = List[Int]()
    stack.append(nfa.start)
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or seen[s]:
            continue
        seen[s] = True
        var c = _sbt_counted_shape(nfa, s)
        if c.ok:
            fired[s] = True
            los[s] = c.lo
            his[s] = c.hi
            # The chain's interior states get no instantiation at all.
            stack.append(c.exit)
            continue
        var kind = nfa.states[s].kind
        if kind == NFAStateKind.match:
            continue
        if kind == NFAStateKind.split:
            stack.append(nfa.states[s].out1)
            stack.append(nfa.states[s].out2)
            continue
        if kind == NFAStateKind.lookahead or kind == NFAStateKind.lookbehind:
            stack.append(nfa.states[s].sub_start)
        stack.append(nfa.states[s].out1)
    var out = List[Int]()
    for i in range(n):
        if fired[i]:
            out.append(i)
            out.append(los[i])
            out.append(his[i])
    return out^


@always_inline
def _sbt_body_byte[
    bkind: NFAStateKind,
    bchar: UInt32,
    bbits: SIMD[DType.uint8, BITMAP_WIDTH],
    bneg: Bool,
](b: Byte) -> Bool:
    """One counted-chain body copy's byte test, with its class baked in."""
    comptime match bkind:
        case .any:
            return b != CHAR_NEWLINE
        case .char:
            return UInt32(b) == bchar
        case _:
            return _sbt_bitmap_check[bbits](bneg, UInt32(b))


def _sbt_single_byte(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> Int:
    """Compile-time: the only byte in `bitmap`, or -1 when it holds none or
    more than one. Most continuations start with one literal byte (`>`, `@`,
    `x`), and that case compiles to an immediate compare instead of a
    256-bit constant plus a dynamic lane index."""
    var found = -1
    for b in range(256):
        if (bitmap[b >> 3] & (UInt8(1) << UInt8(b & 7))) != 0:
            if found >= 0:
                return -1
            found = b
    return found


@always_inline
def _sbt_first_byte_test[
    bits: SIMD[DType.uint8, BITMAP_WIDTH], single: Int
](b: Byte) -> Bool:
    """Membership of `b` in a comptime byte set (`single` = its only byte, or
    -1 for the general bitmap form)."""
    comptime if single >= 0:
        return Int(b) == single
    else:
        return _sbt_bitmap_check[bits](False, UInt32(b))


@always_inline
def _sbt_class_skip[
    origin: Origin, //, stop_bitmap: SIMD[DType.uint8, BITMAP_WIDTH]
](input: Span[Byte, origin], cur: Int) -> Int:
    """First position >= `cur` whose byte is in `stop_bitmap`, else
    len(input). Shufti/truffle where the target has a native byte shuffle,
    scalar bitmap walk elsewhere."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime km = build_class_masks(stops_from_bitmap(stop_bitmap))
        # Scalar peek first (same rationale as the search prefilters): the
        # byte under the cursor already stops most lazy spans, and the peek
        # resolves that in a few instructions versus the kernel's fixed cost.
        if cur < len(input) and not _class_contains[
            kind=km[0], t0=km[1], t1=km[2]
        ](input.unsafe_get(cur)):
            return find_in_class[kind=km[0], t0=km[1], t1=km[2]](input, cur + 1)
        return cur
    else:
        var input_len = len(input)
        var p = cur
        while p < input_len and not _sbt_bitmap_check[stop_bitmap](
            False, UInt32(input.unsafe_get(p))
        ):
            p += 1
        return p


# Budget for backtracking work. Each _sbt_try_match call costs one unit.
# This bounds total work to O(BUDGET) even for pathological patterns like
# (a+)+, where a depth counter alone fails because simple loop optimization
# creates O(n) branches within a single depth level.
comptime SBT_BUDGET = 200_000

# Stack the walk may consume before it concedes to the Pike VM. The
# budget above does not bound stack: a non-simple loop like `(?:ab)+`
# recurses once per consumed byte, so a straight-chain walk over a long
# input can nest thousands of frames well inside budget. Running out
# signals exhaustion (budget = -1) so callers fall back instead of
# crashing.
#
# **Why bytes and not a call count.** The cap used to be
# `SBT_MAX_DEPTH = 10_000` calls, on the assumption that a frame is
# small. Measured (address of a local at the guard site minus the same
# at `_sbt_run` entry, divided by the depth reached — the probe sits in
# the cold branch so it does not itself change the frames):
#
#   pattern                 release build     -D ASSERT=all
#   (?:a|aa)+b              113 B/call        1463 B/call
#   (?:a|a{2,})+b           113 B/call        1462 B/call
#   ((?:a|a{2,})+)b         123 B/call         801 B/call
#   ((?:ab|a)+)c            123 B/call         600 B/call
#   ((?:a*?b?)+)c           124 B/call         823 B/call
#
# A frame therefore spans 600-1500 B under `-D ASSERT=all` (which is how
# `run_test.py` builds every test) against ~120 B without it: a 12x
# spread across build flags and a further 2.4x across pattern shapes.
# 10_000 calls is 1.2 MB in a release build and up to 14.6 MB under
# assertions — past the 8 MiB main-thread stack, which is exactly how
# `(?:a|a{2,})+b` on 2000 `a`s came to SIGSEGV. No single call count can
# be both safe under assertions (which needs ~2700) and permissive
# enough to keep the shapes the memo lane was built for inside the
# backtracker (`(a|aa)+b` on 1500 `a`s needs ~3700). Bytes are the
# resource that actually runs out, so bytes are what the guard counts:
# the same constant then means the same safety in both builds and for
# every shape.
#
# Half of the 8 MiB main-thread default (macOS and Linux both) leaves
# the other half for whatever called us and for the fallback engine.
# This is the allowance ONE walk gets; `sbt_stack_floor` also clamps it
# against the thread's real stack, so it is a ceiling on ambition, not a
# promise that 4 MiB exists.
comptime SBT_STACK_BUDGET = 4 * 1024 * 1024

# Stack left untouched below the guard's floor. Two things have to fit
# in it.
#
# 1. **The run between two checks.** The check sits in the general-SPLIT
#    branch, so what nests uncounted between two of them is one cycle of
#    the call graph: measured at ~4.5 KiB for `(?:a|aa)+b` under
#    `-D ASSERT=all` (two real frames of ~2.3 KiB plus tail calls that
#    cost nothing). 512 KiB is ~110 of those. It is not a bound for a
#    pattern that nests hundreds of lookarounds between two cyclic
#    SPLITs — lookaround frames are real and are not check sites — which
#    is recorded as a residual assumption in ARCHITECTURE.md.
# 2. **The fallback.** After the concession the caller runs the Pike VM,
#    which is iterative (two thread lists on the heap), so it adds a
#    handful of frames rather than a walk.
#
# Bigger is not free: on a thread whose whole stack is 512 KiB the floor
# lands at or above the current SP and every guarded pattern concedes to
# the Pike VM immediately. That is the safe direction — the answer is
# still correct, only slower — which is why the reserve is sized for
# safety rather than for reach.
comptime SBT_STACK_RESERVE = 512 * 1024


@fieldwise_init
struct SbtStackBounds(Copyable, Movable):
    """This thread's stack, low and high address. `low == 0` means the
    platform could not be asked."""

    var low: Int
    var high: Int


@no_inline
def sbt_stack_bounds() -> SbtStackBounds:
    """The address range of this thread's stack, or `(0, 0)` when the
    platform cannot be asked.

    `sbt_stack_floor`'s relative rule (`here - SBT_STACK_BUDGET`) is only
    a bound on what the WALK adds. It says nothing about what the caller
    already spent, so on a thread with a small stack — or under a caller
    that is already megabytes deep — the floor can sit below the end of
    the stack and the guard never gets to fire. Reproduced: a caller
    burning 64 KiB per level around `_sbt_run[((?:a|a{2,})+)b]` on
    200_000 `a`s returns at 60 levels (~3.9 MiB) and SIGSEGVs at 64.
    Asking the thread turns that into a hard floor.

    `@no_inline` keeps the Linux path's `pthread_attr_t` buffer out of
    the caller's frame; the macOS path is three libc calls that cannot
    inline anyway.

    **Ask this once and keep the answer.** Three libc calls per
    `_sbt_run` measured **1.388x** on `static_nested_quantifier`
    (17 -> 23 ns), which is a walk-per-op shape — far past the 1.10x
    budget. `Regex.__init__` caches the range and hands it to
    `sbt_stack_floor`, which re-asks only when the cached range does not
    contain the current stack pointer (i.e. another thread).
    """
    comptime if CompilationTarget.is_macos():
        # Darwin hands back the stack's HIGH address and its size.
        var me = external_call["pthread_self", Int]()
        var hi = external_call["pthread_get_stackaddr_np", Int](me)
        var size = external_call["pthread_get_stacksize_np", Int](me)
        if hi > 0 and size > 0 and hi > size:
            return SbtStackBounds(hi - size, hi)
        return SbtStackBounds(0, 0)
    elif CompilationTarget.is_linux():
        # glibc/musl hand back the LOW address. `pthread_attr_t` is 56
        # bytes on every supported ABI; 128 is slack. The call parses
        # /proc/self/maps for the main thread, which is why the result
        # wants hoisting if it ever shows up in a profile (see
        # ARCHITECTURE.md).
        var attr = Array[UInt64, 16](fill=0)
        var me = external_call["pthread_self", Int]()
        var rc = external_call["pthread_getattr_np", Int32](
            me, Pointer(to=attr)
        )
        if rc != 0:
            return SbtStackBounds(0, 0)
        var lo: Int = 0
        var size: Int = 0
        var rc2 = external_call["pthread_attr_getstack", Int32](
            Pointer(to=attr), Pointer(to=lo), Pointer(to=size)
        )
        _ = external_call["pthread_attr_destroy", Int32](Pointer(to=attr))
        if rc2 != 0 or lo <= 0 or size <= 0:
            return SbtStackBounds(0, 0)
        return SbtStackBounds(lo, lo + size)
    else:
        # Unknown platform: fall back to the relative rule alone, which
        # is what this engine did before the query existed.
        return SbtStackBounds(0, 0)


@always_inline
def sbt_stack_low() -> Int:
    """`sbt_stack_bounds().low`. Tests read this."""
    return sbt_stack_bounds().low


@always_inline
def sbt_stack_here() -> Int:
    """The current stack pointer — a monotonically decreasing witness of
    how deep the walk has nested. Public so tests can build their own
    floor.

    `llvm.stacksave` and not the address of a local, for two reasons.
    It reads a register instead of forcing a stack slot, so the walk's
    frames keep the size (and the codegen) they had before the guard
    existed; and it does not put an escaping alloca in every one of the
    walker's instantiations, which SIGSEGVs the Mojo compiler outright
    on the ~2100-state NFAs the Unicode property classes build (verified
    both ways: with `Pointer(to=local)` inlined into the walker, a file
    with five `\\p{...}` patterns crashes `mojo` in 2m31s). Hiding the
    local behind a `@no_inline` helper compiles, but the call it leaves
    in the general-SPLIT branch spills enough extra state to double the
    stack the walk needs per input byte — measured on `(a|aa)+b`, which
    went from ~2.2 KB per byte to ~4.4 KB.
    """
    return Int(
        llvm_intrinsic[
            "llvm.stacksave.p0",
            Pointer[UInt8, ImmStaticOrigin],
            has_side_effect=False,
        ]()
    )


@always_inline
def sbt_stack_floor[
    guarded: Bool
](cached_low: Int = 0, cached_high: Int = 0) -> Int:
    """The address the walk must stay above, or 0 when this NFA cannot
    recurse without bound.

    Two rules, and the walk obeys whichever is higher:

    - **relative** — `here - SBT_STACK_BUDGET` bounds what this walk may
      add to the stack;
    - **absolute** — `sbt_stack_low() + SBT_STACK_RESERVE` bounds where
      the thread's stack actually ends. Without it the relative rule is
      unsound in two directions at once: a caller that has already spent
      most of the stack, and a thread that never had 8 MiB (a macOS
      secondary thread defaults to 512 KiB). Both crash before a purely
      relative floor can be reached.

    A platform that cannot be asked reports 0 and keeps the relative
    rule alone.

    The returned 0 for an unguarded NFA is not a magic number that has to
    be tested for: every real stack address is far above it, so
    `sbt_stack_here() < 0` is simply never true and the guard costs the
    walk nothing but a compare it always wins. `guarded` is comptime, so
    patterns that cannot recurse pay for none of this — not the query,
    not the address.
    """
    comptime if guarded:
        var here = sbt_stack_here()
        var low = cached_low
        # The cache belongs to the thread that built it. A stack pointer
        # inside the cached range is proof this is still that thread —
        # stacks do not overlap — and two compares are what make the
        # common path free. Anything else (no cache, another thread)
        # pays the query.
        if not (low > 0 and low < here and here <= cached_high):
            low = sbt_stack_bounds().low
        var floor = here - SBT_STACK_BUDGET
        if low > 0:
            var hard = low + SBT_STACK_RESERVE
            if hard > floor:
                return hard
        return floor
    else:
        return 0


@fieldwise_init
struct SbtDepthPlan(Copyable, Movable):
    """Where the walker has to watch the stack, decided at compile time."""

    var needs_guard: Bool
    """The specialized call graph has a cycle, so recursion depth grows
    with the INPUT rather than with the pattern. Everything about the
    guard — the floor, the compare — folds away when this is False."""
    var splits_are_fvs: Bool
    """Deleting the general-SPLIT states breaks every cycle, so the
    check may live in that one branch. When False the walker checks on
    entry to EVERY state instead: correct, and measurably slower, which
    is why it is computed rather than assumed."""


def _sbt_depth_plan_list(nfa: NFA, cyclic: List[Bool]) -> SbtDepthPlan:
    """`sbt_depth_plan` over Lists — the reference semantics, and the
    version runtime callers get (`fast=False`). `cyclic` is the caller's
    `split_cycle_flags` result (see `sbt_depth_plan`)."""
    var n = len(nfa.states)
    # c0/c1: the (at most two) states `_sbt_try_match[i]` can call.
    var c0 = List[Int](fill=-1, length=n)
    var c1 = List[Int](fill=-1, length=n)
    var gsplit = List[Bool](fill=False, length=n)
    for i in range(n):
        ref s = nfa.states[i]
        var kind = s.kind
        if kind == NFAStateKind.match:
            continue
        if kind == NFAStateKind.split:
            # Greedy loops carry the body in out1, lazy ones in out2.
            var b = s.out1 if s.greedy else s.out2
            var simple = False
            if b >= 0 and b < n and nfa.states[b].out1 == i:
                simple = nfa.states[b].kind.is_consuming()
            if simple:
                # Iterative: the body is never called, only the exit.
                c0[i] = s.out2 if s.greedy else s.out1
            else:
                gsplit[i] = True
                c0[i] = s.out1
                c1[i] = s.out2
            continue
        if kind == NFAStateKind.lookahead or kind == NFAStateKind.lookbehind:
            c0[i] = s.sub_start
            c1[i] = s.out1
            continue
        c0[i] = s.out1

    # The older predicate: a cyclic SPLIT the walker runs recursively.
    var old = False
    for i in range(n):
        if gsplit[i] and cyclic[i] and nfa.states[i].out2 != -1:
            old = True
            break

    # Two iterative three-colour DFS passes over the call graph, rooted
    # at every state so entry points other than `nfa.start` (a
    # lookaround's sub-NFA, a caller starting mid-graph) are covered. A
    # grey child is a back edge, which is a cycle. Pass 1 deletes the
    # general-SPLIT states first.
    var found = List[Bool](fill=False, length=2)
    for p in range(2):
        var cut = p == 1
        if cut and not old and not found[0]:
            break
        var color = List[Int](fill=0, length=n)  # 0 white, 1 grey, 2 black
        var fs = List[Int]()  # DFS frame: state
        var fc = List[Int]()  # DFS frame: next child cursor
        var hit = False
        for root in range(n):
            if hit:
                break
            if color[root] != 0:
                continue
            if cut and gsplit[root]:
                color[root] = 2
                continue
            color[root] = 1
            fs.append(root)
            fc.append(0)
            while len(fs) > 0:
                var top = len(fs) - 1
                var v = fs[top]
                var k = fc[top]
                if k > 1:
                    color[v] = 2
                    _ = fs.pop()
                    _ = fc.pop()
                    continue
                fc[top] = k + 1
                var child = c0[v] if k == 0 else c1[v]
                if child < 0 or child >= n:
                    continue
                if cut and gsplit[child]:
                    continue
                if color[child] == 1:
                    hit = True
                    break
                if color[child] == 0:
                    color[child] = 1
                    fs.append(child)
                    fc.append(0)
        found[p] = hit

    if not old and not found[0]:
        return SbtDepthPlan(False, True)
    return SbtDepthPlan(True, not found[1])


def _sbt_depth_plan_ptr(nfa: NFA, cyclic: List[Bool]) -> SbtDepthPlan:
    """`_sbt_depth_plan_list` with every array reached through a raw
    pointer and the DFS stack kept as a buffer with its own top — the form
    the comptime interpreter runs (see `_split_cycle_flags_ptr` for what
    it charges). A state enters the DFS stack once per pass, so `n` slots
    hold it."""
    var n = len(nfa.states)
    var sp = nfa.states.unsafe_ptr()
    var cyc = cyclic.unsafe_ptr()
    # c0/c1: the (at most two) states `_sbt_try_match[i]` can call.
    var c0_l = List[Int](unsafe_uninit_length=n + 1)
    var c1_l = List[Int](unsafe_uninit_length=n + 1)
    var gs_l = List[Bool](unsafe_uninit_length=n + 1)
    var color_l = List[Int](unsafe_uninit_length=n + 1)
    var fs_l = List[Int](unsafe_uninit_length=n + 1)
    var fc_l = List[Int](unsafe_uninit_length=n + 1)
    var c0 = c0_l.unsafe_ptr()
    var c1 = c1_l.unsafe_ptr()
    var gsplit = gs_l.unsafe_ptr()
    var color = color_l.unsafe_ptr()  # 0 white, 1 grey, 2 black
    var fs = fs_l.unsafe_ptr()  # DFS frame: state
    var fc = fc_l.unsafe_ptr()  # DFS frame: next child cursor
    for i in range(n):
        ref s = sp[unsafe_offset=i]
        var kind = s.kind
        c0[unsafe_offset=i] = -1
        c1[unsafe_offset=i] = -1
        gsplit[unsafe_offset=i] = False
        if kind == NFAStateKind.match:
            continue
        if kind == NFAStateKind.split:
            # Greedy loops carry the body in out1, lazy ones in out2.
            var b = s.out1 if s.greedy else s.out2
            var simple = False
            if b >= 0 and b < n and sp[unsafe_offset=b].out1 == i:
                simple = sp[unsafe_offset=b].kind.is_consuming()
            if simple:
                # Iterative: the body is never called, only the exit.
                c0[unsafe_offset=i] = s.out2 if s.greedy else s.out1
            else:
                gsplit[unsafe_offset=i] = True
                c0[unsafe_offset=i] = s.out1
                c1[unsafe_offset=i] = s.out2
            continue
        if kind == NFAStateKind.lookahead or kind == NFAStateKind.lookbehind:
            c0[unsafe_offset=i] = s.sub_start
            c1[unsafe_offset=i] = s.out1
            continue
        c0[unsafe_offset=i] = s.out1

    # The older predicate: a cyclic SPLIT the walker runs recursively.
    var old = False
    for i in range(n):
        if (
            gsplit[unsafe_offset=i]
            and cyc[unsafe_offset=i]
            and sp[unsafe_offset=i].out2 != -1
        ):
            old = True
            break

    # Two iterative three-colour DFS passes over the call graph, rooted
    # at every state (see `_sbt_depth_plan_list`). Pass 1 deletes the
    # general-SPLIT states first.
    var found0 = False
    var found1 = False
    for p in range(2):
        var cut = p == 1
        if cut and not old and not found0:
            break
        for i in range(n):
            color[unsafe_offset=i] = 0
        var nf = 0
        var hit = False
        for root in range(n):
            if hit:
                break
            if color[unsafe_offset=root] != 0:
                continue
            if cut and gsplit[unsafe_offset=root]:
                color[unsafe_offset=root] = 2
                continue
            color[unsafe_offset=root] = 1
            fs[unsafe_offset=nf] = root
            fc[unsafe_offset=nf] = 0
            nf += 1
            while nf > 0:
                var top = nf - 1
                var v = fs[unsafe_offset=top]
                var k = fc[unsafe_offset=top]
                if k > 1:
                    color[unsafe_offset=v] = 2
                    nf -= 1
                    continue
                fc[unsafe_offset=top] = k + 1
                var child = (
                    c0[unsafe_offset=v] if k == 0 else c1[unsafe_offset=v]
                )
                if child < 0 or child >= n:
                    continue
                if cut and gsplit[unsafe_offset=child]:
                    continue
                if color[unsafe_offset=child] == 1:
                    hit = True
                    break
                if color[unsafe_offset=child] == 0:
                    color[unsafe_offset=child] = 1
                    fs[unsafe_offset=nf] = child
                    fc[unsafe_offset=nf] = 0
                    nf += 1
        if p == 0:
            found0 = hit
        else:
            found1 = hit

    if not old and not found0:
        return SbtDepthPlan(False, True)
    return SbtDepthPlan(True, not found1)


def sbt_depth_plan[
    fast: Bool = True
](nfa: NFA, cyclic: List[Bool]) -> SbtDepthPlan:
    """Comptime: whether the backtracker can recurse without bound on
    `nfa`, and if so where the stack check has to go.

    The graph walked here is the **specialized call graph** — the edges
    `_sbt_try_match[v]` can actually recurse along, not the NFA's — so
    the answer is exact rather than an over-approximation:

    - a simple greedy loop consumes its body ITERATIVELY and only ever
      calls its exit (`out2`); a simple lazy loop likewise (`out1`).
      That is why `a+`, `[a-z]*` and `.*?` are cycles in the NFA and not
      in this graph, and why they pay nothing;
    - MATCH calls nothing; lookaround calls its sub-NFA then its
      continuation; everything else calls `out1`.

    The counted-repeat rewrite (`_sbt_counted_shape`) is deliberately
    NOT modelled: it replaces a chain of states with a direct edge to
    that chain's exit, so ignoring it can only leave edges in, never
    take reachability out — the conservative direction — and it is
    gated on this very analysis reporting no cycle.

    `needs_guard` keeps the older predicate (a cyclic SPLIT the walker
    runs recursively) as a floor, OR'd with the call-graph answer, so
    nothing that used to be guarded — or gated off the memo lane and the
    counted-repeat rewrite, which both key off this — can silently stop
    being.

    `splits_are_fvs` re-runs the same walk with the general-SPLIT states
    deleted. False there means those states are NOT a feedback vertex
    set and a check confined to them would miss a cycle, so the walker
    checks on entry to every state instead.

    **Cost.** Everything is one flat pass over lists. A comptime call
    that takes the NFA copies it (~0.7 ms per 100 states), so calling
    `_sbt_is_simple_body` from inside these walks would make the pass
    quadratic in the NFA — on the ~2100-state `(?u)\\p{L}+` that crashed
    the compiler outright. The body test is therefore written out here,
    once per state, and must stay in step with `_sbt_is_simple_body`.

    `fast` (the default, what the comptime interpreter runs) selects
    `_sbt_depth_plan_ptr`, the same pass over raw pointers. A caller that
    runs the analysis at runtime (tests that build NFAs natively) passes
    `fast=False` and gets the List version, the reference.

    `cyclic` is `split_cycle_flags(nfa)`, THREADED IN rather than
    recomputed: calls made inside a comptime body are never memoized
    (only decl-level `comptime x = f(args)` applies are), so computing
    the flags here re-ran a full Tarjan pass for every distinct caller
    of the plan. The single-pattern engine passes `Regex._cyclic` and
    reads the plan once as `Regex._sbt_plan`; the walkers (`_sbt_run*`,
    `_sbt_try_match`, `confirm_span`) obtain both through decl-level
    applies on the memoized NFA, which hit the same cache entries.
    """
    comptime if not fast:
        return _sbt_depth_plan_list(nfa, cyclic)
    else:
        return _sbt_depth_plan_ptr(nfa, cyclic)


def sbt_depth_plan_of[fast: Bool = True](nfa: NFA) -> SbtDepthPlan:
    """Convenience form that runs its own cycle pass. For tests and
    one-off callers only — production code threads the flags (see
    `sbt_depth_plan`) so the Tarjan pass runs once per pattern."""
    return sbt_depth_plan[fast](nfa, split_cycle_flags[fast](nfa))


def _sbt_needs_depth_guard(nfa: NFA) -> Bool:
    """Comptime: True when the backtracker can recurse to a depth that
    grows with the input, so the walk has to watch its stack.

    False for every NFA whose only cycles are the simple greedy/lazy
    loops the walker compiles to iteration (`a*`, `\\d+`, `.*?`) — the
    overwhelming majority — and those pay nothing at all: no floor, no
    compare, no address materialized. Keeping the guard off them
    measured ~1.25-1.6x on recursion-heavy patterns when it was applied
    unconditionally.

    Also the gate for the (state, pos) memo (`sbt_memo_rows`), for the
    counted-repeat rewrite (`_sbt_counted_shape`) and for the
    leftmost-first lane's anchored backtracker attempt
    (`_lf_anchored_sbt`): all three want "can this pattern recurse per
    input byte".

    Runs its own cycle pass and its own plan — for tests and one-off
    callers. Production code reads
    `Regex._sbt_plan.needs_guard` (`Regex._sbt_general_loop`) or a
    decl-level `sbt_depth_plan(nfa, cyclic)` apply instead: a call to
    THIS from inside a comptime body re-runs both passes.
    """
    return sbt_depth_plan_of(nfa).needs_guard


# Cap on the (state, pos) memo: 2Mi bits = 256KB of zeroed scratch. A walk
# whose `sbt_memo_rows * (input_len + 1)` exceeds it stays unmemoized — the
# budget and depth caps still bound it, exactly as before.
comptime SBT_MEMO_BITS = 2_097_152

# Largest NFA that gets a memoized walker at all. The memoized walk is a
# SECOND instantiation of the whole specialized backtracker — one function
# per state — so what it costs is compile time and binary size in
# proportion to the NFA. The UTF-8 property classes build ~2100-state NFAs
# (`(?u)\p{L}+`), and instantiating a second walker for those crashed the
# compiler outright on test_utf8.mojo. Such patterns also exhaust
# SBT_MEMO_BITS after a couple of hundred input bytes, so there is little
# to give up: 64 states covers the shapes the memo is for
# (`(a|aa)+b`, `([a-z]+[0-9]+)+x`, nested captured quantifiers).
comptime SBT_MEMO_MAX_STATES = 64

# How much work a memoized attempt may spend per cell of its own memo
# table before it is abandoned to the Pike VM.
#
# The memo lane is a GAMBLE: it is only reached after a walk already blew
# SBT_BUDGET, and it pays off only when memoization collapses the search
# to roughly one visit per (state, position) pair. The Pike VM — the
# engine we fall back to if the gamble fails — costs O(rows * (n+1))
# state visits by construction, i.e. one pass over exactly the same
# table. So a memoized attempt that spends more than a small multiple of
# its table size has already lost: finishing it cannot beat the fallback
# it is trying to avoid, and every further unit is pure waste.
#
# Measured on the two shapes that define the trade (see
# `sbt_memo_budget`): `(a|aa)+b` on 1500 `a`s — the shape the memo exists
# for — completes its first walk in 15,002 units against a table of
# 9*1501 cells, i.e. ~1.1 units per cell. `(a+)+b` on 600 `a`s — a shape
# whose blow-up is the *iterative* giveback of `a+`, which the memo
# cannot collapse — never completes: it burned the whole 200,000-unit
# budget and then went to the Pike VM anyway, turning a 137us search into
# 833us. Factor 4 leaves the first ~3.6x headroom (54,036 allowed against
# 15,002 used) and cuts the second's doomed attempt to 16,828 units, ~8%
# of what it used to waste.
comptime SBT_MEMO_BUDGET_FACTOR = 4

# Floor under the memo budget: `rows * (n+1)` is tiny for short inputs,
# where the Pike VM's own fixed costs (thread lists, slot vectors) are
# what dominate rather than its asymptotic pass. A few thousand units is
# below the noise of one fallback either way.
comptime SBT_MEMO_BUDGET_MIN = 4096


@always_inline
def sbt_memo_budget(rows: Int, input_len: Int) -> Int:
    """Work units a memoized attempt gets — see SBT_MEMO_BUDGET_FACTOR.

    Never more than SBT_BUDGET: the memo lane is a retry of a walk that
    already spent that much, not an extension of it.
    """
    var by_table = SBT_MEMO_BUDGET_FACTOR * rows * (input_len + 1)
    return min(SBT_BUDGET, max(SBT_MEMO_BUDGET_MIN, by_table))


def sbt_memo_ok(nfa: NFA) -> Bool:
    """Comptime: True when "this state at this position was explored and
    failed" is a sound thing to cache for `nfa`.

    The memo keys a subtree's outcome on (state, position) alone, so it
    holds only when nothing else feeds that outcome. Capture slots do not:
    the walkers never branch on a slot, they only write one — except at a
    BACKREF, which reads them. Lookaround is excluded for a different
    reason: its sub-match re-enters the same states with `anchored_end`
    forced False, so a failure recorded for the outer (anchored) run would
    be read back by a walk whose MATCH accepts anywhere.
    """
    for i in range(len(nfa.states)):
        var kind = nfa.states[i].kind
        if (
            kind == NFAStateKind.backref
            or kind == NFAStateKind.lookahead
            or kind == NFAStateKind.lookbehind
        ):
            return False
    return True


def sbt_memo_rows(nfa: NFA, needs_guard: Bool) -> Int:
    """Comptime: how many rows the memo bitset needs, or 0 when this NFA
    gets no memo at all. Tests read it to pin the gate. `needs_guard` is
    the caller's `sbt_depth_plan(...).needs_guard` (threaded, not
    recomputed — see `sbt_depth_plan`).

    A pattern only re-explores a (state, pos) pair by going round a cycle,
    every cycle crosses a SPLIT, and cyclic *simple* loops are compiled to
    iteration — so a general cyclic SPLIT (exactly what
    `_sbt_needs_depth_guard` looks for) is the marker for "this pattern can
    re-explore at all". Patterns without one, the overwhelming majority,
    get nothing.

    Patterns bigger than SBT_MEMO_MAX_STATES are excluded too — see that
    constant; a memoized walker is a second instantiation of the whole
    backtracker.

    The row is then the state index itself, not a dense numbering of the
    memoized states. Dense numbering would need a per-state scan of the NFA
    inside every walker instantiation, and comptime memoization keys on the
    argument list: `(?u)\\p{L}+` has ~800 general SPLITs over ~2100
    states, and that scan more than doubled test_utf8.mojo's compile time.
    The bits an unmemoized state wastes cost nothing but address space, and
    SBT_MEMO_BITS bounds that.
    """
    if len(nfa.states) > SBT_MEMO_MAX_STATES:
        return 0
    if not sbt_memo_ok(nfa):
        return 0
    if not needs_guard:
        return 0
    return len(nfa.states)


def sbt_memo_rows_of(nfa: NFA) -> Int:
    """Convenience form for tests: runs the depth plan itself. The
    walkers pass `plan.needs_guard` from their decl-level plan apply."""
    return sbt_memo_rows(nfa, _sbt_needs_depth_guard(nfa))


def sbt_saves_eagerly(nfa: NFA) -> Bool:
    """Comptime: must a SAVE write its slot BEFORE its continuation runs?
    True when something reads capture slots mid-walk: a BACKREF, or a
    lookaround (its sub-walk runs on a copy of the slots, and a positive
    one hands its writes back). Without either, `_sbt_walk` writes slots
    on the unwind of a successful walk instead."""
    for i in range(len(nfa.states)):
        match nfa.states[i].kind:
            case .backref | .lookahead | .lookbehind:
                return True
            case _:
                pass
    return False


def sbt_save_once_bytes(nfa: NFA, cyclic: List[Bool]) -> String:
    """Comptime: one byte per state, 1 for a SAVE whose slot it alone
    writes and which lies on no cycle (`cyclic`, `split_cycle_flags`) —
    so it runs at most once on any path, and on a successful one it is
    the slot's only write. A group under a quantifier (cyclic) or copied
    by a counted repetition (several SAVE states per slot) reads 0."""
    var n = len(nfa.states)
    var writers = List[Int](fill=0, length=2 * nfa.group_count + 2)
    for i in range(n):
        match nfa.states[i].kind:
            case .save:
                var slot = nfa.states[i].save_slot
                if slot >= 0 and slot < len(writers):
                    writers[slot] += 1
            case _:
                pass
    var out = String(unsafe_uninit_length=n)
    var p = out.unsafe_ptr_mut()
    for i in range(n):
        var once = False
        match nfa.states[i].kind:
            case .save:
                var slot = nfa.states[i].save_slot
                once = (
                    slot >= 0
                    and slot < len(writers)
                    and writers[slot] == 1
                    and not cyclic[i]
                )
            case _:
                pass
        Pointer(to=p[unsafe_offset=i]).unsafe_store(UInt8(1 if once else 0))
    return out^


@always_inline
def _sbt_slots_load[n: Int](slots_addr: Int) -> Array[Int, n]:
    """The `n` capture slots at `slots_addr`, as a value."""
    var a = Array[Int, n](fill=-1)
    comptime if n > 0:
        var sl = Pointer[Int, MutAnyOrigin](unsafe_from_address=slots_addr)
        for k in range(n):
            a[k] = sl[unsafe_offset=k]
    return a^


@always_inline
def _sbt_slots_store[n: Int](slots_addr: Int, a: Array[Int, n]):
    """Write `a` over the `n` capture slots at `slots_addr`."""
    comptime if n > 0:
        var sl = Pointer[Int, MutAnyOrigin](unsafe_from_address=slots_addr)
        for k in range(n):
            sl[unsafe_offset=k] = a[k]


@always_inline
def _sbt_slots_alive[n: Int](a: Array[Int, n]):
    """A use of `a` and nothing else: a local whose ADDRESS was handed to
    a walk must still be in use after that walk returns, or its stack
    slot's lifetime ends at the address-of and the walk writes into a
    slot the optimizer is free to reuse."""
    pass


@always_inline
def _sbt_giveback[
    origin: Origin,
    //,
    pattern: String,
    body_idx: Int,
    exit_idx: Int,
    num_slots: Int,
    anchored_end: Bool,
    memo_on: Bool,
](
    input: Span[Byte, origin],
    lo_pos: Int,
    max_pos: Int,
    slots_addr: Int,
    mut budget: Int,
    memo_addr: Int,
    stack_floor: Int,
    end_at: Int,
) -> Int:
    """A greedy loop's exit (`exit_idx`), tried from `max_pos` back down to
    `lo_pos` once the body (`body_idx`, one consuming state) has eaten
    everything it can. Shared by the simple loop (`lo_pos` = its entry)
    and the counted greedy chain (`lo_pos` = past its required copies).

    `@always_inline` is load-bearing: this is the body of the one
    `_sbt_try_match` state that owns the loop, split out only so both
    loop forms share it — it must add no frame and no call to a walk
    that can recurse per input byte (see `_sbt_needs_depth_guard`).

    Trivial exits — MATCH directly, or ANCHOR(EOL/EOL_MULTILINE) → MATCH
    — are folded in, skipping the recursive call on the success path."""
    # The light copy, as in `_sbt_try_match`: the two reads below are
    # interpreter calls that take the NFA.
    comptime nfa_full = _build_static_nfa(pattern)
    comptime nfa = nfa_unpack(static_bytes[nfa_pack(nfa_full)]())
    comptime exit_is_match = _exit_is_match(nfa, exit_idx)
    comptime exit_is_eol_then_match = _exit_is_eol_then_match(nfa, exit_idx)
    var input_len = len(input)
    comptime if exit_is_match and anchored_end:
        # Anchored MATCH accepts only at the target position
        # (`end_at`, else end of input); the loop can stop
        # anywhere in [lo_pos, max_pos].
        var target = end_at if end_at >= 0 else input_len
        if lo_pos <= target and target <= max_pos:
            return target
        return -1
    elif exit_is_match:
        # Greedy `body* MATCH` — max_pos is the longest match.
        return max_pos
    elif exit_is_eol_then_match and anchored_end:
        # With MATCH anchored to the target, success reduces to
        # the loop reaching it AND the EOL anchor holding there.
        # At end of input the anchor is trivially true, which is
        # the only case when `end_at` is unset.
        comptime anchored_eol_ml = (
            nfa.states[exit_idx].anchor_type == AnchorKind.eol_multiline
        )
        var target = end_at if end_at >= 0 else input_len
        if lo_pos <= target and target <= max_pos:
            if target == input_len:
                return target
            comptime if anchored_eol_ml:
                if input.unsafe_get(target) == CHAR_NEWLINE:
                    return target
        return -1
    elif exit_is_eol_then_match:
        # Greedy `body* ANCHOR(EOL/EOL_MULTILINE) MATCH` — fold
        # the anchor check into the loop so we don't recurse for
        # every position checked.
        comptime is_multiline_eol = (
            nfa.states[exit_idx].anchor_type == AnchorKind.eol_multiline
        )
        var p = max_pos
        while p >= lo_pos:
            comptime if is_multiline_eol:
                if p == input_len or input.unsafe_get(p) == CHAR_NEWLINE:
                    return p
            else:
                if p == input_len:
                    return p
            p -= 1
        return -1
    else:
        # General exit: hand bytes back one at a time. Every
        # position in [lo_pos, max_pos) holds a byte the body ate,
        # so an exit that cannot START on such a byte fails
        # there without being run (auto-possessification). Scoped to
        # this arm: `_sbt_loop_filter` walks the NFA through
        # `first_byte_bitmap_of`, and the folded forms never read it.
        comptime lf = _sbt_loop_filter(nfa, body_idx, exit_idx)
        comptime mode = lf.mode
        comptime exit_bits = lf.exit_bits
        comptime exit_byte = _sbt_single_byte(exit_bits)
        comptime match mode:
            case .possessive:
                # Only max_pos can start the exit — and the mode
                # also proves the exit consumes a byte, so end of
                # input cannot match either. No first-byte test
                # here: the exit's own first state runs exactly
                # that test, specialized, one call deeper.
                if max_pos < input_len:
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=exit_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        max_pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                return -1
            case .all | .filter:
                var p = max_pos
                while p >= lo_pos:
                    if budget < 0:
                        return -1
                    comptime if mode == SbtGiveback.filter:
                        # p == input_len is skipped too: the exit
                        # needs a byte and there is none left.
                        if p >= input_len or not _sbt_first_byte_test[
                            exit_bits, exit_byte
                        ](input.unsafe_get(p)):
                            p -= 1
                            continue
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=exit_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        p,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result >= 0:
                        return result
                    p -= 1
                return -1


@always_inline
def _sbt_try_match[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
    memo_on: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    mut slots: Array[Int, num_slots],
    mut budget: Int,
    memo_addr: Int,
    stack_floor: Int = 0,
    end_at: Int = -1,
) -> Int:
    """The specialized backtracker from `state_idx` at `pos`, on the
    caller's `slots`: the match end, or -1. See `_sbt_walk`, which is the
    walk; this entry only turns `slots` into the address the walk threads
    through its calls.

    `slots` must be all -1 on entry unless the pattern has a BACKREF or a
    lookaround (`sbt_saves_eagerly`): the walk then writes a slot only on
    the way out of a successful match, and only where it still reads -1.
    A failed attempt leaves `slots` as it found them either way."""
    # No slots, no address: taking one would pin an empty array in the
    # caller's frame for a walk that never reads it.
    var slots_addr = 0
    comptime if num_slots > 0:
        slots_addr = Int(slots.unsafe_ptr())
    return _sbt_walk[
        pattern=pattern,
        state_idx=state_idx,
        num_slots=num_slots,
        anchored_end=anchored_end,
        memo_on=memo_on,
    ](input, pos, slots_addr, budget, memo_addr, stack_floor, end_at)


def _sbt_walk[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
    memo_on: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    slots_addr: Int,
    mut budget: Int,
    memo_addr: Int,
    stack_floor: Int = 0,
    end_at: Int = -1,
) -> Int:
    """Compile-time specialized backtracking match.

    The capture slots are reached through `slots_addr`, the address of
    the caller's `num_slots` Ints — an Int in a register, not the `Array`.
    A `mut Array` argument of an out-of-line function is passed and
    returned BY VALUE (the walk's LLVM signature was `{ i64, { [N x i64]
    }, i64 } (..., { [N x i64] }, ...)`): every call that was not inlined
    copied all the slots in and all of them back out, and every merge of
    two paths selected between two copies of them. `heapbt_match` and the
    memo bitset (`memo_addr`) travel the same way.

    Each instantiation of [pattern, state_idx] produces a specialized function
    that handles exactly one NFA state kind with all fields baked in.
    Charset membership uses bitmaps extracted at compile time.

    The kind dispatch is an exhaustive `comptime match` with no `case _`,
    and it is the last statement of the function: there is no fallthrough
    `return -1` behind it. A new `NFAStateKind` therefore fails to compile
    here ("'match' is not exhaustive", then "return expected at end of
    function") instead of silently meaning "no match". Two `comptime
    guard`s sit in front of it and each leaves the function: `state_idx <
    0` (an absent out) elaborates neither the preamble nor the dispatch,
    and the counted-repetition rewrite elaborates the preamble but not the
    dispatch.

    When `anchored_end` is True, MATCH only accepts at end of input
    (fullmatch semantics). This must be enforced inside the engine rather
    than by filtering the result: a leftmost-first engine may prefer a
    shorter alternative (e.g. `(a|ab)` on "ab" returns end 1), so a
    post-hoc `end == len` check would reject valid full matches.

    The budget pointer tracks remaining work units. Each call decrements it.
    When exhausted, returns -1 (no match). This bounds pathological patterns
    to O(BUDGET) total operations regardless of nesting structure.

    `memo_addr` is the address of the (state, pos) visited bitset the
    general-SPLIT branch consults when `memo_on` — 0, and untouched, on
    every other walk, which is all of them until one exhausts the budget
    (see `_sbt_run_memo`).
    """
    # The NFA rides behind the pattern string: this is the same memoized
    # comptime call as `Regex.nfa` (one evaluation per pattern), and the
    # instantiation's symbol name carries the pattern, not a printed NFA.
    comptime nfa_full = _build_static_nfa(pattern)
    # Everything this function READS per state comes from a light copy
    # of it (nfa_light.mojo): a decl-level read of the original costs as
    # much as the heap of the evaluation that built it — 107 ms per
    # `nfa.states[i]` for a `\\p{..}` pattern, against 0.1 ms here. Each
    # of the three steps is a memoized apply: one round trip per pattern.
    comptime nfa = nfa_unpack(static_bytes[nfa_pack(nfa_full)]())
    budget -= 1
    if budget < 0:
        return -1

    comptime guard state_idx >= 0 else:
        return -1
    comptime state = nfa.states[state_idx]
    comptime kind = state.kind
    # Stack tracking is free for NFAs that cannot recurse without
    # bound: GUARD folds to False, `stack_floor` stays the constant
    # 0 its callers pass, and every check below compiles out.
    # Decl-level applies on the memoized NFA: the same cache entries
    # `Regex._cyclic` / `Regex._sbt_plan` filled, so neither pass
    # re-runs per state instantiation (see `sbt_depth_plan`).
    # They take the ORIGINAL: those entries are keyed on it, a cache hit
    # is free, and re-running either pass on the copy would not be.
    comptime CYC = split_cycle_flags(nfa_full)
    comptime PLAN = sbt_depth_plan(nfa_full, CYC)
    comptime GUARD = PLAN.needs_guard
    # Where the check goes. General SPLITs are a feedback vertex set
    # of the call graph for every shape seen so far, so the check
    # normally lives in that one (already-recursive) branch and the
    # hot chain states — CHAR/CHARSET/SAVE, whose calls are in tail
    # position — keep the exact code they had. Checking every state
    # measured ~1.6x on recursion-heavy patterns, so the walker only
    # falls back to that when the analysis says the narrow placement
    # would leave a cycle unchecked.
    comptime GUARD_AT_SPLIT = GUARD and PLAN.splits_are_fvs
    comptime GUARD_AT_ENTRY = GUARD and not PLAN.splits_are_fvs
    # NOTE: GUARD_AT_ENTRY has never been exercised. No pattern in
    # the tree — and none I could construct — makes `splits_are_fvs`
    # False, because any loop containing another loop's SPLIT has a
    # non-simple body and so is itself a general SPLIT on the cycle.
    # It is kept rather than turned into a comptime error because it
    # is the strictly-safe direction (check more often, never fewer),
    # and a regex library must not refuse to compile a pattern. Treat
    # it as untested code if it ever starts firing.
    comptime if GUARD_AT_ENTRY:
        if sbt_stack_here() < stack_floor:
            budget = -1
            return -1
    # A counted repetition (`x{n,m}`) with a single-state body is
    # compiled to a bounded loop instead of the chain of copies the NFA
    # holds: `hi` bytes consumed iteratively, then handed back one at a
    # time down to `lo`. Recognised at the chain's FIRST state, so the
    # rest of the chain gets no instantiation at all — that is what
    # makes `a{1,2000}` compile in seconds rather than minutes, and
    # what keeps its walk one frame deep instead of 2000.
    #
    # `not GUARD` is both a correctness gate and a compile-time one:
    # `_sbt_counted_shape` must not be asked about an NFA that recurses
    # per input byte, and it takes the NFA by value, which a comptime
    # call copies (~0.7 ms per 100 states) once per instantiated state.
    #
    # This shape is deliberate and was measured. Only a comptime
    # condition `A and B` actually short-circuits B; a `comptime` decl in
    # a function body does not memoize and is re-evaluated per
    # instantiation, so every "tidier" form pays the call on NFAs that can
    # never use it. The timings were taken with the condition spelled
    # `comptime if A and B:`; the guard below negates that same
    # conjunction and short-circuits identically.
    # Cold compile of `(?u)\p{L}+`, `(?u)\p{Han}+`, `(?u)\p{Greek}`,
    # each in an isolated MODULAR_CACHE_DIR (the on-disk cache makes any
    # other A/B a lie):
    #
    #   no branch at all                        137.6 s
    #   this form                               140.3 s   (+1.9%)
    #   hoisted to one `comptime` decl          149.2 s   (+8.4%)
    #
    # The second call below is NOT redundant work per state: the `else`
    # body of a `comptime guard` that holds is never elaborated, so the
    # decl only runs where the branch actually fires — at most one extra
    # evaluation per counted chain, versus one per state for the hoisted
    # form. And when it does fire, every path of it returns, so nothing
    # below the guard — the kind dispatch — is elaborated for that state.
    comptime guard not (
        not GUARD and _sbt_counted_shape(nfa, state_idx).ok
    ) else:
        comptime counted = _sbt_counted_shape(nfa, state_idx)
        comptime clo = counted.lo
        comptime chi = counted.hi  # -1 = unbounded
        comptime cexit = counted.exit
        comptime bkind = nfa.states[counted.body].kind
        comptime bchar = nfa.states[counted.body].char_value
        comptime bbits = _sbt_body_bits(nfa, counted.body)
        comptime bneg = _sbt_body_negated(nfa, counted.body)
        var input_len = len(input)
        var min_pos = pos + clo

        # `hi != lo` is guaranteed by the gate, so both forms below
        # really do hand positions to the exit one at a time. Where
        # they call it per position they use the simple loop's
        # giveback analysis (`_sbt_loop_filter`): a position holding a
        # byte the body ate that the exit cannot START on is a
        # guaranteed failure and is skipped without being run. The
        # greedy form only needs that analysis on the path that
        # actually calls the exit, so it is scoped into that branch.
        comptime if counted.greedy:
            var limit = input_len
            comptime if chi >= 0:
                if pos + chi < limit:
                    limit = pos + chi
            var max_pos = pos
            while max_pos < limit and _sbt_body_byte[bkind, bchar, bbits, bneg](
                input.unsafe_get(max_pos)
            ):
                max_pos += 1
            if max_pos < min_pos:
                return -1
            # The simple loop's giveback, floored at `min_pos`: the
            # chain may not hand back past its required copies.
            return _sbt_giveback[
                pattern=pattern,
                body_idx=counted.body,
                exit_idx=cexit,
                num_slots=num_slots,
                anchored_end=anchored_end,
                memo_on=memo_on,
            ](
                input,
                min_pos,
                max_pos,
                slots_addr,
                budget,
                memo_addr,
                stack_floor,
                end_at,
            )
        else:
            # Lazy: take the required copies, then try the exit after
            # each further copy — shortest count first, the mirror of
            # the greedy giveback and of the simple lazy loop.
            comptime lf = _sbt_loop_filter(nfa, counted.body, cexit)
            var limit = input_len
            comptime if chi >= 0:
                if pos + chi < limit:
                    limit = pos + chi
            var cur = pos
            while cur < min_pos:
                if cur >= input_len or not _sbt_body_byte[
                    bkind, bchar, bbits, bneg
                ](input.unsafe_get(cur)):
                    return -1
                cur += 1
            comptime skip = lf.mode != SbtGiveback.all
            comptime stop_bits = lf.stop_bits
            while True:
                comptime if skip:
                    cur = _sbt_class_skip[stop_bitmap=stop_bits](input, cur)
                    # Past `limit` every remaining candidate was a body
                    # byte the exit cannot start on, so all of them are
                    # refuted at once.
                    if cur >= input_len or cur > limit:
                        return -1
                if budget < 0:
                    return -1
                var result = _sbt_walk[
                    pattern=pattern,
                    state_idx=cexit,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    cur,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
                if result >= 0:
                    return result
                if cur >= limit:
                    break
                if not _sbt_body_byte[bkind, bchar, bbits, bneg](
                    input.unsafe_get(cur)
                ):
                    break
                cur += 1
            return -1

    comptime match kind:
        case .match:
            comptime if anchored_end:
                # `end_at` lets a caller demand a match ending at a
                # specific offset while still seeing the WHOLE input, so
                # lookahead and anchors resolve against the real text
                # rather than a truncated slice (set_prefilter.mojo).
                if pos == (end_at if end_at >= 0 else len(input)):
                    return pos
                return -1
            else:
                return pos

        case .char:
            if pos >= len(input):
                return -1
            if UInt32(input.unsafe_get(pos)) == state.char_value:
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos + 1,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            return -1

        case .any:
            if pos >= len(input):
                return -1
            if input.unsafe_get(pos) != CHAR_NEWLINE:
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos + 1,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            return -1

        case .charset:
            # Extract bitmap and negated flag at compile time.
            # The SIMD bitmap materializes correctly from comptime to runtime,
            # giving O(1) ASCII membership without needing the full CharSet.
            comptime cs = nfa.charsets[state.charset_index]
            comptime bitmap = cs.bitmap
            comptime negated = cs.negated
            if pos >= len(input):
                return -1
            var ch = UInt32(input.unsafe_get(pos))
            if _sbt_bitmap_check[bitmap](negated, ch):
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos + 1,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            return -1

        case .split:
            comptime out1 = state.out1
            comptime out2 = state.out2
            # Detect a simple single-state body loop: SPLIT → body → SPLIT
            # This covers a*, a+, \d*, \w+, [a-z]*, etc. Greedy loops carry
            # the body in out1, lazy loops in out2.
            comptime is_simple_loop = state.greedy and _sbt_is_simple_body(
                nfa, state_idx, out1
            )
            comptime is_simple_lazy = (
                not state.greedy
            ) and _sbt_is_simple_body(nfa, state_idx, out2)
            comptime if is_simple_loop:
                # Greedy: scan forward consuming as many chars as possible,
                # then try the exit (out2) from rightmost to leftmost position.
                comptime body = nfa.states[out1]
                var input_len = len(input)
                var max_pos = pos
                comptime match body.kind:
                    case .any:
                        while (
                            max_pos < input_len
                            and input.unsafe_get(max_pos) != CHAR_NEWLINE
                        ):
                            max_pos += 1
                    case .char:
                        comptime bv = body.char_value
                        while (
                            max_pos < input_len
                            and UInt32(input.unsafe_get(max_pos)) == bv
                        ):
                            max_pos += 1
                    case .charset:
                        comptime cs = nfa.charsets[body.charset_index]
                        comptime bitmap = cs.bitmap
                        comptime negated = cs.negated
                        while max_pos < input_len and _sbt_bitmap_check[bitmap](
                            negated, UInt32(input.unsafe_get(max_pos))
                        ):
                            max_pos += 1
                    case _:
                        pass
                return _sbt_giveback[
                    pattern=pattern,
                    body_idx=out1,
                    exit_idx=out2,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos,
                    max_pos,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            elif is_simple_lazy:
                # Lazy: try the exit (out1 — lazy splits prefer it) first,
                # then consume one body char (out2) and repeat. This is
                # the iterative form of the general-SPLIT recursion, so
                # lazy loops neither recurse per byte nor need the depth
                # guard. (An earlier version tested out1 for the loop-back
                # and so never fired for real lazy quantifiers.)
                comptime body = nfa.states[out2]
                # Same analysis as the greedy giveback, run forwards: a
                # position whose byte the body eats and the exit cannot
                # start is a guaranteed exit failure, so the walker jumps
                # straight to the next byte that either starts the exit or
                # stops the body instead of calling the exit per byte.
                comptime lf = _sbt_loop_filter(nfa, out2, out1)
                comptime skip = lf.mode != SbtGiveback.all
                comptime stop_bits = lf.stop_bits
                var input_len = len(input)
                var cur = pos
                while True:
                    comptime if skip:
                        cur = _sbt_class_skip[stop_bitmap=stop_bits](input, cur)
                        if cur >= input_len:
                            # No byte can start the exit and the body has
                            # nothing left to eat.
                            return -1
                    if budget < 0:
                        return -1
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        cur,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result >= 0:
                        return result
                    if cur >= input_len:
                        break
                    comptime match body.kind:
                        case .any:
                            if input.unsafe_get(cur) == CHAR_NEWLINE:
                                break
                            cur += 1
                        case .char:
                            comptime bv = body.char_value
                            if UInt32(input.unsafe_get(cur)) != bv:
                                break
                            cur += 1
                        case .charset:
                            comptime cs = nfa.charsets[body.charset_index]
                            comptime bitmap = cs.bitmap
                            comptime negated = cs.negated
                            if not _sbt_bitmap_check[bitmap](
                                negated, UInt32(input.unsafe_get(cur))
                            ):
                                break
                            cur += 1
                        case _:
                            pass
                return -1
            else:
                # General SPLIT (alternation, complex bodies).
                # The stack check lives here alone (see GUARD_AT_SPLIT):
                # unbounded recursion depth requires a cycle in the call
                # graph, and `sbt_depth_plan` has verified that deleting
                # these states leaves that graph acyclic — so no chain of
                # frames can nest without crossing this branch. Keeping
                # the check off the other (hot, chain-bounded) states
                # measured ~1.6x on recursion-heavy patterns.
                comptime if GUARD_AT_SPLIT:
                    if sbt_stack_here() < stack_floor:
                        # Out of stack: signal exhaustion so the caller
                        # falls back to the Pike VM rather than
                        # overflowing. Keep the plain -1: parking on a
                        # large negative sentinel so `_sbt_run` could tell
                        # stack exhaustion from work exhaustion measured
                        # 1.7x on `([a-z]+[0-9]+)+x` (5.7 -> 10.0 us), for
                        # a distinction worth nothing to the caller.
                        budget = -1
                        return -1
                # (state, pos) memo — the same reasoning as the depth
                # check, applied to work instead of stack: re-exploration
                # has to come back through a general cyclic SPLIT, so one
                # bit per (SPLIT, position) is enough to collapse the
                # exponential re-walks of `(?:a|aa)+b` into a single visit
                # each. Every state reaching this branch gets a row —
                # marking an acyclic alternation too is sound and saves the
                # comptime scan it would take to exclude it.
                #
                # `memo_on` is a comptime switch rather than a runtime test
                # on the buffer, so the memoized walker is a separate
                # instantiation and the ordinary path below keeps the exact
                # shape it had before the memo existed — plain locals,
                # second call in tail position. Reaching this block through
                # `if len(memo) > 0` instead measured 1.6x on
                # `((\w+)(-(\w+))*)@(\w+)`.
                # Pinned end: an arm that cannot consume the byte before the
                # end last is dead (see `sbt_last_bytes`).
                comptime if anchored_end:
                    comptime LB = static_bytes[
                        sbt_last_bytes_pack(sbt_last_bytes(nfa))
                    ]()
                    comptime p1 = _lb_prunable(LB, out1) if out1 >= 0 else False
                    comptime p2 = _lb_prunable(LB, out2) if out2 >= 0 else False
                    comptime if p1 or p2:
                        var e = end_at if end_at >= 0 else len(input)
                        var ok1 = True
                        var ok2 = True
                        comptime if p1:
                            ok1 = _sbt_arm_admits[
                                ne=_lb_ne(LB, out1), ep=_lb_ep(LB, out1)
                            ](input, e, pos)
                        comptime if p2:
                            ok2 = _sbt_arm_admits[
                                ne=_lb_ne(LB, out2), ep=_lb_ep(LB, out2)
                            ](input, e, pos)
                        if not ok1:
                            if not ok2:
                                return -1
                            return _sbt_walk[
                                pattern=pattern,
                                state_idx=out2,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                memo_on=memo_on,
                            ](
                                input,
                                pos,
                                slots_addr,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                        if not ok2:
                            return _sbt_walk[
                                pattern=pattern,
                                state_idx=out1,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                memo_on=memo_on,
                            ](
                                input,
                                pos,
                                slots_addr,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                # First-byte filter of the two arms (`_sbt_arm_filter`): an
                # arm that must consume a byte the input does not hold here
                # fails in its first state, after a call, a budget unit and
                # — through a group — a slot written and put back. An
                # alternation of N words tried N arms that way to reach its
                # last one. `take1` / `take2` fold to True where the
                # analysis proves nothing.
                comptime A1 = _sbt_arm_filter(nfa, out1, SBT_ARM_VISITS)
                comptime A2 = _sbt_arm_filter(nfa, out2, SBT_ARM_VISITS_REST)
                var take1 = True
                var take2 = True
                comptime if A1.prune or A2.prune:
                    if pos < len(input):
                        var b0 = input.unsafe_get(pos)
                        comptime if A1.prune:
                            take1 = _sbt_first_byte_test[A1.bits, A1.single](b0)
                        comptime if A2.prune:
                            take2 = _sbt_first_byte_test[A2.bits, A2.single](b0)
                    else:
                        take1 = not A1.prune
                        take2 = not A2.prune
                comptime if memo_on:
                    var memo_idx = state_idx * (len(input) + 1) + pos
                    # The bitset arrives as a bare address. Handing the
                    # walker the `List` instead — even touched only inside
                    # this branch, which is dead whenever memo_on is False
                    # — measured 2.3x on `([a-z]+[0-9]+)+x` (5.7 -> 13.1
                    # us): a List in the body costs the whole function,
                    # dead branch or not, while an Int and a pointer cost
                    # nothing.
                    var mp = Pointer[UInt64, MutAnyOrigin](
                        unsafe_from_address=memo_addr
                    )
                    var word = memo_idx >> 6
                    var mask = UInt64(1) << UInt64(memo_idx & 63)
                    if (mp[unsafe_offset=word] & mask) != 0:
                        # Explored before, to completion, and failed.
                        # Without backrefs nothing feeding this subtree
                        # has changed, so answer straight from the bit.
                        #
                        # The unit this call already charged is NOT handed
                        # back. An earlier revision refunded it on the
                        # grounds that a hit is not work, which silently
                        # removed the memo lane's only work bound: the
                        # simple-loop giveback above issues up to one call
                        # per input byte from a SINGLE frame, so refunded hits
                        # let `(a+)+b` on 600 `a`s run 540k free calls —
                        # 833us against 137us for just conceding to the
                        # Pike VM. Charging hits makes the budget a true
                        # bound again, and `sbt_memo_budget` sets it where
                        # conceding is the better bet.
                        return -1
                    var memo_r = -1
                    if take1:
                        memo_r = _sbt_walk[
                            pattern=pattern,
                            state_idx=out1,
                            num_slots=num_slots,
                            anchored_end=anchored_end,
                            memo_on=memo_on,
                        ](
                            input,
                            pos,
                            slots_addr,
                            budget,
                            memo_addr,
                            stack_floor,
                            end_at,
                        )
                    if memo_r >= 0:
                        return memo_r
                    if take2:
                        memo_r = _sbt_walk[
                            pattern=pattern,
                            state_idx=out2,
                            num_slots=num_slots,
                            anchored_end=anchored_end,
                            memo_on=memo_on,
                        ](
                            input,
                            pos,
                            slots_addr,
                            budget,
                            memo_addr,
                            stack_floor,
                            end_at,
                        )
                    if memo_r < 0:
                        # Record only a COMPLETED failure. A subtree still
                        # on the stack stays unmarked, so an epsilon cycle
                        # re-entering it behaves exactly as before (depth
                        # guard, then the Pike fallback), and a memoized
                        # walk returns what the unmemoized one would — same
                        # match, same captures, just without re-deriving
                        # the same "no".
                        mp[unsafe_offset=word] |= mask
                    return memo_r
                var result = -1
                if take1:
                    result = _sbt_walk[
                        pattern=pattern,
                        state_idx=out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                if result >= 0:
                    return result
                if not take2:
                    return -1
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=out2,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )

        case .save:
            comptime slot = state.save_slot
            # Memoized per pattern (a decl-level apply on the original).
            comptime EAGER = sbt_saves_eagerly(nfa_full)
            comptime if slot >= 0 and EAGER:
                # A BACKREF or a lookaround reads the slots while the walk
                # is still running, so the slot is written before the
                # continuation and put back if it fails.
                var sl = Pointer[Int, MutAnyOrigin](
                    unsafe_from_address=slots_addr
                )
                var old_val = sl[unsafe_offset=slot]
                sl[unsafe_offset=slot] = pos
                var result = _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
                if result < 0:
                    sl[unsafe_offset=slot] = old_val
                return result
            elif slot >= 0:
                # Nothing reads a slot before the walk has succeeded, and
                # every attempt starts with the slots all -1 (each caller
                # guarantees it, and a failed attempt leaves them so).
                comptime ONCE = static_bytes[
                    sbt_save_once_bytes(nfa_full, CYC)
                ]()
                var sl = Pointer[Int, MutAnyOrigin](
                    unsafe_from_address=slots_addr
                )
                comptime if ONCE.ptr()[unsafe_offset=state_idx] != 0:
                    # The slot's only SAVE, on no cycle: the slot is -1
                    # here, so the write needs no saved value to undo it —
                    # nothing stays live across the continuation.
                    sl[unsafe_offset=slot] = pos
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result < 0:
                        sl[unsafe_offset=slot] = -1
                    return result
                else:
                    # A group under a quantifier, or copied by a counted
                    # repetition: written on the way OUT of a successful
                    # walk, and only if no later SAVE of the slot (deeper
                    # in the walk, so already returned) wrote it — the
                    # last SAVE on the matching path wins, as with a write
                    # on the way in, and a failed iteration touches no
                    # memory.
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result >= 0:
                        if sl[unsafe_offset=slot] < 0:
                            sl[unsafe_offset=slot] = pos
                    return result
            else:
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )

        case .anchor:
            if _sbt_check_anchor[anchor_type=state.anchor_type](
                input, len(input), pos
            ):
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                ](
                    input,
                    pos,
                    slots_addr,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            return -1

        case .lookahead | .lookbehind:
            var matched = False
            # The assertion walks its own copy of the slots; it is handed
            # the copy's address, so the copy must stay in use past the
            # sub-walk (`_sbt_slots_alive` in the arm that never reads it).
            var sub_slots = _sbt_slots_load[num_slots](slots_addr)
            var sub_addr = Int(sub_slots.unsafe_ptr())
            comptime if kind == NFAStateKind.lookahead:
                var sub_result = _sbt_walk[
                    pattern=pattern,
                    state_idx=state.sub_start,
                    num_slots=num_slots,
                    anchored_end=False,
                    memo_on=memo_on,
                ](input, pos, sub_addr, budget, memo_addr, stack_floor, end_at)
                matched = sub_result >= 0
            else:
                comptime lb_len = state.lookbehind_len
                if pos >= lb_len:
                    var sub_result = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.sub_start,
                        num_slots=num_slots,
                        anchored_end=False,
                        memo_on=memo_on,
                    ](
                        input,
                        pos - lb_len,
                        sub_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    matched = sub_result >= 0 and sub_result == pos
            comptime if state.negated:
                _sbt_slots_alive[num_slots](sub_slots)
                if not matched:
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                return -1
            else:
                if matched:
                    # A successful positive assertion KEEPS its capture
                    # writes (Python/PCRE/Perl/Ruby/JS all agree); restore
                    # them if the continuation fails so outer backtracking
                    # cannot leak them into other attempts.
                    var saved_slots = _sbt_slots_load[num_slots](slots_addr)
                    _sbt_slots_store[num_slots](slots_addr, sub_slots)
                    var cont = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                    ](
                        input,
                        pos,
                        slots_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if cont < 0:
                        _sbt_slots_store[num_slots](slots_addr, saved_slots)
                    return cont
                return -1

        case .backref:
            comptime group = state.backref_group
            comptime slot_start = 2 * group - 2
            comptime slot_end = 2 * group - 1
            var sl = Pointer[Int, MutAnyOrigin](unsafe_from_address=slots_addr)
            var gs = sl[unsafe_offset=slot_start]
            var ge = sl[unsafe_offset=slot_end]
            if gs < 0 or ge < 0:
                return -1
            var ref_len = ge - gs
            comptime if state.icase_unicode:
                # Codepoint-wise: the matched length can differ from
                # the group's, so the end comes back from the compare.
                var bend = backref_icase_unicode(input, gs, ge, pos)
                if bend < 0:
                    return -1
                ref_len = bend - pos
            else:
                if pos + ref_len > len(input):
                    return -1
                comptime if state.icase:
                    for i in range(ref_len):
                        if ascii_to_lower(
                            input.unsafe_get(gs + i)
                        ) != ascii_to_lower(input.unsafe_get(pos + i)):
                            return -1
                else:
                    for i in range(ref_len):
                        if input.unsafe_get(gs + i) != input.unsafe_get(
                            pos + i
                        ):
                            return -1
            return _sbt_walk[
                pattern=pattern,
                state_idx=state.out1,
                num_slots=num_slots,
                anchored_end=anchored_end,
                memo_on=memo_on,
            ](
                input,
                pos + ref_len,
                slots_addr,
                budget,
                memo_addr,
                stack_floor,
                end_at,
            )
