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
time: each distinct bitmap becomes 256 bytes of static data
(`_sbt_bitmap_check`), so a membership test is one byte load and a
compare.

Long runs of a single-byte loop are scanned a vector at a time, and what
the walk learns about the exits of such a run is kept for the later
attempts of the same search (`SbtLoopMemo`).
"""

from std.memory import bitcast
from std.collections import Array
from std.bit import count_leading_zeros, pop_count
from std.ffi import external_call
from std.sys import simd_width_of, size_of
from std.sys.info import CompilationTarget
from std.sys.intrinsics import likely, llvm_intrinsic, unlikely

from .raw import (
    Raw,
    filled,
    max,
    min,
    ordinal,
    range,
    span_cut,
)
from .constants import (
    CHAR_NEWLINE,
    ascii_to_lower,
    is_crlf_line_end,
    is_crlf_line_start,
    is_word_byte,
)
from .utf8 import backref_icase_unicode, unicode_word_sides
from .nfa import (
    _build_static_nfa,
    _kind_of_code,
    sbt_fallback,
    split_cycle_flags,
    NFA,
    NFAStateKind,
)
from .charset import BITMAP_WIDTH
from .ast import AnchorKind, _anchor_of_code
from .choices import (
    CH_AT_END,
    CH_COMMIT,
    CH_EXCL_PINNED,
    CH_EXCL_SEARCH,
    CH_LOOP,
    CH_OWN_PINNED,
    CH_OWN_SEARCH,
    CH_PIN_LOOP,
    CH_SAVES,
    CH_TRIES,
    FREE_MAX_STATES,
    KEPT_BITS,
    SbtChoices,
    _meeting_points,
    sbt_choices,
    walk_is_free,
)
from .fallback import SbtFallback
from .optimize import (
    FirstByteSet,
    _any_byte_bitmap,
    _unknown_first_bytes,
    first_byte_bitmap_of,
    loop_body_bitmap,
)
from .simd_scan import (
    any_nonzero_lane,
    LANE_BIT_SHIFT,
    first_lane_index,
    lane_bits,
    last_lane_index,
    load_short,
    short_bits,
    SHORT_MIN,
    SHORT_PAIR,
)
from .static_bytes import filled_string, static_bytes
from .simd_kernels import (
    AccelKind,
    HAS_FAST_BYTE_SHUFFLE,
    class_masks,
    find_in_class,
    _class_contains,
    _class_hit,
    _NibbleTable,
    ByteBits,
)


def _sbt_byte_table(bitmap: SIMD[DType.uint8, BITMAP_WIDTH]) -> String:
    """Comptime: the bitmap as 256 bytes, 1 for a member — the form
    `static_bytes` turns into static data."""
    var out = String(unsafe_uninit_length=256)
    var p = out.unsafe_ptr_mut()
    for i in range(BITMAP_WIDTH):
        var bits = bitmap[i]
        for k in range(8):
            p[unsafe_offset=8 * i + k] = (bits >> UInt8(k)) & 1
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
    three-class capture match). One byte per byte VALUE (`_sbt_byte_table`):
    the test is a load and a compare, where the bitmap's own 32 bytes took
    a shift, a load, a mask and a bit test (`(\\d+)-(\\d+)-(\\d+)` 5.7 ->
    4.8 ns)."""
    if ch >= 256:
        # (A byte never is. With the test LLVM orders the walks' branches
        # better: a phone number of 17 bytes 7.1 ns, 7.7 without.)
        return negated
    comptime table = static_bytes[_sbt_byte_table(bitmap)]()
    var result = table.ptr()[unsafe_offset=Int(ch)] != 0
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
        case .bol_crlf:
            return is_crlf_line_start(input, input_len, pos)
        case .eol_crlf:
            return is_crlf_line_end(input, input_len, pos)
        case .word_start | .word_end:
            comptime start = anchor_type == AnchorKind.word_start
            var left = pos > 0 and is_word_byte(input.unsafe_get(pos - 1))
            var right = pos < input_len and is_word_byte(input.unsafe_get(pos))
            return left != start and right == start
        case .word_start_half:
            return pos == 0 or not is_word_byte(input.unsafe_get(pos - 1))
        case .word_end_half:
            return pos == input_len or not is_word_byte(input.unsafe_get(pos))
        case (
            .word_boundary_u
            | .not_word_boundary_u
            | .word_start_u
            | .word_end_u
            | .word_start_half_u
            | .word_end_half_u
        ):
            comptime table = anchor_type.word_table()
            return (table >> unicode_word_sides(input, input_len, pos)) & 1 != 0
        case .none:
            return False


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
    return nfa.states[s.out1].kind == NFAStateKind.match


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

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


@fieldwise_init
struct SbtLoopFilter(Copyable, Movable, TrivialRegisterPassable):
    """Comptime analysis of one simple loop: how far its giveback can be
    skipped, and the byte sets the walkers test against."""

    var mode: SbtGiveback
    var exit_bits: SIMD[DType.uint8, BITMAP_WIDTH]
    """Bytes that can start the loop's continuation (greedy giveback test)."""
    var stop_bits: SIMD[DType.uint8, BITMAP_WIDTH]
    """`exit_bits | ~body`: bytes at which a lazy loop must stop scanning —
    either the exit could start there or the body can no longer consume."""


def _sbt_loop_filter(
    exit: SIMD[DType.uint8, BITMAP_WIDTH],
    stops: SIMD[DType.uint8, BITMAP_WIDTH],
) -> SbtLoopFilter:
    """Comptime: a simple loop's giveback mode and byte sets, from the bytes
    its exit can go on at (`SbtInfo.admits`) and the bytes that end its body
    (`_sbt_body_stops`).

    Every position the loop hands back holds a byte the body consumed. If the
    continuation cannot even START on such a byte, trying it there is provably
    wasted work — and if that holds for the whole body class, the loop is
    possessive and only its last position can match.
    """
    if (~stops & ~exit).reduce_or() == 0:
        # Every byte the body eats can also start the exit (and an unknown
        # body reads as empty here): no position could ever be skipped, so
        # don't pay for the test.
        return SbtLoopFilter(
            SbtGiveback.all,
            SIMD[DType.uint8, BITMAP_WIDTH](0xFF),
            SIMD[DType.uint8, BITMAP_WIDTH](0xFF),
        )
    return SbtLoopFilter(
        SbtGiveback.possessive if (~stops & exit).reduce_or()
        == 0 else SbtGiveback.filter,
        exit,
        exit | stops,
    )


def sbt_loop_modes(nfa: NFA) -> List[SbtGiveback]:
    """Compile-time introspection: the giveback mode of every simple loop in
    `nfa`, in state order, in a walk with no end pin.

    Only tests read this — the walkers compute the same value inline, per
    instantiation. It exists so a regression that silently stops
    possessifying a loop fails a test instead of only a benchmark.
    """
    var ch = sbt_choices(nfa, split_cycle_flags(nfa))
    var modes = List[SbtGiveback]()
    for i in range(len(nfa.states)):
        ref s = nfa.states[i]
        if s.kind != NFAStateKind.split or s.out2 == -1:
            continue
        # Greedy loops carry the body in out1 and the exit in out2; lazy
        # loops the other way round.
        var body = s.out1 if s.greedy else s.out2
        var exit = s.out2 if s.greedy else s.out1
        if not _sbt_is_simple_body(nfa, i, body):
            continue
        modes.append(
            _sbt_loop_filter(ch.search[exit], ~loop_body_bitmap(nfa, body)).mode
        )
    return modes^


@fieldwise_init
struct SbtCounted(Copyable, Movable, TrivialRegisterPassable):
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

    A SAVE anywhere in the chain (`(a){3}`) is not a consuming state, so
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

    The gate lives in the CALLERS: `sbt_state_plan` (which the walker
    reads) and `sbt_counted_shapes`. This function is the REFERENCE: the
    plan computes the same answer over raw pointers with the
    required-copies walk memoized (`_sbt_counted_at`), test_nfa_runtime
    compares the two state by state, and only tests call this one. Asked
    once per instantiated state, as the walker used to, it cost 16.9 s of
    interpreter time on `a{400}` (every copy of a fixed chain walks the
    rest of it and is then refused) plus the NFA as an operand each time.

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
        return none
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
        return none
    assert cur >= 0 and cur < n, "a state that takes a byte leads on"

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
        return none

    if body < 0 or cur < 0 or cur >= n:
        return none
    if hi == lo:
        return none
    if not (lo >= 2 or (hi >= 0 and hi > lo + 1)):
        return none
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
        # Allocated unfilled and zeroed through pointers: a `fill=` costs
        # the comptime interpreter ~5 us per element and an append ~16.
        self.ne = List[SIMD[DType.uint8, 32]](unsafe_uninit_length=n)
        self.ep = List[Bool](unsafe_uninit_length=n)
        self.prunable = List[Bool](unsafe_uninit_length=n)
        var np = Raw(self.ne.unsafe_ptr())
        var ep = Raw(self.ep.unsafe_ptr())
        var pp = Raw(self.prunable.unsafe_ptr())
        for i in range(n):
            np[unsafe_offset=i] = SIMD[DType.uint8, 32](0)
            ep[unsafe_offset=i] = False
            pp[unsafe_offset=i] = False


# NFAs past this many states skip the last-byte analysis (no pruning).
comptime SBT_LAST_BYTES_MAX_STATES = 2048


def sbt_last_bytes(nfa: NFA) -> SbtLastBytes:
    """Comptime: `SbtLastBytes` for every state, the least fixpoint of a
    monotone backward transfer function. A pinned-end walk (`anchored_end`:
    match() and the capture lane's span confirm) knows the byte before its
    end, so a SPLIT arm whose paths can never consume that byte last is
    dead before it is walked: `(a|aa)+c|a+b` confirming a span ending in
    `b` skips the whole first alternative instead of exhausting it.

    A worklist over the in-edges, every array behind a raw pointer: a
    state is re-evaluated only when a state it reads has grown. The
    least fixpoint does not depend on the order, and the alternating
    whole-NFA sweeps this replaces needed ~1.5 sweeps per cloned copy of
    a counted group — 4.9 s of interpreter time for the 160 states of
    `(a?){40}c`."""
    var n = len(nfa.states)
    var lb = SbtLastBytes(n)
    if n > SBT_LAST_BYTES_MAX_STATES:
        return lb^
    comptime ALL = SIMD[DType.uint8, 32](0xFF)
    var sp = Raw(nfa.states.unsafe_ptr())
    var nep = Raw(lb.ne.unsafe_ptr())
    var epp = Raw(lb.ep.unsafe_ptr())
    # The edges by the state they lead to, as chains: 2 * s is the one from
    # `s` to its out1, the next number the one to its out2.
    var head_l = filled(n + 1, -1)
    var next_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var queue_l = List[Int](unsafe_uninit_length=n + 1)
    var inq_l = List[Bool](unsafe_uninit_length=n + 1)
    var head = Raw(head_l.unsafe_ptr())
    var next = Raw(next_l.unsafe_ptr())
    var queue = Raw(queue_l.unsafe_ptr())
    var inq = Raw(inq_l.unsafe_ptr())
    # Every state starts queued, highest index first (the builder mostly
    # emits a state before its successors, so most are final when read).
    # The queue is a ring of `n + 1` slots; `inq` keeps a state in it at
    # most once.
    for s in range(n):
        queue[unsafe_offset=s] = n - 1 - s
        inq[unsafe_offset=s] = True
        var o = sp[unsafe_offset=s].out1
        for e in range(2 * s, 2 * s + 2):
            if o >= 0:
                next[unsafe_offset=e] = head[unsafe_offset=o]
                head[unsafe_offset=o] = e
            o = sp[unsafe_offset=s].out2
    var at = 0
    var tail = n
    var count = n
    while count > 0:
        var s = queue[unsafe_offset=at]
        at = at + 1 if at < n else 0
        count -= 1
        inq[unsafe_offset=s] = False
        ref st = sp[unsafe_offset=s]
        var ne = SIMD[DType.uint8, 32](0)
        var ep = False
        var o = st.out1
        for _ in range(2):
            if o >= 0:
                ne |= nep[unsafe_offset=o]
                ep = ep or epp[unsafe_offset=o]
            o = st.out2
        match st.kind:
            case .match:
                ep = True
            case .split | .save | .anchor:
                pass
            case .char | .charset | .any:
                if ep:
                    ne |= loop_body_bitmap(nfa, s)
                ep = False
            case _:
                # Lookaround, backreference: unknown.
                ne = ALL
                ep = True
        var old = nep[unsafe_offset=s]
        # (Both only ever grow.)
        if ne.ne(old).reduce_or() or (ep and not epp[unsafe_offset=s]):
            nep[unsafe_offset=s] = ne | old
            epp[unsafe_offset=s] = ep
            var e = head[unsafe_offset=s]
            while e >= 0:
                var q = e >> 1
                e = next[unsafe_offset=e]
                if not inq[unsafe_offset=q]:
                    inq[unsafe_offset=q] = True
                    queue[unsafe_offset=tail] = q
                    tail = tail + 1 if tail < n else 0
                    count += 1
    var pp = Raw(lb.prunable.unsafe_ptr())
    for s in range(n):
        pp[unsafe_offset=s] = nep[unsafe_offset=s].ne(ALL).reduce_or()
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
    return _sbt_bitmap_check[ne](False, UInt32(input.unsafe_get(end - 1)))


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
def _sbt_lazy_next[
    origin: Origin,
    //,
    exit_bits: SIMD[DType.uint8, BITMAP_WIDTH],
    stop_bits: SIMD[DType.uint8, BITMAP_WIDTH],
](input: Span[Byte, origin], cur: Int, limit: Int) -> Int:
    """Where a lazy loop at `cur` tries its exit next: the first byte of
    `exit_bits`, or `limit`, or -1 where its body ends before (`stop_bits` are
    these bytes and the exit's). SBT_LAZY_NEAR bytes one at a time, which is all
    there is to a short run; the scan behind them is a call, so that its
    constants are not loaded, and registers not spilled for them, where the
    walk begins."""
    comptime km = class_masks(bitcast[DType.uint64, 4](stop_bits))
    comptime EXIT = _sbt_first_byte_test[exit_bits, _sbt_single_byte(exit_bits)]
    var near = limit
    comptime if HAS_FAST_BYTE_SHUFFLE:
        near = min(cur + SBT_LAZY_NEAR, limit)
    var p = cur
    while p < near:
        var b = input.unsafe_get(p)
        if likely(EXIT(b)):
            return p
        if _class_contains[kind=km[0], t0=km[1], t1=km[2]](b):
            return -1
        p += 1
    comptime if HAS_FAST_BYTE_SHUFFLE:
        if p < limit:
            p = _sbt_eat_run[kind=km[0], t0=km[1], t1=km[2]](input, p, limit)
            if p < limit and not EXIT(input.unsafe_get(p)):
                return -1
    # (`cur` may lie behind it.)
    return limit if p > limit else p


# Budget for backtracking work. Each _sbt_try_match call costs one unit.
# This bounds total work to O(BUDGET) even for pathological patterns like
# (a+)+, where a depth counter alone fails because simple loop optimization
# creates O(n) branches within a single depth level.
comptime SBT_BUDGET = 200_000


def sbt_backref_bounded(nfa: NFA, general_loop: Bool) -> Bool:
    """Comptime: is a walk that reads captures short without a budget? Without
    a loop around a choice the ways through a pattern are a small power of the
    input's length, unless it has many choices in a row (`(?:a|aa){30}`). A
    budget is a test at each SPLIT, a tenth of `\\b(\\w+)\\s+\\1\\b`."""
    if general_loop:
        return False
    var splits = 0
    for i in range(len(nfa.states)):
        if nfa.states.unsafe_ptr()[unsafe_offset=i].kind == .split:
            splits += 1
    return splits <= 8


# What the failed attempts of one walk may spend together, per byte of input
# behind them, on top of one SBT_BUDGET (see `_sbt_run`). A linear pattern
# spends a few steps per byte.
comptime SBT_WALK_STEPS = 32
# The same where the walk has no memo and concedes to the Pike VM, which
# costs a few hundred of the walk's steps per byte (more with a lookaround).
comptime SBT_WALK_STEPS_PIKE = 256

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
struct SbtStackBounds(Copyable, Movable, TrivialRegisterPassable):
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
        var lo: Int = 0
        var size: Int = 0
        if rc == 0:
            rc = external_call["pthread_attr_getstack", Int32](
                Pointer(to=attr), Pointer(to=lo), Pointer(to=size)
            )
            _ = external_call["pthread_attr_destroy", Int32](Pointer(to=attr))
        var known = rc == 0 and lo > 0 and size > 0
        return SbtStackBounds(lo, lo + size) if known else SbtStackBounds(0, 0)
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
            floor = max(floor, low + SBT_STACK_RESERVE)
        return floor
    else:
        return 0


@fieldwise_init
struct SbtDepthPlan(Copyable, Movable, TrivialRegisterPassable):
    """Where the walker has to watch the stack, decided at compile time."""

    var general_loop: Bool
    """The pattern has a loop whose body is not a single consuming state."""
    var pinned_guard: Bool
    """`needs_guard` of the walks pinned to an end, for which more loops are
    loops (`CH_PIN_LOOP`)."""
    var needs_guard: Bool
    """The specialized call graph has a cycle, so recursion depth grows
    with the INPUT rather than with the pattern. Everything about the
    guard — the floor, the compare — folds away when this is False. Only
    with `general_loop`, and not when every such loop is walked as one
    (`CH_LOOP`, choices.mojo)."""
    var splits_are_fvs: Bool
    """Deleting the general-SPLIT states breaks every cycle, so the
    check may live in that one branch. When False the walker checks on
    entry to EVERY state instead: correct, and measurably slower, which
    is why it is computed rather than assumed."""

    @staticmethod
    def unknown() -> Self:
        """The plan that claims nothing."""
        return Self(True, True, True, False)


def sbt_depth_plan(nfa: NFA, cyclic: List[Bool]) -> SbtDepthPlan:
    """Comptime: whether the backtracker can recurse without bound on
    `nfa`, and if so where the stack check has to go.

    The graph walked here is the **specialized call graph** — the edges
    `_sbt_try_match[v]` can actually recurse along, not the NFA's — so
    the answer is exact rather than an over-approximation:

    - a simple greedy loop consumes its body ITERATIVELY and only ever
      calls its exit (`out2`); a simple lazy loop likewise (`out1`).
      That is why `a+`, `[a-z]*` and `.*?` are cycles in the NFA and not
      in this graph, and why they pay nothing;
    - MATCH and CUT call nothing; lookaround calls its sub-NFA then its
      continuation, ATOMIC its body then what is behind its CUT;
      everything else calls `out1`.

    The counted-repeat rewrite (`_sbt_counted_shape`) is deliberately
    NOT modelled: it replaces a chain of states with a direct edge to
    that chain's exit, so ignoring it can only leave edges in, never
    take reachability out — the conservative direction — and it is
    gated on this very analysis reporting no cycle.

    `general_loop` is the older predicate (a cyclic SPLIT that is no
    single-byte loop) OR'd with the call-graph answer; the memo lane and the
    lane selection key off it. `needs_guard` is the same unless some of
    those loops are walked as loops (`CH_LOOP`): then the call graph alone
    says whether anything still recurses.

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

    Every array is reached through a raw pointer and the DFS stack is a
    buffer with its own top (see `split_cycle_flags` for what the
    interpreter charges). A state enters it once per pass, so `n` slots
    hold it.

    `cyclic` is `split_cycle_flags(nfa)`, THREADED IN rather than
    recomputed: calls made inside a comptime body are never memoized
    (only decl-level `comptime x = f(args)` applies are), so computing
    the flags here re-ran a full Tarjan pass for every distinct caller
    of the plan. The single-pattern engine passes `Regex._cyclic` and
    reads the plan once as `Regex._sbt_plan`; the walkers (`_sbt_run*`,
    `_sbt_try_match`, `confirm_span`) obtain both through decl-level
    applies on the memoized NFA, which hit the same cache entries.
    """
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var cyc = Raw(cyclic.unsafe_ptr())
    # The (at most two) states `_sbt_try_match[i]` can call, at 2i and 2i + 1.
    var calls_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var calls = Raw(calls_l.unsafe_ptr())
    var gs_l = List[Bool](length=n + 1, fill=False)
    var gsplit = Raw(gs_l.unsafe_ptr())
    # The older predicate: a cyclic SPLIT the walker runs recursively.
    var old = False
    for i in range(n):
        ref s = sp[unsafe_offset=i]
        var a = s.out1
        var b = s.out2
        match s.kind:
            case .split:
                # Greedy loops carry the body in out1, lazy ones in out2.
                var body = a if s.greedy else b
                if (
                    body >= 0
                    and sp[unsafe_offset=body].out1 == i
                    and sp[unsafe_offset=body].kind.is_consuming()
                ):
                    # Iterative: the body is never called, only the exit.
                    a = b if s.greedy else a
                    b = -1
                elif cyc[unsafe_offset=i] and not s.negated:
                    # (A join is never entered, so it holds no stack check:
                    # an edge of the state in front of it, not a cut point;
                    # nor does a SPLIT on no cycle.)
                    gsplit[unsafe_offset=i] = True
                    old = old or b >= 0
            case .lookahead | .lookbehind:
                b = s.sub_start
            case .atomic:
                # The body, then what is behind the CUT (or its join).
                b = sp[unsafe_offset=s.sub_start].out1
            case .match | .cut:
                a = -1
            case _:
                pass
        calls[unsafe_offset=2 * i] = a
        calls[unsafe_offset=2 * i + 1] = b

    # The loops walked as loops: a walk of the body returns at the loop's
    # SPLIT, and the loop calls the exit from there.
    # The body is covered as every state is, by the walk that begins there.
    var iterates = False
    var pins = List[Int]()
    if old:
        var ch = sbt_choices(nfa, cyclic)
        var fl = Raw(ch.flags.unsafe_ptr())
        for i in range(n):
            if fl[unsafe_offset=i] & CH_LOOP > 0:
                ref s = sp[unsafe_offset=i]
                calls[unsafe_offset=2 * i] = s.out2 if s.greedy else s.out1
                calls[unsafe_offset=2 * i + 1] = -1
                iterates = True
            elif fl[unsafe_offset=i] & CH_PIN_LOOP != 0 and ch.plain:
                # (A lookaround's body is walked without the pin.)
                pins.append(i)

    # Is there a cycle in the call graph? What is left of it when the states
    # that nothing calls are taken away, again and again. Not only what
    # `nfa.start` reaches: a caller may start in the middle, or in a
    # lookaround. Pass 1 deletes the general-SPLIT states first; a third one
    # is for the walks with an end pin, where they have loops of their own.
    var found0 = False
    var found1 = False
    var pinned = True
    var stk_l = List[Int](unsafe_uninit_length=n + 1)
    var stk = Raw(stk_l.unsafe_ptr())
    for p in range(3):
        var cut = p == 1
        if cut and not old and not found0:
            break
        if p == 2:
            if len(pins) == 0:
                break
            for i in pins:
                ref s = sp[unsafe_offset=i]
                calls[unsafe_offset=2 * i] = s.out2 if s.greedy else s.out1
                calls[unsafe_offset=2 * i + 1] = -1
        var into_l = filled(n + 1, 0)
        var into = Raw(into_l.unsafe_ptr())
        # A state that is out, from the first: no edge brings it to 0.
        var left = n
        for i in range(n):
            if cut and gsplit[unsafe_offset=i]:
                into[unsafe_offset=i] = 4 * n
                left -= 1
                continue
            for k in range(2 * i, 2 * i + 2):
                var c = calls[unsafe_offset=k]
                if c >= 0:
                    into[unsafe_offset=c] += 1
        var top = 0
        for i in range(n):
            if into[unsafe_offset=i] < 1:
                stk[unsafe_offset=top] = i
                top += 1
        while top > 0:
            top -= 1
            left -= 1
            var i = stk[unsafe_offset=top]
            for k in range(2 * i, 2 * i + 2):
                var c = calls[unsafe_offset=k]
                if c >= 0:
                    into[unsafe_offset=c] -= 1
                    if into[unsafe_offset=c] < 1:
                        stk[unsafe_offset=top] = c
                        top += 1
        if p == 0:
            found0 = left > 0
        elif cut:
            found1 = left > 0
        else:
            pinned = left > 0

    if not found0 and (iterates or not old):
        return SbtDepthPlan(old, False, False, True)
    return SbtDepthPlan(True, pinned, True, not found1)


def sbt_depth_plan_of(nfa: NFA) -> SbtDepthPlan:
    """Convenience form that runs its own cycle pass. For tests and
    one-off callers only — production code threads the flags (see
    `sbt_depth_plan`) so the Tarjan pass runs once per pattern."""
    return sbt_depth_plan(nfa, split_cycle_flags(nfa))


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
    be read back by a walk whose MATCH accepts anywhere. An atomic body
    ends at its CUT, never at MATCH, so "no way to the CUT from here" is as
    good a fact as any other.
    """
    var sp = Raw(nfa.states.unsafe_ptr())
    for i in range(len(nfa.states)):
        var k = sp[unsafe_offset=i].kind
        if not (
            k.is_consuming()
            or k == NFAStateKind.split
            or k == NFAStateKind.save
            or k == NFAStateKind.anchor
            or k == NFAStateKind.atomic
            or k == NFAStateKind.cut
            or k == NFAStateKind.`match`
        ):
            # A BACKREF, a lookaround, or a kind that nobody has thought about.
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
    one hands its writes back). Also when a group is captured inside an
    atomic body: the body's walk is over before the continuation starts,
    so "on the way out, unless a later SAVE wrote it" has lost its order.
    Without any of them, `_sbt_walk` writes slots on the unwind of a
    successful walk instead."""
    var sp = Raw(nfa.states.unsafe_ptr())
    for i in range(len(nfa.states)):
        match sp[unsafe_offset=i].kind:
            case .backref | .lookahead | .lookbehind:
                return True
            case .atomic:
                if sbt_atomic_saves(nfa, i):
                    return True
            case _:
                pass
    return False


def _sbt_flood(nfa: NFA, from_: Int, mut seen: List[Bool]):
    """Comptime: marks the state `from_` and those behind it, the bodies of
    assertions included. It does not go past a state that is marked."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var mark = Raw(seen.unsafe_ptr())
    var stack = List[Int](unsafe_uninit_length=3 * len(nfa.states) + 4)
    var stk = Raw(stack.unsafe_ptr())
    stk[unsafe_offset=0] = from_
    var top = 1
    while top > 0:
        top -= 1
        var s = stk[unsafe_offset=top]
        if s < 0 or mark[unsafe_offset=s]:
            continue
        mark[unsafe_offset=s] = True
        ref st = sp[unsafe_offset=s]
        stk[unsafe_offset=top] = st.out1
        stk[unsafe_offset=top + 1] = st.out2
        stk[unsafe_offset=top + 2] = st.sub_start
        top += 3


def sbt_atomic_saves(nfa: NFA, idx: Int) -> Bool:
    """Comptime: does the body of the ATOMIC state `idx` write a slot (a
    kept lookaround inside it included)?"""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var seen = List[Bool](length=n, fill=False)
    # The body ends at the CUT.
    Raw(seen.unsafe_ptr())[unsafe_offset=sp[unsafe_offset=idx].sub_start] = True
    _sbt_flood(nfa, sp[unsafe_offset=idx].out1, seen)
    for s in range(n):
        if (
            Raw(seen.unsafe_ptr())[unsafe_offset=s]
            and sp[unsafe_offset=s].save_slot >= 0
        ):
            return True
    return False


def sbt_saves_once(nfa: NFA, cyclic: List[Bool]) -> List[Bool]:
    """Comptime, per state: is it a SAVE whose slot it alone writes and which
    lies on no cycle (`cyclic`, `split_cycle_flags`)? It then runs at most
    once on any path, and on a successful one it is the slot's only write. Not
    in a group under a quantifier (cyclic), or copied by a counted repetition
    (several SAVE states per slot)."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var nw = 2 * nfa.group_count + 2
    var writer_l = filled(nw, -1)
    var writer = Raw(writer_l.unsafe_ptr())
    var out = List[Bool](length=n, fill=False)
    var once = Raw(out.unsafe_ptr())
    for i in range(n):
        var slot = sp[unsafe_offset=i].save_slot
        if 0 <= slot < nw:
            var first = writer[unsafe_offset=slot]
            if first < 0:
                writer[unsafe_offset=slot] = i
                once[unsafe_offset=i] = not Raw(cyclic.unsafe_ptr())[
                    unsafe_offset=i
                ]
            else:
                once[unsafe_offset=first] = False
    return out^


@always_inline
def _sbt_at(addr: Int) -> Pointer[Int, MutAnyOrigin]:
    """The words at `addr`, which is never 0: the slots of the caller, a row
    of its memo. `Pointer(unsafe_from_address=)` compares the address with 0
    and aborts, at every SAVE of a walk."""
    var a = addr
    return Pointer(to=a).unsafe_bitcast[Pointer[Int, MutAnyOrigin]]()[]


comptime _Slots = Pointer[Int, MutAnyOrigin]
"""Where a walk keeps its captures."""


@always_inline
def _slots_of[n: Int](mut slots: Array[Int, n]) -> _Slots:
    """A pointer and not a number: an address that has been one keeps LLVM from
    holding the captures in registers. The array has to stay in use."""
    return slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _sbt_slots_load[n: Int, kept: Int = -1](slots: _Slots) -> Array[Int, n]:
    """The `n` capture slots at `slots`, as a value: those in `kept`
    (`SbtChoices.kept`), which are the only ones `_sbt_slots_store` is to
    write."""
    var a = Array[Int, n](uninitialized=True)
    comptime if n > 0:
        var sl = slots
        comptime for k in range(n):
            comptime if (kept >> min(k, KEPT_BITS)) & 1 != 0:
                a[k] = sl[unsafe_offset=k]
    return a^


@always_inline
def _sbt_slots_store[n: Int, kept: Int = -1](slots: _Slots, a: Array[Int, n]):
    """Write `a` over the `n` capture slots at `slots`."""
    comptime if n > 0:
        var sl = slots
        comptime for k in range(n):
            comptime if (kept >> min(k, KEPT_BITS)) & 1 != 0:
                sl[unsafe_offset=k] = a[k]


@always_inline
def _sbt_slots_alive[n: Int](a: Array[Int, n]):
    """A use of `a` and nothing else: a local whose ADDRESS was handed to
    a walk must still be in use after that walk returns, or its stack
    slot's lifetime ends at the address-of and the walk writes into a
    slot the optimizer is free to reuse."""
    pass


# ---------------------------------------------------------------------------
# Long runs of a simple loop: the vector scan, and what the walk remembers
# about the run.
# ---------------------------------------------------------------------------

# Bytes a loop eats (and gives back) one at a time before a vector scan
# takes over. Most runs end inside it and pay one compare for the split.
comptime SBT_LOOP_NEAR = 16
# The same for a lazy loop, which stops at its first exit: `<(.+?)>`.
comptime SBT_LAZY_NEAR = 4
# Two bytes of a loop's exit are looked for at once where at most so many can
# be the second (`_sbt_second`).
comptime SBT_SECOND_MAX = 16
# A loop with at most this many bytes to give back hands them back one at a
# time to the end.
comptime SBT_LOOP_SCAN = 32

# A class of at most this many bytes is a small one (see `LONG` in
# `_sbt_greedy_loop`).
comptime SBT_LOOP_SMALL = 10

# Loops of one pattern that get a row of `SbtLoopMemo`.
comptime SBT_LOOP_ROWS = 8
# A loop whose way on reads a group has a pair of rows for each of so many
# texts of the group, and is the pattern's only loop with any.
comptime SBT_TEXT_WAYS = 8


struct SbtLoopMemo[rows: Int = SBT_LOOP_ROWS](Movable):
    """What the attempts on one input have found out about the exits of the
    pattern's single-byte loops, one row per loop (`SbtInfo.loop_row`).

    A row (`end`, `low`, `top`) says: the loop's body takes every byte from
    `low` up to `end`; no exit of the loop above `top` and at or above
    `low` leads to a match, and the one at `top` does (or, for a
    possessive loop, is the only one that can). `top` is -1 when none
    does. A row of a lazy loop is about the exits from `low` to `end` in
    the other direction: the first one that leads to a match is `top`,
    which is then `end` too.

    That is a fact about positions, whoever asks: the way on from an exit
    reads no capture (`_sbt_loop_remembers`), and all walks that share a
    memo share the input, the end pin and `anchored_end` (inside a
    lookaround or an atomic body neither counts). So a loop entered again
    inside a run it has been through, by the next attempt of a search or by
    another iteration of the pattern around it, starts from the answer
    instead of from the bytes: `(?=.*x)a` over `a`s without an `x`, and
    `(\\w+)=([^;]*);|(\\d)!` over `a=1!a=1!`, are linear that way.

    Only runs longer than SBT_LOOP_NEAR are recorded, or looked up by a
    greedy loop, so the others pay nothing for it.

    Where the way on reads one group that was captured before the loop, the
    fact holds for its text: `<(\\w+)>.*?</\\1>` finds no `</br>` behind any
    `<br>`. Such a loop has a pair of rows for each of a few texts
    (`_sbt_text_row`), if it takes most bytes. The walk reaches the
    rows through an address (its `memo_addr`, when `memo_on` is off): 0
    means no memo."""

    var cells: Array[Int, 3 * Self.rows + 1]
    """The steps the failed attempts of this walk have spent (`_sbt_run`),
    and behind them the rows (`_sbt_row_addr`). `rows` is what the pattern
    has: the memo lives in the frame of every search, and `iter()` hands it
    on by value."""

    @always_inline
    def __init__(out self, used: Bool = True):
        """An empty memo; with `used` False (a constant at every caller)
        one that no walk will look at, which costs nothing to set up."""
        # `end` = -1 is an empty row; `low` and `top` are read behind it.
        self.cells = Array[Int, 3 * Self.rows + 1](uninitialized=True)
        if used:
            comptime if Self.rows > SBT_LOOP_ROWS:
                self.cells = Array[Int, 3 * Self.rows + 1](fill=-1)
            else:
                comptime for i in range(Self.rows):
                    self.cells[3 * i + 1] = -1
            self.cells[0] = 0

    @always_inline
    def addr(mut self) -> Int:
        """The address the walk takes. The memo must stay in use until the
        walk has returned (`alive`)."""
        return Int(self.cells.unsafe_ptr())

    @always_inline
    def alive(self):
        """A use of the memo and nothing else (see `_sbt_slots_alive`)."""
        pass


@always_inline
def _sbt_body_stops(info: SbtInfo) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """Comptime: the bytes at which a loop over this consuming state ends,
    the complement of `loop_body_bitmap`."""
    var eats = SIMD[DType.uint8, BITMAP_WIDTH](0)
    match info.kind:
        case .any:
            eats = _any_byte_bitmap()
        case .char:
            var ch = Int(info.char_value)
            if ch < 256:
                eats[ch >> 3] = UInt8(1) << UInt8(ch & 7)
        case _:
            eats = ~info.cs_bitmap if info.cs_negated else info.cs_bitmap
    return ~eats


def _sbt_body_count(info: SbtInfo) -> Int:
    """Comptime: how many byte values the consuming state takes."""
    return 256 - Int(
        pop_count(_sbt_body_stops(info)).cast[DType.int32]().reduce_add()
    )


@no_inline
def _sbt_eat_run[
    origin: Origin, //, kind: AccelKind, t0: _NibbleTable, t1: _NibbleTable
](input: Span[Byte, origin], start: Int, limit: Int) -> Int:
    """The end of a loop's run below `limit`, from `start` inside it: the
    class holds the bytes that end it. `find_in_class` cut down to one
    loop, and never inlined: it is called on an `unlikely` path, and inside
    a walk its vector constants are loaded, and registers spilled for them,
    where the walk begins, which every short run then pays for."""
    comptime W = simd_width_of[DType.uint8]()
    var ptr = input.unsafe_ptr()
    var p = start
    while p + W <= limit:
        var v = ptr.unsafe_offset(p).unsafe_load[width=W]()
        var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v))
        if bits != 0:
            return p + first_lane_index(bits)
        p += W
    comptime if SHORT_PAIR:
        var n = limit - p
        if n >= SHORT_MIN:
            var c = load_short(ptr.unsafe_offset(p), n)
            var hits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](c[0]))
            var bits = short_bits(hits, n, c[1])
            return p + first_lane_index(bits) if bits != 0 else limit
    if not SHORT_PAIR and p < limit and len(input) >= W:
        # The last bytes: one more vector, that ends at `limit` where the
        # input has room for it, without the lanes in front of `p`. No lane
        # set counts as 64 bits, which is past `limit` too.
        var base = max(limit - W, 0)
        var v = ptr.unsafe_offset(base).unsafe_load[width=W]()
        var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v)) >> UInt64(
            (p - base) << LANE_BIT_SHIFT
        )
        return min(p + first_lane_index(bits), limit)
    while p < limit and not _class_contains[kind=kind, t0=t0, t1=t1](
        input.unsafe_get(p)
    ):
        p += 1
    return p


@always_inline
def _sbt_row_addr(memo_addr: Int, row: Int) -> Int:
    """The address of row `row` of the `SbtLoopMemo` at `memo_addr`."""
    return memo_addr + (3 * row + 1) * size_of[Int]()


@no_inline
def _sbt_text_row[
    origin: Origin, //, group: Int
](memo_addr: Int, sl: _Slots, input: Span[Byte, origin]) -> Int:
    """The address of the row for the text that `group` has now: 0 for none.
    Where no pair of rows is free or about that text, one is emptied."""
    var at = sl[unsafe_offset=2 * group - 2]
    var n = sl[unsafe_offset=2 * group - 1] - at
    if at < 0 or n <= 0:
        return 0
    # They are taken one after another, and are never free again.
    var way = 0
    while way < SBT_TEXT_WAYS:
        var row = _sbt_at(_sbt_row_addr(memo_addr, 2 * way))
        # (Its second half is the text it is about.)
        var was = row[unsafe_offset=3]
        if was < 0:
            break
        if row[unsafe_offset=4] - was == n:
            var i = 0
            while i < n and (
                input.unsafe_get(was + i) == input.unsafe_get(at + i)
            ):
                i += 1
            if i == n:
                return _sbt_row_addr(memo_addr, 2 * way)
        way += 1
    if way == SBT_TEXT_WAYS:
        way = (n + Int(input.unsafe_get(at))) % SBT_TEXT_WAYS
    var row_addr = _sbt_row_addr(memo_addr, 2 * way)
    var row = _sbt_at(row_addr)
    row[unsafe_offset=0] = -1
    row[unsafe_offset=3] = at
    row[unsafe_offset=4] = at + n
    return row_addr


@always_inline
def _sbt_row_set(row_addr: Int, end: Int, low: Int, top: Int):
    """Writes a row of `SbtLoopMemo`."""
    var row = _sbt_at(row_addr)
    row[unsafe_offset=0] = end
    row[unsafe_offset=1] = low
    row[unsafe_offset=2] = top


@always_inline
def _sbt_lazy_known(row_addr: Int, pos: Int) -> Int:
    """What a lazy loop entered at `pos` finds in its row: the first exit
    that leads to a match, -1 when none does, -2 when it is not known."""
    var row = _sbt_at(row_addr)
    if pos > row[unsafe_offset=0] or pos < row[unsafe_offset=1]:
        return -2
    return row[unsafe_offset=2]


@no_inline
def _sbt_exit_before[
    origin: Origin,
    //,
    kind: AccelKind,
    t0: _NibbleTable,
    t1: _NibbleTable,
    then: ByteBits = ~ByteBits(0),
](input: Span[Byte, origin], pos: Int, low: Int) -> Int:
    """The last position in `[low, pos]` whose byte is in the class (a
    byte that can start a loop's exit) and whose next byte is in `then`, or
    `low - 1`. `rfind_in_class` in one loop, out of line for the reason
    `_sbt_eat_run` is. The byte behind a vector's last one is one of the
    vector before; for `pos` it may not be looked at, nor for any position
    where the input is shorter than a vector."""
    comptime W = simd_width_of[DType.uint8]()
    comptime TWO = Bool((~then).ne(0).reduce_or())
    comptime m2 = class_masks(then) if TWO else (kind, t0, t1)
    comptime LANE = UInt64(1 << LANE_BIT_SHIFT)
    comptime TOP = UInt64(W << LANE_BIT_SHIFT) - LANE
    # The lane of the byte behind the vector.
    var behind = ((UInt64(1) << LANE) - 1) << TOP

    @always_inline
    def hits(v: SIMD[DType.uint8, W]) {mut behind} -> UInt64:
        var bits = lane_bits(_class_hit[kind=kind, t0=t0, t1=t1](v))
        comptime if TWO:
            var next = lane_bits(_class_hit[kind=m2[0], t0=m2[1], t1=m2[2]](v))
            bits &= (next >> LANE) | behind
            behind = next << TOP
        return bits

    var ptr = input.unsafe_ptr()
    var p = pos
    while p - W + 1 >= low:
        var bits = hits(ptr.unsafe_offset(p - W + 1).unsafe_load[width=W]())
        if bits != 0:
            return p - W + 1 + last_lane_index(bits)
        p -= W
    if p < low:
        return low - 1
    if len(input) >= W:
        # The last bytes: one more vector, that ends at `p` where the input
        # has room for it, with the lane of `p` shifted to the top. No lane
        # set counts as 64 bits, which is in front of `low` too.
        var base = max(p + 1 - W, 0)
        var bits = hits(
            ptr.unsafe_offset(base).unsafe_load[width=W]()
        ) << UInt64(64 - ((p + 1 - base) << LANE_BIT_SHIFT))
        var back = Int(count_leading_zeros(bits)) >> LANE_BIT_SHIFT
        return max(p - back, low - 1)
    while p >= low and not _class_contains[kind=kind, t0=t0, t1=t1](
        input.unsafe_get(p)
    ):
        p -= 1
    return p


# ---------------------------------------------------------------------------
# The per-state plan: everything `_sbt_walk` reads about a state at compile
# time, computed once per pattern and handed out one small record at a time.
#
# Why it exists. A decl-level `comptime x = f(big, i)` that is actually
# interpreted (not a cache hit) pays for its OPERANDS: the interpreter is
# handed a copy of each one, and that costs ~25 us per NFA state (0.07-0.2 us
# per byte of a literal) OUTSIDE the interpreter's own clock — it shows up as
# `ElaborateGenerators` time, not as interpreter seconds. The walker used to
# make 2-9 such reads per instantiated state (`nfa.states[i]`,
# `_sbt_counted_shape(nfa, i)`, `_sbt_arm_filter(nfa, out1, ..)`, the last-byte
# table, ...), each taking the whole NFA: 24 s of a 53 s build for the ~460
# states of `(?u)(\p{Lu})(\p{Ll}+)`, 10 of 70 s for `a{400}` — quadratic in
# the NFA. (A copy of the NFA rebuilt from a literal takes the heap of the
# PRODUCING evaluation off that bill, see `literal_alt_unpack`, but not the
# operand itself.)
#
# So: one evaluation per pattern (`sbt_state_plan`) runs every per-state
# analysis over raw pointers and packs the answers into `_SP_STRIDE` bytes per
# state. `_SbtSeg` then cuts that string into a radix-4 tree of literals, each
# sliced from its parent, so the read that reaches a state's record
# (`_SbtSt[pattern, i].info`) only ever takes a small operand: one decode of
# 244 bytes plus ~1.3 slices per state, whatever the NFA's size. Struct
# comptime members are evaluated once per instantiation of the struct, so every
# walker variant of a state (`anchored_end`, `memo_on`) shares them.
# ---------------------------------------------------------------------------

# Record layout: `_SP_CELLS` `Int32` cells, then `_SP_SETS` 32-byte sets.
comptime _SP_CELLS = 29
comptime _SP_SETS = 4
comptime _SP_STRIDE = 4 * _SP_CELLS + 32 * _SP_SETS
# log2 of the segment tree's fan-out.
comptime _SP_RADIX_SHIFT = 2

comptime _SPC_VALID = 0
comptime _SPC_KIND = 1
comptime _SPC_CHAR = 2
comptime _SPC_OUT1 = 3
comptime _SPC_OUT2 = 4
comptime _SPC_FLAGS = 5
comptime _SPC_SAVE_SLOT = 6
comptime _SPC_ANCHOR = 7
comptime _SPC_SUB_START = 8
comptime _SPC_LB_LEN = 9
comptime _SPC_BACKREF = 10
comptime _SPC_CNT_LO = 11
comptime _SPC_CNT_HI = 12
comptime _SPC_CNT_BODY = 13
comptime _SPC_CNT_EXIT = 14
comptime _SPC_CHOICE = 15
comptime _SPC_JOIN = 16
comptime _SPC_RUN_LEN = 17
comptime _SPC_RUN_EXIT = 18
comptime _SPC_RUN_KIND = 19
comptime _SPC_RUN_OFF = 20
comptime _SPC_LB_MAX = 21
comptime _SPC_LOOP_ROW = 22
# How many rows of the loop memo the pattern has, + (_SP_AGAIN_UNIT times
# those that a single attempt can use again).
comptime _SPC_LOOP_ROWS = 23
comptime _SP_AGAIN_UNIT = 256
comptime _SPC_ENTERS = 24
comptime _SPC_INNER = 25
comptime _SPC_KEPT = 26
comptime _SPC_ROOM = 27
comptime _SPC_DUE = 28

# A straight run of at least this many consuming states is matched by one
# loop instead of one instantiation per state (see the run branch of
# `_sbt_walk`): `SBT_RUN_MIN` when the run is compared as bytes (all CHAR
# states), `SBT_RUN_MIN_SETS` when each byte is tested against a class.
# Measured against the unrolled chain over four code layouts: the byte
# compare is faster from 16 states on (a 21-byte literal 69-77 -> 63 ns
# per search, a 41-byte one 9.4 -> 4.3-6.2 ns per match), while the class
# loop goes both ways: 0.7-0.9x the chain on a hex run of 40-128 that
# matches, 1.05-1.19x on `\w{48}`, 1.1-1.3x on a run that fails at its
# last byte. So a class run takes the loop only once it is long enough
# for the chain's compile time to matter (~40 ms per state, and more than
# linear).
comptime SBT_RUN_MIN = 16
comptime SBT_RUN_MIN_SETS = 32
# `SbtInfo.run_kind`, how the run's bytes are tested. UNIFORM: every state
# of the run has this state's byte set, no table. LITERAL: every state is a
# CHAR, one byte per state in the run table. SETS: anything else, one
# 32-byte set per state in the run table.
comptime SBT_RUN_UNIFORM = 1
comptime SBT_RUN_LITERAL = 2
comptime SBT_RUN_SETS = 3
# A run of SBT_RUN_MIN or more states of which some are classes, but not
# many different ones, tested a vector at a time (`_sbt_lanes_differ`): the
# run table of SETS.
comptime SBT_RUN_LANES = 4
comptime SBT_LANES_MAX_SETS = 3

comptime _SPF_GREEDY = 1 << 0
comptime _SPF_NEGATED = 1 << 1
comptime _SPF_ICASE = 1 << 2
comptime _SPF_ICASE_UNICODE = 1 << 3
comptime _SPF_CS_NEGATED = 1 << 4
comptime _SPF_EOL_THEN_MATCH = 1 << 5
comptime _SPF_SAVE_ONCE = 1 << 6
comptime _SPF_CNT_KNOWN = 1 << 7
comptime _SPF_CNT_OK = 1 << 8
comptime _SPF_CNT_GREEDY = 1 << 9
comptime _SPF_SIMPLE_LOOP = 1 << 10
comptime _SPF_SIMPLE_LAZY = 1 << 11
comptime _SPF_LB_PRUNABLE = 1 << 14
comptime _SPF_LB_EP = 1 << 15
comptime _SPF_BODY_SAVES = 1 << 16
comptime _SPF_LOOP_AGAIN = 1 << 17
comptime _SPF_LOOP_ROUND = 1 << 18
comptime _SPF_SAVE_IN = 1 << 19
comptime _SPF_COMMITS = 1 << 20
comptime _SPF_CYCLIC = 1 << 21
comptime _SPF_ONE_WAY = 1 << 22
comptime _SPF_ONE_LOOP = 1 << 23
comptime _SPF_SINGLE = 1 << 24
comptime _SPF_FREE_SEARCH = 1 << 25
comptime _SPF_FREE_PINNED = 1 << 26
comptime _SPF_FRESH = 1 << 27
comptime _SPF_LATE = 1 << 28

# Byte offsets of the sets within a record.
comptime _SPS_CHARSET = 4 * _SP_CELLS
comptime _SPS_SEARCH = _SPS_CHARSET + 32
comptime _SPS_PINNED = _SPS_CHARSET + 64
comptime _SPS_LB_NE = _SPS_CHARSET + 96


@fieldwise_init
struct SbtInfo(Copyable, Movable, TrivialRegisterPassable):
    """One state's record of the per-state plan, decoded: the NFA state's
    own fields under their `NFAState` names, plus what each analysis says
    about it. `valid` is False for the all-zero record an out-of-range
    index reads (an absent `out2`)."""

    var valid: Bool
    var kind: NFAStateKind
    var char_value: UInt32
    var out1: Int
    var out2: Int
    var greedy: Bool
    var save_slot: Int
    var anchor_type: AnchorKind
    var sub_start: Int
    var negated: Bool
    var lookbehind_len: Int
    var lookbehind_max: Int
    var backref_group: Int
    var icase: Bool
    var icase_unicode: Bool
    var cs_bitmap: SIMD[DType.uint8, BITMAP_WIDTH]
    """A CHARSET state's bitmap (all zero for the other kinds)."""
    var cs_negated: Bool
    var eol_then_match: Bool
    """`_exit_is_eol_then_match` of this state."""
    var save_once: Bool
    """`sbt_saves_once` of this state."""
    var cnt_known: Bool
    """`counted` holds `_sbt_counted_shape` of this state (with `ok`
    already False under a depth guard). False for a state the plan's
    reachability walk did not visit: the walker then asks directly."""
    var counted: SbtCounted
    var simple_loop: Bool
    """A greedy SPLIT whose `out1` is a simple loop body."""
    var simple_lazy: Bool
    """A lazy SPLIT whose `out2` is a simple loop body."""
    var search: SIMD[DType.uint8, BITMAP_WIDTH]
    var pinned: SIMD[DType.uint8, BITMAP_WIDTH]
    """`SbtChoices.search` / `.pinned` of this state (`admits`)."""
    var choice: Int
    """Its `CH_*` flags."""
    var join: Int
    """`SbtChoices.join`: where a general SPLIT's arms meet, if the walk
    takes them only that far."""
    var tries: Int
    """The same with CH_TRIES, or -1."""
    var enters: Int
    var inner: Int
    """`SbtChoices.enters` / `.inner`."""
    var lb_prunable: Bool
    var lb_ep: Bool
    var lb_ne: SIMD[DType.uint8, 32]
    """`sbt_last_bytes` of this state."""
    var save_in: Bool
    """SAVEs write their slot on the way in, and put it back when the walk
    fails, instead of on the way out: a slot is read, or a later write has
    to win, before the whole walk has succeeded. The same in every
    record."""
    var commits: Bool
    """Some SAVE writes its slot for good (CH_COMMIT, `fresh`), so a failed
    attempt leaves the slots written: the same in every record."""
    var one_way: Bool
    """`SbtChoices.one_way`: the same in every record."""
    var one_loop: Bool
    """`SbtChoices.one_loop`, likewise."""
    var single: Bool
    """`SbtChoices.single`, likewise."""
    var kept: Int
    """`SbtChoices.kept`."""
    var free_search: Bool
    var free_pinned: Bool
    """No walk of the pattern needs a budget (`walk_is_free`; and it needs no
    stack guard): the same in every record. See `free`."""
    var fresh: Bool
    """A SAVE that every match comes to once, and that alone writes its slot.
    What a way that failed has written there is overwritten by the one that
    succeeds, so nobody has to put it back."""
    var room: Int
    """How many bytes the straight chain takes that begins at this consuming
    state, 0 or less inside one (`sbt_chains`). See `asks`."""
    var late: Bool
    """The head of a chain whose second state asks in a search."""
    var due: Int
    """The steps to charge at this state, `sbt_chains` likewise."""
    var on_cycle: Bool
    """`split_cycle_flags`."""
    var body_saves: Bool
    """An ATOMIC state whose body writes a slot (`sbt_atomic_saves`)."""
    var run_len: Int
    """States in the fixed run that starts here: this consuming state and
    the consuming states after it, each the next one's `out1` AND its
    index + 1, none of them a counted chain's head. 0 for a state that
    does not consume."""
    var run_exit: Int
    """The state after the run."""
    var run_kind: Int
    """`SBT_RUN_*` when the walker matches the run with one loop, else 0
    (the run is too short for its kind)."""
    var run_off: Int
    """Byte offset of this state's entry in the pattern's run table
    (`_SbtPlanOf.runs`), for the LITERAL and SETS kinds."""
    var loop_row: Int
    """The row of `SbtLoopMemo` the loop this state owns writes, or -1."""
    var loop_text: Int
    """The group whose text a row of that loop is about, or 0."""
    var loop_rows: Int
    """The rows the whole pattern uses: the same in every record."""
    var loop_again: Bool
    """Walks pinned to one end can enter this state at many positions
    (`_sbt_entered_again`, or a set's confirm), so its loop's row serves
    those too."""
    var loop_round: Bool
    """The loop stands inside a general loop: its exit leads back to it."""
    var loops_again: Int
    """The rows that a single attempt can use again, a set's confirm not
    counted: the same in every record."""

    def admits(self, anchored_end: Bool) -> SIMD[DType.uint8, BITMAP_WIDTH]:
        """Comptime: the bytes at which this state can lead to a match, in a
        walk pinned to an end (in front of it) or not. All of them for an
        absent state."""
        if not self.valid:
            return SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
        return self.pinned if anchored_end else self.search

    def has(self, flag: Int) -> Bool:
        """Comptime: one of the `CH_*` flags."""
        return self.choice & flag != 0

    def asks(self, pinned: Bool) -> Int:
        """How many bytes to ask the input for at this consuming state, in a
        walk pinned to an end or in a search; 0: they have been asked for."""
        if pinned:
            return max(self.room, 0)
        return 1 if self.late else abs(self.room)

    def free(self, anchored_end: Bool) -> Bool:
        """Comptime: a walk is charged, but never asked for what is left."""
        return anchored_end and self.free_pinned

    def spares(self, anchored_end: Bool) -> Bool:
        """Comptime: only its loops ask. A search has walks from many starts,
        or a table that does the rest of a long text in less time; but what
        lies between two loops is bounded by the pattern."""
        return self.free_pinned if anchored_end else self.free_search

    def exclusive(self, anchored_end: Bool) -> Bool:
        """Comptime: at most one arm of this general SPLIT can lead to a
        match."""
        return self.has(CH_EXCL_PINNED if anchored_end else CH_EXCL_SEARCH)

    def loops(self, anchored_end: Bool) -> Bool:
        """Comptime: this general SPLIT is walked as a loop."""
        return self.has(CH_LOOP) or (anchored_end and self.has(CH_PIN_LOOP))


def _sbt_counted_none() -> SbtCounted:
    return SbtCounted(False, 0, 0, -1, -1, True)


def _sbt_same_body(nfa: NFA, a: Int, b: Int) -> Bool:
    """Comptime: does the state `b` take a byte, and exactly those that the
    consuming state `a` takes?"""
    return (
        Raw(nfa.states.unsafe_ptr())[unsafe_offset=b].kind.is_consuming()
        and not loop_body_bitmap(nfa, a)
        .ne(loop_body_bitmap(nfa, b))
        .reduce_or()
    )


def _sbt_required_run(
    nfa: NFA, s: Int, mut run_n: List[Int], mut run_end: List[Int]
):
    """Comptime: fill `run_n[s]` / `run_end[s]` for the consuming state
    `s` — how many states the straight `out1` chain of identical bodies
    starting at `s` holds, and the state after it. This is the required-
    copies walk of `_sbt_counted_shape`, memoized: body equality is an
    equivalence, so the chain from `s` is `s` plus the chain from its
    successor whenever the two are equal, and a fixed chain of N copies
    costs N steps in all where asking each copy separately cost N^2 / 2
    (16.9 s of interpreter time for `a{400}`).

    `run_n[x] == 0` means "not computed". Every loop of an NFA passes a
    SPLIT, so the chain ends; the bound of `n` steps is there so that a
    malformed NFA cannot hang the compiler."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var rn = Raw(run_n.unsafe_ptr())
    var re = Raw(run_end.unsafe_ptr())
    if rn[unsafe_offset=s] != 0:
        return
    # Forward until the chain ends or meets a state already computed.
    var last = s
    var steps = 1
    while steps < n:
        var nxt = sp[unsafe_offset=last].out1
        assert nxt >= 0 and nxt < n, "a state that takes a byte leads on"
        if not _sbt_same_body(nfa, last, nxt) or rn[unsafe_offset=nxt] != 0:
            break
        last = nxt
        steps += 1
    # `last` ends the uncomputed stretch: its own answer, then backwards.
    var after = sp[unsafe_offset=last].out1
    var cnt = 1
    var end = after
    if rn[unsafe_offset=after] != 0 and _sbt_same_body(nfa, last, after):
        cnt = rn[unsafe_offset=after] + 1
        end = re[unsafe_offset=after]
    # The stretch is s -> ... -> last along out1, `steps` states: assign
    # them front to back, each one's count known from its distance.
    var x = s
    var c = cnt + steps - 1
    for _ in range(steps):
        rn[unsafe_offset=x] = c
        re[unsafe_offset=x] = end
        c -= 1
        x = sp[unsafe_offset=x].out1


def _sbt_counted_at(
    nfa: NFA, state_idx: Int, mut run_n: List[Int], mut run_end: List[Int]
) -> SbtCounted:
    """Comptime: `_sbt_counted_shape(nfa, state_idx)`, the same walk over
    raw pointers with the required-copies part read from the run memo
    (`_sbt_required_run`). Keep the two in step: `sbt_state_plan` hands
    this one's answers to the walker, and test_nfa_runtime compares them
    state by state."""
    var n = len(nfa.states)
    assert state_idx >= 0 and state_idx < n, "a state"
    var sp = Raw(nfa.states.unsafe_ptr())
    var k0 = sp[unsafe_offset=state_idx].kind

    var body = -1
    var lo = 0
    var cur = state_idx

    if k0.is_consuming():
        body = state_idx
        _sbt_required_run(nfa, state_idx, run_n, run_end)
        lo = run_n[state_idx]
        cur = run_end[state_idx]
    else:
        match k0:
            case .split:
                pass
            case _:
                return _sbt_counted_none()

    var hi = lo
    var greedy = True
    var have_greedy = False
    var exit = -1
    var steps = 0
    while cur >= 0 and cur < n and steps < n:
        ref sc = sp[unsafe_offset=cur]
        match sc.kind:
            case .split:
                pass
            case _:
                break
        steps += 1
        var sg = sc.greedy
        var arm = sc.out1 if sg else sc.out2
        var nxt = sc.out2 if sg else sc.out1
        if nxt < 0 or nxt >= n or arm < 0 or arm >= n:
            break
        ref sa = sp[unsafe_offset=arm]
        if not sa.kind.is_consuming():
            break
        if body < 0:
            body = arm
        elif not _sbt_same_body(nfa, body, arm):
            break
        if have_greedy and sg != greedy:
            break
        if sa.out1 == cur:
            if exit >= 0:
                break
            greedy = sg
            hi = -1
            cur = nxt
            break
        if sa.out1 == nxt and exit < 0:
            greedy = sg
            have_greedy = True
            hi += 1
            cur = nxt
            continue
        if exit < 0:
            exit = nxt
        elif nxt != exit:
            break
        greedy = sg
        have_greedy = True
        hi += 1
        cur = sa.out1
        if cur == exit:
            break

    if exit >= 0 and cur != exit:
        return _sbt_counted_none()
    if body < 0 or cur < 0 or cur >= n:
        return _sbt_counted_none()
    if hi == lo:
        return _sbt_counted_none()
    if not (lo >= 2 or (hi >= 0 and hi > lo + 1)):
        return _sbt_counted_none()
    return SbtCounted(True, lo, hi, body, cur, greedy)


def _sbt_shape_ok(
    nfa: NFA,
    s: Int,
    mut done: List[Bool],
    mut shapes: List[SbtCounted],
    mut run_n: List[Int],
    mut run_end: List[Int],
) -> Bool:
    """Comptime: is `s` a counted chain's head (`_sbt_counted_at(s).ok`)?
    `shapes[s]` holds the shape once `done[s]`."""
    var dp = Raw(done.unsafe_ptr())
    var shp = Raw(shapes.unsafe_ptr())
    if not dp[unsafe_offset=s]:
        shp[unsafe_offset=s] = _sbt_counted_at(nfa, s, run_n, run_end)
        dp[unsafe_offset=s] = True
    return shp[unsafe_offset=s].ok


def _sbt_entered_again(
    nfa: NFA, cyclic: List[Bool], ch: SbtChoices
) -> List[Bool]:
    """Comptime: per state, can one attempt of the walk enter it at many
    positions? True behind a loop that tries its exit more than once, and
    inside and behind a loop whose body is not one byte."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var again = List[Bool](length=n + 1, fill=False)
    for s in range(n):
        ref st = sp[unsafe_offset=s]
        if st.out2 < 0 or not Raw(cyclic.unsafe_ptr())[unsafe_offset=s]:
            continue
        var body = st.out1 if st.greedy else st.out2
        var exit = st.out2 if st.greedy else st.out1
        if _sbt_is_simple_body(nfa, s, body):
            if (
                st.greedy
                and (
                    loop_body_bitmap(nfa, body)
                    & Raw(ch.search.unsafe_ptr())[unsafe_offset=exit]
                ).reduce_or()
                == 0
            ):
                continue
        else:
            _sbt_flood(nfa, body, again)
        _sbt_flood(nfa, exit, again)
    return again^


def _sbt_reaches(nfa: NFA, start: Int, goal: Int) -> Bool:
    """Comptime: does some path from `start` lead to `goal`?"""
    var seen = List[Bool](length=len(nfa.states) + 1, fill=False)
    _sbt_flood(nfa, start, seen)
    return Raw(seen.unsafe_ptr())[unsafe_offset=goal]


def _sbt_set_confirms(nfa: NFA) -> Bool:
    """Comptime: does the pattern have a lookaround or an atomic group?"""
    var sp = Raw(nfa.states.unsafe_ptr())
    for s in range(len(nfa.states)):
        match sp[unsafe_offset=s].kind:
            case .lookahead | .lookbehind | .atomic:
                return True
            case _:
                pass
    return False


def _sbt_nested_states(nfa: NFA) -> List[Bool]:
    """Comptime: per state, is it inside a lookaround's body?"""
    var nested = List[Bool](length=len(nfa.states) + 1, fill=False)
    var sp = Raw(nfa.states.unsafe_ptr())
    for s in range(len(nfa.states)):
        match sp[unsafe_offset=s].kind:
            case .lookahead | .lookbehind:
                _sbt_flood(nfa, sp[unsafe_offset=s].sub_start, nested)
            case _:
                pass
    return nested^


def _sbt_loop_remembers(
    nfa: NFA, split_idx: Int, exit_idx: Int, greedy: Bool, nested: Bool
) -> Int:
    """Comptime: does the loop with this exit get a row of `SbtLoopMemo`? 0:
    no, 1: yes, 1 + g: rows for the texts of group g.

    Not when its exit cannot fail (SAVE states and MATCH) or is `$` and
    MATCH; not a lazy loop of the pattern itself whose exit is one byte and
    MATCH (`<(.*?)>`: one scan decides it, and the row would cost every
    short match a look; inside a lookaround (`nested`) that scan is made
    from every position); and not when the way on from the exit reads a
    capture: the row says "the exit fails at this position", which has to
    be true whoever asks. If it reads one group, and does not write it, that
    is true for one text of the group: a loop that takes most bytes, the last
    such one, has rows for that. Not where the group comes first there
    (`(.).*?\\1`): behind a text that has no other like it is none to ask for.
    Nor where the run has one exit, its end, and no byte a match can start at.
    """
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    if exit_idx < 0 or exit_idx >= n or _exit_is_eol_then_match(nfa, exit_idx):
        return 0
    var s = exit_idx
    # Bytes read before MATCH; 2 is "too many to rule the row out", and one
    # that is not a lazy loop of the pattern itself may read none.
    var bytes = 1 if greedy or nested else 0
    while s >= 0 and s < n and bytes < 2:
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .match:
                return 0
            case .save:
                pass
            case .char | .charset | .any:
                bytes += 1
            case _:
                bytes = 2
        s = st.out1
    var seen = List[Bool](length=n, fill=False)
    _sbt_flood(nfa, exit_idx, seen)
    var group = 0
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        if Raw(seen.unsafe_ptr())[unsafe_offset=i] and st.backref_group >= 0:
            if st.kind != NFAStateKind.backref or (
                group > 0 and group != st.backref_group
            ):
                return 0
            group = st.backref_group
    if group == 0:
        return 1
    s = exit_idx
    while sp[unsafe_offset=s].kind == NFAStateKind.save:
        s = sp[unsafe_offset=s].out1
    if sp[unsafe_offset=s].kind == NFAStateKind.backref:
        return 0
    var body = sp[unsafe_offset=split_idx].out1
    if not greedy:
        body = sp[unsafe_offset=split_idx].out2
    var starts = first_byte_bitmap_of(nfa, nfa.start).bitmap
    var exits = first_byte_bitmap_of(nfa, exit_idx).bitmap
    if (loop_body_bitmap(nfa, body) & (starts | exits)).reduce_or() == 0:
        # `<(\w+)>[^<]*</\1>`: one exit, and no attempt from inside the run.
        return 0
    for i in range(n):
        ref st = sp[unsafe_offset=i]
        if i != split_idx and not Raw(seen.unsafe_ptr())[unsafe_offset=i]:
            continue
        if st.kind == NFAStateKind.save and st.save_slot >> 1 == group - 1:
            return 0
        if st.kind == NFAStateKind.split:
            var body = st.out1 if st.greedy else st.out2
            var wide = (
                st.out2 >= 0
                and _sbt_is_simple_body(nfa, i, body)
                and pop_count(loop_body_bitmap(nfa, body))
                .cast[DType.int32]()
                .reduce_add()
                > 128
            )
            if wide != (i == split_idx):
                return 0
    return 1 + group


def _sbt_chain_meets(nfa: NFA, s: Int, exit: Int, meets: List[Bool]) -> Bool:
    """Comptime: does the counted chain from `s` to `exit` run through one of
    the states in `meets`? All its states lie on the way that takes a byte
    wherever there is one to take."""
    var sp = Raw(nfa.states.unsafe_ptr())
    var at = s
    while True:
        ref st = sp[unsafe_offset=at]
        match st.kind:
            case .split:
                var on = st.out1 if st.greedy else st.out2
                if on == exit or sp[unsafe_offset=on].out1 == at:
                    return False
                at = on
            case _:
                at = st.out1
        if at == exit:
            return False
        if Raw(meets.unsafe_ptr())[unsafe_offset=at]:
            return True


def _sbt_chain_next(
    nfa: NFA, plain: List[Bool], meets: List[Bool], s: Int
) -> Int:
    """The state behind `s` in the straight chain of `sbt_chains`, or -1."""
    var sp = Raw(nfa.states.unsafe_ptr())
    if not Raw(plain.unsafe_ptr())[unsafe_offset=s]:
        return -1
    var x = sp[unsafe_offset=s].out1
    while x >= 0 and not Raw(meets.unsafe_ptr())[unsafe_offset=x]:
        if Raw(plain.unsafe_ptr())[unsafe_offset=x]:
            return x
        if sp[unsafe_offset=x].save_slot < 0:
            break
        x = sp[unsafe_offset=x].out1
    return -1


def sbt_chains(
    nfa: NFA,
    plain: List[Bool],
    mut meets: List[Bool],
    mut room: List[Int],
    mut due: List[Int],
    mut late: List[Bool],
):
    """Comptime: the straight chains of the pattern, states that take one byte
    each and SAVEs between them, every one of which is come to from the one
    before it and from nowhere else. A chain asks once whether the input has
    as many bytes left as it takes (`room`): a walk pinned to an end and the
    one attempt of a `^` pattern at its head, a search behind the first byte,
    where most of its attempts fail, and where the caller has asked for that
    byte (`SbtInfo.asks`). `room` is 1 for a state in no chain, 0 for the
    others of its states, and minus the rest at the second one, with `late` at
    the head, where a search asks there. It is charged one step at the head
    and the rest at the last state (`due`): the walk's count is one constant
    in between, and all the ways to fail there are one.

    `plain`: the consuming states that may be in one. `meets`: the states that
    the walk is called at from anywhere but the state before them; those with
    two ways to them are added."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var mt = Raw(meets.unsafe_ptr())
    var rp = Raw(room.unsafe_ptr())
    var dp = Raw(due.unsafe_ptr())
    mt[unsafe_offset=nfa.start] = True
    var seen_l = List[Bool](length=n, fill=False)
    var seen = Raw(seen_l.unsafe_ptr())
    for i in range(n):
        rp[unsafe_offset=i] = 1
        dp[unsafe_offset=i] = 1
        var t = sp[unsafe_offset=i].out1
        for _ in range(2):
            if t >= 0:
                if seen[unsafe_offset=t]:
                    mt[unsafe_offset=t] = True
                seen[unsafe_offset=t] = True
            t = sp[unsafe_offset=i].out2
    for i in range(n):
        var x = _sbt_chain_next(nfa, plain, meets, i)
        if x >= 0:
            rp[unsafe_offset=x] = 0
    for i in range(n):
        if rp[unsafe_offset=i] <= 0:
            continue
        var bytes = 1
        var steps = 0
        var x = i
        var second = -1
        while True:
            var next = _sbt_chain_next(nfa, plain, meets, x)
            if next < 0:
                break
            if bytes == 1:
                second = next
            bytes += 1
            while x != next:
                x = sp[unsafe_offset=x].out1
                dp[unsafe_offset=x] = 0
                steps += 1
        if bytes > 1:
            rp[unsafe_offset=i] = bytes
            if nfa.start_anchor != AnchorKind.bol:
                rp[unsafe_offset=second] = 1 - bytes
                Raw(late.unsafe_ptr())[unsafe_offset=i] = True
            dp[unsafe_offset=x] = steps


def sbt_state_plan(
    nfa: NFA, cyclic: List[Bool], needs_guard: Bool, pinned_guard: Bool = True
) -> String:
    """Comptime: the per-state plan of `nfa` as `_SP_STRIDE` bytes per
    state (see the section comment): each state's own fields and the
    answer of every per-state analysis the walker consults. `cyclic` is
    `split_cycle_flags(nfa)` and `needs_guard` its depth plan's, both
    computed by the caller at decl level.

    The counted shape is computed for the states the walker can be
    instantiated at — a walk from the two entry states that steps over a
    recognised chain to its exit, as the walker does — and for the first
    state of every stretch of identical bodies (the run analysis asks),
    and marked unknown elsewhere: a chain's interior states would each
    walk the rest of the chain (quadratic in a counted ladder's length),
    and the walker never asks about them. Under a depth guard the walker does not ask at all
    and every state reads "known, not counted".

    The run tables of the fixed runs (`SbtInfo.run_len`) follow the
    records: one byte per state of a LITERAL run, one 32-byte set per
    state of a SETS run."""
    var n = len(nfa.states)
    assert n > 0, "there is a MATCH"
    var sp = Raw(nfa.states.unsafe_ptr())
    var cp = Raw(nfa.charsets.unsafe_ptr())
    var once = sbt_saves_once(nfa, cyclic)
    var oncep = Raw(once.unsafe_ptr())
    var ch = sbt_choices(nfa, cyclic)
    # The states at which the walk of an alternation's arm ends: nothing may
    # step over one.
    var meets = List[Bool](length=n + 1, fill=False)
    # A loop whose body is not one byte.
    var general = False
    for i in range(n):
        var j = Raw(ch.join.unsafe_ptr())[unsafe_offset=i]
        ref st = sp[unsafe_offset=i]
        if j >= 0:
            var steps = 0
            if Raw(ch.flags.unsafe_ptr())[unsafe_offset=i] & CH_TRIES != 0:
                # (An arm of one byte steps over nothing: `a?a?a?` is `a{0,3}`.)
                for arm in [st.out1, st.out2]:
                    steps += Int(
                        arm == j
                        or sp[unsafe_offset=arm].kind.is_consuming()
                        and sp[unsafe_offset=arm].out1 == j
                    )
            if steps < 2:
                Raw(meets.unsafe_ptr())[unsafe_offset=j] = True
        if (
            st.out2 >= 0
            and Raw(cyclic.unsafe_ptr())[unsafe_offset=i]
            and not _sbt_is_simple_body(
                nfa, i, st.out1 if st.greedy else st.out2
            )
        ):
            general = True
    var lb = sbt_last_bytes(nfa)
    var lb_ne = Raw(lb.ne.unsafe_ptr())
    var lb_ep = Raw(lb.ep.unsafe_ptr())
    var lb_pr = Raw(lb.prunable.unsafe_ptr())

    # Counted shapes, over the states the walker can reach.
    var cnt_known_l = List[Bool](unsafe_uninit_length=n + 1)
    var cnt_done = List[Bool](unsafe_uninit_length=n + 1)
    var cnt_l = List[SbtCounted](capacity=n + 1)
    var run_n = List[Int](unsafe_uninit_length=n + 1)
    var run_end = List[Int](unsafe_uninit_length=n + 1)
    var stack = List[Int](unsafe_uninit_length=3 * n + 4)
    var cnt_known = Raw(cnt_known_l.unsafe_ptr())
    var rnp = Raw(run_n.unsafe_ptr())
    for i in range(n):
        cnt_known[unsafe_offset=i] = needs_guard
        # Under a guard every shape is "not counted" and none is asked.
        Raw(cnt_done.unsafe_ptr())[unsafe_offset=i] = needs_guard
        rnp[unsafe_offset=i] = 0
        cnt_l.append(_sbt_counted_none())
    if not needs_guard:
        var stk = Raw(stack.unsafe_ptr())
        stk[unsafe_offset=0] = nfa.start
        stk[unsafe_offset=1] = nfa.start_after_leading_anchor
        var top = 2
        while top > 0:
            top -= 1
            var s = stk[unsafe_offset=top]
            if s < 0 or s >= n or cnt_known[unsafe_offset=s]:
                continue
            cnt_known[unsafe_offset=s] = True
            if _sbt_shape_ok(
                nfa, s, cnt_done, cnt_l, run_n, run_end
            ) and _sbt_chain_meets(
                nfa, s, Raw(cnt_l.unsafe_ptr())[unsafe_offset=s].exit, meets
            ):
                # The arm of an alternation is walked up to a state inside
                # the chain.
                cnt_l[s] = _sbt_counted_none()
            if Raw(cnt_l.unsafe_ptr())[unsafe_offset=s].ok:
                # The chain's interior states get no instantiation.
                stk[unsafe_offset=top] = Raw(cnt_l.unsafe_ptr())[
                    unsafe_offset=s
                ].exit
                top += 1
                continue
            ref st = sp[unsafe_offset=s]
            stk[unsafe_offset=top] = st.sub_start
            stk[unsafe_offset=top + 1] = st.out1
            stk[unsafe_offset=top + 2] = st.out2
            top += 3

    # Fixed runs: consuming states at consecutive indices, each the next
    # one's `out1`, none after the first a counted chain's head (the
    # walker takes the counted branch there). Whether a state is such a
    # head is `_sbt_counted_at`'s answer, and asking it of every state of
    # a chain would walk a following ladder once per state. So one index
    # chain is settled at a time, front to back, and the question is
    # asked only at its first state and wherever the body changes: after
    # a state that is NOT a head, a state with the same body is not one
    # either — from it the walk sees the same ladder with one required
    # copy fewer, which the gate `lo >= 2 or hi > lo + 1` can only refuse
    # where it refused before. After a state that IS a head the copies
    # of its body are left "unknown", and a run stops in front of them:
    # "no run" is always a valid answer. A chain of one state (every arm
    # of a counted ladder) asks nothing.
    var frun_l = List[Int](unsafe_uninit_length=n + 1)
    var fexit_l = List[Int](unsafe_uninit_length=n + 1)
    var rkind_l = List[Int](unsafe_uninit_length=n + 1)
    var roff_l = List[Int](unsafe_uninit_length=n + 1)
    var plain_l = List[Bool](unsafe_uninit_length=n + 1)
    var frun = Raw(frun_l.unsafe_ptr())
    var fexit = Raw(fexit_l.unsafe_ptr())
    var rkind = Raw(rkind_l.unsafe_ptr())
    var roff = Raw(roff_l.unsafe_ptr())
    var plain = Raw(plain_l.unsafe_ptr())  # known not to be a counted head
    var i0 = 0
    while i0 < n:
        frun[unsafe_offset=i0] = 0
        fexit[unsafe_offset=i0] = -1
        rkind[unsafe_offset=i0] = 0
        roff[unsafe_offset=i0] = 0
        if not sp[unsafe_offset=i0].kind.is_consuming():
            i0 += 1
            continue
        # The index chain [i0, i1).
        var i1 = i0 + 1
        while (
            i1 < n
            and sp[unsafe_offset=i1 - 1].out1 == i1
            and sp[unsafe_offset=i1].kind.is_consuming()
            and not Raw(meets.unsafe_ptr())[unsafe_offset=i1]
        ):
            rkind[unsafe_offset=i1] = 0
            roff[unsafe_offset=i1] = 0
            i1 += 1
        if i1 - i0 > 1:
            var known_plain = not _sbt_shape_ok(
                nfa, i0, cnt_done, cnt_l, run_n, run_end
            )
            for x in range(i0 + 1, i1):
                if not _sbt_same_body(nfa, x - 1, x):
                    known_plain = not _sbt_shape_ok(
                        nfa, x, cnt_done, cnt_l, run_n, run_end
                    )
                plain[unsafe_offset=x] = known_plain
        for back in range(i1 - i0):
            var x = i1 - 1 - back
            frun[unsafe_offset=x] = 1
            fexit[unsafe_offset=x] = sp[unsafe_offset=x].out1
            if x + 1 < i1 and plain[unsafe_offset=x + 1]:
                frun[unsafe_offset=x] = 1 + frun[unsafe_offset=x + 1]
                fexit[unsafe_offset=x] = fexit[unsafe_offset=x + 1]
        i0 = i1
    # Kinds and table offsets, one maximal run at a time (scanning up,
    # the first state of a long enough run starts a maximal one). A run
    # has up to two tables: one byte per state for the stretch of CHAR
    # states that ends it (a state inside that stretch compares bytes),
    # and one set per state for all of it (a state before that stretch,
    # if its run is long enough for the class loop). `tab` records them
    # as (first state, states, byte-table offset or -1, set-table offset
    # or -1).
    var tables = 0
    var tab = List[Int]()
    var t0 = 0
    while t0 < n:
        var f = frun[unsafe_offset=t0]
        if f < SBT_RUN_MIN:
            t0 += 1
            continue
        # The walk goes there from the first state.
        Raw(meets.unsafe_ptr())[unsafe_offset=fexit[unsafe_offset=t0]] = True
        # From which state on the rest of the run has few enough classes.
        var lanes_from = f
        comptime if HAS_FAST_BYTE_SHUFFLE:
            lanes_from = _sbt_lanes_from(nfa, t0, f)
        # `nb`: the states before the trailing CHAR stretch.
        var nb = f
        while nb > 0:
            ref st = sp[unsafe_offset=t0 + nb - 1]
            var is_byte = False
            match st.kind:
                case .char:
                    is_byte = st.char_value < 256
                case _:
                    pass
            if not is_byte:
                break
            nb -= 1
        var bytes_at = -1
        var sets_at = -1
        for i in range(f):
            var t = t0 + i
            var ft = f - i
            if ft < SBT_RUN_MIN:
                break
            if i < nb and i >= lanes_from:
                if sets_at < 0:
                    sets_at = tables
                    tables += 32 * f
                rkind[unsafe_offset=t] = SBT_RUN_LANES
                roff[unsafe_offset=t] = sets_at + 32 * i
                continue
            if i < nb and ft < SBT_RUN_MIN_SETS:
                continue
            _sbt_required_run(nfa, t, run_n, run_end)
            if Raw(run_n.unsafe_ptr())[unsafe_offset=t] >= ft:
                # One body for the rest of the run: no table.
                rkind[unsafe_offset=t] = SBT_RUN_UNIFORM
            elif i >= nb:
                if bytes_at < 0:
                    bytes_at = tables
                    tables += f - nb
                rkind[unsafe_offset=t] = SBT_RUN_LITERAL
                roff[unsafe_offset=t] = bytes_at + (i - nb)
            else:
                if sets_at < 0:
                    sets_at = tables
                    tables += 32 * f
                rkind[unsafe_offset=t] = SBT_RUN_SETS
                roff[unsafe_offset=t] = sets_at + 32 * i
        if bytes_at >= 0 or sets_at >= 0:
            tab.append(t0)
            tab.append(f)
            tab.append(nb)
            tab.append(bytes_at)
            tab.append(sets_at)
        t0 += f

    var out = filled_string(n * _SP_STRIDE + tables, 0)
    var p = out.unsafe_ptr_mut()
    var cells = p.unsafe_bitcast[Int32]()
    # The run tables, after the records.
    for r in range(len(tab) // 5):
        var r0 = tab[5 * r]
        var f = tab[5 * r + 1]
        var nb = tab[5 * r + 2]
        var bytes_at = tab[5 * r + 3]
        var sets_at = tab[5 * r + 4]
        if bytes_at >= 0:
            var at = n * _SP_STRIDE + bytes_at
            for i in range(nb, f):
                Pointer(to=p[unsafe_offset=at + i - nb]).unsafe_store(
                    UInt8(Int(sp[unsafe_offset=r0 + i].char_value))
                )
        if sets_at >= 0:
            var at = n * _SP_STRIDE + sets_at
            for i in range(f):
                Pointer(to=p[unsafe_offset=at + 32 * i]).unsafe_store(
                    loop_body_bitmap(nfa, r0 + i)
                )

    # A state that is the head of a run or a counted chain, or that the walk
    # above did not come to, is in no chain.
    for i in range(n):
        plain[unsafe_offset=i] = (
            sp[unsafe_offset=i].kind.is_consuming()
            and cnt_known[unsafe_offset=i]
            and not Raw(cnt_l.unsafe_ptr())[unsafe_offset=i].ok
            and rkind[unsafe_offset=i] == 0
        )
    var room = List[Int](unsafe_uninit_length=n + 1)
    var due = List[Int](unsafe_uninit_length=n + 1)
    var late = List[Bool](length=n + 1, fill=False)
    sbt_chains(nfa, plain_l, meets, room, due, late)
    var roomp = Raw(room.unsafe_ptr())
    var duep = Raw(due.unsafe_ptr())

    # How the SAVE states write (`SbtInfo.save_in`, `commits`).
    var all_flags = 0
    if ch.segments or sbt_saves_eagerly(nfa):
        all_flags = _SPF_SAVE_IN
    var one_way = _SPF_ONE_WAY if ch.one_way else 0
    if ch.one_loop:
        one_way = _SPF_ONE_LOOP
    if ch.single:
        one_way |= _SPF_SINGLE
    var fallback = sbt_fallback(nfa)
    if not (needs_guard and pinned_guard) and fallback == SbtFallback.pike:
        if not needs_guard and walk_is_free(nfa, cyclic, ch, pin=False):
            one_way |= _SPF_FREE_SEARCH | _SPF_FREE_PINNED
        elif ch.plain and walk_is_free(nfa, cyclic, ch, pin=True):
            one_way |= _SPF_FREE_PINNED
    var fresh = List[Bool](length=n + 1, fill=False)
    if (
        ch.plain
        and nfa.group_count > 0
        and nfa.hidden_slots <= 0
        and n <= 4 * FREE_MAX_STATES
    ):
        # The SAVEs that every way comes to, once.
        if len(ch.meet) == 0:
            ch.meet = _meeting_points(nfa)
        var x = nfa.start
        while x >= 0:
            if oncep[unsafe_offset=x]:
                Raw(fresh.unsafe_ptr())[unsafe_offset=x] = True
                # (A failed attempt leaves them written.)
                all_flags |= _SPF_COMMITS
            x = Raw(ch.meet.unsafe_ptr())[unsafe_offset=x]
    for s in range(n):
        var f = Raw(ch.flags.unsafe_ptr())[unsafe_offset=s]
        if f & CH_COMMIT == 0:
            continue
        match sp[unsafe_offset=s].kind:
            case .save:
                all_flags = _SPF_SAVE_IN | _SPF_COMMITS
            case _:
                if f & CH_SAVES != 0:
                    all_flags = _SPF_SAVE_IN | _SPF_COMMITS
    var rows = 0
    var again_rows = 0
    var again = _sbt_entered_again(nfa, cyclic, ch)
    var nested = _sbt_nested_states(nfa)
    # The set lane confirms these from every start in front of one end
    # (`confirm_span`), so all their loops can be entered again. For
    # `match()` that is no reason to set up a memo: `again_rows` leaves
    # them out.
    var confirmed = _sbt_set_confirms(nfa)
    var cyc = Raw(cyclic.unsafe_ptr())
    var cntp = Raw(cnt_l.unsafe_ptr())
    var donep = Raw(cnt_done.unsafe_ptr())
    var chf = Raw(ch.flags.unsafe_ptr())
    var chj = Raw(ch.join.unsafe_ptr())
    var che = Raw(ch.enters.unsafe_ptr())
    var chi = Raw(ch.inner.unsafe_ptr())
    var chs = Raw(ch.search.unsafe_ptr())
    var chp = Raw(ch.pinned.unsafe_ptr())
    var nestp = Raw(nested.unsafe_ptr())
    var againp = Raw(again.unsafe_ptr())
    for s in range(n):
        ref st = sp[unsafe_offset=s]
        var base = s * _SP_STRIDE
        var c0 = s * (_SP_STRIDE // 4)
        var flags = all_flags | one_way
        cells[unsafe_offset=c0 + _SPC_VALID] = 1
        cells[unsafe_offset=c0 + _SPC_KIND] = Int32(st.kind.code())
        cells[unsafe_offset=c0 + _SPC_CHAR] = Int32(Int(st.char_value))
        cells[unsafe_offset=c0 + _SPC_OUT1] = Int32(st.out1)
        cells[unsafe_offset=c0 + _SPC_OUT2] = Int32(st.out2)
        cells[unsafe_offset=c0 + _SPC_SAVE_SLOT] = Int32(st.save_slot)
        cells[unsafe_offset=c0 + _SPC_ANCHOR] = Int32(st.anchor_type.code())
        cells[unsafe_offset=c0 + _SPC_SUB_START] = Int32(st.sub_start)
        cells[unsafe_offset=c0 + _SPC_LB_LEN] = Int32(st.lookbehind_len)
        cells[unsafe_offset=c0 + _SPC_LB_MAX] = Int32(st.lookbehind_max)
        cells[unsafe_offset=c0 + _SPC_BACKREF] = Int32(st.backref_group)
        if st.greedy:
            flags |= _SPF_GREEDY
        if cyc[unsafe_offset=s]:
            flags |= _SPF_CYCLIC
        if st.negated:
            flags |= _SPF_NEGATED
        if st.icase:
            flags |= _SPF_ICASE
        if st.icase_unicode:
            flags |= _SPF_ICASE_UNICODE
        if oncep[unsafe_offset=s]:
            flags |= _SPF_SAVE_ONCE
        if Raw(fresh.unsafe_ptr())[unsafe_offset=s]:
            flags |= _SPF_FRESH
        if Raw(late.unsafe_ptr())[unsafe_offset=s]:
            flags |= _SPF_LATE
        if lb_pr[unsafe_offset=s]:
            flags |= _SPF_LB_PRUNABLE
        if lb_ep[unsafe_offset=s]:
            flags |= _SPF_LB_EP
        Pointer(to=p[unsafe_offset=base + _SPS_LB_NE]).unsafe_store(
            lb_ne[unsafe_offset=s]
        )
        ref ct = cntp[unsafe_offset=s]
        if donep[unsafe_offset=s]:
            flags |= _SPF_CNT_KNOWN
        if ct.ok:
            flags |= _SPF_CNT_OK
        if ct.greedy:
            flags |= _SPF_CNT_GREEDY
        cells[unsafe_offset=c0 + _SPC_CNT_LO] = Int32(ct.lo)
        cells[unsafe_offset=c0 + _SPC_CNT_HI] = Int32(ct.hi)
        cells[unsafe_offset=c0 + _SPC_CNT_BODY] = Int32(ct.body)
        cells[unsafe_offset=c0 + _SPC_CNT_EXIT] = Int32(ct.exit)
        cells[unsafe_offset=c0 + _SPC_CHOICE] = Int32(chf[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_JOIN] = Int32(chj[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_ENTERS] = Int32(che[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_INNER] = Int32(chi[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_KEPT] = Int32(
            Raw(ch.kept.unsafe_ptr())[unsafe_offset=s]
        )
        cells[unsafe_offset=c0 + _SPC_ROOM] = Int32(roomp[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_DUE] = Int32(duep[unsafe_offset=s])
        Pointer(to=p[unsafe_offset=base + _SPS_SEARCH]).unsafe_store(
            chs[unsafe_offset=s]
        )
        Pointer(to=p[unsafe_offset=base + _SPS_PINNED]).unsafe_store(
            chp[unsafe_offset=s]
        )
        cells[unsafe_offset=c0 + _SPC_RUN_LEN] = Int32(frun[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_RUN_EXIT] = Int32(fexit[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_RUN_KIND] = Int32(rkind[unsafe_offset=s])
        cells[unsafe_offset=c0 + _SPC_RUN_OFF] = Int32(roff[unsafe_offset=s])
        # The loop this state owns, as (body, exit); -1 = none.
        var loop_body = -1
        var loop_exit = -1
        if ct.ok:
            loop_body = ct.body
            loop_exit = ct.exit
        match st.kind:
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                Pointer(to=p[unsafe_offset=base + _SPS_CHARSET]).unsafe_store(
                    cs.bitmap
                )
                if cs.negated:
                    flags |= _SPF_CS_NEGATED
            case .anchor:
                # `_exit_is_eol_then_match`.
                if (
                    st.anchor_type.is_eol_kind()
                    and st.out1 >= 0
                    and st.out1 < n
                ):
                    match sp[unsafe_offset=st.out1].kind:
                        case .match:
                            flags |= _SPF_EOL_THEN_MATCH
                        case _:
                            pass
            case .split:
                # `_sbt_is_simple_body` of the arm that holds the body.
                var b = st.out1 if st.greedy else st.out2
                var simple = (
                    b >= 0
                    and b < n
                    and sp[unsafe_offset=b].out1 == s
                    and sp[unsafe_offset=b].kind.is_consuming()
                )
                if simple:
                    flags |= _SPF_SIMPLE_LOOP if st.greedy else _SPF_SIMPLE_LAZY
                    if not ct.ok:
                        loop_body = b
                        loop_exit = st.out2 if st.greedy else st.out1
            case .atomic:
                if sbt_atomic_saves(nfa, s):
                    flags |= _SPF_BODY_SAVES
            case _:
                pass
        if loop_body >= 0:
            var greedy = ct.greedy if ct.ok else st.greedy
            var round = general and _sbt_reaches(nfa, loop_exit, s)
            if round:
                flags |= _SPF_LOOP_ROUND
            var kept = 0
            if (
                rows < SBT_LOOP_ROWS
                and (not ct.ok or ct.hi < 0)
                and not (round and greedy)
            ):
                kept = _sbt_loop_remembers(
                    nfa, s, loop_exit, greedy, nestp[unsafe_offset=s]
                )
            if kept == 1 or kept > 1 and rows == 0:
                rows += 1
                cells[unsafe_offset=c0 + _SPC_LOOP_ROW] = Int32(
                    rows + _SP_AGAIN_UNIT * (kept - 1)
                )
                if kept > 1:
                    rows = 2 * SBT_TEXT_WAYS
                if againp[unsafe_offset=s]:
                    flags |= _SPF_LOOP_AGAIN
                    again_rows += 1
                elif confirmed:
                    flags |= _SPF_LOOP_AGAIN
        cells[unsafe_offset=c0 + _SPC_FLAGS] = Int32(flags)
    for s in range(n):
        var c0 = s * (_SP_STRIDE // 4)
        cells[unsafe_offset=c0 + _SPC_LOOP_ROWS] = Int32(
            rows + _SP_AGAIN_UNIT * again_rows
        )
    return out^


def sbt_run_shapes(
    nfa: NFA, cyclic: List[Bool], needs_guard: Bool
) -> List[Int]:
    """Compile-time introspection: flat `[state, run_len, run_kind]`
    triples for every state at which the walker is instantiated AND takes
    the fixed-run branch, in state order — `sbt_counted_shapes` for runs,
    read off the same plan the walker reads. Only tests call this."""
    var n = len(nfa.states)
    var plan = sbt_state_plan(nfa, cyclic, needs_guard)
    var seen = List[Bool](fill=False, length=n)
    var fired = List[Bool](fill=False, length=n)
    var stack = List[Int]()
    stack.append(nfa.start)
    while len(stack) > 0:
        var s = stack.pop()
        if s < 0 or s >= n or seen[s]:
            continue
        seen[s] = True
        var info = sbt_info_at(plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE))
        if info.counted.ok and not needs_guard:
            stack.append(info.counted.exit)
            continue
        if info.run_kind != 0:
            fired[s] = True
            stack.append(info.run_exit)
            continue
        match info.kind:
            case .match:
                pass
            case .split:
                stack.append(info.out1)
                stack.append(info.out2)
            case .lookahead | .lookbehind:
                stack.append(info.sub_start)
                stack.append(info.out1)
            case _:
                stack.append(info.out1)
    var out = List[Int]()
    for s in range(n):
        if fired[s]:
            var info = sbt_info_at(
                plan.unsafe_ptr().unsafe_offset(s * _SP_STRIDE)
            )
            out.append(s)
            out.append(info.run_len)
            out.append(info.run_kind)
    return out^


def _sbt_info_decode(rec: StringLiteral) -> SbtInfo:
    """Comptime: one `sbt_state_plan` record, a literal, as an `SbtInfo`."""
    return sbt_info_at(rec.ptr())


def sbt_info_at[origin: Origin, //](p: Pointer[Byte, origin]) -> SbtInfo:
    """The `sbt_state_plan` record at `p` as an `SbtInfo`."""
    var cells = p.unsafe_bitcast[Int32]()
    var flags = Int(cells[unsafe_offset=_SPC_FLAGS])
    var tries = Int(cells[unsafe_offset=_SPC_CHOICE]) & CH_TRIES != 0
    return SbtInfo(
        valid=cells[unsafe_offset=_SPC_VALID] != 0,
        kind=_kind_of_code(Int(cells[unsafe_offset=_SPC_KIND])),
        char_value=UInt32(cells[unsafe_offset=_SPC_CHAR]),
        out1=Int(cells[unsafe_offset=_SPC_OUT1]),
        out2=Int(cells[unsafe_offset=_SPC_OUT2]),
        greedy=(flags & _SPF_GREEDY) != 0,
        save_slot=Int(cells[unsafe_offset=_SPC_SAVE_SLOT]),
        anchor_type=_anchor_of_code(Int(cells[unsafe_offset=_SPC_ANCHOR])),
        sub_start=Int(cells[unsafe_offset=_SPC_SUB_START]),
        negated=(flags & _SPF_NEGATED) != 0,
        lookbehind_len=Int(cells[unsafe_offset=_SPC_LB_LEN]),
        lookbehind_max=Int(cells[unsafe_offset=_SPC_LB_MAX]),
        backref_group=Int(cells[unsafe_offset=_SPC_BACKREF]),
        icase=(flags & _SPF_ICASE) != 0,
        icase_unicode=(flags & _SPF_ICASE_UNICODE) != 0,
        cs_bitmap=p.unsafe_offset(_SPS_CHARSET).unsafe_load[
            width=BITMAP_WIDTH
        ](),
        cs_negated=(flags & _SPF_CS_NEGATED) != 0,
        eol_then_match=(flags & _SPF_EOL_THEN_MATCH) != 0,
        save_once=(flags & _SPF_SAVE_ONCE) != 0,
        cnt_known=(flags & _SPF_CNT_KNOWN) != 0,
        counted=SbtCounted(
            (flags & _SPF_CNT_OK) != 0,
            Int(cells[unsafe_offset=_SPC_CNT_LO]),
            Int(cells[unsafe_offset=_SPC_CNT_HI]),
            Int(cells[unsafe_offset=_SPC_CNT_BODY]),
            Int(cells[unsafe_offset=_SPC_CNT_EXIT]),
            (flags & _SPF_CNT_GREEDY) != 0,
        ),
        simple_loop=(flags & _SPF_SIMPLE_LOOP) != 0,
        simple_lazy=(flags & _SPF_SIMPLE_LAZY) != 0,
        search=p.unsafe_offset(_SPS_SEARCH).unsafe_load[width=BITMAP_WIDTH](),
        pinned=p.unsafe_offset(_SPS_PINNED).unsafe_load[width=BITMAP_WIDTH](),
        choice=Int(cells[unsafe_offset=_SPC_CHOICE]),
        join=-1 if tries else Int(cells[unsafe_offset=_SPC_JOIN]),
        tries=Int(cells[unsafe_offset=_SPC_JOIN]) if tries else -1,
        enters=Int(cells[unsafe_offset=_SPC_ENTERS]),
        inner=Int(cells[unsafe_offset=_SPC_INNER]),
        kept=Int(cells[unsafe_offset=_SPC_KEPT]),
        room=Int(cells[unsafe_offset=_SPC_ROOM]),
        due=Int(cells[unsafe_offset=_SPC_DUE]),
        lb_prunable=(flags & _SPF_LB_PRUNABLE) != 0,
        lb_ep=(flags & _SPF_LB_EP) != 0,
        lb_ne=p.unsafe_offset(_SPS_LB_NE).unsafe_load[width=32](),
        save_in=(flags & _SPF_SAVE_IN) != 0,
        commits=(flags & _SPF_COMMITS) != 0,
        one_way=(flags & _SPF_ONE_WAY) != 0,
        one_loop=(flags & _SPF_ONE_LOOP) != 0,
        free_search=(flags & _SPF_FREE_SEARCH) != 0,
        free_pinned=(flags & _SPF_FREE_PINNED) != 0,
        fresh=(flags & _SPF_FRESH) != 0,
        late=(flags & _SPF_LATE) != 0,
        single=(flags & _SPF_SINGLE) != 0,
        on_cycle=(flags & _SPF_CYCLIC) != 0,
        body_saves=(flags & _SPF_BODY_SAVES) != 0,
        run_len=Int(cells[unsafe_offset=_SPC_RUN_LEN]),
        run_exit=Int(cells[unsafe_offset=_SPC_RUN_EXIT]),
        run_kind=Int(cells[unsafe_offset=_SPC_RUN_KIND]),
        run_off=Int(cells[unsafe_offset=_SPC_RUN_OFF]),
        loop_row=Int(cells[unsafe_offset=_SPC_LOOP_ROW]) % _SP_AGAIN_UNIT - 1,
        loop_text=Int(cells[unsafe_offset=_SPC_LOOP_ROW]) // _SP_AGAIN_UNIT,
        loop_rows=Int(cells[unsafe_offset=_SPC_LOOP_ROWS]) % _SP_AGAIN_UNIT,
        loop_again=(flags & _SPF_LOOP_AGAIN) != 0,
        loop_round=(flags & _SPF_LOOP_ROUND) != 0,
        loops_again=Int(cells[unsafe_offset=_SPC_LOOP_ROWS]) // _SP_AGAIN_UNIT,
    )


def _sp_top(n: Int) -> Int:
    """Comptime: levels of the segment tree over `n` records — the
    smallest L with (fan-out)^L >= n."""
    var l = 0
    while (1 << (_SP_RADIX_SHIFT * l)) < n:
        l += 1
    return l


def _sp_slice(c: StringLiteral, off: Int, length: Int) -> String:
    """Comptime: up to `length` bytes of `c` from byte `off`."""
    var m = c.byte_length() - off
    if m > length:
        m = length
    var out = String(unsafe_uninit_length=m)
    var dp = out.unsafe_ptr_mut()
    var sp = c.ptr()
    var i = 0
    while i + 64 <= m:
        Pointer(to=dp[unsafe_offset=i]).unsafe_store(
            sp.unsafe_offset(off + i).unsafe_load[width=64]()
        )
        i += 64
    while i < m:
        Pointer(to=dp[unsafe_offset=i]).unsafe_store(sp[unsafe_offset=off + i])
        i += 1
    return out^


struct _SbtPlanOf[pattern: String]:
    """Comptime, per pattern: the NFA the walker specializes on and what
    is derived from all of it at once. Members are evaluated on first use,
    once per pattern; the applies on the NFA are the cache entries
    `Regex._cyclic` / `Regex._sbt_plan` filled."""

    comptime nfa = _build_static_nfa(Self.pattern)
    comptime cyclic = split_cycle_flags(Self.nfa)
    comptime depth = sbt_depth_plan(Self.nfa, Self.cyclic)
    comptime needs_guard = Self.depth.needs_guard
    comptime fvs = Self.depth.splits_are_fvs
    comptime n = len(Self.nfa.states)
    comptime hidden = Self.nfa.hidden_slots
    comptime top = _sp_top(Self.n)
    comptime plan = static_bytes[
        sbt_state_plan(
            Self.nfa, Self.cyclic, Self.needs_guard, Self.depth.pinned_guard
        )
    ]()
    comptime runs = static_bytes[
        _sp_slice(Self.plan, Self.n * _SP_STRIDE, Int.max)
    ]()
    """The run tables (`sbt_state_plan` puts them after the records)."""


def _sp_seg_bytes[pattern: String, level: Int, idx: Int]() -> String:
    """Comptime: the plan records of states [idx * F^level, (idx + 1) *
    F^level), F the fan-out, cut out of the segment one level up (or of
    the whole plan at the top) — so the interpreted call that makes a
    segment takes an operand F times its size, never the whole plan. An
    index outside the NFA yields one all-zero record."""
    comptime span = _SP_STRIDE << (_SP_RADIX_SHIFT * level)
    comptime if (
        idx < 0 or (idx << (_SP_RADIX_SHIFT * level)) >= _SbtPlanOf[pattern].n
    ):
        return filled_string(_SP_STRIDE, 0)
    elif level + 1 >= _SbtPlanOf[pattern].top:
        return _sp_slice(_SbtPlanOf[pattern].plan, idx * span, span)
    else:
        return _sp_slice(
            _SbtSeg[pattern, level + 1, idx >> _SP_RADIX_SHIFT].lit,
            (idx & ((1 << _SP_RADIX_SHIFT) - 1)) * span,
            span,
        )


struct _SbtSeg[pattern: String, level: Int, idx: Int]:
    """Comptime: one node of the plan's segment tree, as a literal."""

    comptime lit = static_bytes[
        _sp_seg_bytes[Self.pattern, Self.level, Self.idx]()
    ]()


struct _SbtSt[pattern: String, idx: Int]:
    """Comptime: state `idx` of `pattern`'s NFA as the walker sees it, its
    plan record."""

    comptime info = _sbt_info_decode(_SbtSeg[Self.pattern, 0, Self.idx].lit)


comptime SBT_LOOK_ROWS = 4


def sbt_look_rows[pattern: String]() -> SIMD[DType.int, 2 * SBT_LOOK_ROWS]:
    """Comptime: the loops at the front of the positive lookaheads that a
    match starts with (`(?=.*x)`, `^(?=.*[A-Z])(?=\\w+\\d)`), as pairs of a
    row of the loop memo and the bytes the lookahead takes in front of the
    loop; row -1 for none. See `sbt_look_skip`."""
    comptime n = _SbtPlanOf[pattern].n
    var out = SIMD[DType.int, 2 * SBT_LOOK_ROWS](-1)
    var plan = _SbtPlanOf[pattern].plan.ptr()
    var found = 0
    var s = _SbtPlanOf[pattern].nfa.start
    for _ in range(n):
        if s < 0 or s >= n:
            break
        var st = sbt_info_at(plan.unsafe_offset(s * _SP_STRIDE))
        match st.kind:
            case .save | .anchor | .lookbehind:
                pass
            case .split if st.out2 < 0:
                pass
            case .lookahead:
                if not st.negated:
                    var b = st.sub_start
                    var ahead = 0
                    while b >= 0 and b < n and ahead <= n:
                        var sub = sbt_info_at(
                            plan.unsafe_offset(b * _SP_STRIDE)
                        )
                        if sub.kind.is_consuming():
                            ahead += 1
                        elif sub.kind != NFAStateKind.save:
                            if (
                                (sub.simple_loop or sub.simple_lazy)
                                and sub.loop_row >= 0
                                and found < SBT_LOOK_ROWS
                            ):
                                out[2 * found] = sub.loop_row
                                out[2 * found + 1] = ahead
                                found += 1
                            break
                        b = sub.out1
            case _:
                break
        s = st.out1
    return out


@always_inline
def sbt_look_skip[row: Int, ahead: Int](memo_addr: Int, pos: Int) -> Int:
    """The first start behind the failed one at `pos` that the loop with
    this row, at the front of a lookahead, does not rule out: no exit above
    `top` leads through the lookahead, so all the starts that enter the run
    above it fail, up to its end. `pos` itself when the memo knows nothing.
    That makes `(?=.*x)a` one pass over a line of `a`s, not one attempt per
    `a`."""
    var m = _sbt_at(_sbt_row_addr(memo_addr, row))
    var end = m[unsafe_offset=0]
    # A run is recorded from SBT_LOOP_NEAR bytes on, so -1 is the only end
    # that is no run's.
    if (
        pos + ahead <= end
        and pos + ahead >= m[unsafe_offset=1]
        and pos + ahead > m[unsafe_offset=2]
    ):
        return end - ahead
    return pos


def _sbt_second[pattern: String, idx: Int, anchored_end: Bool]() -> ByteBits:
    """Comptime: the bytes that can follow the first one of a match from `idx`
    on, where few can (`.*(?:number|picture)`: `i` and `u`); else all."""
    comptime st = _SbtSt[pattern, idx].info
    comptime if not st.valid or st.counted.ok:
        return ~ByteBits(0)
    elif st.kind.is_consuming():
        comptime next = _SbtSt[pattern, st.out1].info
        comptime SET = bitcast[DType.uint64, 4](next.admits(anchored_end))
        comptime n = Int(pop_count(SET).reduce_add())
        # (What may end where the walk is pinned to ends in front of any byte.)
        comptime few = n <= SBT_SECOND_MAX and not (
            anchored_end and next.has(CH_AT_END)
        )
        return SET if few else ~ByteBits(0)
    elif st.kind == NFAStateKind.save:
        return _sbt_second[pattern, st.out1, anchored_end]()
    elif st.kind == NFAStateKind.split and not (st.simple_loop or st.on_cycle):
        comptime both = (
            _sbt_second[pattern, st.out1, anchored_end]()
            | _sbt_second[pattern, st.out2, anchored_end]()
        )
        return both
    else:
        return ~ByteBits(0)


@always_inline
def _sbt_greedy_loop[
    origin: Origin,
    //,
    pattern: String,
    body_idx: Int,
    exit_idx: Int,
    num_slots: Int,
    anchored_end: Bool,
    memo_on: Bool,
    alone: Bool,
    row: Int,
    text: Int,
    again: Bool,
    short: Bool,
    stop: Int,
    own: Bool = False,
](
    input: Span[Byte, origin],
    pos: Int,
    lo_pos: Int,
    up_to: Int,
    slots: _Slots,
    mut budget: Int,
    memo_addr: Int,
    stack_floor: Int,
    end_at: Int,
) -> Int:
    """A greedy loop entered at `pos`: its body (`body_idx`, one consuming
    state) eats what it can below `up_to`, then its exit (`exit_idx`) is
    tried from there back down to `lo_pos`. Shared by the simple loop
    (`lo_pos` = its entry) and the counted greedy chain (`lo_pos` = past
    its required copies). `row` is its row of the loop memo (-1 = none),
    from the per-state plan of the state that owns it, and `text` its
    `loop_text`. `short`: nothing of
    that for this loop. `own`: CH_OWN_SEARCH or CH_OWN_PINNED, no byte of the
    run can go to the exit.

    Past SBT_LOOP_NEAR bytes the run is scanned, and handed back, a vector
    at a time, and the walk consults the memo (`SbtLoopMemo`).

    `@always_inline` is load-bearing: this is the body of the one
    `_sbt_try_match` state that owns the loop, split out only so both
    loop forms share it — it must add no frame and no call to a walk
    that can recurse per input byte (see `_sbt_needs_depth_guard`).

    Trivial exits — MATCH directly, or ANCHOR(EOL/EOL_MULTILINE) → MATCH
    — are folded in, skipping the recursive call on the success path."""
    # The exit state's plan record: is it MATCH, or
    # `_exit_is_eol_then_match` (all-zero, so neither, when absent).
    comptime exit_info = _SbtSt[pattern, exit_idx].info
    # Reaching the CUT is an atomic body's success, whatever comes behind.
    comptime exit_is_cut = (
        exit_info.valid and exit_info.kind == NFAStateKind.cut
    )
    comptime exit_is_match = (
        exit_info.valid and exit_info.kind == NFAStateKind.match
    ) or exit_is_cut
    comptime exit_is_eol_then_match = exit_info.eol_then_match
    var input_len = len(input)
    # Where the walk is pinned to an end, a run past it is of no use.
    var end = input_len
    var limit = up_to
    comptime if anchored_end:
        if end_at >= 0:
            end = end_at
        if limit > end:
            limit = end

    comptime body = _SbtSt[pattern, body_idx].info
    comptime FREE = alone or body.free(anchored_end)
    comptime lf = _sbt_loop_filter(
        exit_info.admits(anchored_end)
        & (
            _sbt_body_stops(body) if own else SIMD[DType.uint8, BITMAP_WIDTH](
                0xFF
            )
        ),
        _sbt_body_stops(body),
    )
    # Can the exit do without another byte (at the end of the input, or at
    # the end the walk is pinned to)?
    comptime EXIT_AT_END = not exit_info.valid or exit_info.has(CH_AT_END)
    var max_pos = pos
    # The highest exit to try: `max_pos`, unless the memo knows better.
    var top: Int
    # Runs of one repeated byte, of digits or of white space are short:
    # such a loop goes on a byte at a time unless it may have to give the
    # run back (`(a+)(b+)?c` 2.7 -> 3.6 ns with the split).
    # A loop inside a general loop stays scalar as well: the scan's constants
    # and spills land in the frame every iteration of that loop sets up
    # (`(\\w+(?:-\\w+)*)` match() 16.3 -> 22.2 ns with it).
    comptime LONG = HAS_FAST_BYTE_SHUFFLE and not short and not (
        _sbt_body_count(body) <= SBT_LOOP_SMALL
        and (row < 0 or lf.mode == SbtGiveback.possessive)
        and not exit_is_cut
    )
    # Pinned to an end there is one attempt per memo.
    comptime ROW = row if (
        LONG and not (memo_on or alone) and (again or not anchored_end)
    ) else -1
    # Set when the outcome is to be written to the memo.
    var row_addr = 0
    # Nothing but the run's end is ever asked for: written at once.
    comptime ONE_EXIT = (
        exit_is_match and (exit_is_cut or not anchored_end)
    ) or (
        not exit_is_match
        and not exit_is_eol_then_match
        and lf.mode == SbtGiveback.possessive
    )
    comptime if LONG:
        # A short rest of the input: the plain loop, and no memo. The bound is
        # NEAR, not SCAN: `(\\w*)(\\w*)(\\w*)(\\w*)(?=[!?])` over 32 word
        # bytes takes 9x as long when their runs are not remembered.
        var near = min(limit, pos + SBT_LOOP_NEAR)
        # (A flag, not a second look at `max_pos`: a run that a byte ended
        # then goes to the exit without a test.)
        var more = False
        while True:
            if max_pos >= near:
                more = max_pos < limit
                break
            if not _sbt_body_byte[
                body.kind, body.char_value, body.cs_bitmap, body.cs_negated
            ](input.unsafe_get(max_pos)):
                break
            max_pos += 1
        top = max_pos
        if unlikely(more):
            var lim = limit
            var known_end = -1
            var scan = True
            comptime if ROW >= 0:
                if memo_addr != 0:
                    row_addr = _sbt_row_addr(memo_addr, ROW)
                    comptime if text > 0:
                        row_addr = _sbt_text_row[text](memo_addr, slots, input)
                if row_addr != 0:
                    var m = _sbt_at(row_addr)
                    if max_pos <= m[unsafe_offset=0]:
                        known_end = m[unsafe_offset=0]
                        top = m[unsafe_offset=2]
                        # Inside the recorded run, or in front of it, or in
                        # an earlier run.
                        scan = lo_pos < m[unsafe_offset=1]
                        lim = m[unsafe_offset=1]
            if scan:
                comptime if _sbt_body_count(body) == 256:
                    # `(?s).*`: there is nothing to look for.
                    max_pos = lim
                else:
                    comptime km = class_masks(
                        bitcast[DType.uint64, 4](_sbt_body_stops(body))
                    )
                    max_pos = _sbt_eat_run[kind=km[0], t0=km[1], t1=km[2]](
                        input, max_pos, lim
                    )
                if known_end >= 0 and max_pos >= lim:
                    # It reaches the recorded run: only the exits in front
                    # of that are open.
                    max_pos = known_end
                    top = max(top, lim - 1)
                else:
                    top = max_pos
            else:
                max_pos = known_end
            comptime if ROW >= 0 and ONE_EXIT:
                if row_addr != 0 and max_pos >= lo_pos:
                    _sbt_row_set(row_addr, max_pos, lo_pos, max_pos)
    else:
        while max_pos < limit and _sbt_body_byte[
            body.kind, body.char_value, body.cs_bitmap, body.cs_negated
        ](input.unsafe_get(max_pos)):
            max_pos += 1
        top = max_pos
    if max_pos < lo_pos:
        return -1
    comptime if exit_is_match and anchored_end and not exit_is_cut:
        # Anchored MATCH accepts only at the target position
        # (`end_at`, else end of input); the loop can stop
        # anywhere in [lo_pos, max_pos].
        if max_pos == end:
            return end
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
            exit_info.anchor_type == AnchorKind.eol_multiline
        )
        if max_pos == end:
            if end == input_len:
                return end
            comptime if anchored_eol_ml:
                if input.unsafe_get(end) == CHAR_NEWLINE:
                    return end
        return -1
    elif exit_is_eol_then_match:
        # Greedy `body* ANCHOR(EOL/EOL_MULTILINE) MATCH` — fold
        # the anchor check into the loop so we don't recurse for
        # every position checked.
        comptime is_multiline_eol = (
            exit_info.anchor_type == AnchorKind.eol_multiline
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
        # there without being run (auto-possessification): `lf`.
        comptime mode = lf.mode
        comptime exit_bits = lf.exit_bits
        comptime exit_byte = _sbt_single_byte(exit_bits)
        comptime match mode:
            case .possessive:
                # Only max_pos can start the exit. No first-byte test
                # here: the exit's own first state runs exactly
                # that test, specialized, one call deeper.
                if EXIT_AT_END or max_pos < end:
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=exit_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        max_pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                return -1
            case .all | .filter:
                var p = top
                comptime if mode == SbtGiveback.filter:
                    # At the end there is no byte to test.
                    if p >= end:
                        comptime if EXIT_AT_END:
                            var last = _sbt_walk[
                                pattern=pattern,
                                state_idx=exit_idx,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                memo_on=memo_on,
                                alone=alone,
                                stop=stop,
                            ](
                                input,
                                p,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                            if last >= 0:
                                comptime if ROW >= 0:
                                    if row_addr != 0:
                                        _sbt_row_set(
                                            row_addr, max_pos, lo_pos, p
                                        )
                                return last
                        p = end - 1
                # Down to here positions are tested one at a time; what is
                # left of a long run below it is scanned.
                var floor = lo_pos
                comptime if LONG and mode == SbtGiveback.filter:
                    if unlikely(p - lo_pos > SBT_LOOP_SCAN):
                        floor = p - SBT_LOOP_NEAR
                while p >= lo_pos:
                    comptime if not FREE:
                        if budget < 0:
                            return -1
                    comptime if mode == SbtGiveback.filter:
                        # The byte a scan found is tested again on
                        # purpose: the optimizer then sees one way out of
                        # this loop, on which the exit's first state cannot
                        # refuse.
                        while p >= floor and not _sbt_first_byte_test[
                            exit_bits, exit_byte
                        ](input.unsafe_get(p)):
                            p -= 1
                        if p < floor:
                            comptime if LONG:
                                if unlikely(p >= lo_pos):
                                    if _sbt_first_byte_test[
                                        exit_bits, exit_byte
                                    ](input.unsafe_get(p)):
                                        floor = max(lo_pos, p - SBT_LOOP_NEAR)
                                        continue
                                    comptime xm = class_masks(
                                        bitcast[DType.uint64, 4](exit_bits)
                                    )
                                    p = _sbt_exit_before[
                                        kind=xm[0],
                                        t0=xm[1],
                                        t1=xm[2],
                                        then=_sbt_second[
                                            pattern, exit_idx, anchored_end
                                        ](),
                                    ](input, p, lo_pos)
                                    floor = max(lo_pos, p - SBT_LOOP_NEAR)
                                    continue
                            break
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=exit_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        p,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result >= 0:
                        comptime if ROW >= 0:
                            if row_addr != 0:
                                _sbt_row_set(row_addr, max_pos, lo_pos, p)
                        return result
                    p -= 1
                comptime if ROW >= 0:
                    if row_addr != 0 and (FREE or budget >= 0):
                        _sbt_row_set(row_addr, max_pos, lo_pos, -1)
                return -1


@always_inline
def _sbt_memo_failed[
    state_idx: Int
](memo_addr: Int, input_len: Int, pos: Int) -> Bool:
    """Was `state_idx` walked from at `pos` before, to completion, and
    failed? Without backreferences nothing feeding that subtree has changed.
    The bitset arrives as a bare address: handing the walker the `List`
    instead, even touched only on a branch that is dead whenever memo_on is
    False, measured 2.3x on `([a-z]+[0-9]+)+x` (5.7 -> 13.1 us).

    The unit the call has already charged is NOT handed back for a hit. An
    earlier revision refunded it on the grounds that a hit is not work, which
    silently removed the memo lane's only work bound: a simple loop's
    giveback issues up to one call per input byte from a SINGLE frame, so
    refunded hits let `(a+)+b` on 600 `a`s run 540k free calls, 833 us
    against 137 for just conceding to the Pike VM. Charging hits makes the
    budget a true bound, and `sbt_memo_budget` sets it where conceding is the
    better bet."""
    var idx = state_idx * (input_len + 1) + pos
    return (
        Pointer[UInt64, MutAnyOrigin](unsafe_from_address=memo_addr)[
            unsafe_offset=idx >> 6
        ]
        >> UInt64(idx & 63)
    ) & 1 != 0


@always_inline
def _sbt_memo_mark[state_idx: Int](memo_addr: Int, input_len: Int, pos: Int):
    """Records a COMPLETED failure for `_sbt_memo_failed`. A subtree still on
    the stack stays unmarked, so an epsilon cycle re-entering it behaves
    exactly as without the memo (depth guard, then the Pike fallback), and a
    memoized walk returns what the unmemoized one would: same match, same
    captures, just without re-deriving the same "no"."""
    var idx = state_idx * (input_len + 1) + pos
    Pointer[UInt64, MutAnyOrigin](unsafe_from_address=memo_addr)[
        unsafe_offset=idx >> 6
    ] |= UInt64(1) << UInt64(idx & 63)


comptime SBT_ARMS_MIN = 4
"""From so many arms on, an alternation of single bytes, each in a group of its
own or in none (`(a)|(b)|[cd]|(e)`), reads its arm out of a table. The chain of
tests is as fast where the branch predictor knows the text by heart, and half as
fast where it does not."""


def _sbt_byte_arm[pattern: String, at: Int, stop: Int]() -> String:
    """Comptime: the arm that begins in state `at` and ends in `stop`, for
    `_sbt_arm_table`: the number of the group around its one byte (0: none) and
    the set of the bytes it does not take. Empty for an arm of any other
    form."""
    comptime st = _SbtSt[pattern, at].info
    comptime if st.valid and st.kind.is_consuming():
        comptime if st.out1 == stop:
            return _sbt_arm_record(0, _sbt_body_stops(st))
        else:
            return String()
    elif st.valid and st.kind == NFAStateKind.save and st.save_slot % 2 == 0:
        comptime body = _SbtSt[pattern, st.out1].info
        comptime if body.valid and body.kind.is_consuming():
            comptime close = _SbtSt[pattern, body.out1].info
            comptime if (
                close.kind == NFAStateKind.save
                and close.save_slot == st.save_slot + 1
                and close.backref_group < 0
                and close.out1 == stop
                and st.save_slot < 508
            ):
                return _sbt_arm_record(
                    close.save_slot + 1 >> 1, _sbt_body_stops(body)
                )
            else:
                return String()
        else:
            return String()
    else:
        return String()


def _sbt_arm_record(
    group: Int, stops: SIMD[DType.uint8, BITMAP_WIDTH]
) -> String:
    var out = filled_string(1 + BITMAP_WIDTH, UInt8(group))
    var p = out.unsafe_ptr_mut()
    for i in range(BITMAP_WIDTH):
        p[unsafe_offset=1 + i] = stops[i]
    return out^


def _sbt_byte_arms[pattern: String, at: Int, stop: Int]() -> String:
    """Comptime: the records (`_sbt_byte_arm`) of all arms of the alternation
    in `at`, whose arms meet in `stop`, in their order; empty if one of them
    has none."""
    comptime st = _SbtSt[pattern, at].info
    comptime if st.valid and st.kind == NFAStateKind.split:
        comptime if st.join == stop:
            comptime one = _sbt_byte_arms[pattern, st.out1, stop]()
            comptime if one.byte_length() == 0:
                return String()
            else:
                comptime two = _sbt_byte_arms[pattern, st.out2, stop]()
                comptime if two.byte_length() == 0:
                    return String()
                else:
                    return one + two
        else:
            return String()
    else:
        return _sbt_byte_arm[pattern, at, stop]()


def _sbt_arm_table(arms: String) -> String:
    """Comptime: for each byte the group of the first arm that takes it, 0 if
    that has none and 255 if there is no such arm."""
    var out = filled_string(256, 255)
    var p = out.unsafe_ptr_mut()
    var a = arms.unsafe_ptr()
    for i in range(arms.byte_length() // (1 + BITMAP_WIDTH) - 1, -1, -1):
        var at = i * (1 + BITMAP_WIDTH)
        for b in range(256):
            if a[unsafe_offset=at + 1 + (b >> 3)] >> UInt8(b & 7) & 1 == 0:
                p[unsafe_offset=b] = a[unsafe_offset=at]
    return out^


def _sbt_free_loop[pattern: String, at: Int]() -> Int:
    """Comptime: `at` or the next loop inside it that is one in a walk without
    an end pin too (`CH_LOOP`), or -1."""
    comptime st = _SbtSt[pattern, at].info
    comptime if at < 0 or st.has(CH_LOOP):
        return at
    else:
        return _sbt_free_loop[pattern, st.inner]()


@always_inline
def _sbt_general_loop[
    origin: Origin,
    //,
    pattern: String,
    split_idx: Int,
    num_slots: Int,
    anchored_end: Bool,
    memo_on: Bool,
    alone: Bool,
    stop: Int,
    entered: Bool,
](
    input: Span[Byte, origin],
    pos: Int,
    slots: _Slots,
    mut budget: Int,
    memo_addr: Int,
    stack_floor: Int,
    end_at: Int,
) -> Int:
    """The loop of the general SPLIT `split_idx` as a loop (`CH_LOOP`): a walk
    of the body ends where it comes back to the SPLIT. `entered`: the walk is
    at the body's first state, for a pass that has to be made
    (`(?:ab)+`)."""
    comptime state = _SbtSt[pattern, split_idx].info
    comptime body = state.out1 if state.greedy else state.out2
    comptime exit = state.out2 if state.greedy else state.out1
    comptime BODY = _SbtSt[pattern, body].info.admits(anchored_end)
    comptime EXCL = state.exclusive(anchored_end)
    comptime FREE = alone or state.free(anchored_end)
    comptime KEPT = num_slots if (
        state.has(CH_SAVES) and not state.has(CH_COMMIT)
    ) else 0
    var end = len(input)
    comptime if anchored_end:
        if end_at >= 0:
            end = end_at
    var saved = _sbt_slots_load[KEPT, state.kept](slots)
    var cur = pos
    # Under the memo, a failure is one of every pass: the next byte leaves no
    # choice, so a walk that comes to the SPLIT where this one did ends as
    # this one does.
    comptime MEMO = memo_on and EXCL
    var mark_from = pos
    var failed = False
    # (Every pass takes a byte.)
    while cur < end and _sbt_first_byte_test[BODY, _sbt_single_byte(BODY)](
        input.unsafe_get(cur)
    ):
        comptime if MEMO:
            if not (entered and cur == pos) and _sbt_memo_failed[split_idx](
                memo_addr, len(input), cur
            ):
                failed = True
                break
        var next = _sbt_walk[
            pattern=pattern,
            state_idx=body,
            num_slots=num_slots,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
            stop=split_idx,
        ](input, cur, slots, budget, memo_addr, stack_floor, end_at)
        if next < 0:
            comptime if not EXCL:
                # The exit cannot fail.
                if (FREE or budget >= 0) and not (entered and cur == pos):
                    break
            # Nor can the exit go on at this byte.
            comptime if MEMO:
                failed = True
                break
            _sbt_slots_store[KEPT, state.kept](slots, saved)
            return -1
        comptime if entered and MEMO:
            if cur == pos:
                mark_from = next
        cur = next
        budget -= 1
        comptime if not FREE:
            if budget < 0:
                _sbt_slots_store[KEPT, state.kept](slots, saved)
                return -1
    comptime if entered:
        if cur == pos and not failed:
            return -1
    var r = -1
    if not failed:
        r = _sbt_walk[
            pattern=pattern,
            state_idx=exit,
            num_slots=num_slots,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
            stop=stop,
        ](input, cur, slots, budget, memo_addr, stack_floor, end_at)
    comptime if MEMO:
        # Its passes once more, for the places to mark: each is marked once.
        if r < 0 and not (entered and cur == pos):
            var at = mark_from
            while True:
                _sbt_memo_mark[split_idx](memo_addr, len(input), at)
                if at >= cur or budget < 0:
                    break
                budget -= 1
                at = _sbt_walk[
                    pattern=pattern,
                    state_idx=body,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=split_idx,
                ](input, at, slots, budget, memo_addr, stack_floor, end_at)
                if at < 0:
                    break
    comptime if KEPT > 0:
        if r < 0:
            _sbt_slots_store[KEPT, state.kept](slots, saved)
    return r


def _sbt_lanes_from(nfa: NFA, first: Int, count: Int) -> Int:
    """Comptime: the first `i` such that the states `first + i` up to the
    end of the run (`count` states) accept no more than SBT_LANES_MAX_SETS
    different sets of two bytes or more."""
    var sets = List[SIMD[DType.uint8, BITMAP_WIDTH]]()
    var at = List[Int]()
    var last = -1
    var i = count
    while i > 0:
        i -= 1
        ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=first + i]
        var id = -2
        match st.kind:
            case .char:
                continue
            case .charset:
                id = st.charset_index
            case _:
                pass
        if last >= 0 and Raw(at.unsafe_ptr())[unsafe_offset=last] == id:
            continue
        last = -1
        for k in range(len(at)):
            if Raw(at.unsafe_ptr())[unsafe_offset=k] == id:
                last = k
        if last >= 0:
            continue
        var b = loop_body_bitmap(nfa, first + i)
        for k in range(len(sets)):
            if not Raw(sets.unsafe_ptr())[unsafe_offset=k].ne(b).reduce_or():
                last = k
        if last < 0:
            if len(sets) == SBT_LANES_MAX_SETS:
                return i + 1
            sets.append(b)
            at.append(id)
            last = len(sets) - 1
    return 0


struct _SbtLanes(Copyable, Movable):
    """What `_sbt_lanes_differ` compares one vector of a run with."""

    var want: SIMD[DType.uint8, 64]
    """The byte of a lane that accepts one byte only."""
    var exact: SIMD[DType.uint8, 64]
    """0xFF in those lanes."""
    var used: Int
    """How many classes the other lanes have."""
    var kind: Array[AccelKind, SBT_LANES_MAX_SETS]
    var t0: Array[_NibbleTable, SBT_LANES_MAX_SETS]
    var t1: Array[_NibbleTable, SBT_LANES_MAX_SETS]
    var lanes: Array[SIMD[DType.uint8, 64], SBT_LANES_MAX_SETS]
    """0xFF in the lanes of each class."""

    def __init__(out self, sets: Pointer[Byte, _], width: Int):
        """Of the `width` sets, 32 bytes each, at `sets`."""
        self.want = SIMD[DType.uint8, 64](0)
        self.exact = SIMD[DType.uint8, 64](0)
        self.used = 0
        self.kind = Array[AccelKind, SBT_LANES_MAX_SETS](fill=AccelKind.shufti)
        self.t0 = Array[_NibbleTable, SBT_LANES_MAX_SETS](fill=_NibbleTable(0))
        self.t1 = Array[_NibbleTable, SBT_LANES_MAX_SETS](fill=_NibbleTable(0))
        self.lanes = Array[SIMD[DType.uint8, 64], SBT_LANES_MAX_SETS](
            fill=SIMD[DType.uint8, 64](0)
        )
        var known = List[SIMD[DType.uint8, 32]]()
        for i in range(width):
            var b = sets.unsafe_offset(32 * i).unsafe_load[width=32]()
            var one = _sbt_single_byte(b)
            if one >= 0:
                self.want[i] = UInt8(one)
                self.exact[i] = 0xFF
                continue
            var at = -1
            for k in range(len(known)):
                if not known[k].ne(b).reduce_or():
                    at = k
            if at < 0:
                at = len(known)
                known.append(b)
                var m = class_masks(bitcast[DType.uint64, 4](b))
                self.kind[at] = m[0]
                self.t0[at] = m[1]
                self.t1[at] = m[2]
            self.lanes[at][i] = 0xFF
        self.used = len(known)


def _sbt_lanes_at(runs: StringLiteral, off: Int, width: Int) -> _SbtLanes:
    """Comptime: `_SbtLanes` of the sets at `off` in the run tables."""
    return _SbtLanes(runs.ptr().unsafe_offset(off), width)


@always_inline
def _sbt_lanes_differ[
    origin: Origin,
    //,
    runs: StringLiteral,
    off: Int,
    count: Int,
](input: Span[Byte, origin], pos: Int) -> Bool:
    """Is one of the `count` bytes at `pos`, all inside the input, not in
    its set? The sets are the 32-byte bitmaps at `off` in `runs`: vectors
    of the native width or less, the last one overlapping the one before
    it, each lane against its one byte or its class."""
    comptime NATIVE = simd_width_of[DType.uint8]()
    comptime V = NATIVE if count >= NATIVE else (32 if count >= 32 else 16)
    comptime CHUNKS = (count + V - 1) // V
    comptime for c in range(CHUNKS):
        comptime at = min(c * V, count - V)
        comptime L = _sbt_lanes_at(runs, off + 32 * at, V)
        comptime want = L.want.slice[V]()
        comptime exact = L.exact.slice[V]()
        var v = (
            input.unsafe_ptr().unsafe_offset(pos + at).unsafe_load[width=V]()
        )
        var bad = (v ^ want) & exact
        comptime for k in range(L.used):
            comptime lanes = L.lanes[k].slice[V]()
            bad |= _class_hit[kind=L.kind[k], t0=L.t0[k], t1=L.t1[k]](v).select(
                SIMD[DType.uint8, V](0), lanes
            )
        if any_nonzero_lane(bad):
            return True
    return False


@always_inline
def _sbt_try_match[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
    memo_on: Bool = False,
    alone: Bool = False,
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
    lookaround (`sbt_saves_eagerly`): the walk may write a slot only on
    the way out of a successful match, and only where it still reads -1.
    A failed attempt leaves `slots` as it found them either way.

    A pattern with hidden slots (`NFA.hidden_slots`) walks a wider copy
    of `slots`, handed back at the end."""
    comptime HIDDEN = _SbtPlanOf[pattern].hidden
    comptime if HIDDEN > 0:
        var wide = Array[Int, num_slots + HIDDEN](fill=-1)
        for i in range(num_slots):
            wide[i] = slots[i]
        var r = _sbt_walk[
            pattern=pattern,
            state_idx=state_idx,
            num_slots=num_slots + HIDDEN,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
        ](
            input,
            pos,
            _slots_of(wide),
            budget,
            memo_addr,
            stack_floor,
            end_at,
        )
        for i in range(num_slots):
            slots[i] = wide[i]
        return r
    # No slots, no address: taking one would pin an empty array in the
    # caller's frame for a walk that never reads it.
    var at = _sbt_at(8)
    comptime if num_slots > 0:
        at = _slots_of(slots)
    var end = _sbt_walk[
        pattern=pattern,
        state_idx=state_idx,
        num_slots=num_slots,
        anchored_end=anchored_end,
        memo_on=memo_on,
        alone=alone,
    ](input, pos, at, budget, memo_addr, stack_floor, end_at)
    comptime if num_slots > 0 and _SbtSt[pattern, state_idx].info.commits:
        if end < 0:
            slots = Array[Int, num_slots](fill=-1)
    return end


@always_inline
def _sbt_no_room[
    origin: Origin, //, room: Int
](input: Span[Byte, origin], pos: Int) -> Bool:
    """Are there fewer than `room` (`SbtInfo.asks`) bytes left?"""
    comptime if room == 0:
        assert pos < len(input), "the chain has asked"
        return False
    elif room == 1:
        return pos >= len(input)
    else:
        return len(input) - pos < room


def _sbt_walk[
    origin: Origin,
    //,
    pattern: String,
    state_idx: Int,
    num_slots: Int,
    anchored_end: Bool = False,
    memo_on: Bool = False,
    alone: Bool = False,
    stop: Int = -1,
](
    input: Span[Byte, origin],
    pos: Int,
    slots: _Slots,
    mut budget: Int,
    memo_in: Int,
    floor_in: Int = 0,
    end_at: Int = -1,
) -> Int:
    """Compile-time specialized backtracking match.

    The capture slots are reached through `slots`, a pointer to the caller's
    `num_slots` Ints and not the `Array`: a `mut Array` argument of an
    out-of-line function is passed and returned BY VALUE, and every call that
    was not inlined copied all the slots in and all of them back out. Nor the
    address as an Int: where all of a walk is inlined, LLVM keeps the slots in
    registers until a match is there, which it cannot behind a cast.
    `heapbt_match` and the memo bitset (`memo_addr`) take addresses.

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
    to O(BUDGET) total operations regardless of nesting structure. Nobody asks
    for it, and no caller may, where no walk can become expensive
    (`SbtInfo.free`).

    `memo_in` is the address of the (state, pos) visited bitset the
    general-SPLIT branch consults when `memo_on` — 0, and untouched, on
    every other walk, which is all of them until one exhausts the budget
    (see `_sbt_run_memo`).

    `alone`: this walk needs no budget (`SbtInfo.free`), and no other of its
    kind comes behind it that would read what it learned, so it keeps no memo
    rows either. A walk of its own for one place in the code: with one call LLVM
    inlines all of it there.

    `stop` is a state at which the walk ends, with success: the SPLIT of
    the loop, or the end of the alternation, whose body or arm this is a
    walk of (`CH_LOOP`, `SbtChoices.join`).
    """
    comptime guard state_idx < 0 or state_idx != stop else:
        return pos
    comptime guard state_idx >= 0 else:
        return -1
    # Everything this function reads about its state at compile time
    # comes from the state's record of the per-state plan (`SbtInfo`, see
    # `sbt_state_plan`): the NFA rides behind the pattern string, so the
    # instantiation's symbol name carries the pattern and not a printed
    # NFA, and no read here takes the NFA as an operand — an interpreted
    # decl-level call pays for the size of what it is handed, and the
    # per-state reads this replaces took the whole NFA each (24 s of a
    # 53 s build at ~460 states).
    comptime state = _SbtSt[pattern, state_idx].info
    comptime kind = state.kind
    # (An `alone` walk hands on nothing that it does not read. That is a body
    # of its own then: one that two callers share is inlined in neither.)
    var memo_addr = 0 if alone else memo_in
    var stack_floor = 0 if alone else floor_in
    # Every state costs one unit (a chain pays for all of its states at once),
    # but only the states at which the walk decides something ask what is
    # left: between two of them lies a chain no longer than the pattern.
    budget -= state.due
    # The first state of a loop's body, come to from in front of the loop
    # (`stop` is another one's, or none): the loop begins with a pass.
    comptime around = _SbtSt[pattern, stop].info
    comptime LOOPS = around.inner if (
        around.valid
        and around.loops(anchored_end)
        and (around.out1 if around.greedy else around.out2) == state_idx
    ) else state.enters
    comptime FIRST = LOOPS if LOOPS < 0 or anchored_end else _sbt_free_loop[
        pattern, LOOPS
    ]()
    comptime guard FIRST < 0 else:
        return _sbt_general_loop[
            pattern=pattern,
            split_idx=FIRST,
            num_slots=num_slots,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
            stop=stop,
            entered=True,
        ](input, pos, slots, budget, memo_addr, stack_floor, end_at)
    comptime FREE = alone or state.free(anchored_end)
    comptime SPARES = alone or state.spares(anchored_end)
    comptime if kind == NFAStateKind.split and not SPARES:
        if budget < 0:
            return -1
    # Stack tracking is free for NFAs that cannot recurse without
    # bound: GUARD folds to False, `stack_floor` stays the constant
    # 0 its callers pass, and every check below compiles out.
    # `_SbtPlanOf` holds the depth plan: the same cache entries
    # `Regex._cyclic` / `Regex._sbt_plan` filled, so neither pass
    # re-runs per state instantiation (see `sbt_depth_plan`).
    comptime GUARD = _SbtPlanOf[
        pattern
    ].depth.pinned_guard if anchored_end else _SbtPlanOf[pattern].needs_guard
    # Where the check goes. General SPLITs are a feedback vertex set
    # of the call graph for every shape seen so far, so the check
    # normally lives in that one (already-recursive) branch and the
    # hot chain states — CHAR/CHARSET/SAVE, whose calls are in tail
    # position — keep the exact code they had. Checking every state
    # measured ~1.6x on recursion-heavy patterns, so the walker only
    # falls back to that when the analysis says the narrow placement
    # would leave a cycle unchecked.
    comptime GUARD_AT_SPLIT = GUARD and _SbtPlanOf[pattern].fvs
    comptime GUARD_AT_ENTRY = GUARD and not _SbtPlanOf[pattern].fvs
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
    # `not needs_guard` is a correctness gate: the counted form must not be
    # used in an NFA that recurses per input byte (`_sbt_counted_shape`).
    # The shape itself is the plan's (`SbtInfo.counted`, with `ok`
    # already False under a guard, and at a state that the plan's
    # reachability walk did not visit: no loop is always right).
    #
    # When the branch fires, every path of it returns, so nothing below
    # the guard — the kind dispatch — is elaborated for that state.
    comptime guard _SbtPlanOf[pattern].needs_guard or not state.counted.ok else:
        comptime counted = state.counted
        comptime clo = counted.lo
        comptime chi = counted.hi  # -1 = unbounded
        comptime cexit = counted.exit
        # The body copy's record: its kind, byte and (for a CHARSET)
        # bitmap, which reads all-zero / not negated for CHAR and ANY.
        comptime cbody = _SbtSt[pattern, counted.body].info
        comptime bkind = cbody.kind
        comptime bchar = cbody.char_value
        comptime bbits = cbody.cs_bitmap
        comptime bneg = cbody.cs_negated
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
            # The simple loop, floored at `min_pos`: the chain may not
            # hand back past its required copies.
            return _sbt_greedy_loop[
                pattern=pattern,
                body_idx=counted.body,
                exit_idx=cexit,
                num_slots=num_slots,
                anchored_end=anchored_end,
                memo_on=memo_on,
                alone=alone,
                row=state.loop_row,
                text=state.loop_text,
                again=state.loop_again,
                short=state.loop_round or 0 <= chi <= SBT_LOOP_NEAR,
                stop=stop,
            ](
                input,
                pos,
                min_pos,
                limit,
                slots,
                budget,
                memo_addr,
                stack_floor,
                end_at,
            )
        else:
            # Lazy: take the required copies, then try the exit after
            # each further copy — shortest count first, the mirror of
            # the greedy giveback and of the simple lazy loop.
            comptime exit_info = _SbtSt[pattern, cexit].info
            comptime lf = _sbt_loop_filter(
                exit_info.admits(anchored_end), _sbt_body_stops(cbody)
            )
            comptime EXIT_AT_END = not exit_info.valid or exit_info.has(
                CH_AT_END
            )
            var end = input_len
            comptime if anchored_end:
                if end_at >= 0:
                    end = end_at
                    if pos > end_at:
                        return -1
            var limit = end
            comptime if chi >= 0:
                if pos + chi < limit:
                    limit = pos + chi
            var cur = pos
            while cur < min_pos:
                if cur >= end or not _sbt_body_byte[bkind, bchar, bbits, bneg](
                    input.unsafe_get(cur)
                ):
                    return -1
                cur += 1
            comptime skip = lf.mode != SbtGiveback.all
            # No further than the last count can reach: the run may go on for
            # the rest of the input.
            var last = min(limit + 1, end)
            while True:
                comptime if skip:
                    cur = _sbt_lazy_next[lf.exit_bits, lf.stop_bits](
                        input, cur, last
                    )
                    if cur < 0:
                        return -1
                    # Past `limit` every remaining candidate was a body
                    # byte the exit cannot start on, so all of them are
                    # refuted at once; but at the end there is no byte.
                    if cur >= end:
                        comptime if EXIT_AT_END:
                            if limit != end:
                                return -1
                            cur = end
                        else:
                            return -1
                    if cur > limit:
                        return -1
                comptime if not FREE:
                    if budget < 0:
                        return -1
                var result = _sbt_walk[
                    pattern=pattern,
                    state_idx=cexit,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    cur,
                    slots,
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

    # A fixed run: `run_len` consuming states in a row, each stepping to
    # the next and none of them a counted chain's head (`SbtInfo.run_len`).
    # One instantiation per state is exact but costs LLVM more than
    # linearly once the chain is inlined into one function (28 s of a 70 s
    # build for `a{400}`: constraint elimination and instcombine over 400
    # nested bounds checks), so a long enough run (`SBT_RUN_MIN`,
    # `SBT_RUN_MIN_SETS`: its `run_kind` is set) is one loop over the
    # run's byte tests and then the state after it, in tail position like
    # the calls it replaces. The budget is charged what
    # the chain charged — one unit per state entered — and tested where
    # the chain could have conceded, so a walk gives up at the same point.
    comptime guard state.run_kind != SBT_RUN_LANES else:
        comptime RL = state.run_len
        if len(input) - pos < RL:
            return -1
        budget -= RL - 1
        if (not SPARES and budget < 0) or _sbt_lanes_differ[
            _SbtPlanOf[pattern].runs, state.run_off, RL
        ](input, pos):
            return -1
        return _sbt_walk[
            pattern=pattern,
            state_idx=state.run_exit,
            num_slots=num_slots,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
            stop=stop,
        ](
            input,
            pos + RL,
            slots,
            budget,
            memo_addr,
            stack_floor,
            end_at,
        )

    comptime guard state.run_kind == 0 else:
        comptime RL = state.run_len
        comptime RKIND = state.run_kind
        var lim = len(input) - pos
        if lim > RL:
            lim = RL
        var m = 0
        comptime if RKIND == SBT_RUN_LITERAL or (
            RKIND == SBT_RUN_UNIFORM
            and kind == NFAStateKind.char
            and state.char_value < 256
        ):
            # Bytes against bytes: eight at a time, the last (shorter)
            # stretch as one overlapping compare when the whole run is
            # there, and byte by byte only from the first chunk that
            # differs — the unrolled chain's compares were merged into
            # wide ones by LLVM, and a byte loop measured 1.7-1.8x
            # slower than that on a 25- and a 41-byte run.
            var ip = input.unsafe_ptr()
            var clean = True
            comptime if RKIND == SBT_RUN_LITERAL:
                comptime RUNS = _SbtPlanOf[pattern].runs
                var tp = RUNS.ptr().unsafe_offset(state.run_off)
                while m + 8 <= lim:
                    if (
                        ip.unsafe_offset(pos + m)
                        .unsafe_load[width=8]()
                        .ne(tp.unsafe_offset(m).unsafe_load[width=8]())
                        .reduce_or()
                    ):
                        clean = False
                        break
                    m += 8
                if clean and lim == RL and m < RL:
                    if not (
                        ip.unsafe_offset(pos + RL - 8)
                        .unsafe_load[width=8]()
                        .ne(tp.unsafe_offset(RL - 8).unsafe_load[width=8]())
                        .reduce_or()
                    ):
                        m = RL
                while (
                    m < lim and input.unsafe_get(pos + m) == tp[unsafe_offset=m]
                ):
                    m += 1
            else:
                comptime bv = UInt8(Int(state.char_value))
                var want = SIMD[DType.uint8, 8](bv)
                while m + 8 <= lim:
                    if (
                        ip.unsafe_offset(pos + m)
                        .unsafe_load[width=8]()
                        .ne(want)
                        .reduce_or()
                    ):
                        clean = False
                        break
                    m += 8
                if clean and lim == RL and m < RL:
                    if not (
                        ip.unsafe_offset(pos + RL - 8)
                        .unsafe_load[width=8]()
                        .ne(want)
                        .reduce_or()
                    ):
                        m = RL
                while m < lim and input.unsafe_get(pos + m) == bv:
                    m += 1
        elif RKIND == SBT_RUN_UNIFORM:
            while m < lim and _sbt_body_byte[
                kind, state.char_value, state.cs_bitmap, state.cs_negated
            ](input.unsafe_get(pos + m)):
                m += 1
        else:
            comptime RUNS = _SbtPlanOf[pattern].runs
            var tp = RUNS.ptr().unsafe_offset(state.run_off)
            while m < lim:
                var b = Int(input.unsafe_get(pos + m))
                if (
                    (tp[unsafe_offset=32 * m + (b >> 3)] >> UInt8(b & 7)) & 1
                ) == 0:
                    break
                m += 1
        if m < RL:
            # States 1..m were entered; state m refused its byte (or the
            # input ended).
            budget -= m
            return -1
        budget -= RL - 1
        comptime if not SPARES:
            if budget < 0:
                return -1
        return _sbt_walk[
            pattern=pattern,
            state_idx=state.run_exit,
            num_slots=num_slots,
            anchored_end=anchored_end,
            memo_on=memo_on,
            alone=alone,
            stop=stop,
        ](
            input,
            pos + RL,
            slots,
            budget,
            memo_addr,
            stack_floor,
            end_at,
        )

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

        case .cut:
            # The end of an atomic body: back to its ATOMIC state.
            return pos

        case .atomic:
            # Walk the body on its own, up to the CUT, and go on behind it
            # from where that ended. The body's other ways through went
            # with its frames, which is the whole point.
            comptime cut = _SbtSt[pattern, state.sub_start].info
            comptime SAVES = state.body_saves
            comptime KEPT = num_slots if SAVES else 0
            var saved = _sbt_slots_load[KEPT](slots)
            var end = _sbt_walk[
                pattern=pattern,
                state_idx=state.out1,
                num_slots=num_slots,
                anchored_end=False,
                memo_on=memo_on,
                alone=alone,
            ](input, pos, slots, budget, memo_addr, stack_floor, -1)
            if end < 0:
                return -1
            var r: Int
            comptime if cut.negated:
                # A join (`NFAState.join_state`): did the body consume?
                comptime join = _SbtSt[pattern, cut.out1].info
                if end == pos:
                    r = _sbt_walk[
                        pattern=pattern,
                        state_idx=join.out2,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        end,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                else:
                    r = _sbt_walk[
                        pattern=pattern,
                        state_idx=join.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        end,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
            else:
                r = _sbt_walk[
                    pattern=pattern,
                    state_idx=cut.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    end,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            if r < 0:
                # The body's captures go with the attempt (KEPT is 0, and
                # this nothing, when it has none).
                _sbt_slots_store[KEPT](slots, saved)
            return r

        case .char:
            if unlikely(_sbt_no_room[state.asks(anchored_end)](input, pos)):
                return -1
            # `likely`: in front of the match state LLVM makes a select of
            # this branch, and whoever goes on from the match's end then
            # waits for this byte's load.
            if likely(UInt32(input.unsafe_get(pos)) == state.char_value):
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos + 1,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            return -1

        case .any:
            if unlikely(_sbt_no_room[state.asks(anchored_end)](input, pos)):
                return -1
            if likely(input.unsafe_get(pos) != CHAR_NEWLINE):
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos + 1,
                    slots,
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
            comptime bitmap = state.cs_bitmap
            comptime negated = state.cs_negated
            if unlikely(_sbt_no_room[state.asks(anchored_end)](input, pos)):
                return -1
            var ch = UInt32(input.unsafe_get(pos))
            if _sbt_bitmap_check[bitmap](negated, ch):
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos + 1,
                    slots,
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
            comptime is_simple_loop = state.simple_loop
            comptime is_simple_lazy = state.simple_lazy
            comptime if is_simple_loop:
                # Greedy: scan forward consuming as many chars as possible,
                # then try the exit (out2) from rightmost to leftmost position.
                return _sbt_greedy_loop[
                    pattern=pattern,
                    body_idx=out1,
                    exit_idx=out2,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    row=state.loop_row,
                    text=state.loop_text,
                    again=state.loop_again,
                    short=state.loop_round,
                    stop=stop,
                    own=state.has(
                        CH_OWN_PINNED if anchored_end else CH_OWN_SEARCH
                    ),
                ](
                    input,
                    pos,
                    pos,
                    len(input),
                    slots,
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
                comptime body = _SbtSt[pattern, out2].info
                # Same analysis as the greedy giveback, run forwards: a
                # position whose byte the body eats and the exit cannot
                # start is a guaranteed exit failure, so the walker jumps
                # straight to the next byte that either starts the exit or
                # stops the body instead of calling the exit per byte.
                comptime exit_info = _SbtSt[pattern, out1].info
                comptime lf = _sbt_loop_filter(
                    exit_info.admits(anchored_end), _sbt_body_stops(body)
                )
                comptime skip = lf.mode != SbtGiveback.all
                comptime EXIT_AT_END = not exit_info.valid or exit_info.has(
                    CH_AT_END
                )
                var input_len = len(input)
                comptime if anchored_end:
                    if end_at >= 0:
                        input_len = end_at
                        # What came before may have gone past the pin (a
                        # reference, a longer arm). The skip below ends at
                        # it, and would take the walk back to it.
                        if pos > end_at:
                            return -1
                var cur = pos
                comptime ROW = state.loop_row if (
                    not (memo_on or alone)
                    and (state.loop_again or not anchored_end)
                ) else -1
                var row_addr = 0
                comptime TEXT = state.loop_text if ROW >= 0 else 0
                comptime if ROW >= 0:
                    # (Rows for a text: from the first long run that failed on.)
                    comptime if TEXT > 0:
                        if (
                            memo_addr != 0
                            and _sbt_at(_sbt_row_addr(memo_addr, 0))[
                                unsafe_offset=3
                            ]
                            >= 0
                        ):
                            row_addr = _sbt_text_row[TEXT](
                                memo_addr, slots, input
                            )
                    else:
                        if memo_addr != 0:
                            row_addr = _sbt_row_addr(memo_addr, ROW)
                    if row_addr != 0:
                        var known = _sbt_lazy_known(row_addr, pos)
                        if known == -1:
                            return -1
                        if known >= 0:
                            cur = known
                while True:
                    comptime if skip:
                        var next = _sbt_lazy_next[lf.exit_bits, lf.stop_bits](
                            input, cur, input_len
                        )
                        if next < 0:
                            break
                        cur = next
                        if cur >= input_len:
                            # No byte can start the exit and the body has
                            # nothing left to eat.
                            comptime if not EXIT_AT_END:
                                break
                    comptime if not FREE:
                        if budget < 0:
                            return -1
                    var result = _sbt_walk[
                        pattern=pattern,
                        state_idx=out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        cur,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if result >= 0:
                        comptime if ROW >= 0:
                            if row_addr != 0 and cur - pos >= SBT_LOOP_NEAR:
                                _sbt_row_set(row_addr, cur, pos, cur)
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
                            comptime bitmap = body.cs_bitmap
                            comptime negated = body.cs_negated
                            if not _sbt_bitmap_check[bitmap](
                                negated, UInt32(input.unsafe_get(cur))
                            ):
                                break
                            cur += 1
                        case _:
                            pass
                comptime if ROW >= 0:
                    comptime if TEXT > 0:
                        if (
                            row_addr == 0
                            and cur - pos >= SBT_LOOP_NEAR
                            and memo_addr != 0
                        ):
                            row_addr = _sbt_text_row[TEXT](
                                memo_addr, slots, input
                            )
                    if (
                        row_addr != 0
                        and cur - pos >= SBT_LOOP_NEAR
                        and (FREE or budget >= 0)
                    ):
                        _sbt_row_set(row_addr, cur, pos, -1)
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
                comptime if GUARD_AT_SPLIT and state.on_cycle:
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
                # `EXCL`: the next byte leaves at most one arm that can lead
                # to a match, so the other is never tried.
                comptime EXCL = state.exclusive(anchored_end)
                comptime LOOP = state.loops(anchored_end)
                comptime JOIN = state.join
                comptime arm1 = _SbtSt[pattern, out1].info
                comptime arm2 = _SbtSt[pattern, out2].info
                # The arms up to where they meet, one after the other.
                comptime TRIES = state.tries if SPARES and not memo_on else -1
                var take1 = True
                var take2 = True
                var end = len(input)
                comptime if anchored_end:
                    if end_at >= 0:
                        end = end_at
                # Pinned end: an arm that cannot consume the byte before the
                # end last is dead (see `sbt_last_bytes`).
                # (Where each arm has one way, trying it costs as much.)
                comptime if anchored_end and not (
                    EXCL or LOOP or JOIN >= 0 or TRIES >= 0
                ):
                    # An absent arm reads the all-zero record (not
                    # prunable).
                    comptime p1 = arm1.lb_prunable
                    comptime p2 = arm2.lb_prunable
                    comptime if p1 or p2:
                        comptime if p1:
                            take1 = _sbt_arm_admits[
                                ne=arm1.lb_ne, ep=arm1.lb_ep
                            ](input, end, pos)
                        comptime if p2:
                            take2 = _sbt_arm_admits[
                                ne=arm2.lb_ne, ep=arm2.lb_ep
                            ](input, end, pos)
                # First-byte test of the two arms: one that cannot go on at
                # the byte the input holds here would fail after a call, a
                # budget unit and — through a group — a slot written and put
                # back. An alternation of N words tried N arms that way to
                # reach its last one. With EXCL one test is the decision.
                comptime A1 = arm1.admits(anchored_end)
                comptime A2 = arm2.admits(anchored_end)
                # A second arm that is the rest of a chain tests its own.
                comptime TEST2 = not EXCL and not (
                    arm2.kind == NFAStateKind.split
                    and not (arm2.simple_loop or arm2.simple_lazy)
                )
                comptime P1 = A1.reduce_and() != 0xFF
                comptime P2 = TEST2 and A2.reduce_and() != 0xFF
                comptime if LOOP:
                    return _sbt_general_loop[
                        pattern=pattern,
                        split_idx=state_idx,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                        entered=False,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                comptime if memo_on:
                    if _sbt_memo_failed[state_idx](memo_addr, len(input), pos):
                        return -1
                comptime ARMS = _sbt_byte_arms[
                    pattern, state_idx, JOIN
                ]() if JOIN >= 0 else String()
                comptime TABLE = ARMS.byte_length() >= SBT_ARMS_MIN * (
                    1 + BITMAP_WIDTH
                )
                comptime if TABLE:
                    pass
                elif P1 or P2 or EXCL:
                    if pos < end:
                        var b0 = input.unsafe_get(pos)
                        comptime if P1:
                            take1 = take1 and _sbt_first_byte_test[
                                A1, _sbt_single_byte(A1)
                            ](b0)
                        comptime if P2:
                            take2 = take2 and _sbt_first_byte_test[
                                A2, _sbt_single_byte(A2)
                            ](b0)
                    else:
                        take1 = take1 and comptime (arm1.has(CH_AT_END))
                        comptime if TEST2:
                            take2 = take2 and comptime (arm2.has(CH_AT_END))
                comptime if TRIES >= 0:
                    # Each arm has one way to where they meet. One call of what
                    # is behind it, so that all of it is inlined.
                    comptime KEPT = num_slots if state.has(CH_SAVES) else 0
                    var saved = _sbt_slots_load[KEPT, state.kept](slots)
                    while True:
                        var at = -1
                        if take1:
                            at = _sbt_walk[
                                pattern=pattern,
                                state_idx=out1,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                alone=alone,
                                stop=TRIES,
                            ](
                                input,
                                pos,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                        elif take2:
                            at = _sbt_walk[
                                pattern=pattern,
                                state_idx=out2,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                alone=alone,
                                stop=TRIES,
                            ](
                                input,
                                pos,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                        if at >= 0:
                            at = _sbt_walk[
                                pattern=pattern,
                                state_idx=TRIES,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                alone=alone,
                                stop=stop,
                            ](
                                input,
                                at,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                            if likely(at >= 0):
                                return at
                            comptime if KEPT > 0:
                                _sbt_slots_store[KEPT, state.kept](slots, saved)
                        if not (take1 and take2):
                            return -1
                        take1 = False
                elif JOIN >= 0:
                    # The arms up to where they meet, and from there on once.
                    # Which arm it is depends on the next byte alone, or
                    # (without EXCL) what is behind them cannot fail.
                    comptime KEPT = num_slots if (
                        state.has(CH_SAVES) and not state.has(CH_COMMIT)
                    ) else 0
                    var saved = _sbt_slots_load[KEPT, state.kept](slots)
                    var at = -1
                    comptime if TABLE:
                        comptime table = static_bytes[_sbt_arm_table(ARMS)]()
                        budget -= 1
                        if pos < end:
                            var group = Int(
                                table.ptr()[
                                    unsafe_offset=Int(input.unsafe_get(pos))
                                ]
                            )
                            if likely(group != 255):
                                # No branch on the arm: one without a group
                                # writes to a place of its own.
                                var none = SIMD[DType.int64, 2](0)
                                var to = Int(slots) + 16 * (group - 1)
                                if group == 0:
                                    to = Int(Pointer(to=none))
                                var sl = _sbt_at(to)
                                sl[unsafe_offset=0] = pos
                                sl[unsafe_offset=1] = pos + 1
                                at = pos + 1
                    else:
                        if take1:
                            at = _sbt_walk[
                                pattern=pattern,
                                state_idx=out1,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                memo_on=memo_on,
                                alone=alone,
                                stop=JOIN,
                            ](
                                input,
                                pos,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                            comptime if not EXCL:
                                take2 = (
                                    take2 and at < 0 and (SPARES or budget >= 0)
                                )
                        if not take1 if EXCL else take2:
                            at = _sbt_walk[
                                pattern=pattern,
                                state_idx=out2,
                                num_slots=num_slots,
                                anchored_end=anchored_end,
                                memo_on=memo_on,
                                alone=alone,
                                stop=JOIN,
                            ](
                                input,
                                pos,
                                slots,
                                budget,
                                memo_addr,
                                stack_floor,
                                end_at,
                            )
                    if at < 0:
                        comptime if memo_on:
                            _sbt_memo_mark[state_idx](
                                memo_addr, len(input), pos
                            )
                        return -1
                    var r = _sbt_walk[
                        pattern=pattern,
                        state_idx=JOIN,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        at,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    comptime if KEPT > 0:
                        if r < 0:
                            _sbt_slots_store[KEPT, state.kept](slots, saved)
                    comptime if memo_on:
                        if r < 0:
                            _sbt_memo_mark[state_idx](
                                memo_addr, len(input), pos
                            )
                    return r
                comptime if EXCL and memo_on:
                    take2 = not take1
                elif EXCL:
                    if take1:
                        return _sbt_walk[
                            pattern=pattern,
                            state_idx=out1,
                            num_slots=num_slots,
                            anchored_end=anchored_end,
                            memo_on=memo_on,
                            alone=alone,
                            stop=stop,
                        ](
                            input,
                            pos,
                            slots,
                            budget,
                            memo_addr,
                            stack_floor,
                            end_at,
                        )
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=out2,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                var result = -1
                if take1:
                    result = _sbt_walk[
                        pattern=pattern,
                        state_idx=out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                if result >= 0:
                    return result
                comptime if not SPARES:
                    if budget < 0:
                        return -1
                comptime if memo_on:
                    if take2:
                        result = _sbt_walk[
                            pattern=pattern,
                            state_idx=out2,
                            num_slots=num_slots,
                            anchored_end=anchored_end,
                            memo_on=memo_on,
                            alone=alone,
                            stop=stop,
                        ](
                            input,
                            pos,
                            slots,
                            budget,
                            memo_addr,
                            stack_floor,
                            end_at,
                        )
                    if result < 0:
                        _sbt_memo_mark[state_idx](memo_addr, len(input), pos)
                    return result
                else:
                    if not take2:
                        return -1
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=out2,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )

        case .save:
            comptime slot = state.save_slot
            comptime EAGER = state.save_in
            comptime HIDDEN_SLOT = state.backref_group
            comptime if HIDDEN_SLOT >= 0:
                # Closing a group that is read from inside itself: its
                # start comes out of the hidden slot, in one step with
                # the end (see `NFA.hidden_slots`).
                var sl = slots
                var old_start = sl[unsafe_offset=slot - 1]
                var old_end = sl[unsafe_offset=slot]
                sl[unsafe_offset=slot - 1] = sl[unsafe_offset=HIDDEN_SLOT]
                sl[unsafe_offset=slot] = pos
                var result = _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
                if result < 0:
                    sl[unsafe_offset=slot - 1] = old_start
                    sl[unsafe_offset=slot] = old_end
                return result
            elif slot >= 0 and (state.has(CH_COMMIT) or state.fresh):
                # Nothing else will be tried once the walk has come here, or
                # what is tried writes the slot again: so nobody needs the old
                # value. `_sbt_try_match` clears the slots of a failed attempt.
                slots[unsafe_offset=slot] = pos
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            elif slot >= 0 and EAGER:
                # A BACKREF or a lookaround reads the slots while the walk
                # is still running, or a loop's body or an arm is walked on
                # its own, and the write of the last one has to win: so the
                # slot is written before the continuation and put back if it
                # fails.
                var sl = slots
                var old_val = sl[unsafe_offset=slot]
                sl[unsafe_offset=slot] = pos
                var result = _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos,
                    slots,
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
                var sl = slots
                comptime if state.save_once:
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
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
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
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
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
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos,
                    slots,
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
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos,
                    slots,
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
            var sub_slots = _sbt_slots_load[num_slots](slots)
            var sub_addr = _slots_of(sub_slots)
            comptime if kind == NFAStateKind.lookahead:
                var sub_result = _sbt_walk[
                    pattern=pattern,
                    state_idx=state.sub_start,
                    num_slots=num_slots,
                    anchored_end=False,
                    memo_on=memo_on,
                    alone=alone,
                ](input, pos, sub_addr, budget, memo_addr, stack_floor, end_at)
                matched = sub_result >= 0
            elif state.lookbehind_len == state.lookbehind_max:
                comptime lb_len = state.lookbehind_len
                if pos >= lb_len:
                    var sub_result = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.sub_start,
                        num_slots=num_slots,
                        anchored_end=False,
                        memo_on=memo_on,
                        alone=alone,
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
            else:
                # Several widths: each start in turn, the longest first
                # (Perl's order; it decides the captures only), with the
                # body pinned to end here, because its first match may
                # end elsewhere. A failed start leaves the copy as it was.
                var sub_pos = max(pos - state.lookbehind_max, 0)
                comptime body = _SbtSt[pattern, state.sub_start].info
                comptime if body.lb_prunable:
                    # The byte before us is not one the body can end with:
                    # only an empty body is left to try.
                    if pos > 0 and not _sbt_arm_admits[ne=body.lb_ne, ep=False](
                        input, pos, pos - 1
                    ):
                        sub_pos = pos
                while sub_pos <= pos - state.lookbehind_len and (
                    FREE or budget >= 0
                ):
                    var sub_result = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.sub_start,
                        num_slots=num_slots,
                        anchored_end=True,
                        memo_on=memo_on,
                        alone=alone,
                    ](
                        input,
                        sub_pos,
                        sub_addr,
                        budget,
                        memo_addr,
                        stack_floor,
                        pos,
                    )
                    if sub_result >= 0:
                        matched = True
                        break
                    sub_pos += 1
            comptime if state.negated:
                _sbt_slots_alive[num_slots](sub_slots)
                if not matched:
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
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
                    var saved_slots = _sbt_slots_load[num_slots](slots)
                    _sbt_slots_store[num_slots](slots, sub_slots)
                    var cont = _sbt_walk[
                        pattern=pattern,
                        state_idx=state.out1,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                    if cont < 0:
                        _sbt_slots_store[num_slots](slots, saved_slots)
                    return cont
                return -1

        case .backref:
            comptime group = state.backref_group
            comptime slot_start = 2 * group - 2
            comptime slot_end = 2 * group - 1
            var sl = slots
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
            comptime if state.negated:
                # A join behind the reference: which way on depends on
                # whether it consumed anything (`NFAState.join_state`).
                comptime join = _SbtSt[pattern, state.out1].info
                if ref_len == 0:
                    return _sbt_walk[
                        pattern=pattern,
                        state_idx=join.out2,
                        num_slots=num_slots,
                        anchored_end=anchored_end,
                        memo_on=memo_on,
                        alone=alone,
                        stop=stop,
                    ](
                        input,
                        pos,
                        slots,
                        budget,
                        memo_addr,
                        stack_floor,
                        end_at,
                    )
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=join.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos + ref_len,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
            else:
                return _sbt_walk[
                    pattern=pattern,
                    state_idx=state.out1,
                    num_slots=num_slots,
                    anchored_end=anchored_end,
                    memo_on=memo_on,
                    alone=alone,
                    stop=stop,
                ](
                    input,
                    pos + ref_len,
                    slots,
                    budget,
                    memo_addr,
                    stack_floor,
                    end_at,
                )
