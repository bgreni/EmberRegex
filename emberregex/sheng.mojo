"""Sheng: DFA execution via SIMD byte shuffle (Hyperscan's small-DFA engine).

For DFAs with fewer than SHENG_STATE_CAP states, the current state lives in
a SIMD register and every transition is one dynamic byte shuffle:

    state_vec = shuffle(masks[input_byte], state_vec)

`masks` is a 256 x CAP-byte table (masks[b][s] = next state from s on byte
b) built at compile time from the eager DFA's transition table, so it
materializes as constant data. The per-byte dependency chain is a single
shuffle instead of a table load through computed addressing, which is what
makes this faster than the table walk on dense-transition automata.

CAP is a per-DFA choice, not a platform vector width. AArch64 `tbl` takes
a 1-, 2- or 4-register table operand, so one instruction can address 16,
32 or 64 entries; `sheng_cap_for` picks the narrowest tier that holds the
DFA (plus one lane reserved for the dead state). The tiers are not equally
priced — measured on M-series, a dependent 16- or 32-entry lookup costs
~0.53 ns and a 64-entry lookup ~1.14 ns, against ~2.0 ns for the eager
table walk. So widening is a win against the table walk at every tier but
a loss against a narrower tier, which is why a 6-state DFA must keep its
16-lane masks instead of riding the widest tier.

x86 pshufb has no multi-register form, so SHENG_STATE_CAP falls back to 16
there (HAS_WIDE_BYTE_SHUFFLE); selection additionally requires
HAS_FAST_BYTE_SHUFFLE, and other targets keep the eager table walk.

The walkers ARE the eager DFA walkers (static_dfa.mojo's
`_edfa_walk_impl` / `_edfa_full_match_impl` at a `cap` tier: start
contexts, EOL flags, acceleration, per-walk accel dispatch) — only the
transition mechanism differs. The one exception is an anchored full match on an
input too short to amortize the shuffle's fixed costs, which walks the
same mask table one scalar load per byte instead (`sheng_short_input`,
`_sheng_scalar_full_match`). Search-family verbs no longer walk per candidate
position: the leftmost-first DFA (static_lfdfa.mojo) runs one
unanchored `sheng_match_at` pass over its own table, so there is no
shuffle-engine search_forward here any more.
"""

from std.collections import Array
from std.memory import pack_bits
from std.sys import simd_width_of

from .raw import Raw, range
from .static_bytes import filled_string
from .static_dfa import (
    EDFA_EOL_AT_END,
    EagerDFA,
    _edfa_full_match_impl,
    _edfa_has_accel,
    edfa_match_at,
)
from .simd_kernels import HAS_WIDE_BYTE_SHUFFLE, NIBBLE_TABLE_SIZE

# Widest tbl tier this target can do in one instruction (see module
# docstring) — an algorithmic constant, NOT a platform vector width.
comptime SHENG_STATE_CAP = 64 if HAS_WIDE_BYTE_SHUFFLE else NIBBLE_TABLE_SIZE

# Flat 256 x cap mask table. Scalar element type matters: comptime
# Array[Int32/UInt8, n] parameters lower to shared constant data in
# the binary (like the eager DFA's table), whereas a comptime Array
# of SIMD vectors materializes (a whole-table copy) at each runtime use
# point — inside a walker that means per call, which made the first
# version of this engine ~100x slower than the table walk. The natural
# SIMD-element shape is equally fast if `materialize`d ONCE into an
# instance field and passed by reference, at the cost of the table per
# regex instance plus init plumbing; the flat constant needs neither.


def _sheng_lanes(d: EagerDFA) -> Int:
    """Comptime: lanes a shuffle table needs for this DFA — its states,
    plus lane `d.num_states` for the dead state when some transition
    dies. A leftmost-first table never dies (its restart threads stay
    live), so a 64-state one fits the 64-lane tier exactly."""
    var zero = SIMD[DType.int64, 256](0)
    for s in range(d.num_states):
        var row = (
            Pointer(to=d.table[s * 256])
            .unsafe_bitcast[Int64]()
            .unsafe_load[width=256]()
        )
        if row.lt(zero).reduce_or():
            return d.num_states + 1
    return d.num_states


def sheng_viable(d: EagerDFA) -> Bool:
    """Comptime: can this DFA run on the shuffle engine — do its states,
    and its dead lane if it has dead transitions, fit SHENG_STATE_CAP?"""
    return d.valid and _sheng_lanes(d) <= SHENG_STATE_CAP


def sheng_cap_for(d: EagerDFA, enabled: Bool) -> Int:
    """Comptime: narrowest tbl tier that holds this DFA plus its dead lane.

    A wider tier is never free (see module docstring), so a DFA only pays
    for the width it needs. Disabled patterns report the narrowest tier so
    their unused mask table stays 4 KB rather than 16 KB.

    Never reports a tier this target cannot do in one instruction: off
    NEON, SHENG_STATE_CAP is NIBBLE_TABLE_SIZE and so is every answer.
    """
    if not enabled or SHENG_STATE_CAP == NIBBLE_TABLE_SIZE:
        return NIBBLE_TABLE_SIZE
    var lanes = _sheng_lanes(d)
    if lanes <= NIBBLE_TABLE_SIZE:
        return NIBBLE_TABLE_SIZE
    if lanes <= 32:
        return 32
    return 64


def sheng_masks_str[cap: Int](d: EagerDFA, enabled: Bool) -> String:
    """Comptime: one shuffle mask per input byte, `cap` bytes each (lane
    s = next state), packed as one string (see static_bytes.mojo).

    Dead transitions (and all lanes past num_states) map to the dead
    state id `d.num_states`, which self-loops on every byte.
    """
    var dead = UInt8(d.num_states)
    var out = filled_string(256 * cap, dead)
    if not enabled:
        return out^
    var p = out.unsafe_ptr_mut()
    # The masks are the table transposed (byte-major). Most bytes have the
    # mask of the byte before them, so a mask is made cell by cell only where
    # some row changes (`new`, a bit per byte), and copied otherwise.
    comptime Half = SIMD[DType.int64, 128]
    var tp = Raw(d.table.unsafe_ptr())
    var new = SIMD[DType.uint64, 4](1, 0, 0, 0)
    for s in range(d.num_states):
        var row = tp.p.unsafe_offset(s * 256).unsafe_bitcast[Int64]()
        # The rows' places 0..127 against 1..128, and 127..254 against
        # 128..255.
        var lo = row.unsafe_load[width=128]().ne(
            row.unsafe_offset(1).unsafe_load[width=128]()
        )
        var hi = (
            row.unsafe_offset(127)
            .unsafe_load[width=128]()
            .ne(row.unsafe_offset(128).unsafe_load[width=128]())
        )
        var l = pack_bits[dtype=DType.uint64, width=2](lo)
        var h = pack_bits[dtype=DType.uint64, width=2](hi)
        new |= SIMD[DType.uint64, 4](
            l[0] << 1, (l[1] << 1) | (l[0] >> 63), h[0], h[1]
        )
    var fresh = UInt64(0)
    for b in range(256):
        if b & 63 == 0:
            fresh = new[b >> 6]
        var at = b * cap
        if fresh & 1 != 0:
            for s in range(d.num_states):
                var t = tp[unsafe_offset=s * 256 + b]
                if t >= 0:
                    p[unsafe_offset=at + s] = UInt8(t)
        else:
            for k in range(0, cap, 16):
                var to = p.unsafe_offset(at + k)
                to.unsafe_store(to.unsafe_offset(-cap).unsafe_load[width=16]())
        fresh >>= 1
    return out^


def sheng_short_input(cap: Int) -> Int:
    """Comptime: input length below which an anchored full match walks the
    mask table scalar-wise (`_sheng_scalar_full_match`) instead of
    shuffling. 0 disables the scalar lane for that tier.

    Per tier, because the tiers are not equally priced. One `tbl4` step
    loads 64 bytes of mask, one `tbl2` loads 32 and one `tbl` loads 16,
    against one byte for the scalar walk — so the wider the tier, the
    longer the input has to be before the shuffle's throughput pays for
    its fixed costs.

    Measured with `match` over 8 rotating inputs per length (so the calls
    cannot CSE), ns/op, shuffle vs scalar:

    | len | 6 states (16) | 19 states (32) | 34 states (64) |
    | --- | --- | --- | --- |
    |  3 | 1.72 / 1.97 | 2.38 / 2.11 | 2.11 / 1.97 |
    |  6 | 2.46 / 2.71 | 3.17 / 2.91 | 3.08 / 2.71 |
    |  9 | 3.20 / 3.53 | 3.97 / 3.80 | 4.74 / 3.54 |
    | 12 | 3.95 / 4.69 | 4.76 / 5.03 | 6.70 / 4.69 |
    | 15 | 4.68 / 6.00 | 5.55 / 6.46 | 9.01 / 6.03 |

    So the 16-lane tier never wants the scalar walk (its shuffle is one
    load and one `tbl`), the 32-lane tier crosses over around 10 bytes,
    and the 64-lane tier is still ahead at 15 — the bound there is set at
    16 because that is where this was measured, not because it is the
    crossover.
    """
    if cap >= 64:
        return 16
    if cap >= 32:
        return 10
    return 0


@always_inline
def _sheng_scalar_full_match[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    cap: Int,
    masks: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin]) -> Bool:
    """The same anchored full match, walked one scalar load per byte.

    The mask table IS a DFA transition table — byte-major instead of
    state-major, `UInt8` instead of `Int32` — so a scalar walk over it
    needs no new constant data, just a different way of reading the table
    the shuffle already carries. (Calling `edfa_full_match` instead would
    have meant emitting the eager `num_states x 256` Int32 table
    alongside the masks for every Sheng pattern.)

    Why it exists: the shuffle's costs are not all per-byte. Entering it
    broadcasts the start state across the index register and leaving it
    extracts lane 0 back to a GPR, and at the 64-lane tier every step
    loads 64 bytes of mask (four vector loads) to feed one `tbl4`. Against
    that, the dead-state check is deferred by `_SHENG_DEAD_CHECK_STRIDE`
    bytes, so a two-byte input that dies on its first byte still shuffles
    both. On a long walk the per-byte dependency chain is all that matters
    and the shuffle wins; on a two-byte `match` the fixed costs are the
    whole measurement — `alternation_16_miss` went from 0.25 ns/op on the
    pre-Sheng table walk to 2.32 when its 34-state DFA moved onto
    Sheng-64.

    `sheng_short_input` holds the per-tier bound and the measurements it
    came from.
    """
    comptime dead = UInt8(d.num_states)
    var msk = masks.ptr()
    var flg = materialize[flags]()
    var cur = UInt8(d.start_at_0)
    var input_len = len(input)
    var pos = 0
    while pos < input_len:
        cur = msk[unsafe_offset=Int(input.unsafe_get(pos)) * cap + Int(cur)]
        if cur == dead:
            return False
        pos += 1
    comptime if d.any_eol_end:
        return (
            Int(cur) < d.num_match_states
            or (flg.unsafe_get(Int(cur)) & EDFA_EOL_AT_END) != 0
        )
    else:
        return Int(cur) < d.num_match_states


@always_inline
def sheng_full_match[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    cap: Int,
    masks: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin]) -> Bool:
    """Anchored full match (mirrors edfa_full_match).

    Three lanes, dispatched once per walk: an input too short to amortize
    the shuffle's fixed costs walks the mask table scalar-wise
    (`_sheng_scalar_full_match`), one too short for a vector chunk skips
    the acceleration checks, and the rest shuffle. The first bound is per
    tier and is 0 — no scalar lane, nothing emitted — at 16 lanes.
    """
    comptime short = sheng_short_input(cap)
    comptime if short > 0:
        if len(input) < short:
            return _sheng_scalar_full_match[
                d=d, cap=cap, masks=masks, flags=flags
            ](input)
    comptime if _edfa_has_accel(d):
        comptime W = simd_width_of[DType.uint8]()
        if len(input) >= W:
            return _edfa_full_match_impl[
                d=d, table=masks, flags=flags, accel=True, cap=cap
            ](input)
    return _edfa_full_match_impl[
        d=d, table=masks, flags=flags, accel=False, cap=cap
    ](input)


@always_inline
def sheng_match_at[
    origin: Origin,
    ns: Int,
    //,
    d: EagerDFA,
    cap: Int,
    masks: StringLiteral,
    flags: Array[UInt8, ns],
](input: Span[Byte, origin], start: Int) -> Int:
    """`edfa_match_at` on the shuffle engine."""
    return edfa_match_at[d=d, table=masks, flags=flags, cap=cap](input, start)
