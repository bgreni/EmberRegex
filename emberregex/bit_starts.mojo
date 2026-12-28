"""Where a match can begin, for 48 bytes and more at once: the pattern walked
backwards over bit masks.

A fingerprint tests the bytes at a few fixed offsets. It says little about
`\\d{1,3}\\.\\d{1,3}\\.\\d{1,3}` in a log full of numbers, and nothing about
`[a-z]+://`, whose parts have no fixed place. Here every byte set of the pattern
becomes a mask of a window of 64 bytes, and each state of the NFA the mask of
the places from which a match can go on: a state that takes a byte of C and
goes on to T has C & (T one byte further on), a choice is an OR, and a loop over
one set, which ends anywhere in a run, is one addition (the carry walks the run).
Some thirty operations on 64 bits do what the DFA does in 64 steps, and no step
waits for the byte before.

The masks have the first byte of the window in the highest bit, so that a carry
walks backwards in the text. What lies behind the window, and what has no place
in the plan (a loop over more than one set, states too far in, line anchors), is
taken to match: the answer is a filter. `build_bit_plan` is comptime; `bits_find` is made for one plan.
"""

from std.bit import count_leading_zeros
from std.math import max, min

from .class_runs import ByteSet, _B64, _hit, _mask64
from .constants import is_word_byte
from .fingerprint import _state_set, bits_prob
from .nfa import NFA, NFAStateKind
from .raw import Raw
from .simd_kernels import ByteBits, WORD_BITS, bits_count
from std.bit import bit_reverse
from std.sys.info import CompilationTarget

# Byte sets a plan tests; more of them are taken as "any byte".
comptime BIT_SETS = 7
# Operations: a pattern that comes to more is cut off further in front.
comptime BIT_OPS = 64
comptime BIT_MAX_STATES = 400
# How far in the walk goes, and the least it is cut to.
comptime BIT_DEPTH = 32
comptime BIT_DEPTH_MIN = 4
# A set inside another one that is as rare as this is taken for that one:
# `25[0-5]|2[0-4]\d|1?\d?\d` is `\d{1,3}`.
comptime BIT_WIDEN = 0.12
# Different sets a pattern may have.
comptime BIT_KINDS = 32
# Sets are alike if both together are at most so many times as common as the
# rarer one.
comptime BIT_ALIKE = 1.0 + 1.5
# Starts taken from a window of 64: those behind see too little of what
# follows them.
comptime BIT_STEP = 48

# A plan that stands alone lets at most so many positions through.
comptime BIT_MAX_DENSITY = 1.0 / 48
# ...and is made where so many of a text's bytes can begin a match.
comptime BIT_MIN_FIRST = 0.25
# The fewest bytes that one behind a fingerprint tests.
comptime BIT_MIN_STEPS = 5
# After so many bytes without a candidate the fingerprint is asked again: it
# reads a text without one ten times as fast.
comptime BIT_REST = 1024
# ...and where its candidate lies so close behind a match, the masks are.
comptime BIT_NEAR = 256

comptime _ONES = 0
"""The value that says nothing. The others are numbered from 1."""


struct BitPlan(Copyable, Movable, TrivialRegisterPassable):
    """The operations, in order. No pointers inside."""

    var valid: Bool
    var n: Int
    """Values: `_ONES`, and one for each operation."""
    var root: Int
    """The value of the pattern's start."""
    var k: Int
    var sets: SIMD[DType.uint64, 32]
    """The `k` byte sets, four words each."""
    var kind: SIMD[DType.uint8, 64]
    """`_STEP` and so on, below; `a` is a value, and `b` a value, a set or the
    truth table of a word anchor."""
    var a: SIMD[DType.uint8, 64]
    var b: SIMD[DType.uint8, 64]
    var words: Bool
    """Some operation is a word anchor."""
    var density: Float64
    """Estimated starts per byte that pass."""
    var least: Int
    """The fewest bytes tested on the way to the end of the plan."""
    var fixed: Bool
    """Every part has its one place: no choice but the first one, between the
    branches of the pattern, which a fingerprint asks apart, and no loop."""

    def __init__(out self):
        self.valid = False
        self.n = 1
        self.root = _ONES
        self.k = 0
        self.sets = SIMD[DType.uint64, 32](0)
        self.kind = SIMD[DType.uint8, 64](0)
        self.a = self.kind
        self.b = self.kind
        self.words = False
        self.density = 1.0
        self.least = 0
        self.fixed = False

    @always_inline
    def set_at(self, i: Int) -> ByteBits:
        var v = ByteBits(0)
        for j in range(4):
            v[j] = self.sets[4 * i + j]
        return v


comptime _STEP = 1
"""A byte of the set, then `a`."""
comptime _LOOP = 2
"""One or more of them, then `a`."""
comptime _OR = 3
comptime _EDGE = 4
"""`a`, where the word anchor holds."""


struct _Builder(Movable):
    """Comptime scratch of `build_bit_plan`."""

    var plan: BitPlan
    var memo: List[Int]
    """Per state its value; -1 not asked, -2 being asked."""
    var set_of: List[Int]
    """Per consuming state its set, or -1 for "any byte"."""
    var prob: SIMD[DType.float64, 64]
    var steps: SIMD[DType.int32, 64]
    var full: Bool
    """There was no room for an operation."""

    def __init__(out self, n: Int):
        self.plan = BitPlan()
        self.memo = List[Int](fill=-1, length=n)
        self.set_of = List[Int](fill=-1, length=n)
        self.prob = SIMD[DType.float64, 64](1.0)
        self.steps = SIMD[DType.int32, 64](0)
        self.full = False

    def reset(mut self):
        for i in range(len(self.memo)):
            self.memo[i] = -1
        self.plan.n = 1
        self.plan.words = False
        self.full = False

    def op(
        mut self,
        kind: Int,
        a: Int,
        b: Int,
        prob: Float64,
        steps: Int,
    ) -> Int:
        """The value of an operation, a new one or the one it is already."""
        ref p = self.plan
        for i in range(1, p.n):
            if Int(p.kind[i]) == kind and Int(p.a[i]) == a and Int(p.b[i]) == b:
                return i
        if p.n >= BIT_OPS:
            self.full = True
            return _ONES
        var i = p.n
        p.kind[i] = UInt8(kind)
        p.a[i] = UInt8(a)
        p.b[i] = UInt8(b)
        p.n = i + 1
        self.prob[i] = min(prob, 1.0)
        self.steps[i] = Int32(steps)
        return i

    def either(mut self, a: Int, b: Int) -> Int:
        if a == b:
            return a
        if a == _ONES or b == _ONES:
            return _ONES
        return self.op(
            _OR,
            min(a, b),
            max(a, b),
            self.prob[a] + self.prob[b],
            Int(min(self.steps[a], self.steps[b])),
        )

    def take(mut self, nfa: NFA, s: Int, then: Int, loop: Bool) -> Int:
        """A byte that state `s` takes, or a run of them, and `then`."""
        var set = self.set_of[s]
        if set < 0:
            if then == _ONES or loop:
                return _ONES
            return self.op(
                _STEP,
                then,
                BIT_SETS,
                self.prob[then],
                0,
            )
        var c = bits_prob(self.plan.set_at(set))
        var p = c * self.prob[then]
        if loop:
            # As many starts as the run has bytes.
            p = min(c, p / max(1.0 - c, 0.05))
        return self.op(
            _LOOP if loop else _STEP,
            then,
            set,
            p,
            Int(self.steps[then]) + 1,
        )

    def loops(self, nfa: NFA, body: Int, s: Int) -> Bool:
        ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=body]
        return st.out1 == s and st.kind.is_consuming()

    def value(mut self, nfa: NFA, s: Int, depth: Int) -> Int:
        """Where a match can go on from state `s`."""
        if self.memo[s] >= 0:
            return self.memo[s]
        if self.memo[s] == -2 or depth <= 0 or self.full:
            return _ONES
        self.memo[s] = -2
        ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=s]
        var v = _ONES
        match st.kind:
            case .char | .charset | .any:
                v = self.take(
                    nfa, s, self.value(nfa, st.out1, depth - 1), False
                )
            case .`match`:
                pass
            case .save:
                v = self.value(nfa, st.out1, depth)
            case .split:
                # A loop over one set, whichever way it is entered.
                var body = st.out1
                var exit = st.out2
                if exit >= 0 and not self.loops(nfa, body, s):
                    body = exit
                    exit = st.out1
                if exit < 0:
                    v = self.value(nfa, body, depth)
                else:
                    v = self.value(nfa, exit, depth)
                    if self.loops(nfa, body, s):
                        v = self.either(v, self.take(nfa, body, v, True))
                    else:
                        v = self.either(v, self.value(nfa, body, depth))
            case .anchor:
                v = self.value(nfa, st.out1, depth)
                if st.anchor_type.is_word_kind():
                    self.plan.words = True
                    v = self.op(
                        _EDGE,
                        v,
                        st.anchor_type.word_table() & 15,
                        0.3 * self.prob[v],
                        Int(self.steps[v]),
                    )
            case _:
                # (A lookaround or a group looked back at: anything.)
                pass
        self.memo[s] = v
        return v


def build_bit_plan(nfa: NFA) -> BitPlan:
    """Comptime: the plan of a pattern, invalid if it says next to nothing."""
    var n = len(nfa.states)
    if n > BIT_MAX_STATES:
        return BitPlan()
    var b = _Builder(n)
    if not _choose_sets(nfa, b):
        return BitPlan()
    var depth = BIT_DEPTH
    while True:
        b.reset()
        b.plan.root = b.value(nfa, nfa.start, depth)
        if not b.full:
            break
        depth >>= 1
        if depth < BIT_DEPTH_MIN:
            return BitPlan()
    b.plan.density = b.prob[b.plan.root]
    b.plan.least = Int(b.steps[b.plan.root])
    b.plan.valid = b.plan.root != _ONES
    # Values without a choice or a loop, and choices of nothing but such ones;
    # the operands of a value come before it.
    var chains = UInt64(1) << UInt64(_ONES)
    var fixed = chains
    for i in range(1, b.plan.n):
        var kind = Int(b.plan.kind[i])
        var bit = UInt64(1) << UInt64(i)
        var a = UInt64(b.plan.a[i])
        if kind == _OR:
            if (fixed >> a) & (fixed >> UInt64(b.plan.b[i])) & 1 != 0:
                fixed |= bit
        elif kind != _LOOP and (chains >> a) & 1 != 0:
            chains |= bit
            fixed |= bit
    b.plan.fixed = (fixed >> UInt64(b.plan.root)) & 1 != 0
    return b.plan


def _choose_sets(nfa: NFA, mut b: _Builder) -> Bool:
    """The sets of the plan, BIT_SETS at most."""
    var n = len(nfa.states)
    var sets_l = List[ByteBits](unsafe_uninit_length=BIT_KINDS)
    var sets = Raw(sets_l.unsafe_ptr())
    var probs_l = List[Float64](unsafe_uninit_length=BIT_KINDS)
    var probs = Raw(probs_l.unsafe_ptr())
    # Per state its set; per set the one it became, or -1 for "any byte".
    var of = Raw(b.set_of.unsafe_ptr())
    var into_l = List[Int](unsafe_uninit_length=BIT_KINDS)
    var into = Raw(into_l.unsafe_ptr())
    var st = Raw(nfa.states.unsafe_ptr())
    var m = 0
    for s in range(n):
        if not st[unsafe_offset=s].kind.is_consuming():
            continue
        if m == BIT_KINDS:
            return False
        sets[unsafe_offset=m] = _state_set(nfa, s)
        var i = 0
        while (sets[unsafe_offset=i] ^ sets[unsafe_offset=m]).reduce_or() != 0:
            i += 1
        of[unsafe_offset=s] = i
        if i == m:
            probs[unsafe_offset=m] = bits_prob(sets[unsafe_offset=m])
            into[unsafe_offset=m] = m
            m += 1
    # One that holds another and is nearly as rare is taken for it. And if
    # there are too many, the two that are most alike become one (`[^ /]` and
    # `[^ @]`), or the one that says least is taken as any byte.
    var left = m
    while True:
        # `x` becomes a part of `y`.
        var x = -1
        var y = -1
        var dull = -1
        var alike = BIT_ALIKE
        for i in range(m):
            if into[unsafe_offset=i] != i:
                continue
            if dull < 0 or probs[unsafe_offset=i] > probs[unsafe_offset=dull]:
                dull = i
            for j in range(i):
                if into[unsafe_offset=j] != j:
                    continue
                var both = sets[unsafe_offset=i] | sets[unsafe_offset=j]
                var r = bits_prob(both)
                if r > BIT_WIDEN or (
                    (both ^ sets[unsafe_offset=i]).reduce_or() != 0
                    and (both ^ sets[unsafe_offset=j]).reduce_or() != 0
                ):
                    r = 1.0 + r / max(
                        min(probs[unsafe_offset=i], probs[unsafe_offset=j]),
                        1.0e-9,
                    )
                if r < alike:
                    alike = r
                    x = i
                    y = j
        if left <= BIT_SETS and alike > BIT_WIDEN:
            break
        if y < 0:
            x = dull
        else:
            sets[unsafe_offset=y] |= sets[unsafe_offset=x]
            probs[unsafe_offset=y] = bits_prob(sets[unsafe_offset=y])
        for i in range(m):
            if into[unsafe_offset=i] == x:
                into[unsafe_offset=i] = y
        left -= 1
    ref plan = b.plan
    for i in range(m):
        if into[unsafe_offset=i] == i:
            for j in range(4):
                plan.sets[4 * plan.k + j] = sets[unsafe_offset=i][j]
            probs[unsafe_offset=i] = Float64(plan.k)
            plan.k += 1
    for s in range(n):
        if of[unsafe_offset=s] >= 0:
            var i = into[unsafe_offset=of[unsafe_offset=s]]
            if i >= 0:
                i = Int(probs[unsafe_offset=i])
            of[unsafe_offset=s] = i
    return plan.k > 0


# --- Runtime ---


@always_inline
def _starts[P: BitPlan](v: _B64, prev: UInt64, shift: UInt64) -> UInt64:
    """The starts of a window, the first byte in the highest bit. `prev`: 1 if
    the byte in front of it is a word byte. `shift`: how many bytes of `v` lie
    in front of it; as many are missing behind."""

    @always_inline
    def mask[S: ByteSet]() {imm v, imm shift} -> UInt64:
        comptime if CompilationTarget.has_neon():
            return bit_reverse(_mask64(_hit[S](v))) << shift
        else:
            return _mask64(_hit[S](v)) << shift

    var sets = Array[UInt64, BIT_SETS + 1](uninitialized=True)
    comptime for i in range(P.k):
        sets.unsafe_get(i) = mask[ByteSet(P.set_at(i), 255)]()
    sets.unsafe_get(BIT_SETS) = UInt64.max
    var word = UInt64(0)
    comptime if P.words:
        word = mask[ByteSet(WORD_BITS, 255)]()
    var before = (word >> 1) | (prev << 63)
    var val = Array[UInt64, 64](uninitialized=True)
    val.unsafe_get(0) = UInt64.max
    comptime for i in range(1, P.n):
        comptime kind = Int(P.kind[i])
        comptime b = Int(P.b[i])
        var a = val.unsafe_get(Int(P.a[i]))
        comptime if kind == _OR:
            val.unsafe_get(i) = a | val.unsafe_get(b)
        elif kind == _EDGE:
            var at = UInt64(0)
            comptime if b & 1 != 0:
                at |= ~before & ~word
            comptime if b & 2 != 0:
                at |= ~before & word
            comptime if b & 4 != 0:
                at |= before & ~word
            comptime if b & 8 != 0:
                at |= before & word
            val.unsafe_get(i) = a & at
        else:
            var c = sets.unsafe_get(b)
            # The value a byte further on; behind the window: yes.
            var x = c & ((a << 1) | 1)
            comptime if kind == _LOOP:
                x = (((x + c) ^ c) | x) & c
            val.unsafe_get(i) = x
    return val.unsafe_get(P.root)


@no_inline
def bits_find[
    P: BitPlan
](input: Span[Byte, _], start: Int, look: Int = Int.max) -> Int:
    """The first position >= `start` where a match may begin, or -1; or
    `-2 - pos` when the first `look` bytes had none and nothing begins before
    `pos`. The input has 64 bytes or more."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    assert n >= 64, "no window"
    var base = start
    # (`look` may be `Int.max`: a length is compared, not a position.)
    while base < n:
        if base - start >= look:
            return -2 - base
        var at = min(base, n - 64)
        var v = p.unsafe_offset(at).unsafe_load[width=64]()
        comptime if not CompilationTarget.has_neon():
            v = v.reversed()
        var prev = UInt64(0)
        comptime if P.words:
            prev = UInt64(
                Int(base > 0 and is_word_byte(p[unsafe_offset=base - 1]))
            )
        var hits = _starts[P](v, prev, UInt64(base - at)) >> UInt64(
            64 - BIT_STEP
        )
        if hits != 0:
            return base + Int(count_leading_zeros(hits)) - (64 - BIT_STEP)
        base += BIT_STEP
    return -1
