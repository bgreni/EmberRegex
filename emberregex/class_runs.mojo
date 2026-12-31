"""Runs of one class: the search verbs of patterns that are one repeated
character class, `\\w+`, `[^,]{2,}`, `(\\S+)`, `\\b\\d{4}\\b`, `(?u)\\p{L}`,
`(?m)[ \\t]+$`.

Such a pattern needs no automaton. 64 bytes of text are classified at once
into a 64-bit mask, one bit per byte of the class, and the matches are the
runs of set bits in it: the start and the end of a run are two bit scans, and
the mask stays in a register from match to match (`RunCursor`), so a match
every five bytes costs a few cycles instead of a walk that starts and stops
at each. `count` does not look at the runs at all where the number of run
starts, a population count, is the answer (`count_runs`).

What a run turns into (`run_next`), for `C{lo,hi}` with the condition on the
text left and right of it that `\\b` or a `(?m)` line anchor asks for:

- `lo` and `hi` are applied to the length of the maximal run of `C`. That is
  leftmost-first matching: a class loop is one thread, so nothing is lost by
  looking at the whole run first.
- A condition never holds between two members of `C` (`ClassRuns`
  refuses the pattern otherwise), so with one on the left a match can only
  begin where a maximal run does, and with one on the right only end there.

UTF-8 mode (`RunPlan.wide`). The mask then marks every byte of the characters
that are in the class, and only of well-formed ones. A lead byte says a lot by
itself: for most of them all the characters behind it are in the class, or
none is, and one test of the lead byte decides (`RunPlan.full`). For the
others the block is asked once per DISTINCT lead byte in it, with the lead's
own 16-byte table over the second byte: a text is written in one or two
scripts, so that is one or two rounds. The rest, a three or four byte
character whose second byte does not decide either, is looked up in a two-level
bitmap, one at a time.
"""

from std.bit import count_leading_zeros, count_trailing_zeros, pop_count
from std.collections import Array
from std.math import iota
from std.memory import bitcast, pack_bits, unsafe_memcpy
from std.sys import simd_width_of
from std.sys.info import CompilationTarget
from std.sys.intrinsics import likely, llvm_intrinsic, unlikely

from .raw import Raw, max, min, ordinal, range
from .charset import BITMAP_WIDTH
from .constants import CHAR_NEWLINE, is_word_byte
from .fingerprint import bits_prob
from .flags import RegexFlags
from .nfa import NFA, RUN_TAIL_MAX, RunEdge, _leaf_points
from .simd_kernels import (
    AccelKind,
    HAS_FAST_BYTE_SHUFFLE,
    NIBBLE_TABLE_SIZE,
    _NibbleTable,
    _POW2_HI,
    _class_contains,
    _class_hit,
    ByteBits,
    WORD_BITS,
    bits_are_span,
    bits_between,
    bits_count,
    bits_of,
    class_masks,
    few_bytes,
    nibble_lookup,
)
from .optimize import PROBE_RANKS
from .simd_scan import any_nonzero_lane, simd_find_byte
from .static_bytes import filled_string
from .utf8 import (
    _utf8_decode_at,
    normalize_ranges,
    ucp_word_ranges,
    unicode_word_sides,
)

comptime _B64 = SIMD[DType.uint8, 64]
comptime _M64 = SIMD[DType.bool, 64]


enum SetForm:
    """The cheapest test for a set of bytes, per vector."""

    case few
    """1 to 3 members, or 1 to 3 bytes that are not: compares."""
    case span
    """One range, or all but one range: a subtraction and a compare."""
    case nibbles
    """Two table lookups or more (`_class_hit`)."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


struct ByteSet(Copyable, Movable, TrivialRegisterPassable):
    """A set of bytes in the form its test takes. No pointers inside."""

    var form: SetForm
    var out: Bool
    """`few` and `span` name the bytes that are not in the set."""
    var n: Int
    var few: SIMD[DType.uint8, 4]
    """The `n` bytes, or the first and the last of the range."""
    var kind: AccelKind
    var t0: _NibbleTable
    var t1: _NibbleTable

    def __init__(out self, set: ByteBits, top: Int):
        """Comptime. A complement is only used when it is one among all 256
        bytes (`top` 255)."""
        var masks = class_masks(set)
        self.kind = masks[0]
        self.t0 = masks[1]
        self.t1 = masks[2]
        self.form = SetForm.nibbles
        self.out = False
        self.n = bits_count(set)
        self.few = SIMD[DType.uint8, 4](0)
        var named = set
        var k = self.n
        if k == 0 or k == 256:
            return
        if k > 3 and not bits_are_span(named, k):
            if top != 255:
                return
            # The bytes that are not in the set instead.
            named = ~set
            k = 256 - k
            self.out = True
        if k <= 3:
            self.form = SetForm.few
            self.n = k
            self.few = few_bytes(named)
        elif bits_are_span(named, k):
            self.form = SetForm.span
            self.few[0] = few_bytes(named)[0]
            self.few[1] = self.few[0] + UInt8(k - 1)


comptime _NO_BYTES = ByteSet(ByteBits(0), 255)
comptime _HIGH_BYTES = ByteSet(bits_between(0x80, 0xFF), 255)


@fieldwise_init
struct RunPlan(Copyable, Movable, TrivialRegisterPassable):
    """A pattern as `ClassRuns` read it. Every field is a value without
    a pointer, so it can be a comptime parameter of the kernels here."""

    var valid: Bool
    var wide: Bool
    """The class holds characters above U+007F, in UTF-8 mode."""
    var lo: Int
    var hi: Int
    """-1: no upper bound. 0: an empty match in front of every byte of `low`
    with one of `before` behind it."""
    var left: RunEdge
    var right: RunEdge
    var low: ByteSet
    """The bytes of the class; when `wide`, the ASCII ones."""
    var full: ByteSet
    """Lead bytes behind which every character is in the class."""
    var some: ByteSet
    """Lead bytes behind which some are and some are not."""
    var longest: Int
    """The most bytes a character of the class has."""
    var first: ByteSet
    """Every byte that a character of the class can start with."""
    var rest: ByteSet
    """The bytes that are not in `low`."""
    var before: ByteSet
    """The bytes that satisfy the condition on the left."""
    var behind: ByteSet
    """Those that satisfy the one on the right. Neither is there for
    `RunEdge.word_u`."""
    var leaves_at: Int
    """Offset of the leaves in the tables."""
    var groups: Int
    """A class with few characters above U+007F has no tables. They are in so
    many groups, four at most, of characters that share all their bytes but
    the last..."""
    var group: SIMD[DType.uint8, 16]
    """...per group how many bytes a character has, and the shared ones..."""
    var ends: SIMD[DType.uint64, 4]
    """...and the last ones, bit k for 0x80 + k."""
    var lead: ByteSet
    """The bytes that begin the characters above U+007F."""
    var second: ByteSet
    """With tables: the second bytes of the characters that have three bytes
    or four; empty where that rules out little."""
    var outer: RunEdge
    """The condition in front of a `RunEdge.lead`."""
    var lead_by: Int
    """Which byte is the rarest at the beginning of a `RunEdge.lead`: `by` of
    `_next_pair`."""
    var front_at: Int
    """For a `RunEdge.lead` above U+007F, which has a plan of its own
    (`ClassRuns.front`), where that one's tables begin; else -1."""
    var whole_word: Bool
    """The class is every word character there is, so both ends of a maximal
    run are word edges by themselves."""
    var tail_n: Int
    """`C{lo,}` and then the `tail_n` bytes of `tail` (or of `tail_alt`), all
    of them in the class; 0 for the class alone."""
    var tail: SIMD[DType.uint8, RUN_TAIL_MAX]
    var tail_alt: SIMD[DType.uint8, RUN_TAIL_MAX]
    var boxed: Bool
    """A byte of `first`, `lo` or more bytes of the class, and a byte of
    `close`. `rest` has the bytes that end the class."""
    var close: ByteSet
    var inner: Int
    """`BoxShape.inner`."""
    var esc: Int
    """A byte outside the class that takes the next one with it, or -1."""
    var escaped: SIMD[DType.uint64, 4]
    """The bytes it can stand in front of, as a bitmap."""

    @always_inline
    def closed(self, edge: RunEdge) -> Bool:
        """The condition holds at each end of a maximal run."""
        match edge:
            case .free:
                return True
            case .word | .word_u:
                return self.whole_word
            case .line | .byte | .no_byte | .lead:
                return False

    @always_inline
    def by_byte(self) -> Bool:
        """Every match begins at, or behind, a byte that is looked for by
        itself: a newline, the `#` of `#\\w+`."""
        return self.left == RunEdge.line or (
            self.left == RunEdge.lead and self.front_at < 0
        )

    @always_inline
    def single(self) -> Bool:
        """One character, no conditions: a match per member."""
        return not (self.tail_n > 0 or self.boxed) and (
            self.lo == 1
            and (self.hi == 1 and self.left == RunEdge.free or self.hi == 0)
            and self.right == RunEdge.free
        )


# --- The wide class as tables ------------------------------------------------
#
# One string: ROWS2, 32 rows of 16 bytes, a row per 2-byte lead (lead & 31):
#   byte k has bit j set when the second byte 0x80 | j << 4 | k is in.
# ROWS3 / ROWS4, a pair of such rows per 3-byte lead (& 15) and 4-byte lead
#   (& 7): the second bytes behind which every character is in, then those
#   behind which only some are.
# PAGES, 272 bytes: cp >> 12 -> page. CELLS, 64 UInt16 per page: the leaf of
#   (cp >> 6) & 63. LEAVES, one UInt64 per leaf, a bit per character.

comptime _ROWS3 = 32 * 16
comptime _ROWS4 = _ROWS3 + 16 * 32
comptime _PAGES = _ROWS4 + 8 * 32
comptime _CELLS = _PAGES + 272
comptime _BLOCKS = 272 * 64
"""64-character blocks of the code space."""


struct _Blocks(Movable):
    """Comptime: a set of code points as one leaf number per block of 64
    (0 none, 1 all) and the leaves, a bit per code point."""

    var block: List[UInt16]
    var leaves: List[UInt64]

    def __init__(out self, ranges: List[Int]):
        """`ranges`: sorted, disjoint (lo, hi) pairs."""
        self.block = List[UInt16](unsafe_uninit_length=_BLOCKS)
        self.leaves = List[UInt64](capacity=len(ranges) + 2)
        self.leaves.append(0)
        self.leaves.append(~UInt64(0))
        var bp = Raw(self.block.unsafe_ptr())
        for i in range(0, _BLOCKS, 256):
            Pointer(to=bp[unsafe_offset=i]).unsafe_store(
                SIMD[DType.uint16, 256](0)
            )
        var rp = Raw(ranges.unsafe_ptr())
        # The block being filled and its members so far.
        var at = 0
        var word = UInt64(0)
        for r in range(0, len(ranges), 2):
            var lo = rp[unsafe_offset=r]
            var hi = rp[unsafe_offset=r + 1]
            while lo <= hi:
                var b = lo >> 6
                if b != at:
                    self._put(at, word)
                    at = b
                    word = 0
                if lo & 63 == 0 and hi - lo >= 63:
                    # Whole blocks.
                    var stop = (hi + 1) >> 6
                    bp = Raw(self.block.unsafe_ptr())
                    while b + 64 <= stop:
                        Pointer(to=bp[unsafe_offset=b]).unsafe_store(
                            SIMD[DType.uint16, 64](1)
                        )
                        b += 64
                    while b < stop:
                        Pointer(to=bp[unsafe_offset=b]).unsafe_store(UInt16(1))
                        b += 1
                    lo = b << 6
                    continue
                var last = min(hi, (b << 6) | 63)
                word |= (~UInt64(0) >> UInt64(63 - (last - lo))) << UInt64(
                    lo & 63
                )
                lo = last + 1
        self._put(at, word)

    def _put(mut self, at: Int, word: UInt64):
        if word == 0:
            return
        var id = 1
        if word != ~UInt64(0):
            id = len(self.leaves)
            self.leaves.append(word)
        Pointer(to=Raw(self.block.unsafe_ptr())[unsafe_offset=at]).unsafe_store(
            UInt16(id)
        )


@fieldwise_init
struct _LeadSets(Movable):
    """Comptime: what a lead byte says about the class (`RunPlan`), and the
    tables for the rest."""

    var full: ByteBits
    var some: ByteBits
    var second: ByteBits
    """The second bytes behind the leads of three bytes and four."""
    var tables: String


comptime _SECOND_MAX = 24
"""`RunPlan.second` has at most so many of the 64."""


def _lead_sets(blocks: _Blocks) -> _LeadSets:
    var bp = Raw(blocks.block.unsafe_ptr())
    comptime V = SIMD[DType.uint16, 64]
    comptime LOW16 = iota[DType.uint16, 64]().lt(16)
    comptime LOW32 = iota[DType.uint16, 64]().lt(32)

    # Pages that are not all or nothing get cells of their own.
    var pages = List[UInt8](unsafe_uninit_length=272)
    var pp = Raw(pages.unsafe_ptr())
    var own = List[Int]()
    for g in range(272):
        var v = Pointer(to=bp[unsafe_offset=g * 64]).unsafe_load[width=64]()
        var id = 0
        if v.ne(0).reduce_or():
            id = 1
            if v.ne(1).reduce_or():
                id = 2 + len(own)
                own.append(g)
        Pointer(to=pp[unsafe_offset=g]).unsafe_store(UInt8(id))

    comptime CELL = 128  # bytes of 64 cells
    var leaves_at = _CELLS + (2 + len(own)) * CELL
    var out = filled_string(leaves_at + 8 * len(blocks.leaves), 0)
    var p = out.unsafe_ptr_mut()
    for g in range(272):
        Pointer(to=p[unsafe_offset=_PAGES + g]).unsafe_store(
            pp[unsafe_offset=g]
        )
    Pointer(to=p[unsafe_offset=_CELLS + CELL]).unsafe_bitcast[
        UInt16
    ]().unsafe_store(V(1))
    for i in range(len(own)):
        Pointer(to=p[unsafe_offset=_CELLS + (2 + i) * CELL]).unsafe_bitcast[
            UInt16
        ]().unsafe_store(
            Pointer(to=bp[unsafe_offset=own[i] * 64]).unsafe_load[width=64]()
        )
    var lp = Raw(blocks.leaves.unsafe_ptr())
    for i in range(len(blocks.leaves)):
        Pointer(to=p[unsafe_offset=leaves_at + 8 * i]).unsafe_bitcast[
            UInt64
        ]().unsafe_store(lp[unsafe_offset=i])

    @always_inline
    def row(at: Int, members: UInt64) {mut p}:
        # Second byte 0x80 | j << 4 | k: bit j of byte k.
        for k in range(16):
            var m = members >> UInt64(k)
            var b = (
                (m & 1) | ((m >> 15) & 2) | ((m >> 30) & 4) | ((m >> 45) & 8)
            )
            Pointer(to=p[unsafe_offset=at + k]).unsafe_store(UInt8(b))

    var full = ByteBits(0)
    var some = ByteBits(0)
    var second = ByteBits(0)
    for lead in range(0xC2, 0xE0):
        var id = Int(bp[unsafe_offset=lead & 0x1F])
        if id == 1:
            full[3] |= UInt64(1) << UInt64(lead & 63)
        elif id > 1:
            some[3] |= UInt64(1) << UInt64(lead & 63)
            row((lead & 0x1F) * 16, lp[unsafe_offset=id])
    for lead in range(0xE0, 0xF5):
        # The blocks behind the lead byte, one per second byte; a page of
        # them each where the character has four bytes. `legal`: the second
        # bytes that can follow (no overlong form, no surrogate, nothing
        # above U+10FFFF).
        var all: SIMD[DType.bool, 64]
        var any: SIMD[DType.bool, 64]
        var legal = SIMD[DType.bool, 64](fill=True)
        var at: Int
        if lead < 0xF0:
            var v = Pointer(to=bp[unsafe_offset=(lead & 0xF) * 64]).unsafe_load[
                width=64
            ]()
            all = v.eq(1)
            any = v.ne(0)
            at = _ROWS3 + (lead & 0xF) * 32
            if lead == 0xE0:
                legal = ~LOW32
            elif lead == 0xED:
                legal = LOW32
        else:
            if lead == 0xF4:
                legal = LOW16
            elif lead == 0xF0:
                legal = ~LOW16
            var v = SIMD[DType.uint8, 64](0)
            var from_page = (lead & 7) * 64
            if lead == 0xF4:
                v = v.insert[offset=0](
                    Pointer(to=pp[unsafe_offset=from_page]).unsafe_load[
                        width=16
                    ]()
                )
            else:
                v = Pointer(to=pp[unsafe_offset=from_page]).unsafe_load[
                    width=64
                ]()
            all = v.eq(1)
            any = v.ne(0)
            at = _ROWS4 + (lead & 7) * 32
        all = all & legal
        any = any & legal
        if not any.reduce_or():
            continue
        second[2] |= UInt64(pack_bits(any))
        if not (all ^ legal).reduce_or():
            full[3] |= UInt64(1) << UInt64(lead & 63)
            continue
        some[3] |= UInt64(1) << UInt64(lead & 63)
        row(at, UInt64(pack_bits(all)))
        row(at + 16, UInt64(pack_bits(any & ~all)))
    return _LeadSets(full, some, second, out^)


# --- The plan ---------------------------------------------------------------


struct ClassRuns(Movable):
    """Comptime: `RunPlan` and, for a wide class, its tables."""

    var plan: RunPlan
    var front: RunPlan
    """The class of the first character where `plan.front_at` >= 0, or the
    plan as it was at first."""
    var tables: String

    def __init__(out self, nfa: NFA):
        """The plan of `nfa`'s pattern; not `valid` when it is not one
        repeated class or its conditions can hold inside a run. A search
        asks for `nfa.run.valid` as well."""
        var none = materialize[_NO_BYTES]()
        self.plan = RunPlan(
            valid=False,
            wide=False,
            lo=nfa.run.lo,
            hi=nfa.run.hi,
            left=nfa.run.left,
            right=nfa.run.right,
            low=none,
            full=none,
            some=none,
            longest=4,
            first=none,
            rest=none,
            before=none,
            behind=none,
            leaves_at=0,
            groups=0,
            group=SIMD[DType.uint8, 16](0),
            ends=SIMD[DType.uint64, 4](0),
            lead=none,
            second=none,
            outer=nfa.run.outer,
            lead_by=0,
            front_at=-1,
            whole_word=False,
            tail_n=nfa.run.tail_n,
            tail=nfa.run.tail,
            tail_alt=nfa.run.tail_alt,
            boxed=False,
            close=none,
            inner=nfa.run.inner,
            esc=-1,
            escaped=SIMD[DType.uint64, 4](0),
        )
        self.front = self.plan
        self.tables = String()
        if nfa.box.valid and HAS_FAST_BYTE_SHUFFLE:
            _box_plan(self.plan, nfa)
            return
        if not (nfa.run.valid or nfa.run.whole) or not HAS_FAST_BYTE_SHUFFLE:
            return
        var flags = RegexFlags(nfa.run.flags)
        var ranges = nfa.run.code_points(nfa)
        # The members below 0x80, or below 0x100 in byte mode.
        var top = 0x7F if flags.unicode() else 0xFF
        var low = ByteBits(0)
        var rp = Raw(ranges.unsafe_ptr())
        var n = len(ranges)
        for r in range(0, n, 2):
            low |= bits_between(
                rp[unsafe_offset=r], min(top, rp[unsafe_offset=r + 1])
            )
        var count = bits_count(low)
        var words = bits_count(low & WORD_BITS)
        var wide = flags.unicode() and n > 0 and rp[unsafe_offset=n - 1] > 0x7F
        if n == 0 or (count == 0 and not wide):
            return
        # (Positions in front of an ASCII character are never inside one.)
        if nfa.run.hi == 0 and wide:
            return
        var beside = nfa.run.left
        var before = ByteBits(0)
        if beside in (RunEdge.byte, RunEdge.no_byte, RunEdge.lead):
            var set = ByteBits(0)
            var prior = _leaf_points(
                nfa, nfa.run.prior, -2 - nfa.run.prior, nfa.run.flags
            )
            for r in range(0, len(prior), 2):
                if prior[r + 1] > top and beside != RunEdge.lead:
                    return
                set |= bits_between(prior[r], min(top, prior[r + 1]))
            if beside == RunEdge.no_byte:
                set = ~set
            if beside == RunEdge.lead:
                if _overlap(ranges, prior):
                    # `#[^ ]+` begins at the first `#` of a run.
                    return
                # `\b#` holds behind a word character, `\bv` where none is:
                # `_edge_open` answers for a first character of a word.
                match nfa.run.outer:
                    case .word:
                        if (set & ~WORD_BITS).reduce_or() != 0 or (
                            len(prior) > 0 and prior[len(prior) - 1] > top
                        ):
                            return
                    case .word_u:
                        if not _contained(
                            prior, normalize_ranges(ucp_word_ranges())
                        ):
                            return
                    case _:
                        pass
                if len(prior) > 0 and prior[len(prior) - 1] > top:
                    if not flags.unicode():
                        return
                    self.plan.front_at = 0
                    self.front.low = ByteSet(set, top)
                    self.tables = _wide_sets(self.front, prior, set)
            if self.plan.front_at < 0:
                if set.reduce_or() == 0:
                    return
                self.plan.before = ByteSet(set, 255)
                before = set
        if nfa.run.tail_n > 0:
            var tail = ByteBits(0)
            for i in range(nfa.run.tail_n):
                tail |= bits_of(
                    [Int(nfa.run.tail[i]), Int(nfa.run.tail_alt[i])]
                )
            if wide or (tail & ~low).reduce_or() != 0:
                return

        # Neither condition may hold between two members.
        for edge in [self.plan.left, self.plan.right]:
            match edge:
                case .free | .byte | .no_byte | .lead:
                    pass
                case .line:
                    if (low[0] >> UInt64(CHAR_NEWLINE)) & 1 != 0:
                        return
                case .word:
                    if wide or words != count:
                        return
                    self.plan.whole_word = words == 63
                case .word_u:
                    var all = normalize_ranges(ucp_word_ranges())
                    if not _contained(ranges, all):
                        return
                    self.plan.whole_word = _contained(all, ranges)
        self.plan.low = ByteSet(low, top)
        self.plan.first = self.plan.low
        if self.plan.before.n == 0:
            self.plan.before = _edge_set(self.plan.left)
        self.plan.behind = _edge_set(self.plan.right)
        if beside == RunEdge.lead and not (
            wide
            or self.plan.front_at >= 0
            # The token lane is ahead where one of several bytes is common.
            or self.plan.before.n == 1
            and not self.plan.before.out
        ):
            return
        if beside == RunEdge.lead:
            var share = bits_prob(before)
            if nfa.run.outer == RunEdge.line:
                if share > bits_prob(bits_of([Int(CHAR_NEWLINE)])):
                    self.plan.lead_by = -1
            elif count == 0 or not wide and bits_prob(low) < share:
                # (A script is there or it is not.)
                self.plan.lead_by = 1
        self.plan.wide = wide
        self.plan.valid = True
        self.plan.rest = ByteSet(~low, 255)
        if not wide:
            return
        var own = _wide_sets(self.plan, ranges, low)
        if self.plan.front_at >= 0:
            self.plan.front_at = own.byte_length()
        var both = own + self.tables
        self.tables = both^


def _wide_sets(mut plan: RunPlan, ranges: List[Int], low: ByteBits) -> String:
    """Comptime: what `plan` needs to know of a class that goes above U+007F,
    `low` being its ASCII members, and its tables."""
    if _few_groups(plan, ranges):
        var lead = ByteBits(0)
        plan.longest = 0
        for g in range(plan.groups):
            lead |= bits_of([Int(plan.group[4 * g + 1])])
            plan.longest = max(plan.longest, Int(plan.group[4 * g]))
        plan.lead = ByteSet(lead, 0)
        plan.first = ByteSet(low | lead, 255)
        return String()
    var blocks = _Blocks(ranges)
    var sets = _lead_sets(blocks)
    plan.full = ByteSet(sets.full, 0)
    plan.some = ByteSet(sets.some, 0)
    plan.lead = ByteSet(sets.full | sets.some, 0)
    plan.first = ByteSet(low | sets.full | sets.some, 255)
    var leads = (sets.full | sets.some)[3] >> 32
    plan.longest = 2 + Int(leads != 0) + Int(leads >> 16 != 0)
    plan.leaves_at = sets.tables.byte_length() - 8 * len(blocks.leaves)
    if bits_count(sets.second) <= _SECOND_MAX:
        plan.second = ByteSet(sets.second, 0)
    return sets.tables


def _few_groups(mut plan: RunPlan, ranges: List[Int]) -> Bool:
    """Sets `groups` and what belongs to them, if four are enough."""
    var rp = Raw(ranges.unsafe_ptr())
    var n = 0
    var last = -1
    for r in range(0, len(ranges), 2):
        var lo = max(rp[unsafe_offset=r], 0x80)
        var hi = rp[unsafe_offset=r + 1]
        while lo <= hi:
            var block = lo >> 6
            if block != last:
                if n == 4:
                    return False
                last = block
                # The bytes in front of the last one.
                ref g = plan.group
                if block < 0x20:
                    g[4 * n] = 2
                    g[4 * n + 1] = UInt8(0xC0 | block)
                elif block < 0x400:
                    g[4 * n] = 3
                    g[4 * n + 1] = UInt8(0xE0 | block >> 6)
                    g[4 * n + 2] = UInt8(0x80 | block & 63)
                else:
                    g[4 * n] = 4
                    g[4 * n + 1] = UInt8(0xF0 | block >> 12)
                    g[4 * n + 2] = UInt8(0x80 | (block >> 6) & 63)
                    g[4 * n + 3] = UInt8(0x80 | block & 63)
                n += 1
            var to = min(hi, (block << 6) | 63)
            plan.ends[n - 1] |= (
                ~UInt64(0) >> UInt64(63 - (to - lo))
            ) << UInt64(lo & 63)
            lo = to + 1
    plan.groups = n
    return True


def _overlap(a: List[Int], b: List[Int]) -> Bool:
    """Comptime: does a code point lie in both lists of (lo, hi) pairs?"""
    var i = 0
    var j = 0
    while i < len(a) and j < len(b):
        if a[i + 1] < b[j]:
            i += 2
        elif b[j + 1] < a[i]:
            j += 2
        else:
            return True
    return False


def _box_plan(mut plan: RunPlan, nfa: NFA):
    """Comptime: `ClassRuns` for a class between two bytes."""
    var top = 0x7F if RegexFlags(nfa.box.flags).unicode() else 0xFF
    var esc = nfa.box.esc
    # The first byte, the class, the last byte, what can be escaped, and the
    # class behind the escape, which may be the same (`(?:C|eD)*`).
    var same = nfa.box.charsets[4] < 0 and nfa.box.literals[4] < 0
    var sets = SIMD[DType.uint64, 32](0)
    for leaf in range(3 if esc < 0 else 4 if same else 5):
        var ranges = nfa.box.code_points(nfa, leaf)
        var rp = Raw(ranges.unsafe_ptr())
        var set = ByteBits(0)
        for r in range(0, len(ranges), 2):
            var hi = rp[unsafe_offset=r + 1]
            if hi > top:
                return
            set |= bits_between(rp[unsafe_offset=r], hi)
        for j in range(4):
            sets[4 * leaf + j] = set[j]
    var opens = sets.slice[4, offset=0]()
    var body = sets.slice[4, offset=4]()
    var closes = sets.slice[4, offset=8]()
    var both = (body & closes).reduce_or() != 0
    # The class takes such a byte itself. A lazy loop does not, if it may stop
    # at the first byte.
    if both and (not nfa.box.lazy or nfa.box.lo > 0):
        return
    if (
        opens.reduce_or() == 0
        or closes.reduce_or() == 0
        or bits_count(closes) > 3
    ):
        return
    if esc >= 0:
        # Every start inside a match has to read the same escapes, and the
        # class and the last byte none.
        if both or ((opens | body | closes) & bits_of([esc])).reduce_or() != 0:
            return
        if not same and sets.slice[4, offset=16]().ne(body).reduce_or():
            return
        plan.escaped = sets.slice[4, offset=12]()
    plan.esc = esc
    plan.first = ByteSet(opens, 255)
    plan.rest = ByteSet(closes | ~body, 255)
    plan.close = ByteSet(closes, 0)
    plan.lo = nfa.box.lo
    plan.hi = -1
    plan.inner = nfa.box.inner
    # (`ClassRunShape` left off in the middle of this pattern.)
    plan.left = RunEdge.free
    plan.right = RunEdge.free
    plan.boxed = True
    plan.valid = True


def _edge_set(edge: RunEdge) -> ByteSet:
    """Comptime: the bytes beside a run that satisfy `edge`."""
    match edge:
        case .free | .word_u | .byte | .no_byte | .lead:
            return materialize[_NO_BYTES]()
        case .line:
            return ByteSet(bits_of([Int(CHAR_NEWLINE)]), 255)
        case .word:
            return ByteSet(~WORD_BITS, 255)


def _contained(a: List[Int], b: List[Int]) -> Bool:
    """Comptime: is every code point of `a` in `b`? Both are sorted, disjoint
    (lo, hi) pairs with a gap between them."""
    var ap = Raw(a.unsafe_ptr())
    var bp = Raw(b.unsafe_ptr())
    var n = len(b)
    var j = 0
    for i in range(0, len(a), 2):
        while j < n and bp[unsafe_offset=j + 1] < ap[unsafe_offset=i]:
            j += 2
        if (
            j == n
            or bp[unsafe_offset=j] > ap[unsafe_offset=i]
            or bp[unsafe_offset=j + 1] < ap[unsafe_offset=i + 1]
        ):
            return False
    return True


# --- 64 bytes at a time ------------------------------------------------------


@always_inline
def _mask64(m: _M64) -> UInt64:
    """Bit i for lane i."""
    comptime if CompilationTarget.has_neon():
        # No movemask there: a bit per lane, then three rounds of pairwise
        # adds bring the eight lanes of each byte together.
        comptime V = SIMD[DType.uint8, 16]
        comptime BIT = _POW2_HI
        var b = m.select(_B64(0xFF), _B64(0))

        @always_inline
        def add(x: V, y: V) -> V:
            return llvm_intrinsic[
                "llvm.aarch64.neon.addp.v16i8", V, has_side_effect=False
            ](x, y)

        var lo = add(
            b.slice[16, offset=0]() & BIT, b.slice[16, offset=16]() & BIT
        )
        var hi = add(
            b.slice[16, offset=32]() & BIT, b.slice[16, offset=48]() & BIT
        )
        var all = add(lo, hi)
        return bitcast[DType.uint64, 2](add(all, all))[0]
    else:
        return UInt64(pack_bits(m))


@always_inline
def _hit[S: ByteSet](v: _B64) -> _M64:
    """The lanes of `v` in the set."""
    comptime match S.form:
        case .few:
            comptime if S.out:
                var m = v.ne(_B64(S.few[0]))
                comptime for k in range(1, S.n):
                    m = m & v.ne(_B64(S.few[k]))
                return m
            else:
                var m = v.eq(_B64(S.few[0]))
                comptime for k in range(1, S.n):
                    m = m | v.eq(_B64(S.few[k]))
                return m
        case .span:
            comptime if S.out:
                return (v - S.few[0]).gt(_B64(S.few[1] - S.few[0]))
            else:
                return (v - S.few[0]).le(_B64(S.few[1] - S.few[0]))
        case .nibbles:
            return _class_hit[W=64, kind=S.kind, t0=S.t0, t1=S.t1](v)


@always_inline
def _set_bits[S: ByteSet](v: _B64) -> UInt64:
    """`_hit` as a mask; nothing to do for the empty set."""
    comptime if S.n == 0:
        return 0
    else:
        return _mask64(_hit[S](v))


@always_inline
def _short_vec(p: Pointer[UInt8, _], n: Int) -> Tuple[_B64, Int]:
    """The 1 to 64 bytes at `p`, none of them behind: the first and the last
    `w` bytes, w <= n <= 2 * w, side by side in one vector, and `w`."""

    @always_inline
    def ends[W: Int]() {p, n} -> _B64:
        return _B64(0).insert[offset=0](
            p.unsafe_load[width=W]().join(
                p.unsafe_offset(n - W).unsafe_load[width=W]()
            )
        )

    if n >= 32:
        return (
            rebind[_B64](
                p.unsafe_load[width=32]().join(
                    p.unsafe_offset(n - 32).unsafe_load[width=32]()
                )
            ),
            32,
        )
    if n >= 16:
        return (ends[16](), 16)
    if n >= 8:
        return (ends[8](), 8)
    if n >= 4:
        return (ends[4](), 4)
    if n >= 2:
        return (ends[2](), 2)
    return (ends[1](), 1)


@always_inline
def _spread(bits: UInt64, w: Int, n: Int) -> UInt64:
    """A mask of `_short_vec`'s lanes as one of the `n` bytes."""
    var low = (UInt64(1) << UInt64(w)) - 1
    return (bits & low) | (((bits >> UInt64(w)) & low) << UInt64(n - w))


@always_inline
def _short_bits[
    S: ByteSet, U: ByteSet
](p: Pointer[UInt8, _], n: Int) -> Tuple[UInt64, UInt64]:
    """The bytes of either set among the 1 to 63 bytes at `p`."""
    var r = _short_vec(p, n)
    return (
        _spread(_set_bits[S](r[0]), r[1], n),
        _spread(_set_bits[U](r[0]), r[1], n),
    )


@always_inline
def _block_bits[
    S: ByteSet, U: ByteSet = _NO_BYTES
](input: Span[Byte, _], base: Int) -> Tuple[UInt64, UInt64]:
    """The bytes of either set in the block of 64 at `base` < len(input),
    which may be cut off by the end of the input."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    if base + 64 <= n:
        var v = p.unsafe_offset(base).unsafe_load[width=64]()
        return (_set_bits[S](v), _set_bits[U](v))
    if n >= 64:
        # The last 64 bytes, less what lies in front of the block.
        var v = p.unsafe_offset(n - 64).unsafe_load[width=64]()
        var off = UInt64(base + 64 - n)
        return (_set_bits[S](v) >> off, _set_bits[U](v) >> off)
    return _short_bits[S, U](p.unsafe_offset(base), n - base)


comptime _IDLE = 4
"""After so many blocks without a member, four are looked at together. In a
text with a member every few blocks that costs more than it saves."""


@always_inline
def _any(m: _M64) -> Bool:
    comptime if CompilationTarget.has_neon():
        return any_nonzero_lane[W=64](m.select(_B64(0xFF), _B64(0)))
    else:
        return m.reduce_or()


@no_inline
def _skip_blocks[S: ByteSet](input: Span[Byte, _], base: Int) -> Int:
    """The first block from `base` on, in steps of 64, that holds a byte of the
    set or that has fewer than 256 bytes left."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    var at = base
    while at + 256 <= n:
        var q = p.unsafe_offset(at)
        var a = _hit[S](q.unsafe_load[width=64]())
        var b = _hit[S](q.unsafe_offset(64).unsafe_load[width=64]())
        var c = _hit[S](q.unsafe_offset(128).unsafe_load[width=64]())
        var d = _hit[S](q.unsafe_offset(192).unsafe_load[width=64]())
        if _any(a | b | c | d):
            if _any(a):
                return at
            if _any(b):
                return at + 64
            return at + 128 if _any(c) else at + 192
        at += 256
    return at


# A run of this many bytes is long enough for `_long_runs`, whatever the
# pattern asks for.
comptime _LONG_RUN = 16


@always_inline
def _long_runs[L: Int](bits: UInt64, before: UInt64) -> UInt64:
    """The runs of ones in a block without those shorter than `L`. One at an
    edge of the block may be longer than it looks: it stays at the top, and at
    the bottom if `before`, the last bit of the block in front, is set. (In
    text `\\s{2,}` and `[A-Z]{2,}` have ten short runs to a block, and a branch
    for each.)"""
    comptime if L == 2:
        # Ones beside another one.
        return bits & ((bits << 1) | before | (bits >> 1) | (UInt64(1) << 63))
    # The places from which L ones follow, those behind the block being ones;
    # then all that such a stretch covers. Both by doubling.
    var out = bits
    comptime for k in _steps_to[L]():
        out &= (out >> UInt64(k)) | (~UInt64(0) << UInt64(64 - k))
    comptime for k in _steps_to[L]():
        out |= out << UInt64(k)
    return out | (bits & ~(bits + 1) & (0 - before))


def _steps_to[n: Int]() -> List[Int]:
    """Comptime: the shifts that make a stretch of one into one of `n`."""
    var out = List[Int]()
    var have = 1
    while have < n:
        out.append(min(have, n - have))
        have += out[len(out) - 1]
    return out^


@no_inline
def _skip_short[S: ByteSet](input: Span[Byte, _], base: Int) -> Int:
    """`_skip_blocks` for two bytes of the set in a row, the first of them in
    the block."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    var at = base

    @always_inline
    def pairs(q: Int) {p} -> _M64:
        return _hit[S](p.unsafe_offset(q).unsafe_load[width=64]()) & _hit[S](
            p.unsafe_offset(q + 1).unsafe_load[width=64]()
        )

    while at + 257 <= n:
        var a = pairs(at)
        var b = pairs(at + 64)
        var c = pairs(at + 128)
        var d = pairs(at + 192)
        if _any(a | b | c | d):
            if _any(a):
                return at
            if _any(b):
                return at + 64
            return at + 128 if _any(c) else at + 192
        at += 256
    return at


@always_inline
def _next_line_block[S: ByteSet](input: Span[Byte, _], base: Int) -> Int:
    """The first block from `base` on, in steps of 64, that holds a byte of the
    set or is cut off by the end of the input: one block at a time while the
    lines are short enough for that."""
    var p = Pointer(input.unsafe_ptr())
    var at = base
    while at + 64 <= len(input):
        if _any(_hit[S](p.unsafe_offset(at).unsafe_load[width=64]())):
            break
        at += 64
        if at == base + 512:
            return _skip_blocks[S](input, at)
    return at


@always_inline
def next_lead[
    P: RunPlan, front: RunPlan = P
](input: Span[Byte, _], start: Int) -> Int:
    """The first `RunEdge.lead` byte from `start` on with a byte of the class
    behind it, or the end. A search begins there: what it reads is then the
    block with the match. Of a lead above U+007F the byte that all of them
    begin with; `start` where there is none."""
    comptime if P.front_at >= 0:
        comptime if front.first.n != 1 or front.first.out:
            return start
        else:
            var at = simd_find_byte(input, front.first.few[0], start)
            return at if at >= 0 else max(start, len(input))
    comptime LINE = P.outer == RunEdge.line
    var at = start
    comptime if P.before.n == 1 and not P.before.out and P.lead_by == 0:
        # One scan for the byte alone, and the other where that is no match:
        # a full stop, for `\\.\\d+`.
        at = simd_find_byte(input, P.before.few[0], start)
        if at < 0:
            return max(start, len(input))
        if at + 1 < len(input) and _class_contains[
            kind=P.first.kind, t0=P.first.t0, t1=P.first.t1
        ](input.unsafe_get(at + 1)):
            if not LINE or at == 0 or input.unsafe_get(at - 1) == CHAR_NEWLINE:
                return at
    return _next_pair[P.before, P.first, LINE, P.lead_by](input, at)


@no_inline
def _next_pair[
    A: ByteSet, B: ByteSet, line: Bool, by: Int
](input: Span[Byte, _], start: Int) -> Int:
    """The first place from `start` on with a byte of `A` and one of `B`
    behind it, or the end; with `line` only at the beginning of a line. `by`:
    the place of the one that is looked for by itself, 0, 1, or -1 for the
    newline."""
    comptime NL = _edge_set(RunEdge.line)
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    var at = start

    @always_inline
    def alone(q: Int) {p} -> _M64:
        var v = p.unsafe_offset(q + by).unsafe_load[width=64]()
        comptime if by < 0:
            return _hit[NL](v)
        elif by > 0:
            return _hit[B](v)
        else:
            return _hit[A](v)

    @always_inline
    def beside(q: Int) {p} -> _M64:
        """Another one of them..."""
        comptime if line and by >= 0:
            return _hit[NL](p.unsafe_offset(q - 1).unsafe_load[width=64]())
        elif by != 0:
            return _hit[A](p.unsafe_offset(q).unsafe_load[width=64]())
        else:
            return _hit[B](p.unsafe_offset(q + 1).unsafe_load[width=64]())

    @always_inline
    def last(q: Int) {p} -> _M64:
        """...and what is left, with `line`."""
        comptime if not line:
            return _M64(fill=True)
        else:
            return _hit[B](p.unsafe_offset(q + 1).unsafe_load[width=64]())

    comptime if line:
        if at == 0 and n > 1:
            var r = _block_bits[A, B](input, 0)
            if r[0] & (r[1] >> 1) & 1 != 0:
                return 0
        at = max(at, 1)
    while at + 64 < n:
        var a = alone(at) & beside(at) & last(at)
        if _any(a):
            return at + Int(count_trailing_zeros(_mask64(a)))
        at += 64
        if n - at >= 1024:
            # A long scan reads whole cache lines.
            at -= Int(p.unsafe_offset(at + by)) & 63
        while at + 256 < n:
            var a0 = alone(at)
            var a1 = alone(at + 64)
            var a2 = alone(at + 128)
            var a3 = alone(at + 192)
            if _any(a0 | a1 | a2 | a3):
                a0 = a0 & beside(at)
                a1 = a1 & beside(at + 64)
                a2 = a2 & beside(at + 128)
                a3 = a3 & beside(at + 192)
                if _any(a0 | a1 | a2 | a3):
                    comptime if not line:
                        break
                    if _any(
                        a0 & last(at)
                        | a1 & last(at + 64)
                        | a2 & last(at + 128)
                        | a3 & last(at + 192)
                    ):
                        break
            at += 256
    if at < n:
        var r = _block_bits[A, B](input, at)
        var both = r[0] & (r[1] >> 1)
        comptime if line:
            both &= _block_bits[NL](input, at - 1)[0]
        if both != 0:
            return at + Int(count_trailing_zeros(both))
    return max(start, n)


@fieldwise_init
struct _WideBits(TrivialRegisterPassable):
    """A block of 64 bytes in UTF-8 mode."""

    var starts: UInt64
    """First bytes of the characters in the class."""
    var bytes: UInt64
    """All their bytes, as far as they are in the block, together with what
    the block before spilled into it."""
    var spill: UInt64
    """Their bytes in the next block."""


@always_inline
def _wide_leaf_has[P: RunPlan](tables: Pointer[UInt8, _], cp: Int) -> Bool:
    """Is `cp`, at most U+10FFFF, in the class? For those no table row
    decides."""
    var page = Int(tables[unsafe_offset=_PAGES + (cp >> 12)])
    var leaf = Int(
        Pointer(to=tables[unsafe_offset=_CELLS]).unsafe_bitcast[UInt16]()[
            unsafe_offset=page * 64 + ((cp >> 6) & 63)
        ]
    )
    var word = Pointer(to=tables[unsafe_offset=P.leaves_at]).unsafe_bitcast[
        UInt64
    ]()[unsafe_offset=leaf]
    return (word >> UInt64(cp & 63)) & 1 != 0


@always_inline
def _group_hits[P: RunPlan, bytes: Int](p: Pointer[UInt8, _]) -> _M64:
    """The places among the 64 at `p` where a character of `P.group` begins
    that has so many bytes."""
    var m = _M64(fill=False)
    comptime for g in range(P.groups):
        comptime if Int(P.group[4 * g]) == bytes:
            var t = _hit[_group_end(P, g)](
                p.unsafe_offset(bytes - 1).unsafe_load[width=64]()
            )
            comptime for k in range(bytes - 1):
                t = t & p.unsafe_offset(k).unsafe_load[width=64]().eq(
                    _B64(P.group[4 * g + 1 + k])
                )
            m = m | t
    return m


def _group_end(P: RunPlan, g: Int) -> ByteSet:
    """Comptime: the last bytes of group `g`."""
    return ByteSet(ByteBits(0, 0, P.ends[g], 0), 0)


def _group_has(P: RunPlan, bytes: Int) -> Bool:
    """Comptime: is there a group of characters with so many bytes?"""
    for g in range(P.groups):
        if Int(P.group[4 * g]) == bytes:
            return True
    return False


@no_inline
def _skip_wide[P: RunPlan](input: Span[Byte, _], base: Int) -> Int:
    """`_skip_blocks` for a character of a wide class: a byte that could be
    its first, and then, in a script that shares it, the bytes behind."""
    var at = base
    while True:
        at = _skip_blocks[P.first](input, at)
        if at + 64 + 3 > len(input):
            return at
        var q = Pointer(input.unsafe_ptr()).unsafe_offset(at)
        var v = q.unsafe_load[width=64]()
        comptime if P.groups > 0:
            var m = _hit[P.low](v) if comptime (P.low.n > 0) else _M64(
                fill=False
            )
            comptime for k in range(2, 5):
                comptime if _group_has(P, k):
                    m = m | _group_hits[P, k](q)
            if _any(m):
                return at
        else:
            if _any(
                _hit[P.first](v)
                & (
                    v.lt(0xE0)
                    | _hit[P.second](q.unsafe_offset(1).unsafe_load[width=64]())
                )
            ):
                return at
        at += 64


@always_inline
def _wide_mixed[
    P: RunPlan, short: Bool = False
](
    p: Pointer[UInt8, _], tables: Pointer[UInt8, _], spill: UInt64, n: Int = 64
) -> _WideBits:
    """The block of 64 bytes at `p`, 3 readable ones behind it; `short`: the
    1 to 64 bytes there, and none behind them."""
    # A short block is the two halves of `_short_vec`. What its bytes are in
    # front of is then asked of the bytes themselves, and the answer moved: no
    # second vector is loaded, and no copy waited for.
    var b: _B64
    var w = 64
    comptime if short:
        var v = _short_vec(p, n)
        b = v[0]
        w = v[1]
    else:
        b = p.unsafe_load[width=64]()

    @always_inline
    def mask(m: _M64) {w, n} -> UInt64:
        comptime if short:
            return _spread(_mask64(m), w, n)
        else:
            return _mask64(m)

    @always_inline
    def ahead(k: Int) {p, b} -> _B64:
        """The bytes `k` places on, or (`short`) these."""
        comptime if short:
            return b
        else:
            return p.unsafe_offset(k).unsafe_load[width=64]()

    @always_inline
    def back(m: _M64, k: Int) {w, n} -> UInt64:
        """A mask of `ahead(k)` as one of the places in front."""
        comptime if short:
            return _spread(_mask64(m), w, n) >> UInt64(k)
        else:
            return _mask64(m)

    @always_inline
    def in_set[S: ByteSet]() {b, w, n} -> UInt64:
        comptime if S.n == 0:
            return 0
        elif short:
            return _spread(_set_bits[S](b), w, n)
        else:
            return _set_bits[S](b)

    var in_ascii = in_set[P.low]()
    # The other characters are all of blocks the class is not in. (`likely`:
    # or what follows is done first and thrown away.)
    if likely(not _any(_hit[P.lead](b))):
        return _WideBits(in_ascii, in_ascii | spill, 0)
    comptime if P.groups > 0:
        # (Every byte of these is known: no other test of their form.)
        @always_inline
        def at[bytes: Int]() {imm} -> UInt64:
            comptime if not _group_has(P, bytes):
                return 0
            elif not short:
                return _mask64(_group_hits[P, bytes](p))
            else:
                var m = UInt64(0)
                comptime for g in range(P.groups):
                    comptime if Int(P.group[4 * g]) == bytes:
                        var t = in_set[_group_end(P, g)]() >> UInt64(bytes - 1)
                        comptime for k in range(bytes - 1):
                            t &= mask(b.eq(_B64(P.group[4 * g + 1 + k]))) >> (
                                UInt64(k)
                            )
                        m |= t
                return m

        var four = at[4]()
        var three = at[3]() | four
        var all = at[2]() | three
        return _WideBits(
            starts=in_ascii | all,
            bytes=in_ascii
            | all
            | (all << 1)
            | (three << 2)
            | (four << 3)
            | spill,
            spill=(all >> 63) | (three >> 62) | (four >> 61),
        )
    var n1 = ahead(1)
    comptime if P.second.n > 0:
        # Quotation marks and dashes begin like many a script.
        if (
            in_set[P.first]()
            & ~in_ascii
            & (mask(b.lt(0xE0)) | back(_hit[P.second](n1), 1))
        ) == 0:
            return _WideBits(in_ascii, in_ascii | spill, 0)
    # Well-formed characters, by their lead byte.
    var cont1 = back((n1 & 0xC0).eq(0x80), 1)
    var lead2 = mask((b - 0xC2).lt(0xE0 - 0xC2)) & cont1
    var lead3 = UInt64(0)
    var lead4 = UInt64(0)
    # (Longer ones than the class has are not in it.)
    if P.longest > 2 and mask(b.ge(0xE0)) != 0:
        var cont2 = back((ahead(2) & 0xC0).eq(0x80), 2) & cont1
        # No overlong form (E0 80, F0 80), no surrogate (ED A0), nothing
        # above U+10FFFF (F4 90).
        var low = back(n1.lt(0xA0), 1)
        lead3 = (
            mask((b & 0xF0).eq(0xE0))
            & cont2
            & ~(mask(b.eq(0xE0)) & low)
            & (~mask(b.eq(0xED)) | low)
        )
        if P.longest > 3:
            lead4 = mask((b - 0xF0).lt(5))
        if lead4 != 0:
            low = back(n1.lt(0x90), 1)
            lead4 &= (
                cont2
                & back((ahead(3) & 0xC0).eq(0x80), 3)
                & ~(mask(b.eq(0xF0)) & low)
                & (~mask(b.eq(0xF4)) | low)
            )
    var leads = lead2 | lead3 | lead4
    var hits = leads & in_set[P.full]()
    comptime if P.some.n > 0:
        var open = leads & in_set[P.some]()
        while open != 0:
            # One lead byte: all its characters in the block together.
            var lead = p[unsafe_offset=Int(count_trailing_zeros(open))]
            var here = open & mask(b.eq(lead))
            open &= ~here

            @always_inline
            def rows(at: Int) {tables, n1} -> _M64:
                var row = Pointer(to=tables[unsafe_offset=at]).unsafe_load[
                    width=NIBBLE_TABLE_SIZE
                ]()
                return (
                    nibble_lookup(row, n1 & 0xF)
                    & nibble_lookup(_POW2_HI, (n1 >> 4) & 3)
                ).ne(0)

            if P.longest == 2 or lead < 0xE0:
                hits |= here & back(rows(Int(lead & 0x1F) * 16), 1)
                continue
            var at = (
                _ROWS3 + Int(lead & 0xF) * 32 if lead
                < 0xF0 else _ROWS4 + Int(lead & 7) * 32
            )
            hits |= here & back(rows(at), 1)
            var single = here & back(rows(at + 16), 1)
            while single != 0:
                var i = Int(count_trailing_zeros(single))
                var c = (Int(p[unsafe_offset=i + 1]) & 0x3F) << 6 | (
                    Int(p[unsafe_offset=i + 2]) & 0x3F
                )
                if lead < 0xF0:
                    c |= (Int(lead) & 0xF) << 12
                else:
                    c = (
                        c << 6
                        | (Int(p[unsafe_offset=i + 3]) & 0x3F)
                        | (Int(lead) & 7) << 18
                    )
                if _wide_leaf_has[P](tables, c):
                    hits |= UInt64(1) << UInt64(i)
                single &= single - 1
    # Every byte of the characters found.
    var second = hits
    var third = hits & ~lead2
    var fourth = hits & lead4
    return _WideBits(
        starts=in_ascii | hits,
        bytes=in_ascii
        | hits
        | (second << 1)
        | (third << 2)
        | (fourth << 3)
        | spill,
        spill=(second >> 63) | (third >> 62) | (fourth >> 61),
    )


@no_inline
def _wide_full[
    P: RunPlan
](p: Pointer[UInt8, _], tables: Pointer[UInt8, _], spill: UInt64) -> _WideBits:
    """`_wide_mixed` of a whole block."""
    return _wide_mixed[P](p, tables, spill)


@always_inline
def _wide_block[
    P: RunPlan
](
    input: Span[Byte, _], tables: Pointer[UInt8, _], base: Int, spill: UInt64
) -> _WideBits:
    """The block of 64 at `base` < len(input) in UTF-8 mode; `spill` comes
    from the one before."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr()).unsafe_offset(base)
    if base + 64 + 3 <= n:
        comptime if P.groups > 0:
            return _wide_mixed[P](p, tables, spill)
        var b = p.unsafe_load[width=64]()
        if _mask64(b.ge(0x80)) == 0:
            var bits = _set_bits[P.low](b)
            return _WideBits(bits, bits | spill, 0)
        return _wide_full[P](p, tables, spill)
    if n - base <= 64:
        comptime if P.groups > 0:
            return _wide_mixed[P, short=True](p, tables, spill, n - base)
        var r = _block_bits[P.low, _HIGH_BYTES](input, base)
        if r[1] == 0:
            return _WideBits(r[0], r[0] | spill, 0)
    return _wide_tail[P](p, n - base, tables, spill)


@no_inline
def _wide_tail[
    P: RunPlan
](
    p: Pointer[UInt8, _], n: Int, tables: Pointer[UInt8, _], spill: UInt64
) -> _WideBits:
    """The last block: `n` < 67 bytes. More than 64 are copied to where 67
    can be read: the zeros behind them end every character that is cut off."""
    if n <= 64:
        return _wide_mixed[P, short=True](p, tables, spill, n)
    var buf = Array[UInt8, 128](fill=0)
    var bp = buf.unsafe_ptr()
    unsafe_memcpy(dest=bp, src=p, count=n)
    return _wide_full[P](Pointer(bp), tables, spill)


# --- A class and a literal ---------------------------------------------------
#
# `\\w+ing`, `\\b[a-z]+ed\\b`: the literal's bytes are in the class, so a match
# is a maximal run up to the last place in it where the literal ends. Runs
# without the literal are most of the text and are never looked at: `marks`
# has a bit where the literal STARTS (and, with a condition on the right,
# where it holds behind it), and the run around a mark is found from there.


@always_inline
def _tail_hits[P: RunPlan](q: Pointer[UInt8, _]) -> _M64:
    """The lanes i with the literal at `q` + i. Reads 64 + `tail_n` bytes."""
    var m = _hit[_tail_set(P, 0)](q.unsafe_load[width=64]())
    comptime for j in range(1, P.tail_n):
        m &= _hit[_tail_set(P, j)](q.unsafe_offset(j).unsafe_load[width=64]())
    comptime if P.behind.n > 0:
        m &= _hit[P.behind](q.unsafe_offset(P.tail_n).unsafe_load[width=64]())
    return m


def _tail_set(P: RunPlan, j: Int) -> ByteSet:
    """Comptime: the byte at `j` of the literal, in either case."""
    var a = Int(P.tail[j])
    var b = Int(P.tail_alt[j])
    return ByteSet(bits_of([a, b]), 0)


@always_inline
def _tail_bits[P: RunPlan](input: Span[Byte, _], base: Int) -> UInt64:
    """The marks of the block at `base` < len(input)."""
    comptime SPAN = 64 + P.tail_n
    var p = Pointer(input.unsafe_ptr()).unsafe_offset(base)
    if base + SPAN <= len(input):
        return _mask64(_tail_hits[P](p))
    return _tail_short[P](input, base)


@always_inline
def _tail_short[P: RunPlan](input: Span[Byte, _], base: Int) -> UInt64:
    """`_tail_bits` where fewer than 64 + `tail_n` bytes are left."""
    var n = len(input)
    var left = n - base
    if left < P.tail_n:
        return 0
    var p = Pointer(input.unsafe_ptr())
    if n < 64:
        var r = _short_vec(p.unsafe_offset(base), left)
        return _tail_within[P](r[0], r[1], left)
    # The last 64 bytes, less what lies in front of the block.
    var v = p.unsafe_offset(n - 64).unsafe_load[width=64]()
    var bits = _tail_within[P](v, 64, 64)
    if left <= 64:
        return bits >> UInt64(64 - left)
    # And the first 64, whose last few marks need the bytes behind them.
    var w = p.unsafe_offset(base).unsafe_load[width=64]()
    return (bits << UInt64(left - 64)) | (
        _tail_within[P](w, 64, 64) & ((UInt64(1) << UInt64(64 - P.tail_n)) - 1)
    )


@always_inline
def _tail_within[P: RunPlan](v: _B64, w: Int, n: Int) -> UInt64:
    """The marks among `n` <= 64 bytes, for all of them behind which the input
    ends: `v` and `w` as `_short_vec` gives them, or a block and 64."""

    @always_inline
    def set_bits[S: ByteSet]() {v, w, n} -> UInt64:
        var bits = _set_bits[S](v)
        return bits if w == 64 else _spread(bits, w, n)

    var m = set_bits[_tail_set(P, 0)]()
    comptime for j in range(1, P.tail_n):
        m &= set_bits[_tail_set(P, j)]() >> UInt64(j)
    comptime if P.behind.n > 0:
        # The end of the input will do as well.
        var end = UInt64(1) << UInt64(n - P.tail_n)
        m &= (set_bits[P.behind]() >> UInt64(P.tail_n)) | end
    return m


@always_inline
def _tail_gate[P: RunPlan](q: Pointer[UInt8, _]) -> _M64:
    """The lanes with the two rarest bytes of the literal in place."""
    comptime G = _tail_probes(P)
    var m = _hit[_tail_set(P, G[0])](
        q.unsafe_offset(G[0]).unsafe_load[width=64]()
    )
    comptime if G[1] != G[0]:
        m &= _hit[_tail_set(P, G[1])](
            q.unsafe_offset(G[1]).unsafe_load[width=64]()
        )
    return m


def _tail_probes(P: RunPlan) -> Tuple[Int, Int]:
    """Comptime: where the two rarest bytes of the literal are."""
    var a = 0
    var b = 0
    for i in range(1, P.tail_n):
        var r = PROBE_RANKS[Int(P.tail[i])]
        if r < PROBE_RANKS[Int(P.tail[a])]:
            b = a
            a = i
        elif b == a or r < PROBE_RANKS[Int(P.tail[b])]:
            b = i
    return (a, b)


@no_inline
def _tail_skip[P: RunPlan](input: Span[Byte, _], base: Int) -> Int:
    """The first block from `base` on, in steps of 64, that has a mark or is
    among the last ones."""
    comptime EXACT = P.tail_n <= 2 and P.behind.n == 0
    var p = Pointer(input.unsafe_ptr())
    var at = base
    while at + 256 + P.tail_n <= len(input):
        var q = p.unsafe_offset(at)
        var a = _tail_gate[P](q)
        var b = _tail_gate[P](q.unsafe_offset(64))
        var c = _tail_gate[P](q.unsafe_offset(128))
        var d = _tail_gate[P](q.unsafe_offset(192))
        if _any(a | b | c | d):
            comptime if not EXACT:
                a = _tail_hits[P](q)
                b = _tail_hits[P](q.unsafe_offset(64))
                c = _tail_hits[P](q.unsafe_offset(128))
                d = _tail_hits[P](q.unsafe_offset(192))
            if _any(a):
                return at
            if _any(b):
                return at + 64
            if _any(c):
                return at + 128
            if EXACT or _any(d):
                return at + 192
        at += 256
    return at


@no_inline
def _skip_back[S: ByteSet](input: Span[Byte, _], floor: Int, end: Int) -> Int:
    """`_skip_blocks` from `end` towards `floor`."""
    var p = Pointer(input.unsafe_ptr())
    var at = end
    while at - 256 >= floor:
        var q = p.unsafe_offset(at - 256)
        if _any(
            _hit[S](q.unsafe_load[width=64]())
            | _hit[S](q.unsafe_offset(64).unsafe_load[width=64]())
            | _hit[S](q.unsafe_offset(128).unsafe_load[width=64]())
            | _hit[S](q.unsafe_offset(192).unsafe_load[width=64]())
        ):
            break
        at -= 256
    return at


@always_inline
def _run_first[P: RunPlan](input: Span[Byte, _], floor: Int, at: Int) -> Int:
    """The start of the class bytes in front of `at`, not below `floor`."""
    var p = Pointer(input.unsafe_ptr())
    var to = at
    while to >= 64:
        var rest = _set_bits[P.rest](
            p.unsafe_offset(to - 64).unsafe_load[width=64]()
        )
        if rest != 0:
            return max(floor, to - Int(count_leading_zeros(rest)))
        to -= 64
        if to <= floor:
            return floor
        if to - floor >= 256:
            to = _skip_back[P.rest](input, floor, to)
    if to > 0:
        var rest = _short_bits[P.rest, _NO_BYTES](p, to)[0]
        if rest != 0:
            return max(floor, 64 - Int(count_leading_zeros(rest)))
    return floor


@always_inline
def _run_last[P: RunPlan](input: Span[Byte, _], at: Int) -> Int:
    """The end of the class bytes from `at` on."""
    var to = at
    while to < len(input):
        var rest = _block_bits[P.rest](input, to)[0]
        if rest != 0:
            return to + Int(count_trailing_zeros(rest))
        to = _run_goes_on[P](input, to + 64)
    return len(input)


@always_inline
def _tail_next[
    P: RunPlan, start_only: Bool
](input: Span[Byte, _], mut cur: RunCursor) -> Tuple[Int, Int]:
    """`run_next` for a class and a literal. The class bytes from `cur.open`
    to `cur.until` are known: a mark behind them that belongs to the same run
    reads only what lies between."""
    while True:
        while cur.marks == 0:
            var base = cur.base + 64
            if base >= len(input):
                cur.base = base
                return (-1, -1)
            var m = _tail_bits[P](input, base)
            if m == 0:
                base = _tail_skip[P](input, base + 64)
                if base >= len(input):
                    cur.base = base
                    return (-1, -1)
                m = _tail_bits[P](input, base)
            cur.base = base
            cur.marks = m
        var at = cur.base + Int(count_trailing_zeros(cur.marks))
        cur.marks &= cur.marks - 1
        var start = _run_first[P](input, cur.until, at)
        if start == cur.until:
            start = cur.open
        else:
            cur.open = start
        cur.until = at
        if at - start < P.lo:
            continue
        comptime if P.left != RunEdge.free:
            if not _edge_open[P.left, False](input, start):
                continue
        comptime if P.right == RunEdge.word_u:
            if not _edge_open[P.right, True](input, at + P.tail_n):
                continue
        comptime if P.right == RunEdge.free and not start_only:
            # The last one in the run.
            var end = _run_last[P](input, at + P.tail_n)
            while True:
                var stop = end - P.tail_n - cur.base
                var in_run = cur.marks
                if stop < 64:
                    in_run &= (UInt64(2) << UInt64(stop)) - 1
                if in_run != 0:
                    at = cur.base + 63 - Int(count_leading_zeros(in_run))
                    cur.marks &= ~in_run
                if stop < 64:
                    break
                cur.base += 64
                cur.marks = _tail_bits[P](input, cur.base)
            cur.until = end
            cur.open = end
        return (start, at + P.tail_n)


# --- A class between two bytes -----------------------------------------------


comptime _BOX_FAILS = 8
"""After so many starts that did not close in one call, is there anything left
that closes? Asked again only behind the byte found."""


@no_inline
def _next_in[S: ByteSet](input: Span[Byte, _], start: Int) -> Int:
    """The first byte of the set from `start` on, or -1."""
    var at = start
    while at < len(input):
        var bits = _block_bits[S](input, at)[0]
        if bits != 0:
            return at + Int(count_trailing_zeros(bits))
        at = _skip_blocks[S](input, at + 64)
    return -1


@always_inline
def _box_next[
    P: RunPlan
](input: Span[Byte, _], mut cur: RunCursor) -> Tuple[Int, Int]:
    """`run_next` for `<[^>]*>`, `"([^"]*)"`, `\\[.*?\\]`: from a byte that
    opens to the first one that is not in the class. If that one does not
    close, or comes too early, no other start in front of it does better: they
    all run into the same byte."""
    var fails = 0
    while True:
        var idle = 0
        while cur.marks == 0:
            var base = cur.base + 64
            if idle >= _IDLE and base + 256 <= len(input):
                base = _skip_blocks[P.first](input, base)
            idle += 1
            if base >= len(input):
                cur.base = base
                return (-1, -1)
            cur._load_box[P](input, base)
        var i = count_trailing_zeros(cur.marks)
        var at = cur.base + Int(i)
        var stops = cur.bits & ~((UInt64(2) << i) - 1)
        idle = 0
        var s: UInt64
        # Bit 0 of the next block is escaped.
        var over = UInt64(0)
        while True:
            while stops == 0:
                var base = cur.base + 64
                if idle >= 2:
                    base = _run_goes_on[P](input, base)
                idle += 1
                if base >= len(input):
                    cur.base = base
                    cur.marks = 0
                    return (-1, -1)
                cur._load_box[P](input, base)
                stops = cur.bits & ~over
                over = 0
            s = count_trailing_zeros(stops)
            comptime if P.esc >= 0:
                if input.unsafe_get(cur.base + Int(s)) == UInt8(
                    P.esc
                ) and _escapes[P](input, cur.base + Int(s) + 1):
                    stops &= ~(UInt64(3) << s)
                    over = UInt64(s == 63)
                    idle = 0
                    continue
            break
        var stop = cur.base + Int(s)
        # The byte that ends the class may itself open the next match.
        cur.marks &= ~UInt64(0) << s
        if not _closes[P](input.unsafe_get(stop)):
            fails += 1
            if fails >= _BOX_FAILS and stop >= cur.until:
                cur.until = _next_in[P.close](input, stop)
                if cur.until < 0:
                    cur.base = len(input)
                    cur.marks = 0
                    return (-1, -1)
            continue
        comptime if P.lo > 0:
            if stop - at <= P.lo:
                continue
        cur.marks &= cur.marks - 1 if cur.marks & (
            stops & (~stops + 1)
        ) != 0 else ~UInt64(0)
        return (at, stop + 1)


@always_inline
def _escapes[P: RunPlan](input: Span[Byte, _], at: Int) -> Bool:
    """Is there a byte at `at` that can be escaped?"""
    if at >= len(input):
        return False
    var b = UInt64(input.unsafe_get(at))
    var word = P.escaped[0]
    comptime for w in range(1, 4):
        if b >> 6 == UInt64(w):
            word = P.escaped[w]
    return (word >> (b & 63)) & 1 != 0


@always_inline
def _closes[P: RunPlan](b: UInt8) -> Bool:
    """Is `b` in `close`? A set of one to three bytes, all named."""
    var yes = b == P.close.few[0]
    comptime for k in range(1, P.close.n):
        yes = yes or b == P.close.few[k]
    return yes


# --- From masks to matches ---------------------------------------------------


struct RunCursor(ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """The block the search is in, and what is left to report there. Blocks
    follow one another from the start of the search.

    `marks` is what the next match is read from, and its bits are taken away
    one by one, so that finding a match does not wait for the address of the
    one before:

    - `single()` plan: the first byte of every member;
    - a condition on the right (not `closed`): the end of every run it holds
      at;
    - else one on the left: the start of every such run;
    - else both ends of every run, in turn.
    """

    var base: Int
    var marks: UInt64
    var bits: UInt64
    """The class bytes of the block."""
    var last: UInt64
    """The last bit of `bits`."""
    var spill: UInt64
    """UTF-8 mode: the bytes the block's last character has in the next."""
    var left_ok: UInt64
    """Does the last byte of the block satisfy the condition on the left?"""
    var open: Int
    """Where a run that reaches into the block from the left starts; the
    block's start when there is none. For a plan whose matches start a line:
    is there a line start in the block, or right behind it?"""
    var origin: Int
    """The start of the search."""
    var until: Int
    """The end of the run the last match was cut from (`hi`), or 0."""

    @always_inline
    def __init__(out self):
        """Before `start`."""
        self.base = 0
        self.marks = 0
        self.bits = 0
        self.last = 0
        self.spill = 0
        self.left_ok = 0
        self.open = 0
        self.origin = 0
        self.until = 0

    @always_inline
    def start[
        P: RunPlan, front: RunPlan = P
    ](mut self, input: Span[Byte, _], tables: Pointer[UInt8, _], first: Int):
        """Begins a search at `first`."""
        var at = first
        comptime if P.wide and P.whole_word and P.left != RunEdge.free:
            # Inside a character: the rest of it is not in the class, but it
            # may be a word character. `origin` is where that is asked.
            comptime for _ in range(3):
                if at < len(input) and input.unsafe_get(at) & 0xC0 == 0x80:
                    at += 1
        self.origin = at
        self.open = at
        if at >= len(input):
            # Also a window that ends before it starts.
            self.base = at
            return
        comptime if P.boxed:
            self._load_box[P](input, at)
            return
        comptime if P.tail_n > 0:
            self.base = at
            self.until = at
            self.marks = _tail_bits[P](input, at)
            return
        comptime if P.lo > 1:
            if len(input) - at < P.lo:
                # Too short for a match, whatever it holds.
                self.base = len(input)
                return
        comptime if P.front_at >= 0:
            self.open = 0
        elif _by_starts[P]() and P.left != RunEdge.lead:
            self.left_ok = UInt64(_left_open[P](input, at))
        self.load[P, front=front](input, tables, at)

    @always_inline
    def _load_box[P: RunPlan](mut self, input: Span[Byte, _], base: Int):
        """The block at `base` < len(input) of a `boxed` plan: `marks` has the
        bytes a match can start with, `bits` those that end the class."""
        self.base = base
        var r = _block_bits[P.first, P.rest](input, base)
        self.marks = r[0]
        self.bits = r[1]

    @always_inline
    def load[
        P: RunPlan, in_run: Bool = False, front: RunPlan = P
    ](mut self, input: Span[Byte, _], tables: Pointer[UInt8, _], base: Int):
        """Reads the block at `base`, the one behind the current block or
        the first. `in_run`: a run goes on in it."""
        self.base = base
        self.marks = 0
        if base >= len(input):
            self.bits = 0
            self.last = 0
            return
        # The places behind a byte that satisfies the condition on the left.
        var behind = ~UInt64(0)
        comptime if P.front_at >= 0:
            # The last bytes of its characters. (`open` is the `spill` of that
            # class.)
            var f = _wide_block[front](
                input,
                Pointer(to=tables[unsafe_offset=P.front_at]),
                base,
                UInt64(self.open),
            )
            self.open = Int(f.spill)
            var ends = f.bytes & ~((f.bytes & ~f.starts) >> 1)
            if f.spill != 0:
                ends &= ~UInt64(0) >> 1
            behind = (ends << 1) | self.left_ok
            self.left_ok = ends >> 63
            if not in_run and behind | self.left_ok == 0:
                self.bits = 0
                self.last = 0
                self.spill = 0
                return
        elif _by_starts[P]() and P.before.n > 0:
            var ok = _block_bits[P.before](input, base)[0]
            comptime if P.outer == RunEdge.line:
                # Most of the bytes that a line begins with stand elsewhere.
                comptime NL = _edge_set(RunEdge.line)
                if base > 0:
                    ok &= _block_bits[NL](input, base - 1)[0]
                else:
                    ok &= (_block_bits[NL](input, 0)[0] << 1) | 1
            behind = (ok << 1) | self.left_ok
            self.left_ok = ok >> 63
            comptime if P.by_byte():
                self.open = Int(behind | self.left_ok != 0)
                if not in_run and behind == 0:
                    # Between two line starts the class does not matter. What
                    # the runs there leave to the next block is not asked
                    # either: one that starts a line has a newline in front.
                    self.bits = 0
                    self.last = 0
                    self.spill = 0
                    return
        comptime if P.wide:
            var r = _wide_block[P](input, tables, base, self.spill)
            self.spill = r.spill
            self.bits = r.bytes
            comptime if P.single():
                self.marks = r.starts
                return
        else:
            self.bits = _block_bits[P.low](input, base)[0]
            comptime if P.single():
                self.marks = self.bits & behind
                return
        var moved = (self.bits << 1) | self.last
        self.last = self.bits >> 63
        comptime if _by_ends[P]():
            self.marks = moved & ~self.bits
            comptime if P.behind.n > 0:
                var ok = _block_bits[P.behind](input, base)[0]
                if len(input) - base < 64:
                    # The end of the input will do as well.
                    ok |= ~UInt64(0) << UInt64(len(input) - base)
                self.marks &= ok
        elif _by_starts[P]():
            self.marks = self.bits & ~moved & behind
        elif P.lo > 1:
            var before = moved & 1
            var runs = self.bits
            # (None or all: nothing to take out, inside a long run or far from
            # any.)
            if likely(runs + 1 > 1):
                runs = _long_runs[min(P.lo, _LONG_RUN)](runs, before)
            self.marks = runs ^ ((runs << 1) | before)
            comptime if not P.wide:
                # A block of short runs is as idle as an empty one.
                self.bits = runs
        else:
            self.marks = self.bits ^ moved

    @always_inline
    def next[
        P: RunPlan, front: RunPlan = P
    ](mut self, input: Span[Byte, _], tables: Pointer[UInt8, _]) -> Bool:
        """Loads blocks until one has a mark; False at the end."""
        comptime PAIRS = P.lo > 1 and not (P.wide or _by_edge[P]())
        var idle = 0
        while self.marks == 0:
            if self.base + 64 >= len(input):
                return False
            comptime if _by_ends[P]():
                var rest = ~self.bits
                if rest != 0:
                    self.open = self.base + 64 - Int(count_leading_zeros(rest))
            var base = self.base + 64
            comptime if _by_starts[P]() and P.by_byte():
                if self.open == 0:
                    comptime if P.left == RunEdge.lead:
                        base = next_lead[P](input, base)
                    else:
                        base = _next_line_block[P.before](input, base)
                    if base >= len(input):
                        return False
                    # (The run that the last block ends in is over with.)
                    self.last = 0
                    self.spill = 0
                    self.load[P](input, tables, base)
                    continue
            if self.bits != 0:
                idle = 0
            elif (
                idle >= (3 if PAIRS else _IDLE)
                and base + 256 <= len(input)
                # (The first character of a match reaches into that block.)
                and (P.front_at < 0 or self.open | Int(self.left_ok) == 0)
            ):
                comptime if P.front_at >= 0:
                    base = next_lead[P, front](input, base)
                    comptime if front.groups > 0 or front.second.n > 0:
                        base = _skip_wide[front](input, base)
                    else:
                        base = _skip_blocks[front.first](input, base)
                elif PAIRS:
                    var at = base
                    base = _skip_short[P.low](input, base)
                    if base == at:
                        # Pairs in every other block.
                        idle = 0
                elif P.groups > 0 or P.second.n > 0:
                    base = _skip_wide[P](input, base)
                else:
                    base = _skip_blocks[P.first](input, base)
                comptime if _by_starts[P]() and P.before.n > 0:
                    self.left_ok = UInt64(_left_open[P](input, base))
                comptime if _by_ends[P]():
                    self.open = base
                if base >= len(input):
                    return False
            else:
                idle += 1
            self.load[P, front=front](input, tables, base)
        return True


@always_inline
def _by_edge[P: RunPlan]() -> Bool:
    comptime YES = _by_ends[P]() or _by_starts[P]()
    return YES


@always_inline
def _by_ends[P: RunPlan]() -> Bool:
    comptime YES = not P.closed(P.right) and P.left != RunEdge.lead
    return YES


@always_inline
def _by_starts[P: RunPlan]() -> Bool:
    comptime YES = not (_by_ends[P]() or P.closed(P.left))
    return YES


@always_inline
def _asks_end[P: RunPlan]() -> Bool:
    """Is the condition on the right asked at the end of each run?"""
    comptime YES = P.left == RunEdge.lead and not P.closed(P.right)
    return YES


@always_inline
def _enough[P: RunPlan, start_only: Bool]() -> Int:
    """So many bytes of a run settle the match that starts in front of them:
    whether there is one (`start_only`), or where the upper bound cuts it off.
    0: the end of the run has to be found."""
    comptime W = 4 if P.wide else 1
    comptime CUT = P.hi >= 0 and P.right == RunEdge.free
    comptime if start_only and (CUT or P.hi < 0 and not _asks_end[P]()):
        return P.lo * W
    elif CUT:
        return P.hi * W
    else:
        return 0


@always_inline
def _seldom[P: RunPlan](c: Bool) -> Bool:
    """`c`, which is false where the runs lie side by side. Those of a lower
    bound (`[0-9a-f]{64}`) do not: with the same hint a scan over a log for one
    took 1.25 times as long."""
    comptime if P.lo > 1:
        return c
    else:
        return unlikely(c)


@always_inline
def _next_run[
    P: RunPlan, start_only: Bool, front: RunPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], mut cur: RunCursor) -> Tuple[
    Int, Int
]:
    """The next run of class bytes, as (start, end); (-1, -1) when there is
    none left. With a condition `cur` filters by, the next one it holds
    for. Of a run whose end does not matter (`_enough`) the end may be that of
    a block it fills (`_read_on`)."""
    comptime ENOUGH = _enough[P, start_only]()
    if _seldom[P](not cur.next[P, front](input, tables)):
        comptime if _by_ends[P]():
            # A run up to the end of the input, at the end of a block.
            if cur.last != 0:
                cur.last = 0
                var below = ~cur.bits
                return (
                    cur.open if below
                    == 0 else cur.base + 64 - Int(count_leading_zeros(below)),
                    len(input),
                )
        return (-1, -1)
    var i = count_trailing_zeros(cur.marks)
    var at = cur.base + Int(i)
    cur.marks &= cur.marks - 1
    comptime if P.single():
        var end = at + 1
        comptime if P.wide:
            var b = input.unsafe_get(at)
            if b >= 0xC0:
                end += 1 + Int(b >= 0xE0) + Int(b >= 0xF0)
        return (at, end)
    elif _by_ends[P]():
        var below = ~cur.bits & ((UInt64(1) << i) - 1)
        if below == 0:
            return (cur.open, at)
        return (cur.base + 64 - Int(count_leading_zeros(below)), at)
    elif _by_starts[P]():
        var gap = ~cur.bits & (~UInt64(0) << i)
        while _seldom[P](gap == 0):
            if cur.base + 64 >= len(input):
                return (at, len(input))
            comptime if ENOUGH > 0:
                if cur.base + 64 - at >= ENOUGH:
                    return (at, cur.base + 64)
            cur.load[P, True, front](
                input, tables, _run_goes_on[P, ENOUGH](input, cur.base + 64)
            )
            gap = ~cur.bits
        return (at, min(len(input), cur.base + Int(count_trailing_zeros(gap))))
    else:
        while _seldom[P](cur.marks == 0):
            if cur.base + 64 >= len(input):
                return (at, len(input))
            comptime if ENOUGH > 0:
                if cur.base + 64 - at >= ENOUGH:
                    return (at, cur.base + 64)
            cur.load[P](
                input, tables, _run_goes_on[P, ENOUGH](input, cur.base + 64)
            )
            if cur.base >= len(input):
                return (at, len(input))
        var end = cur.base + Int(count_trailing_zeros(cur.marks))
        cur.marks &= cur.marks - 1
        return (at, end)


@always_inline
def _read_on[
    P: RunPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], mut cur: RunCursor, to: Int):
    """Where `_next_run` left the run up to `cur.until` at the end of a block:
    on to its end, or as far as `to`. For a plan with a mark at both ends."""
    while (
        cur.until == cur.base + 64 and cur.until < len(input) and cur.until < to
    ):
        cur.load[P](input, tables, cur.until)
        if cur.marks == 0:
            cur.until = min(len(input), cur.base + 64)
        else:
            cur.until = cur.base + Int(count_trailing_zeros(cur.marks))
            cur.marks &= cur.marks - 1


@always_inline
def _run_goes_on[
    P: RunPlan, enough: Int = 0
](input: Span[Byte, _], base: Int) -> Int:
    """In a run that fills the block in front of `base`: the first block that
    may not be full. The next one when no more than `enough` bytes matter."""
    if enough > 0 or base + 256 > len(input):
        return base
    return _skip_blocks[P.rest](input, base)


@always_inline
def _first_bytes(input: Span[Byte, _], at: Int, end: Int) -> UInt64:
    """Which of the up to 64 bytes from `at` to `end` begin a character; they
    are part of a run, so all the others are continuation bytes."""
    var n = len(input)
    var p = Pointer(input.unsafe_ptr())
    var bits: UInt64

    @always_inline
    def firsts(v: _B64) -> UInt64:
        return _mask64((v & 0xC0).ne(0x80))

    if at + 64 <= n:
        bits = firsts(p.unsafe_offset(at).unsafe_load[width=64]())
    elif n >= 64:
        bits = firsts(p.unsafe_offset(n - 64).unsafe_load[width=64]()) >> (
            UInt64(at + 64 - n)
        )
    else:
        var v = _short_vec(p.unsafe_offset(at), end - at)
        return _spread(firsts(v[0]), v[1], end - at)
    if end - at < 64:
        bits &= (UInt64(1) << UInt64(end - at)) - 1
    return bits


def _forward(input: Span[Byte, _], start: Int, end: Int, k: Int) -> Int:
    """The end of the first `k` characters of the run `start` .. `end`, or
    -1 when it has fewer."""
    var left = k
    var at = start
    while at < end:
        var bits = _first_bytes(input, at, end)
        var here = Int(pop_count(bits))
        if here > left:
            for _ in range(left):
                bits &= bits - 1
            return at + Int(count_trailing_zeros(bits))
        left -= here
        at += 64
    return end if left == 0 else -1


def _backward(input: Span[Byte, _], start: Int, end: Int, k: Int) -> Int:
    """The start of the last `k` characters of the run `start` .. `end`, or
    `start` when it has fewer."""
    var left = k
    for i in range(end - 1, start - 1, -1):
        if (input.unsafe_get(i) & 0xC0) != 0x80:
            left -= 1
            if left == 0:
                return i
    return start


@always_inline
def _edge_open[
    edge: RunEdge, right: Bool
](input: Span[Byte, _], at: Int) -> Bool:
    """Does the condition hold at `at`, the left (or right) end of a maximal
    run?"""
    comptime match edge:
        case .free:
            return True
        case .word | .line:
            var i = at if right else at - 1
            if (i >= len(input)) if right else (i < 0):
                return True
            var b = input.unsafe_get(i)
            comptime if edge == RunEdge.line:
                return b == CHAR_NEWLINE
            else:
                return not is_word_byte(b)
        case .byte | .no_byte | .lead:
            # (`_left_open`.)
            return False
        case .word_u:
            return (
                unicode_word_sides(input, len(input), at) & (1 if right else 2)
            ) == 0


@always_inline
def _left_open[P: RunPlan](input: Span[Byte, _], at: Int) -> Bool:
    """The same for the left end, whichever condition it is."""
    comptime if P.hi == 0 or P.left == RunEdge.lead:
        if at == 0:
            return P.left == RunEdge.no_byte
        comptime S = P.before
        return _set_bits[S](_B64(input.unsafe_get(at - 1))) != 0
    else:
        return _edge_open[P.left, False](input, at)


@always_inline
def run_next[
    P: RunPlan, start_only: Bool = False, front: RunPlan = P
](
    input: Span[Byte, _],
    tables: Pointer[UInt8, _],
    pos: Int,
    mut cur: RunCursor,
) -> Tuple[Int, Int]:
    """The next match, as (start, end), or (-1, -1). `pos` is where `cur`
    was started or the end of the match before. With `start_only` the caller
    asks whether there is one: `end` may be too early."""
    comptime if P.boxed:
        return _box_next[P](input, cur)
    comptime if P.tail_n > 0:
        return _tail_next[P, start_only](input, cur)
    comptime if P.hi == 0:
        if not cur.next[P](input, tables):
            return (-1, -1)
        var at = cur.base + Int(count_trailing_zeros(cur.marks))
        cur.marks &= cur.marks - 1
        return (at, at)
    comptime CUT = P.hi >= 0 and P.right == RunEdge.free and not P.single()
    comptime if CUT and not _by_starts[P]():
        comptime ENOUGH = _enough[P, False]()
        comptime if P.left == RunEdge.free:
            if pos + ENOUGH <= cur.until:
                # In the middle of a run.
                return (pos, _cut_run[P](input, pos, cur.until))
        if cur.until == cur.base + 64:
            # Not further than the search has come so far, so that a caller
            # who wants a few matches does not pay for a long run.
            comptime ALL = P.left != RunEdge.free
            _read_on[P](
                input,
                tables,
                cur,
                len(input) if ALL else 2 * pos - cur.origin + ENOUGH,
            )
        comptime if P.left == RunEdge.free:
            if pos < cur.until:
                # What is left of it.
                var end = _cut_run[P](input, pos, cur.until)
                if end >= 0:
                    return (pos, end)
    while True:
        var run = _next_run[P, start_only, front](input, tables, cur)
        var start = run[0]
        var end = run[1]
        if _seldom[P](start < 0):
            return run
        comptime if P.left != RunEdge.free and P.closed(P.left):
            # Only the start of the search can cut into a word.
            if start == cur.origin and not _edge_open[P.left, False](
                input, start
            ):
                comptime if _enough[P, start_only]() > 0:
                    cur.until = end
                    _read_on[P](input, tables, cur, len(input))
                continue
        elif P.left == RunEdge.word_u or (
            _by_ends[P]() and P.left != RunEdge.free
        ):
            if not _edge_open[P.left, False](input, start):
                continue
        comptime if (
            P.right == RunEdge.word_u
            and not P.closed(P.right)
            or _asks_end[P]()
        ):
            if not _edge_open[P.right, True](input, end):
                continue
        comptime if P.lo > 1:
            # A character is a byte or more.
            if end - start < P.lo:
                continue
        comptime if CUT:
            var stop = _cut_run[P](input, start, end)
            if stop < 0:
                continue
            cur.until = end
            end = stop
        elif P.hi >= 0 and not P.single():
            var first = max(start, end - P.hi)
            comptime if P.wide:
                first = _backward(input, start, end, P.hi)
            comptime if P.left != RunEdge.free:
                if first != start:
                    continue
            start = first
            comptime if P.wide and P.lo > 1:
                if _forward(input, start, end, P.lo) < 0:
                    continue
        elif P.wide and P.lo > 1:
            # So many bytes are so many characters.
            if (
                end - start < P.lo * P.longest
                and _forward(input, start, end, P.lo) < 0
            ):
                continue
        comptime if P.left == RunEdge.lead:
            start -= 1
            comptime if P.front_at >= 0:
                while input.unsafe_get(start) & 0xC0 == 0x80:
                    start -= 1
            comptime if P.outer != RunEdge.free:
                if not _edge_open[P.outer, False](input, start):
                    continue
        return (start, end)


@always_inline
def run_at_once[
    P: RunPlan, behind: Bool = False
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int) -> Int:
    """Where the first bytes from `at` on settle that there is a match, how
    many they are. A few loads, before a block is looked at; 0 says nothing.
    `behind`: there is a `RunEdge.lead` byte in front of `at`."""
    comptime if (
        P.tail_n > 0
        or P.boxed
        or P.left != (RunEdge.lead if behind else RunEdge.free)
        or P.outer != RunEdge.free
        or P.right != RunEdge.free
        or P.lo > 4
    ):
        return 0
    else:
        if at + P.lo > len(input):
            return 0
        comptime for i in range(P.lo):
            var b = input.unsafe_get(at + i)
            if not _class_contains[kind=P.low.kind, t0=P.low.t0, t1=P.low.t1](
                b
            ):
                comptime if P.leaves_at > 0 and P.lo == 1:
                    if b >= 0x80:
                        return _wide_at[P](input, tables, at)
                return 0
        return P.lo


def _first_tells(P: RunPlan) -> Bool:
    """Comptime: does a search for one member look at one byte first? Where
    most bytes are members, or the block kernel is the long one."""
    return (
        P.single()
        and P.hi == 1
        and (P.low.n >= 60 or P.low.out or P.leaves_at > 0)
    )


@no_inline
def _wide_at[
    P: RunPlan
](input: Span[Byte, _], tables: Pointer[UInt8, _], at: Int) -> Int:
    """The length of the member of a wide class at `at`, or 0."""
    var cp = 0
    var n = _utf8_decode_at(input, at, len(input), cp)
    return n if n > 0 and _wide_leaf_has[P](tables, cp) else 0


@always_inline
def whole_run[
    P: RunPlan, most: Int
](input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int) -> Bool:
    """Is all of `input` from `start` on a run of `P.lo` to `most` members (and
    ends in the literal)? The caller has tested the length in bytes, and what
    the edges say of `start`."""
    var n = len(input) - start

    @always_inline
    def member[S: ByteSet](at: Int) {imm} -> Bool:
        return _class_contains[kind=S.kind, t0=S.t0, t1=S.t1](
            input.unsafe_get(at)
        )

    comptime for i in range(P.tail_n):
        if not member[_tail_set(P, i)](len(input) - P.tail_n + i):
            return False
    comptime if P.wide:
        # (Not a character at a time first: eight of them take as long as three
        # blocks.)
        return _whole_wide[P, most](input, tables, start)
    elif P.rest.n == 0:
        return True
    else:
        # Most texts that are no match begin or end like none.
        if n == 0:
            return True
        if not (member[P.low](start) and member[P.low](len(input) - 1)):
            return False
        if n <= 2:
            return True
        if n <= 4:
            return member[P.low](start + 1) and member[P.low](len(input) - 2)
        var p = Pointer(input.unsafe_ptr()).unsafe_offset(start)
        if n <= 64:
            var v = _short_vec(p, n)
            var out = ~_set_bits[P.low](v[0])
            return out << UInt64(64 - 2 * v[1]) == 0

        @always_inline
        def rest(at: Int) {imm} -> _M64:
            return _hit[P.rest](p.unsafe_offset(at).unsafe_load[width=64]())

        var at = 0
        while at + 64 < n:
            if _any(rest(at)):
                return False
            at += 64
            while at + 256 <= n:
                if _any(
                    rest(at) | rest(at + 64) | rest(at + 128) | rest(at + 192)
                ):
                    return False
                at += 256
        return not _any(rest(n - 64))


@no_inline
def _whole_wide[
    P: RunPlan, most: Int
](input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int) -> Bool:
    """`whole_run` for characters above U+007F."""
    var found = 0
    var base = start
    var spill = UInt64(0)
    while base < len(input):
        var r = _wide_block[P](input, tables, base, spill)
        var left = max(64 - (len(input) - base), 0)
        if ~r.bytes << UInt64(left) != 0:
            return False
        found += Int(pop_count(r.starts))
        spill = r.spill
        base += 64
    return found >= P.lo and (most < 0 or found <= most)


@always_inline
def _cut_run[P: RunPlan](input: Span[Byte, _], start: Int, end: Int) -> Int:
    """The end of the match at `start` in a run up to `end`, for a plan with
    an upper bound; -1 when too little is left."""
    comptime if P.wide:
        if end - start < P.lo:
            return -1
        var stop = _forward(input, start, end, P.hi)
        if stop >= 0:
            return stop
        comptime if P.lo < P.hi:
            if _forward(input, start, end, P.lo) >= 0:
                return end
        return -1
    else:
        if end - start < P.lo:
            return -1
        return min(end, start + P.hi)


@always_inline
def _found[P: RunPlan](cur: RunCursor) -> Int:
    """The matches that begin in the block, for a plan with one per member or
    per run."""
    comptime if P.single():
        return Int(pop_count(cur.marks))
    else:
        # `marks` has the ends as well.
        return Int(pop_count(cur.marks & cur.bits))


@always_inline
def count_runs[
    P: RunPlan, front: RunPlan = P
](input: Span[Byte, _], tables: Pointer[UInt8, _], start: Int) -> Int:
    """The number of matches from `start` on."""
    comptime EVERY = P.single() or (
        P.tail_n == 0
        and not P.boxed
        and P.lo == 1
        and P.hi < 0
        and P.closed(P.left)
        and P.closed(P.right)
    )
    var cur = RunCursor()
    cur.start[P, front](input, tables, start)
    var n = 0
    comptime if EVERY:
        # A match per member, or per run: count the marks (of a run, the one
        # it starts at).
        comptime if P.left != RunEdge.free and P.hi != 0:
            if cur.bits & 1 != 0 and not _edge_open[P.left, False](
                input, cur.origin
            ):
                n = -1
        n += _found[P](cur)
        comptime if P.wide:
            var idle = 0
            while cur.base + 64 < len(input):
                var base = cur.base + 64
                if cur.bits != 0 or cur.marks != 0:
                    idle = 0
                elif idle >= _IDLE and base + 256 <= len(input):
                    comptime if P.groups > 0 or P.second.n > 0:
                        base = _skip_wide[P](input, base)
                    else:
                        base = _skip_blocks[P.first](input, base)
                else:
                    idle += 1
                cur.load[P](input, tables, base)
                n += _found[P](cur)
        else:
            # The whole blocks, with nothing else in the loop.
            var p = Pointer(input.unsafe_ptr())
            var last = cur.last
            comptime if P.hi == 0:
                last = cur.left_ok
            var base = cur.base + 64
            while base + 64 <= len(input):
                var v = p.unsafe_offset(base).unsafe_load[width=64]()
                var bits = _set_bits[P.low](v)
                comptime if P.hi == 0 and P.before.n > 0:
                    var ok = _set_bits[P.before](v)
                    bits &= (ok << 1) | last
                    last = ok >> 63
                comptime if not P.single():
                    var starts = bits & ~((bits << 1) | last)
                    last = bits >> 63
                    bits = starts
                n += Int(pop_count(bits))
                base += 64
            if base < len(input):
                comptime if P.hi == 0:
                    cur.left_ok = last
                else:
                    cur.last = last
                cur.load[P](input, tables, base)
                n += _found[P](cur)
        return n
    else:
        var at = start
        while True:
            var m = run_next[P, front=front](input, tables, at, cur)
            if m[0] < 0:
                return n
            n += 1
            at = m[1]
