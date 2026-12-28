"""Compile-time multi-pattern database: RegexSet.

Usage:
    var db = RegexSet[["cat", "dog", "\\d+"]]()
    var reports = db.scan(input)   # List[SetMatch]: (id, end) pairs

The pattern set is parsed and the tagged union NFA is built at compile
time; invalid patterns (or vacuous ones, absent allow_empty) abort
compilation. `scan` reports (id, end) for every position where some
match of pattern id ends — Hyperscan's block-mode semantics (see
set_nfa.mojo for the full contract).

**Lanes.** What each set gets is decided at compile time, and no member
sends the others to a slower engine:

- **index**: the whole set is plain literals. A filter over the rarest
  windows of the literals and a hashed confirm (set_index.mojo), the same
  for ten literals and for a thousand.
- **ac**: the literals the index refuses, because hundreds of them share
  every window (set_ac.mojo).
- **whole**: one automaton for the set, if it has few states: a table walk
  at four places at once (set_dfa.mojo). Any anchor that the bytes on both
  sides decide is fine, `\\b` included.
- **rose**: patterns with a usable literal somewhere are run only around its
  occurrences, which the literal index finds (set_rose.mojo).
- **parts**: automata for the patterns that have none, or for the whole set
  when that is half of it. A union that blows up is split until its parts
  fit.
- **rest**: the patterns that take no automaton either, on the bit-parallel
  NFA (set_bitnfa.mojo) or the tagged Pike VM (set_pike.mojo), which is the
  reference engine and differential oracle.

A set of regexes with literals has `rose`, and `whole`, if it exists, for
inputs under `ROSE_LEAST` bytes and for texts full of those literals. The
report streams of the lanes merge; `is_match` and `matched_ids`, which may stop
early, give the lanes the input in turns that grow (`_take_turns`).

WARNING — the automata are built in the comptime interpreter, ~2.5 ms a
state, up to `WHOLE_STATES` / `PART_STATES` of them per attempt. There is no
pattern-count limit, so watch the build time when a set grows whose patterns
mostly start with a character class.

`scan` is non-mutating by design — keep it that way.
"""

from std.bit import count_trailing_zeros, pop_count
from std.builtin.globals import global_constant
from std.math import max, min
from std.os import abort

from .raw import span_cut
from .constants import CHAR_NEWLINE
from .fallback import MatchLimitExceeded
from .nfa import NFA, NFAStateKind, nfa_pack, nfa_unpack
from .static_bytes import int_arr, list_arr, static_bytes, table_bytes
from .set_ac import (
    ac_rep_arr,
    ac_scan_until,
    ac_table_str,
    ac_view,
    build_ac,
)
from .set_bitnfa import (
    bitnfa_scan_until,
    build_bitnfa,
)
from .set_dfa import DFAScan, TOGETHER_MOST, build_set_dfas, dfas_scan_until
from .set_index import (
    IndexShapes,
    build_literal_index,
    index_scan_until,
)
from .set_nfa import build_union_nfa, build_union_subset_nfa, _union_any_unicode
from .set_pike import (
    HEAD_MARGIN,
    KeepScanning,
    PikeReverse,
    ReportGate,
    SetMatch,
    SetSpan,
    merge_reports,
    set_pike_scan,
    set_pike_scan_until,
    set_pike_som_scan,
)
from .set_rose import RoseScan, RoseSet, build_rose, rose_scan_until
from .set_reverse import (
    build_reverse_dfa,
    rdfa_slices_arr,
    rdfa_view,
    reverse_som,
    reverse_starts,
)
from .set_combine import (
    combos_error,
    combos_rpn,
    evaluate_combinations,
)
from .backtrack import SBT_BUDGET, sbt_stack_bounds
from .set_prefilter import (
    confirm_end_holds,
    confirm_guarded,
    confirm_span,
    confirm_span_limited,
    take_steps,
)
from .set_semantics import (
    EXT_STRIDE,
    SEM_FLAG,
    SEM_MAX_OFF,
    SEM_MIN_OFF,
    SEM_MIN_LEN,
    SEM_STRIDE,
    SetFlags,
    ExprInfo,
    apply_semantics,
    apply_semantics_spans,
    expression_info,
    has_match_constraints,
    has_semantics,
    needs_som,
    sem_table_arr,
    sem_table_len,
)
from .utf8 import inside_char


def _build_union_set_nfa(
    patterns: List[String], allow_empty: Bool, ext: List[Int]
) -> NFA:
    """Parse and build the union NFA — called at compile time.

    Aborts on an invalid pattern set (produces a comptime error).
    """
    try:
        return build_union_nfa(patterns, allow_empty, ext)
    except e:
        abort(String("RegexSet: ", e))


def _validate_set_params(
    num_patterns: Int, flags_len: Int, ext_len: Int
) -> Bool:
    """Comptime: abort with a sizing diagnostic when the per-pattern
    `flags` / `ext` lists cannot line up with the pattern list — the
    tolerant runtime readers (flag_of/ext_of) would otherwise silently
    misassign fields."""
    if flags_len != 0 and flags_len != num_patterns:
        abort(
            String(
                "RegexSet: flags has ",
                flags_len,
                " entries; expected one SetFlags value per pattern (",
                num_patterns,
                ") or an empty list",
            )
        )
    if ext_len != 0 and ext_len != EXT_STRIDE * num_patterns:
        abort(
            String(
                "RegexSet: ext has ",
                ext_len,
                (
                    " entries; expected 5 entries per pattern (min_offset,"
                    " max_offset, min_length, edit_distance,"
                    " hamming_distance; -1 = unset) = "
                ),
                EXT_STRIDE * num_patterns,
                " total, or an empty list",
            )
        )
    return True


def _check_combos(combos: List[String], num_patterns: Int) -> Bool:
    """Comptime: abort with the failing combination's index and text.

    Calls `combos_error` twice (once to test, once to format) rather than
    caching the result in a `var` — the comptime interpreter frees a
    `String` local's buffer before a conditionally-reached use reads it,
    producing an "accessing memory that was freed" interpretation
    failure. Recomputing avoids that entirely; combos lists are small,
    and this only runs at compile time.
    """
    if combos_error(combos, num_patterns).byte_length() > 0:
        abort(String("RegexSet: ", combos_error(combos, num_patterns)))
    return True


def _build_residual_nfa(
    patterns: List[String],
    sel: List[Int],
    allow_empty: Bool,
    enabled: Bool,
    ext: List[Int],
) -> NFA:
    """Union NFA over the patterns the Rose lane could not decompose,
    tagged with their ORIGINAL ids so the merged stream stays in the
    caller's id space.

    When there is no residual group this is the NFA of "a": the downstream
    engine builders are all disabled, so nothing reads it, and the
    materialized arrays stay nonzero-sized.
    """
    try:
        if not enabled:
            return build_union_subset_nfa(["a"], [0])
        return build_union_subset_nfa(patterns, sel, allow_empty, ext)
    except e:
        abort(String("RegexSet residual: ", e))


def _all_ids(num_patterns: Int) -> List[Int]:
    var ids = List[Int]()
    for id in range(num_patterns):
        ids.append(id)
    return ids^


def _left_over(num_patterns: Int, rose: RoseSet) -> List[Int]:
    """The patterns the Rose lane leaves over: all without it."""
    if rose.valid:
        return rose.residual.copy()
    return _all_ids(num_patterns)


# Limits on the automata, in states and in words written or compared while
# building one (~2 us each in the comptime interpreter).
comptime WHOLE_STATES = 400
comptime WHOLE_WORK = 1 << 18
comptime PART_STATES = 400
comptime PART_WORK = 1 << 18

comptime ROSE_LEAST = 24
"""Below this many bytes `scan` walks the automaton, if there is one: it is done
before the literal matcher has loaded its tables."""


@fieldwise_init
struct _SpanCand(ImplicitlyCopyable, Movable):
    """A `scan_spans` candidate. `bits` is the word offset of its start
    bitmap in the scan's arena — bit `p - base` set for every start `p` of
    a match ending at `end` — or -1 while nobody has had to ask for it."""

    var start: Int
    var end: Int
    var bits: Int
    var base: Int


@always_inline
def _span_before(a_start: Int, a_end: Int, b_start: Int, b_end: Int) -> Bool:
    """`scan_spans` candidate order: (start, end) ascending."""
    return a_start < b_start or (a_start == b_start and a_end < b_end)


def _cand_push(mut heap: List[_SpanCand], c: _SpanCand):
    """Push onto a binary min-heap in `_span_before` order."""
    var k = len(heap)
    heap.append(c)
    while k > 0:
        var parent = (k - 1) >> 1
        if not _span_before(
            heap[k].start, heap[k].end, heap[parent].start, heap[parent].end
        ):
            break
        heap.swap_elements(k, parent)
        k = parent


def _cand_pop(mut heap: List[_SpanCand]) -> _SpanCand:
    """Pop the first candidate of a non-empty heap."""
    var top = heap[0]
    var last = heap.pop()
    var n = len(heap)
    if n > 0:
        heap[0] = last
        var k = 0
        while True:
            var child = 2 * k + 1
            if child >= n:
                break
            if child + 1 < n and _span_before(
                heap[child + 1].start,
                heap[child + 1].end,
                heap[child].start,
                heap[child].end,
            ):
                child += 1
            if not _span_before(
                heap[child].start, heap[child].end, heap[k].start, heap[k].end
            ):
                break
            heap.swap_elements(k, child)
            k = child
    return top


def _first_start(bits: List[UInt64], c: _SpanCand, floor: Int) -> Int:
    """The leftmost start `>= floor` in `c`'s bitmap, or -1."""
    var bit = floor - c.base
    var words = ((c.end - c.base) >> 6) + 1
    var w = bit >> 6
    if w >= words:
        return -1
    var word = bits[c.bits + w] & (~UInt64(0) << UInt64(bit & 63))
    while word == 0:
        w += 1
        if w >= words:
            return -1
        word = bits[c.bits + w]
    return c.base + (w << 6) + Int(count_trailing_zeros(word))


struct _StartMap(Movable):
    """The starts of one id's matches that `scan_spans` had to ask for,
    each with its LONGEST end: all the leftmost-longest rule reads, however
    many ends share a start."""

    var cover: List[UInt64]
    """Bit `p`: some end asked for has a match starting at `p`."""
    var longest: List[Int]
    """For the covered `p`, the longest of those ends."""
    var next: Int
    """The first covered start no earlier than the last floor given, or
    `Int.max`."""
    var limit: Int
    """The largest end merged: no covered start is past it."""

    def __init__(out self):
        self.cover = List[UInt64]()
        self.longest = List[Int]()
        self.next = Int.max
        self.limit = -1

    def clear(mut self):
        """Forget everything (the next id)."""
        if self.limit >= 0:
            for w in range((self.limit >> 6) + 1):
                self.cover[w] = 0
        self.next = Int.max
        self.limit = -1

    def merge(
        mut self, input_len: Int, mut bits: List[UInt64], floor: Int, end: Int
    ):
        """Add the starts of the matches ending at `end`: bit `p - floor`
        of `bits`, whose words are zeroed again. Every covered start is in
        play from `floor` on, so `next` must already be `>= floor`."""
        if len(self.cover) == 0:
            self.cover.resize((input_len >> 6) + 1, 0)
            self.longest.resize(unsafe_uninit_length=input_len + 1)
        if end > self.limit:
            self.limit = end
        for w in range(((end - floor) >> 6) + 1):
            var word = bits[w]
            if word == 0:
                continue
            bits[w] = 0
            var base = floor + (w << 6)
            if base + Int(count_trailing_zeros(word)) < self.next:
                self.next = base + Int(count_trailing_zeros(word))
            while word != 0:
                var p = base + Int(count_trailing_zeros(word))
                word &= word - 1
                var cw = p >> 6
                var bit = UInt64(1) << UInt64(p & 63)
                var seen = self.cover.unsafe_get(cw)
                if seen & bit == 0:
                    self.cover.unsafe_set(cw, seen | bit)
                    self.longest.unsafe_set(p, end)
                elif self.longest.unsafe_get(p) < end:
                    self.longest.unsafe_set(p, end)

    def seek(mut self, floor: Int):
        """Move `next` to the first covered start `>= floor`. Floors only
        grow, so an id's calls read each word once, plus one per call."""
        if self.next >= floor:
            return
        self.next = Int.max
        if floor > self.limit:
            return
        var w = floor >> 6
        var word = self.cover[w] & (~UInt64(0) << UInt64(floor & 63))
        while word == 0:
            w += 1
            if w > self.limit >> 6:
                return
            word = self.cover[w]
        self.next = (w << 6) + Int(count_trailing_zeros(word))


@always_inline
def _run_before(runs: List[SetSpan], cur: List[Int], a: Int, b: Int) -> Bool:
    """Heap order of two runs: by their heads' (start, id)."""
    var sa = runs[cur[a]].start
    var sb = runs[cur[b]].start
    return sa < sb or (sa == sb and a < b)


def _run_sift(
    runs: List[SetSpan], cur: List[Int], mut heap: List[Int], n: Int, at: Int
):
    """Sift `heap[at]` down within `heap[:n]`."""
    var k = at
    while True:
        var child = 2 * k + 1
        if child >= n:
            return
        if child + 1 < n and _run_before(
            runs, cur, heap[child + 1], heap[child]
        ):
            child += 1
        if not _run_before(runs, cur, heap[child], heap[k]):
            return
        heap.swap_elements(k, child)
        k = child


def _merge_span_runs(
    var runs: List[SetSpan], run_end: List[Int]
) -> List[SetSpan]:
    """Merge per-id runs — run `k` is `runs[run_end[k - 1]:run_end[k]]`,
    in ascending start order — into (start, id) order.

    A heap of run heads rather than `sort`: on a sorted list with a few
    elements out of place (one pattern matching once among thousands of
    spans of another) the library sort measured quadratic."""
    # At most one non-empty run is the common case, and is in order as it
    # stands: answered before anything is allocated.
    var filled = 0
    var prev = 0
    for k in range(len(run_end)):
        if run_end[k] > prev:
            filled += 1
        prev = run_end[k]
    if filled <= 1:
        return runs^
    var cur = List[Int](capacity=len(run_end))
    var heap = List[Int]()
    var lo = 0
    for k in range(len(run_end)):
        cur.append(lo)
        if run_end[k] > lo:
            heap.append(k)
        lo = run_end[k]
    var n = len(heap)
    for k in range((n >> 1) - 1, -1, -1):
        _run_sift(runs, cur, heap, n, k)
    var out = List[SetSpan](capacity=len(runs))
    while n > 0:
        var r = heap[0]
        out.append(runs[cur[r]])
        cur[r] += 1
        if cur[r] == run_end[r]:
            n -= 1
            heap[0] = heap[n]
        _run_sift(runs, cur, heap, n, 0)
    return out^


struct _WantedIds[
    origin: ImmOrigin,
    n: Int,
    //,
    num_patterns: Int,
    sem: Array[Int32, n],
    has_sem: Bool,
    unicode: Array[Bool, num_patterns],
    any_unicode: Bool,
](ReportGate):
    """The ids `is_match` / `matched_ids` have seen, through the filters
    of `scan` that look at an id and an end."""

    comptime EARLY = True

    var input: Span[Byte, Self.origin]
    """The input the ends are in once `base` is added."""
    var base: Int
    var seen: Array[UInt64, (Self.num_patterns + 63) // 64]
    """A bit per id. (An array of Bool is passed to an out-of-line engine
    and handed back element by element.)"""
    var left: Int
    """How many more ids are wanted."""
    var until: Int

    def __init__(out self, input: Span[Byte, Self.origin], all: Bool):
        self.input = input
        self.base = 0
        self.seen = Array[UInt64, (Self.num_patterns + 63) // 64](fill=0)
        self.left = Self.num_patterns
        self.until = Int.max
        comptime if Self.has_sem:
            ref t = global_constant[Self.sem]()
            for id in range(Self.num_patterns):
                var f = Int(t.unsafe_get(SEM_STRIDE * id + SEM_FLAG))
                if (f & SetFlags.QUIET) != 0:
                    self.left -= 1
        if not all:
            self.left = min(self.left, 1)

    @always_inline
    def open(self, id: Int, end: Int) -> Bool:
        """Would a report of `id` at `end` (an offset into `input`) tell
        something new?"""
        if not self.wants(id) or end > self.until:
            return False
        comptime if Self.any_unicode:
            if global_constant[Self.unicode]().unsafe_get(id) and inside_char(
                self.input, end
            ):
                return False
        comptime if Self.has_sem:
            ref t = global_constant[Self.sem]()
            var b = SEM_STRIDE * id
            if (Int(t.unsafe_get(b + SEM_FLAG)) & SetFlags.QUIET) != 0:
                return False
            if end < Int(t.unsafe_get(b + SEM_MIN_OFF)):
                return False
            var hi = Int(t.unsafe_get(b + SEM_MAX_OFF))
            if hi >= 0 and end > hi:
                return False
        return True

    @always_inline
    def take(mut self, id: Int) -> Bool:
        """Record `id`; True when no more ids are wanted."""
        self.seen.unsafe_get(id >> 6) |= UInt64(1) << UInt64(id & 63)
        self.left -= 1
        return self.left <= 0

    def enough(mut self, mut out: List[SetMatch]) -> Bool:
        for m in out:
            if self.open(m.id, m.end + self.base) and self.take(m.id):
                return True
        out.clear()
        return self.left <= 0

    @always_inline
    def wants(self, id: Int) -> Bool:
        return (self.seen.unsafe_get(id >> 6) >> UInt64(id & 63)) & 1 == 0

    @always_inline
    def offer(mut self, m: SetMatch) -> Bool:
        if self.open(m.id, m.end + self.base):
            _ = self.take(m.id)
        return True

    def only_until(mut self, end: Int):
        self.until = Int.max if end == Int.max else end + self.base


def _seen_ids[words: Int](seen: Array[UInt64, words]) -> List[Int]:
    var count = 0
    for w in range(words):
        count += Int(pop_count(seen.unsafe_get(w)))
    var ids = List[Int](capacity=count)
    for w in range(words):
        var bits = seen.unsafe_get(w)
        while bits != 0:
            ids.append(64 * w + Int(count_trailing_zeros(bits)))
            bits &= bits - 1
    return ids^


def _unicode_arr[n: Int](nfa: NFA) -> Array[Bool, n]:
    """Comptime: which ids are in UTF-8 mode."""
    var arr = Array[Bool, n](fill=False)
    for i in range(min(n, len(nfa.pattern_unicode))):
        arr[i] = nfa.pattern_unicode[i]
    return arr^


def _ends_of(spans: List[SetSpan]) -> List[SetMatch]:
    """The spans without their starts: `scan`'s form of a SOM stream."""
    var out = List[SetMatch](capacity=len(spans))
    for s in spans:
        out.append(SetMatch(s.id, s.end))
    return out^


def _left_context(nfa: NFA) -> Int:
    """Comptime: what the matches of a union can depend on to the left of
    where they start: 0 nothing, 1 only whether the byte before is a
    newline (`(?m)^`), 2 anything else (`^`, `\\b`, `\\<`). A lookbehind is
    not in the union (set_prefilter.mojo); the exact confirm resolves it."""
    var context = 0
    for i in range(len(nfa.states)):
        if nfa.states[i].kind != NFAStateKind.anchor:
            continue
        match nfa.states[i].anchor_type:
            case .bol_multiline:
                context = max(context, 1)
            case .bol | .word_boundary | .not_word_boundary:
                return 2
            case .word_start | .word_end | .word_start_half:
                return 2
            case _:
                pass
    return context


@always_inline
def _window(length: Int, pos: Int, endpos: Int) -> Tuple[Int, Int]:
    """Python's `pos` / `endpos`: each clamped to `[0, length]`. A `pos`
    past `endpos` is kept as it is, and leaves no match at all."""
    return (min(max(pos, 0), length), min(max(endpos, 0), length))


def _step_counter(max_steps: Int) raises MatchLimitExceeded -> Int:
    """The counter of a `try_` verb. Those run the plain verbs' code with
    `limited` set (comptime): it counts down the Int at `steps_addr`, and
    returns early, with a result nobody may read, once that is at -1. No
    steps means no attempt, not no limit."""
    if max_steps <= 0:
        raise MatchLimitExceeded.steps
    return max_steps


@always_inline
def _out_of_steps(steps_addr: Int) -> Bool:
    return Pointer[Int, ImmAnyOrigin](unsafe_from_address=steps_addr)[] < 0


comptime WINDOW_WALK_BUDGET = 16
"""Bytes of reverse walk per input byte that `scan` from an offset spends
on an anchored set before the Pike VM takes over, which reads each byte
once at about that price."""


struct RegexSet[
    patterns: List[String],
    allow_empty: Bool = False,
    flags: List[Int] = List[Int](),
    ext: List[Int] = List[Int](),
    combos: List[String] = List[String](),
](Movable):
    """A multi-pattern database built entirely at compile time.

    `patterns` is the compile-time pattern list; ids are list indices.
    Case/multiline/dotall use inline syntax ((?i), (?m), (?s)).

    `flags` carries one `SetFlags` value per pattern (SINGLEMATCH,
    QUIET); `ext` carries `(min_offset, max_offset, min_length, edit_distance,
    hamming_distance)` per pattern — stride 5, -1 for unset. Both default to
    empty, and when they are empty the entire semantic post-pass is compiled
    out — see set_semantics.mojo.
    """

    comptime nfa = _build_union_set_nfa(
        Self.patterns, Self.allow_empty, Self.ext
    )
    comptime num_patterns = len(Self.patterns)
    comptime _params_ok = _validate_set_params(
        Self.num_patterns, len(Self.flags), len(Self.ext)
    )
    comptime _index = build_literal_index(Self.nfa, Self.num_patterns)
    comptime _use_index = Self._index.valid
    comptime _INDEX = static_bytes[Self._index.blob]()
    comptime _INDEX_SHAPES = IndexShapes(Self._index.shapes)
    # --- Aho-Corasick lane: the literals the index refuses -------------------
    # Hundreds that share every four bytes they have (`a{1,40}` spelled out,
    # words over two letters). One automaton carries them with a linear build
    # instead of a subset construction.
    comptime _ac = build_ac(
        Self.nfa,
        Self.num_patterns,
        not Self._use_index,
    )
    comptime _use_ac = Self._ac.valid
    comptime _ac_v = ac_view(Self._ac)
    comptime _AC_TABLE = static_bytes[Self._AC_TABLE_S]()
    comptime _AC_TABLE_S = ac_table_str[
        Self._ac.num_states * Self._ac.num_classes
    ](Self._ac)
    comptime _AC_CLS = int_arr[DType.uint8, 256](Self._ac.class_map, 0)
    comptime _AC_REP = ac_rep_arr[2 * Self._ac.num_states](Self._ac)
    comptime _AC_POOL = int_arr[DType.int32, len(Self._ac.pool)](
        Self._ac.pool, 0
    )

    # --- Sets of regexes ----------------------------------------------------
    # Three kinds of engine share them. An automaton for the whole set: one
    # table walk, whatever the patterns. The Rose lane: the literals of the
    # patterns that have usable ones, and a confirm around each found; the
    # faster one on long inputs, if no pattern is left over. Several automata
    # for what the literals leave over, or, when that is half of the set or
    # more, for all of it.
    comptime _is_literals = Self._use_index or Self._use_ac
    comptime _whole = build_set_dfas(
        Self.nfa,
        _all_ids(Self.num_patterns),
        Self.num_patterns,
        not Self._is_literals,
        most=WHOLE_STATES,
        budget=WHOLE_WORK,
        split=False,
    )
    comptime _use_whole = Self._whole.valid
    # Extraction is linear. An automaton that dies (every pattern starts
    # with `^`) looks at the start of the input only.
    comptime _rose_all = build_rose(
        Self.nfa,
        _all_ids(Self.num_patterns),
        Self.num_patterns,
        not Self._is_literals and not Self._whole.dead,
        0 if Self._use_whole else (Self.num_patterns - 1) // 2,
    )
    comptime _parts = build_set_dfas(
        Self.nfa,
        _left_over(Self.num_patterns, Self._rose_all),
        Self.num_patterns,
        not Self._is_literals and not Self._use_whole,
        most=PART_STATES,
        budget=PART_WORK,
        split=True,
        failed=Self.num_patterns,
    )
    # What no automaton takes may still have a literal.
    comptime _rose_rest = build_rose(
        Self.nfa,
        Self._parts.rest,
        Self.num_patterns,
        not Self._is_literals
        and not Self._use_whole
        and not Self._rose_all.valid,
        Self.num_patterns,
    )
    comptime _use_rose = Self._rose_all.valid or Self._rose_rest.valid
    comptime _rose_index = (
        Self._rose_all.index.blob if Self._rose_all.valid else Self._rose_rest.index.blob
    )
    comptime _rose_tables = (
        Self._rose_all.blob if Self._rose_all.valid else Self._rose_rest.blob
    )
    comptime _ROSE_INDEX = static_bytes[Self._rose_index]()
    comptime _ROSE_TABLES = static_bytes[Self._rose_tables]()
    comptime _ROSE_SHAPES = IndexShapes(
        Self._rose_all.index.shapes if Self._rose_all.valid else Self._rose_rest.index.shapes
    )

    comptime _DFA_COUNT = 1 if Self._use_whole else Self._parts.count
    comptime _DFA = static_bytes[
        Self._whole.blob if Self._use_whole else Self._parts.blob
    ]()

    comptime _rest = (
        Self._rose_rest.residual if Self._rose_rest.valid else Self._parts.rest
    )
    # Patterns no automaton takes (an anchor that two bytes do not decide, a
    # state blowup of its own) are run by the engines below, over their own
    # union, or over the set's when there are no others.
    comptime _has_rest = (
        not Self._is_literals and not Self._use_whole and len(Self._rest) > 0
    )
    # All of the set, too, when it is one word of the bit-parallel engine:
    # that walks every byte whatever it is given.
    comptime _rest_is_all = Self._has_rest and (
        len(Self._rest) == Self.num_patterns
        or (
            not Self._use_rose
            and Self._bitnfa.valid
            and Self._bitnfa.lanes == 1
        )
    )
    comptime _has_residual = Self._has_rest and not Self._rest_is_all
    comptime _use_dfa = Self._use_whole or (
        Self._parts.valid and not Self._rest_is_all
    )
    comptime _res_nfa = _build_residual_nfa(
        Self.patterns,
        Self._rest,
        Self.allow_empty,
        Self._has_residual,
        Self.ext,
    )
    comptime _res_bitnfa = build_bitnfa(
        Self._res_nfa, Self._has_residual and Self._res_nfa.can_use_dfa
    )
    comptime _use_res_bitnfa = Self._res_bitnfa.valid
    comptime _RES_BN_REACH = list_arr[UInt64, 256 * Self._res_bitnfa.lanes](
        Self._res_bitnfa.reach, 0
    )
    comptime _RES_BN_EX = list_arr[UInt64, len(Self._res_bitnfa.ex_data)](
        Self._res_bitnfa.ex_data, 0
    )
    comptime _RES_BN_EXIDX = int_arr[
        DType.int16, Self._res_bitnfa.num_positions
    ](Self._res_bitnfa.ex_index, -1)
    comptime _RES_BN_POOL = int_arr[DType.int32, len(Self._res_bitnfa.pool)](
        Self._res_bitnfa.pool, 0
    )
    comptime _RES_BN_SLICES = int_arr[
        DType.int32, 12 * Self._res_bitnfa.num_positions
    ](Self._res_bitnfa.slices, 0)
    comptime _use_res_pike = Self._has_residual and not Self._use_res_bitnfa

    # Bit-parallel NFA: catches what determinization couldn't (cap
    # blowups, EOL-consuming continuations) at linear build cost.
    #
    # Built for EVERY set that can ride an automaton, not just the ones
    # that select it for block mode, because streaming runs on it
    # (set_stream.mojo). The LimEx construction has no determinization
    # cliff, so this costs linear comptime work even when a faster lane
    # owns `scan`.
    comptime _bitnfa = build_bitnfa(Self.nfa, Self.nfa.can_use_dfa)
    # `_bitnfa.valid` last: `and` short-circuits, so a set that another lane
    # owns never runs the LimEx construction.
    comptime _use_bitnfa = Self._rest_is_all and Self._bitnfa.valid
    comptime _BN_REACH = list_arr[UInt64, 256 * Self._bitnfa.lanes](
        Self._bitnfa.reach, 0
    )
    comptime _BN_EX = list_arr[UInt64, len(Self._bitnfa.ex_data)](
        Self._bitnfa.ex_data, 0
    )
    comptime _BN_EXIDX = int_arr[DType.int16, Self._bitnfa.num_positions](
        Self._bitnfa.ex_index, -1
    )
    comptime _BN_POOL = int_arr[DType.int32, len(Self._bitnfa.pool)](
        Self._bitnfa.pool, 0
    )
    comptime _BN_SLICES = int_arr[DType.int32, 12 * Self._bitnfa.num_positions](
        Self._bitnfa.slices, 0
    )

    comptime _use_pike = Self._rest_is_all and not Self._use_bitnfa

    # --- Start-of-match ------------------------------------------
    # SOM is a post-pass over the report stream, so it is lane-agnostic:
    # `scan` stays exactly as fast, and only `scan_som` pays. One leftward
    # walk of the reverse automaton per distinct reported end recovers the
    # leftmost start for every id reporting there.
    # Not attempted when the FORWARD determinization already blew up: the
    # reverse automaton of a set that explodes one way explodes the other
    # way too, and discovering that costs a full capped exploration in the
    # comptime interpreter for every such set. Those fall back to the
    # SOM-carrying Pike, which is exact — only slower.
    comptime _rdfa = build_reverse_dfa(
        Self.nfa, not Self._use_bitnfa and not Self._use_pike
    )
    comptime _use_rdfa = Self._rdfa.valid
    comptime _rdfa_v = rdfa_view(Self._rdfa)
    comptime _RD_TABLE = static_bytes[Self._RD_TABLE_S]()
    comptime _RD_TABLE_S = table_bytes[DType.int32](
        Self._rdfa.table, Self._rdfa.num_states * 256
    )
    comptime _RD_POOL = int_arr[DType.int32, len(Self._rdfa.pool)](
        Self._rdfa.pool, 0
    )
    comptime _RD_SLICES = rdfa_slices_arr[6 * Self._rdfa.num_states](Self._rdfa)

    # What a scan from an offset may slice away (`_scan_raw_from`).
    comptime _left_ctx = _left_context(Self.nfa)

    # --- Exact backrefs / lookaround -----------------------------
    # These are widened into a superset at build time (set_prefilter.mojo);
    # their reports are candidates until the exact backtracker agrees.
    comptime _confirm_ids = Self.nfa.confirm_ids
    comptime _needs_confirm = len(Self._confirm_ids) > 0

    # --- Logical combinations ------------------------------------
    comptime _num_combos = len(Self.combos)
    comptime _combos_ok = _check_combos(Self.combos, Self.num_patterns)
    comptime _COMBO_RPN = int_arr[
        DType.int32, max(1, len(combos_rpn(Self.combos, Self.num_patterns)))
    ](combos_rpn(Self.combos, Self.num_patterns), 0)

    # --- Semantic surface ----------------------------------------
    comptime _has_sem = has_semantics(Self.flags, Self.ext, Self.num_patterns)
    comptime _sem_needs_som = needs_som(Self.ext, Self.num_patterns)
    comptime _has_constraints = has_match_constraints(
        Self.ext, Self.num_patterns
    )
    comptime _SEM = sem_table_arr[sem_table_len(Self.num_patterns)](
        Self.flags, Self.ext, Self.num_patterns
    )
    comptime _Wanted[origin: ImmOrigin] = _WantedIds[
        origin=origin,
        num_patterns=Self.num_patterns,
        sem=Self._SEM,
        has_sem=Self._has_sem,
        unicode=_unicode_arr[Self.num_patterns](Self.nfa),
        any_unicode=_union_any_unicode(Self.nfa),
    ]

    # Runtime NFA copy: the Pike lanes need it, and so does SOM whenever the
    # reverse automaton could not build (word boundaries, cap blowups) and it
    # falls back to the SOM-carrying Pike.
    #
    # This field is UNCONDITIONAL on purpose, and the purpose is compile time.
    # It used to be `NFA if (_use_pike or not _use_rdfa) else NoneType`, but a
    # field's TYPE is elaborated for every instantiation, so that annotation
    # forced `_use_rdfa` — and therefore a second full capped subset
    # construction of the union — onto every set, including one that only ever
    # calls `scan()`. Without the condition `_rdfa` and its tables elaborate
    # only when `_scan_som_confirmed` is instantiated.
    #
    # Do NOT reintroduce a "cheap" predicate here. Anything that avoids
    # forcing `_use_rdfa` cannot predict an RDFA_STATE_CAP blowup, and for a
    # set that blows the cap `_use_rdfa` is False while the cheap predicate
    # says no NFA is needed — the SOM fallback below then binds NoneType where
    # an NFA is required and the set stops compiling. Always-present is the
    # only safe superset. The cost is a per-instance list copy at construction
    # (not per scan) plus the NFA as constant data.
    var _nfa: NFA
    var _res_pike_nfa: NFA if Self._use_res_pike else NoneType

    def __init__(out self):
        # Force the comptime build so invalid sets fail compilation even
        # on lanes that never touch the runtime copy.
        comptime assert Self._params_ok, "diagnosed in _validate_set_params"
        comptime assert Self._combos_ok, "diagnosed in _check_combos"
        comptime assert len(Self.nfa.states) > 0
        self._nfa = nfa_unpack(static_bytes[nfa_pack(Self.nfa)]().ptr())
        comptime if Self._use_res_pike:
            self._res_pike_nfa = rebind_var[type_of(self._res_pike_nfa)](
                nfa_unpack(static_bytes[nfa_pack(Self._res_nfa)]().ptr())
            )
        else:
            self._res_pike_nfa = rebind_var[type_of(self._res_pike_nfa)](None)

    @staticmethod
    def info[id: Int]() -> ExprInfo:
        """Comptime facts about pattern `id` — Hyperscan's
        `hs_expression_info`, except available to `comptime if` and
        static assertions rather than only at runtime."""
        comptime assert Self._params_ok, "diagnosed in _validate_set_params"
        comptime v = expression_info(Self.nfa, id)
        return v

    def scan(self, input: String) -> List[SetMatch]:
        """Scan the input once; report every (id, end) per the contract."""
        return self.scan(input.as_bytes())

    def scan_som(self, input: String) -> List[SetSpan]:
        """Scan reporting `(id, start, end)` — Hyperscan's SOM_LEFTMOST."""
        return self.scan_som(input.as_bytes())

    def scan_som[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetSpan]:
        """Span overload of scan_som().

        Same reports as `scan`, in the same order, each carrying the
        LEFTMOST start of any match of that id ending there. Costs a
        leftward reverse-automaton walk per distinct end on top of the
        scan, so it is a separate entry point rather than the default.
        """
        return self._scan_som_from[ranged=False](input, 0)

    def scan_som(
        self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[SetSpan]:
        """`scan_som` over the window `[pos, endpos)` (see the Span
        overload)."""
        return self.scan_som(input.as_bytes(), pos, endpos)

    def scan_som[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> List[
        SetSpan
    ]:
        """`scan_som` over the window `[pos, endpos)`, as `scan` defines
        it: each start is the leftmost one that is `>= pos`."""
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return List[SetSpan]()
        return self._scan_som_from[ranged=True](input[: w[1]], w[0])

    def _scan_som_from[
        origin: Origin, //, ranged: Bool, limited: Bool = False
    ](self, input: Span[Byte, origin], lo: Int, steps_addr: Int = 0) -> List[
        SetSpan
    ]:
        """`scan_som` of the matches that start at or after `lo`. `ranged`
        (comptime) is False where `lo` is always 0, which keeps what only
        an offset needs out of those binaries. `limited`: see
        `_step_counter`."""
        comptime if Self._has_sem:
            return apply_semantics_spans[
                tbl=Self._SEM, num_patterns=Self.num_patterns
            ](
                self._scan_som_confirmed[ranged=ranged, limited=limited](
                    input, lo, steps_addr
                )
            )
        else:
            return self._scan_som_confirmed[ranged=ranged, limited=limited](
                input, lo, steps_addr
            )

    def _scan_som_confirmed[
        origin: Origin, //, ranged: Bool = False, limited: Bool = False
    ](
        self, input: Span[Byte, origin], lo: Int = 0, steps_addr: Int = 0
    ) -> List[SetSpan]:
        """Spans after start-of-match recovery and exact confirmation,
        but BEFORE the semantic post-filter.

        Logical combinations read this: `SetFlags.QUIET` exists so a
        contributing pattern can feed a combination without appearing in
        the output, which only works if the combination sees the stream
        before QUIET is applied.
        """
        # The thread's stack range, asked for at most once per scan and
        # only when a candidate of a pattern whose walk is stack-guarded
        # turns up (a set holds no per-instance state to cache it in, and
        # the query is a /proc/self/maps read on Linux).
        var stack_lo = 0
        var stack_hi = 0
        var asking = SBT_BUDGET
        comptime if Self._use_rdfa:
            var live = self._live_ends[limited=limited](
                input,
                self._scan_raw_from[ranged=ranged](input, lo),
                stack_lo,
                stack_hi,
                asking,
                steps_addr,
            )
            return self._confirm[limited=limited](
                input,
                self._with_starts[ranged=ranged, limited=limited](
                    input, lo, live, steps_addr
                ),
                stack_lo,
                stack_hi,
                asking,
                steps_addr,
            )
        else:
            return self._confirm[limited=limited](
                input,
                set_pike_som_scan(self._nfa, input, lo),
                stack_lo,
                stack_hi,
                asking,
                steps_addr,
            )

    def _live_ends[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        var reports: List[SetMatch],
        mut stack_lo: Int,
        mut stack_hi: Int,
        mut asking: Int,
        steps_addr: Int = 0,
    ) -> List[SetMatch]:
        """The reports `_end_live` lets through, before a start is looked
        for: that takes a reverse walk per end."""
        comptime if not Self._needs_confirm:
            return reports^
        else:
            var w = 0
            for i in range(len(reports)):
                if self._end_live[limited=limited](
                    input,
                    reports[i].id,
                    reports[i].end,
                    stack_lo,
                    stack_hi,
                    asking,
                    steps_addr,
                ):
                    reports[w] = reports[i]
                    w += 1
                comptime if limited:
                    if _out_of_steps(steps_addr):
                        break
            reports.shrink(w)
            return reports^

    @always_inline
    def _end_live[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        id: Int,
        end: Int,
        mut stack_lo: Int,
        mut stack_hi: Int,
        mut asking: Int,
        steps_addr: Int = 0,
    ) -> Bool:
        """`confirm_end_holds` of a widened id; True for the others. The
        reverse-DFA lanes ask it of all their reports (`_live_ends`), the
        Pike lane, whose spans come with their starts, in the confirm, and
        `_want_confirmed`, which may stop early, of one at a time."""
        comptime for k in range(len(Self._confirm_ids)):
            comptime cid = Self._confirm_ids[k]
            if id == cid:
                return confirm_end_holds[
                    pattern=Self.patterns[cid], limited=limited
                ](input, end, stack_lo, stack_hi, asking, steps_addr)
        return True

    def _with_starts[
        origin: Origin, //, ranged: Bool, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        lo: Int,
        reports: List[SetMatch],
        steps_addr: Int = 0,
    ) -> List[SetSpan]:
        """The reports with their leftmost start `>= lo`, from the reverse
        DFA (sets with `_use_rdfa`). From an offset, a report no match that
        starts there or later has is dropped (`_scan_raw_from`)."""
        var out = List[SetSpan](capacity=len(reports))
        var starts = List[Int](fill=-1, length=Self.num_patterns)
        var i = 0
        while i < len(reports):
            var end = reports[i].end
            # One walk serves every id reporting at this end.
            for k in range(Self.num_patterns):
                starts[k] = -1
            var stop = reverse_som[
                d=Self._rdfa_v,
                table=Self._RD_TABLE,
                pool=Self._RD_POOL,
                slices=Self._RD_SLICES,
                bounded=ranged,
            ](input, end, Self.num_patterns, starts, lo)
            comptime if limited:
                if not take_steps(steps_addr, end - stop):
                    break
            while i < len(reports) and reports[i].end == end:
                var id = reports[i].id
                i += 1
                comptime if ranged:
                    # None (-1), or an empty match before the window: the
                    # walk looks at `end` itself even when it is `lo - 1`.
                    if starts[id] < lo:
                        continue
                out.append(SetSpan(id, starts[id], end))
        return out^

    def _scan_residual[
        origin: Origin, G: ReportGate, //
    ](self, input: Span[Byte, origin], mut gate: G) -> List[SetMatch]:
        """Reports for the patterns no other lane took."""
        comptime if Self._use_res_bitnfa:
            return bitnfa_scan_until[
                d=Self._res_bitnfa,
                reach=Self._RES_BN_REACH,
                ex_data=Self._RES_BN_EX,
                ex_idx=Self._RES_BN_EXIDX,
                pool=Self._RES_BN_POOL,
                slices=Self._RES_BN_SLICES,
            ](input, gate)
        else:
            ref nfa = rebind[NFA](self._res_pike_nfa)
            return set_pike_scan_until(nfa, input, gate)

    def scan_combined(self, input: String) -> List[SetMatch]:
        """Evaluate the `combos` expressions over the report stream."""
        return self.scan_combined(input.as_bytes())

    def scan_combined[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetMatch]:
        """Report `(combination index, offset)` where each combination
        first becomes true — Hyperscan's `HS_FLAG_COMBINATION`.

        Pattern reports still obey QUIET, so marking the contributing
        patterns quiet leaves only the combination visible.
        """
        comptime assert Self._combos_ok, "validated at construction"
        return evaluate_combinations[
            rpn=Self._COMBO_RPN,
            num_combos=Self._num_combos,
            num_patterns=Self.num_patterns,
        ](self._scan_for_combos[ranged=False](input, 0))

    def scan_combined(
        self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[SetMatch]:
        """`scan_combined` over the window `[pos, endpos)` (see `scan`)."""
        return self.scan_combined(input.as_bytes(), pos, endpos)

    def scan_combined[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> List[
        SetMatch
    ]:
        """`scan_combined` over the window `[pos, endpos)` (see `scan`). A
        combination that holds before any match reports at `pos`."""
        comptime assert Self._combos_ok, "validated at construction"
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return List[SetMatch]()
        return evaluate_combinations[
            rpn=Self._COMBO_RPN,
            num_combos=Self._num_combos,
            num_patterns=Self.num_patterns,
        ](self._scan_for_combos[ranged=True](input[: w[1]], w[0]), w[0])

    def _scan_for_combos[
        origin: Origin, //, ranged: Bool, limited: Bool = False
    ](self, input: Span[Byte, origin], lo: Int, steps_addr: Int = 0) -> List[
        SetMatch
    ]:
        """The reports a combination's operands are read from: confirmed,
        and through each pattern's own offset and length constraints, but
        NOT through QUIET or SINGLEMATCH (see `_scan_som_confirmed`).

        The constraints say whether the pattern matched at an end at all,
        so `scan()` and a combination naming the pattern must agree on
        it: with `min_offset=4` on `b`, the combination "1" used to fire
        at 1 on "bb" while `scan()` reported no match of `b`."""
        comptime if not Self._needs_confirm and not Self._sem_needs_som:
            comptime if Self._has_constraints:
                return apply_semantics[
                    tbl=Self._SEM, num_patterns=Self.num_patterns, operands=True
                ](self._scan_ends_from[ranged=ranged](input, lo))
            else:
                return self._scan_ends_from[ranged=ranged](input, lo)
        else:
            var spans = self._scan_som_confirmed[
                ranged=ranged, limited=limited
            ](input, lo, steps_addr)
            comptime if Self._has_constraints:
                spans = apply_semantics_spans[
                    tbl=Self._SEM, num_patterns=Self.num_patterns, operands=True
                ](spans^)
            return _ends_of(spans)

    def scan_spans(self, input: String) -> List[SetSpan]:
        """Per-id leftmost non-overlapping spans."""
        return self.scan_spans(input.as_bytes())

    def scan_spans[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetSpan]:
        """Per-id leftmost NON-OVERLAPPING `(start, end)` spans, ordered
        by (start, id) — the friendly iteration API.

        Per id independently: take the leftmost start, and at that start
        the LONGEST end (POSIX leftmost-longest), then resume from that
        end. An empty match right behind a span is not reported, as in
        `Regex.finditer`.

        **This is leftmost-longest, NOT CPython's leftmost-first.** They
        coincide for greedy patterns with no ambiguity at a start, which is
        most of them, but `ab|abc` on "abc" yields "abc" here where
        `re.finditer` yields "ab", and a lazy `a+?` yields the long match
        here where Python yields the short one. Matching Python exactly
        needs a priority-aware walk from each start, which needs a runtime
        NFA on every instance — the baked lanes deliberately hold zero
        per-instance state, so that trade is refused here and documented
        instead.

        The candidates are the all-ends SOM stream, whose start per end is
        the LEFTMOST one. That is exact for an id's first span. After it,
        the bytes before `floor` are taken, and an end whose leftmost
        start lies inside the taken span may still close a match that
        starts at or after `floor`: `x\\d|\\d+` on "x12" is "x1" then "2",
        but the leftmost match ending at 3 is "12", which starts inside
        "x1". Such a candidate is not dropped — that lost the "2" — but
        asked for ALL its starts from the floor on (`_starts_into`: one
        reverse walk), which go into a map from start to longest end
        (`_StartMap`); from then on the map answers for that end. An end is
        walked once however many spans it overlaps. (Walking again per
        floor was quadratic: `ab|b[^z]*z` over "ab ab ... abz" re-walked
        the whole input for every "ab", 240 ms at 24 KB. Putting the end
        back into the queue at its next start was not, but a start shared
        by many ends was then queued once per end at every span: 16x
        `scan_som` on `ab|b.*z` over "ab ab ... abzzz...z".)

        A widened id (`_confirm_ids`) cannot use the map: its longest end
        at a start may be the superset's only, and which ends are real is
        one exact confirm each. There the bitmap stays with the end, and
        the end goes back into the queue at its first start that confirms.
        """
        return self._spans_of(input, self.scan_som(input))

    def scan_spans(
        self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[SetSpan]:
        """`scan_spans` over the window `[pos, endpos)` (see `scan`)."""
        return self.scan_spans(input.as_bytes(), pos, endpos)

    def scan_spans[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> List[
        SetSpan
    ]:
        """`scan_spans` over the window `[pos, endpos)` (see `scan`)."""
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return List[SetSpan]()
        var cut = input[: w[1]]
        return self._spans_of(cut, self._scan_som_from[ranged=True](cut, w[0]))

    def _spans_of[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        var spans: List[SetSpan],
        steps_addr: Int = 0,
    ) -> List[SetSpan]:
        """`scan_spans` given its candidates, `scan_som` of the same input.
        It never asks for a start left of the first one: every walk stops
        at the end of a span already taken."""
        var out = List[SetSpan]()
        if len(spans) == 0:
            return out^

        # Candidates grouped by id (a counting sort: one pass over the
        # stream, not one per pattern).
        var first = List[Int](fill=0, length=Self.num_patterns + 1)
        for s in spans:
            if s.start >= 0:
                first[s.id + 1] += 1
        for id in range(Self.num_patterns):
            first[id + 1] += first[id]
        var grouped = List[SetSpan](
            fill=SetSpan(0, 0, 0), length=first[Self.num_patterns]
        )
        for s in spans:
            if s.start >= 0:
                grouped[first[s.id]] = s
                first[s.id] += 1
        # `first[id]` is now the END of id's group.

        # Candidates that are out of (start, end) order, as a heap; the
        # start bitmaps; the Pike lane's reverse walker; the thread's
        # stack range for the exact confirms. All empty until a candidate
        # needs them.
        var moved = List[_SpanCand]()
        var bits = List[UInt64]()
        var map = _StartMap()
        var rev = PikeReverse()
        var stack_lo = 0
        var stack_hi = 0
        var run_end = List[Int](capacity=Self.num_patterns)
        var lo = 0
        for id in range(Self.num_patterns):
            var top = first[id]
            moved.clear()
            bits.clear()
            map.clear()
            var widened = False
            comptime for k in range(len(Self._confirm_ids)):
                comptime cid = Self._confirm_ids[k]
                widened = widened or id == cid
            # The stream is in end order, and an id's leftmost starts
            # rise with its ends except where a later end reaches further
            # back. Those few go to the heap; the rest is already the
            # queue. (No `sort` here either: see `_merge_span_runs`.)
            var w = lo
            for i in range(lo, top):
                var s = grouped[i]
                if w > lo and _span_before(
                    s.start, s.end, grouped[w - 1].start, grouped[w - 1].end
                ):
                    _cand_push(moved, _SpanCand(s.start, s.end, -1, 0))
                else:
                    grouped[w] = s
                    w += 1
            var next = lo
            lo = top
            var floor = 0
            var behind = -1  # where the last span ended
            while True:
                comptime if limited:
                    if _out_of_steps(steps_addr):
                        return out^
                # The first queued candidate, from the stream or the heap.
                var queued = next < w or len(moved) > 0
                var from_heap = len(moved) > 0 and (
                    next >= w
                    or _span_before(
                        moved[0].start,
                        moved[0].end,
                        grouped[next].start,
                        grouped[next].end,
                    )
                )
                var start = Int.max
                if from_heap:
                    start = moved[0].start
                elif queued:
                    start = grouped[next].start
                if start >= floor:
                    # Nothing queued starts inside the last span, so the
                    # map holds every end that did.
                    map.seek(floor)
                    var end = -1
                    if map.next <= start:
                        if map.next == Int.max:
                            break
                        end = map.longest[map.next]
                        comptime if Self._sem_needs_som:
                            if map.next < start and not self._long_enough(
                                id, map.next, end
                            ):
                                # Its longest match here is too short.
                                map.seek(map.next + 1)
                                continue
                        start = map.next
                    # The LONGEST candidate at this start: the others
                    # follow directly in both sources, and end inside the
                    # span about to be taken.
                    while next < w and grouped[next].start == start:
                        end = max(end, grouped[next].end)
                        next += 1
                    while len(moved) > 0 and moved[0].start == start:
                        end = max(end, _cand_pop(moved).end)
                    comptime if Self.allow_empty:
                        if end == start and start == behind:
                            # Empty, and right behind the last span.
                            floor = start + 1
                            continue
                        behind = end
                    out.append(SetSpan(id, start, end))
                    if end > start:
                        floor = end
                    else:
                        # An empty match must still advance, or iteration
                        # stalls.
                        floor = start + 1
                    continue
                # The candidate starts inside the span just taken.
                var c: _SpanCand
                if from_heap:
                    c = _cand_pop(moved)
                else:
                    c = _SpanCand(start, grouped[next].end, -1, 0)
                    next += 1
                # Only an empty match could still start at or after `floor`
                # and end there, and that one is right behind the span.
                if c.end <= floor:
                    continue
                comptime if Self._needs_confirm:
                    if widened:
                        if c.bits < 0:
                            c.bits = len(bits)
                            c.base = floor
                            bits.resize(
                                len(bits) + ((c.end - floor) >> 6) + 1, 0
                            )
                            self._starts_into[limited=limited](
                                input,
                                id,
                                c.end,
                                floor,
                                bits,
                                c.bits,
                                rev,
                                steps_addr,
                            )
                        c.start = _first_start(bits, c, floor)
                        if c.start < 0:
                            continue
                        c.start = self._gate_start[limited=limited](
                            input,
                            id,
                            c.start,
                            c.end,
                            stack_lo,
                            stack_hi,
                            steps_addr,
                        )
                        # Back into the queue at its new place, now >= floor:
                        # it is not asked again before a span that claims
                        # that start is taken, and each question reads the
                        # bitmap past the one before.
                        if c.start >= 0:
                            _cand_push(moved, c)
                        continue
                var words = ((c.end - floor) >> 6) + 1
                if len(bits) < words:
                    bits.resize(words, 0)
                self._starts_into[limited=limited](
                    input, id, c.end, floor, bits, 0, rev, steps_addr
                )
                map.merge(
                    input_len=len(input), bits=bits, floor=floor, end=c.end
                )
            run_end.append(len(out))
        # (start, id) order across ids. Total: one id's spans have
        # strictly increasing starts.
        comptime if Self.num_patterns == 1:
            return out^
        else:
            return _merge_span_runs(out^, run_end)

    def _starts_into[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        id: Int,
        end: Int,
        floor: Int,
        mut bits: List[UInt64],
        off: Int,
        mut rev: PikeReverse,
        steps_addr: Int = 0,
    ):
        """Set bit `p - floor` of the zeroed words at `bits[off...]`
        (`((end - floor) >> 6) + 1` of them) for every start `p >= floor`
        of a match of `id` ending at `end` — of the SUPERSET for a widened
        id, so `_gate_start` still has to pass the one that is used.
        One walk leftward from `end`, stopped at `floor`: the reverse DFA
        (`reverse_starts`), or the union NFA simulated backwards (`rev`)
        for sets without one."""
        comptime if limited:
            if not take_steps(steps_addr, end - floor):
                return
        comptime if Self._use_rdfa:
            reverse_starts[
                d=Self._rdfa_v,
                table=Self._RD_TABLE,
                pool=Self._RD_POOL,
                slices=Self._RD_SLICES,
            ](input, id, end, floor, bits, off)
        else:
            rev.starts(self._nfa, input, id, end, floor, bits, off)

    def _gate_start[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        id: Int,
        var start: Int,
        end: Int,
        mut stack_lo: Int,
        mut stack_hi: Int,
        steps_addr: Int = 0,
    ) -> Int:
        """The start `scan_som` would report for `(id, end)` given the
        candidate start `start`: through the same exact confirm and
        `min_length` gate as the stream. -1 when the candidate does not
        survive. `stack_lo` / `stack_hi` cache the thread's stack range
        across calls, as in `_confirm`."""
        comptime if Self._needs_confirm:
            comptime for k in range(len(Self._confirm_ids)):
                comptime cid = Self._confirm_ids[k]
                comptime cpat = Self.patterns[cid]
                if id == cid:
                    comptime if confirm_guarded[cpat]():
                        if stack_hi == 0:
                            var bounds = sbt_stack_bounds()
                            stack_lo = bounds.low
                            stack_hi = bounds.high
                    comptime if limited:
                        start = confirm_span_limited[pattern=cpat](
                            input, start, end, stack_lo, stack_hi, steps_addr
                        )
                    else:
                        start = confirm_span[pattern=cpat](
                            input, start, end, stack_lo, stack_hi
                        )
            if start < 0:
                return -1
        comptime if Self._sem_needs_som:
            if not self._long_enough(id, start, end):
                return -1
        return start

    def _long_enough(self, id: Int, start: Int, end: Int) -> Bool:
        """Does the span pass the pattern's `min_length`?"""
        ref sem = global_constant[Self._SEM]()
        var min_length = Int(sem.unsafe_get(SEM_STRIDE * id + SEM_MIN_LEN))
        return min_length < 0 or end - start >= min_length

    def scan[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetMatch]:
        """Span overload of scan()."""
        return self._scan_from[ranged=False](input, 0)

    def scan(
        self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[SetMatch]:
        """`scan` over the window `[pos, endpos)` (see the Span
        overload)."""
        return self.scan(input.as_bytes(), pos, endpos)

    def scan[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> List[
        SetMatch
    ]:
        """Every (id, end) of a match that STARTS at or after `pos`, in the
        input cut at `endpos` — Python's `pos` / `endpos`: the bytes before
        `pos` are not matched but stay visible to `^`, `\\b` and lookbehind,
        while `endpos` is the end of the input to `$`, `\\b` and lookahead.
        Offsets are into `input`, and out-of-range values are clamped.

        A set without `^`, `\\b` or `\\B` scans at the speed of `scan(input)`.
        With one, the automata are not given the start they were built for:
        a scan from `pos > 0` adds one reverse walk per reported end, or
        runs on the tagged Pike VM where the set has no reverse automaton.
        (`(?m)^` alone costs that only when no newline precedes `pos`.)
        """
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return List[SetMatch]()
        return self._scan_from[ranged=True](input[: w[1]], w[0])

    def is_match(self, input: String) -> Bool:
        """Whether `scan(input)` would report anything; stops at the first
        match."""
        return self.is_match(input.as_bytes())

    def is_match[origin: Origin, //](self, input: Span[Byte, origin]) -> Bool:
        """Span overload of is_match()."""
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        var want = Self._Wanted[ImmOrigin(origin)](bytes, all=False)
        return self._want[ranged=False](bytes, 0, want)

    def is_match(self, input: String, pos: Int, endpos: Int = Int.max) -> Bool:
        """`is_match` over the window `[pos, endpos)` (see `scan`)."""
        return self.is_match(input.as_bytes(), pos, endpos)

    def is_match[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> Bool:
        """`is_match` over the window `[pos, endpos)` (see `scan`)."""
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return False
        var cut = Span[Byte, ImmOrigin(origin)](input)[: w[1]]
        var want = Self._Wanted[ImmOrigin(origin)](cut, all=False)
        return self._want[ranged=True](cut, w[0], want)

    def matched_ids(self, input: String) -> List[Int]:
        """The ids `scan(input)` would report, each once, ascending; stops
        once every id has matched."""
        return self.matched_ids(input.as_bytes())

    def matched_ids[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[Int]:
        """Span overload of matched_ids()."""
        var bytes = Span[Byte, ImmOrigin(origin)](input)
        var want = Self._Wanted[ImmOrigin(origin)](bytes, all=True)
        _ = self._want[ranged=False](bytes, 0, want)
        return _seen_ids(want.seen)

    def matched_ids(
        self, input: String, pos: Int, endpos: Int = Int.max
    ) -> List[Int]:
        """`matched_ids` over the window `[pos, endpos)` (see `scan`)."""
        return self.matched_ids(input.as_bytes(), pos, endpos)

    def matched_ids[
        origin: Origin, //
    ](self, input: Span[Byte, origin], pos: Int, endpos: Int = Int.max) -> List[
        Int
    ]:
        """`matched_ids` over the window `[pos, endpos)` (see `scan`)."""
        var w = _window(len(input), pos, endpos)
        if w[0] > w[1]:
            return List[Int]()
        var cut = Span[Byte, ImmOrigin(origin)](input)[: w[1]]
        var want = Self._Wanted[ImmOrigin(origin)](cut, all=True)
        _ = self._want[ranged=True](cut, w[0], want)
        return _seen_ids(want.seen)

    # --- Verbs with a step limit --------------------------------------------

    def try_scan(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetMatch]:
        """`scan`, or `MatchLimitExceeded` once the call has done `max_steps`
        steps without an answer: for untrusted input and a set with a
        backreference or lookaround, whose candidates take work that is not
        linear in the input to confirm. An answer is always the one `scan`
        gives, and a call that ran out never returns a part of it.

        `max_steps` covers the whole call and every pattern of the set. A
        step is one state of a pattern visited while confirming (as in
        `Regex.try_search`), or one byte read back from a reported end to
        find where its matches start. The scan that finds the candidates is
        not counted, and a set without anything to confirm never raises."""
        return self.try_scan(input.as_bytes(), pos, endpos, max_steps=max_steps)

    def try_scan[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetMatch]:
        """`try_scan` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.scan(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return List[SetMatch]()
            var spans = self._scan_som_from[ranged=True, limited=True](
                input[: w[1]], w[0], Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return _ends_of(spans)

    def try_scan_som(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetSpan]:
        """`scan_som` within `max_steps` steps (see `try_scan`)."""
        return self.try_scan_som(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_scan_som[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetSpan]:
        """`try_scan_som` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.scan_som(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return List[SetSpan]()
            var spans = self._scan_som_from[ranged=True, limited=True](
                input[: w[1]], w[0], Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return spans^

    def try_scan_spans(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetSpan]:
        """`scan_spans` within `max_steps` steps (see `try_scan`)."""
        return self.try_scan_spans(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_scan_spans[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetSpan]:
        """`try_scan_spans` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.scan_spans(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return List[SetSpan]()
            var cut = input[: w[1]]
            var at = Int(Pointer(to=steps))
            var spans = self._spans_of[limited=True](
                cut,
                self._scan_som_from[ranged=True, limited=True](cut, w[0], at),
                at,
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return spans^

    def try_scan_combined(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetMatch]:
        """`scan_combined` within `max_steps` steps (see `try_scan`)."""
        return self.try_scan_combined(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_scan_combined[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[SetMatch]:
        """`try_scan_combined` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.scan_combined(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return List[SetMatch]()
            var reports = self._scan_for_combos[ranged=True, limited=True](
                input[: w[1]], w[0], Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return evaluate_combinations[
                rpn=Self._COMBO_RPN,
                num_combos=Self._num_combos,
                num_patterns=Self.num_patterns,
            ](reports, w[0])

    def try_is_match(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> Bool:
        """`is_match` within `max_steps` steps (see `try_scan`)."""
        return self.try_is_match(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_is_match[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> Bool:
        """`try_is_match` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.is_match(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return False
            var cut = Span[Byte, ImmOrigin(origin)](input)[: w[1]]
            var want = Self._Wanted[ImmOrigin(origin)](cut, all=False)
            var found = self._want[ranged=True, limited=True](
                cut, w[0], want, Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return found

    def try_matched_ids(
        self,
        input: String,
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[Int]:
        """`matched_ids` within `max_steps` steps (see `try_scan`)."""
        return self.try_matched_ids(
            input.as_bytes(), pos, endpos, max_steps=max_steps
        )

    def try_matched_ids[
        origin: Origin, //
    ](
        self,
        input: Span[Byte, origin],
        pos: Int = 0,
        endpos: Int = Int.max,
        *,
        max_steps: Int,
    ) raises MatchLimitExceeded -> List[Int]:
        """`try_matched_ids` over a byte span."""
        comptime if not Self._needs_confirm:
            return self.matched_ids(input, pos, endpos)
        else:
            var steps = _step_counter(max_steps)
            var w = _window(len(input), pos, endpos)
            if w[0] > w[1]:
                return List[Int]()
            var cut = Span[Byte, ImmOrigin(origin)](input)[: w[1]]
            var want = Self._Wanted[ImmOrigin(origin)](cut, all=True)
            _ = self._want[ranged=True, limited=True](
                cut, w[0], want, Int(Pointer(to=steps))
            )
            if steps < 0:
                raise MatchLimitExceeded.steps
            return _seen_ids(want.seen)

    def _want[
        origin: ImmOrigin, //, ranged: Bool, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        lo: Int,
        mut want: Self._Wanted[origin],
        steps_addr: Int = 0,
    ) -> Bool:
        """Feed `want` the reports of the matches that start at or after
        `lo` until it has every id it wants; whether it got there. The scan
        itself stops, except where a report is only a candidate (a widened
        id, `min_length`, a window with left context): those take a full
        scan, and stop at the reverse walks and confirms, which are what is
        expensive there."""
        if want.left <= 0:
            return False  # every id is QUIET
        comptime if Self._needs_confirm or Self._sem_needs_som:
            return self._want_confirmed[ranged=ranged, limited=limited](
                input, lo, want, steps_addr
            )
        else:
            comptime if ranged and Self._left_ctx != 0:
                if lo > 0 and not self._starts_fresh(input, lo):
                    comptime if Self._use_rdfa:
                        return self._want_confirmed[ranged=ranged](
                            input, lo, want
                        )
                    else:
                        var rest = set_pike_scan_until(
                            self._nfa, input, want, lo
                        )
                        return want.enough(rest)
            want.base = lo
            var rest = self._scan_ladder_until(
                span_cut(input, lo, len(input)), want
            )
            return want.left <= 0 or want.enough(rest)

    def _want_confirmed[
        origin: ImmOrigin, //, ranged: Bool, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        lo: Int,
        mut want: Self._Wanted[origin],
        steps_addr: Int = 0,
    ) -> Bool:
        """`_want` over candidates: start-of-match and the exact confirm
        for one id at a time, and only for ids still wanted."""
        var stack_lo = 0
        var stack_hi = 0
        var asking = SBT_BUDGET
        comptime if Self._use_rdfa:
            var reports = self._scan_raw_from[ranged=ranged](input, lo)
            var starts = List[Int](fill=-1, length=Self.num_patterns)
            var walked = -1
            comptime plain = not Self._needs_confirm and not Self._sem_needs_som
            var left = WINDOW_WALK_BUDGET * (len(input) - lo + 1)
            for m in reports:
                comptime if limited:
                    if _out_of_steps(steps_addr):
                        return False
                if not want.open(m.id, m.end):
                    continue
                if not self._end_live[limited=limited](
                    input, m.id, m.end, stack_lo, stack_hi, asking, steps_addr
                ):
                    continue
                if walked != m.end:
                    # One walk serves every id reporting at this end.
                    walked = m.end
                    for k in range(Self.num_patterns):
                        starts[k] = -1
                    var read = m.end - reverse_som[
                        d=Self._rdfa_v,
                        table=Self._RD_TABLE,
                        pool=Self._RD_POOL,
                        slices=Self._RD_SLICES,
                        bounded=ranged,
                    ](input, m.end, Self.num_patterns, starts, lo)
                    left -= read
                    comptime if limited:
                        if not take_steps(steps_addr, read):
                            return False
                    comptime if plain:
                        if left < 0:
                            var rest = set_pike_scan_until(
                                self._nfa, input, want, lo
                            )
                            return want.left <= 0 or want.enough(rest)
                var start = starts[m.id]
                if start >= lo:
                    start = self._gate_start[limited=limited](
                        input,
                        m.id,
                        start,
                        m.end,
                        stack_lo,
                        stack_hi,
                        steps_addr,
                    )
                if start >= lo and want.take(m.id):
                    return True
        else:
            for sp in set_pike_som_scan(self._nfa, input, lo):
                comptime if limited:
                    if _out_of_steps(steps_addr):
                        return False
                if (
                    want.open(sp.id, sp.end)
                    and self._end_live[limited=limited](
                        input,
                        sp.id,
                        sp.end,
                        stack_lo,
                        stack_hi,
                        asking,
                        steps_addr,
                    )
                    and self._gate_start[limited=limited](
                        input,
                        sp.id,
                        sp.start,
                        sp.end,
                        stack_lo,
                        stack_hi,
                        steps_addr,
                    )
                    >= 0
                    and want.take(sp.id)
                ):
                    return True
        return False

    def _scan_from[
        origin: Origin, //, ranged: Bool
    ](self, input: Span[Byte, origin], lo: Int) -> List[SetMatch]:
        """`scan` of the matches that start at or after `lo`; `ranged` as
        in `_scan_som_from`."""
        comptime if not Self._has_sem and not Self._needs_confirm:
            return self._scan_ends_from[ranged=ranged](input, lo)
        elif Self._sem_needs_som or Self._needs_confirm:
            # Confirmation and min_length both need starts; drop them
            # again to keep scan()'s return type.
            return _ends_of(self._scan_som_from[ranged=ranged](input, lo))
        else:
            return apply_semantics[
                tbl=Self._SEM, num_patterns=Self.num_patterns
            ](self._scan_ends_from[ranged=ranged](input, lo))

    def _confirm[
        origin: Origin, //, limited: Bool = False
    ](
        self,
        input: Span[Byte, origin],
        var spans: List[SetSpan],
        mut stack_lo: Int,
        mut stack_hi: Int,
        mut asking: Int,
        steps_addr: Int = 0,
    ) -> List[SetSpan]:
        """Drop candidate reports the exact engine cannot reproduce, and
        move the survivors' starts to the exact pattern's.

        Only ids whose pattern was widened are checked; everything else
        passes straight through, and when no pattern was widened the whole
        pass compiles away. A widened id's candidate start is the
        SUPERSET's leftmost start, which can lie left of the real one, so
        the span carries the start `confirm_span` found instead.
        """
        comptime if not Self._needs_confirm:
            return spans^
        else:
            var out = List[SetSpan](capacity=len(spans))
            for sp in spans:
                comptime if limited:
                    if _out_of_steps(steps_addr):
                        break
                comptime if not Self._use_rdfa:
                    if not self._end_live[limited=limited](
                        input,
                        sp.id,
                        sp.end,
                        stack_lo,
                        stack_hi,
                        asking,
                        steps_addr,
                    ):
                        continue
                var start = sp.start
                var keep = True
                comptime for k in range(len(Self._confirm_ids)):
                    comptime cid = Self._confirm_ids[k]
                    comptime cpat = Self.patterns[cid]
                    if sp.id == cid:
                        comptime if confirm_guarded[cpat]():
                            if stack_hi == 0:
                                var bounds = sbt_stack_bounds()
                                stack_lo = bounds.low
                                stack_hi = bounds.high
                        comptime if limited:
                            start = confirm_span_limited[pattern=cpat](
                                input,
                                sp.start,
                                sp.end,
                                stack_lo,
                                stack_hi,
                                steps_addr,
                            )
                        else:
                            start = confirm_span[pattern=cpat](
                                input, sp.start, sp.end, stack_lo, stack_hi
                            )
                        keep = start >= 0
                if keep:
                    out.append(SetSpan(sp.id, start, sp.end))
            return out^

    def _scan_ends_from[
        origin: Origin, //, ranged: Bool
    ](self, input: Span[Byte, origin], lo: Int) -> List[SetMatch]:
        """The reports of the matches that start at or after `lo`, before
        any semantic filtering or confirm."""
        var reports = self._scan_raw_from[ranged=ranged](input, lo)
        comptime if ranged and Self._left_ctx != 0:
            comptime if Self._use_rdfa:
                if lo > 0 and not self._starts_fresh(input, lo):
                    return self._drop_before(input, lo, reports^)
        return reports^

    def _drop_before[
        origin: Origin, //
    ](
        self, input: Span[Byte, origin], lo: Int, var reports: List[SetMatch]
    ) -> List[SetMatch]:
        """The reports a match starting at or after `lo` has, by the reverse
        DFA — on the Pike VM from `lo` once the walks have read
        `WINDOW_WALK_BUDGET` bytes per input byte: a walk per end is
        quadratic where many ends reach far back."""
        var left = WINDOW_WALK_BUDGET * (len(input) - lo + 1)
        var starts = List[Int](fill=-1, length=Self.num_patterns)
        var w = 0
        var i = 0
        while i < len(reports):
            var end = reports[i].end
            for k in range(Self.num_patterns):
                starts[k] = -1
            left -= end - reverse_som[
                d=Self._rdfa_v,
                table=Self._RD_TABLE,
                pool=Self._RD_POOL,
                slices=Self._RD_SLICES,
                bounded=True,
            ](input, end, Self.num_patterns, starts, lo)
            if left < 0:
                return set_pike_scan(self._nfa, input, lo)
            while i < len(reports) and reports[i].end == end:
                if starts[reports[i].id] >= lo:
                    reports[w] = reports[i]
                    w += 1
                i += 1
        reports.shrink(w)
        return reports^

    def _scan_raw_from[
        origin: Origin, //, ranged: Bool
    ](self, input: Span[Byte, origin], lo: Int) -> List[SetMatch]:
        """`_scan_raw` of the matches that start at or after `lo` — or, on
        an anchored set with a reverse DFA, a superset: it can hold reports
        of a match starting at `lo - 1`, which `_with_starts` drops."""
        comptime if not ranged:
            return self._scan_raw(input)
        else:
            var cut = lo
            comptime if Self._left_ctx != 0:
                if lo > 0 and not self._starts_fresh(input, lo):
                    comptime if Self._use_rdfa:
                        # One byte of context is all an anchor looks at.
                        cut = lo - 1
                    else:
                        return set_pike_scan(self._nfa, input, lo)
            var reports = self._scan_ladder(span_cut(input, cut, len(input)))
            for i in range(len(reports)):
                reports[i].end += cut
            return self._at_boundaries(input, reports^)

    @always_inline
    def _starts_fresh[
        origin: Origin, //
    ](self, input: Span[Byte, origin], lo: Int) -> Bool:
        """Whether `input[lo:]` (`lo > 0`) is an input like any other:
        nothing left of a match start can matter to this set, or all that
        can is a newline and there is one."""
        comptime if Self._left_ctx == 1:
            return input.unsafe_get(lo - 1) == CHAR_NEWLINE
        else:
            return Self._left_ctx == 0

    def _scan_raw[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetMatch]:
        """The engine ladder plus the UTF-8 boundary gate, before any
        semantic filtering."""
        return self._at_boundaries(input, self._scan_ladder(input))

    def _at_boundaries[
        origin: Origin, //
    ](self, input: Span[Byte, origin], var reports: List[SetMatch]) -> List[
        SetMatch
    ]:
        """The UTF-8 boundary gate.

        A UTF-8-mode pattern must never report an end offset that is
        mid-codepoint — strictly inside a well-formed multi-byte
        sequence (`inside_char`, the rule the Pike oracle shares).
        Only a zero-width match can land there (a non-empty (?u) match
        consumes whole codepoints); a match ending before a STRAY
        continuation byte is real and is kept. Byte-mode ids in a mixed
        set, and those with a byte part, pass through untouched.
        Compiles away entirely for byte-only sets.

        The unicode flags are read from the NFA materialized once in
        `__init__`, and the list is compacted in place only when a report
        is actually dropped — the common case (valid UTF-8, no zero-width
        matches) costs one pass over the ends and no allocation."""
        comptime if _union_any_unicode(Self.nfa):
            ref uni = self._nfa.pattern_unicode
            var w = 0
            for i in range(len(reports)):
                var m = reports[i]
                if m.id < len(uni) and uni[m.id] and inside_char(input, m.end):
                    continue
                if w != i:
                    reports[w] = m
                w += 1
            while len(reports) > w:
                _ = reports.pop()
            return reports^
        else:
            return reports^

    def _scan_ladder[
        origin: Origin, //
    ](self, input: Span[Byte, origin]) -> List[SetMatch]:
        """The engine ladder itself."""
        var gate = KeepScanning()
        return self._scan_ladder_until(input, gate)

    @always_inline
    def _scan_ladder_until[
        origin: Origin, G: ReportGate, //
    ](self, input: Span[Byte, origin], mut gate: G) -> List[SetMatch]:
        """The engine ladder, stopping when `gate` has enough: what is
        left in the result is then still for `gate` to take, unsorted and
        with duplicates."""
        comptime if Self._use_index:
            return index_scan_until[shapes=Self._INDEX_SHAPES](
                Self._INDEX.ptr(), input, gate
            )
        elif Self._use_ac:
            return ac_scan_until[
                v=Self._ac_v,
                table=Self._AC_TABLE,
                cls=Self._AC_CLS,
                rep=Self._AC_REP,
                pool=Self._AC_POOL,
            ](input, gate)
        elif Self._use_bitnfa:
            return bitnfa_scan_until[
                d=Self._bitnfa,
                reach=Self._BN_REACH,
                ex_data=Self._BN_EX,
                ex_idx=Self._BN_EXIDX,
                pool=Self._BN_POOL,
                slices=Self._BN_SLICES,
            ](input, gate)
        elif Self._use_pike:
            return set_pike_scan_until(self._nfa, input, gate)
        elif Self._use_rose:
            comptime if G.EARLY and (Self._parts.valid or Self._has_residual):
                return self._take_turns(input, gate)
            comptime if Self._use_whole:
                if len(input) < ROSE_LEAST:
                    return dfas_scan_until[count=Self._DFA_COUNT](
                        Self._DFA.ptr(), input, gate
                    )
            var left = False
            var reports = rose_scan_until[
                shapes=Self._ROSE_SHAPES, or_leave=Self._use_whole
            ](
                Self._ROSE_INDEX.ptr(),
                Self._ROSE_TABLES.ptr(),
                input,
                gate,
                left,
            )
            comptime if Self._use_whole:
                if left:
                    return dfas_scan_until[count=Self._DFA_COUNT](
                        Self._DFA.ptr(), input, gate
                    )
            comptime if Self._parts.valid:
                reports = merge_reports(
                    reports^,
                    dfas_scan_until[count=Self._DFA_COUNT](
                        Self._DFA.ptr(), input, gate
                    ),
                )
            comptime if Self._has_residual:
                reports = merge_reports(
                    reports^, self._scan_residual(input, gate)
                )
            return reports^
        elif Self._has_residual:
            comptime if G.EARLY:
                return self._take_turns(input, gate)
            else:
                return merge_reports(
                    dfas_scan_until[count=Self._DFA_COUNT](
                        Self._DFA.ptr(), input, gate
                    ),
                    self._scan_residual(input, gate),
                )
        else:
            return dfas_scan_until[count=Self._DFA_COUNT](
                Self._DFA.ptr(), input, gate
            )

    def _take_turns[
        origin: Origin, G: ReportGate, //
    ](self, input: Span[Byte, origin], mut gate: G) -> List[SetMatch]:
        """A set with several engines, for a verb that may stop early: each
        goes a stretch, small at first, then the next one, so that what one of
        them finds early does not wait for the others to get through."""
        var out = List[SetMatch]()
        comptime ROSE = Self._use_rose
        # Without literals the automata are the engine, not the parts.
        comptime AUTOMATA = Self._parts.valid or not ROSE
        var rose = RoseScan[Self._ROSE_SHAPES](
            Self._ROSE_INDEX.ptr(), Self._ROSE_TABLES.ptr()
        )
        rose.over = not ROSE
        var automata = DFAScan[Self._DFA_COUNT](Self._DFA.ptr())
        automata.over = not AUTOMATA
        var n = len(input)
        var limit = TOGETHER_MOST
        var next_head = limit
        while True:
            comptime if ROSE:
                if not rose.over:
                    # Hardly slower for the longer look.
                    rose.advance(input, 2 * limit, gate, out)
                    if gate.enough(out):
                        return out^
            comptime if AUTOMATA:
                if not automata.over:
                    automata.advance(input, limit, gate, out)
                    if gate.enough(out):
                        return out^
            comptime if Self._has_residual:
                # The rest cannot be stopped halfway: it gets a head of the
                # input, one four times as long later, and all of it in the
                # end.
                if limit >= next_head and limit <= n // 16:
                    next_head = 4 * limit
                    gate.only_until(limit - HEAD_MARGIN)
                    var head = self._scan_residual(
                        span_cut(input, 0, limit), gate
                    )
                    var over = gate.enough(head)
                    gate.only_until(Int.max)
                    if over:
                        return head^
            if rose.over and automata.over:
                break
            limit += min(3 * limit, 1 << 16)
        comptime if Self._has_residual:
            return self._scan_residual(input, gate)
        else:
            return out^
