"""Aho-Corasick lane: all-literal sets that outgrow the Teddy engine.

The bucketed Teddy lane (set_literal.mojo) verifies every literal in a
flagged bucket, comptime-unrolled, which is why it stops at
`LITSET_MAX` = 64 patterns. Past that a literal set still deserves better
than the general automata lanes: one Aho-Corasick automaton reports every
literal in a single table walk, with build cost linear in the total
literal length instead of the multi-accept DFA's subset construction.

Construction (all at compile time):

1. **Extract** the literal chains from the union NFA — the same walk the
   Teddy lane uses (`extract_literal_chains`), with the wider caps.
2. **Byte classes.** Only bytes that appear in some literal matter; every
   other byte shares class 0, which always leads back to the root. A
   caseless position's two bytes ({a, A}) collapse into ONE class when no
   literal anywhere needs them distinguished — that is the common
   all-`(?i)` set, and it makes caselessness free.
3. **Trie** over classes. A caseless position whose two bytes did NOT
   collapse expands into two alternative paths, because the same trie
   node reached by two different bytes can need two different failure
   links (`(?i)ab` + `A`: via 'A' the node's failure is the `A` literal's
   node, via 'a' it is the root). Distinct paths keep node identity
   equal to "the string read so far", which is what the failure function
   is defined over. The expansion is exponential in the number of such
   positions, so a literal with more than `AC_CASELESS_POS_MAX` of them
   declines the lane (`AC_NODE_CAP` catches the rest).
4. **Failure links + goto completion**, breadth-first: a node's missing
   transitions are filled from its failure node's ALREADY COMPLETED row,
   one SIMD select per node rather than one operation per (node, class).
   The walker therefore never chases a failure link.
5. **Output links folded in.** Each node's report slice is its own ids
   merged with its failure node's finished slice, so a state's slice
   already names every literal ending there ("she" reports "he" too).
   Slices are sorted ascending, deduped, and shared through a flat pool.

The report stream is the set contract by construction: ends are emitted
in increasing position order, ids ascend within a position, and no
(id, end) repeats — no sort pass, unlike the Teddy lane. Everything
downstream (`scan_som`, `scan_spans`, SINGLEMATCH, combinations) is a
filter over that stream, so it works here unchanged.

Deliberate deviation from set_dfa.mojo: states are NOT permuted so that
reporting states come first. That permutation buys an integer compare in
place of one load per byte, and costs one extra comptime list lookup per
table entry — on an 8000-node automaton that is seconds of compile time
for a load that stays in L1. The per-state (offset, length) descriptor
pair is read instead.

Caps (all comptime, all "decline the lane and fall through"):
- `AC_MAX` patterns, `AC_ENTRY_MAX` literal entries (alternation arms),
- `AC_NODE_CAP` trie nodes, `AC_TABLE_CAP` table entries and
  `AC_POOL_CAP` report-pool entries — the last two are really
  symbol-length bounds: both arrays travel as `Array` comptime
  parameters and Mojo mangles parameter values into symbol names (see
  RoseView's note in set_rose.mojo). The pool needs its own cap because
  it is not bounded by the node count: suffix-chained literals (`a`,
  `aa`, `aaa`, ...) grow it quadratically while the node count stays
  linear,
- `AC_CLASS_MAX` byte classes, so the class map stays one byte wide.
"""

from std.builtin.globals import global_constant
from std.collections import Array

from .static_bytes import filled_string
from .nfa import NFA
from .set_literal import extract_literal_chains
from .set_pike import KeepScanning, ReportGate, SetMatch
from .simd_kernels import (
    AccelKind,
    NIBBLE_TABLE_SIZE,
    build_class_masks,
    find_in_class,
    nibble_table_from,
)

comptime AC_MAX = 4096
"""Pattern-count ceiling for the lane (the plan's phase-1.3 number)."""

comptime AC_ENTRY_MAX = 4 * AC_MAX
"""Literal ENTRY ceiling: one pattern can contribute several arms."""

comptime AC_NODE_CAP = 32768
"""Trie nodes. Also keeps state ids inside UInt16."""

comptime AC_TABLE_CAP = 1 << 17
"""Table entries (states x classes). A symbol-length bound, not a memory
one: the table travels as an `Array` comptime parameter and Mojo
mangles parameter values into symbol names (~4 chars per element), which
the linker refuses past a few MB (set_rose.mojo's RoseView note has the
measurement). 131072 is exactly the largest table proven to link today —
the multi-accept DFA at MDFA_STATE_CAP is 512 states x 256 bytes =
131072 entries. Raising it needs a measured link at the new size, not
arithmetic."""

comptime AC_POOL_CAP = 16384
"""Flat report-pool entries, i.e. the sum of every state's slice length.

Also a symbol-length bound. Unlike the table this is NOT bounded by the
node count: literals that chain by suffix (`a`, `aa`, `aaa`, ...) put a
report on every node of the chain, so the pool grows as O(n^2) in the
number of literals while the node and table caps stay comfortable."""

comptime AC_CLASS_MAX = 255
"""Byte classes, so the 256-entry class map stays UInt8."""

comptime AC_CASELESS_POS_MAX = 12
"""Caseless positions per literal that need path expansion (positions
whose case pair collapsed into one class cost nothing and don't count)."""

comptime _AC_ACCEL_MAX_BYTES = 96
"""Root-acceleration is pointless once the first-byte set is this
crowded — the scan would stop on nearly every byte anyway."""

comptime _Row = SIMD[DType.uint16, 256]
"""One trie/DFA row: transition per byte class. Whole-vector ops and
lane access are interpreter-native (~1µs) where List access is ~50µs,
so rows are vectors and the failure completion is one `select`."""

comptime _CASELESS_BIT = 0x100


struct ACView(Copyable, Movable):
    """Scalars the runtime walker needs. Deliberately POD — no List
    fields, because every List parameter costs ~1 MB of mangled symbol
    regardless of how few elements it holds (set_rose.mojo has the
    measurement)."""

    var num_states: Int
    var num_classes: Int
    var accel: Bool
    var accel_kind: AccelKind
    var accel_t0: SIMD[DType.uint8, NIBBLE_TABLE_SIZE]
    var accel_t1: SIMD[DType.uint8, NIBBLE_TABLE_SIZE]

    def __init__(out self):
        self.num_states = 1
        self.num_classes = 1
        self.accel = False
        self.accel_kind = AccelKind.shufti
        self.accel_t0 = SIMD[DType.uint8, NIBBLE_TABLE_SIZE](0)
        self.accel_t1 = SIMD[DType.uint8, NIBBLE_TABLE_SIZE](0)


struct ACSet(Copyable, Movable):
    """Comptime-computed Aho-Corasick automaton. Only ever exists as a
    comptime value; the runtime walker reads the materialized
    Array forms (ac_*_arr)."""

    var valid: Bool
    var num_states: Int
    var num_classes: Int
    var class_map: List[Int]  # 256 entries: byte -> class (0 = other)
    var rows: List[_Row]  # one row per state, indexed by class
    var pool: List[Int]  # flat report ids (sorted asc, deduped)
    var rep_off: List[Int]  # per state
    var rep_len: List[Int]  # per state
    var accel: Bool
    var accel_kind: AccelKind
    var accel_t0: List[Int]  # NIBBLE_TABLE_SIZE entries
    var accel_t1: List[Int]

    def __init__(out self):
        """Invalid placeholder sized so every downstream Array
        stays nonzero-length."""
        self.valid = False
        self.num_states = 1
        self.num_classes = 1
        self.class_map = List[Int](fill=0, length=256)
        self.rows = [_Row(0)]
        self.pool = List[Int](fill=0, length=1)
        self.rep_off = List[Int](fill=0, length=1)
        self.rep_len = List[Int](fill=0, length=1)
        self.accel = False
        self.accel_kind = AccelKind.shufti
        self.accel_t0 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
        self.accel_t1 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)


def _merge_id(
    mut lists: List[List[Int]], mut lens: List[Int], k: Int, id: Int
) -> Int:
    """Comptime: index of the list `lists[k] + {id}` (sorted, deduped),
    creating it when new."""
    var cur = lists[k].copy()
    for v in cur:
        if v == id:
            return k
    var out = List[Int]()
    var placed = False
    for v in cur:
        if not placed and id < v:
            out.append(id)
            placed = True
        out.append(v)
    if not placed:
        out.append(id)
    lens.append(len(out))
    lists.append(out^)
    return len(lists) - 1


def _merge_lists(
    mut lists: List[List[Int]], mut lens: List[Int], a: Int, b: Int
) -> Int:
    """Comptime: index of the sorted, deduped union of two id lists."""
    if a == 0:
        return b
    if b == 0:
        return a
    var la = lists[a].copy()
    var lb = lists[b].copy()
    var out = List[Int]()
    var i = 0
    var j = 0
    while i < len(la) or j < len(lb):
        if i >= len(la):
            out.append(lb[j])
            j += 1
        elif j >= len(lb):
            out.append(la[i])
            i += 1
        elif la[i] == lb[j]:
            out.append(la[i])
            i += 1
            j += 1
        elif la[i] < lb[j]:
            out.append(la[i])
            i += 1
        else:
            out.append(lb[j])
            j += 1
    lens.append(len(out))
    lists.append(out^)
    return len(lists) - 1


def build_ac(
    nfa: NFA,
    num_patterns: Int,
    enabled: Bool,
    pool_cap: Int = AC_POOL_CAP,
    table_cap: Int = AC_TABLE_CAP,
) -> ACSet:
    """Comptime: build the Aho-Corasick automaton for an all-literal set.

    Returns an invalid placeholder when disabled, when the set is not
    entirely literal, or when any cap is exceeded — the caller then falls
    through to the next lane.

    `pool_cap` / `table_cap` default to the module constants and exist so
    tests can drive the decline paths on a small set instead of building
    a 16k-state NFA to trip a real cap.
    """
    var result = ACSet()
    if not enabled:
        return result^
    if num_patterns < 1 or num_patterns > AC_MAX:
        return result^
    var ls = extract_literal_chains(nfa, num_patterns, AC_MAX, AC_ENTRY_MAX)
    if not ls.valid:
        return result^
    var n_entries = len(ls.lits)

    # --- Flatten the entries: byte in bits 0-7, caseless in bit 8. -------
    # Nested-list indexing copies the inner list, so each entry is read
    # exactly once here and everything below runs off flat lists — walked
    # through raw pointers: a pointer access is ~0.5 us in the comptime
    # interpreter where `list[i]` is ~50, and a thousand-literal set makes
    # several passes over every byte.
    var flat = List[Int]()
    var starts = List[Int]()
    var lens = List[Int]()
    var max_len = 0
    for i in range(n_entries):
        var bytes = ls.lits[i].copy()
        var cl = ls.caseless[i].copy()
        var bp = bytes.unsafe_ptr()
        var clp = cl.unsafe_ptr()
        starts.append(len(flat))
        lens.append(len(bytes))
        if len(bytes) > max_len:
            max_len = len(bytes)
        for j in range(len(bytes)):
            flat.append(
                bp[unsafe_offset=j]
                | (_CASELESS_BIT if clp[unsafe_offset=j] else 0)
            )
    var nflat = len(flat)
    var flat_p = flat.unsafe_ptr()
    var starts_p = starts.unsafe_ptr()
    var lens_p = lens.unsafe_ptr()
    var ids_p = ls.ids.unsafe_ptr()

    # --- Which case pairs can collapse into one class? ------------------
    # A pair collapses when no literal needs its two bytes distinguished:
    # then the automaton may treat them as the same symbol everywhere.
    var exact_used = List[Bool](fill=False, length=256)
    var fold_used = List[Bool](fill=False, length=256)
    var exact_p = exact_used.unsafe_ptr()
    var fold_p = fold_used.unsafe_ptr()
    for k in range(nflat):
        var v = flat_p[unsafe_offset=k]
        if (v & _CASELESS_BIT) != 0:
            fold_p[unsafe_offset=v & 0xFF] = True
        else:
            exact_p[unsafe_offset=v & 0xFF] = True
    var collapsed = List[Bool](fill=False, length=256)
    var collapsed_p = collapsed.unsafe_ptr()
    # Caseless entries always store the LOWERCASE byte of an ASCII letter
    # pair (_charset_filter_byte guarantees it); the range test says so
    # out loud rather than relying on that invariant holding forever.
    for b in range(ord("a"), ord("z") + 1):
        if fold_used[b]:
            if not exact_used[b] and not exact_used[b - 32]:
                collapsed[b] = True

    # Path expansion is exponential in the positions that did NOT
    # collapse; refuse early rather than building a huge trie.
    for i in range(n_entries):
        var k = 0
        var base = starts_p[unsafe_offset=i]
        for j in range(lens_p[unsafe_offset=i]):
            var v = flat_p[unsafe_offset=base + j]
            if (v & _CASELESS_BIT) != 0 and not collapsed_p[
                unsafe_offset=v & 0xFF
            ]:
                k += 1
        if k > AC_CASELESS_POS_MAX:
            return result^

    # --- Byte classes ---------------------------------------------------
    var class_of = List[Int](fill=0, length=256)
    var class_p = class_of.unsafe_ptr()
    var nclasses = 1  # class 0: every byte no literal ever mentions
    for k in range(nflat):
        var v = flat_p[unsafe_offset=k]
        var b = v & 0xFF
        if (v & _CASELESS_BIT) != 0 and collapsed_p[unsafe_offset=b]:
            if class_p[unsafe_offset=b] == 0:
                class_p[unsafe_offset=b] = nclasses
                class_p[unsafe_offset=b - 32] = nclasses
                nclasses += 1
        else:
            if class_p[unsafe_offset=b] == 0:
                class_p[unsafe_offset=b] = nclasses
                nclasses += 1
            if (v & _CASELESS_BIT) != 0:
                if class_p[unsafe_offset=b - 32] == 0:
                    class_p[unsafe_offset=b - 32] = nclasses
                    nclasses += 1
        if nclasses > AC_CLASS_MAX:
            return result^

    # --- Trie -----------------------------------------------------------
    # A node's row is read and written a cell at a time through
    # `cells` (re-taken when `rows` grows): reading the 512-byte row out
    # of the List, writing a lane and storing it back was ~100 us per
    # trie step.
    var rows: List[_Row] = [_Row(0)]
    var cells = rows.unsafe_ptr().unsafe_bitcast[UInt16]()
    var nrows = 1
    var own = List[Int](fill=0, length=1)  # per node: report-list index
    var lists = List[List[Int]]()
    lists.append(List[Int]())  # index 0 is the empty list
    var list_lens: List[Int] = [0]
    # Per position of the entry being inserted: its class, and for a
    # caseless position that stayed split the alternative class and its
    # bit in the expansion counter.
    var sc_lo = List[Int](unsafe_uninit_length=max_len + 1)
    var sc_hi = List[Int](unsafe_uninit_length=max_len + 1)
    var sc_alt = List[Int](unsafe_uninit_length=max_len + 1)
    var cls_lo = sc_lo.unsafe_ptr()
    var cls_hi = sc_hi.unsafe_ptr()
    var alt_bit = sc_alt.unsafe_ptr()

    for i in range(n_entries):
        var L = lens_p[unsafe_offset=i]
        var base = starts_p[unsafe_offset=i]
        var rid = ids_p[unsafe_offset=i]
        var n_alt = 0
        for j in range(L):
            var v = flat_p[unsafe_offset=base + j]
            var b = v & 0xFF
            cls_lo[unsafe_offset=j] = class_p[unsafe_offset=b]
            if (v & _CASELESS_BIT) != 0 and not collapsed_p[unsafe_offset=b]:
                cls_hi[unsafe_offset=j] = class_p[unsafe_offset=b - 32]
                alt_bit[unsafe_offset=j] = n_alt
                n_alt += 1
            else:
                cls_hi[unsafe_offset=j] = 0
                alt_bit[unsafe_offset=j] = -1

        for m in range(1 << n_alt):
            var cur = 0
            for j in range(L):
                var c = cls_lo[unsafe_offset=j]
                var t = alt_bit[unsafe_offset=j]
                if t >= 0 and ((m >> t) & 1) != 0:
                    c = cls_hi[unsafe_offset=j]
                var nxt = Int(cells[unsafe_offset=cur * 256 + c])
                if nxt == 0:
                    nxt = nrows
                    # Both caps are checked per node rather than after the
                    # trie: a set that will decline should not build the
                    # whole automaton first.
                    if nxt >= AC_NODE_CAP or (nxt + 1) * nclasses > table_cap:
                        return result^
                    rows.append(_Row(0))
                    cells = rows.unsafe_ptr().unsafe_bitcast[UInt16]()
                    nrows += 1
                    own.append(0)
                    cells[unsafe_offset=cur * 256 + c] = UInt16(nxt)
                cur = nxt
            own[cur] = _merge_id(lists, list_lens, own[cur], rid)

    var num_states = nrows

    # --- Failure links, goto completion, folded output links ------------
    # Breadth-first, so a node's failure node is finished before the node
    # itself: its completed row fills the missing transitions (one SIMD
    # select) and its finished report list merges into this one.
    var fail = List[Int](fill=0, length=num_states)
    var fin = List[Int](fill=0, length=num_states)
    var fail_p = fail.unsafe_ptr()
    var fin_p = fin.unsafe_ptr()
    var own_p = own.unsafe_ptr()
    var rows_p = rows.unsafe_ptr()
    # Every node but the root enters the queue exactly once.
    var queue = List[Int](unsafe_uninit_length=num_states + 1)
    var queue_p = queue.unsafe_ptr()
    var qn = 0
    for c in range(1, nclasses):
        var v = Int(cells[unsafe_offset=c])
        if v != 0:
            queue_p[unsafe_offset=qn] = v
            qn += 1
    fin_p[unsafe_offset=0] = own_p[unsafe_offset=0]
    var qi = 0
    while qi < qn:
        var u = queue_p[unsafe_offset=qi]
        qi += 1
        var fu = fail_p[unsafe_offset=u]
        var ubase = u * 256
        var fbase = fu * 256
        for c in range(1, nclasses):
            var v = Int(cells[unsafe_offset=ubase + c])
            if v != 0:
                fail_p[unsafe_offset=v] = Int(cells[unsafe_offset=fbase + c])
                queue_p[unsafe_offset=qn] = v
                qn += 1
        var urow = rows_p[unsafe_offset=u]
        rows_p[unsafe_offset=u] = urow.ne(0).select(
            urow, rows_p[unsafe_offset=fu]
        )
        fin_p[unsafe_offset=u] = _merge_lists(
            lists, list_lens, own_p[unsafe_offset=u], fin_p[unsafe_offset=fu]
        )

    # --- Flat report pool, sharing storage between equal slices ---------
    var pool = List[Int]()
    var list_off = List[Int](fill=-1, length=len(lists))
    var rep_off = List[Int](fill=0, length=num_states)
    var rep_len = List[Int](fill=0, length=num_states)
    var loff_p = list_off.unsafe_ptr()
    var roff_p = rep_off.unsafe_ptr()
    var rlen_p = rep_len.unsafe_ptr()
    for s in range(num_states):
        var k = fin_p[unsafe_offset=s]
        if k == 0:
            continue
        if loff_p[unsafe_offset=k] < 0:
            loff_p[unsafe_offset=k] = len(pool)
            var ids = lists[k].copy()
            for id in ids:
                pool.append(id)
            if len(pool) > pool_cap:
                return result^  # suffix-chained literals: O(n^2) pool
        roff_p[unsafe_offset=s] = loff_p[unsafe_offset=k]
        rlen_p[unsafe_offset=s] = list_lens[k]
    if len(pool) == 0:
        return result^  # no literal ever reports: nothing to run

    # --- Root acceleration ----------------------------------------------
    # At the root every byte outside the first-byte set leads back to the
    # root and reports nothing, so the walker SIMD-scans to the next one.
    var stops = List[Int]()
    var root_done = rows[0]
    for b in range(256):
        if Int(root_done[class_of[b]]) != 0:
            stops.append(b)
    if len(stops) > 0 and len(stops) <= _AC_ACCEL_MAX_BYTES:
        var masks = build_class_masks(stops)
        result.accel = True
        result.accel_kind = masks[0]
        for t in range(NIBBLE_TABLE_SIZE):
            result.accel_t0[t] = Int(masks[1][t])
            result.accel_t1[t] = Int(masks[2][t])

    result.valid = True
    result.num_states = num_states
    result.num_classes = nclasses
    result.class_map = class_of^
    result.rows = rows^
    result.pool = pool^
    result.rep_off = rep_off^
    result.rep_len = rep_len^
    return result^


# --- Comptime materialization helpers ---------------------------------------


def ac_view(d: ACSet) -> ACView:
    """Comptime: the scalar half of a built ACSet."""
    var v = ACView()
    v.num_states = d.num_states
    v.num_classes = d.num_classes
    v.accel = d.accel
    v.accel_kind = d.accel_kind
    v.accel_t0 = nibble_table_from(d.accel_t0, 0)
    v.accel_t1 = nibble_table_from(d.accel_t1, 0)
    return v^


def ac_table_str[n: Int](d: ACSet) -> String:
    """Dense `num_states x num_classes` transition table as `n`
    little-endian UInt16 entries (AC_NODE_CAP keeps every state
    addressable); see static_bytes.mojo for why a string."""
    var out = filled_string(n * 2, 0)
    var p = out.unsafe_ptr_mut()
    var nc = d.num_classes
    for s in range(d.num_states):
        var row = d.rows[s]
        for c in range(nc):
            Pointer(to=p[unsafe_offset=(s * nc + c) * 2]).unsafe_bitcast[
                UInt16
            ]().unsafe_store(row[c])
    return out^


def ac_rep_arr[n: Int](d: ACSet) -> Array[Int32, n]:
    """Per-state report slice, interleaved as (offset, length) so the
    hot-path length test and the offset it needs share a cache line."""
    var arr = Array[Int32, n](fill=0)
    for s in range(d.num_states):
        arr[2 * s] = Int32(d.rep_off[s])
        arr[2 * s + 1] = Int32(d.rep_len[s])
    return arr^


# --- Runtime walker ---------------------------------------------------------


@always_inline
def _ac_emit[
    pn: Int, //, pool: Array[Int32, pn]
](off: Int, count: Int, end: Int, mut out: List[SetMatch]):
    """Append this state's slice at `end` — already sorted and deduped."""
    ref pl = global_constant[pool]()
    for i in range(count):
        out.append(SetMatch(Int(pl.unsafe_get(off + i)), end))


# `@always_inline` for the same reason as `mdfa_scan`: `v` is a
# List-carrying value parameter and `table` a string literal, both
# printed into an out-of-line instantiation's symbol name (macOS ld
# asserts past its maximum symbol length). Inlined, no symbol is emitted.
@always_inline
def ac_scan[
    origin: Origin,
    rn: Int,
    pn: Int,
    //,
    v: ACView,
    table: StringLiteral,
    cls: Array[UInt8, 256],
    rep: Array[Int32, rn],
    pool: Array[Int32, pn],
](input: Span[Byte, origin]) -> List[SetMatch]:
    """Scan the whole input, reporting every (id, end) per the set
    contract. Non-mutating; one pass, one table load per byte.

    Reports come out in contract order for free: ends increase with the
    scan, and each state's slice is sorted ascending and deduped at build
    time.
    """
    var gate = KeepScanning()
    return ac_scan_until[v=v, table=table, cls=cls, rep=rep, pool=pool](
        input, gate
    )


@always_inline
def ac_scan_until[
    origin: Origin,
    rn: Int,
    pn: Int,
    G: ReportGate,
    //,
    v: ACView,
    table: StringLiteral,
    cls: Array[UInt8, 256],
    rep: Array[Int32, rn],
    pool: Array[Int32, pn],
](input: Span[Byte, origin], mut gate: G) -> List[SetMatch]:
    """`ac_scan`, stopping when `gate` has enough (`ReportGate`); what is
    left in the result is for the caller to hand to `gate`."""
    comptime NC = v.num_classes
    var out = List[SetMatch]()
    var tbl = table.ptr().unsafe_bitcast[UInt16]()
    var cm = materialize[cls]()
    var rp = materialize[rep]()
    var input_len = len(input)
    var pos = 0
    var cur = 0
    while pos < input_len:
        comptime if v.accel:
            comptime AK = v.accel_kind
            comptime AT0 = v.accel_t0
            comptime AT1 = v.accel_t1
            if cur == 0:
                # Skipped bytes all lead back to the root, which reports
                # nothing — the skip provably crosses no report.
                pos = find_in_class[kind=AK, t0=AT0, t1=AT1](input, pos)
                if pos >= input_len:
                    break
        var c = Int(cm.unsafe_get(Int(input.unsafe_get(pos))))
        cur = Int(tbl[unsafe_offset=cur * NC + c])
        pos += 1
        var n_rep = Int(rp.unsafe_get(2 * cur + 1))
        if n_rep != 0:
            _ac_emit[pool=pool](Int(rp.unsafe_get(2 * cur)), n_rep, pos, out)
            comptime if G.EARLY:
                if gate.enough(out):
                    return out^
    return out^
