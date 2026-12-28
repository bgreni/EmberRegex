"""Literal index: finds every occurrence of any number of literals.

The set lanes that look for literals (all-literal sets, and the factor
scan of set_rose.mojo) share this matcher. Hyperscan's FDR and Teddy
split the work the same way: a filter that rejects nearly every position
for a fraction of a cycle, and a confirm that looks a surviving position
up in a hash table instead of trying literals one by one. What is
different here is that everything is DATA: the tables are one string
literal per set (`build_lit_index`), read by a few walkers that know
nothing of the literals at compile time. So a set of 1000 literals costs
no more code than a set of ten, and the builder is linear in the total
literal length.

**Two filters**, picked per segment by an estimate of what each costs
(`_plan`), from the byte frequencies the single-pattern prefilters use:

- *Grams* (Wu-Manber): hash the `g` <= 5 bytes at every `s`-th position
  into a byte table. A literal has `s` consecutive grams in the table, so
  whatever its alignment one of them is looked at; with literals of at
  least 7 bytes that is a load, a multiply and a look into the table per 3
  input bytes.
- *Teddy*: a mask per byte over windows of up to 4 bytes, 8 buckets. Faster
  than the grams while the buckets stay pure, which they do for a few dozen
  literals. The masks are two nibble tables, or one table of 64 entries where
  the target looks one up at once (`HAS_TABLE_64`): half the shuffles, but
  bytes that differ by 64 or 128 are the same to it, so every window is rated
  over what its masks really take.

Neither filter is stuck with a literal's prefix: each literal is found by
its rarest window (`_windows`): `openish` by `nish`, not by `open`.

**Confirm.** A surviving position's gram, hashed again, names a slice of
records; a record compares the last 8 bytes of its literal in one masked
load (the mask carries the caseless positions) and the rest, if any, in
8-byte steps.

**Segments.** One two-byte literal among a hundred long ones would force
one-byte steps and two-byte grams on all of them. Literals under
`SHORT_LIT` bytes get a segment, and a pass, of their own when there are
longer ones.

Reports come out in the order of the windows, not of the ends, and one
segment after the other; the caller sorts.
"""

from std.bit import count_trailing_zeros
from std.math import iota, max, min
from std.sys import simd_width_of
from std.sys.intrinsics import masked_load, unlikely

from .nfa import NFA
from .optimize import RANK_SHARES
from .set_ac import AC_ENTRY_MAX, AC_MAX
from .set_literal import extract_literal_chains
from .set_pike import (
    REPORT_INIT_CAP,
    ReportGate,
    SetMatch,
    merge_reports,
    order_reports,
)
from .simd_kernels import (
    HAS_FAST_BYTE_SHUFFLE,
    HAS_TABLE_64,
    nibble_lookup,
    table_lookup_64,
)
from .simd_scan import (
    any_nonzero_lane,
    clear_first_lane,
    first_lane_index,
    lane_bits,
)
from .static_bytes import filled_string

comptime SHORT_LIT = 4
"""Literals shorter than this go to a segment of their own."""
comptime MAX_STEP = 6
"""Largest distance between two looked-at positions. A literal has that
many records, and a larger step leaves less choice of window."""
comptime LONG_GRAM = 5
"""The gram of literals that four letters say too little about: with a step of
four `likeish` is looked for by `like`, too (`_gram_cost`)."""
comptime MAX_CHAIN = 16
"""Literals one gram may lead to: the bound on the work at a position."""
comptime LONG_CHAIN = 24
"""The same for a gram of LONG_GRAM bytes, which fewer positions let through."""
comptime INDEX_MAX_RECORDS = 1 << 15
"""Record numbers are 16 bits."""
comptime TEDDY_MAX = 512
"""Literals a Teddy segment is considered for. Eight buckets hold many
that look alike (`k000z`, `k001z`, ...) and few that do not."""
comptime SPLIT_MAX = 256
"""Most literals for which every split by length is tried."""
comptime TEDDY_GROUPS = 32
"""Different windows the bucket assignment starts from."""

comptime _HASH: UInt32 = 0x9E3779B1
comptime _HASH_LONG: UInt64 = 0x9E3779B97F4A7C15


@always_inline
def _multiplier(gram: Int) -> UInt32:
    """The hash of a loaded word is its product with this, the top bits
    first. A short gram's is shifted up, which drops the bytes behind the
    gram without a mask."""
    return _HASH << UInt32(8 * (4 - gram))


@always_inline
def _hash_long(gram: Int, w: UInt64) -> UInt32:
    """The hash of a gram of more than four bytes, which `w` begins with."""
    return UInt32(((w << UInt64(64 - 8 * gram)) * _HASH_LONG) >> 32)


comptime _CASELESS = 0x100


def _byte_freq_vec() -> SIMD[DType.float64, 256]:
    """Comptime: the estimated share of each byte in typical text, from
    RANK_SHARES (the scale is `_alt_rare_plan`'s, teddy.mojo)."""
    var f = SIMD[DType.float64, 256](0)
    var total = 0.0
    for b in range(256):
        var v = RANK_SHARES[b]
        # The upper half is ranked on its own scale: text that has such
        # bytes has mostly those.
        if b < 128:
            total += v
        f[b] = v
    return f / total


comptime BYTE_FREQ = _byte_freq_vec()


# --- The literals -----------------------------------------------------------


struct LitPool(Copyable, Movable):
    """Literals as one flat list: `cells[off[i] .. off[i + 1]]` is literal
    `i`, each cell a byte plus `0x100` where both cases match (the byte is
    then the lowercase letter), and `ids[i]` what a hit of it reports."""

    var cells: List[Int]
    var off: List[Int]
    var ids: List[Int]

    def __init__(out self):
        self.cells = List[Int]()
        self.off = [0]
        self.ids = List[Int]()

    def add(mut self, lit: List[Int], id: Int):
        """Append a literal given as cells."""
        for c in lit:
            self.cells.append(c)
        self.off.append(len(self.cells))
        self.ids.append(id)

    def count(self) -> Int:
        return len(self.ids)


# --- Comptime: the plan -----------------------------------------------------


@fieldwise_init
struct IndexShape(TrivialRegisterPassable):
    """What the walkers must know of a segment at compile time."""

    var teddy: Bool
    var gram: Int
    """Bytes of the window that are hashed, and masked by Teddy."""
    var step: Int
    """Distance of the positions the gram filter looks at; 1 for Teddy."""
    var plain: Bool
    """No literal is caseless: a loaded word is hashed as it is."""


struct IndexShapes(TrivialRegisterPassable):
    """The shapes of an index's segments, the first `count` of two."""

    var count: Int
    var first: IndexShape
    var second: IndexShape

    def __init__(out self, shapes: List[IndexShape]):
        self.count = len(shapes)
        self.first = IndexShape(False, 2, 1, False)
        self.second = self.first
        if self.count > 0:
            self.first = shapes[0]
        if self.count > 1:
            self.second = shapes[1]


@always_inline
def _cell_freq(freq: Pointer[Float64, _], c: Int) -> Float64:
    """The share of text bytes a literal position accepts."""
    var f = freq[unsafe_offset=c & 0xFF]
    if c >= _CASELESS:
        f += freq[unsafe_offset=(c & 0xFF) - 32]
    return f


struct _GramUse(Movable):
    """How many literals already look for each gram (by hash: a collision
    only makes a window look a little worse or better than it is)."""

    comptime BITS = 14
    var count: List[UInt8]

    def __init__(out self):
        self.count = List[UInt8](unsafe_uninit_length=1 << Self.BITS)
        var p = self.count.unsafe_ptr()
        var zero = SIMD[DType.uint8, 256](0)
        for i in range(0, 1 << Self.BITS, 256):
            p.unsafe_offset(i).unsafe_store(zero)


struct _Memo(Movable):
    """What the plans of an index ask again and again: they differ in which
    literals they take, not in what a gram is worth."""

    var price: List[Float64]
    """Per gram length and cell of the pool: the likelihood in text of the gram
    that starts there."""
    var place: List[Int]
    """And its place in `_GramUse`; a caseless byte and its exact lowercase
    one are different grams there."""
    var known: SIMD[DType.bool, 8]
    """Gram lengths looked at so far."""
    var shares: List[Float64]
    """For `_set_share`: per group of eight bits and value of it, the sum of
    their frequencies. Empty until needed."""

    def __init__(out self, pool: LitPool):
        var n = len(pool.cells)
        self.price = List[Float64](unsafe_uninit_length=(LONG_GRAM + 1) * n)
        self.place = List[Int](unsafe_uninit_length=(LONG_GRAM + 1) * n)
        self.known = SIMD[DType.bool, 8](fill=False)
        self.shares = List[Float64]()

    def look(mut self, pool: LitPool, gram: Int):
        if self.known[gram]:
            return
        self.known[gram] = True
        var freq = BYTE_FREQ
        var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
        var cells = pool.cells.unsafe_ptr()
        var off = pool.off.unsafe_ptr()
        var n = len(pool.cells)
        var pp = self.price.unsafe_ptr().unsafe_offset(gram * n)
        var hp = self.place.unsafe_ptr().unsafe_offset(gram * n)
        for l in range(pool.count()):
            for i in range(
                off[unsafe_offset=l], off[unsafe_offset=l + 1] - gram + 1
            ):
                var p = 1.0
                var key = 0
                for j in range(i, i + gram):
                    var c = cells[unsafe_offset=j]
                    p *= _cell_freq(fp, c)
                    key = key * 512 + c
                pp[unsafe_offset=i] = p
                hp[unsafe_offset=i] = Int(
                    (UInt32((key ^ key >> 29) & 0xFFFFFFFF) * _HASH)
                    >> UInt32(32 - _GramUse.BITS)
                )


struct _Segment(Movable):
    """One segment under construction: some literals and their windows."""

    var sel: List[Int]  # literal numbers
    var win: List[Int]  # per selected literal: where its window starts
    var gram: Int
    var step: Int
    var teddy: Bool
    var bucket: List[Int]  # per selected literal, Teddy only
    var cost: Float64  # estimated ns per input byte

    def __init__(out self):
        self.sel = List[Int]()
        self.win = List[Int]()
        self.gram = 0
        self.step = 1
        self.teddy = False
        self.bucket = List[Int]()
        self.cost = 1.0e30


comptime _CROWDED = 1.0e6


def _windows(
    pool: LitPool,
    sel: List[Int],
    gram: Int,
    step: Int,
    mut rate: Float64,
    mut memo: _Memo,
) -> List[Int]:
    """For every selected literal the start of the `gram + step - 1`
    consecutive bytes that are the cheapest to look for. `rate` gets the share
    of positions they let through, or far too much when one gram got more than
    MAX_CHAIN (LONG_CHAIN) of them.

    A gram costs what it lets through: its likelihood in text, times the
    price of a candidate where no other literal looks for it yet, and of
    one more comparison where one does. So literals share the windows of a
    common ending, up to MAX_CHAIN (LONG_CHAIN) of them."""
    memo.look(pool, gram)
    var crowded = False
    var chain = UInt8(LONG_CHAIN if gram > 4 else MAX_CHAIN)
    var out = List[Int](unsafe_uninit_length=len(sel))
    var op = out.unsafe_ptr()
    var sp = sel.unsafe_ptr()
    var off = pool.off.unsafe_ptr()
    var n_cells = len(pool.cells)
    var price = memo.price.unsafe_ptr().unsafe_offset(gram * n_cells)
    var place = memo.place.unsafe_ptr().unsafe_offset(gram * n_cells)
    rate = 0.0
    var use = _GramUse()
    var used = use.count.unsafe_ptr()
    var costs = List[Float64](unsafe_uninit_length=n_cells + 1)
    var cp = costs.unsafe_ptr()
    for a in range(len(sel)):
        var from_ = off[unsafe_offset=sp[unsafe_offset=a]]
        var to = off[unsafe_offset=sp[unsafe_offset=a] + 1] - gram + 1
        var best = from_
        var least = 1.0e30
        for i in range(from_, to):
            var p = price[unsafe_offset=i]
            var others = used[unsafe_offset=place[unsafe_offset=i]]
            if others >= chain:
                p += 1.0
            elif others > 0:
                p *= 1.0 / 8.0
            cp[unsafe_offset=i] = p
            if i - from_ >= step - 1:
                for k in range(i - step + 1, i):
                    p += cp[unsafe_offset=k]
                if p <= least:
                    least = p
                    best = i - step + 1
        for i in range(best, best + step):
            var h = place[unsafe_offset=i]
            var others = used[unsafe_offset=h]
            if others == 0:
                rate += price[unsafe_offset=i]
            crowded = crowded or others >= chain
            if others < 255:
                used[unsafe_offset=h] = others + 1
        op[unsafe_offset=a] = best - from_
    if crowded:
        rate = _CROWDED
    return out^


def _set_freq() -> SIMD[DType.float64, 256]:
    """Comptime: `BYTE_FREQ`, summed over the bytes with the same low six bits,
    for the masks that cannot tell those apart; of the ASCII bytes only, the
    others have a scale of their own."""
    var f = BYTE_FREQ
    var out = SIMD[DType.float64, 256](0)
    for b in range(128):
        out[b & 63] += f[b]
    return out


comptime _SET_FREQ = _set_freq()


@always_inline
def _by_64(k: Int) -> Bool:
    """Are the masks for windows of `k` bytes tables of 64? One byte is too
    little to see only six bits of: a backquote would find every space."""
    return HAS_TABLE_64 and k > 1


def _cell_set(c: Int, by_64: Bool) -> Int:
    """A literal position as the masks see it: two nibbles, or a bit for its
    low six bits."""
    var b = c & 0xFF
    if by_64:
        var set = 1 << (b & 63)
        if c >= _CASELESS:
            set |= 1 << ((b - 32) & 63)
        return set
    var pair = (1 << (b & 15)) | (1 << (16 + (b >> 4)))
    if c >= _CASELESS:
        pair |= 1 << (16 + ((b - 32) >> 4))
    return pair


def _shares_by_eight() -> List[Float64]:
    """`_Memo.shares`. For tables of 64, a group is eight of the low six bits'
    values; else the eight low nibbles of one half, under one high one."""
    comptime GROUPS = 8 if HAS_TABLE_64 else 32
    var freq = _SET_FREQ if HAS_TABLE_64 else BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    var out = List[Float64](unsafe_uninit_length=256 * GROUPS)
    for g in range(GROUPS):
        var p = out.unsafe_ptr().unsafe_offset(256 * g)
        p[] = 0.0
        for bit in range(8):
            var f = fp[unsafe_offset=8 * g + bit]
            for m in range(1 << bit):
                p[unsafe_offset=m + (1 << bit)] = p[unsafe_offset=m] + f
    return out^


@always_inline
def _share_of(shares: Pointer[Float64, _], set: Int) -> Float64:
    """`_set_share` for windows of two bytes or more, from the table."""
    var sum = 0.0
    comptime if HAS_TABLE_64:
        # Mostly it is few letters, and those are in the upper half.
        comptime for half in range(2):
            if set & (0xFFFFFFFF << 32 * half) != 0:
                comptime for g in range(4 * half, 4 * half + 4):
                    sum += shares[unsafe_offset=256 * g + (set >> 8 * g & 255)]
    else:
        var lo = set & 255
        var hi = 256 + (set >> 8 & 255)
        var rows = set >> 16
        var row = shares
        while rows != 0:
            if rows & 1 != 0:
                sum += row[unsafe_offset=lo] + row[unsafe_offset=hi]
            rows >>= 1
            row = row.unsafe_offset(512)
    return sum


def _set_share(freq: Pointer[Float64, _], set: Int, by_64: Bool) -> Float64:
    """The share of text bytes that pass for one of a `_cell_set`."""
    if by_64:
        var sum = 0.0
        var bits = UInt64(set)
        while bits != 0:
            sum += freq[unsafe_offset=Int(count_trailing_zeros(bits))]
            bits &= bits - 1
        return sum
    return _nibble_share(freq, set)


def _nibble_share(freq: Pointer[Float64, _], pair: Int) -> Float64:
    """The share of text bytes one position's masks accept: any low nibble
    of the set with any high one (`pair`: 16 bits of each, the high ones
    above)."""
    var sum = 0.0
    var hi = UInt64(pair >> 16)
    while hi != 0:
        var row = 16 * Int(count_trailing_zeros(hi))
        hi &= hi - 1
        var lo = UInt64(pair & 0xFFFF)
        while lo != 0:
            sum += freq[unsafe_offset=row + Int(count_trailing_zeros(lo))]
            lo &= lo - 1
    return sum


def _teddy_buckets(
    pool: LitPool,
    sel: List[Int],
    win: List[Int],
    k: Int,
    most: Float64,
    mut rate: Float64,
    mut memo: _Memo,
) -> List[Int]:
    """A bucket (0..7) for every selected literal. Starts from the different
    windows and joins the two groups that let the least more text through,
    until 8 are left. `rate` gets the share of positions the masks let
    through. Not finished once that is over `most`: joining hardly ever makes
    it less."""
    var n = len(sel)
    var by_64 = _by_64(k)
    var freq = _SET_FREQ if by_64 else BYTE_FREQ
    var fp = Pointer(to=freq).unsafe_bitcast[Float64]()
    var cells = pool.cells.unsafe_ptr()
    var from_ = List[Int](unsafe_uninit_length=n)  # per literal: its window
    var wp = from_.unsafe_ptr()
    for i in range(n):
        wp[unsafe_offset=i] = pool.off.unsafe_get(sel.unsafe_get(i)) + (
            win.unsafe_get(i)
        )
    # Windows as one integer per literal, sorted: equal ones are one group.
    var order = List[Int](unsafe_uninit_length=n)
    var rp = order.unsafe_ptr()
    for i in range(n):
        var at = wp[unsafe_offset=i]
        var v = 0
        for j in range(at, at + k):
            v = v * 512 + cells[unsafe_offset=j]
        rp[unsafe_offset=i] = v << 16 | i
    sort(order)
    rp = order.unsafe_ptr()
    var different = 0
    var last = -1
    for a in range(n):
        var v = rp[unsafe_offset=a] >> 16
        different += Int(v != last)
        last = v
    # Neighbours share a group from the start when there are many: every
    # pair of groups is looked at.
    var crowd = (different + TEDDY_GROUPS - 1) // TEDDY_GROUPS
    var group = List[Int](unsafe_uninit_length=n)
    var mp = group.unsafe_ptr()
    var sets = List[Int](fill=0, length=k * TEDDY_GROUPS)
    var sp = sets.unsafe_ptr()  # k of `_cell_set` per group
    var g = -1
    var inside = crowd
    last = -1
    for a in range(n):
        var i = rp[unsafe_offset=a] & 0xFFFF
        var v = rp[unsafe_offset=a] >> 16
        if v != last:
            last = v
            if inside == crowd:
                g += 1
                inside = 0
            inside += 1
            var at = wp[unsafe_offset=i]
            for j in range(k):
                sp[unsafe_offset=g * k + j] |= _cell_set(
                    cells[unsafe_offset=at + j], by_64
                )
        mp[unsafe_offset=i] = g
    g += 1

    # With 8 groups or fewer nothing is joined.
    var quick = g > 8 and by_64 == HAS_TABLE_64
    if quick and len(memo.shares) == 0:
        memo.shares = _shares_by_eight()
    var tp = memo.shares.unsafe_ptr()
    # The share of text bytes that pass for one of a set.
    var passes = List[Float64](unsafe_uninit_length=k * TEDDY_GROUPS)
    var pp = passes.unsafe_ptr()
    for a in range(k * g):
        pp[unsafe_offset=a] = _set_share(fp, sp[unsafe_offset=a], by_64)

    def let_by(
        a: Int, b: Int
    ) {imm sp, imm pp, imm fp, imm tp, imm k, imm by_64, imm quick} -> Float64:
        """The share of positions that groups `a` and `b` together find."""
        var p = 1.0
        for j in range(k):
            var x = sp[unsafe_offset=a * k + j]
            var y = sp[unsafe_offset=b * k + j]
            if by_64:
                # What only one of them has counts once, and so must the rest.
                var f = (
                    pp[unsafe_offset=a * k + j] + pp[unsafe_offset=b * k + j]
                )
                var both = x & y
                if both != 0:
                    f -= _share_of(tp, both)
                p *= f
            elif quick:
                p *= _share_of(tp, x | y)
            else:
                p *= _nibble_share(fp, x | y)
        return p

    rate = 0.0
    var share = List[Float64](unsafe_uninit_length=g)
    var hp = share.unsafe_ptr()
    for a in range(g):
        var p = 1.0
        for j in range(k):
            p *= pp[unsafe_offset=a * k + j]
        hp[unsafe_offset=a] = p
        rate += p
    # What joining a pair adds; `into[a]` is where a joined group went.
    var into = List[Int](capacity=g)
    for a in range(g):
        into.append(a)
    var adds = List[Float64](fill=0.0, length=g * g)
    var ap = adds.unsafe_ptr()
    var ip = into.unsafe_ptr()
    var alive = g
    if alive > 8 and rate < most:
        for a in range(g):
            for b in range(a + 1, g):
                ap[unsafe_offset=a * g + b] = (
                    let_by(a, b) - hp[unsafe_offset=a] - hp[unsafe_offset=b]
                )
    while alive > 8 and rate < most:
        var least = 1.0e30
        var x = 0
        var y = 0
        for a in range(g):
            if ip[unsafe_offset=a] != a:
                continue
            for b in range(a + 1, g):
                if (
                    ap[unsafe_offset=a * g + b] < least
                    and ip[unsafe_offset=b] == b
                ):
                    least = ap[unsafe_offset=a * g + b]
                    x = a
                    y = b
        ip[unsafe_offset=y] = x
        hp[unsafe_offset=x] += hp[unsafe_offset=y] + least
        for j in range(k):
            var set = sp[unsafe_offset=x * k + j] | sp[unsafe_offset=y * k + j]
            sp[unsafe_offset=x * k + j] = set
            pp[unsafe_offset=x * k + j] = _set_share(fp, set, by_64)
        for b in range(g):
            if b != x and ip[unsafe_offset=b] == b:
                ap[unsafe_offset=min(x, b) * g + max(x, b)] = (
                    let_by(x, b) - hp[unsafe_offset=x] - hp[unsafe_offset=b]
                )
        rate += least
        alive -= 1
    if alive > 8:
        return List[Int]()

    rate = 0.0
    var number = List[Int](fill=0, length=g)
    var next = 0
    for a in range(g):
        if into[a] == a:
            rate += share[a]
            number[a] = next
            next += 1
        else:
            number[a] = number[into[a]]
    for i in range(n):
        group[i] = number[group[i]]
    return group^


# Estimated costs, ns: a position looked at by the grams, a byte masked by
# Teddy, and a position either lets through (mostly the mispredicted
# branch).
comptime _NS_GRAM = 0.42
comptime _NS_LONG = 0.5
comptime _NS_TEDDY = 0.055 if HAS_TABLE_64 else (
    0.08 if simd_width_of[DType.uint8]() >= 32 else 0.1
)
comptime _NS_CAND = 7.0


def _gram_cost(look: Float64, rate: Float64, step: Int) -> Float64:
    """The filter's cost for the choice between a gram of four and a longer one.
    What stands in a text is no accident: four letters that go together are
    seen some fifty times as often as their shares say."""
    return (look + 50.0 * rate * _NS_CAND) / Float64(step)


def _plan_segment(
    pool: LitPool, var sel: List[Int], most: Float64, mut memo: _Memo
) -> _Segment:
    """Choose the filter of a segment. A plan that costs `most` or more is of
    no use: what is clear to end there is not finished."""
    var seg = _Segment()
    var shortest = 1 << 30
    for i in sel:
        shortest = min(shortest, pool.off[i + 1] - pool.off[i])
    if shortest >= 2:
        var gram = 2 if shortest < 4 else (4 if shortest > 4 else 3)
        var step = min(MAX_STEP, shortest - gram + 1)
        var rate = 0.0
        var win = _windows(pool, sel, gram, step, rate, memo)
        if gram == 4 and step >= 4:
            var steps = min(MAX_STEP, shortest - LONG_GRAM + 1)
            var longer = 0.0
            var other = _windows(pool, sel, LONG_GRAM, steps, longer, memo)
            # (By a tenth: a text that lacks even the short grams pays for the
            # smaller step.)
            if _gram_cost(_NS_LONG, longer, steps) < 0.9 * _gram_cost(
                _NS_GRAM, rate, step
            ):
                gram = LONG_GRAM
                step = steps
                rate = longer
                win = other^
        # A shorter window may keep clear of an ending all literals share.
        while rate == _CROWDED and step > 1:
            step -= 1
            win = _windows(pool, sel, gram, step, rate, memo)
        seg.gram = gram
        seg.step = step
        seg.win = win^
        seg.cost = (_NS_GRAM + rate * _NS_CAND) / Float64(step)
    if len(sel) <= TEDDY_MAX and HAS_FAST_BYTE_SHUFFLE:
        # A shorter window is a cheaper pass, and often lets little more by.
        # Many literals need every byte of it.
        var first = min(3 if len(sel) <= 64 else 4, shortest)
        for k in range(first, min(4, shortest) + 1):
            var rate = 0.0
            var win = _windows(pool, sel, k, 1, rate, memo)
            var cost = _NS_TEDDY * Float64(k) / 4.0
            if HAS_TABLE_64 and k == 1:
                cost += _NS_TEDDY / 4.0
            if rate >= _CROWDED:
                cost += _CROWDED
                rate = 1.0
            # The masks let through at least what the windows do.
            var least = rate
            var enough = (min(seg.cost, most) - cost) / _NS_CAND
            if least >= enough:
                continue
            var bucket = _teddy_buckets(pool, sel, win, k, enough, rate, memo)
            cost += max(rate, least) * _NS_CAND
            if cost < seg.cost and len(bucket) > 0:
                seg.teddy = True
                seg.gram = k
                seg.step = 1
                seg.win = win^
                seg.bucket = bucket^
                seg.cost = cost
    seg.sel = sel^
    return seg^


# --- Comptime: the tables ---------------------------------------------------

# A blob starts with the number of segments and each one's offset (Int32
# cells). A segment starts with these Int32 cells, then the Teddy masks;
# the offsets in it are from its own start.
comptime _H_FOLD = 1  # or-ed to a loaded word
comptime _H_SHIFT = 3  # hash -> filter byte
comptime _H_SLOT = 4  # hash -> slot
comptime _H_FILTER = 5
comptime _H_SLOTS = 6
comptime _H_RECS = 7
comptime _H_TAILS = 8
comptime _H_MASKS = 64  # bytes
comptime _H_BYTES = _H_MASKS + 4 * (64 if HAS_TABLE_64 else 32)

# A record: 32 bytes.
comptime _R_BYTES = 32
comptime _R_WANT = 0  # UInt64: the last 8 bytes, zero where masked out
comptime _R_MASK = 8  # UInt64
comptime _R_END = 16  # Int32: window position -> end of the literal
comptime _R_LEN = 20
comptime _R_ID = 24
comptime _R_TAIL = 28  # first tail entry (literals over 8 bytes)

# A tail entry: 24 bytes. Eight more bytes of a literal, `back` before its
# end.
comptime _T_BYTES = 24


@always_inline
def _put[
    o: MutOrigin, //, dt: DType
](p: Pointer[Byte, o], at: Int, v: Scalar[dt]):
    p.unsafe_offset(at).unsafe_bitcast[Scalar[dt]]().unsafe_store(v)


def _pack8(
    cells: Pointer[Int, _], at: Int, count: Int, mut mask: UInt64
) -> UInt64:
    """The `count` <= 8 cells from `at` as the high bytes of a word, and
    the mask a loaded word needs to compare equal: a caseless byte drops
    its case bit."""
    var want = UInt64(0)
    mask = 0
    for j in range(count):
        var c = cells[unsafe_offset=at + j]
        var m = 0xDF if c >= _CASELESS else 0xFF
        var sh = UInt64(8 * (8 - count + j))
        want |= UInt64((c & 0xFF) & m) << sh
        mask |= UInt64(m) << sh
    return want


def _beside(cells: Pointer[Int, _], at: Int, inside: Bool) -> Int:
    """The half of a filter byte that checks one neighbour of a gram: a bit
    for its low two bits, which case does not change, or all four where the
    literal has no byte there."""
    return 1 << (cells[unsafe_offset=at] & 3) if inside else 15


def _log2_up(n: Int) -> Int:
    var b = 0
    while (1 << b) < n:
        b += 1
    return b


def _segment_bytes(pool: LitPool, seg: _Segment) -> String:
    """Comptime: one segment's tables; empty when a slot holds more records
    than two chains of the longest kind."""
    var cells = pool.cells.unsafe_ptr()
    var off = pool.off.unsafe_ptr()
    var n = len(seg.sel)
    var g = seg.gram
    var fold = 0
    var n_tails = 0
    for i in seg.sel:
        var a = off[unsafe_offset=i]
        var b = off[unsafe_offset=i + 1]
        n_tails += (b - a - 1) // 8
        for k in range(a, b):
            if cells[unsafe_offset=k] >= _CASELESS:
                fold = 0x20202020
                break
    fold &= (1 << (8 * min(g, 4))) - 1
    var fold_long = UInt64(fold) * 0x100000001

    # Hashes of the grams, slots counted, records placed slot by slot.
    var n_recs = n * seg.step
    if n_recs >= 1 << 16:
        return String()
    # Four slots a record: a slot with none or one is what the confirm loop
    # predicts.
    var slot_bits = max(4, _log2_up(n_recs) + 2)
    # The share of the filter that is set is the share of unrelated text it
    # lets through: under 1 % while it fits L1, 3 % beyond.
    var bits = max(
        min(15, max(12, _log2_up(128 * n_recs))),
        min(17, _log2_up(32 * n_recs)),
    )
    var hashes = List[UInt32](unsafe_uninit_length=n_recs)
    var hp = hashes.unsafe_ptr()
    var n_slots = 1 << slot_bits
    var count = List[Int](fill=0, length=n_slots + 1)
    var cp = count.unsafe_ptr()
    var r = 0
    for a in range(n):
        var at = off[unsafe_offset=seg.sel[a]] + seg.win[a]
        for s in range(seg.step):
            var key = 0
            for j in range(g):
                key |= (cells[unsafe_offset=at + s + j] & 0xFF) << (8 * j)
            var h: UInt32
            if g > 4:
                h = _hash_long(g, UInt64(key) | fold_long)
            else:
                h = UInt32(key | fold) * _multiplier(g)
            hp[unsafe_offset=r] = h
            r += 1
            var slot = Int(h >> UInt32(32 - slot_bits))
            cp[unsafe_offset=slot + 1] = cp[unsafe_offset=slot + 1] + 1
    for s in range(n_slots):
        if cp[unsafe_offset=s + 1] > 2 * (LONG_CHAIN if g > 4 else MAX_CHAIN):
            return String()
        cp[unsafe_offset=s + 1] = cp[unsafe_offset=s + 1] + cp[unsafe_offset=s]

    var filter_at = _H_BYTES
    var filter_len = 0 if seg.teddy else 1 << bits
    var slots_at = filter_at + filter_len
    var recs_at = slots_at + 2 * n_slots + 32
    recs_at &= ~31
    var tails_at = recs_at + n_recs * _R_BYTES
    var out = filled_string(tails_at + n_tails * _T_BYTES, 0)
    var p = out.unsafe_ptr_mut()
    _put[DType.uint32](p, 4 * _H_FOLD, UInt32(fold))
    _put[DType.int32](p, 4 * _H_SHIFT, Int32(32 - bits))
    _put[DType.int32](p, 4 * _H_SLOT, Int32(32 - slot_bits))
    _put[DType.int32](p, 4 * _H_FILTER, Int32(filter_at))
    _put[DType.int32](p, 4 * _H_SLOTS, Int32(slots_at))
    _put[DType.int32](p, 4 * _H_RECS, Int32(recs_at))
    _put[DType.int32](p, 4 * _H_TAILS, Int32(tails_at))
    for s in range(n_slots + 1):
        _put[DType.uint16](p, slots_at + 2 * s, UInt16(cp[unsafe_offset=s]))
    r = 0
    var t = 0
    for a in range(n):
        var i = seg.sel[a]
        var lo = off[unsafe_offset=i]
        var hi = off[unsafe_offset=i + 1]
        var size = hi - lo
        var mask = UInt64(0)
        var head = min(8, size)
        var want = _pack8(cells, hi - head, head, mask)
        var tail = t
        var done = 8
        while done < size:
            var back = min(done + 8, size)
            var tm = UInt64(0)
            var tw = _pack8(cells, hi - back, 8, tm)
            _put[DType.int64](p, tails_at + t * _T_BYTES, Int64(back))
            _put[DType.uint64](p, tails_at + t * _T_BYTES + 8, tw)
            _put[DType.uint64](p, tails_at + t * _T_BYTES + 16, tm)
            t += 1
            done = back
        for s in range(seg.step):
            var h = hp[unsafe_offset=r]
            r += 1
            if not seg.teddy:
                var f = filter_at + Int(h >> UInt32(32 - bits))
                var w = seg.win[a] + s
                p[unsafe_offset=f] |= UInt8(
                    _beside(cells, lo + w - 1, w > 0)
                    | _beside(cells, lo + w + g, w + g < size) << 4
                )
            var slot = Int(h >> UInt32(32 - slot_bits))
            var at = cp[unsafe_offset=slot]
            cp[unsafe_offset=slot] = at + 1
            var q = recs_at + at * _R_BYTES
            _put[DType.uint64](p, q + _R_WANT, want)
            _put[DType.uint64](p, q + _R_MASK, mask)
            _put[DType.int32](p, q + _R_END, Int32(size - seg.win[a] - s))
            _put[DType.int32](p, q + _R_LEN, Int32(size))
            _put[DType.int32](p, q + _R_ID, Int32(pool.ids[i]))
            _put[DType.int32](p, q + _R_TAIL, Int32(tail))
        if seg.teddy:
            var bit = UInt8(1 << seg.bucket[a])
            for j in range(g):
                var c = cells[unsafe_offset=lo + seg.win[a] + j]
                var b = c & 0xFF
                for both in range(2 if c >= _CASELESS else 1):
                    var v = b - 32 * both
                    if _by_64(g):
                        p[unsafe_offset=_H_MASKS + 64 * j + (v & 63)] |= bit
                        continue
                    var m = _H_MASKS + 32 * j
                    p[unsafe_offset=m + (v & 15)] |= bit
                    p[unsafe_offset=m + 16 + (v >> 4)] |= bit
    return out^


struct LitIndex(Movable):
    """A built index: `blob` for `static_bytes`, and per segment what its
    walker is instantiated for."""

    var valid: Bool
    var blob: String
    var shapes: List[IndexShape]
    var cost: Float64
    """Estimated ns per byte of text without a literal in it."""

    def __init__(out self):
        self.valid = False
        self.blob = String()
        self.shapes = List[IndexShape]()
        self.cost = 0.0


def _try_split(
    pool: LitPool,
    a: List[Int],
    b: List[Int],
    mut best: List[_Segment],
    mut memo: _Memo,
) -> Bool:
    """Two segments, `a` and `b`, if that costs less than `best`: true then."""
    var cost = 0.0
    for k in range(len(best)):
        cost += best[k].cost
    if cost <= _NS_TEDDY:
        return False
    var first = _plan_segment(pool, a.copy(), cost, memo)
    if first.cost >= cost:
        return False
    var second = _plan_segment(pool, b.copy(), cost - first.cost, memo)
    if first.cost + second.cost >= cost:
        return False
    best = List[_Segment]()
    best.append(first^)
    best.append(second^)
    return True


def build_lit_index(pool: LitPool, out index: LitIndex):
    """Comptime: the index of `pool`. Invalid for no literals, for an
    empty one, and when no window tells the literals apart (MAX_CHAIN, LONG_CHAIN).
    """
    index = LitIndex()
    var short = List[Int]()
    var long = List[Int]()
    var every = List[Int]()
    var off = pool.off.unsafe_ptr()
    for i in range(pool.count()):
        var size = off[unsafe_offset=i + 1] - off[unsafe_offset=i]
        if size == 0:
            return
        if size < SHORT_LIT:
            short.append(i)
        else:
            long.append(i)
        every.append(i)
    if len(every) == 0:
        return
    var segments = List[_Segment]()
    var memo = _Memo(pool)
    # The only plan there may be has to be finished.
    segments.append(_plan_segment(pool, every^, 1.0e30, memo))
    if len(short) > 0 and len(long) > 0:
        _ = _try_split(pool, long, short, segments, memo)
    # Longer steps for most may be worth a pass for the others.
    if pool.count() <= SPLIT_MAX:
        var worse = 0
        for size in range(SHORT_LIT + 1, SHORT_LIT + MAX_STEP):
            var below = List[Int]()
            var above = List[Int]()
            var exact = False
            for i in range(pool.count()):
                var n = off[unsafe_offset=i + 1] - off[unsafe_offset=i]
                exact = exact or n == size
                if n < size:
                    below.append(i)
                else:
                    above.append(i)
            # Splits between two lengths that occur, only; the best is
            # passed when two in a row are no better.
            if exact and len(below) > 0:
                if _try_split(pool, above, below, segments, memo):
                    worse = 0
                elif len(segments) > 1:
                    worse += 1
                    if worse == 2:
                        break
    var parts = List[String]()
    for k in range(len(segments)):
        ref seg = segments[k]
        if seg.gram == 0:
            # No filter: a one-byte literal without Teddy.
            return
        var part = _segment_bytes(pool, seg)
        if part.byte_length() == 0:
            return
        var plain = True
        for i in seg.sel:
            for j in range(off[unsafe_offset=i], off[unsafe_offset=i + 1]):
                plain = plain and pool.cells.unsafe_get(j) < _CASELESS
        index.shapes.append(IndexShape(seg.teddy, seg.gram, seg.step, plain))
        index.cost += seg.cost
        parts.append(part^)
    var total = 64
    for part in parts:
        total += (part.byte_length() + 63) & ~63
    index.blob = filled_string(total, 0)
    var p = index.blob.unsafe_ptr_mut()
    var at = 64
    for k in range(len(parts)):
        _put[DType.int32](p, 4 * k, Int32(at))
        var n = parts[k].byte_length()
        var src = parts[k].as_bytes().unsafe_ptr()
        var i = 0
        while i + 256 <= n:
            _put_row(p, at + i, src, i)
            i += 256
        while i < n:
            p[unsafe_offset=at + i] = src[unsafe_offset=i]
            i += 1
        at += (n + 63) & ~63
    index.valid = True


@always_inline
def _put_row[
    o: MutOrigin, //
](p: Pointer[Byte, o], at: Int, src: Pointer[Byte, _], i: Int):
    p.unsafe_offset(at).unsafe_store(
        src.unsafe_offset(i).unsafe_load[width=256]()
    )


def build_literal_index(nfa: NFA, num_patterns: Int) -> LitIndex:
    """Comptime: the index of a union NFA whose every branch is a plain
    literal, reporting the pattern ids; invalid for any other union."""
    var ls = extract_literal_chains(nfa, num_patterns, AC_MAX, AC_ENTRY_MAX)
    if not ls.valid:
        return LitIndex()
    var pool = LitPool()
    var lits = ls.lits.unsafe_ptr()
    var folds = ls.caseless.unsafe_ptr()
    var ids = ls.ids.unsafe_ptr()
    for i in range(len(ls.ids)):
        var lp = lits[unsafe_offset=i].unsafe_ptr()
        var fp = folds[unsafe_offset=i].unsafe_ptr()
        for j in range(len(lits[unsafe_offset=i])):
            pool.cells.append(
                lp[unsafe_offset=j] + (_CASELESS if fp[unsafe_offset=j] else 0)
            )
        pool.off.append(len(pool.cells))
        pool.ids.append(ids[unsafe_offset=i])
    return build_lit_index(pool)


# --- Runtime ----------------------------------------------------------------

comptime _Static = Pointer[Byte, ImmStaticOrigin]

comptime _BATCH = 512
"""Candidates collected before they are confirmed: two short loops, each
with its own branches, instead of one that mixes them."""


comptime _EAGER_MOST = 4
"""Candidates of an eager scan's first batch (`IndexCursor.eager`)."""


comptime _FILL_MOST = 1 << 30
"""Bytes one fill goes at most: its candidates are Int32 offsets."""


struct IndexCursor(TrivialRegisterPassable):
    """How far the scan of one segment is."""

    var segment: Int
    var pos: Int
    var done: Bool
    var most: Int
    """More candidates than this in one batch, and the scan is off: the
    caller does something else (`crowded`)."""
    var crowded: Bool
    var eager: Bool
    """The first literal may do (`HitSink.EARLY`): the first few candidates
    in the first chunk of the input are a batch by themselves. In a dense
    text those behind them are some hundred for nothing."""

    def __init__(out self, segment: Int):
        self.segment = segment
        self.pos = 0
        self.done = False
        self.most = Int.max
        self.crowded = False
        self.eager = False


@always_inline
def _get[dt: DType](p: Pointer[Byte, _], at: Int) -> Scalar[dt]:
    return p.unsafe_offset(at).unsafe_bitcast[Scalar[dt]]().unsafe_load()


@always_inline
def _key_at(input: Pointer[Byte, _], n: Int, at: Int) -> UInt32:
    """The 4 bytes from `at`, zeros past the end."""
    if at + 4 <= n:
        return _get[DType.uint32](input, at)
    var k = UInt32(0)
    for j in range(n - at):
        k |= UInt32(input[unsafe_offset=at + j]) << UInt32(8 * j)
    return k


@always_inline
def _long_key_at(input: Pointer[Byte, _], n: Int, at: Int) -> UInt64:
    """The 8 bytes from `at` <= n - 4, zeros past the end."""
    if at + 8 <= n:
        return _get[DType.uint64](input, at)
    # The last four once more, moved to where they belong.
    var last = UInt64(_get[DType.uint32](input, n - 4))
    var first = UInt64(_get[DType.uint32](input, at))
    return first | last << UInt64(8 * (n - 4 - at))


@no_inline
def _near_start(
    input: Pointer[Byte, _], end: Int, mask: UInt64, want: UInt64
) -> Bool:
    """The record compare for a literal that ends within the first 8
    bytes."""
    var w = UInt64(0)
    for i in range(end):
        w |= UInt64(input[unsafe_offset=i]) << UInt64(8 * (8 - end + i))
    return w & mask == want


@no_inline
def _tails_hold(
    seg: _Static, tail: Int, input: Pointer[Byte, _], end: Int, size: Int
) -> Bool:
    """The bytes of a literal before its last 8."""
    if end < size:
        return False
    var t = seg.unsafe_offset(
        Int(_get[DType.int32](seg, 4 * _H_TAILS)) + tail * _T_BYTES
    )
    for _ in range((size - 1) // 8):
        var w = _get[DType.uint64](input, end - Int(_get[DType.int64](t, 0)))
        if w & _get[DType.uint64](t, 16) != _get[DType.uint64](t, 8):
            return False
        t = t.unsafe_offset(_T_BYTES)
    return True


trait HitSink:
    """What gets the literals found, by the number the pool gave them."""

    comptime STOPS: Bool
    """Ask `over` after every literal found."""
    comptime EARLY: Bool
    """Look at `IndexCursor.eager`."""

    def over(self) -> Bool:
        """Nothing more is wanted: the scan may end within a batch."""
        ...

    def reserve(mut self, more: Int):
        """Make room for so many calls of `put`."""
        ...

    def put(mut self, id: Int, end: Int, holds: Bool):
        """A literal that ends at `end`, if it `holds`."""
        ...

    def flush(mut self):
        """The end of a batch."""
        ...


comptime FEW_HITS = 24
"""Room on the stack for literals found. More than one record may share a
slot, so more than the most of those."""


struct HitList[stack_o: MutOrigin](HitSink):
    """The literals found, for a list. Most candidates of a short input are
    none, and a list allocated for them would cost as much as the search, so
    it begins with the first that do not fit into `stack` (`FEW_HITS`)."""

    comptime STOPS = False
    comptime EARLY = False

    var heap: List[SetMatch]
    var to: Pointer[SetMatch, Self.stack_o]
    """The stack, or `heap`."""
    var room: Int
    var made: Int

    @always_inline
    def __init__(out self, stack: Pointer[SetMatch, Self.stack_o]):
        self.heap = List[SetMatch]()
        self.to = stack
        self.room = FEW_HITS
        self.made = 0

    @no_inline
    def grow(mut self, more: Int):
        var from_ = self.to
        var first = self.heap.capacity() == 0
        self.heap.resize(unsafe_uninit_length=0 if first else self.made)
        self.room = max(2 * (self.made + more), REPORT_INIT_CAP)
        self.heap.resize(unsafe_uninit_length=self.room)
        self.to = self.heap.unsafe_ptr().unsafe_origin_cast[Self.stack_o]()
        if first:
            for i in range(self.made):
                self.to[unsafe_offset=i] = from_[unsafe_offset=i]

    @always_inline
    def reserve(mut self, more: Int):
        if unlikely(self.made + more > self.room):
            self.grow(more)

    @always_inline
    def put(mut self, id: Int, end: Int, holds: Bool):
        # Written either way, kept if it holds: the outcome is what the
        # branch predictor cannot know.
        self.to[unsafe_offset=self.made] = SetMatch(id, end)
        self.made += Int(holds)

    @always_inline
    def flush(mut self):
        pass

    @always_inline
    def take(mut self) -> List[SetMatch]:
        """The list, once: `self` is done with."""
        var out = List[SetMatch]()
        if self.heap.capacity() > 0:
            swap(out, self.heap)
            out.shrink(self.made)
        elif self.made > 0:
            out.reserve(FEW_HITS)
            for i in range(self.made):
                out.append(self.to[unsafe_offset=i])
        return out^

    @always_inline
    def over(self) -> Bool:
        return False


struct _GateHits[G: ReportGate, gate_o: MutOrigin](HitSink):
    """Hands the literals found to a gate that may stop, one by one: a batch
    of a dense text has many, and the first may do."""

    comptime STOPS = True
    comptime EARLY = True

    var gate: Pointer[Self.G, Self.gate_o]
    var list: List[SetMatch]
    """What the gate did not take itself."""
    var full: Bool

    @always_inline
    def __init__(out self, gate: Pointer[Self.G, Self.gate_o]):
        self.gate = gate
        self.list = List[SetMatch]()
        self.full = False

    @always_inline
    def reserve(mut self, more: Int):
        pass

    @always_inline
    def put(mut self, id: Int, end: Int, holds: Bool):
        if holds and self.gate[].wants(id):
            if not self.gate[].offer(SetMatch(id, end)):
                self.list.append(SetMatch(id, end))
            self.full = self.gate[].enough(self.list)

    @always_inline
    def flush(mut self):
        pass

    @always_inline
    def over(self) -> Bool:
        return self.full


@always_inline
def _confirm[
    S: HitSink, //, gram: Int, plain: Bool
](
    seg: _Static,
    input: Pointer[Byte, _],
    n: Int,
    cands: Pointer[Int32, _],
    count: Int,
    base: Int,
    mut out: S,
):
    """Put (id, end) for every literal whose window is at one of the
    candidates (offsets from `base`)."""
    var fold = _get[DType.uint32](seg, 4 * _H_FOLD)
    var shift = _get[DType.uint32](seg, 4 * _H_SLOT)
    var slots = seg.unsafe_offset(Int(_get[DType.int32](seg, 4 * _H_SLOTS)))
    var recs = seg.unsafe_offset(Int(_get[DType.int32](seg, 4 * _H_RECS)))
    for i in range(count):
        var at = base + Int(cands[unsafe_offset=i])
        var slot: Int
        comptime if gram > 4:
            var key = _long_key_at(input, n, at)
            comptime if not plain:
                key |= UInt64(fold) * 0x100000001
            slot = Int(_hash_long(gram, key) >> shift)
        else:
            var key = _key_at(input, n, at)
            comptime if not plain:
                key |= fold
            slot = Int((key * _multiplier(gram)) >> shift)
        var r = Int(_get[DType.uint16](slots, 2 * slot))
        var stop = Int(_get[DType.uint16](slots, 2 * slot + 2))
        out.reserve(stop - r)
        while r < stop:
            var rec = recs.unsafe_offset(r * _R_BYTES)
            r += 1
            var end = at + Int(_get[DType.int32](rec, _R_END))
            var mask = _get[DType.uint64](rec, _R_MASK)
            var want = _get[DType.uint64](rec, _R_WANT)
            var size = Int(_get[DType.int32](rec, _R_LEN))
            var same: Bool
            if unlikely(end > n or end < 8):
                same = (
                    end <= n
                    and end >= size
                    and _near_start(input, end, mask, want)
                )
            else:
                same = _get[DType.uint64](input, end - 8) & mask == want
                if size > 8 and same:
                    same = _tails_hold(
                        seg,
                        Int(_get[DType.int32](rec, _R_TAIL)),
                        input,
                        end,
                        size,
                    )
            out.put(Int(_get[DType.int32](rec, _R_ID)), end, same)
            comptime if S.STOPS:
                if out.over():
                    return
    out.flush()


@no_inline
def _gram_fill[
    S: HitSink, //, gram: Int, s: Int, plain: Bool
](
    seg: _Static,
    input: Pointer[Byte, _],
    n: Int,
    mut cur: IndexCursor,
    limit: Int,
    mut out: S,
):
    """The gram filter from `cur` to `limit` or a full batch."""
    var filter = seg.unsafe_offset(Int(_get[DType.int32](seg, 4 * _H_FILTER)))
    var fold = _get[DType.uint32](seg, 4 * _H_FOLD)
    var shift = _get[DType.uint32](seg, 4 * _H_SHIFT)
    var shift_long = UInt64(shift) + 32
    var fold_long = UInt64(fold) * 0x100000001
    var cands = Array[Int32, _BATCH](uninitialized=True)
    var cp = cands.unsafe_ptr()
    var count = 0
    var base = cur.pos
    var pos = base

    @always_inline
    def look(
        at: Int,
    ) {
        imm filter,
        imm shift,
        imm shift_long,
        imm input,
        imm fold,
        imm fold_long,
    } -> UInt8:
        comptime if gram > 4:
            var k = _get[DType.uint64](input, at)
            comptime if not plain:
                k |= fold_long
            k = (k << UInt64(64 - 8 * gram)) * _HASH_LONG
            return filter[unsafe_offset=Int(k >> shift_long)]
        else:
            var k = _get[DType.uint32](input, at)
            comptime if not plain:
                k |= fold
            return filter[unsafe_offset=Int((k * _multiplier(gram)) >> shift)]

    if pos == 0 and gram <= n:
        # The one position without a byte before it.
        cp[unsafe_offset=0] = 0
        count = 1
        pos = s
    # A position reads the gram, as a word, and the byte behind it.
    comptime ahead = 7 * s + (8 if gram > 4 else 5)
    var last = min(n - ahead, limit)
    var room = _BATCH - 8
    comptime if S.EARLY:
        if cur.eager and base == 0:
            # (As in `_window_fill`: the first candidates by themselves.)
            room = 1
    while pos <= last and count <= room:
        var q = pos + 4 * s
        var a = (
            look(pos) | look(pos + s) | look(pos + 2 * s) | look(pos + 3 * s)
        )
        var b = look(q) | look(q + s) | look(q + 2 * s) | look(q + 3 * s)
        if (a | b) != 0:
            # Which of the eight, without a branch for each. The byte
            # found also says which neighbours the literals have there.
            comptime for i in range(8):
                var at = pos + i * s
                var cell = UInt32(look(at))
                var before = UInt32(input[unsafe_offset=at - 1]) & 3
                var after = UInt32(input[unsafe_offset=at + gram]) & 3
                cp[unsafe_offset=count] = Int32(at - base)
                count += Int((cell >> before) & (cell >> (after + 4)) & 1)
        pos = q + 4 * s
    if pos > n - ahead:
        while pos + gram <= n and count < _BATCH:
            cp[unsafe_offset=count] = Int32(pos - base)
            var k: UInt32
            comptime if gram > 4:
                k = _hash_long(gram, _long_key_at(input, n, pos) | fold_long)
            else:
                k = (_key_at(input, n, pos) | fold) * _multiplier(gram)
            count += Int(filter[unsafe_offset=Int(k >> shift)] != 0)
            pos += s
        cur.done = pos + gram > n
    cur.pos = pos
    if unlikely(count > cur.most):
        cur.crowded = True
        return
    if count > 0:
        _confirm[gram, plain](seg, input, n, cp, count, base, out)


comptime _W = simd_width_of[DType.uint8]()
comptime _V = SIMD[DType.uint8, _W]
comptime _Mask = SIMD[DType.uint8, 16]


@always_inline
def _carry[n: Int](prev: _V, cur: _V) -> _V:
    """`cur` moved up n lanes, the low n lanes from `prev`'s top."""
    return prev.join(cur).slice[_W, offset=_W - n]()


@always_inline
def _copy_short[
    o: MutOrigin, //, W: Int
](to: Pointer[Byte, o], from_: Pointer[Byte, _], n: Int):
    """Copy `n` < `W` bytes, `W` a power of two up to 64: two loads that
    overlap."""
    comptime for shift in range(1, 6):
        comptime H = W >> shift
        comptime if H >= 4:
            if n >= H:
                var a = from_.unsafe_load[width=H]()
                var b = from_.unsafe_offset(n - H).unsafe_load[width=H]()
                to.unsafe_store(a)
                to.unsafe_offset(n - H).unsafe_store(b)
                return
    for i in range(n):
        to[unsafe_offset=i] = from_[unsafe_offset=i]


@no_inline
def _window_fill[
    S: HitSink, //, k: Int, plain: Bool
](
    seg: _Static,
    input: Pointer[Byte, _],
    n: Int,
    mut cur: IndexCursor,
    limit: Int,
    mut out: S,
):
    """The Teddy filter from `cur` to `limit` or a full batch: a lane of a
    chunk's result names the buckets whose window may END there."""
    comptime if _by_64(k):
        _window_fill_64[k, plain](seg, input, n, cur, limit, out)
        return
    var masks = seg.unsafe_offset(_H_MASKS)

    @always_inline
    def mask(j: Int) {imm masks} -> _Mask:
        return masks.unsafe_offset(16 * j).unsafe_load[width=16]()

    var lo0 = mask(0)
    var hi0 = mask(1)
    var lo1 = mask(2)
    var hi1 = mask(3)
    var lo2 = mask(4)
    var hi2 = mask(5)
    var lo3 = mask(6)
    var hi3 = mask(7)
    var p0 = _V(0)
    var p1 = _V(0)
    var p2 = _V(0)

    @always_inline
    def ends(
        v: _V,
    ) {
        mut p0,
        mut p1,
        mut p2,
        imm lo0,
        imm hi0,
        imm lo1,
        imm hi1,
        imm lo2,
        imm hi2,
        imm lo3,
        imm hi3,
    } -> _V:
        var lo = v & 0x0F
        var hi = v >> 4
        var r0 = nibble_lookup(lo0, lo) & nibble_lookup(hi0, hi)
        comptime if k == 1:
            return r0
        var r1 = nibble_lookup(lo1, lo) & nibble_lookup(hi1, hi)
        var c: _V
        comptime if k == 2:
            c = _carry[1](p0, r0) & r1
        else:
            var r2 = nibble_lookup(lo2, lo) & nibble_lookup(hi2, hi)
            comptime if k == 3:
                c = _carry[2](p0, r0) & _carry[1](p1, r1) & r2
            else:
                var r3 = nibble_lookup(lo3, lo) & nibble_lookup(hi3, hi)
                c = (_carry[3](p0, r0) & _carry[2](p1, r1)) & (
                    _carry[1](p2, r2) & r3
                )
                p2 = r2
        p0 = r0
        p1 = r1
        return c

    var cands = Array[Int32, _BATCH](uninitialized=True)
    var cp = cands.unsafe_ptr()
    var count = 0
    # Offsets from a base below every start, so they stay positive.
    var base = cur.pos - (k - 1)

    @always_inline
    def collect(pos: Int, c: _V) {mut count, imm cp, imm base}:
        var bits = lane_bits(c.ne(0))
        while bits != 0:
            cp[unsafe_offset=count] = Int32(
                pos + first_lane_index(bits) - (k - 1) - base
            )
            count += 1
            bits = clear_first_lane(bits)

    @always_inline
    def collect_few(c: _V) {mut count, imm cp, imm base} -> Int:
        """The first candidates of the input, in its first chunk; where the
        scan goes on, or 0 for none."""
        var bits = lane_bits(c.ne(0))
        var to = 0
        while bits != 0 and count < _EAGER_MOST:
            to = first_lane_index(bits) + 1
            cp[unsafe_offset=count] = Int32(to - k - base)
            count += 1
            bits = clear_first_lane(bits)
        return to if bits != 0 else (_W if count > 0 else 0)

    var pos = cur.pos
    if pos >= _W:
        _ = ends(input.unsafe_offset(pos - _W).unsafe_load[width=_W]())
    elif pos > 0:
        # Behind the first few candidates (`collect_few`). What the first
        # lanes carry in is not looked up and passes; the confirm looks.
        p0 = _V(255)
        p1 = p0
        p2 = p0
    # See `IndexCursor.eager`.
    var first = 0
    var last = min(n - 4 * _W, limit)
    while pos <= last:
        var c0 = ends(input.unsafe_offset(pos).unsafe_load[width=_W]())
        var c1 = ends(input.unsafe_offset(pos + _W).unsafe_load[width=_W]())
        var c2 = ends(input.unsafe_offset(pos + 2 * _W).unsafe_load[width=_W]())
        var c3 = ends(input.unsafe_offset(pos + 3 * _W).unsafe_load[width=_W]())
        if any_nonzero_lane[W=_W]((c0 | c1) | (c2 | c3)):
            comptime if S.EARLY:
                if cur.eager and pos == 0:
                    first = collect_few(c0)
                    if first > 0:
                        break
            collect(pos, c0)
            collect(pos + _W, c1)
            collect(pos + 2 * _W, c2)
            collect(pos + 3 * _W, c3)
            if count > _BATCH - 4 * _W:
                pos += 4 * _W
                break
        pos += 4 * _W
    comptime if S.EARLY:
        if cur.eager and first == 0 and pos == 0 and _W < n <= 4 * _W:
            first = collect_few(ends(input.unsafe_load[width=_W]()))
            pos = _W
    if first > 0:
        pos = first
    elif pos + 4 * _W > n and count <= _BATCH - 4 * _W:
        while pos + _W <= n:
            var c = ends(input.unsafe_offset(pos).unsafe_load[width=_W]())
            collect(pos, c)
            pos += _W
        if pos < n and n >= _W:
            # The rest as the end of the last chunk there is. What its first
            # lanes carry in is not known and passes; the confirm looks.
            p0 = _V(255)
            p1 = p0
            p2 = p0
            var again = UInt8(pos - (n - _W))
            var c = ends(input.unsafe_offset(n - _W).unsafe_load[width=_W]())
            c = iota[DType.uint8, _W]().lt(again).select(_V(0), c)
            collect(n - _W, c)
        elif pos < n:
            # The rest as a chunk of its own, zeros behind it: a window
            # that reaches past the end needs a zero byte, and the end
            # test of the confirm refuses it.
            var rest = _V(0)
            var rp = Pointer(to=rest).unsafe_bitcast[Byte]()
            _copy_short[_W](rp, input.unsafe_offset(pos), n - pos)
            collect(pos, ends(rest))
        cur.done = True
    cur.pos = pos
    if unlikely(count > cur.most):
        cur.crowded = True
        return
    if count > 0:
        _confirm[k, plain](seg, input, n, cp, count, base, out)


@always_inline
def _window_fill_64[
    S: HitSink, //, k: Int, plain: Bool
](
    seg: _Static,
    input: Pointer[Byte, _],
    n: Int,
    mut cur: IndexCursor,
    limit: Int,
    mut out: S,
):
    """`_window_fill` where one instruction looks a vector up in a table of 64
    (`HAS_TABLE_64`). A byte goes by its low six bits, not by two nibbles, so a
    bucket keeps apart what it holds: `a` and `!` pass for each other, but not
    any two letters. Byte `j` of the windows is a load of its own, `j` further
    on (moving lanes across registers takes the port the lookups need), and a
    lane names the buckets whose window may START there."""
    comptime T = SIMD[DType.uint8, 64]
    var tables = Array[T, 4](uninitialized=True)
    comptime for j in range(k):
        tables.unsafe_get(j) = seg.unsafe_offset(_H_MASKS + 64 * j).unsafe_load[
            width=64
        ]()
    var t0 = tables.unsafe_get(0)
    var t1 = tables.unsafe_get(min(1, k - 1))
    var t2 = tables.unsafe_get(min(2, k - 1))
    var t3 = tables.unsafe_get(k - 1)

    @always_inline
    def one[j: Int](v: _V) {imm t0, imm t1, imm t2, imm t3} -> _V:
        var t = t0
        comptime if j == 1:
            t = t1
        elif j == 2:
            t = t2
        elif j == 3:
            t = t3
        return rebind[_V](table_lookup_64(t, rebind[T](v)))

    @always_inline
    def starts(at: Int) {imm input, imm one} -> _V:
        var c = one[0](input.unsafe_offset(at).unsafe_load[width=_W]())
        comptime for j in range(1, k):
            c &= one[j](input.unsafe_offset(at + j).unsafe_load[width=_W]())
        return c

    var cands = Array[Int32, _BATCH](uninitialized=True)
    var cp = cands.unsafe_ptr()
    var count = 0
    var base = cur.pos

    @always_inline
    def collect(pos: Int, c: _V) {mut count, imm cp, imm base}:
        var bits = lane_bits(c.ne(0))
        while bits != 0:
            cp[unsafe_offset=count] = Int32(pos + first_lane_index(bits) - base)
            count += 1
            bits = clear_first_lane(bits)

    @always_inline
    def collect_few(c: _V) {mut count, imm cp, imm base} -> Int:
        # (see `_window_fill`)
        var bits = lane_bits(c.ne(0))
        var to = 0
        while bits != 0 and count < _EAGER_MOST:
            to = first_lane_index(bits) + 1
            cp[unsafe_offset=count] = Int32(to - 1 - base)
            count += 1
            bits = clear_first_lane(bits)
        return to if bits != 0 else (_W if count > 0 else 0)

    var pos = cur.pos
    var first = 0  # (see `_window_fill`)
    var last = min(n - 4 * _W - k + 1, limit)
    while pos <= last:
        var c0 = starts(pos)
        var c1 = starts(pos + _W)
        var c2 = starts(pos + 2 * _W)
        var c3 = starts(pos + 3 * _W)
        if any_nonzero_lane[W=_W]((c0 | c1) | (c2 | c3)):
            comptime if S.EARLY:
                if cur.eager and pos == 0:
                    first = collect_few(c0)
                    if first > 0:
                        break
            collect(pos, c0)
            collect(pos + _W, c1)
            collect(pos + 2 * _W, c2)
            collect(pos + 3 * _W, c3)
            if count > _BATCH - 4 * _W:
                pos += 4 * _W
                break
        pos += 4 * _W
    comptime if S.EARLY:
        if (
            cur.eager
            and first == 0
            and pos == 0
            and _W + k - 1 < n < 4 * _W + k
        ):
            first = collect_few(starts(0))
            pos = _W
    if first > 0:
        pos = first
    elif pos + 4 * _W + k - 1 > n and count <= _BATCH - 4 * _W:
        while pos + _W + k - 1 <= n:
            collect(pos, starts(pos))
            pos += _W
        if pos + k <= n:
            # The rest, zeros behind the end: the end test of the confirm
            # refuses a window that reaches past it.
            var lanes = iota[DType.uint8, _W]()
            var c = _V(255)
            comptime for j in range(k):
                var v = masked_load[_W](
                    input.unsafe_offset(pos + j),
                    lanes.lt(UInt8(min(n - pos - j, _W))),
                    _V(0),
                )
                c &= one[j](v)
            collect(pos, c)
        cur.done = True
    cur.pos = pos
    if unlikely(count > cur.most):
        cur.crowded = True
        return
    if count > 0:
        _confirm[k, plain](seg, input, n, cp, count, base, out)


@always_inline
def lit_index_fill[
    S: HitSink, //, shape: IndexShape, most: Int = _FILL_MOST
](
    blob: _Static,
    input: Span[Byte, _],
    mut cur: IndexCursor,
    limit: Int,
    mut out: S,
):
    """Go on with the scan of one segment: (id, end) for the literals found,
    in the order of their windows, until `cur.done`, or for a while:
    past `limit` or `most` bytes, or after a batch of candidates."""
    var seg = blob.unsafe_offset(Int(_get[DType.int32](blob, 4 * cur.segment)))
    # Candidates are 32-bit offsets from where a fill begins.
    var to = min(limit, cur.pos + most)
    comptime if shape.teddy:
        _window_fill[shape.gram, shape.plain](
            seg, input.unsafe_ptr(), len(input), cur, to, out
        )
    else:
        _gram_fill[shape.gram, shape.step, shape.plain](
            seg, input.unsafe_ptr(), len(input), cur, to, out
        )


comptime _EARLY_FIRST = 256
"""Bytes a scan that may stop goes before it first asks; each further
stretch is as long as all before it."""


@always_inline
def _segment_scan_until[
    S: HitSink, //, shape: IndexShape, segment: Int
](blob: _Static, input: Span[Byte, _], mut out: S):
    """One segment to its end, or until `out` has enough."""
    var cur = IndexCursor(segment)
    var limit = len(input)
    comptime if S.STOPS:
        limit = _EARLY_FIRST
        cur.eager = True
    while not cur.done:
        lit_index_fill[shape](blob, input, cur, limit, out)
        comptime if S.STOPS:
            if out.over():
                return
            if cur.pos > limit:
                limit *= 2


@always_inline
def index_scan_until[
    G: ReportGate, //, shapes: IndexShapes
](blob: _Static, input: Span[Byte, _], mut gate: G) -> List[SetMatch]:
    """The literal lane of a set: every report, sorted and without
    duplicates, or what is left once `gate` has enough."""
    var out = List[SetMatch]()
    comptime if G.EARLY:
        var hits = _GateHits(Pointer(to=gate))
        _segment_scan_until[shapes.first, 0](blob, input, hits)
        comptime if shapes.count > 1:
            if not hits.full:
                _segment_scan_until[shapes.second, 1](blob, input, hits)
        swap(out, hits.list)
    else:
        var stack = Array[SetMatch, FEW_HITS](uninitialized=True)
        var hits = HitList(stack.unsafe_ptr())
        _segment_scan_until[shapes.first, 0](blob, input, hits)
        out = hits.take()
        order_reports(out)
        comptime if shapes.count > 1:
            hits = HitList(stack.unsafe_ptr())
            _segment_scan_until[shapes.second, 1](blob, input, hits)
            var more = hits.take()
            if len(more) > 0:
                order_reports(more)
                return merge_reports(out^, more)
    return out^
