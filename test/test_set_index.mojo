"""The literal index (set_index.mojo): hashed grams, Teddy windows and the
confirm behind both, against a brute-force scan.

The index is built at run time and walked by every instantiation of the
filler, so that one binary covers literal sets of every size and shape; the
`RegexSet` that would run them is pinned in test_set_phase1 and test_set_ac.
"""

from emberregex.set_index import (
    _CASELESS,
    _SET_FREQ,
    _cell_set,
    _set_share,
    _share_of,
    _shares_by_eight,
    BYTE_FREQ,
    FEW_HITS,
    HitList,
    HitSink,
    IndexCursor,
    IndexShape,
    LitIndex,
    LitPool,
    LONG_GRAM,
    MAX_STEP,
    TEDDY_MAX,
    build_lit_index,
    lit_index_fill,
)
from emberregex.set_pike import (
    SetMatch,
    merge_reports,
    order_reports,
    sort_reports,
)
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE, HAS_TABLE_64
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
    TestSuite,
)


struct _Rng(Movable):
    var x: Int

    def __init__(out self, seed: Int):
        self.x = seed * 7919 + 1

    def below(mut self, n: Int) -> Int:
        self.x = (self.x * 1103515245 + 12345) & 0x7FFFFFFF
        return (self.x >> 9) % n


struct _Lit(Copyable, Movable):
    var bytes: List[Int]
    var fold: List[Bool]

    def __init__(out self):
        self.bytes = List[Int]()
        self.fold = List[Bool]()


def _pool(lits: List[_Lit]) -> LitPool:
    var pool = LitPool()
    for i in range(len(lits)):
        var cells = List[Int]()
        for j in range(len(lits[i].bytes)):
            cells.append(lits[i].bytes[j] + (256 if lits[i].fold[j] else 0))
        pool.add(cells, i)
    return pool^


struct _Eager(HitSink):
    """The literals found, for a scan that wants the first ones early."""

    comptime STOPS = False
    comptime EARLY = True

    var list: List[SetMatch]
    var batches: Int

    def __init__(out self):
        self.list = List[SetMatch]()
        self.batches = 0

    def over(self) -> Bool:
        return False

    def reserve(mut self, more: Int):
        pass

    def put(mut self, id: Int, end: Int, holds: Bool):
        if holds:
            self.list.append(SetMatch(id, end))

    def flush(mut self):
        self.batches += 1


def _fill_eager(
    index: LitIndex, text: Span[Byte, _], dense: Bool = False
) raises -> List[SetMatch]:
    """The first few candidates come in a batch of their own, which `dense`,
    a text full of them, shows."""
    var blob = rebind[Pointer[Byte, ImmStaticOrigin]](
        index.blob.as_bytes().unsafe_ptr()
    )
    var out = _Eager()
    ref s = index.shapes[0]
    var cur = IndexCursor(0)
    cur.eager = True
    while not cur.done:
        comptime for g in range(1, LONG_GRAM + 1):
            comptime for plain in [False, True]:
                if s.gram == g and s.plain == plain:
                    comptime for step in range(1, MAX_STEP + 1):
                        if not s.teddy and s.step == step:
                            lit_index_fill[IndexShape(False, g, step, plain)](
                                blob, text, cur, len(text), out
                            )
                    comptime if g < 5:
                        if s.teddy:
                            lit_index_fill[IndexShape(True, g, 1, plain)](
                                blob, text, cur, len(text), out
                            )
        if dense and out.batches == 1:
            assert_true(0 < len(out.list) < 10)
    assert_true(out.batches > 1 or not dense)
    order_reports(out.list)
    return out.list.copy()


def _fill[
    most: Int = 1 << 30
](
    index: LitIndex, text: Span[Byte, _], limit: Int, crowd: Int = Int.max
) raises -> List[SetMatch]:
    """A scan that stops after every `limit` bytes. A fill goes `most` bytes
    and the block it is in, whatever the limit. One that finds more than
    `crowd` places to look at is the last."""
    var blob = rebind[Pointer[Byte, ImmStaticOrigin]](
        index.blob.as_bytes().unsafe_ptr()
    )
    var stack = Array[SetMatch, FEW_HITS](uninitialized=True)
    var out = HitList(stack.unsafe_ptr())
    for k in range(len(index.shapes)):
        var s = index.shapes[k]
        var cur = IndexCursor(k)
        cur.most = crowd
        while not cur.done and not cur.crowded:
            var from_ = cur.pos
            var until = from_ + limit
            comptime for g in range(1, LONG_GRAM + 1):
                comptime for plain in [False, True]:
                    if s.gram == g and s.plain == plain:
                        comptime for step in range(1, MAX_STEP + 1):
                            if not s.teddy and s.step == step:
                                lit_index_fill[
                                    IndexShape(False, g, step, plain), most
                                ](blob, text, cur, until, out)
                        comptime if g < 5:
                            if s.teddy:
                                lit_index_fill[
                                    IndexShape(True, g, 1, plain), most
                                ](blob, text, cur, until, out)
            assert_true(cur.pos - from_ <= most + 512)
    var list = out.take()
    order_reports(list)
    return list^


def _brute(lits: List[_Lit], text: Span[Byte, _]) -> List[SetMatch]:
    var out = List[SetMatch]()
    for end in range(len(text) + 1):
        for i in range(len(lits)):
            var n = len(lits[i].bytes)
            if n > end:
                continue
            var same = True
            for j in range(n):
                var c = Int(text[end - n + j])
                if lits[i].fold[j] and 65 <= c <= 90:
                    c += 32
                if c != lits[i].bytes[j]:
                    same = False
                    break
            if same:
                out.append(SetMatch(i, end))
    return out^


def _assert_same(
    got: List[SetMatch], want: List[SetMatch], label: String
) raises:
    assert_equal(len(got), len(want), label)
    for i in range(len(got)):
        assert_true(got[i] == want[i], label)


def _random_lits(
    mut r: _Rng, count: Int, least: Int, most: Int, letters: Int, fold: Int
) -> List[_Lit]:
    """`fold`: 0 for none, 1 for some literals, 2 for all."""
    var lits = List[_Lit]()
    for _ in range(count):
        var lit = _Lit()
        var caseless = fold == 2 or fold == 1 and r.below(3) == 0
        for _ in range(least + r.below(most - least + 1)):
            lit.bytes.append(97 + r.below(letters))
            lit.fold.append(caseless)
        # A byte over 127 now and then, and one next to a letter's other
        # case ('@' and '`' differ by the same bit).
        if r.below(6) == 0:
            var at = r.below(len(lit.bytes))
            lit.bytes[at] = [0xC3, 0xFF, 0x40, 0x60, 0][r.below(5)]
            lit.fold[at] = False
        lits.append(lit^)
    return lits^


def _text_of(mut r: _Rng, lits: List[_Lit], n: Int, letters: Int) -> List[Byte]:
    """Literals, whole or cut, in other cases, between loose bytes."""
    var out = List[Byte]()
    while len(out) < n:
        if r.below(2) == 0:
            for _ in range(r.below(9)):
                out.append(Byte(97 + r.below(letters)))
        else:
            ref lit = lits[r.below(len(lits))]
            var cut = len(lit.bytes) if r.below(4) else r.below(
                len(lit.bytes) + 1
            )
            var upper = r.below(4) == 0
            for j in range(cut):
                var c = lit.bytes[j]
                if upper and 97 <= c <= 122:
                    c -= 32
                out.append(Byte(c))
    out.shrink(n)
    return out^


def _syllables(
    mut r: _Rng, count: Int, least: Int, most: Int, fold: Bool, of: Int = 7
) -> List[_Lit]:
    """Literals of `least` to `most` of the first `of` common syllables."""
    var parts: List[String] = [
        "the", "ing", "and", "ion", "ent", "ter", "is", "con", "men", "tio",
        "ver", "pro", "est", "all", "ati", "ess", "her", "out", "ide", "ear",
    ]  # fmt: skip
    var lits = List[_Lit]()
    for _ in range(count):
        var lit = _Lit()
        for _ in range(least + r.below(most - least + 1)):
            for b in parts[r.below(of)].as_bytes():
                lit.bytes.append(Int(b))
                lit.fold.append(fold)
        lits.append(lit^)
    return lits^


def test_against_brute_force() raises:
    var r = _Rng(3)
    # Which fillers ran: Teddy by gram, hashed grams by gram and step.
    var teddy = List[Int](fill=0, length=5)
    var gram = List[Int](fill=0, length=6 * (MAX_STEP + 1))
    var twice = 0
    var reports = 0
    # count, shortest, longest, letters, fold
    var kinds: List[Tuple[Int, Int, Int, Int, Int]] = [
        (1, 1, 1, 26, 0),
        (6, 1, 2, 20, 1),
        (3, 3, 3, 26, 0),
        (4, 2, 5, 26, 0),
        (5, 4, 30, 26, 1),
        (12, 5, 9, 26, 2),
        (200, 2, 2, 26, 0),
        (60, 3, 3, 26, 1),
        (90, 4, 4, 26, 0),
        (90, 5, 12, 26, 2),
        (200, 6, 6, 20, 0),
        (250, 7, 40, 26, 1),
        (200, 8, 8, 26, 0),
        (200, 9, 9, 26, 0),
        (60, 1, 12, 26, 1),
        (200, 2, 20, 26, 0),
        (200, 3, 3, 26, 0),
        # (Of the syllables below: grams of four of them are not rare.)
        (150, 3, 5, 0, 0),
        (90, 4, 6, 0, 1),
    ]
    for round in range(4):
        for k in kinds:
            var lits = List[_Lit]()
            if k[3] == 0:
                lits = _syllables(r, k[0], k[1], k[2], k[4] == 1)
            else:
                lits = _random_lits(r, k[0], k[1], k[2], k[3], k[4])
            var index = build_lit_index(_pool(lits))
            assert_true(index.valid)
            for s in index.shapes:
                if s.teddy:
                    teddy[s.gram] += 1
                else:
                    gram[s.gram * (MAX_STEP + 1) + s.step] += 1
            twice += Int(len(index.shapes) == 2)
            var text = _text_of(r, lits, 700, k[3] or 26)
            # (A literal at the very end: its last gram has no eight bytes.)
            for b in lits[r.below(len(lits))].bytes:
                text.append(UInt8(b))
            for n in range(round, 131, 4):
                # The last bytes of the buffer: a read past them is out.
                var part = Span(text)[len(text) - n :]
                var want = _brute(lits, part)
                reports += len(want)
                var label = String(k[0], " literals, round ", round, " n=", n)
                _assert_same(_fill(index, part, 1 << 60), want, label)
                _assert_same(_fill(index, part, 7), want, label + " in steps")
                if len(index.shapes) == 1:
                    _assert_same(
                        _fill_eager(index, part), want, label + " eager"
                    )
            _assert_same(
                _fill(index, text, 100), _brute(lits, text), "the whole text"
            )
            if len(index.shapes) == 1:
                _assert_same(
                    _fill_eager(index, text), _brute(lits, text), "eager"
                )
            if round == 0:
                # As a text past the 32 bits of an offset is filled.
                var long = text.copy()
                long.extend(text.copy())
                _assert_same(
                    _fill[64](index, long, 1 << 60), _brute(lits, long), "parts"
                )
    var one = List[_Lit]()
    one.append(_Lit())
    for c in "ab".as_bytes():
        one[0].bytes.append(Int(c))
        one[0].fold.append(False)
    var dense = String("ab") * 400
    _assert_same(
        _fill_eager(build_lit_index(_pool(one)), dense.as_bytes(), True),
        _brute(one, dense.as_bytes()),
        "dense",
    )
    assert_true(reports > 5000)
    assert_true(twice > 0)
    for step in range(1, MAX_STEP + 1):
        var seen = 0
        for g in range(2, LONG_GRAM + 1):
            seen += gram[g * (MAX_STEP + 1) + step]
        assert_true(seen > 0, String("no index of step ", step))
    comptime if HAS_FAST_BYTE_SHUFFLE:
        for g in range(1, 5):
            assert_true(teddy[g] > 0, String("no Teddy of ", g, " bytes"))


def test_grams_of_five_bytes() raises:
    """They are for literals that share their grams of four, where Teddy does not
    take so many, or costs as much."""
    var r = _Rng(5)
    for fold in [False, True]:
        var lits = _syllables(r, TEDDY_MAX + 88, 5, 7, fold, 20)
        var index = build_lit_index(_pool(lits))
        assert_equal(index.shapes[0].gram, LONG_GRAM)
        var text = _text_of(r, lits, 600, 26)
        for b in lits[3].bytes:
            text.append(UInt8(b))
        # The last gram has no eight bytes, and the bytes behind the text are
        # none of its own.
        for n in [0, 4, 5, 7, 8, 9, 15, 40, 64, 65, 130, len(text)]:
            var part = Span(text)[len(text) - n :]
            var want = _brute(lits, part)
            _assert_same(_fill(index, part, 1 << 60), want, String(n))
            _assert_same(_fill(index, part, 7), want, String(n, " in steps"))


def _words(words: List[String]) -> LitPool:
    var pool = LitPool()
    for i in range(len(words)):
        var cells = List[Int]()
        for b in words[i].as_bytes():
            cells.append(Int(b))
        pool.add(cells, i)
    return pool^


def test_teddy_length() raises:
    """Three bytes are enough for a few literals, and a quarter off the time a
    miss takes; many need the fourth."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var few = build_lit_index(
            _words(["ERROR", "WARN", "FATAL", "panic:", "timeout"])
        )
        assert_equal(len(few.shapes), 1)
        assert_true(few.shapes[0].teddy)
        assert_equal(few.shapes[0].gram, 3)
        # fmt: off
        var many = build_lit_index(_words([
            "the ", "ther", "tion", "ing ", "atio", "that", "ther", "ence",
            "ment", "here", "inte", "ered", "ered", "ever", "rest", "test",
            "nter", "ions", "ance", "ting", "tere", "hers", "enti", "sion",
            "rate", "ates", "ists", "ness", "ones", "ened", "ened", "ents",
        ]))
        # fmt: on
        assert_equal(len(many.shapes), 1)
        assert_true(many.shapes[0].teddy)
        assert_equal(many.shapes[0].gram, 4)


def test_share_of_a_set() raises:
    """What share of the text a mask lets by, for masks of both kinds whichever
    the target has: as the masks see the bytes, and with the sums that the
    grouping looks up instead."""
    var r = _Rng(23)
    var low_six = materialize[_SET_FREQ]()
    var bytes = materialize[BYTE_FREQ]()
    var shares = _shares_by_eight()
    for by_64 in [False, True]:
        var freq = Pointer(to=low_six if by_64 else bytes).unsafe_bitcast[
            Float64
        ]()
        for n in range(1, 60):
            var set = 0
            var has = List[Bool](fill=False, length=256)
            for _ in range(n % 12 + 1):
                var b = 97 + r.below(26)
                var folded = r.below(2) == 1
                set |= _cell_set(b + (_CASELESS if folded else 0), by_64)
                has[b] = True
                if folded:
                    has[b - 32] = True
            var want = 0.0
            for v in range(64 if by_64 else 256):
                var lets = False
                if by_64:
                    for b in range(v, 256, 64):
                        lets = lets or has[b]
                else:
                    # Its low nibble is that of one byte, its high one that of
                    # another.
                    var lo = False
                    var hi = False
                    for b in range(256):
                        lo = lo or (has[b] and b & 15 == v & 15)
                        hi = hi or (has[b] and b >> 4 == v >> 4)
                    lets = lo and hi
                if lets:
                    want += freq[unsafe_offset=v]
            assert_almost_equal(_set_share(freq, set, by_64), want)
            if by_64 == HAS_TABLE_64:
                assert_almost_equal(_share_of(shares.unsafe_ptr(), set), want)


def test_text_full_of_literals() raises:
    # A batch of candidates is full long before the text is over; and a scan
    # with something better to do hands over at the first batch, before it has
    # reported any of it. Each of the fillers.
    var r = _Rng(17)
    # count, length, Teddy's window or 0 for hashed grams
    for k in [(1, 1, 1), (3, 2, 2), (3, 3, 3), (600, 6, 0)]:
        var lits = _random_lits(r, k[0], k[1], k[1], 3 if k[0] < 9 else 26, 0)
        var index = build_lit_index(_pool(lits))
        assert_equal(len(index.shapes), 1)
        comptime if HAS_FAST_BYTE_SHUFFLE:
            ref shape = index.shapes[0]
            assert_equal(shape.gram if shape.teddy else 0, k[2])
        var text = List[Byte]()
        while len(text) < 3000:
            for b in lits[r.below(len(lits))].bytes:
                text.append(Byte(b))
        var want = _brute(lits, text)
        assert_true(len(want) >= 400)
        var label = String(k[0], " of ", k[1])
        _assert_same(_fill(index, text, 1 << 60), want, label)
        _assert_same(_fill(index, text, 1 << 60, 9000), want, label)
        _assert_same(_fill(index, text, 1 << 60, 20), List[SetMatch](), label)


def test_what_is_refused() raises:
    var r = _Rng(11)
    # Literals that no bytes tell apart: a hash chain may not hold them all.
    var same = List[_Lit]()
    for n in range(1, 41):
        var lit = _Lit()
        for _ in range(n):
            lit.bytes.append(97)
            lit.fold.append(False)
        same.append(lit^)
    assert_false(build_lit_index(_pool(same)).valid)
    assert_false(build_lit_index(LitPool()).valid)
    assert_false(build_lit_index(_words(["ab", ""])).valid)
    # More one-byte literals than Teddy takes, and nothing to hash.
    var bytes = List[_Lit]()
    for i in range(513):
        var lit = _Lit()
        lit.bytes.append(i & 255)
        lit.fold.append(False)
        bytes.append(lit^)
    assert_false(build_lit_index(_pool(bytes)).valid)
    # Its records have numbers of 16 bits, and each literal has one for each
    # of the places a step can land on.
    assert_false(
        build_lit_index(
            _pool(_random_lits(r, (1 << 16) // MAX_STEP + 1, 12, 12, 26, 0))
        ).valid
    )
    # Two hundred that end alike are found by their beginnings.
    var tails = _random_lits(r, 200, 4, 4, 26, 0)
    for i in range(200):
        for _ in range(12):
            tails[i].bytes.append(101)
            tails[i].fold.append(False)
    var index = build_lit_index(_pool(tails))
    assert_true(index.valid)
    var text = _text_of(r, tails, 3000, 26)
    _assert_same(_fill(index, text, 1 << 60), _brute(tails, text), "tails")


def test_reports_are_sorted_and_merged() raises:
    # Reports arrive nearly in order: runs that are, blocks that are not,
    # and duplicates.
    var r = _Rng(29)
    for n in [0, 1, 2, 3, 17, 64, 200, 3000]:
        for far in [1, 4, 40, 4000]:
            for ids in [1, 3, 1000]:
                var a = List[SetMatch]()
                var b = List[SetMatch]()
                for i in range(n):
                    var m = SetMatch(r.below(ids), 5 + i // 2 + r.below(far))
                    a.append(m)
                    if r.below(3) == 0:
                        b.append(m)
                    if r.below(3) == 0:
                        b.append(SetMatch(r.below(ids), r.below(n)))
                var want = List[SetMatch]()
                for m in a:
                    want.append(m)
                for m in b:
                    want.append(m)
                sort_reports(want)
                var once = List[SetMatch]()
                for m in want:
                    if len(once) == 0 or not once[len(once) - 1] == m:
                        once.append(m)
                order_reports(a)
                order_reports(b)
                _assert_same(
                    merge_reports(a^, b), once, String(n, " far ", far)
                )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
