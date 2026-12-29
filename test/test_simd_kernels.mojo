"""Tests for the shufti/truffle SIMD kernels and nibble DFA acceleration.

Kernel-level: both encodings are checked against direct set membership for
every byte value, at positions covering the vector path and the scalar
tail; the wide (32/64-entry) table lookups backing Sheng are checked
against a scalar reference on pseudorandom tables. Regex-level: patterns
whose self-looping DFA states now carry nibble acceleration are pinned (so
detection regressions are caught) and exercised on inputs with long runs,
including bytes >= 0x80.
"""

from emberregex import Regex
from emberregex.backtrack import (
    _sbt_eat_run,
    _sbt_exit_before,
    _sbt_lanes_differ,
)
from emberregex.simd_kernels import (
    AccelKind,
    AccelSet,
    HAS_FAST_BYTE_SHUFFLE,
    HAS_WIDE_BYTE_SHUFFLE,
    NIBBLE_TABLE_SIZE,
    _class_contains,
    bits_of,
    build_class_masks,
    find_in_class,
    find_repeated_byte,
    find_word_start,
    nibble_table_from,
    rfind_in_class,
    table_lookup_32,
    table_lookup_64,
)
from emberregex.simd_scan import simd_find_any, simd_find_byte, simd_find_then
from emberregex.static_bytes import filled_string, static_bytes
from emberregex.static_dfa import _find_exit2
from emberregex.static_rdfa import _rfind_exit2
from std.bit import count_trailing_zeros
from std.memory import pack_bits
from std.sys import simd_width_of
from std.testing import assert_true, assert_false, assert_equal, TestSuite


def _digit_dot_stops() -> List[Int]:
    """Digits + '.': two distinct high nibbles -> shufti-encodable."""
    var stops = List[Int]()
    for b in range(ord("0"), ord("9") + 1):
        stops.append(b)
    stops.append(ord("."))
    return stops^


def _nonword_stops() -> List[Int]:
    """Complement of [A-Za-z0-9_]: all 16 high nibbles, and
    five in the class -> outside."""
    var stops = List[Int]()
    for b in range(256):
        var is_word = (
            (b >= ord("a") and b <= ord("z"))
            or (b >= ord("A") and b <= ord("Z"))
            or (b >= ord("0") and b <= ord("9"))
            or b == ord("_")
        )
        if not is_word:
            stops.append(b)
    return stops^


def _is_word(b: Int) -> Bool:
    return (
        (b >= ord("a") and b <= ord("z"))
        or (b >= ord("A") and b <= ord("Z"))
        or (b >= ord("0") and b <= ord("9"))
        or b == ord("_")
    )


def _abc_bytes() -> List[Int]:
    var out = List[Int]()
    out.append(ord("a"))
    out.append(ord("b"))
    out.append(ord("c"))
    return out^


def _word_stops_complement() -> List[Int]:
    """[A-Za-z0-9_] as a byte list (the word set `find_word_start` takes)."""
    var out = List[Int]()
    for b in range(256):
        if _is_word(b):
            out.append(b)
    return out^


# The nibble tables from the definition, a byte at a time: the reference for
# `class_masks`.


def shufti_encodable(stop_bytes: List[Int]) -> Bool:
    """Shufti is exact when the set's distinct high nibbles fit 8 buckets."""
    var seen = 0  # bit h: high nibble h occurs
    var count = 0
    var sp = stop_bytes.unsafe_ptr()
    for i in range(len(stop_bytes)):
        var bit = 1 << (sp[unsafe_offset=i] >> 4)
        if seen & bit == 0:
            seen |= bit
            count += 1
    return count <= 8


def build_shufti_masks(
    stop_bytes: List[Int], mut lo_tbl: List[Int], mut hi_tbl: List[Int]
):
    """Assign one bucket bit per distinct high nibble.

    b in set <=> lo_tbl[b & 0xF] & hi_tbl[b >> 4] != 0, exact because each
    hi_tbl entry carries exactly one bucket bit (see shufti_encodable).
    """
    lo_tbl = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    hi_tbl = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    var lo_p = lo_tbl.unsafe_ptr()
    var hi_p = hi_tbl.unsafe_ptr()
    var sp = stop_bytes.unsafe_ptr()
    var next_bucket = 0
    for i in range(len(stop_bytes)):
        var b = sp[unsafe_offset=i]
        var hi = b >> 4
        var bucket = hi_p[unsafe_offset=hi]
        if bucket == 0:
            bucket = 1 << next_bucket
            hi_p[unsafe_offset=hi] = bucket
            next_bucket += 1
        lo_p[unsafe_offset=b & 0x0F] = lo_p[unsafe_offset=b & 0x0F] | bucket


def build_truffle_masks(
    stop_bytes: List[Int], mut t0: List[Int], mut t1: List[Int]
):
    """16x16 membership bitmap: t0 rows cover hi 0-7, t1 rows hi 8-15."""
    t0 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    t1 = List[Int](fill=0, length=NIBBLE_TABLE_SIZE)
    var p0 = t0.unsafe_ptr()
    var p1 = t1.unsafe_ptr()
    var sp = stop_bytes.unsafe_ptr()
    for i in range(len(stop_bytes)):
        var b = sp[unsafe_offset=i]
        var lo = b & 0x0F
        var hi = b >> 4
        if hi < 8:
            p0[unsafe_offset=lo] = p0[unsafe_offset=lo] | (1 << hi)
        else:
            p1[unsafe_offset=lo] = p1[unsafe_offset=lo] | (1 << (hi - 8))


def accel_exits(exit_lanes: SIMD[DType.bool, 256]) -> List[Int]:
    """Comptime: the exit bytes (set lanes) of a state that self-loops on
    the other bytes, or empty when it never exits or never self-loops —
    nothing to skip either way."""
    # The lanes as four mask words (one `pack_bits`): a lane read per
    # byte, twice over, was ~2 ms per state in the comptime interpreter.
    var exits = List[Int]()
    var words = pack_bits[dtype=DType.uint64, width=4](exit_lanes)
    var none = (words[0] | words[1] | words[2] | words[3]) == 0
    var all = (words[0] & words[1] & words[2] & words[3]) == ~UInt64(0)
    if none or all:
        return exits^
    for j in range(4):
        var w = words[j]
        while w != 0:
            exits.append(64 * j + Int(count_trailing_zeros(w)))
            w &= w - 1
    return exits^


def _check_all_bytes[
    kind: AccelKind,
    t0: SIMD[DType.uint8, NIBBLE_TABLE_SIZE],
    t1: SIMD[DType.uint8, NIBBLE_TABLE_SIZE],
](stops: List[Int], fill: Byte) raises:
    """For every byte value and a set of positions spanning vector body and
    scalar tail, the scan must find exactly the stop-set bytes."""
    var member = List[Bool](fill=False, length=256)
    for b in stops:
        member[b] = True
    assert_false(member[Int(fill)])  # fill byte must not terminate the scan

    comptime W = simd_width_of[DType.uint8]()
    var length = 2 * W + 3
    var positions = [0, 1, W - 1, W, W + 1, 2 * W, length - 1]
    for b in range(256):
        # The scalar test reads a 256-entry table built from the same
        # masks: it must agree with the set for every byte.
        assert_equal(
            _class_contains[kind=kind, t0=t0, t1=t1](Byte(b)), member[b]
        )
        if b == Int(fill):
            continue
        for p in positions:
            var buf = List[Byte](fill=fill, length=length)
            buf[p] = Byte(b)
            var got = find_in_class[kind=kind, t0=t0, t1=t1](Span(buf), 0)
            if member[b]:
                assert_equal(got, p)
            else:
                assert_equal(got, length)


def test_shufti_kernel_all_bytes() raises:
    comptime stops = _digit_dot_stops()
    comptime m = build_class_masks(stops)
    assert_equal(m[0], AccelKind.shufti)
    _check_all_bytes[AccelKind.shufti, m[1], m[2]](
        _digit_dot_stops(), Byte(ord("x"))
    )


def test_outside_kernel_all_bytes() raises:
    comptime stops = _nonword_stops()
    comptime m = build_class_masks(stops)
    assert_equal(m[0], AccelKind.outside)
    _check_all_bytes[AccelKind.outside, m[1], m[2]](
        _nonword_stops(), Byte(ord("a"))
    )


def _odd_stops() -> List[Int]:
    """Neither these bytes nor the others leave a high nibble out."""
    var stops = List[Int]()
    for b in range(256):
        if (b & 0x0F) % 5 == 2 or b == 0x40:
            stops.append(b)
    return stops^


def test_truffle_kernel_all_bytes() raises:
    comptime stops = _odd_stops()
    comptime m = build_class_masks(stops)
    assert_equal(m[0], AccelKind.truffle)
    _check_all_bytes[AccelKind.truffle, m[1], m[2]](
        _odd_stops(), Byte(ord("a"))
    )


def test_find_in_class_start_offset() raises:
    comptime stops = _digit_dot_stops()
    comptime t0 = build_class_masks(stops)[1]
    comptime t1 = build_class_masks(stops)[2]
    comptime W = simd_width_of[DType.uint8]()
    var buf = List[Byte](fill=Byte(ord("x")), length=3 * W)
    buf[2] = Byte(ord("7"))
    buf[2 * W + 1] = Byte(ord("."))
    comptime scan = find_in_class[kind=AccelKind.shufti, t0=t0, t1=t1]
    assert_equal(scan(Span(buf), 0), 2)
    assert_equal(scan(Span(buf), 2), 2)
    assert_equal(scan(Span(buf), 3), 2 * W + 1)
    assert_equal(scan(Span(buf), 2 * W + 2), 3 * W)


def _lcg_text(n: Int, seed: Int, alphabet: String) -> List[Byte]:
    """`n` pseudorandom bytes drawn from `alphabet`."""
    var ab = alphabet.as_bytes()
    var out = List[Byte]()
    var x = UInt64(seed)
    for _ in range(n):
        x = x * 6364136223846793005 + 1442695040888963407
        out.append(ab[Int((x >> 33) % UInt64(len(ab)))])
    return out^


def test_exit2_scans_match_scalar() raises:
    """`_find_exit2` / `_rfind_exit2` against a byte loop for every length
    up to two chunks + 5 and every (start, floor): the whole-chunk loop,
    the masked overlapping tail chunk on either side of the stop bytes
    (lanes before `start`, lanes below `floor` and at or past `pos`), and
    the byte loop of inputs shorter than a chunk."""
    comptime W = simd_width_of[DType.uint8]()
    comptime E1 = UInt8(ord("x"))
    comptime E2 = UInt8(ord("\n"))
    for length in range(2 * W + 6):
        # Sparse stops, so runs both shorter and longer than a chunk occur.
        var buf = _lcg_text(length, length + 1, "a" * 60 + "x\n")
        var sp = Span(buf)
        for start in range(length + 1):
            var fwd = length
            for i in range(start, length):
                if buf[i] == E1 or buf[i] == E2:
                    fwd = i
                    break
            var got = _find_exit2[e1=E1, e2=E2](sp, start)
            if got != fwd:
                assert_equal(
                    got, fwd, String("fwd len ", length, " start ", start)
                )
        for pos in range(length + 1):
            for floor in [0, pos // 2, max(pos - 3, 0), pos]:
                var back = pos
                while back > floor and not (
                    buf[back - 1] == E1 or buf[back - 1] == E2
                ):
                    back -= 1
                var got = _rfind_exit2[e1=E1, e2=E2](sp, pos, floor)
                if got != back:
                    assert_equal(
                        got,
                        back,
                        String(
                            "rev len ", length, " pos ", pos, " floor ", floor
                        ),
                    )


def test_byte_scans_match_scalar() raises:
    """`simd_find_byte` and `simd_find_any` against a byte loop for every
    length up to two chunks + 5 and every start: less than SHORT_MIN bytes
    (byte loop), less than a native chunk (`load_short`, where the target
    uses it), and the native loops with their overlapping tail."""
    comptime W = simd_width_of[DType.uint8]()
    comptime T3 = SIMD[DType.uint8, 4](
        UInt8(ord("x")), UInt8(ord("y")), UInt8(ord("\n")), 0
    )
    for length in range(2 * W + 6):
        var buf = _lcg_text(length, 3 * length + 1, "a" * 50 + "xy\n")
        var sp = Span(buf)
        for start in range(length + 2):
            var one = -1
            var any3 = -1
            for i in range(start, length):
                var c = Int(buf[i])
                if one < 0 and c == ord("x"):
                    one = i
                if any3 < 0 and (
                    c == ord("x") or c == ord("y") or c == ord("\n")
                ):
                    any3 = i
            var g1 = simd_find_byte(sp, UInt8(ord("x")), start)
            var g3 = simd_find_any[n=3, targets=T3](sp, start)
            if g1 != one or g3 != any3:
                assert_equal(g1, one, String("byte len ", length, " @", start))
                assert_equal(g3, any3, String("any len ", length, " @", start))
    # One byte to find, in each vector of a block of four and behind them.
    var blank = List[Byte](fill=UInt8(ord("a")), length=6 * W)
    for at in range(6 * W):
        blank[at] = UInt8(ord("y"))
        assert_equal(simd_find_any[n=3, targets=T3](Span(blank), 0), at)
        assert_equal(simd_find_byte(Span(blank), UInt8(ord("y")), 0), at)
        blank[at] = UInt8(ord("a"))


def test_class_scans_match_scalar() raises:
    """`find_in_class`, `rfind_in_class` and `find_word_start` against
    byte loops, same sweep as the exit-byte scans: the tails that are one
    masked chunk overlapping the last, and `find_in_class`'s two loads for
    inputs shorter than a native chunk."""
    comptime W = simd_width_of[DType.uint8]()
    comptime stops = _digit_dot_stops()
    comptime km = build_class_masks(stops)
    comptime lm = build_class_masks(_abc_bytes())
    comptime wm = build_class_masks(_word_stops_complement())
    comptime nw = build_class_masks(_nonword_stops())
    comptime assert nw[0] == AccelKind.outside
    var is_stop = List[Bool](fill=False, length=256)
    for b in _digit_dot_stops():
        is_stop[b] = True
    for length in range(2 * W + 6):
        var buf = _lcg_text(length, 7 * length + 3, "x" * 40 + "7.")
        var sp = Span(buf)
        for start in range(length + 1):
            var fwd = length
            for i in range(start, length):
                if is_stop[Int(buf[i])]:
                    fwd = i
                    break
            var got = find_in_class[kind=km[0], t0=km[1], t1=km[2]](sp, start)
            if got != fwd:
                assert_equal(
                    got, fwd, String("fwd len ", length, " start ", start)
                )
        for pos in range(length + 1):
            for floor in [0, pos // 2, max(pos - 3, 0), pos]:
                var back = pos
                while back > floor and not is_stop[Int(buf[back - 1])]:
                    back -= 1
                var got = rfind_in_class[kind=km[0], t0=km[1], t1=km[2]](
                    sp, pos, floor
                )
                if got != back:
                    assert_equal(
                        got,
                        back,
                        String(
                            "rev len ", length, " pos ", pos, " floor ", floor
                        ),
                    )
        # Word starts of [abc] runs: words, digits and separators mixed.
        var text = _lcg_text(length, 11 * length + 5, "abcZ9_   --")
        var tp = Span(text)
        # The same text for the truffle encoding (first non-word byte).
        for start in range(length + 1):
            var fwd = length
            for i in range(start, length):
                if not _is_word(Int(text[i])):
                    fwd = i
                    break
            var got = find_in_class[kind=nw[0], t0=nw[1], t1=nw[2]](tp, start)
            if got != fwd:
                assert_equal(
                    got, fwd, String("truffle len ", length, " start ", start)
                )
        for start in range(length + 1):
            var expect = length
            for i in range(start, length):
                var c = Int(text[i])
                if c < ord("a") or c > ord("c"):
                    continue
                if i == 0 or not _is_word(Int(text[i - 1])):
                    expect = i
                    break
            var got = find_word_start[
                kind=lm[0], t0=lm[1], t1=lm[2], wkind=wm[0], w0=wm[1], w1=wm[2]
            ](tp, start)
            if got != expect:
                assert_equal(
                    got,
                    expect,
                    String("word start len ", length, " start ", start),
                )


def test_email_pattern_gets_nibble_accel() raises:
    comptime E = Regex["[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime n_nib = len(E._edfa.accel.nib_states)
        assert_true(n_nib >= 1)
    var re = E()
    var r = re.search("reach me at first.last@example.com or in person")
    assert_true(r.matched)
    assert_equal(r.start, 12)
    assert_equal(r.end, 34)


def test_nibble_accel_long_runs() raises:
    # Runs much longer than W force many accelerated iterations; the match
    # boundaries must still land exactly.
    comptime W = simd_width_of[DType.uint8]()
    comptime S = Regex["[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime n_nib = len(S._edfa.accel.nib_states)
        assert_true(n_nib >= 1)
    var re = S()
    var user = String("u") * (3 * W + 1)
    var host = String("h") * (2 * W + 5)
    var input = "@@ " + user + "@" + host + ".com !"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 3)
    assert_equal(r.end, 3 + user.byte_length() + 1 + host.byte_length() + 4)


def test_shufti_state_pattern() raises:
    # `[^a-z]*[a-z]+` self-loops exit on a-z (2 high nibbles): shufti.
    comptime E = Regex["[^a-z]*[a-z]+"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime kinds = E._edfa.accel.nib_kind
        comptime has_shufti = AccelKind.shufti in kinds
        assert_true(has_shufti)
    var re = E()
    comptime W = simd_width_of[DType.uint8]()
    var input = "X" * (2 * W + 7) + "word" + "!!"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 2 * W + 7 + 4)


def test_nibble_accel_high_bytes() raises:
    # Bytes >= 0x80 (UTF-8 continuation range) in skipped and terminating
    # regions exercise the high-nibble table half.
    comptime S = Regex["[^a-z]*[a-z]+"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime n_nib = len(S._edfa.accel.nib_states)
        assert_true(n_nib >= 1)
    var re = S()
    var buf = List[Byte]()
    comptime W = simd_width_of[DType.uint8]()
    for _ in range(2 * W + 3):
        buf.append(Byte(0xC3))
        buf.append(Byte(0xA9))  # 'é' in UTF-8
    for _ in range(5):
        buf.append(Byte(ord("k")))
    var input = String(unsafe_from_utf8=Span(buf))
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, len(buf))


def test_dotstar_suffix_still_accelerated() raises:
    # `.*x` keeps its 2-exit-byte compare path alongside nibble accel.
    # (Without the {1} the class-run lane takes the search.)
    comptime E = Regex[".*x{1}"]
    assert_false(E._use_runs)
    comptime n_exit2 = len(E._edfa.accel.states)
    assert_true(n_exit2 >= 1)
    var re = E()
    comptime W = simd_width_of[DType.uint8]()
    var input = "a" * (4 * W + 3) + "x"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 4 * W + 4)
    assert_false(re.search("no target byte here").matched)


def test_nibble_accel_findall_multiline() raises:
    # Accel must not skip past '\n' boundaries that end matches.
    comptime S = Regex["[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime n_nib = len(S._edfa.accel.nib_states)
        assert_true(n_nib >= 1)
    var re = S()
    var text = "a@b.com\nnope\nlong.user@sub.host.org\n"
    var all = re.findall(text)
    assert_equal(len(all), 2)
    assert_equal(all[0], "a@b.com")
    assert_equal(all[1], "long.user@sub.host.org")


# --- Wide table lookups (Sheng 32/64-state transition step) ----------------


def _lcg_next(x: Int) -> Int:
    return (x * 1103515245 + 12345) & 0x7FFFFFFF


def test_table_lookup_32_vs_scalar() raises:
    """32-entry lookup == table[idx] for 1000 pseudorandom (table, idx)."""
    comptime if HAS_WIDE_BYTE_SHUFFLE:
        var x = 20260822
        for _ in range(1000):
            var table = SIMD[DType.uint8, 32](0)
            for i in range(32):
                x = _lcg_next(x)
                table[i] = UInt8(x & 0xFF)
            var idx = SIMD[DType.uint8, NIBBLE_TABLE_SIZE](0)
            for i in range(NIBBLE_TABLE_SIZE):
                x = _lcg_next(x)
                idx[i] = UInt8(x % 32)
            var got = table_lookup_32(table, idx)
            for i in range(NIBBLE_TABLE_SIZE):
                assert_equal(got[i], table[Int(idx[i])])


def test_table_lookup_64_vs_scalar() raises:
    """64-entry lookup == table[idx] for 1000 pseudorandom (table, idx)."""
    comptime if HAS_WIDE_BYTE_SHUFFLE:
        var x = 987654321
        for _ in range(1000):
            var table = SIMD[DType.uint8, 64](0)
            for i in range(64):
                x = _lcg_next(x)
                table[i] = UInt8(x & 0xFF)
            var idx = SIMD[DType.uint8, NIBBLE_TABLE_SIZE](0)
            for i in range(NIBBLE_TABLE_SIZE):
                x = _lcg_next(x)
                idx[i] = UInt8(x % 64)
            var got = table_lookup_64(table, idx)
            for i in range(NIBBLE_TABLE_SIZE):
                assert_equal(got[i], table[Int(idx[i])])


def test_wide_lookup_broadcast_index() raises:
    """Sheng broadcasts one state id to all lanes: every lane must agree."""
    comptime if HAS_WIDE_BYTE_SHUFFLE:
        var table = SIMD[DType.uint8, 64](0)
        for i in range(64):
            table[i] = UInt8((i * 5 + 7) & 0x3F)
        for s in range(64):
            var got = table_lookup_64(
                table, SIMD[DType.uint8, NIBBLE_TABLE_SIZE](UInt8(s))
            )
            for i in range(NIBBLE_TABLE_SIZE):
                assert_equal(got[i], table[s])


def _assert_same_ints(a: List[Int], b: List[Int], what: String) raises:
    assert_equal(len(a), len(b), what)
    for i in range(len(a)):
        assert_equal(a[i], b[i], what)


def _add_both(
    mut by_lanes: AccelSet,
    mut by_list: AccelSet,
    state: Int,
    exit_lanes: SIMD[DType.bool, 256],
):
    by_lanes.add_lanes(state, exit_lanes)
    var exits = accel_exits(exit_lanes)
    if len(exits) == 0:
        return
    if len(exits) <= 2:
        by_list.states.append(state)
        by_list.exit1.append(exits[0])
        by_list.exit2.append(exits[1] if len(exits) == 2 else -1)
        return
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var t0 = List[Int]()
        var t1 = List[Int]()
        var rest = List[Int]()
        for b in range(256):
            if b not in exits:
                rest.append(b)
        if shufti_encodable(exits):
            build_shufti_masks(exits, t0, t1)
            by_list.nib_kind.append(AccelKind.shufti)
        elif shufti_encodable(rest):
            build_shufti_masks(rest, t0, t1)
            by_list.nib_kind.append(AccelKind.outside)
        else:
            build_truffle_masks(exits, t0, t1)
            by_list.nib_kind.append(AccelKind.truffle)
        by_list.nib_states.append(state)
        by_list.nib_t0.extend(t0^)
        by_list.nib_t1.extend(t1^)


def test_add_lanes_builds_the_tables_of_the_byte_list() raises:
    # The determinizers hand `add_lanes` a state's exit lanes; the tables
    # made from the byte list are the reference it must reproduce
    # entry for entry — same lane, same exit bytes, same kind, same
    # nibble tables. Byte sets by rule, covering every branch: nothing to
    # skip (none / all), the 1- and 2-exit compare forms, shufti sets
    # (<= 8 high nibbles, one and several rows), their complements (all but
    # a word class, or but one) and truffle sets (sparse ones over 16 rows).
    var io = SIMD[DType.int32, 256](0)
    for b in range(256):
        io[b] = Int32(b)
    var by_lanes = AccelSet()
    var by_list = AccelSet()
    _add_both(by_lanes, by_list, 0, io.lt(0))  # none
    _add_both(by_lanes, by_list, 1, io.ge(0))  # all
    _add_both(by_lanes, by_list, 2, io.eq(10))  # one exit
    _add_both(by_lanes, by_list, 3, io.eq(34) | io.eq(255))  # two exits
    # Three exits in three rows.
    _add_both(by_lanes, by_list, 4, io.eq(0) | io.eq(64) | io.eq(127))
    # [a-z]: two rows, shufti.
    _add_both(by_lanes, by_list, 5, io.ge(97) & io.le(122))
    # Digits and '.'.
    _add_both(by_lanes, by_list, 6, io.ge(48) & io.le(57) | io.eq(46))
    # 8 rows exactly: still shufti.
    _add_both(by_lanes, by_list, 7, (io & 0x1F).eq(3))
    # 16 rows: truffle.
    _add_both(by_lanes, by_list, 8, (io & 0x0F).eq(5))
    _add_both(by_lanes, by_list, 9, io.ne(10))  # everything but '\n'
    var word = (
        io.ge(48) & io.le(57)
        | io.ge(65) & io.le(90)
        | io.ge(97) & io.le(122)
        | io.eq(95)
    )
    _add_both(by_lanes, by_list, 10, ~word)  # exits of a `\w+` self-loop
    # Scattered over every row.
    _add_both(by_lanes, by_list, 11, (io * 37 & 0xFF).lt(90))
    _assert_same_ints(by_lanes.states, by_list.states, "states")
    _assert_same_ints(by_lanes.exit1, by_list.exit1, "exit1")
    _assert_same_ints(by_lanes.exit2, by_list.exit2, "exit2")
    _assert_same_ints(by_lanes.nib_states, by_list.nib_states, "nib_states")
    _assert_same_ints(by_lanes.nib_t0, by_list.nib_t0, "nib_t0")
    _assert_same_ints(by_lanes.nib_t1, by_list.nib_t1, "nib_t1")
    assert_equal(len(by_lanes.nib_kind), len(by_list.nib_kind))
    for i in range(len(by_lanes.nib_kind)):
        assert_true(by_lanes.nib_kind[i] == by_list.nib_kind[i])
    # The branches really were taken: two compare-form entries, and on a
    # shuffle target both nibble kinds.
    assert_equal(len(by_lanes.states), 2)
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(len(by_lanes.nib_states), 8)
        var n_shufti = 0
        for k in by_lanes.nib_kind:
            if k == AccelKind.shufti:
                n_shufti += 1
        assert_equal(n_shufti, 4)
        assert_true(by_lanes.nib_kind[4] == AccelKind.truffle)
        assert_true(by_lanes.nib_kind[5] == AccelKind.outside)


def test_repeated_byte_scan_matches_scalar() raises:
    # Every length up to two chunks and every start, few repeats and many.
    comptime W = simd_width_of[DType.uint8]()

    def check[count: Int](buf: List[Byte]) raises:
        var n = len(buf)
        var expect = n
        for start in range(n, -1, -1):
            var same = start + count <= n
            for k in range(1, count):
                same = same and buf[start + k] == buf[start]
            if same:
                expect = start
            var got = find_repeated_byte[count=count](Span(buf), start)
            if got != expect:
                assert_equal(got, expect, String(count, "x ", n, " @", start))

    for length in range(2 * W + 8):
        for alphabet in ["ab", "abcdefghijklmnopqrstuvwxyz0123456789"]:
            var buf = _lcg_text(length, 13 * length + 7, alphabet)
            check[2](buf)
            check[3](buf)
            check[4](buf)


def _run_sets(n: Int) -> List[SIMD[DType.uint8, 32]]:
    """Hex digits, word bytes, any byte but a newline and one byte, in
    turns of different lengths."""
    var hexa = SIMD[DType.uint8, 32](0)
    var word = SIMD[DType.uint8, 32](0)
    var dot = ~SIMD[DType.uint8, 32](0)
    dot[10 >> 3] = ~(UInt8(1) << (10 & 7))
    var dash = SIMD[DType.uint8, 32](0)
    dash[ord("-") >> 3] = UInt8(1) << UInt8(ord("-") & 7)
    for b in range(256):
        if _is_word(b):
            word[b >> 3] |= UInt8(1) << UInt8(b & 7)
            if b <= ord("9") or (b >= ord("a") and b <= ord("f")):
                hexa[b >> 3] |= UInt8(1) << UInt8(b & 7)
    var out = List[SIMD[DType.uint8, 32]]()
    for i in range(n):
        if i % 9 == 8:
            out.append(dash)
        elif i % 25 < 11:
            out.append(hexa)
        elif i % 7 < 5:
            out.append(word)
        else:
            out.append(dot)
    return out^


def _run_sets_str(n: Int) -> String:
    var sets = _run_sets(n)
    var out = filled_string(32 * n, 0)
    var p = out.unsafe_ptr_mut()
    for i in range(n):
        Pointer(to=p[unsafe_offset=32 * i]).unsafe_store(sets[i])
    return out^


def _check_lanes[count: Int]() raises:
    comptime runs = static_bytes[_run_sets_str(count + 3)]()
    var sets = _run_sets(count + 3)
    # Fits: a dash is in the word-or-dot turns only where the set is a
    # dash, `a` everywhere else.
    for pos in [0, 1, 7]:
        var buf = List[Byte](fill=Byte(ord("a")), length=pos + count)
        for i in range(count):
            if sets[3 + i][ord("a") >> 3] == 0:
                buf[pos + i] = Byte(ord("-"))
        assert_false(
            _sbt_lanes_differ[runs, 96, count](Span(buf), pos), String(count)
        )
        # And every byte at every place of it.
        for i in range(count):
            var was = buf[pos + i]
            for b in range(256):
                buf[pos + i] = Byte(b)
                var fits = (sets[3 + i][b >> 3] >> UInt8(b & 7)) & 1 != 0
                if _sbt_lanes_differ[runs, 96, count](Span(buf), pos) == fits:
                    assert_equal(b, -1, String(count, " at ", i))
            buf[pos + i] = was


def test_run_of_sets_in_vector_lanes() raises:
    # `_sbt_lanes_differ` against set membership: one vector, a narrower
    # one, two that overlap, several; three classes, with and without a
    # one-byte lane between them.
    comptime if HAS_FAST_BYTE_SHUFFLE:
        _check_lanes[16]()
        _check_lanes[17]()
        _check_lanes[36]()
        _check_lanes[64]()
        _check_lanes[101]()


def test_find_then() raises:
    """A byte with one of several right behind it, against a scalar walk:
    every start, inputs around both vector widths, half the bytes `a` so
    that most candidates fail."""
    comptime nexts = SIMD[DType.uint8, 4](98, 99, 0, 0)  # b, c
    var seed = UInt64(5)
    for n in [0, 1, 2, 16, 17, 18, 33, 63, 64, 65, 66, 131]:
        for r in range(12):
            var buf = List[UInt8]()
            for _ in range(n):
                seed = seed * 6364136223846793005 + 1442695040888963407
                var x = Int((seed >> 33) % 64)
                # A pair is rare: the scan has to get to the last bytes.
                buf.append(
                    UInt8(
                        ord("b") if x
                        == 0 else ord("c") if x
                        == 1 else ord("a") if x
                        < 34 else ord("d")
                    )
                )
            if r % 3 == 0 and n >= 2:
                buf[n - 2] = UInt8(ord("a"))
                buf[n - 1] = UInt8(ord("c"))
            var input = Span(buf)
            for start in range(n + 1):
                var want = -1
                for i in range(start, n - 1):
                    if buf[i] == UInt8(ord("a")) and (
                        buf[i + 1] == UInt8(ord("b"))
                        or buf[i + 1] == UInt8(ord("c"))
                    ):
                        want = i
                        break
                assert_equal(
                    simd_find_then[first=UInt8(ord("a")), n=2, nexts=nexts](
                        input, start
                    ),
                    want,
                )


def test_backtracker_run_scans() raises:
    """The two scans of the backtracker's long loops, against a scalar
    walk: every start and bound, inputs shorter and longer than a vector,
    with no stop byte in range and with stops on both sides of it (the
    last vector overlaps bytes that do not count)."""
    comptime m = build_class_masks(_digit_dot_stops())
    comptime WIDTH = simd_width_of[DType.uint8]()
    for n in [7, 31, 63, 64, 65, 97, 140]:
        for gap in [1000, 41, 9, 1]:
            var buf = List[UInt8](length=n, fill=UInt8(ord("a")))
            for i in range(n):
                if i % gap == gap - 1:
                    buf[i] = UInt8(ord("."))
            var input = Span(buf)
            for lo in range(0, n + 1, 3):
                for hi in range(lo, n + 1):
                    var first = lo
                    while first < hi and buf[first] == UInt8(ord("a")):
                        first += 1
                    assert_equal(
                        _sbt_eat_run[kind=m[0], t0=m[1], t1=m[2]](
                            input, lo, hi
                        ),
                        first,
                    )
                    if hi == n:
                        continue
                    var last = hi
                    while last >= lo and buf[last] == UInt8(ord("a")):
                        last -= 1
                    assert_equal(
                        _sbt_exit_before[kind=m[0], t0=m[1], t1=m[2]](
                            input, hi, lo
                        ),
                        last,
                    )
                    # With an `a` behind it, which of `hi` and in an input
                    # shorter than a vector need not be asked.
                    var two = _sbt_exit_before[
                        kind=m[0], t0=m[1], t1=m[2], then=bits_of([ord("a")])
                    ](input, hi, lo)
                    if two == last and (last == hi or n < WIDTH):
                        continue
                    while last >= lo and not (
                        buf[last] != UInt8(ord("a"))
                        and last + 1 < n
                        and buf[last + 1] == UInt8(ord("a"))
                    ):
                        last -= 1
                    assert_equal(two, last)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
