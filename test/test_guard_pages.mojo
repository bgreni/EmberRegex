"""The SIMD scans stay inside the input.

A load that starts before the first byte, or ends behind the last, is
masked off as a rule and changes no answer, so neither an answer check nor
`-D ASSERT=all` sees it: only a page that cannot be read does.
`GuardPages` holds a text with such a page right behind it, or right in
front of it. A test here reads one byte too many: the process dies."""

from emberregex import Regex
from emberregex.backtrack import _sbt_lazy_next
from emberregex.bit_starts import bits_find, build_bit_plan
from emberregex.class_runs import ByteSet, _skip_short
from emberregex.fingerprint import build_fingerprint, fingerprint_find
from emberregex.gap import GapAt, build_gap_plan, gap_seek
from emberregex.lazy_lf import LazyLF, LLF_ID_MASK, LLF_ROW_BYTES
from emberregex.nfa import _build_static_nfa, split_cycle_flags
from emberregex.simd_kernels import bits_between, class_masks
from emberregex.simd_scan import (
    _learned_scan,
    simd_find_byte,
    simd_find_literal_lone,
    simd_find_literal_rare,
)
from emberregex.static_bytes import list_arr
from emberregex.static_dfa import _find_behind_run
from emberregex.template import Sheet
from std.ffi import external_call
from std.memory import bitcast
from std.sys.info import CompilationTarget, simd_width_of
from std.testing import assert_equal, assert_true, TestSuite

# A multiple of every page size in use (4 KB, 16 KB on Apple silicon).
comptime GUARD_PAGE = 16384


struct GuardPages(Movable):
    """GUARD_PAGE bytes to write to, an unreadable page on either side."""

    comptime Bytes = Pointer[UInt8, MutUntrackedOrigin]
    var room: Self.Bytes

    def __init__(out self) raises:
        # MAP_PRIVATE | MAP_ANONYMOUS, PROT_READ | PROT_WRITE.
        var flags = Int32(0x1002 if CompilationTarget.is_macos() else 0x22)
        var p = external_call["mmap", Self.Bytes](
            Int(0), Int(3 * GUARD_PAGE), Int32(3), flags, Int32(-1), Int(0)
        )
        assert_equal(Int(p) & (GUARD_PAGE // 4 - 1), 0, "mmap")
        self.room = p.unsafe_offset(GUARD_PAGE)
        for at in [0, 2 * GUARD_PAGE]:
            assert_equal(
                external_call["mprotect", Int32](
                    p.unsafe_offset(at), Int(GUARD_PAGE), Int32(0)
                ),
                0,
            )

    def __deinit__(deinit self):
        _ = external_call["munmap", Int32](
            self.room.unsafe_offset(-GUARD_PAGE), Int(3 * GUARD_PAGE)
        )

    def hold(
        self, text: List[Byte], front: Bool
    ) -> Span[UInt8, MutUntrackedOrigin]:
        """`text` right behind the page in front, or right ahead of the one
        behind."""
        var n = len(text)
        var at = 0 if front else GUARD_PAGE - n
        for i in range(n):
            self.room[unsafe_offset=at + i] = text[i]
        return Span[UInt8, MutUntrackedOrigin](
            unsafe_ptr=self.room.unsafe_offset(at), length=n
        )


struct Texts(Movable):
    """Random texts from a few pieces."""

    var seed: UInt64

    def __init__(out self, seed: Int):
        self.seed = UInt64(seed)

    def draw(mut self, below: Int) -> Int:
        self.seed = self.seed * 6364136223846793005 + 1442695040888963407
        return Int(self.seed >> 33) % below

    def make(mut self, pieces: List[String], n: Int) -> List[Byte]:
        var out = List[Byte](capacity=n + 16)
        while len(out) < n:
            for b in pieces[self.draw(len(pieces))].as_bytes():
                out.append(b)
        out.resize(n, 0)
        return out^


def scan_lengths() -> List[Int]:
    """Every length to 130 (two chunks of the widest vector) and some at
    which the unrolled loops and their aligned entries run."""
    var out = [n for n in range(131)]
    for n in [
        255,
        256,
        257,
        263,
        519,
        520,
        1023,
        1024,
        1025,
        1031,
        1032,
        1097,
        1290,
        2100,
    ]:
        out.append(n)
    return out^


def test_literal_scans() raises:
    """One byte, and a literal of eight, by the scan that probes two fixed
    offsets and by the one that learns them."""
    comptime LIT = list_arr[UInt8, 8](
        [0x63, 0x6F, 0x64, 0x65, 0x20, 0x31, 0x38, 0x21], 0
    )
    comptime CL = list_arr[Bool, 8](
        [True, True, True, True, False, False, False, False], False
    )
    var lit = materialize[LIT]()
    var folds = Array[UInt8, 8](fill=0)
    for i in range(4):
        folds[i] = 0x20
    var pages = GuardPages()
    var texts = Texts(11)
    for n in scan_lengths():
        for k in range(6):
            # Matches in some, near misses only in the others.
            var pieces: List[String] = ["code 17!", "cOdE 18?", "e", "c", "!"]
            if k % 3 == 2:
                pieces.append("CODe 18!")
            var text = texts.make(pieces, n)
            for front in [False, True]:
                var s = pages.hold(text, front)
                var start = texts.draw(min(n, 70) + 1)
                var want = -1
                for i in range(start, n - 7):
                    var same = True
                    for j in range(8):
                        same = same and (s[i + j] | folds[j]) == lit[j]
                    if same:
                        want = i
                        break
                assert_equal(
                    simd_find_literal_rare[lit=LIT, cl=CL, off_a=0, off_b=1](
                        s, start
                    ),
                    want,
                )
                # (Its gate: a letter of either case, the blank, the last.)
                comptime for gate in [0, 4, 7]:
                    assert_equal(
                        simd_find_literal_lone[
                            lit=LIT, cl=CL, off_a=gate, off_b=5
                        ](s, start),
                        want,
                    )
                assert_equal(
                    _learned_scan(
                        s, start, lit.unsafe_ptr(), folds.unsafe_ptr(), 8, 0
                    ),
                    want,
                )
                want = -1
                for i in range(start, n):
                    if s[i] == 0x3F:
                        want = i
                        break
                assert_equal(simd_find_byte(s, 0x3F, start), want)


def test_pairs_of_bytes() raises:
    """The pivot byte behind a class, and two class bytes in a row."""
    comptime STOPS = class_masks(~bits_between(0x61, 0x63))
    comptime CLASS = ByteSet(bits_between(0x61, 0x63), 255)
    var pages = GuardPages()
    var texts = Texts(15)
    for n in scan_lengths():
        for k in range(6):
            var pieces: List[String] = [".", ". ", "=x.", "a", "- "]
            if k % 3 == 2:
                pieces.append("bc.")
            var text = texts.make(pieces, n)
            for front in [False, True]:
                var s = pages.hold(text, front)
                var start = 1 + texts.draw(min(n, 70) + 1)
                var want = -1
                for i in range(start, n):
                    if s[i] == 0x2E and 0x61 <= s[i - 1] <= 0x63:
                        want = i
                        break
                assert_equal(
                    _find_behind_run[
                        pivot=0x2E, kind=STOPS[0], t0=STOPS[1], t1=STOPS[2]
                    ](s, start),
                    want,
                )
                # Blocks of 64 while there are 257 bytes.
                var at = start
                while at + 257 <= n:
                    var some = False
                    for i in range(at, at + 64):
                        some = some or (
                            0x61 <= s[i] <= 0x63 and 0x61 <= s[i + 1] <= 0x63
                        )
                    if some:
                        break
                    at += 64
                var got = _skip_short[CLASS](s, start)
                # (It looks at four at a time.)
                assert_true(got == at or (got < at and n - got < 257))


def _start_scans[
    pattern: String, word_start: Bool, gap: Bool
](pieces: List[String]) raises:
    """The pattern's start scan against guard pages, and in the middle of a
    buffer whose other bytes could be part of a match."""
    comptime nfa = _build_static_nfa(pattern)
    comptime fp = build_fingerprint(nfa, word_start, not gap)
    comptime plan = build_gap_plan(nfa, split_cycle_flags(nfa), gap)
    # (Neither exists without a byte shuffle.)
    comptime if plan.valid if gap else fp.valid:
        var pages = GuardPages()
        var texts = Texts(12)
        var hits = 0
        for n in scan_lengths():
            for _ in range(4):
                var text = texts.make(pieces, n)
                var around = List[Byte](length=n + 512, fill=0x41)
                for i in range(n):
                    around[256 + i] = text[i]
                for front in [False, True]:
                    var s = pages.hold(text, front)
                    var start = texts.draw(min(n, 70) + 1)
                    var got: Int
                    var want: Int
                    comptime if gap:
                        var a = GapAt()
                        var b = GapAt()
                        got = gap_seek[plan=plan](s, start, a)
                        want = gap_seek[plan=plan](
                            Span(around)[256 : 256 + n], start, b
                        )
                    else:
                        got = fingerprint_find[fp=fp](s, start)
                        want = fingerprint_find[fp=fp](
                            Span(around)[256 : 256 + n], start
                        )
                    assert_equal(got, want, pattern)
                    hits += Int(got >= 0)
        assert_true(hits > 50, pattern)


def test_sheet() raises:
    """What a replace() writes its pieces to: they are read in whole loads, up
    to the last byte of the text and none behind it, and come out one behind
    the other whether the hint was long enough or not."""
    var pages = GuardPages()
    var texts = Texts(13)
    for n in scan_lengths():
        for hint in [0, 20, 90, 400]:
            for front in [False, True]:
                var s = pages.hold(texts.make(["ab", "c, ", "d"], n), front)
                var out = Sheet(hint)
                var want = List[Byte]()
                for k in range(4):
                    var at = texts.draw(n + 1)
                    var end = at + texts.draw(n - at + 1)
                    out.put(s, at, end)
                    want.extend(s[at:end])
                    if k % 2 == 0:
                        end = at + min(end - at, 9)
                        out.put(StringSpan(unsafe_from_utf8=s[at:end]))
                        want.extend(s[at:end])
                assert_true(out.take().as_bytes() == Span(want))


def test_start_scans() raises:
    """Those of fingerprint.mojo and gap.mojo. A scan for the start of a word
    reads the byte in front of each start too: with a text of one chunk and
    the offsets of its sets, that was the byte in front of the text."""
    _start_scans["\\b\\d{3}-\\d{2}-\\d{4}\\b", True, False](
        ["123-45-6789", " ", "12-", "7", "x"]
    )
    _start_scans["\\b[A-Z][a-z]\\d", True, False]([" Ab1", "Cd", "e5", "F"])
    _start_scans["[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]", False, False](
        ["K1A 0C9", "M5V3L9", "K1A ", "0C", "x"]
    )
    _start_scans["[a-c]+xyz", False, True](["ab", "xyz", "xy", "z ", "."])
    _start_scans["[a-d ]{2,9}Q[0-9]", False, True](["ab ", "Q", "7", "d-"])
    _start_masks["\\b\\d{1,3}(?:\\.\\d{1,3}){3}\\b"](
        ["1.2", ".", "25", " ", "x"]
    )
    # Class runs in UTF-8 mode: characters cut off at the end of the text.
    _whole["(?u)[а-я中-龥]{2,}"](["при", "вет", " ", "中文", "é", "x"])
    _whole["(?u)\\p{Lu}[a-zа-я]+"](["Я", "да", "Ab", "Ꙛ", " ", "x"])
    _whole["-[a-z]+"](["-", "ab", "- ", "x-y"])
    _whole["(?u)[。😀]"](["。", "😀", "é", "xyz", "x" * 700])
    _whole["(?<=[a-z])(?=[A-Z])"](["ab", "C", " "])
    # Lists of strings, by masks and by grams.
    _whole["(?i)jan|feb|mar|apr|may|jun|jul|august|sep(?:tember)?|oct"](
        ["Jan", "au", "gust", " ", "sept", "ember", "ju"]
    )
    _whole[
        "characteristic|internationally|representation|straightforward"
        "|responsibility|understanding|administrative|identification|gumption"
    ](["characteris", "tic", "gumption", "understand", "ing", " "])
    # From line to line by what the lookaheads ask for.
    _whole["(?m)^(?=.*[A-Z])(?=.*\\d).{2,}"](["ab", "C", "7", "\n", "  "])


def _start_masks[pattern: String](pieces: List[String]) raises:
    comptime P = build_bit_plan(_build_static_nfa(pattern))
    var pages = GuardPages()
    var texts = Texts(15)
    for n in range(64, 200):
        var text = texts.make(pieces, n)
        for from_ in [0, 1, n // 2]:
            var want = bits_find[P](Span(text), from_)
            for front in [False, True]:
                assert_equal(bits_find[P](pages.hold(text, front), from_), want)


def _whole[pattern: String](pieces: List[String]) raises:
    """search(), count() and is_match() against guard pages, and in the
    middle of a buffer."""
    var re = Regex[pattern]()
    var pages = GuardPages()
    var texts = Texts(14)
    var hits = 0
    for n in scan_lengths():
        for _ in range(3):
            var text = texts.make(pieces, n)
            var around = List[Byte](length=n + 512, fill=0x41)
            for i in range(n):
                around[256 + i] = text[i]
            var alone = Span(around)[256 : 256 + n]
            var want = re.search(alone)
            for front in [False, True]:
                var s = pages.hold(text, front)
                var got = re.search(s)
                assert_equal(got.start, want.start, pattern)
                assert_equal(got.end, want.end, pattern)
                assert_equal(re.is_match(s), want.matched)
                assert_equal(re.count(s), re.count(alone))
            hits += Int(want.matched)
    assert_true(hits > 50, pattern)


def _match_whole[pattern: String](piece: String, odd: String) raises:
    var re = Regex[pattern]()
    assert_true("class run" in re.explain())
    var pages = GuardPages()
    var texts = Texts(29)
    for n in scan_lengths():
        for k in range(3):
            var text = texts.make([piece], n - n % piece.byte_length())
            if k > 0 and len(text) > 0:
                text[texts.draw(len(text))] = odd.as_bytes()[0]
            for front in [False, True]:
                assert_equal(
                    re.match(pages.hold(text, front)).matched,
                    k == 0 or len(text) == 0,
                )


def test_match_of_a_run() raises:
    """`match()` of one repeated class."""
    _match_whole["[a-z]*"]("k", ",")
    _match_whole["(?u)[а-яё]*"]("я", "z")


def test_lazy_loop_scan() raises:
    """The way of a lazy loop to its next exit, up to a limit that may be
    the end of the text or lie in front of it."""
    comptime EXIT = bitcast[DType.uint8, 32](bits_between(0x30, 0x39))
    comptime STOP = EXIT | bitcast[DType.uint8, 32](bits_between(0x23, 0x23))
    var pages = GuardPages()
    var texts = Texts(23)
    for n in scan_lengths():
        for k in range(4):
            var pieces: List[String] = ["some ", "text", ",", "a" * 40]
            if k % 2 == 1:
                pieces.append("7")
                pieces.append("#")
            var text = texts.make(pieces, n)
            for front in [False, True]:
                var s = pages.hold(text, front)
                var cur = texts.draw(min(n, 90) + 1)
                var limit = n - (texts.draw(n - cur + 1) if k > 1 else 0)
                var want = cur
                while want < limit and not 0x30 <= Int(s[want]) <= 0x39:
                    if s[want] == 0x23:
                        want = -1
                        break
                    want += 1
                assert_equal(_sbt_lazy_next[EXIT, STOP](s, cur, limit), want)


def test_from_the_end() raises:
    """The verbs of end_anchor.mojo's patterns (both are test_fingerprint's),
    over the scan for line ends and the walks back from them."""
    _whole["(?m)[a-d][ \t]+$"]([" ", "ab", "\n", " \n", "c d"])
    _whole["([a-z]+) *$"](["ab", " ", "7", "c "])


def test_rests() raises:
    """`Rests.skip` stops at the first byte that leaves the state of the lazy
    table: not behind it, and in front of it only where less than a vector is
    left, or where a transition was not computed when the state was learned."""
    var nfa = _build_static_nfa(String("foo(?:\\s*.+){0,9}bar"))
    var lf = LazyLF()
    lf.ensure_init(nfa)
    var row = lf.ncls * LLF_ROW_BYTES
    var at = lf.f_start(nfa, 0)
    for b in "foo is".as_bytes():
        at = (lf.f_step(nfa, at, Int(b), 0) & LLF_ID_MASK) // row
    var pages = GuardPages()
    var texts = Texts(13)
    comptime W = simd_width_of[DType.uint8]()
    var early = 0
    var found = 0
    for n in scan_lengths():
        for _ in range(4):
            var text = texts.make(["words and ", "é, 7% ", "xyz\t", "o"], n)
            if n > 0 and texts.draw(4) > 0:
                text[texts.draw(n)] = Byte(ord("b" if n % 2 else "\n"))
            for front in [False, True]:
                var s = pages.hold(text, front)
                var start = texts.draw(min(n, 70) + 1)
                var got = lf.rests.skip(
                    lf.fwd, lf.cls, lf.ncls, s, start, at * row
                )
                var want = start
                while (
                    want < n
                    and lf.f_step(nfa, at, Int(s[want]), want) == at * row
                ):
                    want += 1
                assert_true(start <= got <= want)
                if got < want and got + W <= n:
                    early += 1
                found += Int(want < n)
    # (Each byte class is missing at most once.)
    assert_true(early <= lf.ncls, String(early))
    assert_true(found > 300, String(found))


def test_first_windows() raises:
    """The windows that a search looks for its first match in."""
    _whole["(\\w+)@(\\w+)\\.com"](["ab", "@", ".com", " ", "x@y.com"])
    _whole["(?m)^(\\w+): (\\d+)$"](["ab", ": ", "17", "\n", "k: 1\n"])


def test_token_windows() raises:
    """The token lane reads its windows at the matches' ends."""
    _whole["(?m)(?:^|,)([a-c]+)(?==)"](["ab", ",", "=", "c=", "\n", ",b="])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
