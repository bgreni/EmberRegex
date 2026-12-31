"""Tests for the class-run lane (class_runs.mojo): the patterns that are one
repeated class, whose matches are read out of a 64-bit mask per 64 bytes."""

from emberregex import Regex
from emberregex.class_runs import (
    ClassRuns,
    RunCursor,
    _long_runs,
    count_runs,
    run_next,
    whole_run,
)
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.nfa import RunEdge, _build_static_nfa
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from emberregex.static_bytes import static_bytes
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _text(mut x: Int, pieces: List[String], n: Int, dense: Int) -> List[UInt8]:
    """`n` bytes: pieces, some of them many times over, the last one cut off,
    and in every third text a byte changed to any other."""

    def draw(k: Int) {mut x} -> Int:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        return (x >> 12) % k

    var out = List[UInt8]()
    while len(out) < n:
        var p = draw(len(pieces))
        for _ in range(1 if draw(3) else 1 + draw(dense)):
            for b in pieces[p].as_bytes():
                out.append(b)
    out.resize(n, 0)
    if n > 0 and draw(3) == 0:
        out[draw(n)] = UInt8(draw(256))
    return out^


def _against_pike[p: String](pieces: List[String]) raises:
    """The kernels alone, without a `Regex`, against the Pike VM: every length
    around the block size, and starts inside the text and its characters."""
    comptime runs = ClassRuns(_build_static_nfa(p))
    comptime assert runs.plan.valid == HAS_FAST_BYTE_SHUFFLE
    comptime if runs.plan.valid:
        comptime PLAN = runs.plan
        comptime FRONT = runs.front if PLAN.front_at >= 0 else PLAN
        comptime RUN = _build_static_nfa(p).run
        comptime WHOLE = RUN.whole and PLAN.left == RunEdge.free
        comptime MOST = RUN.most
        comptime LEAST = PLAN.lo + PLAN.tail_n
        var tables = static_bytes[runs.tables]().ptr()
        var nfa = _build_static_nfa(p)
        var bufs = _VMBuffers(len(nfa.states), 0)
        # Only the groups' slots are missing here.
        var vm = PikeVM[0](nfa^)
        var x = 77
        for n in range(420):
            var text = _text(x, pieces, n if n < 140 else n * 5 - 560, 90)
            var bytes = Span(text)
            var start = 0 if n % 2 == 0 else (x >> 7) % (len(text) + 1)
            var cur = RunCursor()
            cur.start[PLAN, FRONT](bytes, tables, start)
            var at = start
            var found = 0
            while at <= len(text):
                var want = vm._execute_with_bufs(
                    bytes, at, bufs, unanchored=True
                )
                # Asked anew at each place, only whether there is one.
                var ask = RunCursor()
                ask.start[PLAN, FRONT](bytes, tables, at)
                var any = (
                    run_next[PLAN, True, FRONT](bytes, tables, at, ask)[0] >= 0
                )
                assert_equal(any, want.matched, p)
                var got = run_next[PLAN, front=FRONT](bytes, tables, at, cur)
                if got[0] != want.start or got[1] != want.end:
                    raise Error(
                        t"{p} n={n} from {start}: {got[0]}, {got[1]} for"
                        t" {want.start}, {want.end}"
                    )
                if not want.matched:
                    break
                comptime if WHOLE:
                    # What a search found, and that with a byte more.
                    for end in range(want.end, min(want.end + 2, n + 1)):
                        var size = end - want.start
                        comptime if not PLAN.wide:
                            if size < LEAST or MOST >= 0 and size > MOST:
                                continue
                        var full = vm._execute_with_bufs(
                            bytes[:end], want.start, bufs, full=True
                        )
                        if (
                            whole_run[PLAN, MOST](
                                bytes[:end], tables, want.start
                            )
                            != full.matched
                        ):
                            raise Error(t"{p}: match({want.start}, {end})")
                found += 1
                at = want.end + Int(want.end == want.start)
            assert_equal(
                count_runs[PLAN, FRONT](bytes, tables, start), found, p
            )
        # A window that ends before it starts.
        var cur = RunCursor()
        var none = Span(List[UInt8]())
        cur.start[PLAN, FRONT](none, tables, 1)
        assert_equal(run_next[PLAN, front=FRONT](none, tables, 1, cur)[0], -1)
        assert_equal(count_runs[PLAN, FRONT](none, tables, 1), 0)


def test_byte_kernels_agree_with_pike() raises:
    var pieces: List[String] = ["a", "Z", "_", "9", " ", "\t", "\n", ",", "ab-"]
    _against_pike["\\w+"](pieces)
    _against_pike["[^,\\n]{2,}"](pieces)
    _against_pike["\\d"](pieces)
    _against_pike["\\w{2,5}"](pieces)
    _against_pike["\\b\\w+\\b"](pieces)
    _against_pike["\\b\\w{2,5}\\b"](pieces)
    _against_pike["\\b\\d+\\b"](pieces)
    _against_pike["\\b\\d+"](pieces)
    _against_pike["[a-z]{2,4}\\b"](pieces)
    _against_pike["(?m)[ \\t]+$"](pieces)
    _against_pike["(?m)^[ \\t]+"](pieces)
    _against_pike["(?m)^[^\\n]{3}$"](pieces)
    _against_pike["(?s).+"](pieces)
    # Lines of many blocks, which a search passes without a look at the class.
    var lines: List[String] = ["a", "a ", " ", "\n", "\nab"]
    _against_pike["(?m)^\\w+"](lines)
    _against_pike["(?m)^\\w"](lines)
    _against_pike["(?m)^.{2,70}"](lines)
    # Blocks without a run that is long enough, and runs over their edges.
    _against_pike["-{3,}"](
        ["some words, and more of them", "-", "--", "---", " -", "-------- "]
    )


def test_a_byte_and_a_run_agree_with_pike() raises:
    var pieces: List[String] = ["#", "#ab", "#Köln", "a", "é", " ", "日", "x y"]
    _against_pike["#\\w+"](pieces)
    _against_pike["#\\w{2,5}\\b"](["#", "x9_", "#ab_cd", " ", "é", "x" * 70])
    _against_pike["(?u)[#%][a-zé]{2,5}"](["#", "%", "xé", "#ab", " ", "é9"])
    _against_pike["\\bv\\d{1,3}\\b"](["v", "v1", " ", "23", "x", "vv7 "])
    _against_pike["@[a-z0-9]{3,}"](["@", "@ab", "@abc", "ab", "@@xyz", ", "])
    comptime U = "(*UTF8)(*UCP)#\\w+"
    _against_pike[U](pieces)
    _against_pike["(?u)-[а-я]{2,3}"](["-", "-да", "-нетто", "д", "-я", " "])
    # At the beginning of a line only, by the newline or by the byte; and by the
    # class, which is the rarer one.
    _against_pike["(?m)^ [a-z]{2,}"]([" ", " ab", "x", "\n", "\n ab", "word "])
    _against_pike["(?m)^#[a-z ]+"](["#", " # ", "x", "\n", "\n# a", "\n#"])
    _against_pike["\\ba[0-9]+"](["a", "a1", " a22", "word ", "7", "-a3"])


def test_a_character_and_a_run_agree_with_pike() raises:
    """The first character is above U+007F, or may be."""
    var ru: List[String] = ["Я", "Ян", "да", "Ё", "жё", " ", "Ab", "№", "x"]
    _against_pike["(?u)[А-ЯЁ][а-яё]+"](ru)
    _against_pike["(?u)\\p{Lu}\\p{Ll}{2,4}"](ru)
    _against_pike["(?u)\\p{Lu}[a-zé]+"](
        ["É", "Éa", "é", "Z", "Zé", "ẞ", "𝐀b", " "]
    )
    _against_pike["(?u)[«😀][^»😀«]{3,}"](["«", "a", "«да", "»", "😀", "日本", " "])
    comptime U = "(*UTF8)(*UCP)\\b\\p{Lu}\\p{Ll}+\\b"
    _against_pike[U](ru)
    _against_pike["(?um)^[№-][а-яё]{2,}$"](["№", "-", "да", "№нет", "\n", "x"])
    # Long stretches without the first class, and its lead byte among them.
    _against_pike["(?u)\\p{Lu}[a-z]+"](["日本", "Б", "Ott", "Ꙛa", "x", "中"])


def test_no_jump_over_half_a_character() raises:
    """Blocks without a match are passed four at a time, but not while the
    last of them ends in a character that a match can begin with: what is known
    of its other half would be taken for the first bytes behind the jump."""
    comptime P = "(?u)\\p{Lu}\\p{Ll}+"
    comptime runs = ClassRuns(_build_static_nfa(P))
    comptime if runs.plan.valid:
        comptime PLAN = runs.plan
        comptime FRONT = runs.front
        var tables = static_bytes[runs.tables]().ptr()
        for ahead in range(312, 328):
            for behind in range(250, 330):
                var text = "-" * ahead + "Ꙛ" + "-" * behind + "Ott" + "-" * 300
                var at = ahead + 3 + behind
                var bytes = text.as_bytes()
                var cur = RunCursor()
                cur.start[PLAN, FRONT](bytes, tables, 0)
                var m = run_next[PLAN, front=FRONT](bytes, tables, 0, cur)
                assert_equal(m[0], at)
                assert_equal(m[1], at + 3)
                assert_equal(
                    run_next[PLAN, front=FRONT](bytes, tables, at + 3, cur)[0],
                    -1,
                )


def test_places_between_two_bytes_agree_with_pike() raises:
    var pieces: List[String] = ["a", "Z", "aZ", "9", ",", "é", " ", "\n"]
    _against_pike["(?<=[a-z0-9])(?=[A-Z])"](pieces)
    _against_pike["(?<![a-z])(?=[A-Z])"](pieces)
    _against_pike["(?iu)(?<![\\d,])(?=a)"](pieces)
    _against_pike["(?=[^a-z])"](pieces)


def _check_long_runs[L: Int]() raises:
    var x = UInt64(99)
    for k in range(4000):
        x = x * 6364136223846793005 + 1442695040888963407
        var bits = x ^ (x >> 23)
        # Longer runs, and shorter ones.
        bits = [bits, bits | (bits >> 5) | (bits << 3), bits & (bits >> 9)][
            k % 3
        ]
        var before = UInt64(k // 3 % 2)
        var want = UInt64(0)
        var i = 0
        while i < 64:
            var j = i
            while j < 64 and (bits >> UInt64(j)) & 1 != 0:
                j += 1
            if j - i >= L or (j == 64 and j > i) or (i == 0 and before != 0):
                for b in range(i, j):
                    want |= UInt64(1) << UInt64(b)
            i = j + 1
        assert_equal(_long_runs[L](bits, before), want)


def test_runs_too_short_leave_the_mask() raises:
    comptime for L in [2, 3, 4, 7, 16]:
        _check_long_runs[L]()


def _reads[p: String](text: String) raises -> Int:
    """The start of the last block that `is_match` looks at."""
    comptime runs = ClassRuns(_build_static_nfa(p))
    comptime PLAN = runs.plan
    var tables = static_bytes[runs.tables]().ptr()
    var cur = RunCursor()
    cur.start[PLAN](text.as_bytes(), tables, 1)
    var m = run_next[PLAN, True](text.as_bytes(), tables, 1, cur)
    assert_equal(m[0], 1, p)
    return cur.base


def test_a_settled_match_does_not_read_the_run() raises:
    """A verdict, and a match that an upper bound cuts off, cost the same at
    the start of a long run as at that of a short one."""
    comptime if HAS_FAST_BYTE_SHUFFLE:
        var run = String("a") * 9000
        assert_equal(_reads["\\w+"](run), 1)
        assert_equal(_reads["(?m).{100,}"](run), 65)
        assert_equal(_reads["(?u)[^,]{2,5}"](run), 1)
        # So does the match itself, asked for from place to place.
        comptime PLAN = ClassRuns(_build_static_nfa("\\w{2,80}")).plan
        var cur = RunCursor()
        var none = static_bytes[""]().ptr()
        cur.start[PLAN](run.as_bytes(), none, 0)
        assert_equal(run_next[PLAN](run.as_bytes(), none, 0, cur)[1], 80)
        assert_equal(cur.base, 64)
        # And the next one reads no further than twice as far.
        assert_equal(run_next[PLAN](run.as_bytes(), none, 80, cur)[1], 160)
        assert_true(cur.base <= 192)


def test_a_class_and_a_literal() raises:
    """`C{lo,}` and a literal of bytes in C, against the Pike VM."""
    var pieces: List[String] = ["a", "n", "ng", "ing", "INg", " ", "\n", "é"]
    _against_pike["\\w+ing"](pieces)
    _against_pike["\\b\\w+n\\b"](pieces)
    _against_pike["\\b[a-z]{3,}ng\\b"](pieces)
    _against_pike["(?i)[a-z]*ing"](pieces)
    _against_pike["(?m)^[^\\n]{70,}n$"](pieces)
    _against_pike[".+n"](pieces)
    _against_pike["(*UCP)(?u)\\b[a-z]+n\\b"](pieces)


def test_a_class_between_two_bytes() raises:
    var pieces: List[String] = ["<", ">", "a", "bc", "\n", '"', "]", "é"]
    _against_pike["<.*?>"](pieces)
    _against_pike["<[^>]+>"](pieces)
    _against_pike['"[^"\\n]*"'](pieces)
    _against_pike['"[^"\\n]{2,}"'](pieces)
    _against_pike['(?i)[<"][^>"<b]*[>B]'](pieces)
    _against_pike["(?s)a.*?\\]"](pieces)
    # Mostly starts that do not close.
    _against_pike["<[a-c]*>"](["<a", "<", "\n", "<b>", ">"])
    # Starts that do not close and have too little behind them as well: after
    # a few, one look for a closing byte answers for the rest.
    comptime if HAS_FAST_BYTE_SHUFFLE:
        comptime PLAN = ClassRuns(_build_static_nfa("\\((\\w+)\\)")).plan
        var open = String("(") * 4096
        var none = static_bytes[""]().ptr()
        var cur = RunCursor()
        cur.start[PLAN](open.as_bytes(), none, 0)
        assert_equal(run_next[PLAN](open.as_bytes(), none, 0, cur)[0], -1)
        assert_equal(cur.until, -1)


def test_escapes_between_two_bytes() raises:
    var pieces: List[String] = ['"', "\\", "\\", "a", "bcd", "\n", ">", "<"]
    _against_pike['"(?:[^"\\\\]|\\\\.)*"'](pieces)
    _against_pike["<(?:\\\\[<>\\\\]|[^>\\\\]+)+>"](pieces)
    _against_pike["(?s)<[^>\\\\\n]*(?:\\\\.[^>\\\\\n]*)*>"](pieces)


def test_utf8_kernels_agree_with_pike() raises:
    # Two, three and four bytes; leads whose characters are all in the class,
    # none, and some; an unassigned one; neighbours of the surrogates.
    var pieces: List[String] = [
        "a",
        "Z",
        " ",
        "\n",
        "9",
        "é",
        "×",
        "мир",
        "Ж",
        "中文",
        "。",
        "々",
        "ๆ",
        "ᾳ",
        "Ⴧ",
        "😀",
        "🙏",
        "€₴",
        "𠀀",
        "𝒳",
        "\uD7FF",
        "\uFFFF",
        "\u0301",
    ]
    _against_pike["(?u)\\p{L}+"](pieces)
    _against_pike["(?u)\\p{Lu}"](pieces)
    _against_pike["(?u)[^a ]{2,4}"](pieces)
    # Few characters, by their bytes; and many of few second bytes.
    _against_pike["(?u)[a-zа-яё€😀]{2,}"](pieces)
    _against_pike["(?u)[。🙏€]"](pieces)
    _against_pike["(?u)\\p{Greek}+"](pieces)
    _against_pike["(*UTF8)(*UCP)\\b\\w{3,6}\\b"](pieces)
    _against_pike["(*UTF8)(*UCP)\\b\\p{L}+"](pieces)


def test_shapes() raises:
    """What is one repeated class, and what only looks like it."""

    def shape(p: String) raises -> String:
        var nfa = _build_static_nfa(p)
        var runs = ClassRuns(nfa)
        ref plan = runs.plan
        if not (plan.valid and (nfa.run.valid or nfa.box.valid)):
            return "no"
        if plan.boxed:
            return String(t"box {plan.lo} {plan.close.n} {plan.inner}") + (
                String(" ", plan.esc) if plan.esc >= 0 else ""
            )
        return String(
            t"{plan.left} {plan.lo},{plan.hi} {plan.right} {plan.whole_word}"
        ) + (
            String(" ", plan.tail_n + plan.inner) if plan.tail_n + plan.inner
            > 0 else ""
        )

    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_equal(shape("\\w+"), "RunEdge.free 1,-1 RunEdge.free False")
        assert_equal(
            shape("((\\d{2,4}))"), "RunEdge.free 2,4 RunEdge.free False"
        )
        assert_equal(shape("\\d{2,4}?"), "RunEdge.free 2,2 RunEdge.free False")
        assert_equal(
            shape("\\b(\\w+?)\\b"), "RunEdge.word 1,-1 RunEdge.word True"
        )
        assert_equal(
            shape("\\<\\d{2,4}?\\>"), "RunEdge.word 2,4 RunEdge.word False"
        )
        assert_equal(
            shape("(?m)^[^\\n]+$"), "RunEdge.line 1,-1 RunEdge.line False"
        )
        assert_equal(shape("x{3}"), "RunEdge.free 3,3 RunEdge.free False")
        assert_equal(shape("(?s)."), "RunEdge.free 1,1 RunEdge.free False")
        assert_equal(shape("(?i)x"), "RunEdge.free 1,1 RunEdge.free False")
        assert_equal(
            shape("(*UTF8)(*UCP)\\b\\w+\\b"),
            "RunEdge.word_u 1,-1 RunEdge.word_u True",
        )
        assert_equal(
            shape("(\\b\\w+ing\\b)"), "RunEdge.word 1,-1 RunEdge.word True 3"
        )
        assert_equal(
            shape("(?i)[a-z]*xy"), "RunEdge.free 0,-1 RunEdge.free False 2"
        )
        assert_equal(shape("<(.*?)>"), "box 0 1 1")
        assert_equal(shape("([\"'](?:([^\"']++))[\"'])"), "box 1 2 2")
        assert_equal(shape("(?u)<[a-z]*>"), "box 0 1 0")
        # Parts that take nothing, and parts in groups that capture nothing.
        assert_equal(shape("<(?:(?:)[^>]*)>"), "box 0 1 0")
        assert_equal(shape("<[^>^]*+(?:\\^.[^>^]*)*+>"), "box 0 1 0 94")
        assert_equal(
            shape("(?<=[a-z])(?=[A-Z])"),
            "RunEdge.byte 1,0 RunEdge.free False",
        )
        assert_equal(shape("(?=x)"), "RunEdge.free 1,0 RunEdge.free False")
        assert_equal(shape("#(\\w+)"), "RunEdge.lead 1,-1 RunEdge.free False 1")
        assert_equal(
            shape("(?u)[é№](\\d+)"), "RunEdge.lead 1,-1 RunEdge.free False 1"
        )
        assert_equal(
            shape("(@(?:\\d{2,3}?))"), "RunEdge.lead 2,2 RunEdge.free False"
        )
        assert_equal(shape("(?R)(.+)"), "RunEdge.free 1,-1 RunEdge.free False")
        assert_equal(shape("'((?:[^'^]|(?:\\^.))+?)'"), "box 1 1 1 94")
        assert_equal(shape('(?>"[^"\\\\]*+(?:\\\\.[^\\\\"]*)*+")'), "no")
    for p in [
        "é",
        "xy",
        "\\w*",
        "\\w?",
        "(\\w)+",
        "\\w+\\d",
        "\\w+ ",
        "(\\w+)|\\d",
        "()\\w+",
        # The condition can hold inside a run.
        "\\b\\S+\\b",
        "(?m)^\\s+",
        "(*UTF8)(*UCP)\\b[\\w-]+\\b",
        "(?u)\\b\\p{L}+\\b",
        # Conditions the lane does not know.
        "^\\w+",
        "\\w+$",
        "\\B\\w+",
        "(?m)$\\w+",
        "(?mR)^\\w+",
        # Gives nothing back to the condition behind it.
        "\\w{2,4}+\\b",
        "(?>\\w{2,4})\\b",
        "\\w+(?=x)",
        "(?!x)",
        "(?<=x)",
        "(?<=ab)(?=c)",
        "(?=([a-z]))",
        "(?=a)(?=b)",
        "x(?<=x)(?=b)",
        "(?<=a)(?!b)",
        "((?=a))",
        "(?=a)+",
        "(?m)^(?=a)$",
        "\\b(?=a)\\b",
        "(?u)(?<=é)(?=a)",
        "(?u)(?<=a)(?=[^b])",
        "(?iu)(?=k)",
        # A class between two bytes, but it takes the second one as well, or
        # one of three is not a byte, or the loop has an upper bound.
        "<.*>",
        # The class takes the escape too, or what is behind an escape is
        # another class, or the escape may be the other case of a letter.
        "<(?:[^>]|\\\\.)*>",
        "<[^>\\\\]*(?:\\\\.[^>\\\\\n]*)*>",
        "(?i)<(?:[^>x]|x.)*>",
        "<(?:[^>\\\\]|(\\\\.))*>",
        "<(?:[^>\\\\]*|\\\\.)*>",
        "<.+?>",
        "<(?>.*?)>",
        "<[^>]{0,9}>",
        "<([^>])*>",
        # Part of a loop, or of an atomic group, or one of three ways.
        "<(?:(?:[^>^])*+(?:\\^.)*)*>",
        "<((?>\\^.|[^>])*)>",
        "<(?:[^>^]|\\^.|x)*>",
        # No byte, or no character, or a byte that is none.
        "<\\r*?[^\\s\\S]",
        "[^\\x00-\\xff]{2}",
        "<(?:[^>\\xe9]|\\xe9.)*>",
        "<[^>^]*(?:\\x{65e5}[^>^]*)*>",
        "(?u)日[^x]*>",
        "(<)[^>]*>",
        "(?u)<[^>]*>",
        "(?u)«[a-z]*>",
        "<[^>]*>+",
        # A byte and a class that has it, that may be empty, or is one byte;
        # under other flags; with something behind.
        "#[^ ]+",
        "#\\w*",
        "[@#]\\d+",
        "#\\w",
        "x(?i:[0-9]+)",
        "#\\w+x",
        "(#)\\w+",
        "(?u)[é1]\\d+",
        "(?u)é\\d+",
        # `\\b` in front of a first character that is no word character asks for
        # one before it.
        "\\b#\\w+",
        "\\b{start}-[a-z]+",
        "(?u)\\b[А-Я][а-я]+",
        "(*UTF8)(*UCP)\\b[№é]\\d+",
        # A literal with a byte outside the class, or behind one that is
        # captured, bounded, lazy or possessive; one that is too long.
        "[a-z]+ing ",
        "(\\w+)ing",
        "\\w{1,9}ing",
        "\\w+?ing",
        "\\w++ing",
        "\\w+abcdefghi",
        "(?iu)\\w+ks",
        "(?u)\\p{L}+ing",
    ]:
        assert_equal(shape(p), "no", p)


def test_whole_shapes() raises:
    """What `match()` may read as so many of one class."""

    def shape(p: String) raises -> String:
        var run = _build_static_nfa(p).run
        return String(t"{run.lo},{run.most}") if run.whole else "no"

    assert_equal(shape("^[^<>]{1,500}$"), "1,500")
    assert_equal(shape("\\A(?:\\w*)\\z"), "0,-1")
    assert_equal(shape("\\d{2,4}?"), "2,4")
    assert_equal(shape("(?m)^[a-z]+?$"), "1,-1")
    assert_equal(shape("\\b\\w+\\b"), "1,-1")
    for p in [
        "\\b\\w*\\b",
        "[a-z]{0}",
        "$[a-z]+",
        "(?:^[a-z])+",
        "[a-z]+[0-9]",
        "[a-z]{2,4}ing",
        "(?=[a-z])",
        "(?:[a-z]{2})+",
    ]:
        assert_equal(shape(p), "no", p)


def test_match_of_a_run() raises:
    comptime R = Regex["^[^<>]{1,70}$"]
    comptime assert (R._whole_run == 1) == HAS_FAST_BYTE_SHUFFLE
    comptime assert not R._use_runs
    # A small table keeps the words of its own.
    comptime assert Regex["(?u)[^\\s]{3,}"]._whole_run == 0
    var re = R()
    for n in range(1, 73):
        var text = String("x") * n
        assert_equal(re.match(text).matched, n <= 70)
        assert_equal(re.match(text, 1).matched, False)
        for at in range(0, n, 3):
            var b = List(text.as_bytes())
            b[at] = 60
            assert_false(re.match(Span(b)).matched)
    assert_false(re.match("").matched)


def test_verbs_on_the_lane() raises:
    comptime R = Regex["(\\w{2,})"]
    comptime assert R._use_runs == HAS_FAST_BYTE_SHUFFLE
    comptime assert R._use_lf_lane != HAS_FAST_BYTE_SHUFFLE
    # One byte is a set too; a longer character is the literal scan's.
    comptime assert Regex["x"]._use_runs == HAS_FAST_BYTE_SHUFFLE
    comptime assert not Regex["(?u)é"]._use_runs
    var re = R()
    var text = String("ab c_1 d ") + "e" * 200 + " " * 300 + "fg"
    assert_equal(re.count(text), 4)
    assert_equal(len(re.findall(text)), 4)
    var last = re.search(text, 212)
    assert_true(last.matched)
    assert_equal(last.start, 509)
    assert_equal(String(last.group_str(text, 1)), "fg")
    # A window: the word that it cuts is a match in it.
    assert_equal(re.count(text, 1, 5), 1)
    assert_equal(re.spans(text, 1, 5)[0][0], 3)
    assert_equal(re.replace("ab c de", "<\\1>"), "<ab> c <de>")
    assert_equal(len(re.split("ab c de", keep_groups=True)), 5)
    assert_false(re.is_match("a b c"))
    assert_false(re.is_match("a"))
    assert_true(re.is_match("ab"))
    assert_true(re.is_match("a b cd"))
    # Nothing, at the end of a block and behind some that a scan skips.
    for n in [0, 64, 640, 2048]:
        assert_equal(re.count(" " * n), 0)
        assert_equal(re.count("ab" + " " * n, 2), 0)
    var ends = List[Int]()
    for m in re.iter("ab c de"):
        ends.append(m.group_span(1)[1])
    assert_equal(ends, [2, 7])
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true("class runs" in re.explain())


def test_verbs_behind_a_byte() raises:
    comptime R = Regex["(*UTF8)(*UCP)(#(\\w+))"]
    comptime assert R._use_runs == HAS_FAST_BYTE_SHUFFLE
    var re = R()
    var text = String("#köln ##a1 # b") + "-" * 700 + "#日本"
    var spans = re.spans(text)
    assert_equal(spans, [(0, 6), (8, 11), (715, 722)])
    var m = re.search(text, 1)
    assert_equal(m.group_span(1)[0], 8)
    assert_equal(m.group_span(2)[0], 9)
    assert_equal(m.group_span(2)[1], 11)
    # The byte in front of a window is not the match's.
    assert_equal(re.search(text, 9).start, 715)
    assert_false(re.search(text, 9, 716).matched)
    assert_equal(re.replace("a #b", "<\\2>"), "a <b>")
    assert_true(re.match("#ab").matched)
    assert_false(re.match("ab").matched)
    assert_false(re.is_match("#"))


def test_verbs_between_two_bytes() raises:
    comptime R = Regex["(?<=[a-z0-9])(?=[A-Z])"]
    comptime assert R._use_runs == HAS_FAST_BYTE_SHUFFLE
    var re = R()
    var text = String("oneTwo") + " " * 700 + "3Four"
    assert_equal(re.spans(text), [(3, 3), (707, 707)])
    assert_equal(re.count(text), 2)
    assert_equal(re.split("oneTwo3Four"), ["one", "Two3", "Four"])
    assert_equal(re.replace("oneTwo3Four", "_"), "one_Two3_Four")
    # What stands in front of a window counts, not what is behind it.
    assert_equal(re.search(text, 3).start, 3)
    assert_equal(re.search(text, 4).start, 707)
    assert_false(re.search(text, 4, 707).matched)
    assert_false(re.is_match("ONE two"))
    # Not a search: only the empty input could match, and does not.
    assert_false(re.match("").matched)
    var at = List[Int]()
    for m in re.iter(text, 1):
        at.append(m.start)
    assert_equal(at, [3, 707])


def test_groups_between_two_bytes() raises:
    comptime R = Regex['("([^"]*)")']
    comptime assert R._use_runs == HAS_FAST_BYTE_SHUFFLE
    var re = R()
    var m = re.search('say "yes" or ""')
    assert_equal(m.group_span(1)[0], 4)
    assert_equal(m.group_span(2)[0], 5)
    assert_equal(m.group_span(2)[1], 8)
    assert_equal(re.replace('say "yes" or ""!', "<\\2>"), "say <yes> or <>!")
    assert_false(re.search('say "yes').matched)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
