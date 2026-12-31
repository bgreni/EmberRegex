"""Tests for capture patterns whose walk to a known end has one way to go
(`Regex._one_walk`), and for the shapes next to them.

Such a pattern's captures are written by one run of the backtracker's code,
with no budget, no stack guard and no engine behind it: by `match()` over the
whole input, by the capture lane's span confirm (`_span_fill_slots`) over the
span. Every slot must equal the Pike VM's, slot for slot. The patterns that are
not `_one_walk` are here on purpose, as the CONTROL group: the same slot
expectations hold whichever lane serves them, and each one's lane is pinned.
"""

from emberregex import Regex
from emberregex.choices import CH_TRIES, sbt_choices
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.nfa import runtime_nfa, split_cycle_flags
from emberregex.result import MatchResult
from std.testing import assert_true, assert_false, assert_equal, TestSuite


def test_one_walk_selection() raises:
    # Loops with alternations, of any number of arms, other general loops,
    # and patterns whose loops all end where the next byte says so.
    assert_true(Regex["(?:(x)|y)+"]._one_walk)
    assert_true(Regex["(?:(x)|y)+"]._sbt_general_loop)
    assert_true(Regex["(?:([a-z])|(\\d)|[=;&]|( ))+"]._one_walk)
    assert_true(Regex["(?:(a)|b)+$"]._one_walk)
    assert_true(Regex["(?:(a)|(b)|(c)|(d)|(e)|(f)|(g))+"]._one_walk)
    assert_true(Regex["((a)(b))+"]._one_walk)
    assert_true(Regex["(\\w+)@(\\w+)\\.com"]._one_walk)
    # Two ways on at some byte.
    assert_false(Regex["(a|aa)+b"]._one_walk)
    assert_false(Regex["((\\w+)\\s)+\\w+"]._one_walk)
    assert_false(Regex["(?:(a)|b)+(?:$|c?)"]._one_walk)
    # A loop only where the end is given: without one its exit can fail behind
    # any pass, or is taken behind the first.
    assert_true(Regex["(?:(a)|b)+\\b"]._one_walk)
    assert_true(Regex["(?:(\\d+)|([a-z])|;)+?"]._one_walk)
    # Reads a capture; has none, and a table.
    assert_false(Regex["(\\d+)\\1"]._one_walk)
    assert_false(Regex["(?:x{1}|y)+"]._one_walk)


def _assert_groups[
    n: Int
](got: MatchResult[n], exp: MatchResult[n], label: String) raises:
    assert_equal(got.matched, exp.matched, String(label, " matched"))
    if not exp.matched:
        return
    assert_equal(got.start, exp.start, String(label, " start"))
    assert_equal(got.end, exp.end, String(label, " end"))
    for s in range(n):
        assert_equal(
            got.slots[s], exp.slots[s], String(label, " slot[", s, "]")
        )


def test_match_digits_pair() raises:
    comptime S_re = Regex["(\\d+)-(\\d+)"]
    assert_true(S_re._one_walk)
    var re = S_re()
    var r = re.match("123-4567")
    assert_true(r.matched)
    assert_equal(r.group_str("123-4567", 1), "123")
    assert_equal(r.group_str("123-4567", 2), "4567")
    assert_false(re.match("123-").matched)
    assert_false(re.match("123-4567x").matched)
    assert_false(re.match("-4567").matched)
    assert_false(re.match("").matched)
    _assert_groups(re.match("123-4567"), re._pike_match("123-4567"), "pair")


def test_match_empty_groups() raises:
    comptime S_re = Regex["()"]
    assert_true(S_re._one_walk)
    var re = S_re()
    var r = re.match("")
    assert_true(r.matched)
    assert_equal(r.group_span(1)[0], 0)
    assert_equal(r.group_span(1)[1], 0)
    comptime S_re2 = Regex["(a*)"]
    assert_true(S_re2._one_walk)
    var re2 = S_re2()
    var r2 = re2.match("")
    assert_true(r2.matched)
    assert_equal(r2.group_span(1)[0], 0)
    assert_equal(r2.group_span(1)[1], 0)
    var r3 = re2.match("aaa")
    assert_true(r3.matched)
    assert_equal(r3.group_span(1)[0], 0)
    assert_equal(r3.group_span(1)[1], 3)
    # Fullmatch is language membership, not leftmost-first: the lazy
    # loop must still consume the whole input.
    comptime S_re3 = Regex["(a*?)"]
    assert_true(S_re3._one_walk)
    var re3 = S_re3()
    var r4 = re3.match("aaa")
    assert_true(r4.matched)
    assert_equal(r4.group_span(1)[1], 3)
    _assert_groups(re3.match("aaa"), re3._pike_match("aaa"), "lazy full")


def test_match_unmatched_optional_group() raises:
    comptime S_re = Regex["(a)?b"]
    assert_true(S_re._one_walk)
    var re = S_re()
    var r = re.match("b")
    assert_true(r.matched)
    assert_equal(r.slots[0], -1)
    assert_equal(r.slots[1], -1)
    var r2 = re.match("ab")
    assert_true(r2.matched)
    assert_equal(r2.slots[0], 0)
    assert_equal(r2.slots[1], 1)
    comptime S_re2 = Regex["(x)|(y)"]
    assert_true(S_re2._one_walk)
    var re2 = S_re2()
    var ry = re2.match("y")
    assert_true(ry.matched)
    assert_equal(ry.slots[0], -1)
    assert_equal(ry.slots[1], -1)
    assert_equal(ry.slots[2], 0)
    assert_equal(ry.slots[3], 1)


def test_match_last_iteration_capture() raises:
    # Python reports the LAST iteration's capture; an iteration through
    # the other arm does not clear it.
    comptime S_re = Regex["(?:(x)|y)+"]
    assert_true(S_re._one_walk)
    var re = S_re()
    var r = re.match("xyx")
    assert_true(r.matched)
    assert_equal(r.slots[0], 2)
    assert_equal(r.slots[1], 3)
    var r2 = re.match("xy")
    assert_true(r2.matched)
    assert_equal(r2.slots[0], 0)
    assert_equal(r2.slots[1], 1)
    var r3 = re.match("yy")
    assert_true(r3.matched)
    assert_equal(r3.slots[0], -1)
    _assert_groups(re.match("xyx"), re._pike_match("xyx"), "xyx")
    _assert_groups(re.match("xy"), re._pike_match("xy"), "xy")


def test_match_nested_groups() raises:
    comptime S_re = Regex["((a)(b))"]
    assert_true(S_re._one_walk)
    var re = S_re()
    var r = re.match("ab")
    assert_true(r.matched)
    assert_equal(r.group_str("ab", 1), "ab")
    assert_equal(r.group_str("ab", 2), "a")
    assert_equal(r.group_str("ab", 3), "b")
    _assert_groups(re.match("ab"), re._pike_match("ab"), "nested")


def test_match_anchors() raises:
    comptime S_re = Regex["^(\\w+)$"]
    assert_true(S_re._one_walk)
    # A match is the whole input: search() is match().
    assert_true(S_re._whole_input)
    var re = S_re()
    _assert_groups(re.match("hello"), re._pike_match("hello"), "bol eol")
    var found = re.search("hello")
    assert_equal(found.group_span(1), (0, 5))
    assert_false(re.search("hello", 1).matched)
    assert_equal(re.search("hello", 0, 4).group_span(1), (0, 4))
    assert_false(re.search("hel lo").matched or re.is_match("hel lo"))
    assert_equal(len(re.spans("hello")), 1)
    assert_equal(len(re.spans("hello", 1)), 0)
    assert_equal(re.replace("hello", "<\\1>"), "<hello>")
    var times = 0
    for m in re.iter("hello"):
        assert_equal(m.group_span(1), (0, 5))
        times += 1
    assert_equal(times, 1)
    assert_false(re.match("hel lo").matched)
    comptime S_rm = Regex["(?m)^(\\w+)$"]
    assert_false(S_rm._whole_input or S_rm._one_match)
    var rm = S_rm()
    _assert_groups(rm.match("hello"), rm._pike_match("hello"), "ml")
    assert_false(rm.match("hello\n").matched)
    comptime S_rb = Regex["\\b(\\w+)\\b"]
    assert_true(S_rb._one_walk)
    var rb = S_rb()
    _assert_groups(rb.match("hello"), rb._pike_match("hello"), "wb")
    comptime S_rnb = Regex["(\\w+)\\B"]
    assert_true(S_rnb._one_walk)
    var rnb = S_rnb()
    assert_false(rnb.match("hello").matched)
    # `(a)\b|(a)` on "a": the first arm holds at end of input.
    comptime S_ra = Regex["(a)\\b|(a)"]
    # (Two ways on, and no loop: that needs no budget either.)
    assert_true(S_ra._one_walk)
    var ra = S_ra()
    _assert_groups(ra.match("a"), ra._pike_match("a"), "a wb")


def test_match_general_loop_shapes() raises:
    var re = Regex["(?:(x)|(y)|z)+"]()
    assert_true(re._one_walk)
    var input = "xyzxyzxyzxyzxyzxyzxyzxyzxyzxyz"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.slots[0], 27)  # last (x)
    assert_equal(r.slots[1], 28)
    assert_equal(r.slots[2], 28)  # last (y)
    assert_equal(r.slots[3], 29)
    _assert_groups(re.match(input), re._pike_match(input), "xyz loop")
    assert_false(re.match("xyzw").matched)
    var ra = Regex["(a|b)*(c)"]()
    _assert_groups(ra.match("ababc"), ra._pike_match("ababc"), "altstar")
    _assert_groups(ra.match("c"), ra._pike_match("c"), "altstar empty")
    assert_false(ra.match("abab").matched)
    var rn = Regex["((a)(b))+"]()
    assert_true(rn._one_walk)
    _assert_groups(rn.match("abab"), rn._pike_match("abab"), "nested")
    var rw = Regex["(?:(\\w+)=(\\w+);)+"]()
    assert_true(rw._one_walk)
    var inw = "host=db01;port=5432;"
    _assert_groups(rw.match(inw), rw._pike_match(inw), "kv words")


def test_match_has_no_budget() raises:
    # Loop passes past any budget, with four arms and with five.
    var re = Regex["(?:(x)|y)+"]()
    var input = String("xy") * 100_000
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.end, 200_000)
    assert_equal(r.slots[0], 199_998)
    assert_equal(r.slots[1], 199_999)
    assert_equal(re.search("." + input + ".").end, 200_001)
    assert_false(re.match(input + ".").matched)
    for n in range(254, 260):
        for tail in ["yyyy", "yyyx", "yyxz", "xyyy"]:
            var text = String("y") * (n - 4) + tail
            _assert_groups(
                re.match(text), re._pike_match(text), String(n, " ", tail)
            )


def test_search_uses_span_confirm() raises:
    # `$` and `\b` at the span end see the real neighbour, and every slot is
    # the Pike VM's.
    var re = Regex["(?:(a)|b)+$"]()
    assert_true(re._one_walk)
    assert_true(re._use_dfa_span)
    _assert_groups(re.search("xab"), re._pike_search("xab"), "ab$")
    _assert_groups(re.search("xabx"), re._pike_search("xabx"), "ab$ miss")
    var rb = Regex["(?:(a)|b)+\\b"]()
    assert_true(rb._one_walk)
    _assert_groups(rb.search("xab c"), rb._pike_search("xab c"), "ab\\b")
    _assert_groups(rb.search("xabc"), rb._pike_search("xabc"), "abc\\b")
    var rs = Regex["(?:(x)|(y)|z)+"]()
    assert_true(rs._one_walk)
    assert_true(rs._use_dfa_span)
    var input = (
        String("lorem 42 ipsum ") * 300
        + "xyzxyz"
        + String(" q 7 ") * 200
        + "zyx"
    )
    var got = rs.finditer(input)
    var exp = rs._pike_finditer(input)
    assert_equal(len(got), len(exp))
    for i in range(len(got)):
        _assert_groups(got[i], exp[i], String("sparse[", i, "]"))
    # A match longer than the first attempt's budget.
    var long = String("xyz") * 4000 + " tail"
    var gl = rs.finditer(long)
    var el = rs._pike_finditer(long)
    assert_equal(len(gl), 1)
    _assert_groups(gl[0], el[0], "long")


def test_failed_attempt_leaves_slots_clean() raises:
    # The lane's anchored attempt at the `a` of "ab " walks two bytes,
    # dies on the space and returns -1; the match is the final "bbb",
    # whose path never writes group 1 — so the attempt must hand the
    # slots back untouched (found by the LCG differential: slot 0 = 61
    # where the Pike VM had -1).
    var re = Regex["(?:(a)|b)+$"]()
    assert_true(re._one_walk)
    var r = re.search("xab bbb")
    assert_true(r.matched)
    assert_equal(r.start, 4)
    assert_equal(r.end, 7)
    assert_equal(r.slots[0], -1)
    assert_equal(r.slots[1], -1)
    _assert_groups(r, re._pike_search("xab bbb"), "clean slots")


def test_an_anchored_way_beside_a_free_one() raises:
    # Two ways to the same state, one of them through an anchor that fails.
    var r1 = Regex["(?:(a)|b)+(?:\\B|)"]()
    _assert_groups(r1.match("ab"), r1._pike_match("ab"), "\\B| ab")
    _assert_groups(r1.match("ab1"), r1._pike_match("ab1"), "\\B| word")
    _assert_groups(r1.search("xab"), r1._pike_search("xab"), "\\B| search")
    var r2 = Regex["(?:(a)|b)+(?:$|c?)"]()
    var input = String("ab") * 3000 + " c"
    var got = r2.finditer(input)
    var exp = r2._pike_finditer(input)
    assert_equal(len(got), len(exp), "$|c? finditer len")
    for i in range(len(got)):
        _assert_groups(got[i], exp[i], String("$|c?[", i, "]"))
    _assert_groups(r2.match("abc"), r2._pike_match("abc"), "$|c? abc")
    _assert_groups(r2.match("ab"), r2._pike_match("ab"), "$|c? ab")
    var r3 = Regex["(?:(a)|b)+(?:$|)c"]()
    _assert_groups(r3.match("abc"), r3._pike_match("abc"), "$| c abc")
    _assert_groups(r3.search("ab c"), r3._pike_search("ab c"), "$| c sp")
    var r4 = Regex["(?:(a)|b)+(?:\\b|)c"]()
    for inp in ["abc", "ab c", "ab", "babc"]:
        _assert_groups(
            r4.search(inp), r4._pike_search(inp), String("\\b| c ", inp)
        )
        _assert_groups(
            r4.match(inp), r4._pike_match(inp), String("\\b| c m ", inp)
        )


def _every_text[p: String](letters: String, longest: Int) raises:
    """`match` and `search` of every text of these letters."""
    comptime R = Regex[p]
    assert_true(R._one_walk)
    var nfa = runtime_nfa[R._pat]()
    var ch = sbt_choices(nfa, split_cycle_flags(nfa))
    var tries = 0
    for f in ch.flags:
        tries += Int(f & CH_TRIES != 0)
    assert_true(tries > 0)
    var re = R()
    var k = letters.byte_length()
    for n in range(longest + 1):
        for code in range(k**n):
            var text = List[Byte]()
            var c = code
            for _ in range(n):
                text.append(letters.as_bytes()[c % k])
                c //= k
            var s = String(unsafe_from_utf8=Span(text))
            _assert_groups(re.match(s), re._pike_match(s), s)
            _assert_groups(re.search(s), re._pike_search(s), s)


def test_arms_with_the_same_first_byte() raises:
    """Where the arms of an alternation can begin with one byte, both are
    tried up to where they meet (`CH_TRIES`), and the slots of the first are
    put back."""
    _every_text["^(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?$"]("1hms", 6)
    _every_text["(?:(a)b|(a))(\\w)c"]("abc-", 6)


def test_utf8_mode() raises:
    # `[\\wé]`: é is a 2-byte arm beside the ASCII charset, so the loop
    # body branches.
    comptime S_re = Regex["(*UTF8)([\\wé]+)"]
    assert_true(S_re._one_walk)
    var re = S_re()
    _assert_groups(re.match("héllo"), re._pike_match("héllo"), "utf8")
    _assert_groups(re.search("  héllo"), re._pike_search("  héllo"), "utf8 s")
    comptime S_re2 = Regex["(*UTF8)([^\\d]+)(\\d+)"]
    assert_true(S_re2._one_walk)
    var re2 = S_re2()
    _assert_groups(re2.match("é€x42"), re2._pike_match("é€x42"), "utf8 neg")


# --- Differential vs the Pike VM reference ---------------------------------


def _lcg_text(seed: Int, n: Int, alphabet: List[String]) -> String:
    """LCG-driven pseudo-random text of exactly `n` bytes, symbols off
    the HIGH bits; multi-byte symbols keep the text valid UTF-8 (the
    first symbol must be a single byte: it pads the tail)."""
    var out = List[Byte]()
    var x = seed
    while len(out) < n:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        var i = (x >> 16) % len(alphabet)
        if len(out) + alphabet[i].byte_length() > n:
            i = 0
        for b in alphabet[i].as_bytes():
            out.append(b)
    return String(unsafe_from_utf8=Span(out))


def _assert_pike_agreement[
    p: StaticString
](input: String, label: String) raises:
    var re = Regex[p]()
    _assert_groups(re.match(input), re._pike_match(input), label + " match")
    _assert_groups(re.search(input), re._pike_search(input), label + " search")

    var got_f = re.finditer(input)
    var exp_f = re._pike_finditer(input)
    assert_equal(len(got_f), len(exp_f), String(label, " finditer len"))
    var any_empty = False
    for i in range(len(got_f)):
        _assert_groups(got_f[i], exp_f[i], String(label, " finditer[", i, "]"))
        if exp_f[i].end == exp_f[i].start:
            any_empty = True

    var got_a = re.findall(input)
    var exp_a = re._pike_findall(input)
    assert_equal(len(got_a), len(exp_a), String(label, " findall len"))
    for i in range(len(got_a)):
        assert_equal(got_a[i], exp_a[i], String(label, " findall[", i, "]"))

    # An empty match inside a multi-byte character makes replace/split
    # slice mid-character — the same bytes on every lane, but not a
    # String under -D ASSERT=all.
    if any_empty:
        return

    assert_equal(
        re.replace(input, "<\\1>"),
        re._pike_replace(input, "<\\1>"),
        String(label, " replace"),
    )
    assert_equal(
        re.replace(input, "-"), re._pike_replace(input, "-"), label + " lit"
    )

    var got_p = re.split(input)
    var exp_p = re._pike_split(input)
    assert_equal(len(got_p), len(exp_p), String(label, " split len"))
    for i in range(len(got_p)):
        assert_equal(got_p[i], exp_p[i], String(label, " split[", i, "]"))


def _differential[
    p: StaticString
](alphabet: List[String], label: String) raises:
    """3 seeds x 11 lengths = 33 inputs against one pattern, plus the
    match() of every prefix-shaped input the pattern fullmatches."""
    for seed in [1, 7, 4242]:
        for n in [15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000]:
            var data = _lcg_text(seed, n, alphabet)
            _assert_pike_agreement[p](
                data, String(label, " seed=", seed, " n=", n)
            )


def _fullmatch_differential[
    p: StaticString
](inputs: List[String], label: String) raises:
    """match() slot for slot on inputs the pattern is likely to
    fullmatch (the random texts above mostly fail match() at once)."""
    var re = Regex[p]()
    for i in range(len(inputs)):
        _assert_groups(
            re.match(inputs[i]),
            re._pike_match(inputs[i]),
            String(label, " match[", i, "]"),
        )


# Newline and bytes >= 0x80 (2- and 3-byte UTF-8) in every alphabet so the
# walks cross high bytes in every SIMD chunk; multi-character symbols make
# matches frequent in random text.
def _alpha_digits() -> List[String]:
    return ["1", "2", "3", "-", "45", "-6", "x", " ", "\n", "é", "€"]


def _alpha_email() -> List[String]:
    return [
        "a",
        "b",
        "@",
        ".com",
        "a@b.com",
        "ab@cd.co",
        ".",
        " ",
        "\n",
        "é",
        "€",
    ]


def _alpha_kv() -> List[String]:
    return ["a", "b", "=", ";", "k=v;", "ab=;", " ", "\n", "é", "€"]


def _alpha_ab() -> List[String]:
    return ["a", "b", "ab", "x", " ", "\n", "é", "€"]


def _alpha_xy() -> List[String]:
    return ["x", "y", "xy", " ", "\n", "é", "€"]


def _alpha_words() -> List[String]:
    return ["a", "b", "ab", "q", " ", "\n", ".", "é", "€", "_", "1"]


def _alpha_abcdef() -> List[String]:
    return ["a", "b", "c", "d", "e", "f", "abd", "cef", " ", "\n", "é", "€"]


def test_differential_digit_pairs() raises:
    _differential["(\\d+)-(\\d+)"](_alpha_digits(), "(\\d+)-(\\d+)")
    _differential["(\\d{1,2})-(\\d)"](_alpha_digits(), "(\\d{1,2})-(\\d)")
    _fullmatch_differential["(\\d+)-(\\d+)"](
        ["1-2", "123-4567", "1-", "-1", "12-34-56", ""], "pair full"
    )


def test_differential_email() raises:
    _differential["(\\w+)@(\\w+)\\.com"](_alpha_email(), "email")
    _differential["(?P<user>\\w+)@(?P<host>\\w+)"](_alpha_email(), "named")
    _fullmatch_differential["(\\w+)@(\\w+)\\.com"](
        ["a@b.com", "ab@cd.com", "a@b.co", "@b.com", "a@.com"], "email full"
    )


def test_differential_key_value() raises:
    _differential["(?P<k>[^=]+)=(?P<v>[^;]*)"](_alpha_kv(), "kv")
    _fullmatch_differential["(?P<k>[^=]+)=(?P<v>[^;]*)"](
        ["k=v", "ab=", "=v", "k=v;", "k=v=w", "kk=vv"], "kv full"
    )


def test_differential_optional_and_alternation() raises:
    _differential["(a)?b"](_alpha_ab(), "(a)?b")
    _differential["(x)|(y)"](_alpha_xy(), "(x)|(y)")
    _differential["(a)?b|(x)"](_alpha_ab(), "(a)?b|(x)")
    _fullmatch_differential["(a)?b"](["b", "ab", "aab", "a", ""], "opt full")


def test_differential_class_runs() raises:
    _differential["([a-c]+)([d-f]+)"](_alpha_abcdef(), "class runs")
    _fullmatch_differential["([a-c]+)([d-f]+)"](
        ["ad", "abcdef", "abc", "def", "abdcef", ""], "class full"
    )


def _alpha_kvloop() -> List[String]:
    return ["a", "b", "=", ";", "k=7;", "ab=1;", "=;", "1", " ", "\n", "é", "€"]


def test_differential_loops() raises:
    _differential["(?:(x)|y)+"](_alpha_xy(), "(?:(x)|y)+")
    _differential["((a)(b))+|q"](_alpha_ab(), "((a)(b))+|q")
    _differential["((a)(b))+"](_alpha_ab(), "((a)(b))+")
    _differential["(?:(\\w+)=(\\w+);)+"](_alpha_kvloop(), "kv loop")
    _differential["(?:([a-z])=(\\d);)+"](_alpha_kvloop(), "kv1 loop")
    _differential["(?:([a-z])(\\d))+"](_alpha_kvloop(), "kv2 loop")
    _differential["(?:(ab)|(cd))+"](_alpha_abcdef(), "(?:(ab)|(cd))+")
    _differential["(a|b)*(c)"](_alpha_abcdef(), "(a|b)*(c)")
    _differential["(?:(x)|(y)|z)+"](_alpha_xy(), "(?:(x)|(y)|z)+")
    _differential["(?:([a-z])|(\\d)|[=;&]|( ))+"](_alpha_kvloop(), "kvtok")
    _differential["(?:(a)|b)+$"](_alpha_ab(), "(?:(a)|b)+$")
    _differential["(?:(a)|b)+\\b"](_alpha_ab(), "(?:(a)|b)+\\b")
    comptime EDGES = "(?:(a)\\>|b\\b{end-half}| \\b{start-half}|x\\<|\\n)+"
    assert_true(Regex[EDGES]._one_walk)
    _differential[EDGES](_alpha_ab(), "word edges")
    _differential["(?m)(?:(a)|b)+$"](_alpha_ab(), "(?m)(?:(a)|b)+$")
    _differential["(?:(x)|y)+?z"](_alpha_xy(), "(?:(x)|y)+?z")
    _differential["(a*)"](_alpha_ab(), "(a*)")
    _differential["(a*?)b"](_alpha_ab(), "(a*?)b")
    _fullmatch_differential["(?:(x)|y)+"](
        ["x", "y", "xy", "yx", "xyx", "xyy", "yyx", "xx", ""], "loop full"
    )
    _fullmatch_differential["(?:(x)|(y)|z)+"](
        ["x", "z", "xyz", "zzz", "xyzw", "", "yx"], "xyz full"
    )
    _fullmatch_differential["(?:(\\w+)=(\\w+);)+"](
        ["a=1;", "a=1;b=2;", "a=1;b=2", "=1;", "a=;", ""], "kv loop full"
    )
    _fullmatch_differential["(?:([a-z])=(\\d);)+"](
        ["a=1;", "a=1;b=2;", "a=1;b=2", "=1;", "a=;", "", "ab=1;"], "kv1 full"
    )
    _fullmatch_differential["(?:([a-z])(\\d))+"](
        ["a1", "a1b2", "a1b", "1", "a", "", "ab1"], "kv2 full"
    )
    _fullmatch_differential["(?:(x)|y)+?z"](
        ["xz", "yz", "xyxz", "z", "xy"], "lazy loop full"
    )
    _fullmatch_differential["(?:(a)|b)+\\b"](
        ["a", "ba", "abab", "", "abc"], "edge full"
    )
    _fullmatch_differential["(?:(\\d+)|([a-z])|;)+?"](
        ["1", "12;a", "a12b345", "", "12-", "x;;007"], "tokens full"
    )
    _fullmatch_differential["(a*?)b"](["b", "ab", "aab", "a", ""], "lazy full")


def test_differential_more_ways_than_one() raises:
    _differential["(a|ab)(c|bcd)(d*)"](
        ["a", "b", "c", "d", "ab", "bcd", "abcd", " ", "\n", "é", "€"],
        "(a|ab)(c|bcd)(d*)",
    )
    _differential["(a*)(a*)"](_alpha_ab(), "(a*)(a*)")
    _fullmatch_differential["(a|ab)(c|bcd)(d*)"](
        ["abcd", "acd", "abc", "ad", "abcdd"], "priority full"
    )


def test_differential_anchors() raises:
    _differential["(?m)^(\\w+)$"](_alpha_words(), "(?m)^(\\w+)$")
    _differential["(?m)^(\\w+)$|q"](_alpha_words(), "(?m)^(\\w+)$|q")
    _differential["\\b(\\w+)\\b"](_alpha_words(), "\\b(\\w+)\\b")
    _differential["\\b(\\w+)\\b|q"](_alpha_words(), "\\b(\\w+)\\b|q")
    _differential["(a)$|(a)"](_alpha_ab(), "(a)$|(a)")
    _differential["(a)\\b|(a)"](_alpha_ab(), "(a)\\b|(a)")
    _differential["^(a|ab)(b*)"](_alpha_ab(), "^(a|ab)(b*)")
    _differential["(a)\\B(b)"](_alpha_ab(), "(a)\\B(b)")
    _fullmatch_differential["(?m)^(\\w+)$"](
        ["ab", "ab\n", "\nab", "a b", ""], "ml full"
    )
    _fullmatch_differential["\\b(\\w+)\\b"](["ab", "ab ", " ab", ""], "wb full")


def test_differential_utf8() raises:
    _differential["(*UTF8)(\\w+)"](_alpha_words(), "(*UTF8)(\\w+)")
    _differential["(*UTF8)([^\\d]+)(\\d+)"](_alpha_words(), "(*UTF8) neg")
    _fullmatch_differential["(*UTF8)(\\w+)"](
        ["héllo", "ab", "é", "€", "a b", ""], "utf8 full"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
