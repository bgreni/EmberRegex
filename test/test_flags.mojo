"""Tests for inline flags: (?i) ignorecase, (?m) multiline, (?s) dotall."""

from emberregex import Regex, RegexFlags
from emberregex.nfa import apply_flags
from std.testing import assert_true, assert_false, assert_equal, TestSuite


# --- IGNORECASE ---


def test_ignorecase_basic() raises:
    var re = Regex["(?i)hello"]()
    assert_true(re.match("hello").matched)
    assert_true(re.match("HELLO").matched)
    assert_true(re.match("Hello").matched)
    assert_true(re.match("hElLo").matched)
    assert_false(re.match("hell").matched)


def test_ignorecase_charset() raises:
    var re = Regex["(?i)[a-z]+"]()
    assert_true(re.match("abc").matched)
    assert_true(re.match("ABC").matched)
    assert_true(re.match("AbC").matched)


def test_ignorecase_search() raises:
    var re = Regex["(?i)world"]()
    var result = re.search("Hello WORLD")
    assert_true(result.matched)
    assert_equal(result.start, 6)


def test_ignorecase_with_alternation() raises:
    var re = Regex["(?i)hello|world"]()
    assert_true(re.match("HELLO").matched)
    assert_true(re.match("World").matched)


def test_ignorecase_with_quantifier() raises:
    var re = Regex["(?i)[a-z]+"]()
    assert_true(re.match("HeLLo").matched)


# --- MULTILINE ---


def test_multiline_bol() raises:
    var re = Regex["(?m)^hello"]()
    assert_true(re.search("hello world").matched)
    assert_true(re.search("foo\nhello").matched)


def test_multiline_eol() raises:
    var re = Regex["(?m)world$"]()
    assert_true(re.search("world\nfoo").matched)
    assert_true(re.search("hello world").matched)


def test_multiline_default_no_newline() raises:
    var re = Regex["^hello"]()
    assert_true(re.search("hello world").matched)
    assert_false(re.search("foo\nhello").matched)


def test_multiline_bol_findall() raises:
    var re = Regex["(?m)^\\w+"]()
    var results = re.findall("hello\nworld\nfoo")
    assert_equal(len(results), 3)
    assert_equal(results[0], "hello")
    assert_equal(results[1], "world")
    assert_equal(results[2], "foo")


def test_multiline_eol_findall() raises:
    # Also bench multiline_eol_findall_100_lines. Unanchored, the loop's
    # exit into `$` fails for every word that does not end a line, so the
    # search verbs take the table walk (one pass) instead of an attempt
    # per word. Python: ['hello', 'world'] and ['here', 'cd'].
    comptime R = Regex["(?m)\\w+$"]
    assert_true(R._use_lf_dfa)
    var re = R()
    var results = re.findall("hello\nworld")
    assert_equal(len(results), 2)
    assert_equal(results[0], "hello")
    assert_equal(results[1], "world")
    var r2 = re.findall("line 0 some text here\nab cd\n")
    assert_equal(len(r2), 2)
    assert_equal(r2[0], "here")
    assert_equal(r2[1], "cd")


# --- DOTALL ---


def test_dotall_basic() raises:
    var re = Regex["(?s)a.b"]()
    assert_true(re.match("axb").matched)
    assert_true(re.match("a\nb").matched)


def test_dotall_default_no_newline() raises:
    var re = Regex["a.b"]()
    assert_true(re.match("axb").matched)
    assert_false(re.match("a\nb").matched)


def test_dotall_with_quantifier() raises:
    var re = Regex["(?s)a.+b"]()
    assert_true(re.match("a\nX\nb").matched)


def test_dotall_multiple_newlines() raises:
    var re = Regex["(?s)a.*b"]()
    assert_true(re.match("a\n\n\nb").matched)


# --- Combined flags ---


def test_combined_ignorecase_multiline() raises:
    var re = Regex["(?im)^hello"]()
    assert_true(re.search("foo\nHELLO").matched)


def test_explicit_flags_param() raises:
    # Regex[p, flags] compiles `(?flags)p` (after any leading verbs) and
    # the default flags leave the pattern untouched.
    comptime I = RegexFlags(RegexFlags.IGNORECASE)
    comptime IM = I | RegexFlags(RegexFlags.MULTILINE)
    comptime assert Regex["(?i)hello"]._pat == "(?i)hello"
    comptime assert Regex["hello", I]._pat == "(?i)hello"
    comptime assert Regex["(*UTF8)a", IM]._pat == "(*UTF8)(?im)a"
    var re = Regex["hello", I]()
    var inline = Regex["(?i)hello"]()
    for s in ["hElLo", "HELLO", "hell"]:
        assert_equal(re.match(s).matched, inline.match(s).matched)
    var re2 = Regex["^hello", IM]()
    var inline2 = Regex["(?im)^hello"]()
    var r = re2.search("foo\nHELLO")
    assert_true(r.matched)
    assert_equal(r.span(), inline2.search("foo\nHELLO").span())
    # The same rewrite at runtime (the comptime asserts above run it only
    # in the interpreter): every letter, a verb prefix, an unclosed verb.
    comptime ALL = (
        RegexFlags.IGNORECASE
        | RegexFlags.MULTILINE
        | RegexFlags.DOTALL
        | RegexFlags.VERBOSE
        | RegexFlags.UNICODE
    )
    assert_equal(apply_flags("ab", ALL), "(?imsxu)ab")
    var some = RegexFlags(RegexFlags.DOTALL | RegexFlags.UCP)
    assert_true(some.dotall() and some.ucp() and not some.multiline())
    assert_equal(
        apply_flags("[a--b]", RegexFlags.VERSION1 | RegexFlags.IGNORECASE),
        "(?iV1)[a--b]",
    )
    assert_equal(
        apply_flags(
            "[a--b]",
            RegexFlags.CRLF | RegexFlags.VERSION1 | RegexFlags.MULTILINE,
        ),
        "(?mRV1)[a--b]",
    )
    # UCP has no inline letter: it travels as its verb, before everything.
    assert_equal(
        apply_flags("\\d", RegexFlags.UCP | RegexFlags.UNICODE),
        "(*UCP)(?u)\\d",
    )
    assert_equal(apply_flags("(*UTF8)\\d", RegexFlags.UCP), "(*UCP)(*UTF8)\\d")
    assert_equal(apply_flags("(*UTF8)ab", RegexFlags.DOTALL), "(*UTF8)(?s)ab")
    assert_equal(apply_flags("(*UTF8", RegexFlags.MULTILINE), "(?m)(*UTF8")


def test_combined_all_three() raises:
    var re = Regex["(?ims)^hello.world$"]()
    assert_true(re.search("HELLO\nWORLD").matched)


def test_scoped_ignorecase_charset() raises:
    # Scoped (?i:...) must case-fold character classes, not just literals.
    var re = Regex["(?i:[a-z])"]()
    assert_true(re.match("A").matched)
    assert_true(re.match("a").matched)
    # Folding applies only inside the scoped group.
    var re2 = Regex["(?i:[a-z])[a-z]"]()
    assert_true(re2.match("Aa").matched)
    assert_false(re2.match("AA").matched)


def test_scoped_remove_ignorecase_charset() raises:
    # (?-i:...) must remove folding from charsets under a global (?i).
    var re = Regex["(?i)x(?-i:[a-z])"]()
    assert_true(re.match("Xa").matched)
    assert_false(re.match("XA").matched)


def test_caseless_prefix_search() raises:
    # (?i) literals form a caseless filter prefix (rare-byte probes with
    # the |0x20 fold). Expected values are CPython outputs.
    var re = Regex["(?i)error"]()
    # The scan reads the whole pattern, so what it finds is the match; not
    # where it knows only the first byte.
    assert_true(re._scan_is_match)
    assert_false(Regex["(?i)x(?-i:[a-z])"]._scan_is_match)
    var r = re.search("no issues found... an ERRor was logged")
    assert_equal(r.start, 22)
    assert_equal(r.end, 27)
    assert_false(re.search("xyz").matched)
    var all = re.findall("Error error ERROR")
    assert_equal(len(all), 3)
    assert_equal(all[0], "Error")
    assert_equal(all[2], "ERROR")
    assert_equal(re.replace("Error and eRRoR here", "X"), "X and X here")


def test_caseless_prefix_scoped_and_mixed() raises:
    # Exact and caseless positions mix; scoped (?i:) folds only its span.
    var re = Regex["abc(?i:def)"]()
    var r = re.search("zzabcDeFzz")
    assert_equal(r.start, 2)
    assert_equal(r.end, 8)
    assert_false(re.search("zzaBcdefzz").matched)
    # A flag behind content reaches the literals of the later branches.
    var half = Regex["abc(?i)def|ghi"]()
    var s = "zzaBcdef ABCdef abcDeF gHi Abcdef"
    assert_equal(half.findall(s), ["abcDeF", "gHi"])
    # Charset-of-one extends the filter prefix.
    var re2 = Regex["delt[a]"]()
    var r2 = re2.search("the delta value")
    assert_equal(r2.start, 4)
    assert_equal(r2.end, 9)
    var re3 = Regex["(?i)error\\d+"]()
    var r3 = re3.search("zzz ERROR42 zzz")
    assert_equal(r3.start, 4)
    assert_equal(r3.end, 11)


def test_ignorecase_negated_charset() raises:
    # Negation applies after folding: (?i)[^a-z] rejects 'A' (Python re).
    var re = Regex["(?i)[^a-z]"]()
    assert_false(re.match("A").matched)
    assert_false(re.match("a").matched)
    assert_true(re.match("5").matched)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
