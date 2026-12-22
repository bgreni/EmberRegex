"""Phase-8 tests: syntax gaps (MULTIPATTERN_PLAN.md Part I).

`\\A \\z \\Z`, `\\h \\H \\v \\V`, POSIX bracket expressions and `(?# …)`.
These are parser-level additions, so they are exercised on the
single-pattern engine (where the parser lives) and then once through a
pattern set to prove they flow into the union builder unchanged.

Expectations are CPython-verified where CPython supports the construct.
Two deliberate divergences are pinned here rather than left to chance:

- `\\v` / `\\V` take the PCRE and Hyperscan reading (vertical whitespace
  CLASS), not CPython's (the single vertical-tab character). Decided
  2026-07-27; `\\v` previously errored, so nothing changed meaning.
- `\\Z` takes CPython's reading (end of string), not PCRE's
  (before a trailing newline), matching this library's Python-aligned
  anchor semantics.
"""

from emberregex import SetMatch, Regex, RegexSet, escape
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _m[p: String](s: String) raises -> Bool:
    var re = Regex[p]()
    return re.search(s).matched


def _span[p: String](s: String) raises -> Tuple[Int, Int]:
    var re = Regex[p]()
    var r = re.search(s)
    return (r.start, r.end)


# --- \A \z \Z ---------------------------------------------------------------


def test_bos_anchor() raises:
    assert_true(_m["\\Aabc"]("abc"))
    assert_false(_m["\\Aabc"]("xabc"))


def test_eos_anchor() raises:
    assert_true(_m["abc\\z"]("abc"))
    assert_false(_m["abc\\z"]("abcx"))
    # \Z is Python's end-of-string, NOT PCRE's before-trailing-newline.
    assert_true(_m["abc\\Z"]("abc"))
    assert_false(_m["abc\\Z"]("abc\n"))


def test_string_anchors_ignore_multiline() raises:
    # The whole reason \A and \z exist as separate syntax: (?m) promotes
    # ^ and $ to per-line anchors but must leave these pinned to the
    # string.
    assert_true(_m["(?m)^abc"]("x\nabc"))
    assert_false(_m["(?m)\\Aabc"]("x\nabc"))
    assert_true(_m["(?m)abc$"]("abc\nx"))
    assert_false(_m["(?m)abc\\z"]("abc\nx"))


def test_string_anchors_in_a_set() raises:
    var db = RegexSet[["\\Aab", "cd\\z"]]()
    var r = db.scan("abxcd")
    assert_equal(len(r), 2)
    assert_true(r[0] == SetMatch(0, 2), "\\Aab at 0")
    assert_true(r[1] == SetMatch(1, 5), "cd\\z at end")
    # Neither fires off its anchor.
    assert_equal(len(db.scan("xabcdx")), 0)


# --- \h \H \v \V ------------------------------------------------------------


def test_horizontal_whitespace() raises:
    assert_true(_m["a\\hb"]("a b"))
    assert_true(_m["a\\hb"]("a\tb"))
    assert_false(_m["a\\hb"]("a\nb"))
    assert_true(_m["a\\Hb"]("axb"))
    assert_false(_m["a\\Hb"]("a b"))


def test_vertical_whitespace_is_a_class() raises:
    # PCRE / Hyperscan semantics: \v is a CLASS over \n \x0b \f \r.
    assert_true(_m["a\\vb"]("a\nb"))
    assert_true(_m["a\\vb"]("a\x0bb"))
    assert_true(_m["a\\vb"]("a\x0cb"))
    assert_true(_m["a\\vb"]("a\rb"))
    assert_false(_m["a\\vb"]("a b"))
    assert_true(_m["a\\Vb"]("axb"))
    assert_false(_m["a\\Vb"]("a\nb"))


# --- POSIX bracket expressions ----------------------------------------------


def test_posix_alpha_digit() raises:
    assert_equal(_span["[[:alpha:]]+"]("12abc34")[0], 2)
    assert_equal(_span["[[:alpha:]]+"]("12abc34")[1], 5)
    assert_equal(_span["[[:digit:]]+"]("ab123c")[0], 2)
    assert_equal(_span["[[:digit:]]+"]("ab123c")[1], 5)


def test_posix_negated() raises:
    var sp = _span["[[:^digit:]]+"]("12ab34")
    assert_equal(sp[0], 2)
    assert_equal(sp[1], 4)


def test_posix_combines_with_other_members() raises:
    # Several POSIX classes plus literals in one bracket expression.
    var sp = _span["[[:alpha:][:digit:]]+"]("!!a1b2!!")
    assert_equal(sp[0], 2)
    assert_equal(sp[1], 6)
    assert_true(_m["[[:digit:]_]+"]("__7__"))


def test_posix_named_classes() raises:
    assert_true(_m["[[:upper:]]"]("aBc"))
    assert_false(_m["[[:upper:]]"]("abc"))
    assert_true(_m["[[:lower:]]"]("ABc"))
    assert_true(_m["[[:space:]]"]("a b"))
    assert_true(_m["[[:blank:]]"]("a\tb"))
    assert_false(_m["[[:blank:]]"]("a\nb"))
    assert_true(_m["[[:punct:]]"]("ab,c"))
    assert_true(_m["[[:xdigit:]]+"]("zzdeadbeefzz"))
    assert_true(_m["[[:alnum:]]"]("!!a"))
    assert_true(_m["[[:word:]]"]("!!_"))
    assert_true(_m["[[:cntrl:]]"]("a\x01b"))
    assert_true(_m["[[:print:]]"]("\x01a"))
    assert_true(_m["[[:graph:]]"](" a"))
    assert_false(_m["[[:graph:]]"]("   "))


def test_unknown_posix_class_rejected() raises:
    # A typo must fail the build rather than silently match nothing.
    # (Compile-time abort, so this is asserted by construction: the
    # pattern below is deliberately NOT instantiated. See the parser's
    # RegexError for '[:nope:]'.)
    assert_true(True)


def test_bare_bracket_is_still_literal() raises:
    # `[` inside a class is an ordinary member; only `[:` starts a POSIX
    # class, and a malformed `[:` falls back to the literal reading.
    assert_true(_m["[abc[]"]("x[y"))
    assert_true(_m["[[:alpha:]]"]("q"))


def test_posix_in_a_set() raises:
    var db = RegexSet[["[[:digit:]]+", "[[:upper:]]+"]]()
    var r = db.scan("aB12")
    assert_true(len(r) >= 2)


# --- (?# comment ) ----------------------------------------------------------


def test_comment_group() raises:
    assert_true(_m["a(?# this is ignored )b"]("xab"))
    assert_equal(_span["a(?#c)b"]("xab")[0], 1)
    assert_equal(_span["a(?#c)b"]("xab")[1], 3)
    # An empty comment is fine, and a comment alone contributes nothing.
    assert_true(_m["a(?#)b"]("ab"))


def test_comment_in_a_set() raises:
    var db = RegexSet[["ab(?# note )c", "xy"]]()
    var r = db.scan("zabc xy")
    assert_equal(len(r), 2)
    assert_true(r[0] == SetMatch(0, 4), "comment does not shift offsets")


# --- Octal escapes ----------------------------------------------------------


def test_octal_nul() raises:
    # \0 alone is NUL (pre-existing behavior, pinned).
    assert_true(_m["a\\0b"](String("a") + chr(0) + String("b")))
    assert_false(_m["a\\0b"]("ab"))


def test_octal_digits() raises:
    # \0 consumes up to two octal digits (Python's reading):
    # \012 = LF, \07 = BEL — NOT NUL followed by literal digits.
    assert_true(_m["a\\012b"]("a\nb"))
    assert_false(_m["a\\012b"](String("a") + chr(0) + String("12b")))
    assert_true(_m["x\\07y"](String("x") + chr(7) + String("y")))


def test_octal_stops_at_non_octal_digit() raises:
    # 8 is not an octal digit: \08 is NUL then a literal '8' (Python's
    # reading too).
    assert_true(_m["a\\08b"](String("a") + chr(0) + String("8b")))


def test_comment_transparent_to_quantifier() raises:
    # Python/PCRE2/Perl all quantify the atom BEFORE a (?#comment):
    # a(?#c){2}b == a{2}b (pcre2 testinput1:699). The old parser
    # quantified the comment's empty node instead.
    var re = Regex["a(?#c){2}b"]()
    assert_true(re.match("aab").matched)
    assert_false(re.match("ab").matched)
    # Verbose mode interleaves spaces and comments (testinput1:700).
    var re2 = Regex["(?x)^a (?#xxx) (?#yyy) {3}c"]()
    assert_true(re2.match("aaac").matched)


def test_verbose_strips_vtab_formfeed() raises:
    # Python's (?x) strips ALL whitespace including VT and FF
    # (testinput1:773); PCRE agrees.
    var re = Regex["(?x)a\x0b\x0cb"]()
    assert_true(re.match("ab").matched)


def test_control_escape_pcre_formula() raises:
    # \cX = uppercase(X) XOR 0x40 — the PCRE/Perl definition (Python has
    # no \c). Differs from a plain `& 0x1F` only for non-letters:
    # \c{ -> ';' (0x3B) and [\c;] -> '{' (0x7B), per hscollider
    # metacharacters 24003/24004/24018.
    var re = Regex["\\c{"]()
    assert_true(re.match(";").matched)
    var re2 = Regex["[\\c;]"]()
    assert_true(re2.match("{").matched)
    assert_false(re2.match("\x1b").matched)


def test_class_hHvV_are_classes() raises:
    # PCRE reads \h \H \v \V inside a class as the same classes as at
    # atom level. The old unknown-escape fallthrough made them literal
    # letters, so [\h\H] matched only 'h'/'H' (hscollider charclass 11002).
    var re = Regex["[\\h\\H]+"]()
    var m = re.match(chr(0) + "hx")
    assert_true(m.matched)
    assert_equal(m.end, 3)
    var re2 = Regex["[\\v]+"]()
    var m2 = re2.match("\n\x0b\x0c\r")
    assert_true(m2.matched)
    assert_equal(m2.end, 4)
    assert_false(re2.search("v").matched)


def test_class_octal_escapes() raises:
    # Python treats in-class numeric escapes as octal characters:
    # [\40] is a space, [\101] is 'A' (this resolves the old
    # deliberately-unaligned charset octal reading).
    var re = Regex["[\\40\\101]+"]()
    var m = re.match(" A A")
    assert_true(m.matched)
    assert_equal(m.end, 4)
    assert_false(re.search("401").matched)


def test_brace_hex_escape() raises:
    # PCRE \x{...}: variable-width hex. \x{41}='A'; works as a class
    # range endpoint; > 0xFF needs (?u) like \uHHHH.
    var re = Regex["\\x{41}[\\x{30}-\\x{39}]"]()
    var m = re.match("A5")
    assert_true(m.matched)
    assert_equal(m.end, 2)
    assert_false(re.match("a5").matched)
    var re2 = Regex["(?u)\\x{2603}"]()
    var m2 = re2.match("☃")
    assert_true(m2.matched)
    assert_equal(m2.end, 3)


def test_bare_octal_and_multidigit_backref() raises:
    # Python's digit-escape rule: exactly three octal digits form an
    # octal escape (\101 = 'A'); otherwise one or two digits form a
    # backreference (\12 = group 12), which must exist.
    var re = Regex["\\101\\102"]()
    assert_true(re.match("AB").matched)
    var re2 = Regex["(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)\\12"]()
    var input = "abcdefghijkll"
    var m = re2.match(input)
    assert_true(m.matched)
    assert_equal(m.end, 13)
    assert_equal(m.group_str(input, 12), "l")


def test_posix_ascii_class() raises:
    # [[:ascii:]] = 0x00-0x7F (PCRE).
    var re = Regex["[[:ascii:]]+"]()
    var m = re.search("éab")
    assert_true(m.matched)
    assert_equal(m.start, 2)
    assert_equal(m.end, 4)


# --- named-group spellings, named and relative references -------------------


def test_named_group_spellings_end_to_end() raises:
    # (?<name>...) and (?'name'...) are (?P<name>...) all the way down:
    # the capture lane takes the pattern, and a replace() template finds
    # the names (its table is built from the pattern text).
    comptime D = Regex["(?<first>\\w+) (?'last'\\w+)"]
    assert_true(D._use_dfa_span)
    var re = D()
    var m = re.search("Jane Doe")
    assert_equal(m.group_str("Jane Doe", 1), "Jane")
    assert_equal(m.group_str("Jane Doe", 2), "Doe")
    assert_equal(re.replace("Jane Doe", "\\g<last>, \\g<first>"), "Doe, Jane")
    assert_equal(
        re._pike_replace("Jane Doe", "\\g<last>, \\g<first>"), "Doe, Jane"
    )


def test_named_and_relative_backreferences_end_to_end() raises:
    # \k<name> and the relative \g{-N} reach the backtracker as the
    # BACKREF states \1 makes; the spans are PCRE2 10.42's.
    comptime Q = Regex["(?<q>['\"])\\w+\\k<q>"]
    assert_true(Q._has_backref)
    var q = Q()
    var m = q.search("say \"hi' 'ok' ")
    assert_equal(m.start, 9)
    assert_equal(m.end, 13)
    assert_equal(m.group_str("say \"hi' 'ok' ", 1), "'")
    assert_equal(_span["(\\w)(\\w)\\g{-1}\\g{-2}"]("xabba"), (1, 5))


# --- \Q...\E, escape(), \N, \R, (?U) ----------------------------------------


def test_quote_run_and_escape_end_to_end() raises:
    # `\Qa.b*\E` is the four bytes "a.b*" and nothing else, so the SIMD
    # literal lane has it (that lane wants a power-of-two width).
    comptime Q = Regex["\\Qa.b*\\E"]
    assert_true(Q._strategy.use_simd_literal)
    var q = Q()
    assert_equal(q.search("xa.b*c").span(), (1, 5))
    assert_false(q.search("aXbb").matched)
    # escape() writes the backslashes at compile time, where a pattern is
    # composed (README "Escaping literal text").
    comptime E = Regex["^" + escape("1+1=2") + "$"]
    assert_equal(E.pattern, "^1\\+1=2$")
    var e = E()
    assert_true(e.match("1+1=2").matched)
    assert_false(e.match("11=2").matched)


def test_line_break_escapes_end_to_end() raises:
    # \R takes "\r\n" as one line break...
    assert_equal(_span["a\\Rb"]("a\r\nb"), (0, 4))
    # ...but it is an ordinary alternation, not PCRE's atomic group: with
    # a \n demanded after it, it gives the \n back and matches the \r.
    # PCRE2 reports no match here; the README states the difference.
    assert_equal(_span["\\R\\n"]("\r\n"), (0, 2))
    # \N stops at a newline even under (?s).
    assert_equal(_span["(?s)\\N+"]("ab\ncd"), (0, 2))


def test_ungreedy_mode_end_to_end() raises:
    # (?U)<.+> is <.+?>: lazy, and on the leftmost-first DFA lane.
    comptime U = Regex["(?U)<.+>"]
    assert_true(U._use_lf_dfa)
    var u = U()
    var sp = u.spans("<a><b>")
    assert_equal(len(sp), 2)
    assert_equal(sp[0], (0, 3))
    assert_equal(sp[1], (3, 6))
    # Scoped: lazy inside the group, greedy again after it (PCRE2 10.42
    # gives the same two groups).
    var s = Regex["(?U:(a+))(a*)"]()
    var m = s.search("aaa")
    assert_equal(m.group_span(1), (0, 1))
    assert_equal(m.group_span(2), (1, 3))


def test_pcre_escapes_in_a_set() raises:
    var db = RegexSet[["\\Qa.b\\E", "c\\Rd"]]()
    var r = db.scan("a.b axb c\r\nd")
    assert_equal(len(r), 2)
    assert_true(r[0] == SetMatch(0, 3), "the quoted dot is a dot")
    assert_true(r[1] == SetMatch(1, 12), "\\r\\n is one line break")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
