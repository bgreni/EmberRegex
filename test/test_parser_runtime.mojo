"""Runtime parser tests: exact AST shapes and error messages.

Every test here calls `parse(pattern)` (or `Parser(bytes).parse()`) at
RUNTIME, so a new pattern costs no comptime elaboration — the whole file
pays the one-off cost of compiling the parser once. The comptime
`Regex[...]` tests elsewhere pin matching behaviour; these pin the parser
itself: node kinds, quantifier bounds, group numbering, flag bits, class
membership, and the exact `RegexError` text (message AND position) each
malformed pattern produces.

Shape reminder: a bare flag group `(?i)` leaves an empty CONCAT
placeholder node behind, so `(?i)X` parses as `CONCAT[CONCAT[], X]`
(`_after_flags`), while the `(*UTF8)` verb is consumed before parsing and
leaves no node.
"""

from emberregex.ast import AST, ASTNodeKind, AstAnchor
from emberregex.charset import CharSet
from emberregex.escape import escape, escape_into
from emberregex.flags import RegexFlags
from emberregex.parser import parse, Parser
from std.testing import assert_equal, assert_false, assert_true, TestSuite


# --- helpers ---------------------------------------------------------------


def _err(pattern: String) -> String:
    """The message `parse` raises for `pattern`; "" when it parses."""
    try:
        _ = parse(pattern)
    except e:
        return String(e)
    return ""


def _err_bytes(raw: List[UInt8]) -> String:
    """Same as `_err` for a raw byte pattern (invalid UTF-8 allowed —
    `String(unsafe_from_utf8=...)` asserts validity under ASSERT=all)."""
    try:
        var p = Parser(Span(raw))
        _ = p.parse()
    except e:
        return String(e)
    return ""


def _bytes(prefix: String, extra: List[UInt8]) -> List[UInt8]:
    var raw = List[UInt8]()
    for b in prefix.as_bytes():
        raw.append(b)
    for b in extra:
        raw.append(b)
    return raw^


def _kind(ast: AST, idx: Int) -> ASTNodeKind:
    return ast.nodes[idx].kind


def _child(ast: AST, idx: Int, i: Int) -> Int:
    return ast.nodes[idx].children[i]


def _nchildren(ast: AST, idx: Int) -> Int:
    return len(ast.nodes[idx].children)


def _lit(ast: AST, idx: Int) raises -> Int:
    """Code point of a LITERAL node; fails when the node is not one."""
    assert_equal(ast.nodes[idx].kind, ASTNodeKind.literal)
    return Int(ast.nodes[idx].char_value)


def _literals(ast: AST, idx: Int, skip: Int = 0) raises -> String:
    """The code points of a lone LITERAL or a CONCAT of LITERALs as a
    string, skipping the first `skip` children of the CONCAT."""
    ref node = ast.nodes[idx]
    if node.kind == ASTNodeKind.literal:
        return chr(Int(node.char_value))
    assert_equal(node.kind, ASTNodeKind.concat)
    var out = String("")
    for i in range(skip, len(node.children)):
        out += chr(_lit(ast, node.children[i]))
    return out


def _after_flags(ast: AST) raises -> Int:
    """The single construct following a leading bare flag group:
    `(?i)X` is CONCAT[CONCAT[], X]."""
    ref root = ast.nodes[ast.root]
    assert_equal(root.kind, ASTNodeKind.concat)
    assert_equal(len(root.children), 2)
    ref placeholder = ast.nodes[root.children[0]]
    assert_equal(placeholder.kind, ASTNodeKind.concat)
    assert_equal(len(placeholder.children), 0)
    return root.children[1]


def _assert_quant(
    ast: AST, idx: Int, lo: Int, hi: Int, greedy: Bool = True
) raises:
    ref node = ast.nodes[idx]
    assert_equal(node.kind, ASTNodeKind.quantifier)
    assert_equal(node.quantifier_min, lo)
    assert_equal(node.quantifier_max, hi)
    assert_equal(node.greedy, greedy)
    assert_equal(len(node.children), 1)


def _has(ast: AST, idx: Int, ch: Int) raises -> Bool:
    """Membership of `ch` in the charset of CHAR_CLASS node `idx`."""
    assert_equal(ast.nodes[idx].kind, ASTNodeKind.char_class)
    return ast.charsets[ast.nodes[idx].charset_index].contains(UInt32(ch))


def _nranges(ast: AST, idx: Int) raises -> Int:
    assert_equal(ast.nodes[idx].kind, ASTNodeKind.char_class)
    return len(ast.charsets[ast.nodes[idx].charset_index].ranges)


def _assert_class(
    ast: AST, idx: Int, inside: List[Int], outside: List[Int]
) raises:
    for ch in inside:
        assert_true(_has(ast, idx, ch), "expected member " + String(ch))
    for ch in outside:
        assert_false(_has(ast, idx, ch), "unexpected member " + String(ch))


# --- repetition ------------------------------------------------------------


def test_parse_repetition_bounds() raises:
    # Every accepted brace form, incl. the missing-lower-bound ones that
    # read as 0 (Python 3.13 / PCRE2 10.43 / Perl 5.34 semantics).
    var a = parse("a{3}")
    _assert_quant(a, a.root, 3, 3)
    assert_equal(_lit(a, _child(a, a.root, 0)), 97)
    a = parse("a{2,}")
    _assert_quant(a, a.root, 2, -1)
    a = parse("a{2,5}")
    _assert_quant(a, a.root, 2, 5)
    a = parse("a{,4}")
    _assert_quant(a, a.root, 0, 4)
    a = parse("a{,}")
    _assert_quant(a, a.root, 0, -1)
    a = parse("a{2,5}?")
    _assert_quant(a, a.root, 2, 5, greedy=False)
    a = parse("a{12,345}")
    _assert_quant(a, a.root, 12, 345)
    assert_equal(
        _err("a{5,3}"),
        "RegexError at position 1: Invalid repetition: min (5) > max (3)",
    )


def test_parse_repetition_literal_fallbacks() raises:
    # A brace that is not a valid repetition restores the position and
    # the braces (and whatever followed) stay literal text.
    def lits(pattern: String) raises -> String:
        var a = parse(pattern)
        return _literals(a, a.root)

    assert_equal(lits("a{"), "a{")
    assert_equal(lits("a{5"), "a{5")
    assert_equal(lits("a{}"), "a{}")
    assert_equal(lits("a{5,"), "a{5,")
    assert_equal(lits("a{5,x}"), "a{5,x}")
    assert_equal(lits("a{5x}"), "a{5x}")
    assert_equal(lits("a{2,5x"), "a{2,5x")
    assert_equal(lits("a{x}"), "a{x}")
    # With nothing to repeat a well-formed brace is text too, and a bare
    # flag group in front does not change that (`(?i){2}` used to repeat
    # the flag group's empty node and match the empty string).
    assert_equal(lits("{2}"), "{2}")
    var fl = parse("(?i){2}")
    assert_equal(_literals(fl, fl.root, 1), "{2}")


def test_parse_quantifier_without_operand() raises:
    assert_equal(
        _err("*a"),
        "RegexError at position 0: Quantifier without preceding element",
    )
    assert_equal(
        _err("a|+"),
        "RegexError at position 2: Quantifier without preceding element",
    )
    assert_equal(
        _err("(+)"),
        "RegexError at position 1: Quantifier without preceding element",
    )
    # A brace repetition after a quantifier is a second quantifier as
    # well. It used to compile as literal text: `a{2}{3}` matched "aa{3}".
    assert_equal(
        _err("a{2}{3}"),
        "RegexError at position 4: Quantifier without preceding element",
    )
    assert_equal(
        _err("a+?{2,}"),
        "RegexError at position 3: Quantifier without preceding element",
    )
    # Braces that are not a repetition stay literal after a quantifier too.
    assert_equal(_err("a+{x}"), "")
    # Verbose whitespace and a comment are transparent between the two,
    # as they are between an atom and its quantifier: `(?x)a+ {3}` used
    # to compile as `a+` followed by the text "{3}".
    assert_equal(
        _err("(?x)a+ {3}"),
        "RegexError at position 7: Quantifier without preceding element",
    )
    assert_equal(
        _err("a+?(?#c){3}"),
        "RegexError at position 8: Quantifier without preceding element",
    )
    assert_equal(_err("(?x)a+ {x}"), "")
    # A comment or a bare flag group at the head of a branch is not an
    # operand either: both used to be repeated as an empty node.
    assert_equal(
        _err("(?i)*a"),
        "RegexError at position 4: Quantifier without preceding element",
    )
    assert_equal(
        _err("a|(?#c)+"),
        "RegexError at position 7: Quantifier without preceding element",
    )
    # But a GROUP that ends in one is an operand like any other: the flag
    # leaked out, and `(?:a|(?#c)){2}` read as the group and a text "{2}".
    assert_equal(_err("(a|(?#c))*"), "")
    var g = parse("(?:a|(?#c)){2}")
    assert_equal(_kind(g, g.root), ASTNodeKind.quantifier)
    # A count past Int wrapped: `a{2**64 + 1}` compiled as `a{1}`.
    for count in ["{18446744073709551617}", "{4294967295,}", "{1,99999999999}"]:
        assert_equal(
            _err("a" + String(count)),
            "RegexError at position 1: The repetition number is too large",
        )


def test_parse_alternation_dot_and_simple_quantifiers() raises:
    var a = parse("a|bc|")
    assert_equal(_kind(a, a.root), ASTNodeKind.alternation)
    assert_equal(_nchildren(a, a.root), 3)
    assert_equal(_lit(a, _child(a, a.root, 0)), 97)
    assert_equal(_literals(a, _child(a, a.root, 1)), "bc")
    # An empty alternative is an empty CONCAT.
    assert_equal(_kind(a, _child(a, a.root, 2)), ASTNodeKind.concat)
    assert_equal(_nchildren(a, _child(a, a.root, 2)), 0)
    a = parse(".")
    assert_equal(_kind(a, a.root), ASTNodeKind.dot)
    a = parse("a*")
    _assert_quant(a, a.root, 0, -1)
    a = parse("a+?")
    _assert_quant(a, a.root, 1, -1, greedy=False)
    a = parse("a??")
    _assert_quant(a, a.root, 0, 1, greedy=False)


# --- escapes ---------------------------------------------------------------


def test_parse_hex_escapes() raises:
    assert_equal(_lit(parse("\\x41"), 0), 0x41)
    assert_equal(_lit(parse("\\x4F"), 0), 0x4F)  # uppercase digit
    assert_equal(_lit(parse("\\x{41}"), 0), 0x41)
    assert_equal(_lit(parse("\\x{4a}\\x{4A}"), 0), 0x4A)  # both cases
    assert_equal(_lit(parse("\\x{7f}"), 0), 0x7F)
    assert_equal(_lit(parse("\\xe9"), 0), 0xE9)  # two digits: a byte
    var u = parse("(?u)\\x{3b1}")
    assert_equal(_lit(u, _after_flags(u)), 0x3B1)
    var c = parse("[\\x41\\x{42}]")
    _assert_class(c, c.root, [0x41, 0x42], [0x40, 0x43])
    var uc = parse("(?u)[\\x{3b1}]")
    assert_true(_has(uc, _after_flags(uc), 0x3B1))
    assert_false(_has(uc, _after_flags(uc), 0x3B2))


def test_parse_hex_escape_errors() raises:
    assert_equal(_err("\\x4"), "RegexError at position 3: Expected hex digit")
    assert_equal(
        _err("\\xZZ"), "RegexError at position 2: Invalid hex digit 'Z'"
    )
    assert_equal(
        _err("\\x{4g}"),
        "RegexError at position 4: Invalid hex digit in \\x{...}",
    )
    assert_equal(
        _err("\\x{1234567}"),
        "RegexError at position 10: \\x{...} escape too long",
    )
    assert_equal(
        _err("\\x{}"), "RegexError at position 3: Empty \\x{...} escape"
    )
    assert_equal(
        _err("\\x{110000}"),
        "RegexError at position 9: \\x{...} value above U+10FFFF",
    )
    assert_equal(
        _err("(?u)a\\x{d800}"),
        "RegexError at position 5: Escape is not a Unicode scalar value",
    )
    assert_equal(
        _err("[\\x4]"), "RegexError at position 4: Invalid hex digit ']'"
    )


def test_parse_unicode_escapes() raises:
    assert_equal(_lit(parse("\\u0041"), 0), 0x41)
    assert_equal(_lit(parse("\\U00000041"), 0), 0x41)
    var u = parse("(?u)\\u0100")
    assert_equal(_lit(u, _after_flags(u)), 0x100)
    var big = parse("(?u)\\U0001F600")
    assert_equal(_lit(big, _after_flags(big)), 0x1F600)
    var c = parse("[\\u0041\\U00000042]")
    _assert_class(c, c.root, [0x41, 0x42], [0x43])
    var uc = parse("(?u)[\\u0100\\U0001F600]")
    _assert_class(uc, _after_flags(uc), [0x100, 0x1F600], [0x101, 0x1F601])
    # A byte-mode class has no room for a character of several bytes
    # (outside a class it is one: test_nfa_runtime). `\\xe9` is a byte.
    for p in [
        "a[b\\u0080]",
        "a[b\\U00000100]",
        "a[b\\x{e9}]",
        "a[b\\u{e9}]",
        "a[b\\o{351}]",
        "a[b-\\x{e9}]",
    ]:
        assert_equal(
            _err(p),
            (
                "RegexError at position "
                + String(4 if "-" in p else 3)
                + ": Code point > U+007F in a class needs UTF-8 mode —"
                " prefix the pattern with (?u) or (*UTF8), or write a byte"
                " as \\xHH"
            ),
        )
    for p in ["\\ud800", "[\\udfff]", "\\U00110000", "(?u)[\\U00110000]"]:
        assert_true("Escape is not a Unicode scalar value" in _err(p), p)
    assert_equal(_err("\\u004"), "RegexError at position 5: Expected hex digit")


def test_parse_control_escapes() raises:
    # PCRE/Perl formula: uppercase the letter, then XOR 0x40 — so \c{ is
    # ';' and \c; is '{', where the & 0x1F reading would differ.
    assert_equal(_lit(parse("\\ca"), 0), 1)
    assert_equal(_lit(parse("\\cA"), 0), 1)
    assert_equal(_lit(parse("\\cz"), 0), 26)
    assert_equal(_lit(parse("\\c{"), 0), 0x3B)
    assert_equal(_lit(parse("\\c;"), 0), 0x7B)
    var c = parse("[\\ca\\c{]")
    _assert_class(c, c.root, [1, 0x3B], [0x41, 0x7B])
    assert_equal(
        _err("\\c"), "RegexError at position 1: Expected character after \\c"
    )
    assert_equal(
        _err("[\\c"), "RegexError at position 2: Expected character after \\c"
    )


def test_parse_octal_escapes() raises:
    # Atom level, Python's reading: \0 plus up to two octal digits; a
    # non-octal digit stops the parse (\08 is NUL then '8'); exactly
    # three digits starting 1-7 form an octal character (\101 is 'A').
    assert_equal(_lit(parse("\\0"), 0), 0)
    assert_equal(_lit(parse("\\07"), 0), 7)
    assert_equal(_lit(parse("\\012"), 0), 10)
    var a = parse("\\08")
    assert_equal(_nchildren(a, a.root), 2)
    assert_equal(_lit(a, _child(a, a.root, 0)), 0)
    assert_equal(_lit(a, _child(a, a.root, 1)), 56)
    a = parse("\\0123")
    assert_equal(_nchildren(a, a.root), 2)
    assert_equal(_lit(a, _child(a, a.root, 0)), 10)
    assert_equal(_lit(a, _child(a, a.root, 1)), 51)
    assert_equal(_lit(parse("\\101"), 0), 65)
    assert_equal(_lit(parse("\\377"), 0), 255)
    assert_equal(
        _err("\\400"), "RegexError at position 0: Octal escape outside 0-\\377"
    )
    # In a class every numeric escape is octal: [\101] is 'A', [\40] is
    # ' ', [\012] is LF; \8 and \9 are not octal digits and are rejected.
    var c = parse("[\\101\\40\\012\\7\\0]")
    _assert_class(c, c.root, [65, 32, 10, 7, 0], [49, 52, 56])
    assert_equal(_nranges(c, c.root), 5)
    assert_equal(
        _err("[\\400]"),
        (
            "RegexError at position 4: Octal escape outside 0-\\377 in"
            " character class"
        ),
    )
    assert_equal(
        _err("[\\8]"),
        (
            "RegexError at position 1: Invalid escape sequence '\\8' in"
            " character class"
        ),
    )


def test_parse_backreferences() raises:
    # Two-digit backreferences consume both digits (\12 is group 12, never
    # group 1 + '2'), so they need that many groups to exist.
    var a = parse("(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)\\12")
    assert_equal(a.group_count, 12)
    assert_equal(_nchildren(a, a.root), 13)
    var br = _child(a, a.root, 12)
    assert_equal(_kind(a, br), ASTNodeKind.backreference)
    assert_equal(a.nodes[br].group_index, 12)
    assert_equal(
        _err("(a)\\18"),
        (
            "RegexError at position 4: Invalid backreference \\18: group"
            " does not exist"
        ),
    )
    # \g<N> and \g<name>
    a = parse("(a)\\g<1>")
    br = _child(a, a.root, 1)
    assert_equal(_kind(a, br), ASTNodeKind.backreference)
    assert_equal(a.nodes[br].group_index, 1)
    a = parse("(?P<first>a)(?P<second>b)\\g<second>\\g<first>")
    assert_equal(a.group_count, 2)
    assert_equal(a.group_names.find("first"), 1)
    assert_equal(a.group_names.find("second"), 2)
    assert_equal(a.nodes[_child(a, a.root, 2)].group_index, 2)
    assert_equal(a.nodes[_child(a, a.root, 3)].group_index, 1)
    assert_equal(
        _err("(a)\\g<nope>"),
        "RegexError at position 6: Unknown group name 'nope' in \\g<>",
    )
    assert_equal(_err("(a)\\g<1"), "RegexError at position 7: Expected '>'")
    assert_equal(
        _err("(a)\\g<2>"),
        (
            "RegexError at position 7: Invalid backreference \\g<2>: group"
            " does not exist"
        ),
    )
    assert_equal(
        _err("(a)\\g<0>"),
        (
            "RegexError at position 7: Invalid backreference \\g<0>: group"
            " does not exist"
        ),
    )


def _backref(pattern: String, child: Int) raises -> Int:
    """Group index of the BACKREFERENCE that is child `child` of the
    root CONCAT."""
    var a = parse(pattern)
    var br = _child(a, a.root, child)
    assert_equal(_kind(a, br), ASTNodeKind.backreference)
    return a.nodes[br].group_index


def test_parse_named_group_spellings() raises:
    # (?<name>...) and (?'name'...) are (?P<name>...): same GROUP node,
    # same name table, one numbering.
    var a = parse("(?<y>a)(?'m'b)(?P<d>c)")
    assert_equal(a.group_count, 3)
    assert_equal(a.group_names.find("y"), 1)
    assert_equal(a.group_names.find("m"), 2)
    assert_equal(a.group_names.find("d"), 3)
    for i in range(3):
        assert_equal(_kind(a, _child(a, a.root, i)), ASTNodeKind.group)
        assert_equal(a.nodes[_child(a, a.root, i)].group_index, i + 1)
    # `(?<=` / `(?<!` stay lookbehinds next to a `(?<name>` group.
    a = parse("(?<a>a)(?<=a)(?<!b)")
    assert_equal(a.group_count, 1)
    assert_equal(_kind(a, _child(a, a.root, 1)), ASTNodeKind.lookbehind)
    assert_false(a.nodes[_child(a, a.root, 1)].negated)
    assert_true(a.nodes[_child(a, a.root, 2)].negated)
    # One group per name across the three spellings.
    assert_equal(
        _err("(?<n>a)(?'n'b)"),
        "RegexError at position 10: Redefinition of group name 'n'",
    )
    assert_equal(_err("(?<>a)"), "RegexError at position 3: Empty group name")
    assert_equal(
        _err("(?<n-1>a)"), "RegexError at position 4: Invalid group name: '-'"
    )
    assert_equal(
        _err("(?'n>a)"), "RegexError at position 4: Invalid group name: '>'"
    )
    assert_equal(_err("(?<n"), "RegexError at position 4: Expected '>'")
    assert_equal(_err("(?'n"), "RegexError at position 4: Expected '''")


def test_parse_named_backreferences() raises:
    # (?P=name) (Python), \k<name> \k'name' \k{name} (PCRE / .NET / JS)
    # and \g{name} (PCRE) all lower to the BACKREFERENCE node \g<name>
    # makes; none of them opens a group.
    assert_equal(_backref("(?P<n>a)(?P=n)", 1), 1)
    assert_equal(_backref("(a)(?<n>b)\\k<n>", 2), 2)
    assert_equal(_backref("(a)(?'n'b)\\k'n'", 2), 2)
    assert_equal(_backref("(a)(?<n>b)\\k{n}", 2), 2)
    assert_equal(_backref("(a)(?<n>b)\\g{n}", 2), 2)
    assert_equal(parse("(?P<n>a)(?P=n)").group_count, 1)
    # The name must be defined to the left; the error carries the name
    # and its position.
    assert_equal(
        _err("(a)(?P=x)"),
        "RegexError at position 7: Unknown group name 'x' in (?P=...)",
    )
    assert_equal(
        _err("(a)\\k<x>"),
        "RegexError at position 6: Unknown group name 'x' in \\k<>",
    )
    assert_equal(
        _err("(a)\\k'x'"),
        "RegexError at position 6: Unknown group name 'x' in \\k''",
    )
    assert_equal(
        _err("(a)\\k{x}"),
        "RegexError at position 6: Unknown group name 'x' in \\k{}",
    )
    assert_equal(
        _err("(a)\\g{x}"),
        "RegexError at position 6: Unknown group name 'x' in \\g{}",
    )
    assert_equal(
        _err("\\k<n>(?<n>a)"),
        "RegexError at position 3: Unknown group name 'n' in \\k<>",
    )
    assert_equal(
        _err("(?<n>a)\\k"),
        "RegexError at position 9: Expected '<', a quote or '{' after \\k",
    )
    assert_equal(
        _err("(?<n>a)\\k<>"), "RegexError at position 10: Empty group name"
    )
    assert_equal(
        _err("(?<n>a)\\k<n"), "RegexError at position 11: Expected '>'"
    )
    assert_equal(
        _err("(?P<n>a)(?P=n"), "RegexError at position 13: Expected ')'"
    )


def test_parse_g_references() raises:
    # \g{N} and \gN are group N; a bare \g reads every digit (\g10 is
    # group 10), which is what the braces are for.
    assert_equal(_backref("(a)\\g{1}", 1), 1)
    assert_equal(_backref("(a)\\g1", 1), 1)
    var a = parse("(a)\\g{1}0")
    assert_equal(_nchildren(a, a.root), 3)
    assert_equal(_lit(a, _child(a, a.root, 2)), 48)
    assert_equal(_backref("(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)\\g10", 10), 10)
    # Relative: the Nth group OPENED to the left of the reference.
    assert_equal(_backref("(a)(b)\\g{-1}", 2), 2)
    assert_equal(_backref("(a)(b)\\g{-2}", 2), 1)
    assert_equal(_backref("(a)(b)\\g<-1>", 2), 2)
    assert_equal(_backref("(a)(b)\\g-2", 2), 1)
    # ...so a group that is still open counts: in `(a(b)\g{-1})` it is
    # group 2, and in `(a)(b\g{-1}?)` the enclosing group 2 itself.
    a = parse("(a(b)\\g{-1})")
    var inner = _child(a, a.root, 0)
    assert_equal(a.nodes[_child(a, inner, 2)].group_index, 2)
    a = parse("(a)(b\\g{-1}?)")
    inner = _child(a, _child(a, a.root, 1), 0)
    var q = _child(a, inner, 1)
    assert_equal(a.nodes[_child(a, q, 0)].group_index, 2)
    assert_equal(
        _err("(a)\\g{2}"),
        (
            "RegexError at position 7: Invalid backreference \\g{2}: group"
            " does not exist"
        ),
    )
    assert_equal(
        _err("(a)\\g{-2}"),
        (
            "RegexError at position 3: Invalid relative backreference"
            " \\g{-2}: 1 group(s) open to its left"
        ),
    )
    assert_equal(
        _err("\\g<-1>(a)"),
        (
            "RegexError at position 0: Invalid relative backreference"
            " \\g<-1>: 0 group(s) open to its left"
        ),
    )
    assert_equal(
        _err("(a)\\g{-0}"),
        (
            "RegexError at position 3: Invalid relative backreference"
            " \\g{-0}: 1 group(s) open to its left"
        ),
    )
    assert_equal(
        _err("(a)\\g"),
        (
            "RegexError at position 5: Expected '<', '{' or a group number"
            " after \\g"
        ),
    )
    assert_equal(
        _err("(a)\\g{-x}"),
        "RegexError at position 7: Expected a group number after '-' in \\g",
    )
    assert_equal(_err("(a)\\g{1"), "RegexError at position 7: Expected '}'")
    assert_equal(_err("(a)\\g{"), "RegexError at position 6: Empty group name")
    # PCRE's forward-relative \g{+N} is not supported.
    assert_equal(
        _err("(a)\\g{+1}"), "RegexError at position 6: Invalid group name: '+'"
    )


def test_parse_quote_runs() raises:
    # \Q...\E: every character up to \E is a LITERAL — metacharacters,
    # `|`, `)` and a backslash that is not \E included.
    var a = parse("\\Qa.b*(c|d)\\E")
    assert_equal(_literals(a, a.root), "a.b*(c|d)")
    a = parse("\\Q\\d\\E")
    assert_equal(_literals(a, a.root), "\\d")
    # Unterminated: the run goes to the end of the pattern.
    a = parse("x\\Q.*")
    assert_equal(_literals(a, a.root), "x.*")
    # A quantifier after \E repeats the LAST character of the run, and
    # an empty \Q\E is nothing at all: `a\Q\E+` is `a+` (PCRE).
    a = parse("\\Qab\\E+")
    assert_equal(_nchildren(a, a.root), 2)
    assert_equal(_lit(a, _child(a, a.root, 0)), 97)
    _assert_quant(a, _child(a, a.root, 1), 1, -1)
    a = parse("a\\Q\\E+")
    _assert_quant(a, a.root, 1, -1)
    a = parse("x\\Q\\Ey")
    assert_equal(_literals(a, a.root), "xy")
    # A \E that ends no run is ignored (PCRE).
    a = parse("a\\Eb")
    assert_equal(_literals(a, a.root), "ab")
    # Inside the run a `*` is a literal, after it a quantifier.
    a = parse("\\Q*\\E*")
    _assert_quant(a, a.root, 0, -1)
    assert_equal(_lit(a, _child(a, a.root, 0)), 42)
    # The run hides `|` and `)` from the grammar: one alternative here,
    # and a group that closes at the second `)`.
    a = parse("\\Qa|b\\E|c")
    assert_equal(_kind(a, a.root), ASTNodeKind.alternation)
    assert_equal(_nchildren(a, a.root), 2)
    assert_equal(_literals(a, _child(a, a.root, 0)), "a|b")
    a = parse("(\\Qa)\\E)")
    assert_equal(_kind(a, a.root), ASTNodeKind.group)
    assert_equal(_literals(a, _child(a, a.root, 0)), "a)")
    # (?x) skips nothing inside a run, and skips again after it.
    a = parse("(?x) a \\Q b#\\E c")
    assert_equal(_literals(a, a.root, 1), "a b#c")
    # ...also where the skipped space starts a branch.
    a = parse("(?x)a| \\Q +\\E")
    assert_equal(_kind(a, a.root), ASTNodeKind.alternation)
    assert_equal(_literals(a, _child(a, a.root, 1)), " +")
    # A second \Q inside the run is the two characters (PCRE).
    a = parse("\\Qa\\Qb\\E.")
    assert_equal(_nchildren(a, a.root), 5)
    assert_equal(_lit(a, _child(a, a.root, 1)), 92)
    assert_equal(_lit(a, _child(a, a.root, 2)), 81)
    assert_equal(_kind(a, _child(a, a.root, 4)), ASTNodeKind.dot)
    # UTF-8 mode: one LITERAL per codepoint.
    a = parse("(?u)\\Qé.\\E")
    assert_equal(_nchildren(a, a.root), 3)
    assert_equal(_lit(a, _child(a, a.root, 1)), 0xE9)
    assert_equal(
        _err("\\Q\\E+"),
        "RegexError at position 4: Quantifier without preceding element",
    )
    assert_equal(_err("(\\Qa)"), "RegexError at position 5: Expected ')'")


def test_parse_quote_runs_in_classes() raises:
    # Inside a run `-`, `]`, `^`, `[:` and a backslash are members.
    var a = parse("[\\Qa-z\\E]")
    _assert_class(a, a.root, [97, 45, 122], [98, 121])
    a = parse("[\\Q]^\\E]")
    _assert_class(a, a.root, [93, 94], [92, 81, 69])
    a = parse("[\\Q\\d\\E]")
    _assert_class(a, a.root, [92, 100], [48, 57])
    a = parse("[\\Q[:alpha:]\\E]")
    _assert_class(a, a.root, [91, 58, 97, 108, 93], [98, 122])
    # A `-` OUTSIDE the run still makes a range with a quoted endpoint.
    a = parse("[\\Qa\\E-z]")
    _assert_class(a, a.root, [97, 109, 122], [45])
    a = parse("[a-\\Qz\\E]")
    _assert_class(a, a.root, [97, 109, 122], [45])
    a = parse("[\\Qab\\E-d]")
    _assert_class(a, a.root, [97, 98, 99, 100], [45])
    # Marks are not members: `[a\Q\E]` is `[a]`, `[a\Eb]` is `[ab]`...
    a = parse("[a\\Q\\E]")
    _assert_class(a, a.root, [97], [81, 69, 92])
    a = parse("[a\\Eb]")
    _assert_class(a, a.root, [97, 98], [69, 92])
    a = parse("[a-\\Q\\E]")
    _assert_class(a, a.root, [97, 45], [98])
    # ...a stray `\E` does not break a range, a mark before `^` does not
    # hide the negation, and a quoted `]` starts a range (all PCRE).
    a = parse("[a\\E-z]")
    _assert_class(a, a.root, [97, 109, 122], [45])
    a = parse("[\\Q\\E^a]")
    assert_true(a.charsets[0].negated)
    _assert_class(a, a.root, [94, 98], [97])
    a = parse("[\\Q]\\E-a]")
    _assert_class(a, a.root, [93, 95, 97], [45, 98])
    a = parse("[\\w\\E\\s]")
    _assert_class(a, a.root, [97, 32], [45, 33])
    a = parse("(?u)[a\\Qé-\\E]")
    _assert_class(a, _after_flags(a), [97, 0xE9, 45], [0xC3, 0xA9])
    # (?V1) sets read the marks too: no operator inside a run.
    a = parse("(?V1)[\\Qa&&]\\E]")
    _assert_class(a, _after_flags(a), [97, 38, 93], [98])
    # ...so `[\Q\E]` is `[]`, whose `]` is a literal: unterminated.
    assert_equal(
        _err("[\\Q\\E]"),
        "RegexError at position 6: Unterminated character class",
    )
    assert_equal(
        _err("[\\Qab"), "RegexError at position 5: Unterminated character class"
    )


def test_parse_pcre_escapes() raises:
    # \N is the class [^\n], whatever (?s) says.
    var a = parse("\\N")
    _assert_class(a, a.root, [97, 13, 0, 255], [10])
    a = parse("(?s)\\N")
    _assert_class(a, _after_flags(a), [97, 13], [10])
    # \N{3} is \N three times; any other \N{...} is a named character,
    # which is refused by name.
    a = parse("\\N{3}")
    _assert_quant(a, a.root, 3, 3)
    assert_equal(
        _err("a\\N{U+41}"),
        (
            "RegexError at position 1: \\N{...} (a character by name or U+"
            " number) is not supported; write the code point as \\x{...}"
        ),
    )
    # \R is (?:\r\n|[\n\x0b\f\r]) with \r\n first: an ordinary
    # alternation (PCRE's is atomic).
    a = parse("\\R")
    assert_equal(_kind(a, a.root), ASTNodeKind.alternation)
    assert_equal(_nchildren(a, a.root), 2)
    assert_equal(_literals(a, _child(a, a.root, 0)), "\r\n")
    _assert_class(a, _child(a, a.root, 1), [10, 11, 12, 13], [9, 14, 0x85])
    # UTF-8 mode adds NEL and the two Unicode separators.
    a = parse("(?u)\\R")
    var line = _child(a, _after_flags(a), 1)
    ref rcs = a.charsets[a.nodes[line].charset_index]
    assert_equal(len(rcs.ranges), 3)
    assert_equal(Int(rcs.ranges[1].lo), 0x85)
    assert_equal(Int(rcs.ranges[2].lo), 0x2028)
    assert_equal(Int(rcs.ranges[2].hi), 0x2029)
    # \e is ESC, \o{...} a code point in octal, \u{...} one in hex.
    a = parse("\\e\\o{101}\\u{41}\\o{0}")
    assert_equal(_lit(a, _child(a, a.root, 0)), 27)
    assert_equal(_lit(a, _child(a, a.root, 1)), 65)
    assert_equal(_lit(a, _child(a, a.root, 2)), 65)
    assert_equal(_lit(a, _child(a, a.root, 3)), 0)
    a = parse("[\\e\\o{101}-\\u{43}]")
    _assert_class(a, a.root, [27, 65, 66, 67], [68, 101])
    a = parse("(?u)\\u{1F600}\\o{20254}")
    assert_equal(_lit(a, _child(a, a.root, 1)), 0x1F600)
    assert_equal(_lit(a, _child(a, a.root, 2)), 0x20AC)
    assert_equal(
        _err("\\o{}"), "RegexError at position 3: Empty \\o{...} escape"
    )
    assert_equal(
        _err("\\o{8}"),
        "RegexError at position 3: Invalid octal digit in \\o{...}",
    )
    assert_equal(_err("\\o101"), "RegexError at position 2: Expected '{'")
    assert_equal(
        _err("\\o{7777777}"),
        "RegexError at position 9: \\o{...} value above U+10FFFF",
    )
    assert_equal(
        _err("\\u{}"), "RegexError at position 3: Empty \\u{...} escape"
    )
    assert_equal(
        _err("\\u{4g}"),
        "RegexError at position 4: Invalid hex digit in \\u{...}",
    )
    assert_equal(
        _err("\\u{110000}"),
        "RegexError at position 9: \\u{...} value above U+10FFFF",
    )
    # \N and \R are not class members (PCRE refuses them there too).
    assert_equal(
        _err("[\\N]"),
        (
            "RegexError at position 1: Invalid escape sequence '\\N' in"
            " character class"
        ),
    )
    assert_equal(
        _err("[\\R]"),
        (
            "RegexError at position 1: Invalid escape sequence '\\R' in"
            " character class"
        ),
    )


def test_parse_ungreedy_and_ascii_flags() raises:
    # (?U) swaps the readings: a bare quantifier is lazy, `?` makes it
    # greedy. It is a parser switch — no flag bit, no node.
    var a = parse("(?U)a+")
    assert_equal(a.flags.value, 0)
    _assert_quant(a, _after_flags(a), 1, -1, False)
    a = parse("(?U)a+?")
    _assert_quant(a, _after_flags(a), 1, -1, True)
    a = parse("(?U)a{2,5}b*?")
    _assert_quant(a, _child(a, a.root, 1), 2, 5, False)
    _assert_quant(a, _child(a, a.root, 2), 0, -1, True)
    # Scoped: on inside the group, back to what it was after it.
    a = parse("(?U:a+)b+")
    assert_equal(_kind(a, _child(a, a.root, 0)), ASTNodeKind.scoped_flags)
    _assert_quant(a, _child(a, _child(a, a.root, 0), 0), 1, -1, False)
    _assert_quant(a, _child(a, a.root, 1), 1, -1, True)
    a = parse("(?U)(?-U:a+)b+")
    _assert_quant(a, _child(a, _child(a, a.root, 1), 0), 1, -1, True)
    _assert_quant(a, _child(a, a.root, 2), 1, -1, False)
    # It combines with the flags that have a bit.
    a = parse("(?iU)a*")
    assert_equal(a.flags.value, RegexFlags.IGNORECASE)
    _assert_quant(a, _after_flags(a), 0, -1, False)
    # (?a), Python's ASCII flag, is accepted and changes nothing.
    a = parse("(?a)\\w")
    assert_equal(a.flags.value, 0)
    _assert_class(a, _after_flags(a), [97, 95, 48], [0xE9])
    a = parse("(?ai)x")
    assert_equal(a.flags.value, RegexFlags.IGNORECASE)
    a = parse("(?a:x)")
    assert_equal(_kind(a, a.root), ASTNodeKind.scoped_flags)
    assert_equal(
        _err("(?-a)\\w"),
        (
            "RegexError at position 3: (?-a) is not supported: \\d \\w \\s"
            " are ASCII unless the pattern starts with (*UCP)(*UTF8);"
            " \\p{...} names one Unicode class"
        ),
    )
    # Behind content it holds to the end of the group it stands in.
    a = parse("(b+(?U)a+|b+)a+")
    var arms = _child(a, _child(a, a.root, 0), 0)
    _assert_quant(a, _child(a, _child(a, arms, 0), 0), 1, -1, True)
    _assert_quant(a, _child(a, _child(a, arms, 0), 1), 1, -1, False)
    _assert_quant(a, _child(a, arms, 1), 1, -1, False)
    _assert_quant(a, _child(a, a.root, 1), 1, -1, True)


def test_escape_round_trips_every_byte() raises:
    # escape() quotes exactly Python 3.7+ re.escape's characters...
    assert_equal(
        escape("()[]{}?*+-|^$\\.&~# \t\n\r\x0b\x0c"),
        (
            "\\(\\)\\[\\]\\{\\}\\?\\*\\+\\-\\|\\^\\$\\\\\\.\\&\\~\\#\\"
            " \\\t\\\n\\\r\\\x0b\\\x0c"
        ),
    )
    assert_equal(escape("aZ09_!\"%',/:;<=>@`é"), "aZ09_!\"%',/:;<=>@`é")
    assert_equal(escape(""), "")
    # ...and each of the 256 byte values, escaped, parses back to one
    # LITERAL of that value: bare, under (?x) (which would skip the
    # whitespace and `#`), and as the only member of a class.
    var escaped = 0
    for b in range(256):
        var one = List[UInt8]()
        one.append(UInt8(b))
        var out = List[UInt8]()
        escape_into(Span(one), out)
        if len(out) == 2:
            assert_equal(Int(out[0]), 92)
            escaped += 1
        else:
            assert_equal(len(out), 1)
        assert_equal(Int(out[len(out) - 1]), b)
        var bare = Parser(Span(out))
        var a = bare.parse()
        assert_equal(len(a.nodes), 1)
        assert_equal(_lit(a, a.root), b)
        var vp = Parser(Span(_bytes("(?x)", out)))
        var v = vp.parse()
        assert_equal(_lit(v, _after_flags(v)), b)
        var member = _bytes("[", out)
        member.append(93)
        var cp = Parser(Span(member))
        var c = cp.parse()
        ref cs = c.charsets[c.nodes[c.root].charset_index]
        for other in range(256):
            assert_equal(cs.contains(UInt32(other)), other == b)
    assert_equal(escaped, 24)


def test_parse_atomic_groups_and_possessive_quantifiers() raises:
    # `X*+` is `(?>X*)`: an ATOMIC node around the greedy quantifier.
    var rows: List[Tuple[String, Int, Int]] = [
        ("a*+", 0, -1),
        ("a++", 1, -1),
        ("a?+", 0, 1),
        ("a{2}+", 2, 2),
        ("a{2,}+", 2, -1),
        ("a{,3}+", 0, 3),
        ("a{1,3}+", 1, 3),
        ("(?>a+)", 1, -1),
    ]
    for r in rows:
        var a = parse(r[0])
        assert_true(a.has_atomic, r[0])
        assert_equal(_kind(a, a.root), ASTNodeKind.atomic)
        _assert_quant(a, _child(a, a.root, 0), r[1], r[2])
        assert_true(a.nodes[_child(a, a.root, 0)].greedy, r[0])
    # (?U) swaps greedy and lazy; possessive stays what it is (PCRE).
    var u = parse("(?U)a++")
    var body = _child(u, _after_flags(u), 0)
    assert_true(u.nodes[body].greedy)
    # A brace that is no repetition is text, and the `+` repeats its `}`.
    assert_false(parse("a{x}+").has_atomic)
    assert_false(parse("a+").has_atomic)

    # The `+` must follow the quantifier at once, and nothing may repeat
    # a repeat (Python: "multiple repeat").
    for p in ["a++?", "a+++", "a+?+", "(?x)a+ +", "a{2}++", "a{2}+?+"]:
        assert_true(
            "Quantifier without preceding element" in _err(p), String(p)
        )
    assert_true("Quantifier without preceding element" in _err("a++{2}"))
    assert_true("Expected ')'" in _err("(?>a"))


def test_parse_conditionals() raises:
    # By number, by name, and PCRE's two delimited names; a number may name
    # a group that opens later (Python: `(?(1)b|c)(a)` compiles).
    var spellings: List[String] = [
        "(?P<g>a)?(?(1)b|c)",
        "(?P<g>a)?(?(g)b|c)",
        "(?P<g>a)?(?(<g>)b|c)",
        "(?P<g>a)?(?('g')b|c)",
        "(?(1)b|c)(a)",
    ]
    for p in spellings:
        var ast = parse(p)
        assert_equal(len(ast.cond_groups), 1, p)
        assert_equal(ast.cond_groups[0], 1, p)
        var found = 0
        for i in range(len(ast.nodes)):
            if ast.nodes[i].kind == ASTNodeKind.conditional:
                found += 1
                assert_equal(ast.nodes[i].group_index, 1, p)
                assert_equal(len(ast.nodes[i].children), 2, p)
        assert_equal(found, 1, p)
    # `|no` is optional: an empty CONCAT.
    var short = parse("(a)?(?(1)b)")
    ref cond = short.nodes[short.nodes[short.root].children[1]]
    assert_equal(len(short.nodes[cond.children[1]].children), 0)
    # Without a branch it is an assertion (Rust's fancy-regex): the `no`
    # arm is a class with no member.
    for p in ["(a)?(?(1))", "(a)?(?(1)|)"]:
        var bare = parse(p)
        ref c = bare.nodes[bare.nodes[bare.root].children[1]]
        ref no = bare.nodes[c.children[1]]
        assert_true(no.kind == ASTNodeKind.char_class, p)
        assert_equal(len(bare.charsets[no.charset_index].ranges), 0)

    # Python's errors.
    assert_true("group reference 0" in _err("(a)(?(0)b)"))
    assert_true("group reference 2" in _err("(a)(?(2)b|c)"))
    assert_true("position 6" in _err("(a)(?(2)b|c)"))
    assert_true("Unknown group name 'n'" in _err("(?(n)b|c)(?P<n>a)"))
    assert_true("more than two branches" in _err("(a)?(?(1)b|c|d)"))
    assert_true("Invalid group name" in _err("(a)(?(-1)b)"))
    assert_true("Invalid group name" in _err("(a)(?( 1)b)"))
    assert_true("Expected ')'" in _err("(a)?(?(1)b|c"))
    assert_true("inside a lookbehind" in _err("(?<=(a)(?(1)b|c))d"))


def test_parse_unsupported_constructs_are_named() raises:
    # Syntax other engines have and this one does not: each is reported
    # as "<construct> (<what it is>) is not supported" at the position of
    # the construct — not as whatever the grammar tripped over ("Unknown
    # group modifier", "Quantifier without preceding element", "Invalid
    # escape sequence").
    def at(pos: Int, what: String) -> String:
        return String(
            "RegexError at position ", pos, ": ", what, " is not supported"
        )

    # PCRE / Perl escapes.
    assert_equal(_err("foo\\Kbar"), at(3, "\\K (resetting the match start)"))
    assert_equal(
        _err("\\Gabc"), at(0, "\\G (anchor at the end of the previous match)")
    )
    assert_equal(_err("a\\X"), at(1, "\\X (extended grapheme cluster)"))
    # Recursion and subroutine calls, quoted as written.
    var recursion = (
        "RegexError at position 11: (?R) (recursion) is not supported; for"
        " CRLF mode put (?R) at the start of the pattern or use (?R:...)"
    )
    assert_equal(_err("\\((?:[^()]|(?R))*\\)"), recursion)
    assert_equal(_err("(a|b)(?1)"), at(5, "(?1) (subroutine call)"))
    assert_equal(_err("(a)(?-1)"), at(3, "(?-1) (subroutine call)"))
    assert_equal(_err("(?+1)(a)"), at(0, "(?+1) (subroutine call)"))
    assert_equal(_err("(?P<n>a)(?&n)"), at(8, "(?&n) (subroutine call)"))
    assert_equal(_err("(?P<n>a)(?P>n)"), at(8, "(?P>n) (subroutine call)"))
    assert_equal(_err("(?|(a)|(b))"), at(0, "(?|...) (branch reset group)"))
    # Backtracking verbs anywhere, and every leading verb but (*UTF8).
    assert_equal(
        _err("a(*SKIP)(*FAIL)|b"), at(1, "(*SKIP) (a PCRE backtracking verb)")
    )
    assert_equal(
        _err("a(*PRUNE:x)b"), at(1, "(*PRUNE:x) (a PCRE backtracking verb)")
    )
    assert_equal(
        _err("(*CRLF)a$"),
        at(
            0,
            (
                "(*CRLF) (a PCRE newline convention; (*ANYCRLF) ends lines at"
                " \\r\\n, \\r and \\n, and (*LF), the default, at \\n)"
            ),
        ),
    )
    # Conditions other than "has this group been captured" (PCRE, Perl).
    assert_equal(
        _err("a(?(?=b)b|c)"),
        at(1, "(?(?=...)yes|no) (conditional on an assertion)"),
    )
    # A flag group that only looks like a relative call.
    assert_equal(parse("(?-i:a)").group_count, 0)


def test_parse_anchors() raises:
    def anchor(pattern: String) raises -> AstAnchor:
        var a = parse(pattern)
        assert_equal(_kind(a, a.root), ASTNodeKind.anchor)
        return a.nodes[a.root].anchor_type

    assert_equal(anchor("^"), AstAnchor.bol)
    assert_equal(anchor("$"), AstAnchor.eol)
    assert_equal(anchor("\\A"), AstAnchor.bos)
    assert_equal(anchor("\\z"), AstAnchor.eos)
    assert_equal(anchor("\\Z"), AstAnchor.eos)
    assert_equal(anchor("\\b"), AstAnchor.word_boundary)
    assert_equal(anchor("\\B"), AstAnchor.not_word_boundary)
    # Rust's word edges. The name may have blanks around and in it under
    # (?x) only; a repetition is still one.
    assert_equal(anchor("\\b{start}"), AstAnchor.word_start)
    assert_equal(anchor("\\<"), AstAnchor.word_start)
    assert_equal(anchor("\\b{end}"), AstAnchor.word_end)
    assert_equal(anchor("\\>"), AstAnchor.word_end)
    assert_equal(anchor("\\b{start-half}"), AstAnchor.word_start_half)
    assert_equal(anchor("\\b{end-half}"), AstAnchor.word_end_half)
    var x = parse("(?x)\\b{ st art #}\n -half }")
    assert_equal(
        x.nodes[_after_flags(x)].anchor_type, AstAnchor.word_start_half
    )
    var twice = parse("\\b{2}")
    _assert_quant(twice, twice.root, 2, 2, True)
    _assert_quant(parse("\\<{2}"), parse("\\<{2}").root, 2, 2, True)
    for bad in [
        "\\b{ start }",
        "\\b{Start}",
        "\\b{start_half}",
        "\\b{start",
        "\\b{",
        "\\b{}",
        "\\b{!}",
        "\\B{start}",
    ]:
        assert_equal(
            _err(bad),
            (
                "RegexError at position 2: Expected \\b{start}, \\b{end},"
                " \\b{start-half} or \\b{end-half} (\\{ is the character)"
            ),
        )
    # In a class they are the characters.
    var cls = parse("[\\<\\>]")
    _assert_class(cls, cls.root, [60, 62], [92, 98])
    # (?m) is a flag on the AST, not a different anchor node: the NFA
    # builder does the multiline promotion.
    var m = parse("(?m)^")
    assert_true(m.flags.multiline())
    assert_equal(m.nodes[_after_flags(m)].anchor_type, AstAnchor.bol)


def test_parse_escape_classes() raises:
    # \h \H (PCRE classes) and \d \D \w \W \s \S: the negated forms
    # negate the CharSet itself (which is what the NFA builder reads).
    def cls(pattern: String, negated: Bool) raises -> AST:
        var a = parse(pattern)
        assert_equal(_kind(a, a.root), ASTNodeKind.char_class)
        assert_equal(a.charsets[a.nodes[a.root].charset_index].negated, negated)
        return a^

    var a = cls("\\h", False)
    _assert_class(a, a.root, [32, 9], [10, 13, 97])
    a = cls("\\H", True)
    _assert_class(a, a.root, [10, 13, 97], [32, 9])
    a = cls("\\d", False)
    _assert_class(a, a.root, [48, 57], [47, 58, 97])
    a = cls("\\D", True)
    _assert_class(a, a.root, [47, 58, 97], [48, 57])
    a = cls("\\w", False)
    _assert_class(a, a.root, [97, 122, 65, 90, 48, 57, 95], [45, 32, 64])
    a = cls("\\W", True)
    _assert_class(a, a.root, [45, 32, 64], [97, 122, 65, 90, 48, 57, 95])
    a = cls("\\s", False)
    _assert_class(a, a.root, [32, 9, 10, 11, 12, 13], [8, 14, 97])
    a = cls("\\S", True)
    _assert_class(a, a.root, [8, 14, 97], [32, 9, 10, 11, 12, 13])


def test_parse_literal_escapes() raises:
    assert_equal(_lit(parse("\\t"), 0), 9)
    assert_equal(_lit(parse("\\n"), 0), 10)
    assert_equal(_lit(parse("\\r"), 0), 13)
    assert_equal(_lit(parse("\\f"), 0), 12)
    assert_equal(_lit(parse("\\v"), 0), 11)
    assert_equal(_lit(parse("(*UCP)(*UTF8)\\v"), 0), 11)
    assert_equal(_lit(parse("\\a"), 0), 7)
    var meta = parse("\\.\\*\\+\\?\\[\\]\\(\\)\\|\\{\\}\\^\\$\\\\")
    assert_equal(_literals(meta, meta.root), ".*+?[]()|{}^$\\")
    # Python's rule outside a class too: any escaped non-alphanumeric is
    # itself (rebar's veryl lexer writes `\-` and `\#`) ...
    var punct = parse("\\-\\#\\@\\/\\'\\\"\\:\\,\\~\\&\\ \\=")
    assert_equal(_literals(punct, punct.root), "-#@/'\":,~& =")
    # ... a non-ASCII escape is its codepoint under (?u) ...
    var uesc = parse("(?u)\\é")
    assert_equal(_lit(uesc, _after_flags(uesc)), 0xE9)
    # ... and an unknown letter escape stays an error.
    assert_equal(
        _err("\\q"), "RegexError at position 0: Invalid escape sequence '\\q'"
    )
    # \V, a class in PCRE, is one of them (Rust, Python), in a class and as
    # the end of a range too; the message says what to write.
    for bad in ["a\\V", "[\\V]", "[a-\\V]", "(?V1)[a[\\V]]", "(*UCP)(?u)\\V"]:
        assert_true(
            _err(bad).endswith(
                ": Invalid escape sequence '\\V': write [^\\n\\x0b\\f\\r] for"
                " any character but vertical whitespace"
            ),
            bad,
        )
    assert_equal(_err("abc\\"), "RegexError at position 3: Trailing backslash")


def test_parse_unicode_property() raises:
    var a = parse("(*UTF8)\\p{Nd}")
    assert_equal(_kind(a, a.root), ASTNodeKind.char_class)
    assert_false(a.charsets[0].negated)
    # ASCII digits, an Arabic-Indic digit (above the bitmap), no letters.
    _assert_class(a, a.root, [48, 57, 0x663], [47, 58, 97, 0x3B1])
    # \P{...} negates the RANGES (a positive charset), not the flag.
    var n = parse("(?u)\\P{Nd}")
    assert_false(n.charsets[0].negated)
    _assert_class(n, _after_flags(n), [47, 58, 97, 0x3B1], [48, 57, 0x663])
    assert_equal(
        _err("\\p{Foo}"),
        "RegexError at position 7: Unknown Unicode property '\\p{Foo}'",
    )
    assert_equal(_err("\\p{L"), "RegexError at position 4: Expected '}'")
    # Codepoint ranges have no byte-mode reading: without (?u) the class
    # tested single bytes against them, so `\p{L}` matched the lead byte
    # of "é" (0xC3, Latin-1 'Ã') and split the character.
    for pat in ["a\\p{L}", "a\\P{L}", "a\\pL"]:
        assert_equal(
            _err(pat),
            (
                "RegexError at position 1: \\p{...} needs UTF-8 mode —"
                " prefix the pattern with (?u) or (*UTF8)"
            ),
        )
    # A class member is the same atom, so it is refused the same way.
    assert_true("needs UTF-8 mode" in _err("[\\p{L}]"))
    # The one-letter form names a major general category and nothing else:
    # \pLu is \p{L} followed by a literal 'u'.
    a = parse("(*UTF8)\\pNu")
    assert_equal(_nchildren(a, a.root), 2)
    _assert_class(a, _child(a, a.root, 0), [48, 0x663, 0x2160], [97])
    assert_equal(_lit(a, _child(a, a.root, 1)), 117)
    n = parse("(*UTF8)\\PN")
    _assert_class(n, n.root, [97], [48, 0x663])
    assert_equal(
        _err("\\pq"),
        (
            "RegexError at position 2: Expected '{' or a one-letter general"
            " category (C L M N P S Z) after \\p"
        ),
    )
    # \p{^..} complements; under \P it cancels out.
    n = parse("(*UTF8)\\p{^Nd}")
    _assert_class(n, n.root, [47, 97], [48, 0x663])
    a = parse("(*UTF8)\\P{^Nd}")
    _assert_class(a, a.root, [48, 0x663], [47, 97])
    # A keyed name that the key does not own is unknown, not a fallback.
    assert_equal(
        _err("\\p{sc=Nd}"),
        "RegexError at position 9: Unknown Unicode property '\\p{sc=Nd}'",
    )


def test_parse_class_property() raises:
    # \p / \P are class members like \d: the class is one positive
    # charset holding the union, SORTED and disjoint (the UTF-8 lowering
    # insertion-sorts what it is given, one shift of the whole list per
    # out-of-order range).
    def sorted_class(pattern: String) raises -> AST:
        var a = parse("(*UTF8)" + pattern)
        assert_equal(len(a.nodes), 1)
        assert_equal(len(a.charsets), 1)
        ref rs = a.charsets[0].ranges
        for i in range(1, len(rs)):
            assert_true(rs[i].lo > rs[i - 1].hi + 1, "unsorted class")
        return a^

    var a = sorted_class("[\\p{Greek}\\d_]")
    assert_false(a.charsets[0].negated)
    _assert_class(a, a.root, [0x3B1, 0x1F00, 48, 57, 95], [97, 0x430, 47])
    # Members before, between and after; ranges that overlap a property.
    a = sorted_class("[z\\p{Nd}a-f\\pZ0-5]")
    _assert_class(a, a.root, [122, 0x663, 97, 102, 32, 0x2028, 48], [103, 95])
    a = sorted_class("[^\\p{Greek}\\s]")
    assert_true(a.charsets[0].negated)
    _assert_class(a, a.root, [97, 0x430], [0x3B1, 32, 10])
    # \P and \p{^..} members are complements over every codepoint.
    a = sorted_class("[\\P{Nd}5]")
    _assert_class(a, a.root, [97, 0x3B1, 0x10FFFF, 53], [48, 57, 0x663])
    a = sorted_class("[\\p{^Nd}]")
    _assert_class(a, a.root, [97, 0x10FFFF], [48, 0x663])
    # After a property '-' is a literal (as after \d); a property cannot
    # END a range.
    a = sorted_class("[\\p{Nd}-a]")
    _assert_class(a, a.root, [45, 97, 0x663], [46, 96])
    assert_equal(
        _err("[a-\\p{Nd}]"),
        (
            "RegexError at position 3: Bad character range: shorthand class"
            " cannot be a range endpoint"
        ),
    )
    assert_equal(
        _err("[\\p{Foo}]"),
        "RegexError at position 8: Unknown Unicode property '\\p{Foo}'",
    )
    # An atom in front has the same set, as the newest one of the pool and as
    # an older one: it stays that atom's.
    for p in ["\\p{Nd}[\\p{Nd}_]", "\\p{Nd}\\p{Lu}[\\p{Nd}_]"]:
        a = parse("(*UTF8)" + p)
        _assert_class(a, _child(a, a.root, 0), [48, 0x663], [95, 97])
        var last = _child(a, a.root, _nchildren(a, a.root) - 1)
        _assert_class(a, last, [48, 0x663, 95], [97, 65])


# --- groups, lookaround, comments, flags ------------------------------------


def test_parse_groups() raises:
    var a = parse("(a)")
    assert_equal(_kind(a, a.root), ASTNodeKind.group)
    assert_equal(a.nodes[a.root].group_index, 1)
    assert_equal(a.group_count, 1)
    assert_equal(_lit(a, _child(a, a.root, 0)), 97)
    # Non-capturing groups return the inner node directly: no GROUP node.
    a = parse("(?:a)")
    assert_equal(_kind(a, a.root), ASTNodeKind.literal)
    assert_equal(len(a.nodes), 1)
    assert_equal(a.group_count, 0)
    # Groups number by opening paren, nested included.
    a = parse("((a)(?:b)(?P<n>c))")
    assert_equal(a.group_count, 3)
    assert_equal(a.nodes[a.root].group_index, 1)
    var inner = _child(a, a.root, 0)
    assert_equal(_kind(a, inner), ASTNodeKind.concat)
    assert_equal(a.nodes[_child(a, inner, 0)].group_index, 2)
    assert_equal(_kind(a, _child(a, inner, 1)), ASTNodeKind.literal)
    assert_equal(a.nodes[_child(a, inner, 2)].group_index, 3)
    assert_equal(a.group_names.find("n"), 3)
    assert_equal(len(a.group_names), 1)
    # Group-name characters: letters, digits, underscore.
    a = parse("(?P<Ab_9>x)")
    assert_equal(a.group_names.find("Ab_9"), 1)
    # One group per name: the second definition used to replace the
    # first without a word.
    assert_equal(
        _err("(?P<n>a)(?P<n>b)"),
        "RegexError at position 12: Redefinition of group name 'n'",
    )
    assert_equal(
        _err("(?"),
        "RegexError at position 2: Unexpected end of pattern after '(?'",
    )
    assert_equal(
        _err("(?Zab)"), "RegexError at position 1: Unknown group modifier '(?Z'"
    )
    assert_equal(
        _err("(?P<a-b>x)"), "RegexError at position 5: Invalid group name: '-'"
    )
    assert_equal(_err("(?P<>x)"), "RegexError at position 4: Empty group name")
    assert_equal(_err("(?Pname>x)"), "RegexError at position 3: Expected '<'")
    assert_equal(_err("(?P<name"), "RegexError at position 8: Expected '>'")
    assert_equal(_err("(ab"), "RegexError at position 3: Expected ')'")
    assert_equal(_err("a)"), "RegexError at position 1: Unmatched ')'")


def test_parse_lookaround() raises:
    def look(pattern: String, kind: ASTNodeKind, negated: Bool) raises:
        var a = parse(pattern)
        assert_equal(_kind(a, a.root), kind)
        assert_equal(a.nodes[a.root].negated, negated)
        assert_equal(_lit(a, _child(a, a.root, 0)), 97)

    look("(?=a)", ASTNodeKind.lookahead, False)
    look("(?!a)", ASTNodeKind.lookahead, True)
    look("(?<=a)", ASTNodeKind.lookbehind, False)
    look("(?<!a)", ASTNodeKind.lookbehind, True)
    assert_equal(
        _err("(?<"), "RegexError at position 3: Unexpected end after '(?<'"
    )
    # Anything else after `(?<` is a group name (see
    # test_parse_named_group_spellings), and ')' cannot be part of one.
    assert_equal(
        _err("(?<x)"), "RegexError at position 4: Invalid group name: ')'"
    )
    assert_equal(_err("(?=abc"), "RegexError at position 6: Expected ')'")
    assert_equal(_err("(?<!abc"), "RegexError at position 7: Expected ')'")


def test_parse_comments() raises:
    # A comment at group position parses to an empty CONCAT node.
    var a = parse("(?#c)ab")
    assert_equal(_nchildren(a, a.root), 3)
    assert_equal(_kind(a, _child(a, a.root, 0)), ASTNodeKind.concat)
    assert_equal(_nchildren(a, _child(a, a.root, 0)), 0)
    assert_equal(_literals(a, a.root, skip=1), "ab")
    # Between an atom and its quantifier the comment is quantifier
    # transparent and emits no node at all: two nodes, the literal and
    # the quantifier.
    a = parse("a(?#c){3}")
    _assert_quant(a, a.root, 3, 3)
    assert_equal(len(a.nodes), 2)
    # Comments are not "content" for the global-flag position rule.
    a = parse("(?#c)(?i)a")
    assert_true(a.flags.ignorecase())
    assert_equal(_err("a(?#c"), "RegexError at position 5: Expected ')'")
    assert_equal(_err("(?#c"), "RegexError at position 4: Expected ')'")


def test_parse_global_flags() raises:
    var a = parse("(?i)a")
    assert_equal(a.flags.value, RegexFlags.IGNORECASE)
    assert_equal(_lit(a, _after_flags(a)), 97)
    assert_equal(
        parse("(?ms)a").flags.value, RegexFlags.MULTILINE | RegexFlags.DOTALL
    )
    assert_equal(parse("(?x)a").flags.value, RegexFlags.VERBOSE)
    assert_equal(parse("(?u)a").flags.value, RegexFlags.UNICODE)
    assert_equal(parse("(?imsxu)a").flags.value, 31)
    assert_equal(parse("(?i)(?m)a").flags.value, 3)
    # Removal: (?i-m) and a bare (?-i); a later group can undo an earlier.
    assert_equal(parse("(?i-m)a").flags.value, RegexFlags.IGNORECASE)
    assert_equal(parse("(?-i)a").flags.value, 0)
    assert_equal(parse("(?im)(?-m)a").flags.value, RegexFlags.IGNORECASE)
    # Behind content, a branch separator included, a flag group is not a
    # flag of the pattern (test_nfa_runtime has what it means there).
    assert_equal(parse("(?s)a(?i)b").flags.value, RegexFlags.DOTALL)
    assert_equal(parse("|(?i)a").flags.value, 0)
    assert_equal(
        _err("(?i"),
        "RegexError at position 3: Expected ')' or ':' after inline flags",
    )
    assert_equal(
        _err("(?i}"),
        "RegexError at position 3: Expected ')' or ':' after inline flags",
    )


def test_parse_flags_behind_content_that_cannot_hold() raises:
    var at = "RegexError at position "
    var nothing = ": Quantifier without preceding element"
    assert_equal(_err("a(?i)*"), at + "5" + nothing)
    assert_equal(_err("a(?i)(?#c)+"), at + "10" + nothing)
    assert_equal(_err("a(?x) ?"), at + "6" + nothing)
    assert_equal(_err("a(?)b"), at + "2: Unknown group modifier '(?)'")
    assert_equal(_err("a(?-)b"), at + "4: Expected a flag after '(?-'")
    assert_equal(_err("(?-)b"), at + "3: Expected a flag after '(?-'")
    assert_equal(_err("(?-:b)"), at + "3: Expected a flag after '(?-'")
    assert_equal(
        _err("a(?iz)b"), at + "4: Expected ')' or ':' after inline flags"
    )
    # One class syntax for a whole pattern. UTF-8 mode can begin and end
    # half way.
    var v1 = ": V1 is a global flag: write (?V1) once, at the start of"
    assert_equal(_err("a(?V1)[b]"), at + "5" + v1 + " the pattern")
    assert_equal(_err("(?V1)a(?iV0)[b]"), at + "11" + v1 + " the pattern")
    assert_equal(_err("a(?u)b(?-u)c"), "")
    assert_equal(
        _err("(?u)a(?-u)\\p{L}"),
        at
        + "10: \\p{...} needs UTF-8 mode — prefix the pattern with (?u) or"
        " (*UTF8)",
    )


def test_parse_scoped_flags() raises:
    var a = parse("(?i:ab)c")
    assert_equal(a.flags.value, 0)
    assert_equal(_nchildren(a, a.root), 2)
    var s = _child(a, a.root, 0)
    assert_equal(_kind(a, s), ASTNodeKind.scoped_flags)
    assert_equal(a.nodes[s].flags_val, RegexFlags.IGNORECASE)
    assert_equal(a.nodes[s].charset_index, 0)  # repurposed: flags to remove
    assert_equal(_literals(a, _child(a, s, 0)), "ab")
    assert_equal(_lit(a, _child(a, a.root, 1)), 99)
    a = parse("(?-i:a)")
    assert_equal(a.nodes[a.root].flags_val, 0)
    assert_equal(a.nodes[a.root].charset_index, RegexFlags.IGNORECASE)
    a = parse("(?i-s:a)")
    assert_equal(a.nodes[a.root].flags_val, RegexFlags.IGNORECASE)
    assert_equal(a.nodes[a.root].charset_index, RegexFlags.DOTALL)
    # The scope's flags apply while parsing its body and are restored
    # after: verbose whitespace is stripped inside, literal outside.
    a = parse("(?x:a b)c d")
    assert_equal(a.flags.value, 0)
    assert_equal(_nchildren(a, a.root), 4)
    assert_equal(_literals(a, _child(a, _child(a, a.root, 0), 0)), "ab")
    assert_equal(_literals(a, a.root, skip=1), "c d")


def test_parse_verbose_whitespace() raises:
    # Every whitespace byte Python/PCRE strip (VT and FF included) and a
    # #-comment to end of line.
    var pat = (
        String("(?x)a b\tc\nd\re") + chr(11) + "f" + chr(12) + "g # comment\nh"
    )
    var a = parse(pat)
    assert_true(a.flags.verbose())
    assert_equal(_nchildren(a, a.root), 9)
    assert_equal(_literals(a, a.root, skip=1), "abcdefgh")
    # A comment without a trailing newline runs to the end.
    a = parse("(?x)a#comment")
    assert_equal(_lit(a, _after_flags(a)), 97)
    a = parse("(?x)  a")
    assert_equal(_lit(a, _after_flags(a)), 97)
    # Whitespace and comments between an atom and its quantifier.
    a = parse("(?x)a b{2}")
    assert_equal(_nchildren(a, a.root), 3)
    _assert_quant(a, _child(a, a.root, 2), 2, 2)
    assert_equal(_lit(a, _child(a, _child(a, a.root, 2), 0)), 98)
    a = parse("(?x)a (?#c) {3}")
    _assert_quant(a, _after_flags(a), 3, 3)


def test_parse_verbs() raises:
    # (*UTF8) / (*UTF) set UNICODE and leave no node behind.
    var a = parse("(*UTF8)a")
    assert_equal(a.flags.value, RegexFlags.UNICODE)
    assert_equal(_kind(a, a.root), ASTNodeKind.literal)
    assert_equal(len(a.nodes), 1)
    assert_equal(parse("(*UTF)a").flags.value, RegexFlags.UNICODE)
    assert_equal(parse("(*UTF8)(*UTF)a").flags.value, RegexFlags.UNICODE)
    assert_equal(parse("(*UTF8)(?i)a").flags.value, 17)
    # (*UCP) sets its own bit, in either order with (*UTF8) or (?u), and
    # is only valid in UTF-8 mode.
    var ucp = RegexFlags.UCP | RegexFlags.UNICODE
    # What a case-insensitive class folds comes first, then what it does
    # not: the digits, which the class marks as such.
    var fold = parse("(*UTF8)(*UCP)(?i)[c\\d]")
    ref cs = fold.charsets[len(fold.charsets) - 1]
    assert_equal(cs.ranges[0].lo, 99)
    assert_equal(cs.ranges[1].lo, 48)
    assert_equal(cs.plain, [1, len(cs.ranges)])
    assert_equal(parse("(*UCP)(*UTF8)a").flags.value, ucp)
    assert_equal(parse("(*UTF8)(*UCP)a").flags.value, ucp)
    assert_equal(parse("(*UCP)(?u)a").flags.value, ucp)
    assert_equal(
        _err("(*UCP)a"),
        (
            "RegexError at position 0: (*UCP) needs UTF-8 mode: add (*UTF8)"
            " or (?u) — or drop (*UCP) to keep \\d \\w \\s ASCII"
        ),
    )
    assert_equal(
        _err("(*FOO)a"),
        (
            "RegexError at position 0: (*FOO) (a PCRE verb; only a leading"
            " (*UTF8), (*UTF), (*UCP), (*ANYCRLF) or (*LF) is read) is not"
            " supported"
        ),
    )
    # CRLF mode: (?R) at the head, alone or with other letters, and PCRE's
    # verb. The last of (*ANYCRLF) and (*LF) counts, as in PCRE.
    assert_equal(parse("(?R)a").flags.value, RegexFlags.CRLF)
    assert_equal(
        parse("(?x)(?mR)a").flags.value,
        RegexFlags.CRLF | RegexFlags.MULTILINE | RegexFlags.VERBOSE,
    )
    assert_equal(parse("(*ANYCRLF)a").flags.value, RegexFlags.CRLF)
    assert_equal(parse("(*LF)(*ANYCRLF)a").flags.value, RegexFlags.CRLF)
    assert_equal(parse("(*ANYCRLF)(*LF)a").flags.value, 0)
    assert_equal(parse("(?R)(?-R)a").flags.value, 0)
    assert_equal(parse("a(?R:b)(?-R:c)(?Ri:d)").flags.value, 0)
    assert_equal(
        _err("a(*ANYCRLF)"),
        "RegexError at position 1: (*ANYCRLF) must come first in the pattern",
    )
    # An unclosed verb is left to the grammar: a group starting with '*'.
    assert_equal(
        _err("(*U"),
        "RegexError at position 1: Quantifier without preceding element",
    )


def test_parse_ucp_classes() raises:
    # (?a) turns (*UCP) off, everywhere or in its scope.
    var off = parse("(*UCP)(*UTF8)(?a)\\w")
    _assert_class(off, _after_flags(off), [97, 95], [0xE9])
    assert_equal(_err("(*UCP)(*UTF8)(?a:\\b)x"), "")
    assert_equal(
        _err("(?i)(*UCP)a"),
        "RegexError at position 4: (*UCP) must come first in the pattern",
    )

    # Under (*UCP) the shorthands are the sets of Rust's regex crate:
    # \\d = Nd, \\w = Alphabetic | M | Nd | Pc | Join_Control (marks and
    # ZWJ, but no superscripts), \\s = White_Space (without Python's
    # U+001C-001F).
    def cls(pattern: String, inside: List[Int], outside: List[Int]) raises:
        var a = parse("(*UCP)(*UTF8)" + pattern)
        _assert_class(a, a.root, inside, outside)

    cls("\\d", [48, 0x663, 0x1D7CE], [97, 0xB2, 0x2160])
    cls("\\D", [97, 0xB2, 0x10FFFF], [48, 0x663])
    cls(
        "\\w",
        [97, 95, 48, 0xE9, 0x4E00, 0x663, 0x2160, 0x24B6],
        [45, 0xB2, 0xBD, 0x2460, 0x200B, 0x200E],
    )
    cls("\\w", [0x301, 0x903, 0x20DD, 0x203F, 0x200C, 0x200D], [32])
    cls("\\W", [45, 0xB2, 0x20AC], [97, 0xE9, 0x4E00, 0x301])
    cls("\\s", [32, 9, 13, 0x85, 0xA0, 0x3000], [0x1B, 0x1C, 0x1F, 0x200B])
    cls("\\S", [97, 0x200B, 0x1C, 0x1F], [32, 0x2028])
    # In a class, mixed with other members; the class is one sorted list.
    cls("[\\d_a-f]", [0x663, 95, 97, 102], [103, 0xE9])
    cls("[^\\w\\s]", [45, 0xB2, 0x1C, 0x20AC], [0xE9, 0x301, 0x3000, 95])
    cls("[\\W\\d]", [45, 48, 0x663], [97, 0xE9])
    var a = parse("(*UCP)(*UTF8)[\\s\\d-]")
    ref rs = a.charsets[0].ranges
    for i in range(1, len(rs)):
        assert_true(rs[i].lo > rs[i - 1].hi + 1, "unsorted UCP class")
    # \\h keeps its ASCII set.
    cls("\\h", [32, 9], [0xA0])
    # POSIX classes follow: digit/word/space are \\d/\\w/\\s, the others
    # the Unicode property of the same name.
    cls("[[:digit:]]", [48, 0x663], [0xB2])
    cls("[[:alpha:]]", [97, 0xE9, 0x345, 0x2160], [48, 0x663, 95])
    cls("[[:alnum:]]", [97, 0xE9, 0x663, 0x345], [95, 0xB2])
    cls("[[:upper:]]", [65, 0xC9, 0x2160], [97, 0xE9])
    cls("[[:lower:]]", [97, 0xE9, 0xAA], [65, 0xC9])
    cls("[[:space:]]", [32, 0x3000], [0x1C, 0x200B])
    cls("[[:blank:]]", [32, 9, 0xA0, 0x3000], [10, 0x2028])
    cls("[[:punct:]]", [33, 36, 43, 0xA1, 0x2014, 0x20AC], [97, 48, 32])
    cls("[[:word:]]", [95, 0xE9, 0x663, 0x301], [45, 0xB2])
    cls("[[:cntrl:]]", [0, 31, 127, 0x85], [32, 0xA0])
    cls("[[:graph:]]", [33, 0xE9, 0x4E00], [32, 0xA0, 0x378])
    cls("[[:print:]]", [32, 0xA0, 0xE9], [9, 0x85, 0x378])
    cls("[[:xdigit:]]", [48, 70, 102], [71, 0x663, 0xFF21])
    cls("[[:ascii:]]", [0, 127], [128])
    cls("[[:^alpha:]]", [48, 95, 0x20AC, 0x10FFFF], [97, 0xE9])
    cls("[[:alpha:][:digit:]_]", [0xE9, 0x663, 95], [45])
    assert_equal(
        _err("(*UCP)(*UTF8)[[:foo:]]"),
        "RegexError at position 14: Unknown POSIX class '[:foo:]'",
    )
    # Without (*UCP), UTF-8 mode alone leaves them ASCII, and a (?-u:..)
    # scope under UCP is a byte-mode scope.
    a = parse("(*UTF8)\\w")
    _assert_class(a, a.root, [97, 95], [0xE9])
    a = parse("(*UCP)(*UTF8)(?-u:\\w)")
    assert_equal(len(a.charsets[0].ranges), 4)
    # In a class \\b is BACKSPACE, as always.
    cls("[\\b]", [8], [98])


# --- UTF-8 mode literals and class members --------------------------------


def test_parse_utf8_literals() raises:
    # In UTF-8 mode a multi-byte character is ONE literal (2/3/4-byte
    # lead bytes). Byte mode keeps one literal per byte, in the enclosing
    # sequence, unless a quantifier repeats the character: then they are
    # one node (what else that covers: test_nfa_runtime).
    var a = parse("(?u)é")
    assert_equal(_lit(a, _after_flags(a)), 0xE9)
    a = parse("(?u)€")
    assert_equal(_lit(a, _after_flags(a)), 0x20AC)
    a = parse("(?u)😀")
    assert_equal(_lit(a, _after_flags(a)), 0x1F600)
    a = parse("(?u)é+")
    var q = _after_flags(a)
    _assert_quant(a, q, 1, -1)
    assert_equal(_lit(a, _child(a, q, 0)), 0xE9)
    a = parse("caf€")
    assert_equal(_literals(a, a.root), "caf\xe2\x82\xac")
    a = parse("é+")
    _assert_quant(a, a.root, 1, -1)
    assert_equal(_literals(a, _child(a, a.root, 0)), "\xc3\xa9")
    # A lead byte with its continuation bytes cut off at the end of the
    # pattern does not read past the end: only the lead bits survive.
    var lead = List[UInt8]()
    lead.append(0xC3)
    var raw = _bytes("(?u)", lead)
    var p = Parser(Span(raw))
    var t = p.parse()
    assert_equal(_lit(t, _after_flags(t)), 0xC3 & 0x1F)
    # Behind the end there is a 0.
    assert_equal(p._peek(), 0)


def test_parse_utf8_class_members() raises:
    var a = parse("(?u)[é]")
    assert_equal(_nranges(a, _after_flags(a)), 1)
    _assert_class(a, _after_flags(a), [0xE9], [0xE8, 0xC3, 0xA9])
    a = parse("[é]")  # byte mode: two one-byte members
    assert_equal(_nranges(a, a.root), 2)
    _assert_class(a, a.root, [0xC3, 0xA9], [0xE9])
    a = parse("(?u)[€]")
    assert_equal(_nranges(a, _after_flags(a)), 1)
    _assert_class(a, _after_flags(a), [0x20AC], [0x20AB, 0x20AD])
    a = parse("(?u)[😀]")
    _assert_class(a, _after_flags(a), [0x1F600], [0x1F601])
    a = parse("(?u)[α-ω]")
    var c = _after_flags(a)
    assert_equal(_nranges(a, c), 1)
    assert_equal(Int(a.charsets[a.nodes[c].charset_index].ranges[0].lo), 0x3B1)
    assert_equal(Int(a.charsets[a.nodes[c].charset_index].ranges[0].hi), 0x3C9)
    _assert_class(a, c, [0x3B1, 0x3B2, 0x3C9], [0x3B0, 0x3CA, 97])
    var lead = List[UInt8]()
    lead.append(0xE2)
    assert_equal(
        _err_bytes(_bytes("(?u)[", lead)),
        "RegexError at position 6: Unterminated character class",
    )


# --- character classes -----------------------------------------------------


def test_parse_class_items() raises:
    # A leading ']' starts a range like any member (Python, PCRE): this
    # was the three characters `]`, `-`, `a`.
    var r = parse("[]-a]")
    _assert_class(r, r.root, [93, 95, 97], [45, 98])
    var a = parse("[]a]")  # ']' first is literal
    assert_equal(_nranges(a, a.root), 2)
    _assert_class(a, a.root, [93, 97], [91, 98])
    a = parse("[\\]\\-\\^\\[]")  # escaped punctuation stays literal
    assert_equal(_nranges(a, a.root), 4)
    _assert_class(a, a.root, [93, 45, 94, 91], [92, 97])
    a = parse("[\\t\\r\\f\\a]")
    _assert_class(a, a.root, [9, 13, 12, 7], [116, 114, 102, 97, 10])
    a = parse("[[a]")  # a lone '[' inside a class is literal
    _assert_class(a, a.root, [91, 97], [93])
    a = parse("[a-]")  # '-' before ']' is literal
    assert_equal(_nranges(a, a.root), 2)
    _assert_class(a, a.root, [97, 45], [98])
    a = parse("[a-c]")
    assert_equal(_nranges(a, a.root), 1)
    _assert_class(a, a.root, [97, 98, 99], [96, 100])
    a = parse("[^a]")
    assert_true(a.charsets[0].negated)
    _assert_class(a, a.root, [98, 0x100], [97])
    assert_equal(
        _err("[["), "RegexError at position 2: Unterminated character class"
    )
    assert_equal(
        _err("[abc"), "RegexError at position 4: Unterminated character class"
    )
    assert_equal(
        _err("[z-a]"), "RegexError at position 2: Invalid character range"
    )
    assert_equal(
        _err("[a\\"),
        "RegexError at position 2: Trailing backslash in character class",
    )
    assert_equal(
        _err("[\\q]"),
        (
            "RegexError at position 1: Invalid escape sequence '\\q' in"
            " character class"
        ),
    )
    # \\Q opens a literal run in a class too (test_parse_quote_runs_in_
    # classes), so this `]` is a member and the class never closes.
    assert_equal(
        _err("[\\Q]"), "RegexError at position 4: Unterminated character class"
    )


def test_parse_class_shorthands() raises:
    # Inside a class the negated shorthands are complements over EVERY
    # codepoint (so [\D] under (?u) accepts α), added as positive ranges.
    def cls(pattern: String) raises -> AST:
        var a = parse(pattern)
        assert_equal(_kind(a, a.root), ASTNodeKind.char_class)
        assert_false(a.charsets[0].negated)
        return a^

    var a = cls("[\\d]")
    _assert_class(a, a.root, [48, 57], [47, 58, 0x663])
    a = cls("[\\D]")
    _assert_class(a, a.root, [47, 58, 97, 0x3B1, 0x10FFFF], [48, 57])
    a = cls("[\\w]")
    _assert_class(a, a.root, [97, 122, 65, 90, 48, 57, 95], [45, 32, 96])
    a = cls("[\\W]")
    _assert_class(a, a.root, [45, 32, 64, 96, 0x3B1], [97, 90, 57, 95])
    a = cls("[\\s]")
    _assert_class(a, a.root, [32, 9, 10, 11, 12, 13], [8, 14, 97])
    a = cls("[\\S]")
    _assert_class(a, a.root, [8, 14, 97, 0x3B1], [32, 9, 10, 11, 12, 13])
    a = cls("[\\h]")
    _assert_class(a, a.root, [32, 9], [10, 13, 97])
    a = cls("[\\H]")
    _assert_class(a, a.root, [10, 13, 97, 0x3B1], [32, 9])
    a = cls("[\\v]")
    _assert_class(a, a.root, [11], [9, 10, 12, 13, 32, 97, 118])
    a = cls("[\\v-\\r]")
    _assert_class(a, a.root, [11, 12, 13], [10, 14])
    # Mixed positive and negated members in one class.
    a = cls("[\\d\\H]")
    _assert_class(a, a.root, [48, 10, 97], [32, 9])
    # A shorthand cannot be a range endpoint.
    assert_equal(
        _err("[a-\\s]"),
        (
            "RegexError at position 3: Bad character range: shorthand class"
            " cannot be a range endpoint"
        ),
    )


def test_parse_posix_classes() raises:
    def cls(pattern: String, inside: List[Int], outside: List[Int]) raises:
        var a = parse(pattern)
        _assert_class(a, a.root, inside, outside)

    cls("[[:alpha:]]", [97, 122, 65, 90], [48, 95, 64])
    cls("[[:digit:]]", [48, 57], [47, 58, 97])
    cls("[[:alnum:]]", [48, 57, 65, 90, 97, 122], [47, 58, 64, 91, 95])
    cls("[[:upper:]]", [65, 90], [64, 91, 97])
    cls("[[:lower:]]", [97, 122], [96, 123, 65])
    cls("[[:space:]]", [9, 10, 11, 12, 13, 32], [8, 14, 31, 33])
    cls("[[:blank:]]", [9, 32], [10, 13, 8, 33])
    cls(
        "[[:punct:]]",
        [33, 47, 58, 64, 91, 96, 123, 126],
        [32, 48, 57, 65, 97, 127],
    )
    cls("[[:xdigit:]]", [48, 57, 65, 70, 97, 102], [47, 58, 71, 103])
    cls("[[:word:]]", [48, 57, 65, 90, 95, 97, 122], [45, 32, 64, 96])
    cls("[[:cntrl:]]", [0, 31, 127], [32, 126, 128])
    cls("[[:print:]]", [32, 126], [31, 127])
    cls("[[:graph:]]", [33, 126], [32, 127])
    cls("[[:ascii:]]", [0, 127], [128, 255])
    cls("[[:alpha:][:digit:]]", [97, 53], [45])
    assert_equal(
        _err("[[:foo:]]"),
        "RegexError at position 1: Unknown POSIX class '[:foo:]'",
    )


def test_parse_posix_class_negated_and_fallbacks() raises:
    # [:^name:] is the complement WITHIN the class (over bytes only).
    var a = parse("[[:^alpha:]]")
    assert_equal(_nranges(a, a.root), 3)
    _assert_class(a, a.root, [53, 32, 255], [97, 65, 256])
    a = parse("[[:^digit:]a]")
    _assert_class(a, a.root, [97, 120, 32], [53])
    assert_equal(
        _err("[[:^foo:]]"),
        "RegexError at position 1: Unknown POSIX class '[:foo:]'",
    )
    # In UTF-8 mode the complement is over codepoints, as [^[:alpha:]] is.
    a = parse("(*UTF8)[[:^alpha:]]")
    _assert_class(a, a.root, [53, 255, 0x3B1, 0x10FFFF], [97, 65])
    # Not closed by ':]' -> '[' is a literal and the rest parses as
    # ordinary members.
    a = parse("[[:alpha]")
    assert_equal(_nranges(a, a.root), 7)
    _assert_class(a, a.root, [91, 58, 97, 108, 112, 104], [93, 98])
    a = parse("[[:alpha:x]")
    _assert_class(a, a.root, [91, 58, 120, 97], [93, 98])


# --- (?V1) sets: nested classes and set operators ---------------------------


def test_parse_v1_flag() raises:
    # Without the flag a class reads as it always has (Python `re`): one
    # class holding '&', '[', '^' ..., closed by the first ']', and the
    # second ']' a literal.
    var a = parse("[a-z&&[^aeiou]]")
    assert_equal(_nchildren(a, a.root), 2)
    _assert_class(a, _child(a, a.root, 0), [97, 38, 91, 94, 122], [93, 65])
    assert_equal(_lit(a, _child(a, a.root, 1)), 93)
    assert_false(a.flags.version1())
    # (?V0) is the explicit spelling of that default.
    a = parse("(?V0)[[a]")
    assert_false(a.flags.version1())
    _assert_class(a, _after_flags(a), [91, 97], [93])
    # (?V1) alone or among other flags, in either order.
    a = parse("(?V1)[[a]]")
    assert_equal(a.flags.value, RegexFlags.VERSION1)
    _assert_class(a, _after_flags(a), [97], [91, 93])
    a = parse("(?iV1)a")
    assert_equal(a.flags.value, RegexFlags.IGNORECASE | RegexFlags.VERSION1)
    a = parse("(?V1i)a")
    assert_equal(a.flags.value, RegexFlags.IGNORECASE | RegexFlags.VERSION1)
    # The class syntax is one decision per pattern: not scoped, not
    # switched off.
    var global_only = (
        ": V1 is a global flag: write (?V1) once, at the start of the pattern"
    )
    assert_equal(_err("(?V1:[a])"), "RegexError at position 4" + global_only)
    assert_equal(_err("(?-V1)[a]"), "RegexError at position 5" + global_only)
    assert_equal(
        _err("(?V2)a"),
        "RegexError at position 2: Expected ')' or ':' after inline flags",
    )


def test_parse_v1_sets() raises:
    def cls(pattern: String, inside: List[Int], outside: List[Int]) raises:
        var a = parse("(?V1)" + pattern)
        var idx = _after_flags(a)
        # One ordinary positive class: sorted, disjoint, merged ranges.
        ref rs = a.charsets[a.nodes[idx].charset_index].ranges
        for i in range(1, len(rs)):
            assert_true(rs[i].lo > rs[i - 1].hi + 1, "unmerged: " + pattern)
        _assert_class(a, idx, inside, outside)

    # Nested sets and the four operators (a=97 e=101 z=122).
    cls("[a-c[x-z]]", [97, 99, 120, 122], [100, 119, 91, 93])
    cls("[a-z&&[^aeiou]]", [98, 122], [97, 101, 117, 38, 91])
    cls("[[a-z]--[aeiou]]", [98, 122], [97, 101, 45])
    cls("[a-z--aeiou]", [98, 122], [97, 117])
    cls("[\\s--\\v]", [9, 10, 12, 13, 32], [11])
    cls("[a-f~~d-k]", [97, 99, 103, 107], [100, 102, 108, 126])
    cls("[a-c||x-z]", [97, 99, 120, 122], [100, 124])
    # Precedence, loosest first: || ~~ && --, then juxtaposition.
    cls("[a-m||x-z&&a-c]", [97, 109], [120])  # a-m || (x-z && a-c)
    cls("[a-m~~h-z&&f-p]", [97, 103, 110, 112], [104, 109, 113])
    cls("[a-z&&f-p--h]", [102, 103, 105, 112], [104, 101, 113])
    cls("[ab&&bc]", [98], [97, 99])  # [[ab]&&[bc]]
    cls("[a-z--b--c]", [97, 100], [98, 99])  # left to right
    # Top-level negation stays the charset's flag; a nested one is ranges.
    var n = parse("(?V1)[^a-z&&[^aeiou]]")
    assert_true(n.charsets[0].negated)
    _assert_class(n, _after_flags(n), [97, 48], [98])
    cls("[[^a-z]0-9]", [65, 48, 0x3B1], [97, 122])
    # Operands: shorthands, POSIX classes, escapes.
    cls("[\\w--\\d]", [97, 90, 95], [48, 57, 45])
    cls("[[:alnum:]&&[:xdigit:]]", [48, 65, 70, 102], [71, 103])
    cls("[\\x41-\\x5A--[\\x45]]", [65, 68, 70], [69])
    # What stays a literal: single operator characters, an escaped
    # bracket, a leading ']', a '-' before ']', the first character
    # after an operator.
    cls("[a|&~b]", [97, 124, 38, 126, 98], [45])
    cls("[\\[a\\]]", [91, 97, 93], [92])
    cls("[]a]", [93, 97], [91])
    cls("[a-]", [97, 45], [98])
    cls("[ab||]cd]", [97, 98, 93, 99, 100], [124])
    # `x--` is the operator, never a range to '-'.
    cls("[ab--a]", [98], [97, 45])
    var at = "RegexError at position "
    assert_equal(_err("(?V1)[[a]"), at + "9: Unterminated character class")
    assert_equal(_err("(?V1)[a--]"), at + "10: Unterminated character class")
    assert_equal(_err("(?V1)[a--"), at + "9: Unterminated character class")
    assert_equal(_err("(?V1)[[a&&b"), at + "11: Unterminated character class")
    assert_equal(_err("(?V1)[z-a]"), at + "7: Invalid character range")
    var endpoint = ": Bad character range: a class cannot be a range endpoint"
    assert_equal(_err("(?V1)[a-[b]]"), at + "8" + endpoint)
    assert_equal(_err("(?V1)[a-\\d]"), at + "8" + endpoint)


def test_parse_v1_sets_fold_before_operating() raises:
    # Under (?i) each operand is closed under case BEFORE the operator
    # runs: the consonants in both cases. Folding the finished difference
    # instead would hand 'A' back (it is the other case of nothing that
    # was removed, but 'a' was).
    var a = parse("(?iV1)[a-z--[aeiou]]")
    _assert_class(a, _after_flags(a), [98, 66, 122, 90], [97, 65, 117, 85])
    a = parse("(?iV1)[[^a]&&[a-c]]")
    _assert_class(a, _after_flags(a), [98, 66, 99, 67], [97, 65])
    a = parse("(?iV1)[A-C--b]")
    _assert_class(a, _after_flags(a), [65, 97, 67, 99], [66, 98, 68, 100])
    # UTF-8 mode folds with the Unicode orbits: Σ σ ς are one orbit.
    a = parse("(?iuV1)[\\x{3B1}-\\x{3C9}--[\\x{3C3}]]")
    _assert_class(a, _after_flags(a), [0x3B1, 0x391], [0x3C3, 0x3A3, 0x3C2])
    # So does a property and, under (*UCP), a POSIX class. (`regex` module)
    a = parse("(?iuV1)[\\p{Lu}&&[\\x{3C3}k]]")
    _assert_class(a, _after_flags(a), [0x3C3, 0x3A3, 0x3C2, 75, 107], [97, 65])
    a = parse("(*UCP)(*UTF8)(?iV1)[[:ascii:]--[a]]")
    _assert_class(a, _after_flags(a), [66, 98, 0x212A], [65, 97, 0xE9])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
