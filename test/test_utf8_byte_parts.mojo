"""Parts in byte mode inside a pattern in UTF-8 mode: `(?u)...(?-u:...)`.

Such a part can take one byte of a character, so a match may begin inside
one, and the searches have to try every byte. An empty match there is none.
The offsets are those of Rust's `regex::bytes` with the empty matches inside
a character refused, which its text API does (tools/rust_oracle.py, profile
`parts`; regex_oracle.py and verb_oracle.py run the same profile over every
lane and verb).
"""

from emberregex import Regex, RegexSet
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.nfa import build_nfa
from emberregex.parser import parse
from emberregex.utf8 import (
    _utf8_decode_at,
    char_end,
    inside_char,
    next_boundary,
)
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _bytes(hex: String) -> List[UInt8]:
    var out = List[UInt8]()
    for part in hex.split(" "):
        try:
            out.append(UInt8(atol(part, 16)))
        except:
            pass
    return out^


def _show(spans: List[Tuple[Int, Int]]) -> String:
    var out = String()
    for s in spans:
        out += String(s[0], "-", s[1], " ")
    return out^


def _pike(p: String, input: List[UInt8], start: Int = 0) raises -> String:
    var ast = parse(p)
    var flags = ast.flags
    var nfa = build_nfa(ast^, flags)
    var n = len(nfa.states)
    var vm = PikeVM[4](nfa^)
    var bufs = _VMBuffers(n, 4)
    var m = vm._execute_with_bufs(Span(input), start, bufs, unanchored=True)
    return String(m.start, "-", m.end)


def test_inside_a_character() raises:
    # Only a well-formed sequence is a character. Per input: the end of the
    # one each position is inside of, or the position itself.
    var cases: List[Tuple[String, String]] = [
        ("61 C3 A9 A9", "0 1 3 3 4 "),  # a, e acute, a stray byte
        ("E6 97 A5 61", "0 3 3 3 4 "),
        ("F0 9F 98 80", "0 4 4 4 4 "),
        ("E6 97", "0 1 2 "),  # cut short
        ("E6 97 61", "0 1 2 3 "),
        ("F0 9F 98", "0 1 2 3 "),
        ("C0 A9", "0 1 2 "),  # overlong
        ("ED A0 80", "0 1 2 3 "),  # a surrogate
        ("A9 A9 A9 A9 A9", "0 1 2 3 4 5 "),
        ("C3 A9 A9 A9 A9", "0 2 2 3 4 5 "),
    ]
    for c in cases:
        var b = _bytes(c[0])
        var got = String()
        for p in range(len(b) + 1):
            var e = char_end(Span(b), p)
            got += String(e, " ")
            assert_equal(inside_char(Span(b), p), e != p, c[0])
        assert_equal(got, c[1], c[0])


def test_character_steps_against_the_decoder() raises:
    # Every text of four of these bytes, which are the ones at the edges of
    # what may follow what.
    var edge = _bytes("41 80 8F 90 9F A0 BF C1 C2 DF E0 E1 ED EE EF F0 F4 F5")
    var b = _bytes("41 41 41 41")
    var wrong = 0
    for n in range(len(edge) ** 4):
        var k = n
        for i in range(4):
            b[i] = edge[k % len(edge)]
            k //= len(edge)
        # A character can only begin where the last one ended.
        var ends = Array[Int, 5](fill=-1)
        var p = 0
        var cp = 0
        while p < 4:
            var e = p + max(1, _utf8_decode_at(Span(b), p, 4, cp))
            for q in range(p + 1, e):
                ends[q] = e
            p = e
        for p in range(5):
            wrong += Int(char_end(Span(b), p) != max(p, ends[p]))
            if p < 4:
                wrong += Int(
                    next_boundary(Span(b), p) != max(p + 1, ends[p + 1])
                )
    assert_equal(wrong, 0)


def test_which_patterns_have_a_byte_part() raises:
    var cases: List[Tuple[String, Bool]] = [
        ("(?u)a(?-u:\\xa9)", True),
        ("(?u)(?-u:.)", True),
        ("(?u)(?-u:[^a])", True),
        ("(?u)(?i:x(?-u:(?:a|[\\x7f-\\x80])))", True),
        ("(?u)(?-u:a\\w[\\x00-\\x7f]\\b)", False),  # ASCII either way
        ("(?u)(?-u:[^\\x80-\\xff])", False),
        ("(?u)\\xa9", False),
        ("(?u)(?i-u:k)", False),
        ("\\xa9.", False),  # byte mode throughout
        ("a(?u:é(?-u:\\xa9))", False),
    ]
    for c in cases:
        var ast = parse(c[0])
        var flags = ast.flags
        assert_equal(build_nfa(ast^, flags).byte_part, c[1], c[0])


def test_pike_starts_at_any_byte() raises:
    var ax = _bytes("78 C3 A9 78")
    assert_equal(_pike("(?u)(?-u:\\xa9)x", ax), "2-4")
    assert_equal(_pike("(?u)(?-u:.)x", ax), "2-4")
    # Inside a character an empty match is none, and hides what would be
    # taken only after it; what comes before it does not go away.
    assert_equal(_pike("(?u)(?:$|\\B|(?-u:\\xa9))", ax), "4-4")
    assert_equal(_pike("(?u)(?:(?-u:\\xa9)|\\B)", ax), "2-3")
    assert_equal(_pike("(?u)(?:(?-u:\\xa9)y|\\B)", ax), "-1--1")
    # ... but where the caller starts, it counts.
    assert_equal(_pike("(?u)(?:$|\\B|(?-u:\\xa9))", ax, 2), "2-2")
    # A stray byte is not inside a character.
    assert_equal(_pike("(?u)y|\\B", _bytes("78 C3 A9 A9 78")), "3-3")


def test_byte_mode_from_half_way() raises:
    # `(?-u)` behind content: bytes from there to the end of the group.
    # The offsets are regex's.
    var stray = _bytes("C3 A9 A9")
    var ax = _bytes("78 C3 A9 78")
    assert_equal(_pike("(?u)a|(?-u)\\xa9", stray), "1-2")
    assert_equal(_pike("(?u)é(?-u)\\xa9", stray), "0-3")
    assert_equal(_pike("(?u)x(?-u)[^a]", ax), "0-2")
    assert_equal(_pike("(?u)(x(?-u).).", ax), "-1--1")
    assert_equal(_pike("(?u)(x(?-u).)(?-u).", ax), "0-3")
    assert_equal(_pike("(?u)(x(?-u).(?u)y|.).", ax), "0-3")
    # Under (*UCP) the classes and `\\b` are ASCII there.
    var ee = _bytes("C3 A9 C3 A9")
    assert_equal(_pike("(*UCP)(*UTF8)é\\w", ee), "0-4")
    assert_equal(_pike("(*UCP)(*UTF8)é(?-u)\\w", ee), "-1--1")
    assert_equal(_pike("(*UCP)(*UTF8)é\\B", ee), "0-2")
    assert_equal(_pike("(*UCP)(*UTF8)x|(?-u)\\b", ee), "-1--1")


def test_dfa_lane() raises:
    comptime R = Regex["(?u)a|(?-u)\\xa9+x?"]
    assert_true(R._use_lf_dfa)
    var re = R()
    var b = _bytes("78 C3 A9 78 A9 A9 61 E6 97 A9")
    assert_equal(_show(re.spans(Span(b))), "2-4 4-6 6-7 9-10 ")
    assert_true(re.is_match(Span(b), 9))


def test_empty_matches_inside_a_character() raises:
    # `\\B` holds inside a character: the verbs refuse those of the table's
    # matches (`_lf_unrefused`, `_each_match`).
    comptime R = Regex["(?u)(?-u:\\xa9)x|\\B|(?-u:\\xc3\\xa9)a"]
    assert_true(R._refuses and R._use_lf_dfa)
    var re = R()
    # 1 and 5 are boundaries where the empty match counts, 2 finds `A9 78`,
    # 6 is refused.
    var b = _bytes("20 C3 A9 78 20 C3 A9 A9")
    var want = "0-0 1-1 2-4 5-5 7-7 8-8 "
    assert_equal(_show(re.spans(Span(b))), want)
    var steps = List[Tuple[Int, Int]]()
    for m in re.iter(Span(b)):
        steps.append((m.start, m.end))
    assert_equal(_show(steps), want)
    steps.clear()
    for m in re._pike_finditer(StringSpan(unsafe_from_utf8=Span(b))):
        steps.append((m.start, m.end))
    assert_equal(_show(steps), want)
    # One search: from inside the character the caller's start counts.
    var s = re.search(Span(b), 6)
    assert_equal(s.start, 6)
    assert_equal(s.end, 6)
    # Nothing but refused ones: the Pike VM finishes a search after 32.
    var pairs = String("b\u00e9") * 40
    assert_equal(re.search(pairs).span(), (120, 120))
    assert_false(re.search(pairs + "b").matched)
    assert_equal(re.count(pairs), 1)
    # In `x é x` nothing matches: `\\B` holds at 2 only.
    b = _bytes("78 C3 A9 62")
    assert_equal(_show(re.spans(Span(b))), "")
    assert_false(re.search(Span(b), 1).matched or re.is_match(Span(b), 1))


def test_boundary_behind_a_stray_byte() raises:
    # No byte part, but an empty match: the step to the next character has
    # to stop at a byte that belongs to none.
    var re = Regex["(?u)\\B"]()
    var b = _bytes("C3 A9 A9 E6 97")
    assert_equal(_show(re.spans(Span(b))), "0-0 2-2 3-3 4-4 5-5 ")


def test_in_a_set() raises:
    # A pattern with a byte part reports ends inside a character. One that
    # can match empty has them confirmed; `é` keeps the plain gate.
    comptime S = RegexSet[
        ["(?u)(?-u:\\xc3)", "(?u)(?-u:\\xc3)x?|\\B", "(?u)é|\\B"], True
    ]
    comptime ids = S._confirm_ids
    assert_equal(materialize[ids](), [1])
    var db = S()
    var b = _bytes("78 C3 A9 78")
    var out = String()
    for m in db.scan_som(Span(b)):
        out += String(m.id, "@", m.start, "-", m.end, " ")
    assert_equal(out, "0@1-2 1@1-2 2@1-3 ")
    # Ends where only an empty match does are dropped inside a character.
    b = _bytes("78 E6 97 A5 78")
    assert_equal(len(db.scan_som(Span(b))), 0)


def test_handover_inside_a_character() raises:
    # The walk that starts at 1, inside the character, spends its budget; the
    # Pike VM goes on from there, where an empty match is still none.
    comptime R = Regex["(?u)(?:(?-u:(?:[\\xa9a]+)+)(?=b)|\\B)"]
    assert_false(R._use_lf_dfa or R._use_dfa_span)
    var b = _bytes("C3 A9")
    b.resize(62, 0x61)
    var re = R()
    var sp = re.spans(Span(b))
    assert_equal(sp[0][0], 0)
    assert_equal(sp[1][0], 3)
    assert_equal(len(sp), 60)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
