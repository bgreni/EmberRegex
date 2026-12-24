"""Latin-1-range (U+0080..U+00FF) literals in UTF-8 mode.

Mined from Hyperscan's utf8 corpus (hscollider 80008/80021/84xxx): a
codepoint literal in this range under (?u) must compile to its UTF-8
byte SEQUENCE — the old `> 255` guard left it a raw single byte, which
never matches the encoded character and falsely matches stray
continuation bytes. Kept out of test_utf8.mojo to stay off that file's
critical path.
"""

from emberregex import Regex, RegexSet
from emberregex.set_pike import set_pike_scan
from emberregex.utf8 import backref_icase_unicode, case_orbit
from std.testing import assert_true, assert_false, assert_equal, TestSuite


def test_latin1_literal_encodes_to_utf8() raises:
    # Python: re.search(r'(?u)æ\xff', 'xæÿy') -> byte span (1, 5).
    # Covers both a raw multi-byte char (æ) and \xHH >= 0x80 (\xff = ÿ).
    var re = Regex["(?u)æ\\xff"]()
    var input = "xæÿy"
    var m = re.search(input)
    assert_true(m.matched)
    assert_equal(m.start, 1)
    assert_equal(m.end, 5)


def test_latin1_literal_not_a_raw_byte() raises:
    # µ = U+00B5. Under the old raw single-byte lowering, (?u)(?i)µ
    # matched any stray 0xB5 CONTINUATION byte (hscollider 84006 showed
    # phantom ends inside Greek characters). ῡ (U+1FE1) encodes as
    # E1 BF A1 — no 0xB5 — while ε (U+03B5) is CE B5: its second byte
    # would have matched under the bug.
    var re = Regex["(?u)(?i)µ"]()
    var m = re.search("xεµ")
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.end, 5)


def test_icase_unicode_is_simple_case_folding() raises:
    # (?iu) is simple case folding, as in Rust: a character matches its
    # whole case orbit — Cyrillic pairs, and ASCII `s`/`k` also `ſ` and
    # the Kelvin sign (3 bytes) — and a negated class rejects the orbit.
    var re = Regex["(?iu)ш[k]s[^а-я]"]()
    assert_true(re.match("Шkſ1").matched)
    assert_true(re.match("шKS!").matched)
    assert_false(re.match("ШKsП").matched)
    assert_false(re.match("Шxs1").matched)
    # The orbits themselves, regex-syntax's (Rust). `İ` and `ı` are no case
    # of `i`, nor of each other; the last two came with Unicode 16.0 and
    # 17.0. `[` stands between Z and a, U+10FFFF behind every cased
    # character: neither has another case.
    assert_equal(case_orbit(0x69), [0x49, 0x69])
    assert_equal(case_orbit(0x130), [0x130])
    assert_equal(case_orbit(0x131), [0x131])
    assert_equal(case_orbit(0x3B9), [0x345, 0x399, 0x3B9, 0x1FBE])
    assert_equal(case_orbit(0x1FD3), [0x390, 0x1FD3])
    assert_equal(case_orbit(0x1C89), [0x1C89, 0x1C8A])
    assert_equal(case_orbit(0x16EA0), [0x16EA0, 0x16EBB])
    assert_equal(case_orbit(0x4B), [0x4B, 0x6B, 0x212A])
    assert_equal(case_orbit(0x5B), [0x5B])
    assert_equal(case_orbit(0x10FFFF), [0x10FFFF])


def test_icase_unicode_backref_folds_as_the_literal_does() raises:
    # A backreference compares by simple case folding, like the literal
    # (fancy-regex 0.22 gives these spans). The sides may differ in byte
    # length, either way round, so what the reference consumed is not the
    # group's length. Each entry repeats a letter at offset 1, which its
    # number says the group ends at.
    var re = Regex["(?iu)(ш|s|k|σ|µ|i)\\1$"]()
    var cases: List[Tuple[String, Int]] = [
        ("шШ", 3),
        ("sS", 2),
        ("sſ", 2),
        ("ſs", 3),
        ("k\u212a", 2),
        ("\u212aK", 4),
        ("σς", 3),
        ("ςΣ", 3),
        ("\u00b5\u03bc", 3),
        ("\u039c\u00b5", 3),
    ]
    for c in cases:
        var m = re.search("-" + c[0])
        assert_equal(m.start, 1, c[0])
        assert_equal(m.end, 1 + c[0].byte_length(), c[0])
        assert_equal(m.slots[1], c[1], c[0])
    for s in ["i\u0131", "i\u0130", "sσ", "s\u017fx", "k\u212b"]:
        assert_false(re.search(s).matched, s)
    # `k` and an overlong `k`: malformed bytes are no character at all.
    var overlong: List[Byte] = [0x6B, 0xC1, 0xAB]
    assert_false(re.search(Span(overlong)).matched)


def test_backref_malformed_bytes_equal_only_themselves() raises:
    # `backref_icase_unicode` on a two-part buffer: the group's bytes, then
    # the bytes the reference is tried on. A byte that is not part of a
    # well-formed sequence is no codepoint: E9 is not U+00E9, nor E9's
    # other case. It repeats as itself and as nothing else.
    def repeats(group: List[Byte], then: List[Byte]) raises -> Bool:
        var b = group.copy()
        b.extend(Span(then))
        var end = backref_icase_unicode(Span(b), 0, len(group), len(group))
        assert_true(end == -1 or end == len(b))
        return end != -1

    var e_acute: List[Byte] = [0xC3, 0xA9]
    assert_true(repeats(e_acute, e_acute))
    assert_true(repeats(e_acute, [0xC3, 0x89]))
    assert_false(repeats(e_acute, [0xE9]))
    assert_false(repeats(e_acute, [0xC9]))
    assert_false(repeats(e_acute, [0xC3]))
    assert_false(repeats([0xC2, 0xB5], [0xB5]))
    assert_false(repeats([0x61], [0xC1, 0xA1]))  # overlong "a"
    # Overlong at four bytes is no U+FFFF either.
    assert_false(repeats([0xF0, 0x8F, 0xBF, 0xBF], [0xEF, 0xBF, 0xBF]))
    assert_true(repeats([0xF0, 0x90, 0x90, 0x80], [0xF0, 0x90, 0x90, 0xA8]))
    assert_true(repeats([0x61, 0x62], [0x41, 0x42]))
    assert_false(repeats([0x61, 0x62], [0x41, 0x43]))
    assert_false(repeats([0x61, 0x62], [0x41]))  # the input ends first
    assert_true(repeats([0xE9], [0xE9]))
    assert_false(repeats([0xE9], [0xC9]))
    assert_true(repeats([0xED, 0xA0, 0x80], [0xED, 0xA0, 0x80]))
    # The group ends inside a sequence of the input: its last byte is a
    # malformed one, whatever follows it.
    var twice: List[Byte] = [0xC3, 0xA9, 0xC3, 0xA9]
    assert_equal(backref_icase_unicode(Span(twice), 0, 1, 2), 3)


def test_set_unicode_empty_matches_on_boundaries() raises:
    # All-ends reports of a vacuous (*UTF8) pattern must stay on
    # codepoint boundaries: (*UTF8)A* over "Aģ" reports ends {0,1,3} —
    # never byte 2, the middle of the two-byte ģ. No engine (PCRE2/utf,
    # Hyperscan, Python, Rust) ever reports a mid-codepoint offset.
    var db = RegexSet[["(*UTF8)A*"], True]()
    var reports = db.scan("Aģ")
    assert_equal(len(reports), 3)
    assert_equal(reports[0].end, 0)
    assert_equal(reports[1].end, 1)
    assert_equal(reports[2].end, 3)


def test_set_unicode_gate_is_a_boundary_test_not_a_byte_test() raises:
    # Same set as above (free). An offset is mid-codepoint only when it
    # falls strictly inside a WELL-FORMED multi-byte sequence. "A" then
    # a stray 0x80 is invalid UTF-8, and the non-empty match "A" ending
    # at 1 is real — Rust regex::bytes and the single-pattern lane both
    # report it — so the gate must not drop it just because input[1] is
    # a continuation byte.
    var db = RegexSet[["(*UTF8)A*"], True]()
    var stray: List[Byte] = [0x41, 0x80]
    var got = db.scan(Span(stray))
    var saw_one = False
    for r in got:
        if r.end == 1:
            saw_one = True
    assert_true(saw_one, "match ending before a stray 0x80 is kept")
    # And the engine agrees with the tagged Pike oracle when the input
    # STARTS with a continuation byte: offset 0 is always a boundary.
    var lead: List[Byte] = [0x80, 0x41]
    var eng = db.scan(Span(lead))
    var oracle = set_pike_scan(db._nfa, Span(lead))
    assert_equal(len(eng), len(oracle))
    for i in range(len(eng)):
        assert_equal(eng[i].id, oracle[i].id)
        assert_equal(eng[i].end, oracle[i].end)
    assert_equal(eng[0].end, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
