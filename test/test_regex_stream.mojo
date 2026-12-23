"""RegexStream: `spans()` over text delivered in pieces.

tools/stream_oracle.py compares random patterns and cuts with Python; what
is pinned here is every way to cut a few texts, WHEN a match is reported,
and how much text a stream keeps."""

from std.testing import assert_equal, assert_false, assert_raises, assert_true
from std.testing import TestSuite
from emberregex import Regex, RegexStream
from emberregex.ast import AnchorKind
from emberregex.nfa import NFA, NFAStateKind, build_nfa
from emberregex.parser import parse
from emberregex.stream import _stream_refusal

comptime EMAIL = "[a-z]+@[a-z]+"


def _every_cut[p: String](text: String, matches: Int) raises:
    """Every cut into two and three pieces, empty ones included, gives the
    spans of the whole."""
    var re = Regex[p]()
    var want = re.spans(text)
    assert_equal(len(want), matches, p)
    var b = text.as_bytes()
    for i in range(len(b) + 1):
        for j in range(i, len(b) + 1):
            var st = RegexStream[p]()
            var got = st.scan(b[:i])
            got.extend(st.scan(b[i:j]))
            got.extend(st.scan(b[j:]))
            got.extend(st.close())
            assert_equal(got, want, String(p, " cut at ", i, " and ", j))


def test_every_cut_gives_the_spans_of_the_whole() raises:
    # The start comes from text an earlier piece brought.
    _every_cut[EMAIL]("ab@cd x@ y@z", 2)
    # An end that waits for a better one, and the text behind it read again.
    _every_cut["a.*b|a"]("aab a\naa cb", 3)
    # Anchors at a cut: the byte in front of it, and the one behind.
    _every_cut["(?m)^b+$"]("b\nbb a\nbbb", 2)
    _every_cut["\\bab\\b"]("ab abc _ab ab", 2)
    # The state behind an `a` is the start state, so "back at the start"
    # does not mean that nothing has begun.
    _every_cut["a*b"]("xaab ab b aa", 3)
    # Cuts inside characters. é is two bytes, 日 three.
    _every_cut["(?u)[é日]+."]("é日xaéé日", 2)
    # Skips a vector chunk long, and cuts on both sides of them.
    var gap = String("-") * 70
    _every_cut[EMAIL](gap + "ab@" + "c" * 70 + gap, 1)


def test_a_match_is_reported_by_the_piece_that_decides_it() raises:
    # Nothing can make "ERROR" longer.
    var st = RegexStream["ERROR"]()
    assert_equal(len(st.scan("an ERR")), 0)
    assert_equal(st.held(), 3)
    assert_equal(st.scan("OR"), [(3, 8)])
    assert_equal(st.held(), 0)
    assert_equal(st.offset(), 8)
    assert_equal(len(st.close()), 0)
    # A word can go on, and `\\b` asks for the next byte: one piece later.
    var word = RegexStream[EMAIL]()
    assert_equal(len(word.scan("a@b")), 0)
    assert_equal(word.scan(" "), [(0, 3)])
    # README's example, further into the same stream.
    assert_equal(len(word.scan("mail bob@exa")), 0)
    assert_equal(word.scan("mple, or not"), [(9, 20)])
    var edge = RegexStream["\\bab\\b"]()
    assert_equal(len(edge.scan("ab")), 0)
    assert_equal(edge.scan(" ab"), [(0, 2)])
    assert_equal(edge.close(), [(3, 5)])


def test_kept_text_is_what_a_match_could_begin_in() raises:
    # `a{3}b` in a run of `a`: never back at the start state, but three
    # bytes are all that counts.
    var a = RegexStream["a{3}b"]()
    var kb = String("a") * 1024
    for _ in range(100):
        assert_equal(len(a.scan(kb)), 0)
        assert_equal(a.held(), 3)
    assert_equal(a.scan("b"), [(100 * 1024 - 3, 100 * 1024 + 1)])
    # Words and spaces only: some word is always under way, and the ones
    # that no match can begin in any more go.
    var h = RegexStream["\\w+\\s+Holmes"]()
    for _ in range(500):
        assert_equal(len(h.scan("so many words ")), 0)
        assert_true(h.held() <= 28)
    assert_equal(h.scan("Holmes"), [(6994, 7006)])
    # The word is needed until it ends; pieces of one byte.
    var w = RegexStream[EMAIL]()
    for i in range(300):
        assert_equal(len(w.scan("x")), 0)
        assert_true(w.held() > i)
    for _ in range(301):
        assert_equal(len(w.scan(".")), 0)
    assert_equal(w.held(), 0)
    # `^ab` is over with the first byte that does not fit, for good.
    var line = RegexStream["^ab"]()
    assert_equal(len(line.scan("aab")), 0)
    assert_equal(line.held(), 0)
    assert_equal(len(line.scan("ab")), 0)
    assert_equal(line.held(), 0)


def test_max_hold() raises:
    var st = RegexStream["(?s)a.*?z", max_hold=8]()
    # One piece that completes a match and goes over the limit: the match
    # is returned, the next call says that the stream has lost its text.
    assert_equal(st.scan("-a12345678z a12345678"), [(1, 11)])
    assert_equal(st.held(), 0)
    with assert_raises(contains="max_hold"):
        _ = st.scan("z")
    with assert_raises(contains="max_hold"):
        _ = st.close()
    st.reset()
    assert_equal(st.offset(), 0)
    # Eight bytes are within it, and what it finds is not held any more.
    assert_equal(len(st.scan("a1234567")), 0)
    assert_equal(st.scan("z a"), [(0, 9)])
    assert_equal(st.scan("z"), [(10, 12)])


def test_close_reset_and_copy() raises:
    var st = RegexStream[EMAIL]()
    assert_equal(len(st.scan("a@b")), 0)
    var fork = st.copy()
    assert_equal(st.close(), [(0, 3)])
    with assert_raises(contains="after close()"):
        _ = st.scan("x")
    with assert_raises(contains="after close()"):
        _ = st.close()
    st.reset()
    assert_equal(st.scan("c@d."), [(0, 3)])
    assert_equal(fork.scan("cd."), [(0, 5)])


def test_refusals() raises:
    def why(p: String) raises -> String:
        var ast = parse(p)
        var flags = ast.flags
        return _stream_refusal(build_nfa(ast^, flags))

    # (The compile error itself: test/compile_fail/regex_stream_*.mojo.)
    assert_true("backreference" in why("(a)\\1"))
    assert_true("lookaround" in why("a(?=b)"))
    assert_true("lookaround" in why("(?<!a)b"))
    assert_true("atomic" in why("(?>a+)ab"))
    assert_true("empty" in why("a*"))
    assert_true("behind a multiline '$'" in why("(?m)a$\\nb"))
    assert_true("right behind a '$'" in why("(?m)a$^"))
    assert_true("right behind a word" in why("a\\b^b|c"))
    for p in ["(a|b)+?c", "(?m)^a$", "\\ba\\B", "(?u)é+"]:
        assert_equal(why(p), "")
    # An anchor nobody told the stream about, and a flag that says no.
    var ast = parse("^a")
    var flags = ast.flags
    var nfa = build_nfa(ast^, flags)
    for i in range(len(nfa.states)):
        if nfa.states[i].kind == NFAStateKind.anchor:
            nfa.states[i].anchor_type = AnchorKind.none
    assert_true("anchor" in _stream_refusal(nfa))
    var off = build_nfa(parse("ab"), flags)
    assert_equal(_stream_refusal(off), "")
    off.can_use_dfa = False
    assert_true("no DFA" in _stream_refusal(off))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
