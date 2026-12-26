"""`Regex[p].explain()`: the engine-selection report.

`explain()` re-derives nothing — it prints the selection flags — so each
test here pins a line of the text NEXT TO the flag it mirrors: if a lane
is renamed, reordered or added in `match()` / `search()` and
`_explain_text` is not updated, the two stop agreeing here. The format
itself (keys, order, one line per fact) is pinned once, on the example
the docstring and the README show.

The patterns are small on purpose: this file pays for one pattern per
engine name and nothing else.
"""

from emberregex import Regex, RegexFlags
from emberregex.ast import AnchorKind
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_equal, assert_false, assert_true, TestSuite


def _has(text: String, line: String) raises:
    """`line` is one whole line of `text`."""
    assert_true(("\n" + line + "\n") in ("\n" + text), "no line: " + line)


def test_explain_format_capture_lane() raises:
    # The whole text, keys in their documented order, every line ended by
    # a newline. `(\d+)-(\d+)`: match() on the backtracker, the search
    # verbs on the DFA-bounded capture lane.
    comptime R = Regex["(\\d+)-(\\d+)"]
    assert_true(R._use_dfa_span)
    assert_false(R._use_onepass)
    assert_true(R._use_fp and R._lf_pivot[0] >= 0)
    comptime sheng = (" (Sheng, 16 lanes)" if R._use_lf_sheng else "")
    assert_equal(
        R.explain(),
        String(
            "pattern: (\\d+)-(\\d+)\n",
            "flags: none\n",
            "mode: bytes\n",
            "groups: 2\n",
            "group names: none\n",
            "nfa states: 10\n",
            "match engine: backtracker\n",
            "match fallback: Pike VM\n",
            "search engine: leftmost-first DFA + backtracker captures",
            sheng,
            "\n",
            "search fallback: Pike VM\n",
            "prefilter: fingerprint, pivot byte\n",
            'required byte: "-"\n',
            "start anchor: none\n",
            "dfa states: classic=4 leftmost-first=4 reverse=4\n",
        ),
    )


def test_explain_literal_and_dfa_lanes() raises:
    comptime L = Regex["hell"]
    assert_true(L._strategy.use_simd_literal)
    _has(L.explain(), "match engine: SIMD literal")
    _has(L.explain(), "search engine: SIMD literal")
    _has(L.explain(), "prefilter: none")
    _has(L.explain(), "dfa states: classic=- leftmost-first=- reverse=-")

    # A capture-free DFA pattern: the classic table (or its Sheng walker)
    # for match(), the leftmost-first lane for the search verbs.
    comptime D = Regex["^[a-z]+\\d+", RegexFlags(RegexFlags.IGNORECASE)]
    assert_true(D._strategy.use_eager_dfa)
    assert_true(D._use_lf_dfa)
    assert_equal(D._strategy.start_anchor, AnchorKind.bol)
    var d = D.explain()
    _has(d, "pattern: ^[a-z]+\\d+")
    _has(d, "flags: i")
    _has(d, "start anchor: ^")
    _has(d, "prefilter: none")
    _has(d, "match fallback: none")
    comptime if D._strategy.use_sheng:
        _has(d, "match engine: Sheng DFA (16 lanes)")
    else:
        _has(d, "match engine: eager DFA")
    comptime if D._use_lf_sheng:
        _has(d, "search engine: leftmost-first DFA (Sheng, 16 lanes)")
    else:
        _has(d, "search engine: leftmost-first DFA")

    # A literal alternation is Teddy's where a byte shuffle exists.
    comptime T = Regex["cat|dog"]
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(T._strategy.use_teddy)
        _has(T.explain(), "match engine: Teddy")
        _has(T.explain(), "search engine: Teddy")
    else:
        assert_false(T._strategy.use_teddy)


def test_explain_capture_engines() raises:
    # One-pass: match() and the capture fill of the search verbs.
    comptime O = Regex["(?:([a-z])|(\\d)|;)+"]
    assert_true(O._use_onepass)
    assert_true(O._use_dfa_span)
    var o = O.explain()
    _has(o, "match engine: one-pass DFA")
    _has(o, "match fallback: none")
    assert_true("search engine: leftmost-first DFA + one-pass captures" in o)
    _has(o, "search fallback: none")

    # A backreference: the backtracker with no Pike VM behind it, and
    # the names of the groups by number.
    comptime B = Regex["(?P<word>\\w+) (?<again>\\1)"]
    assert_true(B._has_backref)
    assert_false(B._use_lf_lane)
    var b = B.explain()
    _has(b, "groups: 2")
    _has(b, "group names: 1=word 2=again")
    _has(b, "match engine: backtracker")
    _has(b, "match fallback: heap-stack backtracker")
    _has(b, "search engine: backtracker")
    _has(b, "search fallback: heap-stack backtracker")
    _has(b, 'required byte: " "')
    _has(b, "dfa states: classic=- leftmost-first=- reverse=-")


def test_explain_lazy_dfa_and_prefilters() raises:
    # The classic determinization passes its state cap: lazy DFA for
    # match(), the lazy leftmost-first DFA for the search verbs.
    comptime Z = Regex["(?:a|b)*a(?:a|b){8}"]
    assert_true(Z._use_lazy_dfa)
    assert_true(Z._use_lazy_lf)
    var z = Z.explain()
    _has(z, "match engine: lazy DFA")
    _has(z, "match fallback: Pike VM")
    _has(z, "search engine: lazy leftmost-first DFA")
    _has(z, "search fallback: Pike VM")

    # Prefilter vocabulary: a caseless literal prefix on the backtracker,
    # a required inner literal on the leftmost-first lane.
    comptime P = Regex["(?i)hello(?=!)"]
    assert_true(P._use_scan_filter)
    assert_false(P._use_lf_lane)
    _has(P.explain(), 'prefilter: literal prefix "hello" (caseless)')
    comptime I = Regex["\\w+\\.txt"]
    assert_true(I._use_rev_inner)
    assert_true('prefilter: reverse-inner literal ".txt"' in I.explain())
    # A verbose pattern stays on one line.
    _has(
        Regex["(?x) a b+  # note\n c"].explain(),
        "pattern: (?x) a b+  # note\\n c",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
