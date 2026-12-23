"""Correctness tests mirroring the benchmark suite in `bench/bench.mojo`.

Each benchmark pattern in `bench.mojo` should have a matching test here that
asserts the bench's input actually matches (or doesn't match) as expected.
Without this, a benchmark could silently time the no-match path and produce
meaningless numbers. When you add a new bench, add a corresponding test here.
"""

from emberregex import Regex, RegexStream
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE, HAS_WIDE_BYTE_SHUFFLE
from std.testing import assert_true, assert_false, assert_equal, TestSuite


# ---------------------------------------------------------------------------
# DFA-equivalent matching
# ---------------------------------------------------------------------------


def test_bench_dfa_literal_match() raises:
    var re = Regex["abcdefghij"]()
    assert_true(re.match("abcdefghij").matched)


def test_bench_dfa_quantifier_bounded() raises:
    var re = Regex["[a-z]{5,10}[0-9]{3,5}"]()
    assert_true(re.match("abcdefg1234").matched)
    assert_false(re.match("abc1234").matched)


def test_bench_explicit_case_range() raises:
    var re = Regex["[a-zA-Z]+"]()
    assert_true(re.match("HeLLoWoRLdFoOBaR").matched)


def test_bench_ignorecase() raises:
    var re = Regex["(?i)[a-z]+"]()
    assert_true(re.match("HeLLoWoRLdFoOBaR").matched)


def test_bench_simd_literal_search() raises:
    # The bench `simd_literal_search` searches make_lines(100) ++ \n ++ "a"*SIMD_W.
    # Verify the literal is findable; we use a small fixed literal here.
    var re = Regex["aaaaaaaaaaaaaaaa"]()  # 16 a's
    var haystack = "line 0 some text\nline 1 some text\naaaaaaaaaaaaaaaa"
    var r = re.search(haystack)
    assert_true(r.matched)


def test_bench_dotstar_1K() raises:
    var re = Regex[".*x"]()
    var input = "a" * 1000 + "x"
    assert_true(re.match(input).matched)


def test_bench_nested_quantifier() raises:
    var re = Regex["([a-z]+[0-9]+)+x"]()
    assert_true(re.match("abc123def456ghi789x").matched)


# ---------------------------------------------------------------------------
# Captures
# ---------------------------------------------------------------------------


def test_bench_static_nested_groups() raises:
    var re = Regex["((\\w+)(-(\\w+))*)@(\\w+)"]()
    var input = "foo-bar-baz@host"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "foo-bar-baz")
    assert_equal(r.group_str(input, 5), "host")
    # The same pattern searched: its DFA returns to the start state on
    # `-`, so the pivot prefilter (`@`) must stay off — a backward `\\w`
    # run from the `@` found "baz@host" (10, 18). CPython values.
    assert_true(Regex["((\\w+)(-(\\w+))*)@(\\w+)"]._use_dfa_span)
    assert_true(Regex["((\\w+)(-(\\w+))*)@(\\w+)"]._lf_pivot[0] < 0)
    var padded = "x foo-bar-baz@host y"
    var s = re.search(padded)
    assert_true(s.matched)
    assert_equal(s.start, 2)
    assert_equal(s.end, 18)
    assert_equal(s.group_str(padded, 1), "foo-bar-baz")
    assert_equal(s.group_str(padded, 4), "baz")


def test_bench_search_date_capture() raises:
    var re = Regex["(\\d{4})-(\\d{2})-(\\d{2})"]()
    var input = "x" * 200 + "2026-03-21" + "y" * 200
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 200)
    assert_equal(r.group_str(input, 1), "2026")
    assert_equal(r.group_str(input, 2), "03")
    assert_equal(r.group_str(input, 3), "21")


# ---------------------------------------------------------------------------
# Real-world patterns
# ---------------------------------------------------------------------------


def test_bench_log_parse() raises:
    var re = Regex[
        "(\\d{4}-\\d{2}-\\d{2}) (\\d{2}:\\d{2}:\\d{2}) \\[(\\w+)\\] (.*)"
    ]()
    var input = "2026-03-21 14:30:05 [ERROR] Connection timeout after 30s"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "2026-03-21")
    assert_equal(r.group_str(input, 2), "14:30:05")
    assert_equal(r.group_str(input, 3), "ERROR")
    assert_equal(r.group_str(input, 4), "Connection timeout after 30s")


def test_bench_email_search_2KB() raises:
    # Mirrors bench_static_email_search_2KB: haystack of make_lines-style
    # text (whose words are false candidates for the identifier charset
    # before '@') with the only email buried near the end.
    var re = Regex["[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"]()
    var lines = String("")
    for i in range(80):
        lines += "line " + String(i) + " some text here\n"
    var input = lines + " contact us at first.last@example.com today"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(
        String(unsafe_from_utf8=input.as_bytes()[r.start : r.end]),
        "first.last@example.com",
    )
    assert_false(re.search(lines).matched)


def test_bench_email_search_long_tokens() raises:
    # Mirrors bench_static_email_search_long_tokens: long non-matching
    # identifier tokens, one real email at the end. Exercises the
    # search-run-skip path.
    var re = Regex["[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}"]()
    var tok = String("abcdefghij0123456789abcdefghij0123456789")
    var parts = List[String]()
    for _ in range(40):
        parts.append(tok)
    var input = String(" ").join(parts) + " user@example.com"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(
        String(unsafe_from_utf8=input.as_bytes()[r.start : r.end]),
        "user@example.com",
    )
    # No email at all: the skip must not produce a false match.
    var only_tokens = String(" ").join(parts)
    assert_false(re.search(only_tokens).matched)


def test_bench_csv_fields() raises:
    var re = Regex["[^,]+"]()
    var input = "field1,field2,field3,field4,field5,field6,field7,field8"
    var results = re.findall(input)
    assert_equal(len(results), 8)
    assert_equal(results[0], "field1")
    assert_equal(results[7], "field8")


def test_bench_url_parse() raises:
    var re = Regex["(https?|ftp)://([^/\\s]+)(/[^\\s]*)?"]()
    var input = "https://www.example.com/path/to/page?q=1&r=2"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "https")
    assert_equal(r.group_str(input, 2), "www.example.com")
    assert_equal(r.group_str(input, 3), "/path/to/page?q=1&r=2")


def test_bench_phone() raises:
    var re = Regex["\\(?\\d{3}\\)?[-.\\s]?\\d{3}[-.\\s]?\\d{4}"]()
    assert_true(re.match("(555) 123-4567").matched)
    assert_true(re.match("555-123-4567").matched)
    assert_true(re.match("555.123.4567").matched)


def test_bench_hex_color() raises:
    var re = Regex["#[0-9a-fA-F]{6}"]()
    assert_true(re.match("#1a2B3c").matched)
    assert_false(re.match("#xyz123").matched)


def test_bench_semver() raises:
    var re = Regex["(\\d+)\\.(\\d+)\\.(\\d+)(?:-(\\w+(?:\\.\\w+)*))?"]()
    var input = "12.34.56-beta.1"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "12")
    assert_equal(r.group_str(input, 2), "34")
    assert_equal(r.group_str(input, 3), "56")
    assert_equal(r.group_str(input, 4), "beta.1")


def test_bench_key_value_findall() raises:
    var re = Regex["(\\w+)=(\\S+)"]()
    var input = "host=localhost port=5432 db=mydb user=admin timeout=30"
    var results = re.findall(input)
    # findall returns the first capture group when groups are present
    assert_equal(len(results), 5)
    assert_equal(results[0], "host")
    assert_equal(results[4], "timeout")


def test_bench_html_tag_findall() raises:
    var re = Regex["<(\\w+)[^>]*>"]()
    var input = (
        "<html><head><title>Test</title></head><body><div"
        ' class="x"><p>Hello</p><a href="#">Link</a></div></body></html>'
    )
    var results = re.findall(input)
    # html, head, title, body, div, p, a — 7 opening tags
    assert_equal(len(results), 7)


def test_bench_log_search_bulk() raises:
    var re = Regex["\\[ERROR\\].*"]()
    var input = (
        "2026-03-21 14:30:05 [INFO] line 0\n"
        "2026-03-21 14:30:05 [INFO] line 1\n"
        "2026-03-21 14:30:05 [ERROR] Something broke\n"
        "2026-03-21 14:30:05 [INFO] line 3"
    )
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(re.findall(input)[0], "[ERROR] Something broke")


# ---------------------------------------------------------------------------
# Throughput
# ---------------------------------------------------------------------------


def test_bench_throughput_class_10KB() raises:
    var re = Regex["[xyz]+"]()
    var input = "a" * 9990 + "xyzxyzxyz"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 9990)
    assert_equal(r.end, 9999)


# ---------------------------------------------------------------------------
# Named groups
# ---------------------------------------------------------------------------


def test_bench_named_group_date() raises:
    var re = Regex["(?P<year>\\d{4})-(?P<month>\\d{2})-(?P<day>\\d{2})"]()
    var input = "2026-03-21"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "2026")
    assert_equal(r.group_str(input, 2), "03")
    assert_equal(r.group_str(input, 3), "21")


def test_bench_named_group_email() raises:
    var re = Regex["(?P<a>\\w+)@(?P<b>\\w+)\\.(?P<c>\\w+)"]()
    var input = "user@example.com"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "user")
    assert_equal(r.group_str(input, 2), "example")
    assert_equal(r.group_str(input, 3), "com")


# ---------------------------------------------------------------------------
# Alternation scaling
# ---------------------------------------------------------------------------


def test_bench_alternation_4() raises:
    var re = Regex["alpha|beta|gamma|delta"]()
    assert_true(re.match("delta").matched)
    assert_true(re.match("alpha").matched)
    assert_false(re.match("epsilon").matched)


def test_bench_alternation_4_search_2KB() raises:
    # Mirrors bench_alternation_4_search_2KB: haystack of make_lines-style
    # text ("line N some text here") whose only match is a trailing
    # " delta".
    var re = Regex["alpha|beta|gamma|delta"]()
    var lines = String("")
    for i in range(80):
        lines += "line " + String(i) + " some text here\n"
    var input = lines + " delta"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.end, input.byte_length())
    assert_equal(r.start, input.byte_length() - 5)
    assert_false(re.search(lines).matched)


def test_bench_sheng64_alt_32_search_2KB() raises:
    # Mirrors bench_sheng64_alt_32_search_2KB: the 44-state DFA must ride
    # the 64-lane Sheng tier (that is what the row measures), the haystack
    # must contain exactly the one intended match, and it must be at the
    # very end so the row times a full scan.
    comptime P = (
        "cat|cow|dog|doe|bat|bit|fig|fin|gum|gas|hen|hex|jam|jab|kit|keg"
        "|lap|lab|mop|mob|net|nap|owl|oak|pin|pit|rat|rib|sun|sit|tap"
        "|[0-9]{3}"
    )
    comptime S = Regex[P]
    assert_false(S._strategy.use_teddy)
    comptime if HAS_WIDE_BYTE_SHUFFLE:
        assert_true(S._strategy.use_sheng)
        assert_equal(S._SHENG_CAP, 64)
    var re = S()
    var lines = String("")
    for i in range(80):
        if i > 0:
            lines += "\n"
        lines += "line " + String(i) + " some text here"
    var input = lines + " tap"
    assert_true(input.byte_length() > 1500)
    assert_false(re.search(lines).matched)
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, input.byte_length() - 3)
    assert_equal(r.end, input.byte_length())
    assert_equal(len(re.findall(input)), 1)


def test_bench_alternation_16() raises:
    var re = Regex[
        "alpha|beta|gamma|delta|epsilon|zeta|eta|theta"
        "|iota|kappa|lambda|mu|nu|xi|omicron|pi"
    ]()
    assert_true(re.match("pi").matched)
    assert_true(re.match("alpha").matched)
    assert_true(re.match("omicron").matched)


def test_bench_alternation_16_miss() raises:
    var re = Regex[
        "alpha|beta|gamma|delta|epsilon|zeta|eta|theta"
        "|iota|kappa|lambda|mu|nu|xi|omicron|pi"
    ]()
    assert_false(re.match("sigma").matched)


# ---------------------------------------------------------------------------
# Findall scaling
# ---------------------------------------------------------------------------


def test_bench_findall_dense_dot() raises:
    var re = Regex["."]()
    var input = "a" * 50
    assert_equal(len(re.findall(input)), 50)


# ---------------------------------------------------------------------------
# Split scaling
# ---------------------------------------------------------------------------


def test_bench_split_many_parts() raises:
    var re = Regex["[,;|]+"]()
    var parts = List[String]()
    for _ in range(10):
        parts.append("word")
    var input = String(",").join(parts)
    var result = re.split(input)
    assert_equal(len(result), 10)
    assert_equal(result[0], "word")
    assert_equal(result[9], "word")


# ---------------------------------------------------------------------------
# Pathological
# ---------------------------------------------------------------------------


def test_bench_pathological_dotstar_anchored() raises:
    var re = Regex["^.*x$"]()
    var input = "a" * 100 + "x"
    assert_true(re.match(input).matched)


def test_bench_pathological_dotstar_miss() raises:
    # The bench's input: a miss that passes match()'s literal-suffix
    # check (it ends in `x`), so the row times the walk to the newline.
    var re = Regex[".*x"]()
    var input = "a" * 4998 + "\nx"
    comptime suffix_len = len(Regex[".*x"]._match_suffix)
    comptime suffix_byte = Int(Regex[".*x"]._match_suffix[0])
    assert_equal(suffix_len, 1)
    assert_equal(suffix_byte, ord("x"))
    assert_false(re.match(input).matched)
    assert_true(re.match("a" * 4999 + "x").matched)


def test_bench_pathological_triple_backref() raises:
    var re = Regex["(\\w+)\\s\\1\\s\\1"]()
    assert_true(re.match("hello hello hello").matched)
    assert_false(re.match("hello hello world").matched)


def test_bench_pathological_nested_quantifier_miss() raises:
    var re = Regex["([a-z]+[0-9]+)+x"]()
    # The bench input must reach the engine, not die on match()'s literal
    # suffix check: it ends in 'x' yet still misses.
    assert_false(re.match(String("a1") * 800 + "ax").matched)
    # Same shape, but the group closes properly -> matches. Guards against the
    # bench input missing for some trivial reason (e.g. a botched suffix).
    var hit = re.match(String("a1") * 800 + "x")
    assert_true(hit.matched)
    # The general loop sends long inputs through the two-ended DFA check
    # before the backtracker (`_match_dfa_precheck`); the hit's slots are
    # still the backtracker's: the last iteration, "a1" at 1598.
    assert_true(Regex["([a-z]+[0-9]+)+x"]._match_dfa_precheck)
    assert_equal(hit.slots[0], 1598)
    assert_equal(hit.slots[1], 1600)
    # Misses decided by the forward probe (start), the reverse walk (a
    # break mid-input) — both before any backtracking.
    assert_false(re.match("!" + String("a1") * 800 + "x").matched)
    assert_false(
        re.match(String("a1") * 400 + "!" + String("a1") * 400 + "x").matched
    )


# ---------------------------------------------------------------------------
# Inline flags
# ---------------------------------------------------------------------------


def test_bench_inline_multiline_search() raises:
    var re = Regex["(?m)^error.*$"]()
    var input = "info: ok\nwarn: hmm\nerror: bad\ninfo: ok"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 19)


# ---------------------------------------------------------------------------
# Engine comparison
# ---------------------------------------------------------------------------


def test_bench_engine_dfa_no_capture() raises:
    var re = Regex["[a-z]+\\d+[a-z]+"]()
    assert_true(re.match("abc123def").matched)


def test_bench_engine_pike_with_capture() raises:
    var re = Regex["([a-z]+)(\\d+)([a-z]+)"]()
    var input = "abc123def"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "abc")
    assert_equal(r.group_str(input, 2), "123")
    assert_equal(r.group_str(input, 3), "def")


def test_bench_engine_backtrack_with_backref() raises:
    var re = Regex["([a-z]+)\\d+\\1"]()
    var input = "abc123abc"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.group_str(input, 1), "abc")


def test_bench_dotstar_search() raises:
    # bench static_dotstar_search_1K: "a"*1000 + "x" + "bbb"
    var re = Regex[".*x"]()
    var input = "a" * 1000 + "x" + "bbb"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 1001)


def test_bench_bol_alternation_miss() raises:
    # bench static_bol_alternation_miss_10KB: "x"*10_000 must not match.
    var re = Regex["^(?:ab|cd)"]()
    assert_false(re.search("x" * 10_000).matched)
    assert_true(re.search("abx").matched)


def test_bench_replace_alternation() raises:
    # bench static_replace_alternation: every cat/dog becomes pet.
    var re = Regex["cat|dog"]()
    assert_equal(
        re.replace("a cat and a dog here", "pet"), "a pet and a pet here"
    )


def test_bench_ignorecase_search() raises:
    # bench static_ignorecase_search_2KB: filler misses, tail hits.
    var re = Regex["(?i)error"]()
    var filler = "the everyday sentence keeps several e letters here "
    assert_false(re.search(filler).matched)
    var input = filler + "an ERRor appeared"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, filler.byte_length() + 3)


def test_bench_url_search() raises:
    # bench static_url_search_2KB: colon-dense filler misses, tail hits.
    var re = Regex["[a-z]+://[a-z.]+"]()
    var filler = "svc: api level: info msg: ok elapsed: three trace: nine "
    assert_false(re.search(filler).matched)
    var input = filler + "see http://example.com now"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, filler.byte_length() + 4)
    assert_equal(r.end, filler.byte_length() + 22)


def test_bench_ignorecase_alternation() raises:
    # bench static_ignorecase_alternation_2KB: filler misses, tail hits.
    var re = Regex["(?i)(?:error|warning|fatal)"]()
    var filler = "the everyday sentence keeps several e letters here "
    assert_false(re.search(filler).matched)
    var input = filler + "then a FATAL crash"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, filler.byte_length() + 7)
    assert_equal(r.end, filler.byte_length() + 12)


def test_bench_pike_search_miss() raises:
    # bench pathological_pike_search_miss_600B: all-'a' input has no 'b',
    # so no match; positive control with a 'b' appended.
    var re = Regex["(a+)+b"]()
    assert_false(re.search("a" * 600).matched)
    var hit = re.search("a" * 50 + "b")
    assert_true(hit.matched)
    assert_equal(hit.start, 0)
    assert_equal(hit.end, 51)


def test_bench_teddy_prefix_search() raises:
    # bench static_teddy_prefix_search_2KB: filler misses, tail hits.
    var re = Regex["(?:GET|POST|PUT) /\\w+"]()
    var filler = "ts=12 host=web01 status=200 bytes=512 ref=none agent=x "
    assert_false(re.search(filler).matched)
    var input = filler + "POST /submit"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, filler.byte_length())
    assert_equal(r.end, input.byte_length())


def test_bench_lf_dfa_lazy_findall() raises:
    # bench lf_dfa_lazy_findall_64KB: every tag is a match, none spans
    # past its own `>`.
    comptime S = Regex["<.*?>"]
    assert_true(S._use_lf_dfa)
    var re = S()
    var parts = List[String]()
    var n = 64 * 1024 // 14
    for _ in range(n):
        parts.append("<tag>")
    var input = String(" text ").join(parts)
    var all = re.findall(input)
    assert_equal(len(all), n)
    assert_equal(all[0], "<tag>")
    assert_equal(all[n - 1], "<tag>")


def test_bench_match_single_byte_run() raises:
    # bench match_single_byte_run_20KB: the classic table's `a+` state
    # stays accelerated (a single-byte self-loop is a genuine run).
    comptime S = Regex["a+e|x"]
    assert_true(S._strategy.use_eager_dfa)
    comptime n_accel = len(S._edfa.accel.states) + len(S._edfa.accel.nib_states)
    assert_true(n_accel >= 1)
    var re = S()
    var input = "a" * 20480 + "e"
    var r = re.match(input)
    assert_true(r.matched)
    assert_equal(r.end, 20481)
    assert_false(re.match("a" * 20480 + "f").matched)


def test_bench_lf_dfa_class_run_search() raises:
    # bench lf_dfa_class_run_search_20KB: the whole run plus the x.
    comptime S = Regex["[a-z]+x"]
    assert_true(S._use_lf_dfa)
    var re = S()
    var input = "a" * (20 * 1024) + "x"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 20 * 1024 + 1)


def _lcg_prose(n: Int) -> String:
    """bench.mojo's `lcg_prose`, byte for byte."""
    var out = List[Byte]()
    var x: UInt64 = 12345
    while len(out) < n:
        x = x * 6364136223846793005 + 1442695040888963407
        var r = Int((x >> 33) % 40)
        if r < 26:
            out.append(Byte(97 + r))
        elif r < 30:
            out.append(Byte(32))
        elif r < 33:
            out.append(Byte(65 + r - 30))
        elif r < 36:
            out.append(Byte(48 + r - 33))
        elif r == 36:
            out.append(Byte(44))
        elif r == 37:
            out.append(Byte(46))
        elif r == 38:
            out.append(Byte(10))
        else:
            out.append(Byte(95))
    return String(unsafe_from_utf8=Span(out))


def test_bench_word_boundary_findall() raises:
    # bench word_boundary_findall_64KB: thousands of words, every one
    # agreeing with the Pike VM, and the count pinned so a silent
    # no-match run cannot hide.
    comptime S = Regex["\\b\\w+\\b"]
    # Backtracker candidates are word starts (`_use_word_start`): the
    # Pike agreement below is its differential check.
    comptime if HAS_FAST_BYTE_SHUFFLE:
        assert_true(S._use_word_start)
    else:
        assert_false(S._use_word_start)
    var re = S()
    # Python: re.compile(r'\b\w+\b').search('abc def', 1) -> (4, 7): pos
    # 1 is mid-word, the byte before it still counts.
    assert_equal(re.search("abc def", 1).start, 4)
    var input = _lcg_prose(64 * 1024)
    var all = re.findall(input)
    var exp = re._pike_findall(input)
    assert_equal(len(all), len(exp))
    assert_true(len(all) > 5000)
    for i in range(len(all)):
        assert_equal(all[i], exp[i])


def test_bench_anchor_word_boundary() raises:
    # bench anchor_word_boundary / anchor_word_boundary_miss.
    var re = Regex["\\bworld\\b"]()
    var r = re.search("say hello world today")
    assert_true(r.matched)
    assert_equal(r.start, 10)
    assert_equal(r.end, 15)
    var miss = Regex["\\borld\\b"]()
    assert_false(miss.search("say hello world today").matched)


def test_bench_memo_ambiguous_plus_miss() raises:
    # bench memo_ambiguous_plus_miss_1500: 1500 `a`s then `c`, so there is
    # no `b` anywhere and every candidate position fails — that is the
    # search the memo has to carry. Positive control with a `b` appended.
    comptime R = Regex["(a|aa)+b"]
    # The filter prefix `a` does not cover the required `b`, so the miss
    # fails fast on the `b` pre-scan.
    assert_equal(R._strategy.fprefix_len, 1)
    assert_equal(R._strategy.required_byte, 98)
    var re = R()
    var miss = String("a") * 1500 + "c"
    assert_false(re.search(miss).matched)
    var hit = re.search(String("a") * 20 + "b")
    assert_true(hit.matched)
    assert_equal(hit.start, 0)
    assert_equal(hit.end, 21)


def test_bench_memo_ambiguous_plus_in_span() raises:
    # bench memo_ambiguous_plus_in_span_1500: the span is the whole input,
    # the first arm cannot match (no `c`), so group 1 is unset and the
    # answer comes from `a+b`. Pinned against the Pike VM slot for slot.
    comptime S = Regex["(a|aa)+c|a+b"]
    assert_true(S._use_dfa_span)
    var re = S()
    var input = String("a") * 1500 + "b"
    var r = re.search(input)
    assert_true(r.matched)
    assert_equal(r.start, 0)
    assert_equal(r.end, 1501)
    assert_equal(r.slots[0], -1)
    assert_equal(r.slots[1], -1)
    var exp = re._pike_search(input)
    assert_equal(exp.end, 1501)
    assert_equal(exp.slots[0], -1)


def test_bench_capture_search_miss() raises:
    # bench capture_search_miss_100KB: `.`, `@` AND `.com` are all
    # present (`x.com` tokens without a preceding `@\w+` run), so the
    # required-byte prescan and the reverse-literal memmem both pass and
    # the search is a genuine miss the DFA scan has to earn.
    comptime S = Regex["(\\w+)@(\\w+)\\.com"]
    assert_true(S._use_dfa_span)
    assert_true(S._use_rev_literal)
    var re = S()
    var input = String("user@example.org x.com ") * (100 * 1024 // 23)
    assert_false(re.search(input).matched)
    assert_false(re._pike_search(input).matched)
    # Positive control: one `.com` token at the end is found with groups.
    var hit = input + "x@y.com"
    var r = re.search(hit)
    assert_true(r.matched)
    assert_equal(r.group_str(hit, 1), "x")
    assert_equal(r.group_str(hit, 2), "y")


def _capture_sparse_input() -> String:
    """bench.mojo's `capture_sparse_input`, byte for byte."""
    var filler = String("lorem ipsum 42 dolor sit amet ") * 43
    var parts = List[String]()
    for _ in range(50):
        parts.append("123-4567")
    return filler.join(parts) + filler


def test_bench_capture_findall_sparse() raises:
    # bench capture_findall_sparse_64KB: exactly 50 matches, each
    # reporting group 1 (findall's Python-flavored group-1 text), and the
    # filler's `42` runs never produce one.
    comptime S = Regex["(\\d+)-(\\d+)"]
    assert_true(S._use_dfa_span)
    var re = S()
    var input = _capture_sparse_input()
    assert_true(input.byte_length() > 60 * 1024)
    var all = re.findall(input)
    assert_equal(len(all), 50)
    assert_equal(all[0], "123")
    assert_equal(all[49], "123")
    var spans = re.finditer(input)
    assert_equal(len(spans), 50)
    assert_equal(spans[7].group_str(input, 2), "4567")
    assert_equal(
        len(re.findall(String("lorem ipsum 42 dolor sit amet ") * 3)), 0
    )


def test_bench_onepass_match_kv() raises:
    # bench onepass_match_kv: one-pass AND selected (an alternation loop),
    # the 40-byte input fullmatches, the groups report the last
    # letter/digit token, and the slots are the Pike VM's.
    comptime S = Regex["(?:([a-z])|(\\d)|[=;&])+"]
    assert_true(S._use_onepass)
    var re = S()
    var input = "host=db01&port=5432&user=admin&retry=55&"
    assert_equal(input.byte_length(), 40)
    var r = re.match(input)
    assert_true(r.matched)
    var p = re._pike_match(input)
    for s in range(4):
        assert_equal(r.slots[s], p.slots[s])
    assert_false(re.match("host=db01&port=5432&user=admin&retry=55!").matched)


def test_bench_onepass_findall_2KB() raises:
    # bench onepass_findall_2KB: two long alternation-loop matches on the
    # one-pass capture lane, same spans and slots as the Pike VM.
    comptime S = Regex["(?:(x)|(y)|z)+"]
    assert_true(S._use_onepass)
    assert_true(S._use_dfa_span)
    var re = S()
    var input = String("xyz") * 340 + " " + String("zyx") * 340
    assert_true(input.byte_length() > 2000)
    var got = re.finditer(input)
    var exp = re._pike_finditer(input)
    assert_equal(len(got), len(exp))
    assert_equal(len(got), 2)
    for i in range(len(got)):
        assert_equal(got[i].start, exp[i].start)
        assert_equal(got[i].end, exp[i].end)
        for s in range(4):
            assert_equal(got[i].slots[s], exp[i].slots[s])
    assert_equal(got[0].end - got[0].start, 1020)


def _bench_counted_haystack(n: Int) -> String:
    """Mirror of `make_counted_haystack` in bench/bench.mojo."""
    var parts = List[String]()
    for i in range(n):
        if i == 59 or i == 74 or i == 89:
            parts.append("code" + String(i % 10) + " and more words")
        else:
            parts.append("plain words here again")
    return String(" ").join(parts)


def test_bench_counted_repeat_search_2KB() raises:
    # bench counted_repeat_search_2KB: the leading lookahead keeps it on
    # the backtracker for EVERY verb (`_use_lf_lane` governs search /
    # findall; `_strategy.use_dfa` only match() — a capture alone rides
    # the DFA-bounded capture lane and the row would time the wrong
    # engine), the haystack is ~2 KB, and the first match is far enough
    # in that the row really walks it.
    comptime S = Regex["(?=[a-z])([a-z]{3,7})\\d"]
    assert_false(S._strategy.use_dfa)
    assert_false(S._use_lf_lane)
    assert_false(S._use_dfa_span)
    var re = S()
    var input = _bench_counted_haystack(90)
    assert_true(input.byte_length() > 1800)
    assert_true(input.byte_length() < 2400)
    var r = re.search(input)
    assert_true(r.matched)
    # "code9" — token 59 of 90, two thirds of the way in.
    assert_true(r.start > input.byte_length() // 2)
    assert_equal(r.end - r.start, 5)
    assert_equal(r.group_str(input, 1), "code")
    # A few matches, not one: findall must see all three.
    assert_equal(len(re.findall(input)), 3)


def _bench_giveback_haystack(n: Int) -> String:
    """Mirror of `make_giveback_haystack` in bench/bench.mojo."""
    var parts = List[String]()
    for i in range(n):
        if i == 59 or i == 74 or i == 89:
            parts.append("abcdefgx")
        else:
            parts.append("abcdefg")
    return String(" ").join(parts)


def test_bench_counted_repeat_giveback_2KB() raises:
    # bench counted_repeat_giveback_2KB: the exit starts on the body's own
    # class, so the counted loop cannot possessify and really hands bytes
    # back. Pin that the row is on the backtracker, that the giveback mode
    # really is `SbtGiveback.all`, and that the match is the SHORTER count
    # (6, not 7) — which is exactly what a hand-back produces.
    comptime S = Regex["(?=[a-z])([a-z]{3,7})[a-z]x"]
    assert_false(S._strategy.use_dfa)
    assert_false(S._use_lf_lane)
    assert_false(S._use_dfa_span)
    var re = S()
    var input = _bench_giveback_haystack(90)
    assert_true(input.byte_length() > 600)
    var r = re.search(input)
    assert_true(r.matched)
    assert_true(r.start > input.byte_length() // 2)
    # "abcdefgx": the loop reaches 7, the exit fails, and it gives one
    # byte back so `[a-z]x` can take "g" then "x".
    assert_equal(r.group_str(input, 1), "abcdef")
    assert_equal(r.end - r.start, 8)
    assert_equal(len(re.findall(input)), 3)
    # A 7-letter run with no `x` is refuted at every count from 7 to 3.
    assert_false(re.search("abcdefg qrstuvw").matched)


def _reverse_suffix_miss_input() -> String:
    """bench.mojo's `reverse_suffix_miss_input`, byte for byte."""
    var filler = "log.tx err.txx data.ttx x.t wo.rd "
    var input = String("")
    for _ in range(64 * 1024 // 34):
        input += filler
    return input


def test_bench_reverse_suffix_search() raises:
    # bench reverse_suffix_search_64KB: '.' (the required byte) and the
    # ".tx" probe-pair near-miss are everywhere, ".txt" nowhere — the
    # required-literal memmem answers the search and it is a genuine
    # miss.
    comptime S = Regex["\\w+\\.txt"]
    assert_true(S._use_lf_dfa)
    assert_true(S._use_rev_literal)
    var re = S()
    var input = _reverse_suffix_miss_input()
    assert_true(input.byte_length() > 60 * 1024)
    assert_false(re.search(input).matched)
    assert_false(re._pike_search(input).matched)
    # Positive control: one real token at the end is found exactly.
    var hit = input + "file.txt"
    var r = re.search(hit)
    assert_true(r.matched)
    assert_equal(r.start, input.byte_length())
    assert_equal(r.end, hit.byte_length())


def _reverse_inner_miss_input() -> String:
    """bench.mojo's `reverse_inner_miss_input`, byte for byte."""
    var filler = "svc: api / level: info /x msg: ok :/ trace: nine "
    var input = String("")
    for _ in range(64 * 1024 // 49):  # filler is 49 bytes
        input += filler
    return input


def test_bench_reverse_inner_search() raises:
    # bench reverse_inner_search_64KB: ':' and '/' (and the ":/" probe
    # pair) are everywhere, "://" nowhere — a genuine miss the memmem
    # answers.
    comptime S = Regex["[a-z]+://[^ ]+"]
    assert_true(S._use_lf_dfa)
    assert_true(S._use_rev_literal)
    var re = S()
    var input = _reverse_inner_miss_input()
    assert_true(input.byte_length() > 60 * 1024)
    assert_false(re.search(input).matched)
    assert_false(re._pike_search(input).matched)
    # Positive control, with the reverse walk recovering the run start.
    var hit = input + "see http://example.com now"
    var r = re.search(hit)
    assert_true(r.matched)
    assert_equal(r.start, input.byte_length() + 4)
    assert_equal(r.end, hit.byte_length() - 4)


def _repeat(word: String, sep: String, n: Int) -> String:
    """bench.mojo's `repeat_with_sep`."""
    var parts = List[String]()
    for _ in range(n):
        parts.append(word)
    return sep.join(parts)


def test_bench_atomic_and_conditional_rows() raises:
    # possessive_loop_search_miss_2KB
    var loop = Regex["(\\w++\\s?)+;"]()
    assert_false(loop.search(String("ab ") * 700 + "-;").matched)
    assert_true(loop.search(String("ab ") * 700 + ";").matched)
    # atomic_group_search_2KB
    var words = _repeat("plain words", " ", 170) + " code7"
    var atom = Regex["(?>[a-z]+)[0-9]"]()
    var m = atom.search(words)
    assert_equal(m.start, words.byte_length() - 5)
    assert_equal(m.end, words.byte_length())
    # conditional_match
    var tag = Regex["(<)?[a-z]+(?(1)>|;)"]()
    assert_true(tag.match("<element>").matched)
    assert_false(tag.match("<element;").matched)
    # own_group_backref_match
    var own = Regex["(?:(a|b\\1)c)+"]()
    assert_true(own.match("acbacacbac").matched)
    assert_false(own.match("acbcacbac").matched)


def test_bench_lookaround_scan_rows() raises:
    # var_lookbehind_findall_2KB
    var money = Regex["(?<=USD |\\$)[0-9]+"]()
    var found = money.findall(String("12 pcs USD 340 or $77 ") * 90)
    assert_equal(len(found), 180)
    assert_equal(found[0], "340")
    assert_equal(found[179], "77")
    # lookahead_scan_miss_5KB
    var look = Regex["(?=.*x)a"]()
    assert_false(look.search(String("a") * 5000 + "\nx").matched)
    assert_equal(look.search(String("a") * 5000 + "\nax").start, 5001)
    # kv_long_run_finditer_2KB
    var kv = Regex["(\\w+)=([^;]*);|(\\d)!"]()
    var it = kv.finditer(String("a=1!") * 500)
    assert_equal(len(it), 500)
    assert_equal(it[499].start, 1998)
    assert_equal(it[499].group_span(3), (1998, 1999))


def test_bench_newer_verb_rows() raises:
    # iter_key_value_2KB, match_prefix_key_value
    var re = Regex["(\\w+)=(\\d+)"]()
    var n = 0
    for m in re.iter(_repeat("host=1234 port=80", " ", 120)):
        assert_true(m.matched)
        n += 1
    assert_equal(n, 240)
    var m = re.match_prefix("port=8080; and more text behind it")
    assert_true(m.matched)
    assert_equal(m.end, 9)
    # count_words_2KB
    var word = Regex["\\w+"]()
    assert_equal(word.count(_repeat("plain words", " ", 170)), 340)


def test_bench_crlf_rows() raises:
    # crlf_bol_findall_100_lines
    var lines = List[String]()
    for i in range(100):
        lines.append("line " + String(i) + " some text here")
    var start = Regex["(?mR)^\\w+"]()
    assert_true(start._bt_by_line)
    var got = start.findall(String("\r\n").join(lines))
    assert_equal(len(got), 100)
    assert_equal(got[99], "line")
    # crlf_headers_finditer_2KB: no `\r` in a value
    var header = Regex["(?mR)^([\\w-]+): (.*)$"]()
    var text = _repeat(
        "Content-Type: text/html\r\nX-Id: 17\r\nContent-Length: 5120",
        "\r\n",
        30,
    )
    var found = header.finditer(text)
    assert_equal(len(found), 90)
    assert_equal(found[0].group_str(text, 2), "text/html")
    assert_equal(found[89].group_str(text, 2), "5120")


def test_bench_ucp_word_boundary() raises:
    # ucp_word_boundary_findall_2KB
    var re = Regex["(*UCP)(*UTF8)\\b(?:caf\u00e9|na\u00efve)\\b"]()
    var got = re.findall(
        _repeat("two caf\u00e9s, one caf\u00e9 and a na\u00efve guest", " ", 50)
    )
    assert_equal(len(got), 100)
    assert_equal(got[0], "caf\u00e9")
    assert_equal(got[1], "na\u00efve")


def test_bench_stream_and_step_limit() raises:
    # stream_scan_64B_pieces_4KB
    var input = _repeat("mail bob@example, or do not", " ", 146)
    var st = RegexStream["[a-z]+@[a-z]+"]()
    var spans = List[Tuple[Int, Int]]()
    var bytes = input.as_bytes()
    for at in range(0, len(bytes), 64):
        spans.extend(st.scan(bytes[at : min(at + 64, len(bytes))]))
    spans.extend(st.close())
    assert_equal(len(spans), 146)
    for i in range(len(spans)):
        assert_equal(spans[i][0], 28 * i + 5)
        assert_equal(spans[i][1], 28 * i + 16)
    # try_search_backref_1KB
    var twice = Regex["(\\w+) \\1\\b"]()
    var text = _repeat("one two three four", " ", 50) + " the the end"
    var m = twice.try_search(text, max_steps=100_000)
    assert_true(m.matched)
    assert_equal(m.start, text.byte_length() - 11)
    assert_equal(m.end, text.byte_length() - 4)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
