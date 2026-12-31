"""Tests for lookahead, lookbehind, and backreferences."""

from emberregex import Regex
from emberregex.engine import _build_static_nfa
from emberregex.executor import PikeVM, _VMBuffers
from emberregex.simd_kernels import HAS_FAST_BYTE_SHUFFLE
from std.testing import assert_true, assert_false, assert_equal, TestSuite


# --- Positive lookahead ---


def test_pos_lookahead() raises:
    var re = Regex["foo(?=bar)"]()
    var result = re.search("foobar")
    assert_true(result.matched)
    assert_equal(result.start, 0)
    assert_equal(result.end, 3)


def test_pos_lookahead_no_match() raises:
    var re = Regex["foo(?=bar)"]()
    assert_false(re.search("foobaz").matched)


def test_pos_lookahead_in_middle() raises:
    var re = Regex["\\w+(?=\\.)"]()
    var result = re.search("hello.world")
    assert_true(result.matched)
    assert_equal(result.start, 0)
    assert_equal(result.end, 5)


def test_lookahead_at_string_end() raises:
    var re = Regex["foo(?=bar)"]()
    assert_false(re.search("foo").matched)


def test_lookahead_with_alternation() raises:
    var re = Regex["\\w+(?=\\.|!)"]()
    assert_true(re.search("hello.").matched)
    assert_true(re.search("hello!").matched)
    assert_false(re.search("hello").matched)


def test_lookahead_with_capture() raises:
    var re = Regex["(\\w+)(?=\\s)"]()
    var result = re.search("hello world")
    assert_true(result.matched)
    assert_equal(result.start, 0)
    assert_equal(result.end, 5)
    assert_equal(result.group_str("hello world", 1), "hello")
    # What an attempt has written when it fails, or gives up on a long run,
    # is not seen.
    assert_false(type_of(re)._use_lf_lane)
    for front in [String("ab-"), String("x") * 5000 + "-", String("-")]:
        var text = front + "cd ef"
        result = re.search(text)
        assert_equal(result.start, front.byte_length())
        assert_equal(result.group_str(text, 1), "cd")
        assert_true(re.is_match(text))
        assert_false(re.search(front).matched)
        assert_equal(re.search(text, result.start + 1).start, result.start + 1)


def test_lookahead_zero_width() raises:
    var re = Regex["(?=foo)foo"]()
    var result = re.search("foobar")
    assert_true(result.matched)
    assert_equal(result.start, 0)
    assert_equal(result.end, 3)


def test_multiple_lookaheads() raises:
    var re = Regex["(?=.*[a-z])(?=.*[A-Z])(?=.*\\d).{6,}"]()
    assert_true(re.match("aB3def").matched)
    assert_false(re.match("abcdef").matched)
    assert_false(re.match("ABCDEF").matched)


# --- Negative lookahead ---


def test_neg_lookahead_end() raises:
    var re = Regex["\\d+(?!\\d)"]()
    var result = re.search("abc123def")
    assert_true(result.matched)
    assert_equal(result.start, 3)
    assert_equal(result.end, 6)


def test_negative_lookahead_at_end() raises:
    var re = Regex["foo(?!bar)"]()
    assert_true(re.search("foo").matched)
    assert_true(re.search("foobaz").matched)
    assert_false(re.search("foobar").matched)


# --- Positive lookbehind ---


def test_pos_lookbehind() raises:
    var re = Regex["(?<=foo)bar"]()
    var result = re.search("foobar")
    assert_true(result.matched)
    assert_equal(result.start, 3)
    assert_equal(result.end, 6)


def test_pos_lookbehind_no_match() raises:
    var re = Regex["(?<=foo)bar"]()
    assert_false(re.search("bazbar").matched)


def test_pos_lookbehind_search() raises:
    var re = Regex["(?<=@)\\w+"]()
    var result = re.search("user@host")
    assert_true(result.matched)
    assert_equal(result.start, 5)
    assert_equal(result.end, 9)


def test_lookbehind_at_string_start() raises:
    var re = Regex["(?<=abc)def"]()
    assert_false(re.search("def").matched)
    assert_true(re.search("abcdef").matched)


def test_lookbehind_with_capture() raises:
    var re = Regex["(?<=\\s)(\\w+)"]()
    var result = re.search("hello world")
    assert_true(result.matched)
    assert_equal(result.start, 6)
    assert_equal(result.end, 11)
    assert_equal(result.group_str("hello world", 1), "world")


def test_lookahead_and_lookbehind() raises:
    var re = Regex["(?<=\\()\\w+(?=\\))"]()
    var result = re.search("call(foo)")
    assert_true(result.matched)
    assert_equal(result.start, 5)
    assert_equal(result.end, 8)


# --- Negative lookbehind ---


def test_neg_lookbehind() raises:
    var re = Regex["(?<!foo)bar"]()
    assert_true(re.search("bazbar").matched)


def test_neg_lookbehind_no_match() raises:
    var re = Regex["(?<!foo)bar"]()
    assert_false(re.search("foobar").matched)


def test_negative_lookbehind_at_start() raises:
    var re = Regex["(?<!x)foo"]()
    assert_true(re.search("foo").matched)
    assert_false(re.search("xfoo").matched)


# --- Backreferences ---


def test_backref_basic() raises:
    var re = Regex["(a+)b\\1"]()
    assert_true(re.match("aabaa").matched)
    assert_false(re.match("aaba").matched)


def test_backref_single_char() raises:
    var re = Regex["(.)\\1"]()
    assert_equal(re._leading_repeat, 2)
    assert_true(re.match("aa").matched)
    assert_true(re.match("bb").matched)
    assert_false(re.match("ab").matched)


def test_backref_quotes() raises:
    var re = Regex["(['\"]).*?\\1"]()
    var result = re.search("say 'hello' world")
    assert_true(result.matched)
    assert_equal(result.start, 4)
    assert_equal(result.end, 11)
    # No closing quote: the loop runs to the end of the input.
    assert_false(re.search("say 'hello\"").matched)


def test_backref_html_tag() raises:
    var re = Regex["<([a-z]+)>.*?</\\1>"]()
    assert_true(re.search("<b>text</b>").matched)
    assert_false(re.search("<b>text</i>").matched)
    # Behind the prefix `<` it asks for `</`, not for the `>` that is in most texts; in a short text for the `/`.
    comptime R = Regex["<([a-z]+)>.*?</\\1>"]
    assert_equal(R._strategy.required_byte, ord("/"))
    assert_true(R._ask_behind)
    assert_equal(R._MUST_N, 2)
    var many = "a < b > c / d; " * 20
    assert_false(re.search(many).matched)
    assert_false(re.search(many + "<b>x< /b>").matched)
    assert_equal(re.count(many + "<b>x</b>" + many + "</i><a><b></a>"), 2)


def test_backref_in_search() raises:
    var re = Regex["(\\w+) \\1"]()
    var result = re.search("say hello hello world")
    assert_true(result.matched)
    assert_equal(result.group_str("say hello hello world", 1), "hello")


def test_backref_multiple_groups() raises:
    var re = Regex["(a)(b)\\2\\1"]()
    assert_true(re.match("abba").matched)
    assert_false(re.match("abab").matched)


# --- Captures inside lookaround ---
# A successful POSITIVE assertion keeps its capture writes (Python, PCRE2
# 10.47, Perl 5.34, Ruby, and JS all agree); a negative one rolls them back.


def test_lookahead_capture_visible_to_backref() raises:
    # Python: re.search(r'(?=(a+?))(\1ab)', 'aaab') -> (1,4), ('a', 'aab')
    var re = Regex["(?=(a+?))(\\1ab)"]()
    var input = "aaab"
    var m = re.search(input)
    assert_true(m.matched)
    assert_equal(m.start, 1)
    assert_equal(m.end, 4)
    assert_equal(m.group_str(input, 1), "a")
    assert_equal(m.group_str(input, 2), "aab")


def test_lookbehind_capture_visible_to_backref() raises:
    # Python: re.search(r'(?<=(foo))bar\1', 'foobarfoo') -> (3,9), g1='foo'
    var re = Regex["(?<=(foo))bar\\1"]()
    var input = "foobarfoo"
    var m = re.search(input)
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.end, 9)
    assert_equal(m.group_str(input, 1), "foo")


def test_negative_lookahead_capture_stays_unset() raises:
    # Python: re.search(r'(?!(a)x)a', 'ab') -> (0,1), group 1 unset.
    # Guards the positive-assertion fix from leaking captures out of
    # NEGATIVE assertions (whose inner walk must fully unwind).
    var re = Regex["(?!(a)x)a"]()
    var m = re.search("ab")
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 1)
    assert_false(m.group_matched(1))


def test_pike_lookaround_capture_agreement() raises:
    # Capture retention through the Pike VM directly (runtime-built NFA —
    # no extra comptime instantiation). Backref-free vector: the Pike
    # step loop has no BACKREF handling, so the backref cases above
    # cannot run on it. Python: (?=(ab))a. on 'ab' -> (0,2), g1='ab'.
    var nfa = _build_static_nfa("(?=(ab))a.")
    var num_states = len(nfa.states)
    var vm = PikeVM[2](nfa^)
    var bufs = _VMBuffers(num_states, 2)
    var input = "ab"
    var m = vm._execute_with_bufs(input.as_bytes(), 0, bufs, unanchored=True)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 2)
    assert_equal(m.group_str(input, 1), "ab")


def test_pike_lookaround_body_deeper_than_native_stack() raises:
    # The Pike VM runs a lookaround body on a backtracker. That body used
    # to recurse natively with a silent `depth > 10000 -> -1` cap, so a
    # `(?:ab)+` body over 6000 iterations (3 frames each) answered "no
    # match" — a wrong answer, not a concession. It now runs on the
    # heap-stack backtracker and is bounded by memory only. Runtime-built
    # NFA, driven directly: no comptime instantiation, no lane pin.
    # Python: re.search(r'(?=((?:ab)+c))', 'ab'*6000+'c') -> (0,0), g1 = all.
    var nfa = _build_static_nfa("(?=((?:ab)+c))")
    var num_states = len(nfa.states)
    var vm = PikeVM[2](nfa^)
    var bufs = _VMBuffers(num_states, 2)
    var input = String("ab") * 6000 + "c"
    var m = vm._execute_with_bufs(input.as_bytes(), 0, bufs, unanchored=True)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 0)
    assert_equal(m.group_str(input, 1), input)


def test_pike_lookaround_pathological_body_is_polynomial() raises:
    # The Pike VM is the engine a pattern lands on BECAUSE it is
    # pathological, and it decided lookaround bodies on an unbudgeted
    # backtracker: `(?=(a+)+b)a` on 24 `a`s took 2.5 s per search and
    # quadrupled every two bytes. The body walk now has a step allowance
    # (`hbt_look_steps`) and concedes to a nested Pike simulation
    # (`PikeVM._look_pike`). Each vector below needs > 2^40 steps on the
    # old code; the expected values are the leftmost-first ones.
    # Runtime-built NFAs, driven directly: no comptime instantiation, no
    # lane pin.
    var a40 = String("a") * 40
    # Positive lookahead whose first arm re-explores and fails; the
    # second arm's captures must come back through the nested run.
    var nfa = _build_static_nfa("(?=(?:a{1}|a)*c|(a+)(b))a")
    var num_states = len(nfa.states)
    var vm = PikeVM[4](nfa^)
    var bufs = _VMBuffers(num_states, 4)
    var input = a40 + "b"
    var m = vm._execute_with_bufs(input.as_bytes(), 0, bufs, unanchored=True)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 1)
    assert_equal(m.group_span(1)[0], 0)
    assert_equal(m.group_span(1)[1], 40)
    assert_equal(m.group_span(2)[0], 40)
    assert_equal(m.group_span(2)[1], 41)
    # Negative lookahead: the body fails only after the whole blowup.
    var nfa2 = _build_static_nfa("x(?!(?:a{1}|a)*b)")
    var num_states2 = len(nfa2.states)
    var vm2 = PikeVM[0](nfa2^)
    var bufs2 = _VMBuffers(num_states2, 0)
    var in2 = "x" + a40
    var m2 = vm2._execute_with_bufs(in2.as_bytes(), 0, bufs2, unanchored=True)
    assert_true(m2.matched)
    assert_equal(m2.start, 0)
    assert_equal(m2.end, 1)
    var in3 = "x" + a40 + "b"
    assert_false(
        vm2._execute_with_bufs(
            in3.as_bytes(), 0, bufs2, unanchored=True
        ).matched
    )
    # Lookbehind: the nested run is pinned to end where the assertion
    # stands. The first arm's 2^12 paths trip the allowance; the second
    # arm matches.
    var nfa3 = _build_static_nfa("(?<=(?:a{1}|a){12}x|a{12}b)c")
    var num_states3 = len(nfa3.states)
    var vm3 = PikeVM[0](nfa3^)
    var bufs3 = _VMBuffers(num_states3, 0)
    var in4 = String("a") * 12 + "bc"
    var m4 = vm3._execute_with_bufs(in4.as_bytes(), 0, bufs3, unanchored=True)
    assert_true(m4.matched)
    assert_equal(m4.start, 13)
    assert_equal(m4.end, 14)
    var in5 = String("a") * 12 + "yc"
    assert_false(
        vm3._execute_with_bufs(
            in5.as_bytes(), 0, bufs3, unanchored=True
        ).matched
    )


def test_pike_lookahead_table_decides_every_position_once() raises:
    # Once a lookahead body's walk has given up, the Pike VM used to pay
    # for the abandoned walk and a nested simulation over the rest of the
    # input at EVERY position: quadratic per search (`(?=(a+)+b)a` over
    # 5000 `a`s took 0.94 s; 0.6 ms now). It builds one reverse table
    # instead: for each position, does the body match there, and what does it
    # capture. Runtime-built NFAs, driven directly: no comptime
    # instantiation, no lane pin.
    var nfa = _build_static_nfa("(?=(a+)+b)a")
    var num_states = len(nfa.states)
    var vm = PikeVM[2](nfa^)
    var bufs = _VMBuffers(num_states, 2)
    var miss = String("a") * 3000
    assert_false(
        vm._execute_with_bufs(miss.as_bytes(), 0, bufs, unanchored=True).matched
    )
    assert_equal(len(bufs.look.tabs), 1)
    assert_true(bufs.look.tabs[0].supported)
    # The same buffers on another input: the table is not kept (`keep`
    # is the verb loops' word that the input is the same).
    var hit = "c" + String("a") * 3000 + "b"
    var m = vm._execute_with_bufs(hit.as_bytes(), 0, bufs, unanchored=True)
    assert_true(m.matched)
    assert_equal(m.start, 1)
    assert_equal(m.end, 2)
    assert_equal(m.group_span(1)[0], 1)
    assert_equal(m.group_span(1)[1], 3001)
    assert_equal(len(bufs.look.tabs[0].ok), 3003)
    # The table against the nested simulation at every position, on a
    # body with a `\\b` and a `$` in it and an input that takes both
    # ways out of each; and on `.`, over a newline.
    for c in [
        ("(?m)(?=(\\w+)*\\b!|(?:a{1}|a)*$)\\w", "aa! ab aaa\nb!a a_a! aaaa"),
        ("(?=(?:.|a)*b|a(.)c)a", "axb\naac a\nc abc\na"),
        # (A lookahead in the body has a table of its own.)
        ("(?=(\\d{3})+(?!\\d))\\d", "1234567 12 a333 4444444"),
        # (A capturing one, whose group a later write replaces.)
        ("(?=(?:(?=.(b))a|(?=(.))c){1,3}|(d))\\w", "abcab cab acbd bbab"),
        ("(?=(?:(a)|b)*?(?:(b)|)c)\\w", "abcab cab acbd bbabac c"),
    ]:
        var nfa2 = _build_static_nfa(c[0])
        var sub = -1
        var look = -1
        for i in range(len(nfa2.states)):
            if nfa2.states[i].sub_start >= 0 and not nfa2.states[i].negated:
                look = i
                sub = nfa2.states[i].sub_start
        assert_true(sub >= 0)
        var vm2 = PikeVM[6](nfa2^)
        var text = String(c[1])
        var memo = _VMBuffers(1, 6)
        ref tab = memo.look.tabs[
            vm2._look_tab(text.as_bytes(), look, memo.look)
        ]
        assert_true(tab.supported and tab.saves)
        ref ok = tab.ok
        assert_equal(len(ok), text.byte_length() + 1)
        var yes = 0
        for q in range(text.byte_length() + 1):
            var slots = List[Int](length=7, fill=-1)
            var end = vm2._look_pike(text.as_bytes(), sub, q, -1, slots)
            assert_equal(
                Int(ok[q]), 1 if end >= 0 else 0, String(c[0], " at ", q)
            )
            yes += Int(ok[q])
            if end >= 0:
                for i in range(6):
                    assert_equal(tab.slots[6 * q + i], slots[i], c[0])
        assert_true(yes > 4 and yes < text.byte_length())


def test_pike_lookahead_without_a_table() raises:
    # A body with a lookbehind has no table: the nested simulation answers at
    # every position. (`(?:a{1}|a)*b` gives up on a run of `a`s.)
    var nfa = _build_static_nfa("(?=(?<!c)(?:a{1}|a)*b|aac)a")
    var num_states = len(nfa.states)
    var vm = PikeVM[0](nfa^)
    var bufs = _VMBuffers(num_states, 0)
    var text = String("a") * 40 + "c"
    var m = vm._execute_with_bufs(text.as_bytes(), 0, bufs, unanchored=True)
    assert_true(m.matched)
    assert_equal(m.start, 38)
    assert_equal(m.end, 39)
    assert_equal(len(bufs.look.tabs), 1)
    assert_false(bufs.look.tabs[0].supported)
    # Two assertions asked in turn have a table each.
    var nfa2 = _build_static_nfa(
        "(?:(?=(?:a{1}|a)*b|a+c)a|(?=(?:a{1}|a)*b)a)+c"
    )
    var num_states2 = len(nfa2.states)
    var vm2 = PikeVM[0](nfa2^)
    var bufs2 = _VMBuffers(num_states2, 0)
    var m2 = vm2._execute_with_bufs(text.as_bytes(), 0, bufs2)
    assert_true(m2.matched)
    assert_equal(m2.end, 41)
    assert_equal(len(bufs2.look.tabs), 2)


def test_pike_lookahead_that_walks_far_from_every_place() raises:
    # Every walk of the body is short work for what it reads and reads to the
    # end of the number: together they were quadratic, 3.7 s for a count of
    # 4000 digits. Past LOOK_STEPS a byte the table answers.
    var nfa = _build_static_nfa("\\d(?=(?:\\d{3})+(?!\\d))")
    var num_states = len(nfa.states)
    var vm = PikeVM[0](nfa^)
    var bufs = _VMBuffers(num_states, 0)
    bufs.look.keep = True
    var text = String("123") * 1500
    var pos = 0
    var found = 0
    while True:
        var m = vm._execute_with_bufs(
            text.as_bytes(), pos, bufs, unanchored=True
        )
        if not m.matched:
            break
        found += 1
        pos = m.end
    assert_equal(found, 1499)
    assert_true(bufs.look.spent < 9 * 4500 + 4096 + 6000)
    assert_equal(len(bufs.look.tabs), 2)


def test_lookbehind_with_nested_lookahead() raises:
    # Nested lookaround is zero-width, so the lookbehind stays fixed at 3.
    # Python: (?<=\d{3}(?!999))foo on '123foo' -> (3,6); on '999foo' also
    # (3,6) — the (?!999) tests the text AFTER the window ('foo').
    var re = Regex["(?<=\\d{3}(?!999))foo"]()
    var m = re.search("123foo")
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.end, 6)
    var m2 = re.search("999foo")
    assert_true(m2.matched)
    assert_equal(m2.start, 3)


def test_lookbehind_containing_backref() raises:
    # The backref's width comes from the referenced group's fixed width.
    # Python: ([ab])...(?<=\1)z on 'a11az' -> (0,5), g1='a'; 'b11az' -> None.
    var re = Regex["([ab])...(?<=\\1)z"]()
    var input = "a11az"
    var m = re.search(input)
    assert_true(m.matched)
    assert_equal(m.start, 0)
    assert_equal(m.end, 5)
    assert_equal(m.group_str(input, 1), "a")
    assert_false(re.search("b11az").matched)


def test_lookbehind_variable_width() raises:
    # The body may start any of its widths back, the longest first (Perl
    # 5.38 gives these spans and groups; Python and PCRE2 10.42 reject the
    # patterns).
    var re = Regex["(?<=(a|ba|cba))d"]()
    var m = re.search("cbad")
    assert_true(m.matched)
    assert_equal(m.start, 3)
    assert_equal(m.group_span(1)[0], 0)
    assert_equal(m.group_span(1)[1], 3)
    assert_equal(re.search("xad").group_span(1)[0], 1)
    assert_false(re.search("bd").matched)

    # A negative one holds only when NO width matches; near the start
    # only the widths that fit are tried.
    var neg = Regex["(?<!a|bc)d"]()
    assert_true(neg.match("d").matched)
    assert_true(neg.search("cd").matched)
    assert_false(neg.search("ad").matched)
    assert_false(neg.search("bcd").matched)

    # UTF-8 mode: widths in bytes, so 2 for é; a stray continuation byte
    # before the `d` is not one.
    var uni = Regex["(?u)(?<=\u00e9|bc|)d(?<=\u00e9d|bcd)"]()
    assert_equal(uni.search("\u00e9d").start, 2)
    assert_equal(uni.search("abcd").start, 3)
    assert_false(uni.search("\u00e8d").matched)


def test_variable_lookbehind_on_the_pike_vm() raises:
    # Runtime NFAs, driven directly. The body is pinned to end where the
    # assertion stands: from the longest start its first match may end
    # short (`a` of `a|ab`), which must not count as a failure.
    @always_inline
    def pike(p: String, s: String) raises -> Int:
        var nfa = _build_static_nfa(p)
        var n = len(nfa.states)
        var vm = PikeVM[4](nfa^)
        var bufs = _VMBuffers(n, 4)
        return vm.search_with_bufs(s, bufs).end

    assert_equal(pike("(?<=a|ab)c", "abc"), 3)
    assert_equal(pike("(?<!a|ab)c", "abc"), -1)
    # A byte-mode arm may start inside a character of the other arm.
    assert_equal(pike("(?<=(?u:\u00e9)|[\\xa9])x", "\u00e9x"), 3)
    # A body walk that gives up is decided by the pinned simulation, and
    # giving up is never "did not match" for a negative assertion.
    var a12 = String("a") * 12
    assert_equal(pike("(?<!(?:a{1}|a){10,12}x)c", a12 + "yc"), 14)
    assert_equal(pike("(?<!(?:a{1}|a){10,12}x)c", a12 + "xc"), -1)
    assert_equal(pike("(?<=(?:a{1}|a){10,12}x)c", a12 + "xc"), 14)


def test_lookbehind_with_zero_repetition() raises:
    # {0} contributes width 0 whatever its body's width is.
    # Python: (?<=a(b?c){0}d)X on 'ZXadXYZ' -> (4,5), group 1 unset.
    var re = Regex["(?<=a(b?c){0}d)X"]()
    var m = re.search("ZXadXYZ")
    assert_true(m.matched)
    assert_equal(m.start, 4)
    assert_equal(m.end, 5)
    assert_false(m.group_matched(1))


# --- The literal a match has to reach ------------------------------------------


def test_search_goes_from_literal_to_literal() raises:
    comptime S = Regex["(?u)(?<!-)[а-я]+\\s+Холмс(?!а)"]
    assert_equal(S._use_gap, HAS_FAST_BYTE_SHUFFLE)
    assert_false(S._use_lf_dfa)
    var re = S()
    # Sparse, then a stretch with little else in it, then sparse again.
    var text = "то да сё " * 40 + "-это Холмс, это Холмса "
    text += "и Холмс " * 40 + "Холмс " * 5 + "-" * 90 + "a  Холмс и"
    var bytes = text.as_bytes()
    var want = List[Tuple[Int, Int]]()
    var got = List[Tuple[Int, Int]]()
    var at = 0
    while at <= len(bytes):
        var m = re._pike_search(bytes, at)
        if not m.matched:
            break
        want.append((m.start, m.end))
        assert_equal(re.search(text, at).start, m.start)
        at = m.end
    for m in re.iter(text):
        got.append((m.start, m.end))
    assert_equal(len(want), 43)
    assert_true(got == want)
    assert_true(re.spans(text) == want)
    assert_equal(re.count(text), len(want))
    assert_false(re.is_match("Холмс и Холмса, -я Холмс"))


def test_lines_without_what_a_lookahead_asks_for() raises:
    # `(?m)^` goes on to a line that has a capital, a digit, and so on: the
    # start of that line, wherever in it the byte is and whatever the lines
    # between are.
    comptime P = "(?m)^(?=.*[A-Z])(?=.*\\d).{2,}"
    assert_true(Regex[P]._bt_by_line)
    var re = Regex[P]()
    var parts: List[String] = ["", "x", "M", "7", "xx 7", "7 M", "M x7", "\n"]
    for n in [0, 1, 30, 31, 32, 62, 63, 64, 65, 130]:
        for a in parts:
            for b in parts:
                var text = String("x\n")
                var want = List[Int]()
                # (Two failures first: no attempt is made in front of them.)
                for line in [a, b + "-" * n + a, "-" * n + b, a + b]:
                    for one in line.split("\n"):
                        var has = 0
                        for c in one.as_bytes():
                            has |= 1 if Int(c) == ord("M") else 0
                            has |= 2 if Int(c) == ord("7") else 0
                        if has == 3:
                            want.append(text.byte_length())
                        text += one
                        text += "\n"
                var got = re.spans(text)
                assert_equal(len(got), len(want), text)
                for i in range(len(got)):
                    assert_equal(got[i][0], want[i], text)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
