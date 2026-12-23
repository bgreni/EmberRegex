"""Pins the README's example outputs so the docs cannot rot.

Each test mirrors a README code block; if you change one, change both.
(The `(*UCP)` example is pinned by `test_ucp_words` in test_utf8_ucp.mojo:
its `\\w` is as heavy an elaboration as `\\p{L}`, which the property
shards exist to keep out of the other files.)
The review that motivated this found both multi-pattern examples showing
outputs the library does not produce.
"""

from emberregex import Regex, RegexSet, SetMatch
from std.testing import assert_equal, assert_raises, assert_true, TestSuite


def test_quickstart_scan() raises:
    # README "Multi-Pattern Scanning" quickstart. All-ends semantics:
    # GET /[a-z]+ reports one (id, end) per match END — 17, 18, 19.
    var db = RegexSet[["ERROR", "\\d+ms", "GET /[a-z]+"]]()
    var r = db.scan("ERROR 42ms GET /api")
    assert_equal(len(r), 5)
    assert_true(r[0] == SetMatch(0, 5), "ERROR ends at 5")
    assert_true(r[1] == SetMatch(1, 10), "42ms ends at 10")
    assert_true(r[2] == SetMatch(2, 17), "GET /a")
    assert_true(r[3] == SetMatch(2, 18), "GET /ap")
    assert_true(r[4] == SetMatch(2, 19), "GET /api")
    # The two verbs that stop early, from the block after it.
    assert_true(db.is_match("x 42ms GET /a"))
    assert_equal(db.matched_ids("x 42ms GET /a"), [1, 2])


def test_backref_lookaround_example() raises:
    # README "Backreferences and lookaround" example. (\w)\1 matches
    # "aa" AND "oo" inside "foobar"; foo(?=bar) confirms exactly.
    var db = RegexSet[["(\\w)\\1", "foo(?=bar)"]]()
    var r = db.scan("aa ab foobar")
    assert_equal(len(r), 3)
    assert_true(r[0] == SetMatch(0, 2), "aa")
    assert_true(r[1] == SetMatch(0, 9), "oo in foobar")
    assert_true(r[2] == SetMatch(1, 9), "foo before bar")


def test_byte_input_example() raises:
    # README "Input: `String` or bytes".
    var re = Regex["\\d+"]()
    var buf: List[Byte] = [0x61, 0x34, 0x32, 0xFF]
    assert_equal(re.search(buf).span(), (1, 3))
    assert_equal(re.findall("abc 42 7".as_bytes()[4:]), ["42", "7"])


def test_match_prefix_example() raises:
    # README "Matching": `match_prefix`.
    var re = Regex["\\d+"]()
    assert_equal(re.match_prefix("123abc").span(), (0, 3))
    assert_true(not re.match_prefix("x123").matched)
    assert_equal(re.match_prefix("x123", 1).span(), (1, 4))
    # "Searching": `is_match`, `count`.
    assert_true(re.is_match("abc 42"))
    assert_equal(re.count("1 22 333"), 3)


def test_limits_and_groups_examples() raises:
    # README "Find All", "Replace" and "Split": limits and groups.
    var kv = Regex["(\\w+)=(\\w+)"]()
    var pairs = kv.findall_groups("a=1 b=2")
    assert_equal(len(pairs), 2)
    assert_equal(pairs[0], ["a", "1"])
    assert_equal(pairs[1], ["b", "2"])
    var two = Regex["(?=(\\w\\w))"]()
    assert_equal(two.findall("abcd ef"), ["ab", "bc", "cd", "ef"])
    var commas = Regex[","]()
    assert_equal(commas.replace("a,b,c,d", ";", 2), "a;b;c,d")
    var r = commas.subn("a,b,c", ";")
    assert_equal(r[0], "a;b;c")
    assert_equal(r[1], 2)
    var op = Regex["\\s*([-+*/])\\s*"]()
    assert_equal(op.split("a + b*c", 1), ["a", "b*c"])
    assert_equal(
        op.split("a + b*c", keep_groups=True), ["a", "+", "b", "*", "c"]
    )
    # A negative limit allows none.
    assert_equal(commas.replace("a,b", ";", -1), "a,b")
    assert_equal(commas.split("a,b", -1), ["a,b"])


def test_match_result_members() raises:
    # README "MatchResult": `slots`, and `no_match()` as a first value.
    comptime R = Regex["(\\w+)=(\\w+)"]
    var re = R()
    var m = R.Match.no_match()
    assert_true(not m)
    m = re.search("x a=10")
    assert_equal(m.span(), (2, 6))
    assert_equal([m.slots[0], m.slots[1], m.slots[2], m.slots[3]], [2, 3, 4, 6])


def test_empty_backreference_iteration() raises:
    # README "Quantifiers": the backreference to an empty capture. CPython,
    # the regex module and Perl give the same groups.
    var re = Regex["(x?)(?:\\1(y?))+?\\2z"]()
    var m = re.match("yz")
    assert_true(m.matched)
    assert_equal(m.group_span(1), (0, 0))
    assert_equal(m.group_span(2), (1, 1))


def test_checked_template_example() raises:
    # README "Replace": the compile-time template.
    comptime R = Regex["(?P<first>\\w+) (?P<last>\\w+)"]
    var re2 = R()
    assert_equal(re2.replace["\\g<last>, \\g<first>"]("Jane Doe"), "Doe, Jane")
    with assert_raises():
        R.check_template("\\g<lats>")


def test_function_replacement_example() raises:
    # README "Replace": a function; "Find Iter": `iter`.
    var re = Regex["(\\w+)@(\\w+)"]()
    var text = String("alice@home bob@work")

    def shout(m: Regex["(\\w+)@(\\w+)"].Match) {imm text} -> String:
        return m.group_str(text, 1).upper()

    assert_equal(re.replace(text, shout), "ALICE BOB")
    assert_equal(
        re.replace("a@b cc@d", lambda m: String(m.end - m.start)), "3 4"
    )
    var starts = List[Int]()
    for m in re.iter(text):
        starts.append(m.start)
        break
    assert_equal(starts, [0])


def test_window_example() raises:
    # README "Searching part of the input: `pos` and `endpos`".
    var re = Regex["\\d+"]()
    assert_equal(re.search("abc 42 def 99", 6).span(), (11, 13))
    assert_equal(re.search("abc 42 def 99", 6, 12).span(), (11, 12))
    assert_true(re.match("abc 42 def", 4, 6).matched)
    assert_equal(re.findall("1 22 333", 2), ["22", "333"])
    assert_equal(re.replace("1 22 333", "#", pos=2, endpos=4), "1 # 333")
    var after_a = Regex["(?<=a)b"]()
    assert_true(after_a.search("ab", 1).matched)
    var first = Regex["^b"]()
    assert_true(not first.search("ab", 1).matched)


def test_named_groups_example() raises:
    # README "Named Groups": groups read by name through the Regex.
    var re = Regex["(?P<proto>https?)://(?P<host>[^/]+)"]()
    var input = "visit https://example.com/page"
    var result = re.search(input)
    assert_true(result.matched)
    assert_equal(re.group_str["proto"](result, input), "https")
    assert_equal(re.group_str["host"](result, input), "example.com")
    assert_equal(re.group_span["host"](result), (14, 25))
    var named = re.groupdict(result, input)
    assert_equal(len(named), 2)
    assert_equal(named["proto"], "https")
    assert_equal(named["host"], "example.com")


def test_class_set_operations_example() raises:
    # README "Class set operations": consonants, by intersection with a
    # negated nested set.
    var re = Regex["(?V1)[a-z&&[^aeiou]]+"]()
    assert_equal(re.search("eau xyz hello").span(), (4, 7))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
