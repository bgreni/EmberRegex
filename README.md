# EmberRegex

> [!WARNING]
> ⚠️ This project is basically entirely vibe coded.

A high-performance compile-time regular expression library for [Mojo](https://www.modular.com/mojo).

EmberRegex is focused on patterns known at compile time. `Regex` parses the pattern and builds the NFA during compilation, then specializes the entire match engine per NFA state — eliminating runtime dispatch entirely. Invalid patterns produce a compile error rather than a runtime exception.

It also ships **`RegexSet`**, a multi-pattern scanner in the shape of Intel Hyperscan: scan an input once and learn every pattern that matched and where. Unlike Hyperscan it accepts backreferences and lookaround, and reports them exactly. See [ARCHITECTURE.md](ARCHITECTURE.md) for how the engines fit together.

## Quick Start

```mojo
from emberregex import Regex

def main():
    var re = Regex["\\d{3}-\\d{4}"]()
    var result = re.match("555-1234")
    print(result.matched)  # True
```

## Installation

EmberRegex requires Mojo and [Pixi](https://pixi.sh). It builds as a Pixi package, so
another workspace can depend on it straight from this repository:

```toml
[workspace]
channels = ["https://conda.modular.com/max", "conda-forge"]
platforms = ["osx-arm64"]          # and/or linux-64
preview = ["pixi-build"]           # required for git/source dependencies

[dependencies]
mojo = "=1.3.0"
emberregex = { git = "https://github.com/bgreni/EmberRegex.git" }
```

Then `pixi install` (or any `pixi run`) clones the repo, compiles the package with
`pixi-build-mojo`, and drops `emberregex.mojoc` into the environment — no include path
needed:

```mojo
from emberregex import Regex

def main():
    var text = "contact: dev@example.com now"
    var re = Regex["\\w+@\\w+\\.com"]()
    var result = re.search(text)
    if result:
        print(text[byte=result.start:result.end])  # dev@example.com
```

Pin a specific revision with `branch`, `tag`, or `rev`:

```toml
emberregex = { git = "https://github.com/bgreni/EmberRegex.git", tag = "v0.1.0" }
emberregex = { git = "https://github.com/bgreni/EmberRegex.git", rev = "28d5baa" }
```

Notes for consumers:

- The `https://conda.modular.com/max` channel must be in your workspace — the package's
  build and run dependency is `mojo-compiler ==1.3.0`, and a `.mojoc` is only loadable by
  the compiler version that produced it.
- `preview = ["pixi-build"]` is required; without it Pixi rejects `git` dependencies.

To work against a checkout instead (or to hack on EmberRegex itself), clone it and use
the include path:

```bash
git clone https://github.com/bgreni/EmberRegex.git
mojo -I /path/to/EmberRegex your_file.mojo   # the clone, not its emberregex/ folder
```

## API Reference

`Regex[pattern, flags]` takes the pattern as a compile-time string literal and optional [`RegexFlags`](#flags). All parsing and NFA construction happen during compilation.

The verbs change the state a `Regex` caches, so keep it in a `var`:
`Regex["a"]().search(text)` on a temporary does not compile. (`RegexSet`'s
scans change nothing and have no such rule.)

### The verbs

`Match` is `Regex[p].Match`, a [`MatchResult`](#matchresult). No verb raises,
except the `try_` ones and a `replace` / `subn` whose function does.

| Verb | Returns |
| --- | --- |
| `match(input, pos, endpos)` | `Match`: the whole input or window |
| `match_prefix(input, pos, endpos)` | `Match` that starts at `pos` |
| `search(input, pos, endpos)` | `Match`: the first one |
| `is_match(input, pos, endpos)` | `Bool` |
| `count(input, pos, endpos)` | `Int` |
| `finditer(input, pos, endpos)` | `List[Match]` |
| `iter(input, pos, endpos)` | `MatchIter`, for a `for` loop; `iter[captures=False](...)` leaves the groups out |
| `spans(input, pos, endpos)` | `List[Tuple[Int, Int]]` |
| `findall(input, pos, endpos)` | `List[StringSpan]` |
| `findall_groups(input, pos, endpos)` | `List[List[StringSpan]]` |
| `replace(input, replacement, count, *, pos, endpos)` | `String`; `replacement` is a template, or a function (then the argument is named `f`) |
| `replace[template](input, count, *, pos, endpos)` | `String` |
| `subn(...)`, `subn[template](...)` | `Tuple[String, Int]`; the arguments of `replace` |
| `split(input, maxsplit, *, keep_groups, pos, endpos)` | `List[StringSpan]` |
| `split_iter(input, maxsplit, *, pos, endpos)` | `SplitIter`: the pieces of `split`, for a `for` loop |
| `try_match`, `try_search`, `try_finditer` | see [Limiting the work](#limiting-the-work-on-untrusted-input) |

Only `input` and `replacement` are required. `count` and `maxsplit` default to
0, `keep_groups` to `False`, and `pos` and `endpos` to the
[whole input](#searching-part-of-the-input-pos-and-endpos).

### Input: `String` or bytes

Every verb takes its input as a `String` or as a `Span[Byte]`, so a slice
of a file or a network buffer is searched where it lies, without a copy.
A `List[Byte]` converts to a span by itself. A `StringSpan`, such as a
piece another verb returned, goes into `findall`, `findall_groups`,
`split`, `split_iter` and `group_str` as it is, and into the other verbs as
`s.as_bytes()`. All offsets are byte offsets into the span:

```mojo
var re = Regex["\\d+"]()
var buf: List[Byte] = [0x61, 0x34, 0x32, 0xFF]     # a42\xff
print(re.search(buf).span())                       # (1, 3)
print(re.findall("abc 42 7".as_bytes()[4:]))       # ["42", "7"]
```

`findall`, `replace` and `split` return text, so what they cut out of
the input must be valid UTF-8. For arbitrary bytes use `finditer()` or
`spans()`, which return offsets only.

### Output: views into the input

Text that is cut out of the input comes back as a `StringSpan`: a pointer
into the input and a length, not a copy, as in Rust. That is `findall`,
`findall_groups`, `split`, `split_iter`, `group_str` and the values of
`groupdict`.
Verbs that build new text (`replace`, `subn`, `escape`) return a `String`.

The compiler keeps the input alive for as long as a view of it is used,
a temporary included, and rejects a view used after the input was changed,
reassigned or moved:

```mojo
var re = Regex["[a-z]+"]()
var text = String("ab cd")
var words = re.findall(text)
print(words[0] == "ab", words[0] + "!", ",".join(words))   # True ab! ab,cd
text += " ef"
print(words[0])       # error: use of invalidated interior reference
```

(Bytes that are overwritten in place, `buf[0] = ...` on a `List[Byte]`, show
through its views, and a `String` changed through a second `ArcPointer` to it
leaves them dangling, as it does the standard library's own `s.strip()`.) A `StringSpan` compares, prints, concatenates, parses
(`Int(s)`) and hashes like a `String`, but it does not turn into one by
itself. `String(s)` makes the copy where an owned value is needed:

| No longer compiles (it did when these were `String`s) | Write |
| --- | --- |
| `var s: String = m.group_str(text, 1)`, `f(s)` where `f` takes a `String` | `String(m.group_str(text, 1))` |
| `var l: List[String] = re.findall(text)`, `sort()` of the results, views of several inputs in one list, results that outlive the input | `[String(s) for s in re.findall(text)]` |
| `d[s]` and `s in d` with a `Dict[String, V]` or a `Set[String]` | `d[String(s)]` |
| `re.findall(text) == ["ab", "cd"]` | `[String(s) for s in re.findall(text)] == ["ab", "cd"]`; in a test, `assert_equal(re.findall(text), ["ab", "cd"])` works as it is |
| `re.search(s)`, `re.match(s)`, `re.replace(s, ...)`, ... on a piece of an earlier result | `re.search(s.as_bytes())` |
| `"ab" in re.findall(text)` | `"ab" in [String(s) for s in re.findall(text)]` |
| `return m.group_str(text, 1)` in the function given to `replace` | `return String(m.group_str(text, 1))` |
| `m.group_str(text, 1) if m.matched else "none"` | `String(m.group_str(text, 1)) if m.matched else "none"` |
| `s = m.group_str(s, 1)`, `s = " ".join(re.findall(s))`: the result goes into the input itself | `var t = String(m.group_str(s, 1))`, then `s = t^` (`s = String(...)` is refused too: the new value would be built where the old one is still being read) |
| `s += m.group_str(s, 1)` | `s += String(m.group_str(s, 1))` |

One expression still compiles and means something else:
`m.group_str(text, 1) or "none"` was a `String` and is now a `Bool`. Write
`String(m.group_str(text, 1)) or "none"`.

### Matching

`match()` tests whether the **entire** input matches the pattern:

```mojo
var re = Regex["\\d{3}-\\d{4}"]()

var result = re.match("555-1234")
print(result.matched)  # True

var result2 = re.match("call 555-1234")
print(result2.matched)  # False (not a full match)
```

`match_prefix()` is Python's `re.match`: the match has to start at the
beginning, and may end anywhere. Its end is Python's too (leftmost-first,
so `a|ab` on `"ab"` is `(0, 1)`):

```mojo
var re = Regex["\\d+"]()
re.match_prefix("123abc").span()    # (0, 3)
re.match_prefix("x123").matched     # False
re.match_prefix("x123", 1).span()   # (1, 4): start at offset 1
```

### Searching

`search()` finds the **first** occurrence of the pattern anywhere in the input:

```mojo
var re = Regex["\\d+"]()
var result = re.search("abc 42 def 99")
if result:
    print(result.start, result.end)  # 4 6
```

`is_match()` answers whether there is a match, and skips the work that
only the match's position needs. It also stops as soon as a match is
certain: `ERROR.*` is decided by the five bytes of `ERROR`, however long
the line. (A pattern with a lookaround, a backreference or a line
anchor such as `(?m)^` may still walk to the end `search()` would report.) `count()` is the number of matches
`finditer()` would return:

```mojo
var re = Regex["\\d+"]()
re.is_match("abc 42")     # True
re.count("1 22 333")      # 3
```

### Find All

`findall()` returns the text of all non-overlapping matches, as [views into the input](#output-views-into-the-input). If the pattern has a capture group, it returns group 1's text instead of the full match, and `""` for a match in which group 1 did not participate (as Python does for a one-group pattern):

```mojo
var re = Regex["\\d+"]()
var matches = re.findall("12 apples, 3 bananas, 456 cherries")
# matches: ["12", "3", "456"]

# With a capture group, findall returns group 1
var re2 = Regex["<(\\w+)>"]()
var tags = re2.findall("<html><body><p>")
# tags: ["html", "body", "p"]

# A match that did not use group 1 contributes ""
var re3 = Regex["(a)|b"]()
var parts = re3.findall("ab")
# parts: ["a", ""]
```

`findall_groups()` returns every group of every match, where Python's
`findall` would return tuples:

```mojo
var kv = Regex["(\\w+)=(\\w+)"]()
var pairs = kv.findall_groups("a=1 b=2")
# pairs: [["a", "1"], ["b", "2"]]
```

Matches do not overlap. For those that do, put the pattern into a capture
group in a lookahead, as in Python:

```mojo
var two = Regex["(?=(\\w\\w))"]()
two.findall("abcd ef")    # ["ab", "bc", "cd", "ef"]
```

### Find Iter

`finditer()` returns all non-overlapping matches as `MatchResult` values
(spans plus capture slots); `group_str()` reads the text of a group:

```mojo
var re = Regex["(\\w+)@(\\w+)"]()
var input = "mail bob@host now"
var matches = re.finditer(input)
for i in range(len(matches)):
    ref m = matches[i]
    print(m.start, m.end, m.group_str(input, 1), m.group_str(input, 2))
# 5 13 bob host
```

A pattern that can match empty also matches between the characters, except
right behind the match before it:

```mojo
Regex["a*"]().spans("baac")            # [(0, 0), (1, 3), (4, 4)]
Regex["a*"]().replace("baac", "-")     # "-b-c-"
```

`iter()` yields the same matches one at a time, as they are found, so
leaving the loop early leaves the rest of the input unread and nothing is
collected:

```mojo
for m in re.iter(input):
    print(m.start)
    break
```

The iterator borrows the `Regex` and the input; the compiler rejects a
program that moves or changes either while it is in use.

A loop that only asks where the matches are can leave the groups out. Its
matches are a `MatchResult[0]`, and a pattern with groups is not walked a
second time to fill them, which is half of the time for long matches:

```mojo
for m in re.iter[captures=False](input):
    print(m.start, m.end, m.group_str(input, 0))
# 5 13 bob@host
```

### Spans

`spans()` returns the `(start, end)` of every match `finditer()` would
report, without the capture slots.

```mojo
var re = Regex["(\\w+)@(\\w+)"]()
var sp = re.spans("mail bob@host now x@y")
# sp: [(5, 13), (18, 21)]
```

### Replace

`replace()` substitutes all matches with a replacement string. The
template may reference groups as `\1`-`\99`, `\g<N>` (`\g<0>` is the whole
match) or `\g<name>`; `\\` is one backslash. A group that did not
participate expands to nothing. Anything else is copied as written — a
reference to a group the pattern does not have included: `replace()` never
raises.

```mojo
var re = Regex["(\\w+)@(\\w+)"]()
var result = re.replace("alice@home bob@work", "\\1 at \\2")
# result: "alice at home bob at work"

# Named group backreferences
var re2 = Regex["(?P<first>\\w+) (?P<last>\\w+)"]()
var result2 = re2.replace("Jane Doe", "\\g<last>, \\g<first>")
# result2: "Doe, Jane"
```

`\10` is group 10, as in Python: a second digit always belongs to the
number, and a pattern with fewer groups does not have that group. For
group 1 followed by a "0" write `\g<1>0`.

A template that is known when the program is built can be a compile-time
parameter. It is then checked against the pattern, and a mistake is a
**compile error**:

```mojo
re2.replace["\\g<last>, \\g<first>"]("Jane Doe")   # "Doe, Jane"
re2.replace["\\g<lats>"]("Jane Doe")               # does not compile
```

For a template that comes from outside, the static
`Regex[p].check_template(text)` raises on the same mistakes: a bad or
unfinished reference, an octal escape (`\0`, `\101`: Python writes the
character), a letter that is no escape in Python, a lone backslash at the
end.

In place of a template, `replace()` takes a function from the match to its
replacement. It captures the input when it needs the text, and may raise:

```mojo
var text = String("alice@home bob@work")

def shout(m: Regex["(\\w+)@(\\w+)"].Match) {imm text} -> String:
    return m.group_str(text, 1).upper()

re.replace(text, shout)                              # "ALICE BOB"
re.replace("a@b cc@d", lambda m: String(m.end - m.start))   # "3 4"
```

A third argument limits the number of replacements (0 means no limit, a
negative number no replacement), and `subn()` also returns how many there
were. Both take every form of replacement:

```mojo
var commas = Regex[","]()
commas.replace("a,b,c,d", ";", 2)        # "a;b;c,d"
var r = commas.subn("a,b,c", ";")        # r[0] = "a;b;c", r[1] = 2
```

### Split

`split()` divides the input at each match of the pattern. The pieces are
[views into the input](#output-views-into-the-input):

```mojo
var re = Regex["[,;\\s]+"]()
var parts = re.split("one, two; three   four")
# parts: ["one", "two", "three", "four"]
```

A second argument limits the number of splits (0 means no limit, a negative
number no split). `keep_groups=True` also returns the text of the capture
groups between the pieces, which Python always does:

```mojo
var op = Regex["\\s*([-+*/])\\s*"]()
op.split("a + b*c", 1)                   # ["a", "b*c"]
op.split("a + b*c", keep_groups=True)    # ["a", "+", "b", "*", "c"]
```

`split_iter()` yields the pieces one at a time, as `iter()` does the matches.
It makes no list, which on a short line is half of the time:

```mojo
for word in re.split_iter("one, two; three   four"):
    print(word)
```

### Searching part of the input: `pos` and `endpos`

Every verb takes Python's `pos` and `endpos`, as byte offsets into the
input. They are not a slice:

- `endpos` cuts the input there: `$`, `\b` and lookahead see it end;
- `pos` is only where a match may start. The bytes before it are still
  context, so lookbehind and `\b` see them, and `^` (without MULTILINE)
  still matches at offset 0 alone.

```mojo
var re = Regex["\\d+"]()
re.search("abc 42 def 99", 6).span()             # (11, 13)
re.search("abc 42 def 99", 6, 12).span()         # (11, 12)
re.match("abc 42 def", 4, 6).matched             # True: exactly input[4:6]
re.findall("1 22 333", 2)                        # ["22", "333"]
re.replace("1 22 333", "#", pos=2, endpos=4)     # "1 # 333"

var after_a = Regex["(?<=a)b"]()
after_a.search("ab", 1).matched                  # True: the "a" is seen
var first = Regex["^b"]()
first.search("ab", 1).matched                    # False
```

`replace`, `subn` and `split` take the two by keyword, every other verb
also positionally. Give `pos` whenever you give `endpos`:
`search(input, 0, endpos)`. `replace` keeps the
text outside the window as it is; `split` returns the pieces of
`input[pos:endpos]`. Offsets out of range are clamped, and `pos > endpos`
matches nothing. All reported offsets count from the start of the input.

In UTF-8 mode the two should fall between characters; inside one, `.` and
the classes do not match the partial character (a part in `(?-u:...)` does),
and an empty match at `pos` itself counts.

### Limiting the work on untrusted input

Most patterns cannot run away: they run on a DFA, or on a backtracker with
the linear-time Pike VM behind it. A pattern with a **backreference** has no
such engine. A walk that turns out long remembers what failed with which
captures, so the worst case is not exponential in the input as in Python and
PCRE, but it can be a high power of it. When such a pattern meets input you do not trust, use the verbs that take a
limit. They raise `MatchLimitExceeded` instead of running on:

```mojo
from emberregex import MatchLimitExceeded, Regex

var re = Regex["(a*)*\\1b"]()
try:
    var m = re.try_search(text, max_steps=1_000_000)
except e:                       # e is MatchLimitExceeded: no answer
    reject(text)
```

| Verb | Within the limit |
| --- | --- |
| `try_match(input, pos=0, endpos=Int.max, *, max_steps)` | what `match` returns |
| `try_search(input, pos=0, endpos=Int.max, *, max_steps)` | what `search` returns |
| `try_finditer(input, pos=0, endpos=Int.max, *, max_steps)` | what `finditer` returns |

- An answer is always the plain verb's answer. A call that ran out raises; it
  never reports "no match".
- `max_steps` covers the whole call, not one start position. A step is one
  state of the pattern visited; a run of `[a-z]*` is one step whatever its
  length. A search spends at least one step per position it tries, so let the
  limit grow with the input. `0` or less allows no attempt and raises.
- The limit counts steps, not time: a step that scans a run or compares a
  backreference costs up to the length of the input. `(.*)\1b` over 80 KB
  takes about a second to spend 1,000,000 steps, so bound the input's length
  too.
- A call can do up to about twice `max_steps` before it raises, and can hold
  up to about a hundred bytes per step, on the heap.
- Near the limit, whether a call gets its answer can depend on how much
  stack the thread has left.
- A pattern without a backreference or an atomic group ignores the limit and
  never raises, so generic code can use these verbs for every pattern.
- `RegexSet` has these verbs too: see
  [Limiting the work of a set](#limiting-the-work-of-a-set).

### Searching a stream

`RegexStream` is `spans()` for text that arrives in pieces: a socket, or a
file too large to load. The offsets count from the start of the stream, and
however the text is cut, all calls together return what `spans()` returns
for the whole.

```mojo
from emberregex import RegexStream

var st = RegexStream["[a-z]+@[a-z]+"]()
st.scan("mail bob@exa")    # []
st.scan("mple, or not")    # [(5, 16)]
st.close()                 # [] - the text ends here
```

`scan()` takes a `String` or a `Span[Byte]`, and a piece may end inside a
UTF-8 character. A match is returned by the first call that makes it certain.
`ERROR` is reported by the piece with its last `R`; `\d+` or `foo\b` needs the
byte behind it, and `foo$` needs `close()`. After `close()`, another `scan()`
raises `StreamError.closed`; `reset()` starts over at offset 0. `offset()` is
the number of bytes read so far. Copying a stream forks it.

The stream keeps the text a match could still begin in, because it reads back
over a match to find its start. Between matches that is nothing, for
`[a-z]+@` the current word, and for `(?s)a.*z` everything behind the first
`a`. The third parameter limits how much of the text that may be:

```mojo
RegexStream["(?s)a.*z", max_hold=1 << 20]()    # default: 64 MiB
```

A stream that would have to keep more than that after a `scan()` lets go of
the text. The matches it found are still returned, and every later call raises
`StreamError.hold_exceeded` until `reset()`. `held()` is what the stream has
in memory; text it no longer needs goes only once that is half of it, so
`held()` can be up to twice the limit.

These do not compile as a stream, and the error names the reason:

- backreferences and lookaround;
- `^` and `$` in CRLF mode, and `\b` and the word edges under `(*UCP)`;
- atomic groups and possessive quantifiers that the compiler cannot drop;
- a pattern that goes on after `(?m)$` (`(?m)a$\nb`);
- a pattern that can match the empty string;
- a pattern too large for the compile-time tables, as `a[^z]{0,9}z` and
  `(?u)\p{L}+` already are.

Like `finditer()`, a pattern such as `a.*b|a` can take quadratic time: each
`a` is only settled at the end of its line, and the text behind it is then read
again.

The scan reads every byte it cannot skip in bulk, at up to about 2 ns each on
log-like text. With the whole text in memory `finditer()` and `spans()` can be
five times faster, since they look for a literal of the pattern first.

`SetStream` (below) looks for several patterns at once, and answers another
question:

|                      | `RegexStream`                      | `SetStream`                          |
| -------------------- | ---------------------------------- | ------------------------------------ |
| Patterns             | one                                | many                                 |
| Reports              | `(start, end)`, no overlaps        | `(id, end)` for every end            |
| `a+` on `aaa`        | `(0, 3)`                           | ends 1, 2 and 3                      |
| Keeps text           | where a match could still begin    | never                                |
| After `close()`      | `scan()` raises until `reset()`    | `scan()` goes on as if the text had not ended: call `reset()` first |
| `\b`, `\B`, `\<`, …  | yes                                | refused                              |
| Lazy quantifiers     | decide the end, as in `finditer()` | change nothing: every end is reported |

### Escaping literal text

`escape()` backslash-escapes every regex metacharacter of a string, so the
result matches that string and nothing else. It evaluates at compile time,
which is where a pattern is put together:

```mojo
from emberregex import Regex, escape

var re = Regex["^" + escape("1+1=2") + "$"]()   # the pattern ^1\+1=2$
re.match("1+1=2").matched  # True
re.match("11=2").matched   # False
```

The escaped characters are Python 3.7+ `re.escape`'s —
`()[]{}?*+-|^$\.&~#` and the whitespace ` \t\n\r\v\f` — so the result
reads the same inside a `[...]` class and under `(?x)`. `escape()` is also
an ordinary function on a run-time `String`. Inside a pattern, `\Q...\E`
does the same job without a function call (see Supported Syntax).

### Flags

Pass `RegexFlags` as a second parameter, or use inline flag syntax in the
pattern. The parameter is sugar for the inline form: `Regex[p, flags]`
compiles `(?flags)p` (after any leading `(*UTF8)` verb).

```mojo
from emberregex import Regex, RegexFlags

# Explicit flag
var re = Regex["hello", RegexFlags(RegexFlags.IGNORECASE)]()
re.match("HELLO").matched  # True

# Inline flag (equivalent)
var re2 = Regex["(?i)hello"]()
re2.match("HeLLo").matched  # True

# Combined flags: `|` the values (same as inline `(?im)`)
comptime IM = RegexFlags(RegexFlags.IGNORECASE) | RegexFlags(
    RegexFlags.MULTILINE
)
var re3 = Regex["^[a-z]+", IM]()
var lines = re3.findall("foo\nBAR\nbaz")
# lines: ["foo", "BAR", "baz"]

# Dotall: . matches \n
var re4 = Regex["(?s)a.b"]()
re4.match("a\nb").matched  # True
```

| Flag | Inline | Effect |
| --- | --- | --- |
| `RegexFlags.IGNORECASE` | `(?i)` | case-insensitive matching (ASCII; with `(?u)`, Unicode case — see below) |
| `RegexFlags.MULTILINE` | `(?m)` | `^` and `$` also match at `\n` boundaries |
| `RegexFlags.DOTALL` | `(?s)` | `.` also matches `\n` |
| `RegexFlags.CRLF` | `(?R)`, `(*ANYCRLF)` | CRLF mode (Rust): lines end at `\r\n`, `\n` or a lone `\r` for `.`, `(?m)^` and `(?m)$` (see below) |
| `RegexFlags.VERBOSE` | `(?x)` | whitespace and `#` comments in the pattern are ignored |
| `RegexFlags.UNICODE` | `(?u)`, `(*UTF8)` | UTF-8 mode: `.` and classes match one codepoint (see below) |
| — | `(?U)` | ungreedy mode (PCRE, Rust): quantifiers are lazy and a trailing `?` makes them greedy — `(?U)<.+>` is `<.+?>` |
| — | `(?a)` | Python's ASCII flag: switches `(*UCP)` off, whole pattern or scoped (`(?a:\w)`); without `(*UCP)` it has no effect, `\d` `\w` `\s` are ASCII already. `(?-a)` is a compile error |
| `RegexFlags.UCP` | `(*UCP)` | with UTF-8 mode: `\d \w \s`, `\b` and the POSIX classes mean their Unicode sets (see below); no inline letter, as in PCRE |
| `RegexFlags.VERSION1` | `(?V1)` | bracket classes take nested sets and the set operators `\|\|` `~~` `&&` `--` (see Class set operations); global only |

`RegexFlags(...).has(RegexFlags.DOTALL)`, or `.dotall()` and so on, asks a value
for one flag.

A flag group before any pattern content is a flag of the whole pattern. One
further on holds **from there to the end of the group it stands in**, the
later alternatives included, as in Rust, PCRE and Perl:

| Pattern | Is |
| --- | --- |
| `a(?i)b\|c` | `a(?i:b)\|(?i:c)` |
| `(a(?i)b)c` | `(a(?i:b))c` |
| `(?i)a(?-i)b` | `(?i:a)b` |
| `a(?x) b # c` | `ab`: blanks and comments from there on |

A scoped group `a(?i:b)` says the same with its end in sight; `(?U:...)`
and `(?-U:...)` scope ungreedy mode the same way. UTF-8 mode can begin half
way (`(?u)`) and end there (`(?-u)`, see [Unicode](#unicode-utf-8-mode)). Two
flags are refused half way: `(?V1)` is one decision for a whole pattern, and a
bare `(?R)` would be recursion in PCRE (`(?R:...)` and `(?mR)` are flags
anywhere). A flag group is nothing a quantifier can repeat: `a(?i)*` is
an error.

#### CRLF mode: `(?R)`

By default a line ends at `\n` and nowhere else, so on text with Windows
line ends `(?m)^\w+$` finds nothing: the `\r` is in the way. In CRLF mode
— Rust's `(?R)`, spelled `(*ANYCRLF)` in PCRE — `\r\n`, `\n` and a lone
`\r` each end a line:

```mojo
var lines = Regex["(?mR)^\\w+$"]()
lines.findall("one\r\ntwo\nthree\r\n")   # ["one", "two", "three"]
```

- `.` and `\N` take neither `\r` nor `\n` (`(?s).` still takes both).
- With `(?m)`, `$` holds before a line end and `^` after one, never
  between the two bytes of a `\r\n`. Without `(?m)` they are the ends of
  the input as always; `\A` and `\z` never change.
- The answers are those of Rust's `regex` crate. PCRE differs in two
  corners: its `(?m)$` also holds between `\r` and `\n`, and its `(?m)^`
  not at the very end of the input after a line end.
- `(?R:...)` and `(?-R:...)` scope it; `(*LF)` at the head is the default.
  A bare `(?R)` after pattern content means recursion in PCRE and is a
  compile error.

`.` costs what it always does. `^` and `$` under `(?mR)` do not: no DFA
table models them, so the pattern runs on the backtracker. A leading `^`
is tried at line starts only, as under `(?m)`; `$`, or a `^` in one arm of
an alternation, has no such shortcut. On input with `\n` line ends only,
use `(?m)`.

## Capture Groups

Use parentheses to capture submatches. Groups are 1-indexed:

```mojo
var re = Regex["(\\d{4})-(\\d{2})-(\\d{2})"]()
var result = re.search("date: 2026-03-22")
if result:
    var year = result.group_str("date: 2026-03-22", 1)   # "2026"
    var month = result.group_str("date: 2026-03-22", 2)  # "03"
    var day = result.group_str("date: 2026-03-22", 3)    # "22"
```

### Non-Capturing Groups

Use `(?:...)` when you need grouping without capturing:

```mojo
var re = Regex["(?:https?|ftp)://\\S+"]()
```

### Named Groups

Use `(?P<name>...)` — or `(?<name>...)` / `(?'name'...)` — to name capture
groups, and read them by name through the `Regex` (a `MatchResult` only
knows how many groups there are):

```mojo
var re = Regex["(?P<proto>https?)://(?P<host>[^/]+)"]()
var input = "visit https://example.com/page"
var result = re.search(input)
if result:
    var proto = re.group_str["proto"](result, input)  # "https"
    var host = re.group_str["host"](result, input)    # "example.com"
    var where = re.group_span["host"](result)         # (14, 25)
    var named = re.groupdict(result, input)
    # named: {"proto": "https", "host": "example.com"}
```

The name in `group_str["proto"]` is a compile-time parameter: it is
resolved to the group's number while the program is built, so it costs
exactly what `result.group_str(input, 1)` costs, and a name the pattern
does not define is a **compile error**. Everything below is a static
member, usable on the type (`Regex[p].group_count`) or on a value:

| Member | Returns | Description |
| --- | --- | --- |
| `group_count` | `Int` (comptime) | Number of capture groups, named or not |
| `group_index["name"]()` | `Int` | Number of the group called `name`, resolved at compile time; an unknown name does not compile |
| `group_index(name)` | `Int` | The same lookup for a run-time `String`: `-1` when the pattern has no such group (an index the `MatchResult` accessors answer with `""`, `(-1, -1)` and `False`) |
| `group_names()` | `List[String]` | Name of every group, indexed by group number: entry 0 is the whole match and always `""`, as is the entry of an unnamed group |
| `groupdict(result, input)` | `Dict[String, StringSpan]` | Text of every named group, by name. A group that did not participate maps to `""` (Python: `None`); empty when nothing matched |
| `group_str["name"](result, input)` | `StringSpan` | `result.group_str(input, n)` by name |
| `group_span["name"](result)` | `Tuple[Int, Int]` | `result.group_span(n)` by name |
| `group_matched["name"](result)` | `Bool` | `result.group_matched(n)` by name |

A program that uses none of these carries no name table.

## Which engine did my pattern get?

Engine selection is a compile-time function of the pattern, and
`Regex[p].explain()` prints its outcome — one `key: value` line per fact:

```mojo
print(Regex["(\\d+)-(\\d+)"].explain())
# pattern: (\d+)-(\d+)
# flags: none
# mode: bytes
# groups: 2
# group names: none
# nfa states: 10
# match engine: backtracker
# match fallback: none
# search engine: leftmost-first DFA + backtracker captures (Sheng, 16 lanes)
# search fallback: none
# prefilter: fingerprint, pivot byte
# required byte: "-"
# start anchor: none
# dfa states: classic=4 leftmost-first=4 reverse=4
```

| Line | Values |
| --- | --- |
| `flags` | letters of the `RegexFlags` parameter, or `none` (inline flags are part of `pattern`; `UCP` and `VERSION1` have no letter and are not shown) |
| `mode` | `bytes`, or `UTF-8` under `(?u)` / `(*UTF8)` |
| `group names` | `1=year 2=month`, or `none` |
| `match engine` | what `match()` runs: `class run` (behind a table: `eager DFA, class run from 24 bytes`), `literal sandwich`, `SIMD literal`, `Teddy`, `Sheng DFA (N lanes)`, `eager DFA`, `lazy DFA`, `backtracker`, `heap-stack backtracker` (a pattern too wide for the other) |
| `search engine` | what `search` / `finditer` / `findall` / `spans` / `replace` / `split` run: `class runs`, `word list (N)`, `literal list (N)`, `SIMD literal`, `leftmost-first DFA`, `leftmost-first DFA + backtracker captures`, `lazy leftmost-first DFA` (each of these three may end ` (Sheng, N lanes)`), `Teddy`, `backtracker`, `heap-stack backtracker` |
| `match fallback`, `search fallback` | the engine a verb continues on when the first gives up: `Pike VM`, `heap-stack backtracker` (patterns with a backreference or an atomic group), or `none` |
| `prefilter` | how the search verbs find candidate starts, comma-separated: `literal prefix ".."`, `Teddy prefix`, `inner literal ".."`, `reverse-inner literal ".."`, `pivot byte`, `line starts`, `literal window ".."`, `repeated byte`, `word starts`, `first-byte set`, `fingerprint`, `start masks`, `bucket masks` or `grams` (of a literal list), `gap before a rare part`, `from the end`, or `none` |
| `required byte` | a byte every match contains (an input without it fails at once), or `none` |
| `start anchor` | `^`, `(?m)^`, `(?mR)^` or `none` |
| `dfa states` | sizes of the classic, leftmost-first and reverse tables; `-` for one the pattern does not build |

A short input can take a shorter way than the line says: up to 256 bytes,
`match()` of a small pattern that the next byte always decides
(`\d{4}-\d\d`) runs on the backtracker's code, not on its table.

The keys, their order and the value names are stable, so a test can pin a
lane with one line — `"match engine: eager DFA\n" in R.explain()`.
The values are whatever this build makes of the pattern: Sheng and Teddy
exist only on targets with a native byte shuffle, and the numbers move
when the builders do. The text is assembled at compile time and stored as
a string constant; a program that never calls `explain()` does not
contain it, and one that does builds every table the text mentions.

## MatchResult

`match()`, `match_prefix()`, `search()`, `finditer()` and `iter()` give
`MatchResult` values, and the function form of `replace()` receives one. Its
type has the name `Regex[p].Match`:

| Method | Returns | Description |
| --- | --- | --- |
| `result.matched` | `Bool` | Whether the pattern matched |
| `result.start` | `Int` | Start byte offset of the match |
| `result.end` | `Int` | End byte offset of the match |
| `result.span()` | `Tuple[Int, Int]` | `(start, end)` of the full match |
| `result.group_str(input, n)` | `StringSpan` | Text captured by group `n`, a [view into `input`](#output-views-into-the-input); group 0 is the whole match. `""` when the group did not participate |
| `result.group_span(n)` | `Tuple[Int, Int]` | `(start, end)` of group `n`; `(-1, -1)` when it did not participate |
| `result.group_matched(n)` | `Bool` | Whether group `n` participated in the match |
| `result.group_count` | `Int` (comptime) | Number of capture groups |
| `result.slots` | `Array[Int, 2 * group_count]` | Offsets of groups 1..N as `[start, end]` pairs, -1 where a group did not participate |
| `Regex[p].Match.no_match()` | `Match` | A result that did not match, to start a variable with |

`MatchResult` is truthy when matched, so you can use it directly in `if`
statements, and it prints its span and its number of groups.
Groups are numbered from 1 and group 0 is the whole match, as in Python; an
index the pattern has no group for reads like a group that did not
participate. For groups by name see Named Groups above.

## Supported Syntax

### Characters and Classes

| Syntax | Description |
| --- | --- |
| `.` | Any character except newline (unless DOTALL); in CRLF mode except `\r` and `\n` |
| `\d`, `\D` | Digit `[0-9]` / non-digit (Unicode `Nd` under `(*UCP)`) |
| `\w`, `\W` | Word character `[a-zA-Z0-9_]` / non-word (Unicode letters, marks, digits and connectors under `(*UCP)`) |
| `\s`, `\S` | Whitespace `[ \t\n\r\f\v]` / non-whitespace (Unicode whitespace under `(*UCP)`) |
| `\t`, `\n`, `\r` | Tab, newline, carriage return |
| `\f`, `\v`, `\a`, `\e` | Form feed (`\x0c`), vertical tab (`\x0b`), bell (`\x07`), escape (`\x1b`) |
| `\N` | Any character except newline, also under `(?s)` (PCRE). `\N{3}` repeats it; `\N{name}` and `\N{U+...}` are compile errors |
| `\R` | One line break (PCRE): `\r\n`, or one of `\n` `\x0b` `\f` `\r` — plus U+0085, U+2028 and U+2029 under `(?u)`. Not atomic, see below |
| `\Q...\E` | Literal text: nothing between the two is special, in a class too. An unterminated `\Q` runs to the end of the pattern; a quantifier after `\E` repeats the last character (`\Qab\E+` is `ab+`) |
| `[\b]` | Backspace (`\x08`) **inside a class** — outside, `\b` is a word boundary |
| `\xHH` | Hex escape, exactly two digits: a byte, or under `(?u)` the code point |
| `\x{...}`, `\u{...}`, `\uHHHH`, `\UHHHHHHHH` | The character with that code point, with or without `(?u)`: `\x{e9}` is `é`, where `\xe9` alone is the byte E9. In a class, one above U+007F needs `(?u)` |
| `\o{...}` | The same in octal (PCRE) |
| `\0oo`, `\ooo` | Octal escape: `\0` plus up to two octal digits, or exactly three (`\101` = `A`); inside a class all numeric escapes are octal |
| `\cX` | Control character (PCRE formula: uppercase X, then XOR `0x40`) |
| `\h`, `\H` | Horizontal whitespace `[ \t]` / negation |
| `[[:alpha:]]` | POSIX class (also `digit alnum upper lower space blank punct xdigit word cntrl print graph ascii`) |
| `[[:^alpha:]]` | Negated POSIX class (over every codepoint in UTF-8 mode) |
| `[abc]` | Character class |
| `[a-z]` | Character range |
| `[^abc]` | Negated class |
| `\p{L}`, `\P{L}`, `\pL` | Unicode property / negation, also as a class member (`[\p{L}\d_]`) — only in UTF-8 mode (`(?u)`), a compile error without it; see below |
| `\.`, `\-`, `\#`, … | Any escaped non-alphanumeric character is that character (Python's rule), but for `\<` and `\>` outside a class, which are word edges; an escaped ASCII letter or digit that is not a known escape is a compile error |

`\R` is the plain alternation `(?:\r\n|[\n\x0b\f\r])` with `\r\n` tried
first. PCRE makes it an atomic group — once it has taken `\r\n` it never
gives the `\n` back — and here it is not one, because that would take the
pattern off the DFA engines. The two differ when what follows `\R` can
only match that `\n`: `\R\n` matches `"\r\n"` here and does not in PCRE,
and `\R{2}` or `\R\R` match a single `"\r\n"` as two breaks. Write
`(?>\R)` where you need PCRE's meaning, as in `(?>\R){2}` for a blank
line. Without `(?u)` the byte 0x85
is not a line break (in PCRE's 8-bit mode it is): the input is normally
UTF-8, where 0x85 is the second byte of other characters.

### Class set operations (`(?V1)`)

By default a bracket class reads as in Python `re`: `[a-z&&[^aeiou]]` is
the class `{a-z & [ ^}` followed by a literal `]`. The `(?V1)` flag (or
`RegexFlags.VERSION1`) switches the whole pattern to the Python `regex`
module's *version 1* classes, where an unescaped `[` inside a class opens
a nested set and four operators combine sets:

| Syntax | Meaning |
| --- | --- |
| `[a-c[x-z]]` | Nested set (here a union: `a-c` or `x-z`); `[^...]` nests too |
| `[x\|\|y]` | Union |
| `[x~~y]` | Symmetric difference: in `x` or in `y`, not both |
| `[x&&y]` | Intersection |
| `[x--y]` | Difference: in `x` but not in `y` |

```mojo
var re = Regex["(?V1)[a-z&&[^aeiou]]+"]()        # consonants
re.search("eau xyz hello").span()                # (4, 7)
var gl = Regex["(?V1u)[\\p{Greek}--\\p{Lu}]+"]()   # Greek, not uppercase
```

The operators are listed loosest first; plain juxtaposition binds
tightest, so `[ab&&cd]` is `[[ab]&&[cd]]` and `[a-m||x-z&&a-c]` is
`a-m` or (`x-z` and `a-c`). Operands are anything a class can hold:
characters and ranges, `\d \w \s`, `\p{...}`, POSIX classes, nested
sets. A single `|`, `~`, `&` or `-` is still the character, `\[` is a
literal bracket, and under `(?i)` every operand is case-folded before
its operator runs (`(?iV1)[a-z--[aeiou]]` is the consonants in both
cases). The class compiles to one ordinary class, so every engine and
`RegexSet` handle it unchanged.

`(?V1)` selects **only** this class syntax; nothing else of the `regex`
module's version 1 comes with it (no full case folding). It is a global
flag: `(?V1:...)` and `(?-V1)` are errors, and `(?V0)` names the
default. A class cannot end a range: `[a-[b]]` and `[a-\d]` are errors
(the `regex` module reads that `-` as a literal).

### Unicode (UTF-8 mode)

`(?u)` — or the `(*UTF8)` verb — makes `.` and character
classes match one **codepoint** rather than one byte. Offsets stay byte
offsets, which is the library's contract everywhere, but a match starts
and ends on a character boundary: no verb reports an empty match between
the bytes of a character (`(?u)\B` finds nothing inside `é`) unless the
start position passed to `search` is itself inside one. A character is a
well-formed sequence. Each byte of anything else — a stray continuation byte,
a sequence cut short, also by `endpos` — stands for itself, and the positions
around it are boundaries.

```mojo
var re = Regex["(?u)\\p{Greek}+"]()
var m = re.search("hi αβγ there")   # matches "αβγ"
```

A part in `(?-u:...)` is read as bytes: `(?u)é|(?-u:\xa9)` takes the
character or the single byte `A9`. Such a part can begin or end inside a
character, and then so can the match: `(?u)(?-u:\xa9)x` finds the second byte
of `é` and the `x` in `éx`. Only an empty match is none there, and it hides
what the pattern would take only instead of it: inside `é`,
`(?u)(?:(?-u:\xa9)|)` matches the byte, `(?u)(?:|(?-u:\xa9))` nothing.
`(?-u)` behind pattern content does the same up to the end of its group:
`(?u)é|(?-u)\xa9`. Under `(*UCP)`, `\w`, `\b` and the rest are ASCII there,
and `\p{...}` is an error, as in byte mode. (At the very start of a pattern
`(?-u)` decides for all of it: byte mode.)

Without `(?u)`, `[α]` keeps its byte-mode reading ("either UTF-8 byte of
α"), which is deliberate and pinned by a test. Outside a class `α` is its
bytes in a row, which a quantifier repeats as one (`α{2}` is `αα`), and
`(?i)` folds ASCII only. `\p{...}` has no byte-mode
reading — a property is a set of codepoints — so a pattern that uses it
without `(?u)` does not compile.

`\p{...}` accepts:

| Form | Examples |
| --- | --- |
| General category | `\p{L}` `\p{N}` `\p{P}` `\p{S}` `\p{Z}` `\p{M}` `\p{C}`, or by long name: `\p{Letter}` `\p{Punctuation}` |
| Subcategory | `\p{Lu}` `\p{Ll}` `\p{Nd}` `\p{Sc}` `\p{Pd}` `\p{Mn}` …, `\p{Lowercase_Letter}` `\p{Decimal_Number}` …, and `\p{LC}` / `\p{L&}` / `\p{Cased_Letter}` (`Lu`, `Ll` or `Lt`) |
| Script | `\p{Latin}` `\p{Greek}` `\p{Han}` `\p{Devanagari}` …: every script of Unicode 17.0, by name or ISO 15924 code (`\p{Grek}`), plus `Common`, `Inherited` and `Unknown` |
| Script extensions | `\p{scx=Hiragana}` `\p{Script_Extensions=Han}`: also the shared characters a script is written with (`、` is `Common` by script and Han, Hiragana, … by extension) |
| Block | `\p{InGreek}` `\p{InBasic_Latin}` `\p{Block=Cyrillic}` `\p{blk=Arrows}`: a contiguous range, unassigned codepoints included |
| Binary property | `\p{Alphabetic}` `\p{White_Space}` `\p{Uppercase}` `\p{Lowercase}` `\p{Emoji}` `\p{Emoji_Presentation}` `\p{Extended_Pictographic}` `\p{XID_Start}` `\p{XID_Continue}` `\p{ID_Start}` `\p{ID_Continue}` `\p{Hex_Digit}` `\p{Dash}` `\p{Math}` `\p{Cased}` `\p{Ideographic}` … (the UCD binary properties the `regex` module carries, with their aliases: `\p{Alpha}`, `\p{Upper}`, `\p{XIDS}`, `\p{ExtPict}`); `\p{Alphabetic=No}` is the complement |
| Shorthand | `\p{Any}` `\p{Assigned}` `\p{ASCII}` `\p{Digit}` (`Nd`) `\p{Punct}` (`P`) `\p{Space}` (`White_Space`) `\p{XDigit}` `\p{Blank}` `\p{Graph}` `\p{Print}`, and this library's own `\p{Alnum}` (`L` or `N`), `\p{Word}` (`L`, `N`, `Mn` or `_`) |
| Keyed | `\p{gc=Lu}` `\p{General_Category=Letter}` `\p{sc=Greek}` `\p{Script=Greek}` `\p{scx=Greek}` `\p{blk=Greek}` (`:` works as `=`); the key restricts the lookup |
| `Is` / `In` prefix | `\p{IsGreek}` `\p{IsL}` `\p{IsLu}` `\p{IsAlphabetic}`; `\p{InGreek}` is the block |
| Negation | `\P{L}`, `\p{^L}` (and `\P{^L}` is `\p{L}` again) |
| One letter | `\pL` `\PN`: the seven major categories `C L M N P S Z` only, so `\pLu` is `\p{L}` then `u` |

Names match loosely, as UTS #18 asks: case, spaces, hyphens and
underscores are ignored, so `\p{greek}`, `\p{ Lowercase Letter }` and
`\p{lowercase-letter}` all work. An unknown name is a compile error.
A name without a key is looked up as a general category, then a script,
then a binary property, then a block, so `\p{Greek}` is the script and
`\p{InGreek}` or `\p{blk=Greek}` the block. Every name that Rust's `regex`
takes means here what it means there. `\p{Alnum}` and `\p{Word}`, which it
does not have, keep the meaning they had before the binary properties
existed here; `[\p{Alphabetic}\p{Nd}]` is the POSIX-like set, and what `\w`
means under `(*UCP)` is described below.

`\p` and `\P` are also members of a bracket class, mixed freely with
ranges and the other shorthands: `[\p{L}\d_]`, `[^\p{Greek}\s]`,
`[\P{L}0-9]`. As with `\d`, a property cannot end a range (`[a-\p{L}]`
is an error) and a `-` after one is a literal.

Tables are generated from the Unicode Character Database (17.0) by
`tools/gen_unicode_tables.py` and checked in, so building needs no
Python. They are two string literals, and a pattern pays only for
decoding the tables it names.

`(?iu)` is Unicode simple case folding, as in Rust's `regex`: a character
matches every character that folds to the same one, not just its other
case — `s` also matches `ſ`, `k` the Kelvin sign, `σ` also `ς`, and every
Cyrillic, Greek or Latin-extended letter its other cases. The dotted `İ`
and the dotless `ı` are no case of `i`, and a character never matches two:
`ß` matches `ẞ`, not `ss`. The orbits come from the Unicode Character
Database's CaseFolding.txt, of the same release as the property tables
(`tools/gen_case_tables.py` → `case_tables.mojo`). A backreference compares
by the same folding, so `(?iu)(s)\1` matches `sſ` as well as `sS`, and what
it consumes can be longer or shorter than the capture. Folding applies to the characters and ranges a pattern
lists, not to the shorthand escapes, which stay the ASCII sets they are
(next paragraph): `(?iu)[a-z]` matches `ſ`, `(?iu)\w` does not, and
`(?iu)[\W]` does not match `s`. A negated property or POSIX class is the
complement of the folded one, as `[^a]` is: `(?iu)\P{Lu}` matches neither
`A` nor `a`.

#### Unicode `\d \w \s`: `(*UCP)`

UTF-8 mode alone changes `.` and bracket classes; `\d`, `\w`, `\s` and
the POSIX classes stay ASCII, so a pattern ported from Python's `str`
patterns (`\w+` no longer matching `é`) needs one more switch. PCRE's
`(*UCP)` verb — or `RegexFlags.UCP` — gives them their Unicode sets,
inside and outside bracket classes, negated forms included, and `\b` its
Unicode reading:

```mojo
var words = Regex["(*UCP)(*UTF8)\\w+"]()
words.findall("naïve café, 日本語_1!")   # ["naïve", "café", "日本語_1"]
```

| Escape | Under `(*UCP)` | That is |
| --- | --- | --- |
| `\d` | `Nd` | Python's `str.isdecimal()` |
| `\w` | `Alphabetic`, `M`, `Nd`, `Pc`, U+200C or U+200D | the `\w` of Rust's `regex`, of UTS #18 and of the `regex` module: with the combining marks and `‿`, without `²` and `½` |
| `\s` | `White_Space` | Rust's; Python's `str.isspace()` has U+001C-001F as well |
| `[[:digit:]]` `[[:word:]]` `[[:space:]]` | as `\d` `\w` `\s` | |
| `[[:alpha:]]` `[[:upper:]]` `[[:lower:]]` | `Alphabetic`, `Uppercase`, `Lowercase` | the `regex` module's classes |
| `[[:alnum:]]` | `Alphabetic` or `Nd` | |
| `[[:blank:]]` `[[:cntrl:]]` `[[:graph:]]` `[[:print:]]` | `\p{Blank}` `\p{Cc}` `\p{Graph}` `\p{Print}` | |
| `[[:punct:]]` | `P`, and `S` outside `Alphabetic` | every ASCII `[[:punct:]]` character is still one |
| `[[:xdigit:]]` `[[:ascii:]]`, `\h` | unchanged | |

The sets of `\d`, `\w` and `\s` are those of Rust's `regex`, computed from
the Unicode 17.0 tables; the crate itself carries Unicode 16.0, so the two
differ exactly on codepoints assigned since. `(*UCP)` needs UTF-8 mode (a
compile error without `(*UTF8)` or `(?u)`), and a `\w` under it costs
about what `\p{L}` costs to compile. Under `(?i)` `\d`, `\w` and
`\s` are not case-folded: they hold the case variants of all their members
already. `\p{...}` and the POSIX classes are folded.

`\b`, `\B` and the word edges (`\<`, `\b{start-half}`, …) follow: under
`(*UCP)` they test the same word characters as `\w`, so `\bcaf\b` does not
match in `café`. Malformed UTF-8 counts as no word character, but a half
edge does not hold beside it. That is Rust's rule, except behind a stray
continuation byte (see [the table](#differences-from-rusts-regex-and-fancy-regex)). No DFA table
models that boundary — it takes the whole character on either side — so such
a pattern runs on the backtracker, where the ASCII `\b` keeps its pattern on
the DFA lanes. `(?a:\b)` is the ASCII boundary inside a `(*UCP)` pattern,
and without `(*UCP)` `\b` is always that one.

Two caveats worth knowing:

- **Without `(*UCP)`, `\d`, `\w`, `\s` and `\b` stay ASCII**, even
  under `(?u)`. Write `\p{Nd}`,
  `[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}]` or `\p{Space}` for one Unicode
  class, or switch them all with `(*UCP)` (above).
- **Big classes cost compile time.** `\p{L}` is 836 UTF-8 byte-sequences.
  They compile to their minimal byte automaton (968 NFA states), but all
  of that construction happens at compile time: a `\p{L}` pattern adds
  about 10 s to a build, `\p{Nd}` about 3 s. Prefer the narrowest property
  that says what you mean.

### Quantifiers

| Syntax | Description |
| --- | --- |
| `*` | Zero or more (greedy) |
| `+` | One or more (greedy) |
| `?` | Zero or one (greedy) |
| `{n}` | Exactly n |
| `{n,m}` | Between n and m |
| `{,m}`, `{,}` | Missing lower bound reads as 0: `{0,m}` / `{0,}` (Python 3.13 / PCRE2 10.43+) |
| `{n,}` | At least n |
| `*?`, `+?`, `??`, `{n,m}?` | Lazy (non-greedy) variants |
| `*+`, `++`, `?+`, `{n,m}+` | Possessive variants: take as many as possible and give none back. `X*+` is `(?>X*)` |

A quantifier repeats the character in front of it, with or without `(?u)`:
`é+` matches `éé`, though `é` is two bytes. Bytes written as escapes are
taken one by one: `\xc3\xa9+` repeats the `\xa9`.

A repeated group that can match the empty string follows Python (and
PCRE / Perl): an optional iteration that matches empty ends the
repetition. `(a*)*` on `aa` reports group 1 as that final empty
iteration, `(2, 2)`, and `(|a)*` searched in `a` matches the empty string
at 0. A lookaround in the body is one more way to match empty:
`((?<=a)|a)*` on `aa` matches `a` and reports group 1 as `(1, 1)`. A
backreference to an empty capture is another: `(x?)(?:\1(y?))+?\2z` on
`yz` matches with group 2 as `(1, 1)`.

### Anchors and Assertions

| Syntax | Description |
| --- | --- |
| `^` | Start of string (or line with MULTILINE; what ends a line, see CRLF mode) |
| `$` | End of string (or line with MULTILINE) |
| `\A` | Start of string — never promoted by MULTILINE |
| `\z`, `\Z` | End of string — never promoted by MULTILINE (`\Z` is Python's, not PCRE's before-trailing-newline) |
| `\b` | Word boundary (between ASCII word characters and others; Unicode ones under `(*UCP)`) |
| `\B` | Non-word boundary |
| `\b{start}`, `\<` | Start of a word: a word character on the right, none on the left (Rust) |
| `\b{end}`, `\>` | End of a word: a word character on the left, none on the right |
| `\b{start-half}` | No word character on the left, whatever is on the right |
| `\b{end-half}` | No word character on the right, whatever is on the left |
| `(?=...)` | Positive lookahead |
| `(?!...)` | Negative lookahead |
| `(?<=...)` | Positive lookbehind |
| `(?<!...)` | Negative lookbehind |

The half edges put a word filter around a pattern that need not begin or
end with a word character itself: `\b{start-half}-?\d+\b{end-half}` finds
`-3` in `x -3`, where `\b-?\d+\b` finds `3` and `\b` would want a word
character before the `-`. All four cost what `\b` costs and run on the same
engines. A brace behind `\b` that is neither one of these names nor a
repetition is a compile error (`\b\{` is the text), and so is
`\B{start}`.

A lookbehind body may match text of different lengths, as long as the
longest is bounded: `(?<=\$|USD )\d+`, `(?<=^|,)a`, `(?<!a{1,3})b`, and in
UTF-8 mode `(?u)(?<=é|[a-z])x`. `(?<=a+)b` is a compile error, and so is
a variable body that can be longer than 1020 bytes (255 four-byte
characters; a body of one fixed length has no limit). Every length is
tried at every position the assertion is asked at, the longest first, as
in Perl; the order only decides the captures (`(?<=(a|ba))c` on `bac`
sets group 1 to `ba`). Under `(?iu)` a backreference inside a lookbehind
counts as unbounded, because case variants differ in length.

### Groups and Backreferences

| Syntax | Description |
| --- | --- |
| `(...)` | Capture group |
| `(?:...)` | Non-capturing group |
| `(?P<name>...)`, `(?<name>...)`, `(?'name'...)` | Named capture group: Python's spelling and the PCRE / .NET / JavaScript / Rust ones, interchangeable. A name is letters, digits and `_`, and may be defined once |
| `\1` - `\99` | Backreference to captured group (Python's rule: exactly three octal digits read as an octal escape instead) |
| `\g<N>`, `\g{N}`, `\gN` | Backreference by number. Bare `\gN` reads every digit that follows (`\g10` is group 10); write `\g{1}0` for group 1 and a `0` |
| `\g<-N>`, `\g{-N}`, `\g-N` | Relative backreference: the Nth group opened to the left of the reference (`(a)(b)\g{-1}` is `(a)(b)\2`) |
| `(?P=name)`, `\k<name>`, `\k'name'`, `\k{name}`, `\g<name>`, `\g{name}` | Backreference by name |
| `(?>...)` | Atomic group: once it has matched, nothing goes back into it. `(?>a\|ab)c` does not match `abc` |
| `(?(N)yes\|no)`, `(?(name)yes\|no)` | Conditional: `yes` when group N has been captured, else `no` (optional). `(?(<name>)...)` and `(?('name')...)` too. N may be a group that opens later; a name must be defined to the left. Alternatives inside a branch need a group: `(?(1)(?:a\|b)\|c)`. With no branch, `(?(N))` matches the empty string if group N has been captured and fails if not, as in Rust's `fancy-regex` |
| `a\|b` | Alternation |
| `(?# ...)` | Comment (ignored) |

An atomic group or possessive quantifier that cannot change a match is
dropped when the pattern is compiled: in `\d++[a-z]` or `"(?:\\.|[^"\\])*+"`
the next byte alone decides every step, so the pattern is `\d+[a-z]` and runs
on the DFA. One that stays keeps the pattern on the backtracker. If one
attempt there explores too much, or the attempts of one search together do,
the search continues with one bit per (state, position) that failed, so
nothing that failed once is explored again: `(\w++\s?)+;` over words without
a `;` is linear, where Python's is quadratic.

A reference — by number, relative number or name — must come after the
opening parenthesis of the group it names; a forward reference, PCRE's
`\g{+N}` included, is a compile error that gives the name or number and
its position. `\g<...>` is always a backreference, as in Python's
replacement templates and the `regex` module; PCRE reads `\g<N>` /
`\g<name>` as a subroutine call, which this library does not have.

### Not supported

These parse in other engines and are refused here, each with a compile
error that names the construct and its position (`(?1) (subroutine call)
is not supported`), rather than a generic syntax error:

| Syntax | What it is |
| --- | --- |
| `(?(?=...)yes\|no)` | Conditional on an assertion (PCRE, Perl) |
| `(?R)`, `(?1)`, `(?-1)`, `(?&name)`, `(?P>name)` | Recursion and subroutine calls (PCRE). At the head of a pattern `(?R)` is CRLF mode |
| `(?\|...)` | Branch reset group (PCRE) |
| `\V` | Any character but vertical whitespace (PCRE): write `[^\n\x0b\f\r]`. `\v` is the vertical tab alone, as in Rust and Python; all of vertical whitespace is `[\n\x0b\f\r]` |
| `\K`, `\G`, `\X` | Match-start reset, previous-match anchor, grapheme cluster (PCRE) |
| `(*SKIP)`, `(*FAIL)`, `(*COMMIT)`, … | Backtracking verbs, and every leading verb except `(*UTF8)` / `(*UTF)`, `(*UCP)`, `(*ANYCRLF)` and `(*LF)` (PCRE) |

### Differences from Python `re`

Matching follows CPython's `re` on `bytes` patterns: leftmost-first
alternation, greedy and lazy quantifiers, last-iteration captures. The
places where it deliberately does not:

| Here | Python |
| --- | --- |
| `match()` must consume the whole input; `match_prefix()` anchors only the start | `re.fullmatch`; `re.match` |
| `$` (without `(?m)`) matches only at the very end of the input: `^a$` does not match `"a\n"` | `$` also matches before a final newline |
| An empty match that starts where the last match ended is not one, as in Rust: `a*` on `baac` gives `(0, 0)`, `(1, 3)`, `(4, 4)`, and `replace("baac", "-")` gives `-b-c-` | reported: `(0, 0)`, `(1, 3)`, `(3, 3)`, `(4, 4)`, and `-b--c-` |
| After an empty match at `p`, reported or not, iteration (`finditer`, `findall`, `spans`, `count`, `replace`, `split`) resumes at `p + 1`: `a*?` over `"a"` gives `(0, 0)`, `(1, 1)` | retries at `p` for a non-empty match first: `(0, 0)`, `(0, 1)`, `(1, 1)` |
| `findall()` on a pattern with several groups returns group 1's text only; `findall_groups()` returns them all | a tuple of all the groups per match |
| `split()` returns only the pieces between matches, unless `keep_groups=True` | always inserts every capture group's text |
| Under `(*UCP)`, `\w` (and with it `\b`) and `\s` are the sets of Rust's `regex`: `\w` has the combining marks, `‿`, U+200C and U+200D and lacks `²`; `\s` is `White_Space` | a `str` pattern's `\w` is `str.isalnum()` or `_`; its `\s` has U+001C-001F as well |
| `(?iu)i` matches neither `İ` nor `ı`: simple case folding, as in Rust's `regex` | a `str` pattern under `(?i)` takes both |
| A `(?iu)` backreference folds as the literal does: `(s)\1` matches `sſ`, `(σ)\1` `σς` | it compares lower case: neither matches |
| A lookbehind may have a variable, bounded length (see Anchors and Assertions) | every lookbehind needs one fixed length |
| A group that did not participate reads `""` from `group_str()` and `groupdict()`; `group_matched()` tells it from an empty capture | `None` |
| A mistake in a `replace()` template — a reference to a group the pattern does not have included — is copied as written; `replace[template]` and `check_template()` reject it. `\n` stays a backslash and an `n`, and there are no octal escapes | an exception; `\n` is a newline, `\0` and `\101` are characters |
| `\<`, `\>`, `\b{start}`, `\b{end}`, `\b{start-half}` and `\b{end-half}` are word edges, as in Rust | the characters `<` and `>`; `\b` before the text `{start}` |
| A quantifier repeats a whole character without `(?u)` too, as in Rust: `é+` matches `éé` | a `bytes` pattern repeats the last byte: `é+` is `\xc3\xa9+` |
| `(?i)` behind pattern content holds for the rest of the group, as in Rust and PCRE | an error |
| `^*a` and a backreference inside the group it names (`(?:(a\|b\1)c)+`) compile; the reference means the group's last completed capture, as in Rust's `fancy-regex`; a brace with nothing to repeat is text (`{2}`, `x\|{2}`, as in PCRE) | all are errors |
| A possessive quantifier is the atomic group its documentation says it is: `(?:b{2,}){2}+` matches `bbbb` | each repetition of the body is atomic by itself, so the first `b{2,}` keeps all four |
| A conditional on the group it stands in asks for the group's last completed capture, as in Rust's `fancy-regex`: `(?:(a(?(1)b\|c))d)+` on `acdacd` gives `(0, 3)` | false again while the group is open, unless it reopened where it last ended: `(0, 6)`, but `(?:(a(?(1)b\|c)))+` on `acab` gives `(0, 4)` |
| `(?(1))`, a conditional without a branch, fails when group 1 has not been captured: `(a)?(?(1))b` does not match `b` | always matches |
| A conditional on a group captured inside a lookaround, or inside an atomic group that stays (`(?>(a+))(?(1)a)`), and conditionals on more than 8 groups in one pattern, are compile errors | supported |

`RegexSet.scan_spans` differs further (leftmost-longest per pattern); see
Multi-Pattern Scanning.

### Differences from Rust's `regex` and `fancy-regex`

`tools/rust_oracle.py` fuzzes the library against both crates (`regex`
1.13, and `fancy-regex` 0.22 for what `regex` rejects); a difference that
is not in this table is a bug. "Rust" below is both of them unless one is
named.

| Here | Rust |
| --- | --- |
| Matching is over bytes unless the pattern says `(?u)`, and under it `\d`, `\w`, `\s` and `\b` stay ASCII unless it also says `(*UCP)` | Unicode is the default for all of it |
| Unicode 17.0 | Unicode 16.0 |
| Without `(?u)`, `\x{e9}`, `\u{e9}`, `\u00e9` and `\U000000e9` are the character `é`, and an error in a class | the same in `regex` with `unicode(false)`; `fancy-regex` takes them for the byte E9 |
| Without `(?u)`, `[é]` is the class of its two bytes | an error with `unicode(false)` |
| Without `(?u)`, a lookbehind and a backreference work on bytes: `(?<=é)x` matches in `éx`, `(?i)(éi)\1` matches `éIéi` | `fancy-regex` goes back one byte for a character, tries a lookbehind that can match empty between characters only, and ignores case only where the captured text is ASCII: it finds neither. It also takes `é` and `.` for equally long arms of an alternation and does not go back into one |
| Under `(*UCP)` the POSIX classes have their Unicode sets: `[[:alpha:]]` matches `é` | always the ASCII ones |
| `$` and `\Z` match only at the very end | the same for `$`; `\Z` (`fancy-regex`) also before trailing line feeds |
| `(a\|)*` on `aa` ends with an empty iteration: group 1 is `(2, 2)`, as in Python | group 1 is `(1, 2)` |
| A template says `\1`, `\g<name>`; a reference to a group that does not exist is copied | `$1`, `${name}`; it expands to nothing |
| `split(s, maxsplit=1)` cuts once, and `maxsplit=0` means no limit | `splitn(s, 2)` counts the pieces, and `splitn(s, 0)` gives none |
| `findall()` returns group 1's text when the pattern has a group | `find_iter` gives whole matches, as `iter[captures=False]()` does |
| `(?(n)x\|y)`, as `(?(<n>)x\|y)`, asks for the group named `n`, as in Python | in `fancy-regex` the bare `n` is a pattern to match; `(?(<n>)x\|y)` is as here |
| `(?:(a)\|a)(?(1)x\|b)` matches `ab`, as in Perl and PCRE | `fancy-regex` does not go back into a part that it hands to `regex`, so it finds nothing |
| Under `(?U)`, `a*+`, `a++` and `a?+` stay greedy, as in PCRE | in `fancy-regex` they take the lazy choice: `(?U)a*+` on `aa` gives `(0, 0)` |
| Half way through a pattern a bare `(?R)` is an error (PCRE's recursion); `(?R:...)` and `(?mR)` are not | a flag |
| `(?ii)`, `(?i-i)` and `(?i-)` are accepted; the letters behind the `-` win | in `fancy-regex` too; errors in `regex` |
| In a class `[`, `&&`, `--` and `~~` are characters; `(?V1)` makes them set syntax, where `~~`, `&&` and `--` bind in this order, `--` tightest | always set syntax, the operators binding alike from left to right; no `\|\|` |
| `\p{...}` also has blocks (`In...`, `blk=`, or the bare name) and `\p{Alnum}`, `\p{Word}`, `\p{Blank}`, `\p{Graph}`, `\p{Print}`, `\p{XDigit}` and `\p{L&}` | none of those, but `Age`, `gcb`, `wb` and `sb` keys, `\p{sc!=Greek}` and `\N{2}` |
| Whitespace in a class counts under `(?x)` | `regex` ignores it; `fancy-regex` is as here |
| `(?x)` skips ASCII whitespace; `a{1 ,2}` is text, `a + ?` and `\x{ 61 }` are errors | also U+0085, U+00A0 and U+2028, and blanks inside all three |
| `a*+`, `a++`, `a?+` and `a{2}+` are possessive | in `regex` they repeat the repetition: `(?:a*)+`; `fancy-regex` is as here |
| `a**` and `a{2}{3}` are errors | in `regex` they repeat the repetition |
| `[[:foo:]]`, `[b--]` and `a{2,1}` are errors | a nested class, a difference with nothing, and (`fancy-regex`) a repetition |
| Under `(?u)`, `\B` holds around a byte that is not UTF-8, and so do the half edges without `(*UCP)` | they do not |
| Under `(*UCP)`, a stray continuation byte behind a character is malformed text to `\b` and the word edges: on `a` and the byte `A9`, `\>` holds at 1 only | the character before the stray byte still counts as the left neighbour: `\>` holds at 1 and 2 |
| Under `(?u)` an empty match inside a character is none for `String` and `Span[Byte]` input alike: `(?u)x*` on `é` gives `(0, 0)`, `(2, 2)` | the same for `Regex`; `regex::bytes::Regex` reports `(1, 1)` too |
| `[\<]` is the class of `<` | an error in `regex`; `fancy-regex` is as here |
| `\é`, an escaped character that is not ASCII, is that character | an error in `regex`; `fancy-regex` is as here |
| `\N` stops where `.` does, at `\r` too in CRLF mode | in `fancy-regex` only at `\n` |
| `a{ 1, 2 }` is text | a quantifier in `regex`; `fancy-regex` is as here |
| `\h` is a blank | `\h` is a hex digit in `fancy-regex`, an error in `regex` |
| `\R` is not atomic: `\R\n` matches `\r\n` | it is in `fancy-regex` |
| `\g<1>` and `\g1` refer back to what group 1 captured | a subroutine call in `fancy-regex` |
| A reference to a group that opens later, and a name used twice, are errors | `fancy-regex` takes both; a group that has not been captured fails to match |
| A trailing group under `{0}` still counts: `(a){0}` has one group | `regex` drops it |
| `\cA`, `\101`, `\0`, `\o{101}`, `\Q...\E`, `\k{name}`, `\g{-1}` and a repeated lookaround (`(?=a)*`) compile | errors |
| `(?~...)`, `\K`, `\G`, `\O`, `(*FAIL)`, recursion, `(?(DEFINE)...)`, a condition on an assertion (`(?((?=a))a\|b)`), on a relative group (`(?(-1)...)`) or on a group captured in a lookaround, a conditional with three branches, `(?<=a+)`, names with `.`, `[`, `]` or letters outside ASCII | `fancy-regex` has them (names: both) |

## Multi-Pattern Scanning

`RegexSet[patterns]` scans once and reports **every** pattern that matches:

```mojo
from emberregex import RegexSet

def main():
    var db = RegexSet[["ERROR", "\\d+ms", "GET /[a-z]+"]]()
    for m in db.scan("ERROR 42ms GET /api"):
        print(m.id, m.end)   # (0,5) (1,10) (2,17) (2,18) (2,19)
```

The contract is Hyperscan's: report `(id, end)` for every position where some
match of that pattern ends, ordered by end then id. That is why id 2 reports
three times above — `GET /a`, `GET /ap`, and `GET /api` each end somewhere.
Note this is **not** `re.finditer` — `ab|a` on `"ab"` reports end 1 *and* end 2.

| Member of `RegexSet[patterns, allow_empty, flags, ext, combos]` | Returns |
| --- | --- |
| `scan(input, pos, endpos)` | `List[SetMatch]`: every `id`, `end` |
| `scan_som(input, pos, endpos)` | `List[SetSpan]`: every `id`, `end`, with its leftmost `start` |
| `scan_spans(input, pos, endpos)` | `List[SetSpan]`: the spans that do not overlap, per id |
| `scan_combined(input, pos, endpos)` | `List[SetMatch]`: `id` is an index into `combos` |
| `is_match(input, pos, endpos)` | `Bool` |
| `matched_ids(input, pos, endpos)` | `List[Int]` |
| `try_scan`, `try_scan_som`, `try_scan_spans`, `try_scan_combined`, `try_is_match`, `try_matched_ids` | the same, or raise: see [Limiting the work of a set](#limiting-the-work-of-a-set) |
| `num_patterns` | `Int` (comptime) |
| `info[id]()` | `ExprInfo`: `min_width` and `max_width` in bytes (-1: no bound), `matches_at_eod` |

The input is a `String` or a `Span[Byte]`, and `pos` / `endpos` are optional.
`SetMatch` and `SetSpan` have the fields `id`, `start` (`SetSpan` only) and `end`.

When the offsets do not matter, ask for less and the scan stops early:

```mojo
db.is_match("x 42ms GET /a")       # True - stops at the first match
db.matched_ids("x 42ms GET /a")    # [1, 2] - ascending, stops once every id has matched
```

Both answer for exactly what `scan` would report: a `QUIET` id never counts, and
offset and length limits apply. In a set with backreferences, lookaround or a
`min_length` a report is only a candidate until it is confirmed, so there the scan
runs to the end and what stops early is the confirming.

Two build-time notes: a pattern that can match the empty string is a compile
error unless you opt in with `RegexSet[patterns, True]()` (`allow_empty`); and
the patterns of a set that do NOT contain a literal are determinized in the
comptime interpreter, 1-5 seconds for a few hundred states — see the top of
`emberregex/set_engine.mojo` for the engines a set gets and what each costs to
build.

### Start of match and spans

```mojo
db.scan_som(input)     # (id, start, end), start = leftmost for that end
db.scan_spans(input)   # per-id leftmost NON-OVERLAPPING spans
```

`scan_spans` is leftmost-longest (POSIX), which agrees with `Regex.finditer`
for greedy unambiguous patterns. An empty match right behind a span is left out
there too.

### Scanning part of an input

```mojo
db.scan(input, 100)         # matches that start at or after byte 100
db.scan(input, 100, 200)    # ... in the input cut at byte 200
```

Every scan verb, `is_match` and `matched_ids` included, takes Python's `pos` and
`endpos`. Offsets stay relative to the whole input. The bytes before `pos` are
not matched but `^`, `\b` and lookbehind still see them, so `^` does not match
at `pos`; `endpos` is the end of the input as far as `$` and lookahead are
concerned. A set with `^` or `\b` pays for that context: a reverse walk per
reported end, or a scan on the Pike VM where the set has no reverse automaton
or the walks add up to more than such a scan.

### Streaming

```mojo
from emberregex import SetStream

var st = SetStream[["ERROR", "\\d+ms"]]()
var a = st.scan(chunk1)    # offsets are GLOBAL
var b = st.scan(chunk2)
var c = st.close()
```

`SetStream[patterns, allow_empty]` takes no flags, `ext` or combinations. It
also has `scan_vectored(chunks)`, which scans a `List` of spans as one text, and
`offset()`, the number of bytes read so far. After `close()`, every further
`scan()`, `scan_vectored()` or `close()` raises `StreamError.closed`; `reset()`
starts over at offset 0. Copying a stream forks it.

A set stream reports ends, and every one of them. For one pattern and the spans
`finditer()` gives, see [Searching a stream](#searching-a-stream).

For sets containing `$` (or `(?m)$`) a match ending exactly at a chunk
boundary is held until the next `scan()` or `close()` — a stream's total
output only equals block mode's after `close()`. Sets with word
boundaries, backreferences, lookaround, atomic groups, the line anchors of
CRLF mode, or a pattern that can match the
empty string are refused at compile time (streaming cannot run the
exact-confirm pass that block mode applies, and its automaton has no
state for a match that consumes nothing). So is a set whose patterns have
more than 512 byte positions together; `a{100}` has 100.

### Per-pattern flags and combinations

```mojo
from emberregex import RegexSet, SetFlags

RegexSet[
    ["ERROR", "timeout", "healthy"],
    flags=[SetFlags.SINGLEMATCH, SetFlags.NONE, SetFlags.QUIET],
    # ext: 5 slots per pattern — (min_offset, max_offset, min_length,
    # edit_distance, hamming_distance), -1 = unset. Wrong sizes are
    # compile errors.
    ext=[0, -1, -1, -1, -1, -1, -1, 3, -1, -1, -1, -1, -1, -1, -1],
    combos=["0 & 1", "!2"],
]
```

`SINGLEMATCH` reports an id once per scan, at its earliest end; `QUIET` never
reports it. `db.scan_combined(input)` evaluates the boolean combinations
(`! > & > |`) over the report stream. Each one reports once, at the first offset
where it is true, which for `!2` is the start of the scan. An operand counts
as matched where its pattern matches under its own `min_offset` /
`max_offset` / `min_length`; `QUIET` and `SINGLEMATCH` only hide reports and
do not affect it. Compile-time facts are available too:
`RegexSet[...].info[0]().min_width`.

A pattern with an `edit_distance` or a `hamming_distance` matches everything
within that many single-byte edits (or substitutions) of one of its matches.
A pattern takes one of the two, not both, and at most 4096 states with its edits.
Neither can be combined with `\b`, `\B`, lookaround, a backreference, an atomic
group or a line anchor in CRLF mode in the same pattern: that is a compile error.
A UTF-8 pattern with a part in `(?-u:...)` that can match empty with its edits
reports no end inside a character.

### Backreferences and lookaround

Hyperscan rejects both. EmberRegex accepts them in a set and reports them
exactly, by widening the pattern into a superset for the fast lanes and
confirming each candidate on the exact backtracking engine (a backreference
confirm continues on the heap-stack backtracker if it exhausts its budget or
the stack bound; a lookaround-only confirm that exhausts its work
budget is finished on the Pike VM — neither ever reports a superset). For
untrusted input there are [verbs with a limit](#limiting-the-work-of-a-set):

```mojo
var db = RegexSet[["(\\w)\\1", "foo(?=bar)"]]()
db.scan("aa ab foobar")   # (0,2) (0,9) (1,9) — "aa", "oo", "foo"; "ab" is not reported
```

`(?mR)^` and `(?mR)$` (CRLF mode) and `\b`, `\B` and the word edges under
`(*UCP)` take the same road: `(?mR)^foo$` scans for `foo` and confirms each one. A pattern
with nothing beside such constructs — `(?mR)^$` — widens to one that
matches everywhere, and is refused like a pattern that matches the empty
string.

What a pattern tests last is asked first, so `(?mR)^[a-z ]+$`, `[a-z]+(?=:)`
and `a+(?!a)` cost one check per candidate end. Without such a last condition
every end the widened pattern reports is confirmed by a walk from its start:
`(?mR)^[a-z ]+` takes quadratic time on one long line (about 0.1 s for 8 KB,
where the linear `(?m)^[a-z ]+` takes about 50 µs), and `(a+)\1` cubic time on a
run of `a` (about 3 s for 4 KB).

### Limiting the work of a set

Every verb has a twin that raises `MatchLimitExceeded` instead of running on,
like [`Regex.try_search`](#limiting-the-work-on-untrusted-input):

```mojo
from emberregex import MatchLimitExceeded, RegexSet

var db = RegexSet[["(a+)\\1", "foo(?=bar)", "ERROR"]]()
try:
    for m in db.try_scan(text, max_steps=10_000_000):
        print(m.id, m.end)
except e:                       # e is MatchLimitExceeded: no answer
    reject(text)
```

`try_scan`, `try_scan_som`, `try_scan_spans`, `try_scan_combined`,
`try_is_match` and `try_matched_ids` take `(input, pos=0, endpos=Int.max, *,
max_steps)`. What they return is what the plain verb returns; a call that ran
out raises, and never returns a part of the answer.

- `max_steps` covers the whole call, all candidates of all patterns together.
  A step is one state of a pattern visited while confirming, as in
  `try_search`, or one byte read back from a reported end to the start of its
  matches. `0` or less raises.
- That is all that is not linear in the input when a set has patterns to
  confirm (backreferences, lookaround, atomic groups, `(?mR)^` and `(?mR)$`,
  `\b` under `(*UCP)`). `(a+)\1` over 64 KB of `a` raises after about 3 ms
  with 1,000,000 steps, and after 25 ms with 10,000,000. Ordinary text
  needs about 15 steps per byte in a set with `(\w)\1` and `(\w+) \1\b`, and
  `try_is_match` only those up to the first match.
- As there, the limit counts steps, not time: a step that scans a run or
  compares a backreference costs up to the length of the candidate, and in a
  pattern with an atomic group, or with a repeated part in a lookahead
  (`foo(?=.*x)`), up to the length of the input. Within
  1,000,000 steps that pattern takes about 35 ms over 80 KB of `foo` but 0.8 s
  over 320 KB, so bound the input's length too.
- A call can do up to about twice `max_steps` where a walk runs out of stack or
  steps, and hold up to about a hundred bytes per step. A confirm that gives
  up its first attempt for the slower walk behind it is charged 200,000 steps
  for that attempt.
- **Not counted:** the scan that finds the candidates, and everything in a set
  without a pattern to confirm. Such a set ignores the limit and never raises.
  Its `scan_som` and `scan_spans` read back from every end, which for `a+` over
  a run of `a` is quadratic.

## Performance

`Regex` parses the pattern and builds the NFA at compile time. The backtracking engine is specialized per NFA state via comptime parameters: each state becomes a distinct function instantiation whose body is an exhaustive `comptime match` over the state kind, so every branch belonging to the other kinds is eliminated and what is left is straight-line code for that one state with its fields baked in. There is no runtime dispatch on state kind, the leaf primitives (charset bitmap tests, anchor checks, case folding) are `@always_inline`, and the acyclic parts of the call graph inline aggressively.

Where the next byte leaves one way to go on, there is nothing to backtrack to: the arms of `(?:(cat)|(\d+));` and the passes of `(?:(\w+)=(\d+);)*` are picked by a byte test and run as straight-line code and as a loop. Recursion does not disappear entirely: a loop that the next byte does not decide — `(ab|a)+b`, `(a+)+` — recurses for real, which is why the engine carries both a work budget and a stack bound, and falls back to the Pike VM when either is hit. Simple greedy and lazy quantifiers (`a+`, `[a-z]*`, `.*?`) are compiled to iteration instead and never grow the stack. A pattern with a backreference is the exception: the Pike VM cannot execute one (a thread's own captures decide the match), so when its walk exhausts a budget of some milliseconds, or the stack bound, it continues on a second backtracker whose frames live on the heap, bounded by memory rather than by the thread's stack. That one writes down which places failed with which captures and explores none of them twice: `(["'])(?:\\.|(?!\1).)*\1` on an open quote and 1000 backslashes takes 10 ms, where the ways through it are beyond counting. ([`try_search`](#limiting-the-work-on-untrusted-input) bounds what is left.) An atomic group rules the Pike VM out too; the heap backtracker behind it remembers what failed as well.

The stack bound is measured in bytes, not in calls: the walk compares the stack pointer against a floor that is the higher of "4 MiB below where this walk started" and "512 KiB above the end of this thread's stack", the latter read from the platform (`pthread_get_stackaddr_np` on macOS, `pthread_getattr_np` on Linux) once per `Regex` and cached. So a pattern that would otherwise recurse per input byte concedes to the linear-time Pike VM rather than overflowing — including when it is called from a caller that has already consumed most of the stack, or on a thread whose stack was never 8 MiB. On a platform that cannot report its stack bounds only the relative rule applies, which bounds the walk's own growth but not the caller's.

At compile time, EmberRegex selects the fastest engine for the pattern:

| Condition | Engine |
| --- | --- |
| pattern is one repeated class (`\w+`, `[^,]{2,}`, `(\S+)`, `\b\d{4}\b`, `(?u)\p{L}`, `(?m)[ \t]+$`), a class and a literal inside it (`\w+ing`, `\b[a-z]+ed\b`), or a class between two bytes it lacks (`<[^>]*>`, `"([^"]*)"`, `<.*?>`, with escapes `"(?:[^"\\]\|\\.)*"`), or a character and then a class that lacks it (`#\w+`, `(?u)@(\w+)`, `(?u)\b\p{Lu}\p{Ll}+\b`), or the places between two classes (`(?<=[a-z])(?=[A-Z])`, `(?=[A-Z])`) | class runs: 64 bytes at a time become a bit mask, and the matches are read out of it (search verbs); `match()` of one repeated class looks for a byte that is no member |
| pattern is a literal string whose length is a power of two, up to twice the SIMD width | SIMD literal scan |
| `prefix + .* + suffix` under `(?s)`, `match()` | sandwich (startswith/endswith) |
| `\b(?:if\|else\|while\|...)\b`: whole words from a list of 8 or more, `(?i)` or not (search verbs) | byte masks at the rarest offsets, where a word begins, then one hash of the word |
| `there\|which\|about\|...`: a list of 9 to 8192 strings, `(?i)` or not (search verbs) | byte masks at the rarest offsets, or hashed grams, then one hash per place where a string may begin |
| alternation of literals | Teddy nibble shuffles |
| DFA fits a shuffle tier (16/32/64 states on NEON, 16 on x86) | Sheng |
| no captures; an alternation, an optional part (`x?`, `x{1,3}`), a repeated group, a loop with something behind it, or `\b` around at least 8 bytes; at most 128 DFA states; `match()` | eager comptime DFA |
| the same pattern, with or without captures, search-family verbs | leftmost-first DFA for the end + reverse DFA for the start |
| the same, more than 128 states | lazy DFA; its search verbs run a runtime-built leftmost-first DFA + reverse DFA (`lazy_lf.mojo`) |
| search-family verbs with captures | the DFA's span, then the slots filled on that span |
| everything else: backreferences, lookaround, captures in `match()`, and short simple shapes (`hello`, `[a-z]+`, `\d{3}-\d{4}`) | specialized backtracker |
| more than 2500 states for the backtracker's code and no table (`(?u)\b(\p{Lu}{12})\b(!)?`, a list of thousands of words with captures) | the runtime-built DFAs, with the captures filled on the span; `match()` where more than one way is open, lookaround and backreferences: heap-stack backtracker |
| backtracker budget or stack bound exhausted | Pike VM (patterns with a backreference or an atomic group: heap-stack backtracker, the Pike VM cannot run either) |

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full selection logic and the
multi-pattern (`RegexSet`) engine ladder.

Additional search accelerations applied regardless of engine:

- **SIMD literal prefix scan** — when the pattern starts with a fixed string (e.g. `<` in `<\w+>`), memmem on its two rarest bytes skips non-candidate positions. An alternation of literals at the start (`(?:GET|POST) /...`) gets a Teddy scan instead.
- **Required literals** — a literal every match must contain after an unbounded gap (`\w+\.txt`) is found with memmem first: no occurrence means no match, and a reverse DFA over the part before it recovers where the match starts (Rust regex's ReverseInner). A required byte, with the bytes that can follow it when those are at most four (`a`, then `b` or `c`, in `(\w*)a(b|c)`), or the set of required literals it sits in (`ASIA|AKIA|...` in the AWS-key pattern), fails a search fast.
- **Fingerprint** — for a pattern whose first positions are fixed classes (`\d{4}-\d\d-\d\dT`, `agg[act]taaa|ttta[agt]cct`), the most telling two to four positions are tested together, a vector at a time. Used where 100 to 250 bytes or more are left to search; where candidates come too often on some text, the search goes on without it.
- **Start masks** — for a pattern of parts that vary in length (`[a-z]+://\S+|\S+@\S+`, an IPv4 address), the pattern is walked backwards over 64-byte masks of its byte sets, which names the places where a match can begin at 0.3 to 0.4 ns a byte. Used where no rarer byte leads the search, or where a fingerprint finds too much.
- **Gap before a rare part** — for a pattern that begins with something common (`(?<!-)\w+\s+Holmes`, `(?m)^[ \t]*#.*coding`), the rarest part that every match runs through is looked for, and the start is taken from the bytes that cannot stand before it. Without such a part in the rest of the input nothing matches there, which also ends a `/\*.*?\*/` that is never closed.
- **From the end** — a pattern that can only match at `$` (`(\w+) *$`) is tried from the end of the input, or of each line under `(?m)`, once 64 bytes or more are left to search (1 KB for a pattern with a rare byte to look for).
- **Length and anchors first** — an input with fewer bytes than the shortest match, or for `match()` more than the longest, fails before anything runs; `^` means one attempt, `^...$` that a search is a `match()`.
- **First-byte bitmap** — 256-bit SIMD bitmap rejects positions where the first byte can't match, with what a lookahead asks for (`(?=[A-Z])`) taken into account; a pattern led by `\b` or `\<` and a word character only tries word starts, and one led by a repeated character (`(.)\1`, `(\w)\1{3,}`) only positions where so many bytes in a row are equal. Lookaheads such as those of `(?m)^(?=.*[A-Z])(?=.*\d).{8,}$` take the search over all lines without a capital or a digit in one scan.
- **Position-skip optimization** — when the DFA dies at position P after starting at S, skips directly to P rather than trying every position in between. The backtracker does the same for a pattern led by a greedy class loop: a failed attempt rules out every later start in the same run.
- **DFA acceleration** — states that loop on a byte class, and bounded counting runs like `[^"]{0,30}`, are skipped with a SIMD scan instead of stepped byte by byte. Each walk drops a kind of skip that stops paying.
- **BOL/MULTILINE position skip** — patterns anchored at `^` with MULTILINE only try positions after each `\n`, reducing O(n) to O(lines).

## Development & Benchmarks

```bash
# Run tests
pixi run test

# Run benchmarks: single patterns, sets, both
pixi run bench
pixi run bench_set
pixi run bench_all

# Line coverage of the tests
pixi run coverage

# Run Python re vs EmberRegex comparison
pixi run compare
pixi run -e pdf compare_pdf  # generate PDF report (requires reportlab)

# Run Rust regex vs EmberRegex comparison: the bench suite plus a subset
# of rebar (needs cargo on PATH; clones rebar on first run)
pixi run compare_rust

# Run PCRE2 JIT vs EmberRegex comparison (compiles C benchmark via CMake)
pixi run -e pcre compare_pcre2
pixi run -e pcre-pdf compare_pcre2_pdf  # generate PDF report

# Format code
pixi run format
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for details on how the internals work.
