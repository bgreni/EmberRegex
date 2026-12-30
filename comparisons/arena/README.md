# The arena

EmberRegex and every serious competing regex engine over the same cases, on the
same core, every answer checked. Its purpose is to **find the cases where
EmberRegex loses**.

```bash
python3 comparisons/arena/gen_cases.py        # data/, and cases.jsonl again (needs cargo)
python3 comparisons/arena/arena.py build      # every runner; `build ember` for one
python3 comparisons/arena/arena.py run        # -> build/results/latest.json
python3 comparisons/arena/arena.py report     # the losses first
```

`arena.py run --quick --filter holdout/ --engines ember,rust,pcre2jit` is the
short form. `gen_cases.py` clones [rebar](https://github.com/BurntSushi/rebar)
at a pinned commit into `vendor/`. `vendor/`, `data/`, `build/` and
`results/` are never committed: the scripts make them again. `cases.jsonl` is
committed; the patterns of its `rebar-*` cases come from rebar (Unlicense or
MIT). EmberRegex, CTRE and .NET's source
generator compile the patterns in, so build again after changing a case.

| Path | What |
| --- | --- |
| `gen_cases.py` | the cases |
| `oracle/` | the answers: Rust's `regex` and `fancy-regex`, checked by PCRE2 |
| `ember/` | the EmberRegex runner (`build.py`, `run.py`, `arena_bench.mojo`) |
| `rust/`, `cpp/`, `vm/` | the runners of the other engines |
| `cases.jsonl` | the 355 cases, written by `gen_cases.py` |
| `arena.py` | build, run, report, compare |

## Cases

`cases.jsonl` has one JSON object per line:

| Key | Meaning |
| --- | --- |
| `name`, `group` | `group/slug` |
| `verb` | below |
| `pattern` | in the syntax EmberRegex and Rust share; a set case has `patterns`, a list |
| `unicode` | `true`: UTF-8 mode, and `\d \w \s \b` are Unicode as in Rust. `false`: bytes, all of them ASCII |
| `hay` | the haystack, a file in `data/` |
| `expect` | the answer |
| `patterns_for` | engine -> its own spelling of the pattern |
| `skip` | engine -> why it cannot run the case; never "too slow" |
| `note` | where the case comes from |

`patterns_for` and `skip` name an engine or its family: `rust` stands for the
`rust-*` engines too, `go` for `go-std`, `pcre2` for `pcre2jit`.

| Group | What |
| --- | --- |
| `rebar-curated`, `rebar-imported`, `rebar-wild`, `rebar-misc` | rebar's benchmarks with its patterns and haystacks. `rebar-misc` holds what was picked from `opt`, `reported`, `slow`, `unicode`, `grep`, `captures`, `folly`, `rsc` and `lh3lh3` |
| `bench` | rows of `bench/bench.mojo`, the same patterns and inputs |
| `holdout` | everyday patterns that EmberRegex was not tuned for, each with adverse twins: no match, near misses that defeat a prefilter, dense matches, one match at the very end; 5 B to 256 KB |
| `hard` | the same for backreferences, lookaround and atomic groups |
| `sets` | multi-pattern scans: `bench/bench_set.mojo` and new ones |

What differs from rebar:

- its `grep` models search line by line. Here the whole haystack is searched, with
  `(?m)` and classes that exclude `\n`, and two cases take one line as a short input;
- haystacks of 30 MB and more are cut to 3-4 MB (no cache holds them either way);
- `compile` benchmarks are left out, and rows that repeat another one's shape;
- `regex-redux` is a program: four of its steps are cases.

### Verbs

Each verb returns an integer, which is checked. Offsets are bytes, matching is
leftmost-first, and iteration is Rust's: an empty match right behind a match is
dropped.

| Verb | Result |
| --- | --- |
| `is_match` | 0 or 1 |
| `search` | `start * 1000003 + end` of the first match, or -1 |
| `fullmatch` | 1 if the whole haystack matches |
| `captures` | the sum of `(start + 1) * 31 + end` over the groups 1..n that took part in the first match, or -1 |
| `count` | number of matches |
| `spans` | sum of the match lengths |
| `count_captures` | groups that took part, group 0 included, over all matches |
| `replace` | length of the text with every match replaced by `<>`; the text is built |
| `split` | number of pieces, each produced as a slice |
| `set_ids` | number of patterns that match somewhere |
| `set_count` | number of `(pattern, end)` reports, as Hyperscan defines them |

### Answers

`gen_cases.py` asks two engines that are not EmberRegex, and refuses to write
the file when they differ: Rust's `regex` 1.13.2 (`fancy-regex` 0.22.0 where it
rejects the pattern) and PCRE2 10.46. For sets, `regex-automata`'s overlapping
search against one `pcre2_dfa_match` per start and pattern. Where the case is
rebar's, unchanged, the count rebar publishes has to agree too. Three rebar cases
rest on Rust and that count alone: PCRE2 does not compile the dictionary, and
runs into its match limit on `sherlock-holmes-coword-watson` and
`quadratic-regex-2x`.

Traps for a runner: `$` means the very end of the haystack (PCRE2's
`DOLLAR_ENDONLY`), `(?m)^` also matches behind a final `\n` (no case depends on
it), and `\p{Greek}` is the script without its extensions.

## Runners

`<runner> cases.jsonl --engine NAME [--filter S] [--min-ms 200] [--reps 7]` prints
one line per case:

```
engine \t case \t ns_per_call \t result \t note
```

- Compiling the pattern, caches and scratch memory come before the clock and are
  reused.
- One repeat lasts `min-ms / reps`; the smallest repeat counts.
- Pointer and length are laundered on every call, so nothing is hoisted, and the
  result is consumed.
- What an engine cannot do is `unsupported: ...` with an empty result.

`arena.py` runs all engines one after the other on one core and keeps the
smallest value of a cell over three rounds; `--more --rounds N` adds rounds to a
result. From the second round on, a rival
runs only the cases where it was within `--near` (3x) of the fastest. V8, Go and
.NET get a second core: they compile and collect garbage on threads of their own,
and on one core that ran against the clock (their `bench` rows were 9-19 % slower
in the geometric mean, single ones 2x). An answer that is
not the expected one, in any round, is printed first and never counts as a time.
A case EmberRegex has no time for is listed as a loss, not left out.

## The EmberRegex runner

Patterns are comptime parameters, so `ember/build.py` generates files of a dozen
cases each, builds them with plain `mojo build` (-O3 and the host CPU are its
defaults), and records for each binary the wall and CPU time of a cold compile
and the peak memory in `build/ember/TAG/manifest.json`. A file that fails is
halved until the case at fault is alone; that one is then `unsupported`, with the
compiler's error. A compile gets 180 CPU seconds and 6 GB.

Two versions of the library are two tags:

```bash
git worktree add /tmp/old SOME_COMMIT
python3 comparisons/arena/ember/build.py --tag old --pkg /tmp/old
python3 comparisons/arena/ember/build.py --tag new
python3 comparisons/arena/arena.py run --engines ember@old,ember@new --label ab
python3 comparisons/arena/arena.py compare ab:ember@new ab:ember@old
```

`--pkg` is what a user gives to `mojo -I`: a directory with `emberregex/` or with
an `emberregex.mojoc`.

### Which form of a verb

| Verb | Call | Why |
| --- | --- | --- |
| `is_match` | `re.is_match(s)` | |
| `search` | `re.search(s)` | there is no public first-match verb that leaves the groups out, so a pattern with groups fills them |
| `fullmatch` | `re.match(s).matched` | |
| `captures` | `re.search(s)`, `m.group_span(1..n)` | |
| `count` | `re.count(s)` | |
| `spans` | `for m in re.iter[captures=False](s)` | no list is built: against `re.spans(s)`, 116 for 460 ns on 44 bytes, 0.73 for 2.42 ms on 256 KB with groups, and 0.9x on 600 KB. The verb asks for no groups, so none are filled |
| `count_captures` | `for m in re.iter(s)`, `m.group_matched(1..n)` | `finditer` builds a list: 0.71 for 0.90 ms |
| `replace` | `re.replace["<>"](s)` | `re.replace(s, "<>")` is equal: 135 and 135 ns on 44 bytes, 0.99 and 1.04 ms on 256 KB, and the other way round in the second run |
| `split` | `for piece in re.split_iter(s)` | no list is built: against `re.split(s)`, 80 for 153 ns on 60 bytes, 0.21 for 0.41 ms on 256 KB |
| `set_ids` | `db.matched_ids(s)` | |
| `set_count` | `len(db.scan(s))` | the only form; it builds the list of reports |

`ember/probe_forms.mojo` holds that measurement, and the loop around a call, 0.3 ns.
`s` is a `Span[Byte]`, at a 64-byte
boundary as in the C++ runner. `-D ASSERT=none` changed nothing beyond noise over
14 rows, so the build uses no flags.

## Reading the report

`ratio` is EmberRegex's time over that of the best other engine: above 1 is a
loss, and within 5 % either way a tie. `report --exclude a,b` leaves engines out,
`--engine ember@new` reports on another build, and `--write NAME` makes
`results/NAME.md` and `results/NAME.json`.

Not every row of an engine means the same work:

- V8 and .NET search strings decoded beforehand. V8 knows from the string's
  representation that ASCII text holds no Chinese and answers
  `han-runs-ascii-miss-256k` in 15 ns without reading it.
- A wrong answer is often another rule and not a bug: JavaScript forgets the
  groups of the last round of a loop, .NET counts UTF-16 units, RE# is
  leftmost-longest, and engines that only read UTF-8 answer byte-mode cases over
  non-ASCII text differently. The time is dropped all the same.
- `search` on a pattern with groups fills them in EmberRegex; the other engines
  use their span-only call where they have one.
- RE# has no first-match call: its `search` finds all matches.
- Some entries are the best of several: `ctre` of clang and gcc, `dotnet` of the
  compiled, the generated and the non-backtracking engine, `re2` of two memory
  limits. EmberRegex gets one build and one form per verb.
- `vectorscan` has no leftmost-first matches. Its row is a scan with
  `SOM_LEFTMOST` whose picks happen to be right on this text; the note says so.
- `memmem` and `stringzilla` are not regex engines but lower bounds for one
  literal; `report --exclude memmem,stringzilla` leaves them out.
- One short text again and again is the best case for code that lives on branch
  prediction (EmberRegex, CTRE, the JITs) and says little about a table walk's
  luck. No row changes its text between calls.

Rows below about 20 ns depend on where the loop falls in memory and can move by
1.5x between two builds of the same code; check a change there in more than one
build. `--quick` on a busy machine is for smoke tests: two builds of the same
library came out up to 1.4x apart, in both directions. A quiet machine is not enough
either: on a cloud VM the same binary ran up to 1.7x slower for minutes at a
time. The report prints how far the rounds of a cell lie apart and the time of a
fixed scalar loop before each engine's run. Take several rounds, and believe no
ratio below about 1.25 without them.

What was checked against the harness itself (2026-12-25): the machine code of
five short EmberRegex rows and two CTRE rows does the work on every call; stand-alone
programs (four patterns on Rust and EmberRegex, four on PCRE2, three on CTRE's
clang build, one or two on RE2, Vectorscan, V8 and RE#) gave the arena's times within the drift above, except
that V8 is faster here on `json-number-4k` (the arena times the better of two
idioms); 40 MB of 512-bit compares do not slow scalar code that follows; and
`target-cpu=native` moves the Rust engines by 2 % on `bench`.
