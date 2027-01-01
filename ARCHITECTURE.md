# EmberRegex Architecture

Four public entry points, one shared front end:

- **`Regex[pattern, flags]`** — a single pattern, matched with Python-style
  leftmost-first semantics (`flags` defaults to none; it is compiled as a
  leading inline group, `Regex._pat`).
- **`RegexSet[patterns]`** — a multi-pattern database in the shape of
  Intel Hyperscan: scan once, report every pattern that matches and where.
- **`RegexStream[pattern, flags]`** and **`SetStream[patterns]`** — the
  same two over text that arrives in pieces.

Everything — parsing, NFA construction, determinization, table generation,
engine selection — happens **at compile time**, inside `comptime` field
initializers. An invalid pattern is a compile error, not a runtime
exception, and the emitted binary contains the automaton as constant data.

---

## Shared front end

```
pattern string
     │
     ▼
  parser.mojo      recursive descent; grammar is
     │             alternation > concat > quantified > atom.
     │             Extracts inline flags ((?i)(?m)(?s)(?x)(?u)(?R)...),
     │             leading verbs ((*UTF8)(*UCP)...), named groups.
     ▼
   ast.mojo        flat pool of ASTNode + CharSet, indexed by integer
     │             rather than pointer (cache locality, and comptime-
     │             friendly — the interpreter handles Lists of PODs well).
     ▼
   nfa.mojo        Thompson's construction into NFAFragment values.
     │             Records the capability flags engine selection reads:
     │             can_use_dfa, has_lazy, start_anchor.
     ▼
 engine selection  (comptime if — see below)
```

Flag-dependent behaviour is **baked into the states**, never checked at
runtime: `(?m)` picks `BOL_MULTILINE` over `BOL`, `(?i)` turns a literal
into a two-member charset, `(?s)` turns `.` into a full-byte charset.
`\A` and `\z` lower to plain `BOL`/`EOL` and deliberately skip the
multiline promotion, which is the only difference between them and `^`/`$`.

An alternation whose arms all take one character, `a|[0-9]|_` or the inside of
`(?:,|;|\s)+`, is parsed as the class it is (`Parser._one_class`; arms beyond
ASCII and negated ones stay an alternation). No engine then walks arms where it
has a loop, or a scan, over a class.

`CharSet` stores sorted non-overlapping ranges plus a 256-bit SIMD bitmap
for O(1) byte membership. `MatchResult` stores a flat `slots` array — pairs
of `[start, end]` byte offsets for groups 1..N; the whole match is in its
`start` and `end` fields.

### UTF-8 mode (`utf8.mojo`, `unicode_tables.mojo`)

Every engine here is byte-oriented — that is what makes the DFA tables and
the SIMD kernels work at all. `(?u)` does not change that; it changes what
the *compiler emits*. A codepoint range becomes an alternation of byte-range
SEQUENCES, so `[α-ω]` is one automaton over bytes rather than a byte class
that would happily match a lone continuation byte:

```
[α-ω]  ->  CE B1-BF        (U+03B1 .. U+03BF)
        |  CF 80-89        (U+03C0 .. U+03C9)
```

Two things make this affordable for the large Unicode classes:

- **The minimal byte automaton** (`_utf8_trie_fragment` in `nfa.mojo`).
  One chain per sequence is the obvious construction and it does not
  scale: `\p{L}` is 836 sequences ≈ 3600 states behind an 836-way SPLIT
  chain, so every epsilon closure walks all 836 alternatives. The
  sequences arrive sorted, so a prefix trie is built by comparing each
  with its predecessor (at every depth two sequences' ranges are either
  equal or disjoint and ascending); trie nodes are then hash-consed
  children-first, merging equal suffixes — UTF-8 repeats itself in its
  tails, every final `80-BF` is one node — which yields the minimal DFA
  of that acyclic language; and each node emits one multi-range CHARSET
  per distinct target. `\p{L}` is 968 states, `\p{Ll}` 246 (from 1465
  with prefix factoring alone). A counted repeat multiplies the class.
- **Surrogates are excluded.** U+D800..U+DFFF are not Unicode scalar values
  and have no UTF-8 encoding, so `utf8_ranges` cuts the block out of any
  range that spans it (`\p{Any}`, `\p{C}`, `.` under DOTALL). Emitting them
  would build an automaton accepting `ED A0 80` — ill-formed UTF-8.

**Case folding.** `(?iu)` is CPython's `str`-pattern IGNORECASE: a literal
matches its whole case orbit (`s`/`S`/`ſ`, `k`/`K`/Kelvin sign, Cyrillic
and Greek pairs), and a class is closed under orbits before any negation.
The orbits are generated from CPython itself (`_sre.unicode_tolower` plus
`re._casefix`) by `tools/gen_case_tables.py` into `case_tables.mojo`, and
looked up at comptime through SIMD columns. Backreferences are the
exception, as in Python: they compare by simple lowercase
(`backref_icase_unicode`), so `ſ` does not repeat an `s`. Without `(?u)`
only ASCII letters fold.

Property tables are **generated** from the UCD (`tools/gen_unicode_tables.py`
→ `unicode_tables.mojo`, Unicode 17.0) and checked in, so a build needs no
Python. They cover every General_Category, Script, Script_Extensions and
Block value and the binary properties, under every alias (1405 names for
730 distinct tables), as two string literals: a sorted name index and the
varint-encoded range tables. `unicode_property` binary-searches the index
and decodes the one table a pattern names through raw pointers, so a
pattern that names no property pays nothing for them. Everything comes
from ONE source (the `regex` module): CPython's `unicodedata` is an
independent copy of the UCD at another version. The generator cross-checks
each major category against the union of its subcategories.

Big classes still cost real compile time (about 10 s for `\p{L}`), because
all the automaton construction is comptime work.

A lookbehind body has a width interval in bytes (`_ast_width`: `.` is 1-4
under `(?u)`), stored on its state as `lookbehind_len` / `lookbehind_max`.
When the two are equal the body runs once, that far back. Otherwise the
backtrackers and the Pike VM try every start in the interval, the longest
first, with the body pinned to end where the assertion stands.

---

## Single-pattern engines (`Regex`)

Selected fastest-first at compile time:

| Condition | Engine | File |
| --- | --- | --- |
| pattern is one repeated class, alone or between `\b` / `(?m)` line anchors, such a class and a literal of its bytes (`\w+ing`), or a class between two bytes (`<[^>]*>`, `<.*?>`, with escapes `"(?:[^"\\]\|\\.)*"`), search-family verbs; of the first kind also `match()` | class runs (`_use_runs`, `_whole_run`) | `class_runs.mojo` |
| `\b(?:...)\b` over a list of at least 8 strings (options, small sets and `(?i)` included), alone or in groups that hold the whole match, search-family verbs | word list (`_use_words`, `_LIST_PLAN.words`) | `literal_list.mojo` |
| a bare list of 9 to 8192 strings (options, small sets and `(?i)` included), alone or in groups that hold the whole match, search-family verbs | literal list (`_use_words`) | `literal_list.mojo` |
| pattern is a literal string, its length a power of two up to twice the SIMD width | SIMD literal scan | `simd_scan.mojo` |
| `prefix + .* + suffix` under `(?s)`, `match()` | sandwich (startswith/endswith) | `optimize.mojo` |
| alternation of literals | Teddy nibble shuffles | `teddy.mojo` |
| DFA fits a shuffle tier (16/32/64 states on NEON, 16 on x86) | Sheng | `sheng.mojo` |
| `_dfa_candidate` (below), ≤ `EDFA_STATE_CAP` states | eager comptime DFA (`match()`) | `static_dfa.mojo` |
| same, search-family verbs | leftmost-first DFA + reverse DFA | `static_lfdfa.mojo`, `static_rdfa.mojo` |
| `_dfa_candidate`, CLASSIC table over `EDFA_STATE_CAP` (or the attempt past `EDFA_WORK_BUDGET` member-class visits) | lazy DFA for `match()`; its search verbs on the lazy leftmost-first DFA + lazy reverse DFA | `lazy_lf.mojo` |
| captures, same shape, search-family verbs | DFA-bounded span + backtracker on the span (`_use_dfa_span`) | `engine.mojo` |
| captures, CLASSIC table over the cap, no anchors, search-family verbs | specialized backtracker, and the lazy leftmost-first DFA for the next start once attempts keep failing or give up (`_use_bt_far`) | `engine.mojo`, `lazy_lf.mojo` |
| shapes `_dfa_candidate` refuses; captures in `match()`; also a greedy pattern whose classic table fits but whose leftmost-first table overflowed | specialized backtracker | `backtrack.mojo` |
| more than `WALK_MAX_STATES` (2250) states for the specialized walk and no table (`_wide`) | search verbs: the lazy leftmost-first + reverse DFA, `^`, `$` and `\b` included, and `LazySlots` for the captures; `match()`, and what those cannot run (lookaround, backreferences): heap-stack backtracker with a failure memo | `lazy_lf.mojo`, `lazy_look.mojo`, `executor.mojo` |
| backtracker budget exhausted | Pike VM | `executor.mojo` |
| backreference pattern whose walk exhausts its budget (`sbt_backref_budget`) or the stack bound | heap-stack backtracker (`heapbt_match`) — the Pike VM has no BACKREF arm | `executor.mojo` |
| atomic group left in the NFA, budget or stack bound exhausted | heap-stack backtracker with a failure memo (`sbt_fallback` = `heap_memo`) | `executor.mojo` |

A DFA has to be possible (`can_use_dfa`: no lookaround, no CRLF or Unicode
`\b` anchor; and no backreference) and worth it. `_dfa_candidate` asks for a
shape on which the backtracker would do real work per candidate: an
alternation or an optional part (any SPLIT that is not a loop: `a|b`, `x?`,
`x{1,3}`), a loop with something behind it to give back into, a `\b` around
at least `WB_DFA_MIN_LEN` (8) bytes, or, without captures, a general loop.
Patterns that go on after `(?m)$` are refused. `hello`, `[a-z]+` and
`\d{3}-\d{4}` have none of these and stay on the backtracker.

**The verbs are thin.** `match`, `match_prefix`, `is_match` and `search`
each dispatch over the table above once; everything that walks from match
to match (`finditer`, `findall`, `findall_groups`, `spans`, `count`,
`split`, `replace` / `subn`) is a closure handed to `_each_match`, the one
copy of the lanes' iteration loops, always inlined with its closure. An
engine that gives up half-way leaves the rest of the input to the Pike VM.
`iter()` (`MatchIter`) is the same loop turned inside out, one step per
call; `replace` with a function runs on it, and `split_iter()` cuts its pieces
out between its matches. `iter[captures=False]()` is the same iterator with
matches without slots, so a lane that finds the span first (`fill`) stops there.
A window is the input cut at
`endpos` plus a start position, so no engine knows about it: the start
context comes from the byte before `pos`, `$` and `\b` from the cut end.
The loops end where fewer bytes are left than the shortest match takes, before
a lane sets anything up for a match that cannot be there.
The forms without a window are overloads of their own because two more
arguments cost the smallest searches their inlining. Replacement templates
are parsed in `template.mojo`.

**The eager DFA is the interesting one.** Subset construction runs in the
comptime interpreter over the comptime NFA; byte equivalence classes bound
the per-state work; the transition table and per-state flag bytes
materialize as constant data. The runtime engine is a pure table walk with
no lazy construction and no fallible path. Three structural passes run over
the result, in this order: **Hopcroft minimization** merges states no input
can tell apart (subset construction separates state *sets*, not languages,
so `cat|cot|cut|cit` keeps four tails where one suffices); match states are
then permuted to ids `[0, num_match_states)` so the per-byte match test is
an integer compare; and states that self-loop are **accelerated** — the
walker SIMD-scans to the next exit byte instead of stepping the table: byte
compares for one or two exit bytes, a nibble-table class scan for more (on
targets with a byte shuffle). Minimization comes first because the other two key off
final state ids, and because a self-loop is often only visible once the
duplicate states splitting it are merged.

The walker itself (`_edfa_walk_from`) steps a second, **premultiplied**
copy of the table (`edfa_pm_bytes`, tables up to 128 states): each entry
is its target's row as a byte offset in `UInt16` (`id << 9`,
`EDFA_PM_DEAD` for a dead transition), so a step is one register-offset
load from `row(byte) + state` — the byte half is computed ahead from the
input, and the state chain carries no shift-add. Two more skips ride the
same walk. A **ladder**
(`edfa_ladders`) is a chain of at least `LADDER_MIN` (16) plain states
that each move to the next on one byte class and leave it on the rest —
the counting states of `["'][^"']{0,30}[?!.]["']` after the opening
quote — and from rung *i* one SIMD class scan of the next `L - i` bytes
finds the exit byte, or proves the run outlasts the chain, in place of up
to `L - i` table steps. And acceleration is **adaptive**: a walk whose
skips average under `ACCEL_MIN_AVG` bytes after `ACCEL_PROBATION` visits
(prose, where the restart state of `[a-zA-Z]+x` exits on every letter)
leaves for the plain loop, and a caller that walks again starts there;
ladder scans keep their own tally. The two loops are one function body
unrolled twice by a `comptime for` over the phase, not a call from one
instantiation to the other (see Comptime realities: a compiler bug).

That table answers `match()` — Python's `fullmatch`, a language-membership
question — and nothing else. Its states are *sets*, so a walk over it ends
leftmost-longest, and Python's `search` is leftmost-**first**: `a|ab` on
"ab" is `a`, `<.*?>` stops at the first `>`. The search-family verbs run a
second table, regex-automata's construction: a state is a priority-ORDERED
list of NFA states (DFS of the epsilon closure, a SPLIT's `out1` before its
`out2`), a transition whose closure reaches MATCH drops every lower-priority
thread, and a `restart` bit re-adds the start closure as the lowest-priority
threads after every byte — the unanchored scan, folded in the way the set
lane folds its restart, and cleared by truncation so the walk terminates at
the leftmost-first end. The walker is the same table walk in different
start states; the same minimization, permutation, acceleration and Sheng
masks apply, and the restart-only state self-loops on everything outside
the first-byte set, so the acceleration scan is the candidate prefilter.
Where the match *starts* is then recovered by a **reverse DFA** — the
single-pattern form of the set lane's start-of-match automaton — walking
leftward from the end, never below the previous match end. Two walks per
match, both linear. `count()` leaves out the second one, and the captures,
where no match can be empty: it needs the ends only (`_LFWalk.starts`).

The reverse walk is a second pass over every match, and on a short match
it is most of the per-match cost, so the lane tries the first prefilter
candidate **anchored first** whenever a cheap anchored engine exists for
the shape: the classic table when its leftmost-longest end is provably
the leftmost-first end (one greedy loop at most — `[a-z]+x`, `.*x`), the
specialized backtracker for a lazy pattern whose loops are all simple
(`<.*?>`: a byte compare and one SIMD class scan). A success is the match
with its start known — no reverse walk; a failure proves nothing starts
at that candidate and the unanchored scan takes over from the next one.
The wasted walk is bounded by the scan's own walk over the same bytes (the
scan keeps the failed attempt's threads alive, at top priority, until
they die), so the lane stays linear; `a.*?b` over a 64 KB run with no `b`
is 3.7 µs here against 2.3 s on the backtracker alone. One attempt per
match, never one per candidate. Every materialized table holds its state
ids in the narrowest integer type that fits them (`edfa_id_dtype`:
`Int8`, `Int16` or `Int32` — the table is the walk's hot data) and
travels as a comptime string literal (`static_bytes.mojo`): a materialized
`Array` global costs O(n²) in the MLIR→LLVM translation (one folded
`insertvalue` per cell, ~6 s per 128-state table), while a `!kgen.string`
lowers to one static `c"..."` global that the walkers read through a
bitcast pointer — the same load, no per-call copy. `EDFA_TABLE_MIN_BYTES`
(1 KB) still pads the element count.

With a candidate scanner, the leftmost-first walk also **stops** when it
falls back to a bare restart state with nothing matched
(`Regex._lf_restart_stops`) and resumes from the scanner's next
candidate — Rust regex's prefilter at the start state. The scanner is a
literal filter, or a first-byte class rare enough in text
(`LF_STOP_MAX_WEIGHT` by the rank table: quotes and whitespace, not
letters) that stopping beats walking on; a letter-led class re-entered
the walk at every word and measured 3.4x slower.

A pattern with no start-anchored scanner may still carry a **required
inner literal** — a byte run every match must contain, sitting after an
unbounded loop where no prefix scanner can see it (`\w+\.txt` must
contain ".txt", `[a-z]+://[^ ]+` must contain "://"). `extract_inner_literal`
(optimize.mojo) walks the NFA's mandatory spine at comptime — literal
states extend a run, zero-width states keep it open, loops make the
preceding gap unbounded, alternations contribute min/max over both arms —
and keeps the rarest run of ≥ 2 bytes that is not at fixed offset 0 (the
prefix scanners' territory). When the leftmost-first lane has no filter
prefix and no Teddy prefix (`Regex._use_rev_literal`, Rust regex's
ReverseSuffix/ReverseInner), `_lf_next_match` memmems the literal
(`simd_find_literal_rare`, the same two-rarest-probe Muła kernel the
filter-prefix scanner delegates to) before anything else: no occurrence
at or after `pos + min_offset` is proof of no match — one SIMD pass
answers the call (the `reverse_suffix_search_64KB` /
`reverse_inner_search_64KB` rows measure ~40x on miss-heavy 64 KB) — and
when the pre-literal gap is comptime-bounded (`[ab]{0,3}foo`: at most 3 bytes)
the candidate pipeline starts at `lit_pos - max_offset`.

With an unbounded gap (or a bounded one, when safe) the lane walks
**leftward** from each occurrence over a reverse DFA of the pattern's part
before the literal (`prefix_nfa` → `Regex._prdfa`, Rust regex's
ReverseInner), and confirms the start it finds with an anchored probe on
the classic table. Two guards keep that linear. `rev_inner_safe` (Rust's
`has_no_earlier_match`) admits a pattern only when an earlier match
cannot use a later occurrence as its literal: some literal byte is one
no prefix state consumes (`[a-z]+://`), or a separator class disjoint
from the literal and the rest of the prefix sits right before the
literal (`\w+\s+Holmes`) or starts the match (`\s[a-zA-Z]{0,12}ing\s`).
And a later occurrence's reverse walk stops at the previous occurrence,
its probe must start past the last failed probe's end (Rust's
`min_pre_start`), and an inconclusive walk hands the call to the plain
scan. A confirmed start is the match start: when the classic table's end
is provably the leftmost-first end it is returned as is, otherwise one
forward leftmost-first walk from the start finds the end — no reverse
walk. The pivot prefilter may coexist; the literal test simply runs first.

A search also fails fast on a **required byte** — a byte every match
contains — unless another scan already fails fast on it (the pure-literal
scan, Teddy, the Teddy prefix, the pivot; a filter prefix only covers its
own bytes, so `(a|aa)+b` still checks for `b`). Of several it is the one
that is rarest in text (behind a filter prefix a byte that always has the same
one behind it, or in front of it, counts as the two: `<(\w+)[^>]*/>` asks for
`/>`, not for the `>` that every tag has, and `<(\w+)>.*?</\1>` for `</`; in a
text of up to `NEAR_ASK_FIRST` bytes for the `/` alone), and what a positive lookahead asks for counts
(`(?=.*x)a` needs an `x`). Every CHAR state of that
byte sits inside a forced chain of CHAR states, and the set of those
chains is required too (`extract_required_literals`): for the AWS-key
pattern that is `ASIA|AKIA|AROA|AIDA` rather than the `A` in every other
line, checked with one Teddy scan. The upgrade is skipped for a single
chain, and where the reverse-literal memmem runs anyway: a set scan over
a miss would only repeat it. A byte that has the same one behind it wherever a
match has it is looked for with that one, or with the whole literal it is part
of (`_required_literal`).

**The order of questions** (`Regex._ask`). Every search verb asks one question
before it sets anything up, and asks it once: where is the thing that every
match contains? What it looks for is chosen at compile time (`_Ask`,
`_lane_ask`): a literal prefix, unless the required byte is much rarer
(`ASK_RARER`: most texts have the letters of `return`, not its `;`), else the
inner literal, else the first class run that ends in the pivot byte, else the
required byte with what must follow it. A
lane that is itself one scan for a literal has no question, and neither has a
`^` in front of a match of bounded length or without a loop over most bytes,
whose one attempt reads less than the question would, or `^...$`, which is a
`match()`. Any other `^` looks at its first byte and then at the next
`NEAR_REQUIRED` bytes only: `^.*foo` may be decided by the first line of a long
text. So:

1. Not there: no match, for the price of one memchr. A literal is asked for by
   its rarest byte alone first (`simd_find_literal_lone`), and only where that
   byte turns up without the literal does the two-byte scan take over. A text
   shorter than a vector has its answer from one load (`_rare_scan_short`,
   `_short_absent_from`), before anything is set up for a scan.
2. A prefix is there: the search begins at it, and what else a match contains is
   looked for from there on, if an attempt could walk far without it (a match of
   unbounded length) or it is much rarer (`_ask_behind`).
3. There, and close (`_near_ahead`: `NEAR_REQUIRED` bytes, `NEAR_LITERAL` for an
   inner literal, from which the lane starts better): `search` and `is_match`
   make the first attempts in place (`_first_match`, below). A `(?m)^` pattern
   whose lane has only its table to go from line to line does so however far the
   thing is.
4. There, further away or after a few attempts that failed: the lane, which is
   told where the thing is (`_hint`) and does not look for it again. The question
   comes back only once the search has passed that place (`_passed_absent`, and
   `_ask_again` where a start plan is about to be asked).

Three exceptions. In a text whose first byte can start a match, where less than a
quarter of a text's bytes can (`_near_eager`), the attempt is made first if the
text has at most `WINDOW_BYTES` (63) bytes: the answer is most often right there.
Where more bytes can (`(\w+)@`), but an attempt is one walk without a budget, one
look for what every match contains goes in front of it (`_short_asks`), and says too
whether the run that the text begins with ends as it has to. A
`^` pattern has no second attempt: a miss is the answer, and one that needs no
budget and has nothing to ask for is one walk and nothing around it, in every verb
(`_bol_walk`); `is_match` gives that walk only the bytes that decide
(`_exists_plan`).
And in front of a start plan only the next `NEAR_REQUIRED` bytes of a text of
`ASK_WHOLE` (8192) bytes or more are looked at, because the plan's own scan is as
long as this one. If those bytes have what the plan's scan stops at and not what
is asked for, the question goes on to the end after all (`_ask_long`): in prose
the `]` of a log line is rarer than the `P` of its `HTTP/`.

**The first match** (`_first_match`, `_by_window`). `search` and `is_match` have
one match to find, and in most texts it is near: what a lane sets up for a long
text would be most of the call. So they make the attempt at the start in their own
code, if the byte there can begin a match, and take the other places from a 64-bit
mask of the next 63 bytes (`_window_next`; the windows are those of tokens.mojo):
the bytes a match can begin with, or two bytes of the literal it begins with, less
those behind a word byte, away from a line start, behind the last place of what
every match contains, in the rest of a run in which an attempt has failed, and in
a run that does not end in one of the bytes it has to end in (`lead_run`: `\w+:`
begins in no word but the one in front of the colon). A window's other places come
back as bits (`more`), so it is read once however many of them fail. The two filters
that cost most are left out where one place is left: it is tried as fast as it is
ruled out. It goes on up to `WINDOW_FAR` (126) bytes, less `WINDOW_FAIL` (32) for
every attempt that failed, or 8 (`WINDOW_FAIL_NEXT`) in a window that has been read;
then the lane goes on from there, and at once behind the attempt at the start of a
longer text where most bytes can begin a match and nothing says which
(`_window_blind`: `cat|cow|dog|...`). Where the first window has not one byte that a
match can begin with, the lane's own scan finds the next (`_bt_first_byte`), and the
literal that every match begins with is looked for with its own scan in a text of more
than one window, or as long as no attempt has failed (but not one byte, which a window
shows in all its places). In such a longer text the required byte is asked for first, and a match
begins at most so many bytes in front of it (`most_bytes`, `_lane_must_back`), which
is where the search then starts. The attempt is the one call of the walk in the verb,
so that it is inlined, and it is instantiated apart (`_sbt_walk`'s `alone`): where it
needs no budget (`SbtInfo.free_search`) it has no memo rows either, and its captures
stay in registers until it has succeeded; the attempt at the start is made then even
where what every match contains is not close, but no more than `NEAR_REQUIRED` bytes
off. Everywhere else it has `LF_SBT_ATTEMPT_BUDGET` steps, and the lane goes on
without attempts when they are spent.

The windows are for the first match, not for places that fail. One attempt that
failed is enough where the lane goes from literal to literal (`_use_rev_inner`) or
the backtracker lane has a start plan: both rule out in one scan what the windows
try place by place (a row of near misses for `(\d{3})-(\d)-(\d{5})-(\d{3})-(\d)`:
35 ns, and 90 with the windows), unless the window leaves one or two places more
(`[ (]https?://` in `see (http://...`), for the lane's set-up takes longer. Under
`(?m)^` the attempts go from line to line, without windows behind the first one and
without that limit, for the lane would do the same or step its table over whole
lines; where a start plan is next the limit stays in texts of more than
`NEAR_REQUIRED // 2` bytes, and a literal inside the match makes it `NEAR_REQUIRED`. None looks at the lines behind it. A short text that does not
begin with a match is asked for the required byte with one load before a window is
made of it. An attempt that went over a run which fills the
window is not made again in the rest of it: `_window_next` goes behind the run and
hands over. Where attempts may walk the same bytes again, none is made behind the
place where what every match contains was seen last. And where the byte in front
can begin no match, but the one behind it can, there is no window at all (except in
front of such a lane): that is where a search
that goes on behind a match mostly is.

The class runs ask too, but not in `iter()`, and only in texts of 64 to 2048
bytes unless they end in a literal (`\w+ing`): in longer ones their kernel reads
a text without a match as fast as the question does.

Two loops over one byte in a row, one of which takes every byte that the
other can, are built as one (`_merge_loops`, nfa.mojo): `.*.*=`, `\s*\s+`,
`.*(?:.*=.*)`. A backtracker otherwise tries every way to divide a run
between them, and the match is the same: the pair's exits, each at the first
time it is tried, come in the order of the loop that stays.

**Atomic groups** (`(?>X)`; `X*+` is `(?>X*)`) are two state kinds around
the body on the main graph: ATOMIC enters it, CUT ends it. A backtracker
runs the body as a walk of its own up to the CUT, keeps the captures and the
end, and goes on behind it; the body's other ways through went with its
frames. Any analysis that just follows `out1` sees the plain group, which
admits more. Three things keep such patterns fast: a body of one fixed width
is built bare; `_lower_atomics` drops a group when the next byte alone
decides every SPLIT in it (looking through the CUT into the continuation),
so `\d++[a-z]` is the NFA of `\d+[a-z]` and stays on the DFA lanes; and an
attempt that runs out of SBT_BUDGET continues on `heapbt_match` with one bit
per (SPLIT, position) that failed, kept for the rest of the search. The Pike
VM is out: a thread would have to resume at a later position than the one
it entered at.

Where a state's width is only known at run time — a backreference, an atomic
group — and a loop has to know whether its iteration was empty, the state is
followed by a **join**: a SPLIT with a "consumed" and an "empty" edge that
the walker resolves itself (`NFAState.join_state`).

A **conditional** (`(?(N)yes|no)`) has no state kind: `build_nfa` compiles
it away. The condition asks one bit, "group N has been captured", so
`_lower_conditionals` builds the product of the states with those bits and
replaces each conditional by the branch it takes. A state carries only the
bits a later condition asks for, so everything behind the last condition
exists once, and no engine ever sees the construct.

Behind a verb's first match a capture-free pattern whose loops are all over
one class asks the backtracker first (`Regex._lf_sbt_first`,
`_lf_try_sbt`): straight-line code decides a token such as an ISO date in
one or two cycles per byte, a table step takes five, and a success needs no
reverse walk. The attempts run on credit: a match earns some, a failure
costs its steps, and once it is used up the table lanes have the rest of
the text. A pattern that begins with a loop (`[a-z]+ing`) is left out,
because a failing attempt there gives the run back a byte at a time.

The verbs that list matches do the same in their own loop, one attempt at the
first byte that can start a match among the `LF_TOKEN_NEAR` (4) behind the last
one (`Regex._near_token`), because the call of the lane costs as much as a
short token. `_NearGate` leaves it out for longer the more steps a failed
attempt took. A pattern that one byte can match (a number) has only this
attempt and no `_lf_sbt_first`: two places for the walk take it out of line in
both.

Capture groups do not keep a pattern off these tables — SAVE states are
epsilon to every determinizer — only backreferences and lookaround do. A
capture pattern of the admitted shape runs its search-family verbs on the
**DFA-bounded capture lane** (`Regex._use_dfa_span`, regex-automata's
"Core" strategy): the same forward scan and reverse walk give the span,
and the specialized backtracker then runs anchored at the start and pinned
to end at the end (`anchored_end` + `end_at`, over the whole input so `$`
and `\b` see the real neighbours) to fill the slots. Its first success on
that span is Python's capture assignment: the span is the leftmost-first
match, every path before it in NFA priority order fails to reach MATCH at
all, and the backtracker explores in that order — so the pinned walk costs
what an unpinned walk from the start costs and never reaches the
lower-priority assignments with the same span. The lane's miss path is the
DFA scan alone (the backtracker-per-candidate lane re-ran `(\w+)@(\w+)\.com`
from every word byte). On this lane the anchored-first attempt on the
backtracker is made for every shape, not only lazy ones: a success carries
the slots, so a true first candidate costs one backtracker pass — the old
lane's cost — and only a false one pays the scan, the reverse walk and the
confirm (without the attempt the short-input findall rows measured
1.2-1.7x). The lane's candidate comes from the literal/pivot prefilters or,
failing those, a SIMD first-byte class scan. `split` and a `replace`
without backreferences skip the fill. When the backtracker gives
up on a span (budget or depth) the Pike VM runs on exactly that span with
the same end pin, never on the whole input — and the walk latches: every
later span of the same call goes straight to that VM, built once per
walk, so a pattern whose confirm always gives up (`(a*)*b`) pays one
budget per call, not one per match. `match()` with captures stays on the
backtracker.

**Free walks** (`walk_is_free`, choices.mojo; `SbtInfo.free`): a walk without
recursion whose steps the pattern alone bounds (`FREE_STEPS`), or that goes over
the input once, a loop that hands its bytes back to an exit of a few steps
included (`<(.+)>`, `(\d+)\.(\d+)`), needs no budget. Pinned to an end (`match()`, the span
confirm) it has no test of one in it, and nobody behind it for when that is
spent (`Regex._one_walk`). In a search only its loops ask, because an attempt that
goes over a long run is one of many, or has a table behind it that takes less time,
and a search, a list verb or an iterator on the backtracker lane whose attempts are
free has no Pike VM in its binary (`_never_raises`). The steps are counted all the same: the lanes charge a
failed attempt for them. A straight
chain of states that take a byte each (`\d\d:\d\d`, captures between them or not)
asks once, at its head, whether the input is long enough, and is charged in two
sums (`sbt_chains`). A slot that every match writes exactly once
(`SbtInfo.fresh`) is written straight away: who comes later overwrites it, and
`_sbt_try_match` clears what a failed attempt has left. A loop whose exit may
fail keeps the slots that its passes write (`SbtChoices.kept`), not all. An
alternation or an optional part whose arms begin with the same byte, each with one
way to the state where they meet (`(?:(\d+)h)?(?:(\d+)m)?`: `CH_TRIES`), is a loop
over its arms in such a walk, and what is behind them stands in the code once: with
a copy of it behind every arm three of these in a row were eight copies, or three
calls.

**One walk** (`Regex._one_walk`): where the next byte leaves one way on at
every decision of a walk to a known end (`SbtChoices.single`) and every
general loop is walked as a loop (`CH_LOOP`), the walk is linear whatever the
input. `match()` of a pattern with captures or without a table (`\s+`), and the
span confirm, are then that walk alone: no budget, no stack guard, no memo, no
Pike VM in the binary. That holds for most capture patterns (`(\d+)-(\d+)`,
`(?:([a-z]+)=(\d+);)*`, `(?:(x)|(y)|z)+`); not for `(a|ab)(c|bcd)` or
`(a*)(a*)`. Two things are known only where the end is given: that the loop of
`(?:(a)|b)+\b` or of `(?:(a)|(b))+?` stops where no arm can go on
(`CH_PIN_LOOP`; without a pin its exit may be taken, or fail, behind any pass),
and that the `\d+` in `(?:(\d+)|([a-z]+)|;)+` never gives a digit back, although
the loop around it takes digits: only the same `\d+` would take them, and end
where it did (`CH_OWN_PINNED`; `CH_OWN_SEARCH` where no match can end inside the
run either).

An alternation of four or more single bytes, each in a group of its own or in
none, reads its arm from a table by the byte (`_sbt_byte_arms`): no branch
depends on the text, 1.1 to 2 ns per byte where a chain of tests mispredicts at
9 to 12. (A one-pass DFA, `onepass.mojo`, once served these loops with a table
for every byte. The walk is as fast or faster on all of them.)

**Word boundaries ride all three tables.** `\b` needs the byte on both
sides, and a closure only knows the one behind it, so — regex-automata's
approach — a DFA state carries the look-behind: the word class of the
byte that led to it, recorded only while a word anchor is pending in the
set (so `\b`-free tables are byte-identical to before). The anchor stays
a pending member, like an EOL anchor; creating a state resolves it twice,
for a word and for a non-word next byte, and the two resolved sets feed
the word and the non-word byte classes of its transitions (the classes
are cut at the `[A-Za-z0-9_]` edges when an anchor exists). A resolved
continuation that reaches MATCH becomes a *conditional* match flag
(`EDFA_MATCH_IF_WORD` / `_NONWORD`) the walker checks against the next
byte before consuming it, exactly like `EDFA_EOL_AT_NEWLINE`; end of
input counts as non-word. The mid-line start context splits the same
way (`start_other` / `start_other_word`), and the reverse DFA mirrors it
with the roles swapped: the byte just consumed is the look-ahead, the
byte about to be consumed the look-behind, and the entry's liveness
becomes `RDFA_WB_LEFT_WORD` / `_NONWORD`. The split restart states of the
leftmost-first table no longer self-loop on prose (one takes word runs,
the other non-word runs), so they are accelerated as a **region**: a set
of flag-free states whose rows agree on every byte outside a sparse exit
set — the walker scans to the next exit byte and lands in whichever
member the last skipped byte selects. Engine selection is unchanged
otherwise; a word anchor whose continuation reaches a BOL kind (`\b^`)
stays off the lanes. Sets keep word-boundary patterns off their DFA lanes.

**Lazy DFA** (`lazy_lf.mojo`, `LazyLF`). When the classic table overflows,
the automata are built at runtime, and one struct is all of them. The search
verbs (`Regex._use_lazy_lf`) walk a leftmost-first automaton and a reverse one:
the same ordered state lists, truncation and restart bit as the comptime table,
interned in an open-addressing table that starts with 256 slots and grows with
the states, with transitions per byte class. For `match()` (`whole`) a state is
a sorted set, nothing starts later and nothing is dropped behind a MATCH.
`match_prefix()` walks the search's automaton from a start state without the
restart bit. An anchor that one byte on each side decides (`^`, `$`, `\b` and the word edges) is
a member of the states that the byte behind it leaves it open in, at its place
in the order; the transition decides it, the end of the input being a byte class
of its own, and a match that such an anchor ends is reported on the byte after
it. A
transition is stored as its target's row byte offset plus MATCH / START
tag bits, so the walker's fast loop is one register-offset load and one
unsigned compare per byte, four bytes at a time. On START (the bare
restart state) the walk jumps to the next candidate unless those jumps
average under `LLF_JUMP_MIN_AVG` bytes, when the tag is stripped. Where four
bytes in a row have not moved the walk (`foo(?:\s*.+){0,9}bar` inside a line),
it asks `Rests` for the next byte that leaves the state, a bitmap scan over the
classes that do; a scan costs `REST_COST` bytes of a credit that the skipped
bytes earn, and without credit the walk goes on alone for a while. (An automaton
with anchors in it does not ask: none was found that gains by it.) A cache that
stops paying raises, and the call re-runs on the Pike VM.

A capture pattern of that size stays on the backtracker, which fills the slots
in the pass that finds the match, and is ahead where attempts succeed or fail
soon. Where they do not, it asks the same automaton (`Regex._bt_far`): after
`FAR_FAILS_COLD` failed attempts, counted over all searches, since the first
states cost as much as they do, and after `FAR_FAILS` once it is warm, or as
soon as an attempt runs out of budget. The answer is the start of the next
match, or that there is none, and the backtracker goes on from there. A start
close by sends the search back to attempts; a walk that reads far more than it
skips is the last of its search, so that the whole stays linear. Nothing is
allocated before the first such question.

A walk that has its match may read on to the end of the text for a better one,
as behind every letter of `(?:a[^;]*;){1,200}x|\w`. `QuietNotes` is for that
lane what `Ahead` is for the tables: from 4 KB read in vain on, a list verb's
walks write down their state every 256 bytes (further out every 4096), and one
that comes to a noted place in the noted state ends there.

**Wide patterns** (`Regex._wide`, `lazy_look.mojo`). The specialized
backtracker is a function per NFA state, and LLVM takes milliseconds for each:
past `WALK_MAX_STATES` of them (`walk_size` counts what the walk would
instantiate, so a counted loop or a long literal is one) a pattern runs on
engines that are data. That costs a build nothing per state but the pattern's
NFA, which travels as a string literal (`nfa_pack`) and is unpacked by the first
`Regex`. The search verbs of a pattern without lookaround or backreferences take
the automata above. The slots of a
match come from `LazySlots`, which keeps, for each (NFA state, byte class), the
ways on in priority order, with the SAVEs on them. A wide alternation is then
one read. Where more than one way goes on it takes the first, and if that fails
on the span, the states of the reverse walk say which ones reach the end. The
Pike VM is behind all of it. `match()` takes the first way at every byte
(`LazySlots.whole`). Where that does not tell, and for every other wide
pattern, it runs on the heap-stack backtracker with a failure memo, linear in
states times bytes. The price is paid where the walk would have been fast:
`(*UTF8)(*UCP)(\w+)@(\w+)\.(\w+)`, just over the limit, builds in 40 CPU
seconds and not in 150, but its `search` and `finditer` take about 2.5 times as
long as the walk did, and its `match()` twice.

The **specialized backtracker** is comptime-specialized per NFA state: each
`_sbt_walk[pattern, state_idx]` instantiation (the NFA is re-derived
inside via the memoized `_build_static_nfa(pattern)`, so symbol names carry
the pattern string rather than a printed NFA) handles exactly one state kind
with all fields baked in. The body is an exhaustive `comptime match` over the kind, so
every branch belonging to the other kinds is eliminated — what survives is
straight-line code for that state, with no runtime dispatch on kind and no
field loads for branches that no longer exist. The leaf primitives
(`_sbt_bitmap_check`, `_sbt_check_anchor`, case folding) are `@always_inline`,
and the acyclic parts of the call graph are small and terminating, so chains
inline aggressively.

What it is *not* is one flat function — `_sbt_walk` carries no
`@always_inline`, and could not honour one: a cyclic SPLIT reaches its own
instantiation, which is unflattenable in principle. So the general-SPLIT
branch is genuine recursion, and the engine carries **two** independent caps:
`SBT_BUDGET` bounds total work, while `SBT_STACK_BUDGET` bounds the *stack* —
budget alone does not, since a group loop like `(ab)+` recurses once per
iteration. Exhausting either falls through to the
Pike VM — except for a pattern with a backreference, which the Pike VM cannot
execute (a thread's own captures decide the match, so threads cannot be merged
by state): such a pattern has a larger budget (`sbt_backref_budget`) and
continues on `heapbt_match` (executor.mojo),
the same leftmost-first walk over the materialized NFA with its frames on a
heap `List`, so it is bounded by memory rather than by the thread's stack. That
walk keeps a set of what failed, `_HbtFails`: a SPLIT, a position, and the slots
of every group that a BACKREF reads, because two walks that agree in these go on
alike. It starts to fill it after some SPLITs per byte, so that a long walk that
only ran out of stack pays nothing for it, and it lies in the search's `SbtMemo`,
so that the later attempts of the search know it too (100 open quotes with 32
backslashes each cost one set, not 100). At most `HBT_FAILS_MAX` members are
kept, 12 MB with one group; a full set forgets. No
walker needs a rule for an empty loop iteration (`(a*)*`): the NFA builder leaves
no loop that can go round without consuming (`_wrap_nullable_loop`). Both are gated at compile time on
the pattern actually carrying a BACKREF, so no other pattern's binary
elaborates them. The stack bound is measured in **bytes**, not calls: the walk reads
the stack pointer at the checked frames and concedes when it drops below a
floor taken at `_sbt_run` entry. A call count cannot do the job — the same
frame measures ~120 B in a release build and 600-1500 B under
`-D ASSERT=all`, plus a further 2.4x between pattern shapes.

The floor is the higher of two rules, and both are needed:

- **relative** — `sp - SBT_STACK_BUDGET` (4 MiB, half the 8 MiB main-thread
  default) bounds what *this walk* may add;
- **absolute** — `stack_low + SBT_STACK_RESERVE` (512 KiB) bounds where the
  thread's stack actually ends. `stack_low` comes from
  `pthread_get_stackaddr_np` / `pthread_get_stacksize_np` on macOS and
  `pthread_getattr_np` / `pthread_attr_getstack` on Linux. The relative rule
  says nothing about what the *caller* already spent, and a macOS secondary
  thread (512 KiB by default) never has 4 MiB to give.

`Regex.__init__` asks for the thread's range once and caches it; the floor
re-asks only when the current stack pointer falls outside the cached range
(i.e. the `Regex` moved threads). Asking per `_sbt_run` instead measured
1.388x on `static_nested_quantifier`.

**Residual assumptions.** The reserve has to cover whatever nests between two
checks, and the check sits in the general-SPLIT branch: one cycle of the call
graph, measured at ~4.5 KiB, against a 512 KiB reserve. A pattern that nests
*hundreds* of lookarounds between two cyclic splits would push past that —
lookaround frames are real and are not check sites. Platforms other than
macOS and Linux cannot be asked for their stack bounds and keep the relative
rule alone.

Two cyclic shapes avoid the recursion altogether: a greedy or lazy SPLIT
whose body is a single ANY/CHAR/CHARSET looping straight back becomes a
`while` loop (`is_simple_loop` / `is_simple_lazy`), so `a+`, `[a-z]*` and
`.*?` iterate: a few bytes one at a time (`SBT_LOOP_NEAR` 16, `SBT_LAZY_NEAR`
4), then a vector scan that is out of line, so that a short run pays neither its
constants nor the registers spilled for them. The scan that hands a run back
asks for the exit's first two bytes at once where few can be the second
(`_sbt_second`): `(?m)^(?!.*(?:number|picture)).+$` stops at `nu` and `pi`, not
at every `n`. `sbt_depth_plan` computes whether anything is left that can
still recurse without bound — a cycle in the *specialized call graph*, which
models the simple-loop rewrites, so it is exact rather than an
over-approximation of the NFA — and drops the whole guard (floor included)
when there is none; measured 1.25-1.6x on recursion-heavy patterns when the
check was applied unconditionally. The same pass verifies that the
general-SPLIT states form a feedback vertex set of that graph, which is what
licenses keeping the check in that one branch instead of on entry to every
state.

A **counted repetition** over a single byte class gets the same treatment,
one level up. `nfa.mojo` expands `x{n,m}` into `n` required copies plus
either a star loop or `m-n` optional copies NESTED in `?` SPLITs
(`x{2,4}` → `xx(x(x)?)?`, every skip leaving through one shared exit, as
Rust's compiler does) — right for the DFA lanes (one byte class
determinizes to `m+1` states, linear),
ruinous for the backtracker, which would pay a function instantiation and a
stack frame per copy.
`_sbt_counted_shape` reads that chain back at compile time and the walker
runs it as one bounded loop — consume up to `hi`, hand back down to `lo`
with the same auto-possessification the simple loop uses, or extend up
from `lo` when lazy. It is exact rather than merely equivalent because a
single-class body with no capture inside makes every k-byte path through
the chain the same path, which collapses the recursion's binary-order
enumeration of the optional copies into a plain count order. Two whole
populations are excluded: chains with `hi == lo` (already a run of tail
calls, so there is no frame to save) and any NFA with a general cyclic
SPLIT (its exit call is not in tail position, so collapsing free frames
into real ones there deepens a walk that already recurses per byte —
`(?:a|a{2,3})+b` on 2000 `a`s went from completing to overflowing).

Search gets its own prefilters: literal prefixes drive a two-rarest-probe
memmem (it switches to testing both probe bytes per chunk when the rarer
one turns out common in the input, memchr's packed pair), an alternation
of literals at the start drives a Teddy scan, required-byte and
first-byte bitmaps drive nibble-table skips (`class_masks`: the tables of
the set, or of the bytes outside of it for the end of a `\w+`, or a bitmap
of three shuffles where neither fits), and the `[class]+ P …` shape gets a pivot-anchored search that hops between occurrences of a
rare byte (from the third one on that has no byte of the class in front, it
looks for the two together for PIVOT_SPAN bytes, `_find_pivot`: the full stops
of prose, for `\d+\.\d+`).

In front of these, a pattern without a literal prefix may have a start plan
(`_use_plan`): the byte sets of its first offsets, up to four tested together
(`fingerprint.mojo`), or the rarest part that every match runs through, from
which the start is bounded by the bytes that cannot stand between
(`gap.mojo`), whichever is estimated rarer than the scans above. Where the
bytes right in front of that part are of another kind than those before them
(`\w+\s+Holmes`) the bound is taken in two stretches, blanks and then word
bytes; where there is one loop, of one byte set, among counted parts
(`[A-Za-z]{10}\s+[\s\S]{0,100}Result`), from where the loop's run ends and
begins. The part may be an alternation (`.{0,2}(?:Tom|Finn)`), and may stand
where a match begins in one of the pattern's own branches. In what is left
between the bound and the part the starts are looked for with the first
offsets' byte sets, when those say more than the first byte does (`_gap_fp`).
Byte sets that are common in themselves are a plan, too, where the check of the
offsets behind them leaves few starts (`fingerprint_cost`:
`(?:[A-Z][a-z]+\s*){10,100}`). A scan whose candidates keep failing goes on from
the next occurrence of a byte that they lack (`_fp_far`, `_learned_scan`).
Where the pattern begins with branches whose sets taken together say little
(`\bint\b|\bfloat\b|\bstr\b|\bbool\b`), up to three offsets are tested branch by
branch, in at most eight groups, a bit each, as Teddy tests its literals
(`_fill_buckets`); where one set for all is rarer than `FP_APART`, that test is
the cheaper one.
A `Fingerprint` is data without pointers: one pair of nibble tables holds the
sets of all offsets as products (eight bits, of which an offset asks for its
own), and one bit per offset says whether a range compare or up to three equal
compares know the set. The check, the scan of less than a vector (`_fp_short`)
and `_fp_far` read it at run time and exist once in a program; the block loop
(`_fp_run`) is compiled per plan, because a shared one that asks the data for
the kind of each compare took 1.2 to 2 times as long on text without a match.

Where the offsets say little, because the parts have no fixed place
(`[a-z]+://`, `\d{1,3}(?:\.\d{1,3}){3}` in a log full of numbers), the plan may
be start masks (`bit_starts.mojo`): each byte set of the pattern as a mask of 64
bytes, and the NFA walked backwards over them, one AND, OR or addition per state,
a loop over one set being the addition whose carry walks the run. What comes out
names the places a match can begin at, 48 bytes at a time. Up to seven sets and
64 operations; what is beyond them, and what a mask cannot say, is taken to
match. They stand alone where a quarter of the bytes or more can begin a match
and no pivot helps, and behind a fingerprint they take over where its candidates
lie close together (closer than two bytes for each step that a failed attempt
took, or than `BIT_NEAR` behind a match) or where it gives up, for `BIT_REST`
bytes without a candidate at most: a text without one is read ten times as fast
by the fingerprint. Not for branches of fixed parts (`[cgt]ggg|ttt[acg]`), which
the fingerprint asks apart.
The patterns that no table can run (lookaround, backreferences, `\b`
under `(*UCP)`) get these plans, too, from fewer bytes on
(`PLAN_MIN_REST_BT`). A plan takes
nothing from the lane behind it. With fewer than `PLAN_MIN_REST` (256) bytes to
go it is not asked, or, where the lane is a scan for the bytes a match begins with
and an attempt at each of them, with so few that `PLAN_STOPS` of those are
expected (64 at the least, `_plan_stops_often`): `(?i)\b(?:error|fatal)\b` stops at every
other word of a line. With more an attempt is made first at the first
candidate within `PLAN_NEAR` bytes, or on the backtracker lane at that lane's
own first candidate (`GapAt.near_now`; a list verb leaves that out as long as
it finds nothing), and in a long text only when the required byte is among the
next `NEAR_REQUIRED` ones: an attempt may walk a long run, or spend its budget
on one, before it misses that byte. Where the lane hops between occurrences of a rare pivot
byte, the plan waits for `PLAN_MIN_REST_PIVOT` bytes. After that it
pays from a credit (`GapAt.credit`): bytes skipped earn (a quarter of the
others where that lane skips them with a vector scan too, `PLAN_HOP_SHIFT`),
candidates and the attempts at them cost, and under `(?m)^` an anchor whose
line begins too late for it (`PLAN_LINE_COST`; what a byte of such lines earns
is measured, `_line_rate`), one that found a match too where the
table is as fast between matches that lie close, and below 0 the walk goes on
as if there were no plan. It is asked again
`GAP_WAIT` bytes further on, and twice as far each time after that
(`GapAt.pause`): what spent the credit may have been one table in a long text.
On the lazy automaton the starts a plan names go to the backtracker first
(`_llf_try`), where the pattern is little code for it and holds a counted
window over most bytes (`_tries_first`): such a window makes that automaton a
new state at nearly every byte, each as dear as a walk over hundreds. Below
`PLAN_ASKS_FIRST` (2048) bytes the plan does not go before the lane. At the same
point a plan with a second anchor (`GapPlans.other`) asks once whether the
input has that one: lines that all have the first part and lack a later one.
It asks behind the first place that its own, rarer, anchor names, so that a text
without that one is read for nothing else.
Where that one says where a match begins, too, the scan goes over to it when
attempts at the places of the first keep failing, and stays with the one whose
failures lie further apart (`GapAt.turn`, a trial after 1, 16, 32, ... of them):
every line of a log has the ` HTTP/` of `"([A-Z]+) (\S+) HTTP/[\d.]+" 50([234]) `,
few have `" 50`. A pattern whose lane scans for its one first byte (a quote, the
lead byte of `[А-Я]`) has a gap plan only if the anchor is `PLAN_BYTE_GAIN` times
as rare, and it stands behind the first failed attempts of that lane
(`_plan_late`), where matches that lie close together never come to.
In a text of less than `ASK_WHOLE` bytes that lane asks once whether the rarest
part is there at all (`_part_absent`), as it does without a plan.

A pattern whose every match leaves through one `$` is tried from there
(`end_anchor.mojo`): a reverse walk of at most `END_WINDOW` bytes from the
end of the input, or under `(?m)` one from each line end that has a byte in
front of it which a match can end with. Not with fewer than `END_MIN_REST`
bytes to go (`END_MIN_REST_SCAN` for a pattern whose lane skips to a rare
byte), nor for a pattern that a literal scan serves.

On the backtracker lane three more apply. A required literal
at a bounded offset narrows the candidates to a window before each
occurrence (`_use_bt_window`). A pattern led by `\b` and a word byte only
tries word starts (`_use_word_start`). And after a failed attempt, a
pattern led by a greedy single-class loop with no backreference skips
the rest of that class run (`_lead_loop_class`): a later start in the
run reaches the same run end and only a subset of the continuation
positions the failed attempt tried. Teddy itself fingerprints the rarest
byte offsets of its literals, not the first ones (in Cyrillic every other
byte is a D0/D1 lead), and when every literal has one of ≤ 3 rare bytes
at one offset it scans for those instead (`Sherlock|Street`: a memchr on
`S`). Where the byte sets of a few offsets, with those behind the literals,
are the cheaper test (`alt_fingerprint`: `Huck\w+|Saw\w+`), a fingerprint takes
over from Teddy after the first 512 bytes ahead; its candidate check asks up to
four branches apart.

`(?:^|/)x`, a group in front with `^` for one arm, has neither a prefix nor a
class at its start. Its searches are one attempt at the start of the text, where
the first byte allows the `^` arm (`_at_text_start`), and behind that the
searches of the pattern without that arm (`Regex._mid`: the verb `(*-^)`, which
is the library's own, has `_start_arm` drop it), in whatever lane it has. Not for a pattern whose
attempts may walk the text more than once, nor where the other pattern's `Regex`
is dear to make; and the arm stays where it hides nothing: under an end plan,
where the other pattern would start from a literal inside it
(`(?:^|[^a-z])if(?:[^a-z]|$)`), and where this one has a start plan and the other
only hops from one byte to the next (`(?:^|;)\s*(\w+)=`). In front of the attempt
at the start stands the question for the required byte (`_at_text_start`: -2,
nothing matches): with one load in a short text, by a scan in a longer one if the
attempt has no bound.

Where fewer bytes are left than any match takes that is not empty
(`shortest_nonempty`: 20 for `(?:A+){20}|`), the match is the empty one at once
(`_only_empty`): else each empty match ahead of the end is a walk to the end.

A single-byte loop in front of a backreference has rows in the walk's
`SbtLoopMemo` as well, one pair for each of a few texts of the group
(`_sbt_text_row`): that no `</b>` follows is asked once for all the `<b>` of a
text (`<(\w+)>.*?</\1>`). Only the last loop that takes most bytes has them, and
only where one group is read behind it, which was captured in front of it.

A lookahead that a pattern starts with, and that starts with a loop, says as
much of the later starts (`(?=.*x)a`, `sbt_look_skip`): when no exit of the
run leads through it, no start does that enters the same run, and the search
goes on behind the run (`_bt_failed`). Behind `(?m)^` a failed attempt moves on
to the next line that has a byte of every such lookahead that asks for a rare
one (`(?m)^(?=.*[A-Z])(?=.*\d)`: a capital and a digit; `line_needs`,
`_line_with`), with one class scan over all the lines between; where that scan
gains nothing, the next `LINE_TRIES` lines are tried without one.

Two DFA-admission rules are worth knowing because they cut against the
"no alternation, no suffix → backtracker" default. A word-boundary
pattern whose every match is at least `WB_DFA_MIN_LEN` (8) bytes rides
the leftmost-first lane (`\b\w{12,}\b`: the backtracker re-checked up to
12 bytes per word it started on), while `\b\w+\b`, a match per word,
stays put. And an unanchored loop whose exit reaches `$` / `(?m)$`
counts as having a suffix: `(?m)\w+$` fails for every word that does not
end a line, which the table decides in one pass.

### Class runs (`class_runs.mojo`)

A pattern that is one class under at most one quantifier (`\w+`, `[^,]{2,}`,
`.`, `(\S+)`), alone or between conditions that no two members of the class
satisfy (`\b\d{4}\b`, `(?m)[ \t]+$`), needs no automaton. `_class_run_shape`
(`nfa.mojo`) reads the shape off the AST, and the search verbs (`_use_runs`,
the first arm of each of their chains) classify 64 bytes at once into a 64-bit
mask. Matches are runs of set bits, so a match costs two bit scans and the
mask stays in a register between them (`RunCursor`); `count` is a population
count where every run, or every member, is a match. Some
blocks without a member switch the scan to four blocks at a time, and so does a
run that fills a block. Under a lower bound (`\s{2,}`) the runs of a block that
are too short leave the mask in a few shifts (`_long_runs`), not one branch
each, and a block without a longer one counts as empty (`_skip_short`). A run is read to its end only where the end matters
(`_enough`): `is_match` stops at the bytes that make a match (and looks at the
first one to four of them one by one, `run_at_once`, before it loads a block),
a match cut off by an upper bound at that bound. Behind `(?m)^` the scan goes from newline to
newline and looks at the class only there.

A text shorter than a block is read by loads that stay inside it
(`_short_vec`), in UTF-8 mode, too: the masks of the lead bytes and of what
follows them are shifted against each other instead of loading the text at
four offsets.

`C{lo,}` and a literal of up to `RUN_TAIL_MAX` (8) bytes that are all in C
(`\w+ing`, `\b[a-z]+ed\b`; `RunPlan.tail_n`) is the same lane read from the
other side: a greedy match is a maximal run up to the last place in it where
the literal ends. The mask then has a bit where the literal starts (with the
condition behind it already tested), and only the runs that have one are
looked at, outwards from it (`_tail_next`). What is known of a run is kept
(`open`, `until`), so a run full of literals is read once. Lazy, possessive
and bounded loops, a class above ASCII and a capture around the class alone
stay with the automata.

A class between two bytes that are not in it (`<[^>]*>`, `"([^"]*)"`,
`\[[^\]]+\]`, and `<.*?>`, where the loop stops at the byte although the class
holds it; `_box_shape`, `RunPlan.boxed`) needs two masks: the bytes that open
and the bytes that end the class. From an opening byte the match goes to the
first ending one, and if that is not the closing byte, no opening byte before
it matches either, so the scan goes on there (`_box_next`). A capture may hold
the whole match or what is between the two bytes. After `_BOX_FAILS` such
failures in a row the input is asked whether a closing byte is left at all.
Escapes among the class bytes (`"(?:[^"\\]|\\.)*"`, `"[^"\\]*(?:\\.[^"\\]*)*"`,
JSON's `\\["\\/bfnrtu]`; `RunPlan.esc`) are the same scan, which takes the escape
and the byte behind it out of the mask; the escape must be outside of the class
and of both ends, so that a string can be read in one way only.
Not taken: more than three closing bytes, bytes above ASCII in UTF-8 mode, an
upper bound on the loop, anything before or behind.

An ASCII byte and then a class that lacks it (`#\w+`, `@(\w+)`, `(?u) [а-я]+`,
`(?m)^\t[a-z]+`; `RunEdge.lead`) is a run whose first member has that byte in
front. The search goes from one such byte to the next (`next_lead`: a memchr,
then a scan for the byte with a member behind it) and looks at the class in the
block that begins there. One of several bytes only in front of a class above
U+007F: over ASCII the token lane is ahead. The first character may be one of a
class above U+007F as well (`[А-Я][а-я]+`, `\b\p{Lu}\p{Ll}+\b`), which then has a
plan and tables of its own (`ClassRuns.front`): its mask gives the places behind
its characters. A condition in front of the first character, and one behind the
class, is asked at the ends of a run that is found; `(?m)^` in the masks and in
`next_lead`, because most bytes that a line can begin with stand elsewhere. `\b`
is only taken in front of a word character: `\b#\w+` is not this lane's.

A lookahead for one ASCII class, alone or behind a lookbehind for one
(`(?<=[a-z])(?=[A-Z])`, `(?<![a-z])(?=[A-Z])`, `(?=[A-Z])`; `_look_shape`,
`RunPlan.hi` 0) matches the empty string in front of every byte of the one with
a byte of the other behind it: both masks, one of them shifted by a place, and
`count` is their population count.

In UTF-8 mode the mask marks the bytes of whole, well-formed characters. A
lead byte decides by itself for most of the code space (all of its characters
are in the class, or none); for the other leads the block is asked once per
distinct lead byte, with a 16-byte row over the second byte, and only what
that leaves open (`\p{L}` inside U+2000..2FFF) goes through a bitmap, one
character at a time. A class whose characters above U+007F share all bytes but
the last in at most four groups (`[а-яё]`, `[“”]`, `[\x{200B}-\x{200D}]`,
`[、。！？]`, an emoji block; `RunPlan.groups`) has no tables: a compare per
shared byte and one byte set for the last, ANDed, are exact, and the search
skips by them (`_skip_wide`) and not by the lead byte alone, which a script or
the text's quotation marks may share. Where few second bytes occur behind the
long leads (`RunPlan.second`), they are asked for before the tables. A search
for one character of a class that most characters are in (`(?u).`, `[^,]`), or
that has tables, looks at the first one by itself (`run_at_once`). Not used
without a fast byte shuffle.

`match()` of such a class, bounded or not and also between `^` and `$`
(`[^<>]{1,500}`, `^\w+$`; `ClassRunShape.whole`, `_lane_whole_run`), is the
question whether the text has a byte that is no member and as many characters
as the bounds ask for: `whole_run` tests the length, then the first and the
last byte, then masks. A class above ASCII takes it from `WHOLE_WIDE_MIN` (24)
bytes on, below which its table is through sooner. A fixed number of members
(`[0-9a-f]{32}`) stays with the backtracker's vector compare. No `match()` of
another pattern pays for it: the length test of `Regex._match_fits` is its
first step, too.

### Lists of strings (`literal_list.mojo`)

A list of 9 to 8192 strings with nothing around it (`there|which|about|...`,
`(?i)` or not, options and small sets included) builds no search table either.
`LiteralList` (comptime) enumerates the strings (`_expand`) and writes one
string literal. Its filter is the cheaper of two by an estimate from byte
frequencies: *masks*, the bytes at the two to four rarest offsets in eight
buckets (Teddy's test), or, for long lists of long strings,
*grams*, the hash of four to eight bytes at every `step`-th position. Both name
the places where a match may begin, in order. At such a place the first bytes,
as many as the shortest string has, are hashed; that names a slice of the list
in the pattern's order, and all of its strings are compared at once, eight a
vector (`list_at`). Where the strings share a rare byte (`user_id|user_name|...`),
a kilobyte without a place is left to the scan for that byte (`_skip_far`,
`LIST_FP_BAR`). Up to eight strings are Teddy's, a class with literals
beside it (`é|è|ê`) is left to the start plans, and a list whose filter would
let more than an estimated 0.9 ns per byte through stays on the automata.
`match()` is not affected.

A list of 8 or more whole words, `\b(?:break|case|colou?r|order by|...)\b`, is
the same lane with three differences (`ListPlan.words`): the filter keeps only
the places where a word begins, what is hashed is the text's word there (its
first eight bytes at most), so that nearly every word that is not on the list
ends at an empty slice, and a string counts only where a word ends behind it. An
entry of several words is found by its first one. Such a list never stays on the
automata for the filter's sake. Not for the Unicode word edges.

### Tokens (`tokens.mojo`)

The list verbs, `split`, `replace` and `iter()` spend their time on short
matches side by side: a field, a `key=value`, a number, a quoted string. An
attempt on the backtracker reads such a match byte by byte, and each byte class
and each length is a branch to predict. Where nothing in the pattern has to be
taken back once the bytes are known, the matches are read out of masks:
`TokWindow` turns the 63 bytes from the search position on into one 64-bit mask
per byte set of the pattern, and `_tok_walk` is the walk of the backtracker over
places that are single bits: the end of a run is one addition, whose carry goes
through it (`_behind`), a test of a byte one `and`. `tok_plan` (comptime, over
the per-state plan) decides whether a pattern is one of these: every loop is
over bytes that what follows cannot begin with, or what follows cannot fail, or
one byte says where the loop can be left, and it is left at the last such place
(`TokPlan.gives`, `_tok_exit`: `[A-Z]+(?![a-z])`, `(\w+)\d`); where arms meet again
the next byte has decided between them; general loops, one-byte lookbehind, a
lookahead's body and references to a group are walked too. A body of one class
(`(?:\d{3})+`) takes as many whole passes as the run has, and the passes of
`(?:\\.|(?!\1).)*` over plain bytes come out of one mask. A pattern with more
than `TOK_SETS` (6) sets or `TOK_CODE` states on its ways has no plan.

What every match begins with is asked in the mask of the starts, so that a
place where it does not hold costs no attempt: the first byte's set, the start
of a line or of a word, a one-byte lookbehind (`TokPlan.prior`: the mask of its
set shifted by one), and a lookahead for whole passes over one class in front of
the match or behind its first byte (`TokPlan.whole`: `(?=(?:\d{3})+(?!\d))` is
the run's last places, spread leftwards 3, 6, 12, ... bytes at a time). Where a
match is a run and one of a few bytes behind it (`(\w+)=`, `\d+-`), the runs that
end in front of another byte go the same way after the first failure
(`TokPlan.then`).

A walk that comes to byte 63 knows nothing (`TOP`): it asks again with a window
that begins at the candidate, and a match longer than that is left to the
pattern's own search lane, as is the text after `TOK_FAILS` failed attempts.
`_NearGate` then leaves the token lane out for longer and longer. It is asked in
front of a window, not of a match: what is left of a window that has been read is
worth its next match whatever was before. A text of one window is asked for the rare
byte or the two bytes of the literal that every match contains before anything is
set up (`_listed_absent`). So the lane goes in front of the
leftmost-first lane and of the backtracker and replaces their attempts in the
verb's loop (`_near_list`, `_near_token`); single searches and `match()` do not
use it. Not used without a fast byte shuffle.

Which window comes next must not hang on bits of the last one: as a conditional
move that made each load wait for the end of the last match, 30 to 40 cycles in
which nothing else could begin (`[A-Z]\w+` over prose: 1.6 times as long, with
fewer instructions). `_guessed` keeps such a way a branch.

An iterator keeps what the pattern's own lane needs from match to match apart
from what the tokens need (`_LateRest`). The latter is a handful of numbers that
stay in registers as long as no part of the iterator has its address taken; the
former is made once that lane was asked for `LATE_STEPS` matches.

What it must not do is stand in front of something quicker: the candidates of
`[a-q][^u-z]{13}x` cost 160 times the pattern's own scan. A pattern without a
loop, or whose every match has more than `TOK_LONG` bytes, has no plan. In a
text of more than `TOK_FIRST` bytes the search lane finds the first match, and
in any text where it has a scan for something rare (a literal prefix of two
bytes or more, a pivot, one byte or two in front of one loop: `_tok_second`) or
a byte to ask for that is not there. `(?m)^` without captures goes from line to
line there (`_near_walks`): the table of `(?m)^\s*#.*$` reads every byte of a
line without a `#`. Where that lane has a scan or a plan of its own, a window
more than `TOK_FAR` (64) bytes on counts for the gate as none would, and so does
one with too few places that can begin a match where that lane goes from one to
the next by itself (`_lane_tok_least`): `,\s*` over prose took 1.8 times as long
in masks. The window behind one with a match is read all the same, also where
that lane scans for something rare: over CSV the next comma is there. Only where
that lane is the bare backtracker with a wide set of start bytes and nothing to
scan for (`_lane_tok_patient`: `\b(\w+)\s+\1\b`) the tokens go on however many
attempts fail.

### Empty matches in a row (`_lane_empty_run`)

`(?:([a-z]+)=(\d+);)*` has an empty match in front of every letter of a word
that is no key, and each search walked to the end of the word to find out. Where
the body of a greedy `(...)*` or `(...)?`, or the first arm of `a*b|c?`, begins
with a loop over a class, its failure at one byte of a run holds for the rest of
the run (`_lead_loop_class`), so the list verbs give out the empty matches up to
the end of the run without a search. They ask at every eighth position only.
`a+b|a`, whose matches are not empty, stays quadratic on a long run of `a`.

### Counting (`counting.mojo`)

`count()` needs no positions. Where 32 matches in a row took up no more than
`COUNT_NEAR` bytes each, it goes over from the leftmost-first lane to an
automaton that never stops at a match: a transition on which a match state dies
is replaced by the start state's own and marked, so the matches are the marked
transitions taken, tallied beside a chain of one byte shuffle per input byte. It
hands back where matches have become rare, at the last start state it passed
(`credit`, bytes that each match earns ahead). A pattern has one if its
leftmost-first DFA has no anchor flags, no match that may still grow behind
bytes that do not belong to it (`\d+(?:\.\d+)?`), and at most 16 states with the
marked ones. The tables are data; the walker is one for all patterns.

A pattern left out for the second reason (`"[^"]*"|\S+`, `.*;|\w+`) may
read to the end of the text behind every match: whether the quote closes is only
known there. `Ahead` (`ahead.mojo`) is a walk over the same table that writes
down, a bit per state behind each byte, where it has been since its last match
end: from there no match is to come. The walk from the next match stops at the
first such place, so no pair of a place and a state is walked from twice. Every
list verb and `iter()` has one, but the lane goes on finding the matches: the
walk is asked for one after 32 matches, then after 64, up to 512
(`AHEAD_SELDOM`), which costs a counter, and it stays only where it read some
hundred bytes behind its matches. Until it stays it goes no further for a match
than `AHEAD_REACH` bytes for each that it has waited, and twice as far the next
time: the lane crosses that stretch with one scan for a byte (`ERROR.*took \d+`
in a log). (`count()` has its matches in bulk, for half
the price: from the 8th on, and after one walk that read 48 bytes.) It hands back where the lane is faster
(`credit`). A verb that takes a position and returns one match cannot remember
anything: a loop of `search(text, m.end)` over such a text is quadratic. So is a
list verb of a pattern whose tables overflowed.

### Streaming (`RegexStream`)

`stream.mojo`. The search verbs' leftmost-first table, walked in a loop that
can stop at the end of a write and go on in the next, plus the reverse DFA for
the starts. The reverse walk reads back over a match, so the text a match could
still begin in is kept: a third table, the reverse DFA of the pattern's
prefixes (`_prefix_nfa`), finds the leftmost such position. `Regex` pays
nothing for any of this. What the tables cannot model is refused at compile
time (`_stream_refusal`).

---

## Multi-pattern engines (`RegexSet`)

### The contract

Report `(id, end)` for **every** position where some match of pattern `id`
ends, regardless of where it started. Duplicates at the same `(id, end)`
collapse; order is nondecreasing `end`, ties ascending `id`; unanchored by
default. This is Hyperscan's reporting model, and it is what a single pass
can actually deliver.

It is **not** `re.finditer`: `ab|a` on `"ab"` reports end 1 *and* end 2.
Ground truth is therefore an O(n²) sweep (`tools/set_oracle.py`), not
finditer — a trap that has bitten this project more than once.

### The union NFA

`set_nfa.mojo` parses each pattern independently (so inline flags stay
per-pattern), demotes captures, splices the fragments into one shared state
pool under a SPLIT chain, and tags each MATCH with its `report_id`.

Backreferences, lookaround, atomic groups, the CRLF line anchors and the
Unicode `\b` are **widened** here rather than rejected — see "Exact backrefs
and lookaround" below.

### The engines of a set

| Lane | When | File |
| --- | --- | --- |
| **index** | every pattern is a plain literal | `set_index.mojo` |
| **ac** | literals the index cannot tell apart | `set_ac.mojo` |
| **whole** | one automaton for the set, within `WHOLE_STATES` | `set_dfa.mojo` |
| **rose** | the patterns with a usable literal | `set_rose.mojo` |
| **parts** | several automata, for the patterns without one | `set_dfa.mojo` |
| **bitnfa** | what no automaton takes: a state blowup of its own | `set_bitnfa.mojo` |
| **pike** | the same with a word boundary, or anything above failed | `set_pike.mojo` |

It is not a ladder: a set of regexes has as many of the last five as its
members need, each over its own members, and the report streams merge. No
member sends the others to a slower engine. A set with literals for all its
members has `rose`, and when `whole` exists too, that one for inputs under
`ROSE_LEAST` bytes and for texts in which the literals start a pattern every
few bytes (`rose` stops at one in `DENSE_EVERY` and leaves the input to it);
one whose automaton can die (every pattern starts with `^`) has only that.

**index** — finds every occurrence of any number of literals. A filter lets
few positions through, and a hash table says which literals to compare there,
in one masked 8-byte load each. Two filters: up to four Teddy masks over eight
buckets (nibble tables, or 64-entry tables under AVX-512 VBMI), or a table of
hashed grams of 2 to 5 bytes looked at in steps of up to six bytes
(Wu-Manber); the fifth byte where many literals share their common letters. An estimate over the byte frequencies picks one, and for
each literal its rarest window, not its prefix; a set may get two segments,
short literals apart from long ones. All of it is data in one string literal,
so 1000 literals compile to the same code as ten.

**ac** — Aho-Corasick, for literals of which more than `MAX_CHAIN` share all
their bytes (`a`, `aa`, `aaa`, …): a comptime trie over byte classes with
failure links resolved and output links folded into each state's report
slice, one table lookup per byte.

**rose** — Hyperscan's real performance move. Every match of a pattern goes
through certain NFA states; from each, the literals that can follow are
spelled out (alternations, optional parts and small classes give several),
and the state with the rarest ones wins. The index looks for the literals of
all patterns in one pass. The eight bytes on either side of an occurrence are
compared with the classes the pattern wants there, in one vector compare, and
most occurrences of a common literal end there. The others say where a match
may start: at a known distance, or behind a loop anywhere on bytes that loop
takes. From there the pattern's position automaton (one bit per consumed byte, a thread
per start) runs until no thread is left. It is exact, and reads no byte twice
for one pattern, so the lane is linear for any input.

**whole**, **parts** — determinize `.*?(P0|P1|…)` with the unanchored start
folded into every state. A state is what may be consumed next, one set per
kind of byte that may follow, so anchors and `\b` are decided at the
transition, where the bytes on both sides are known. A union that blows up is
split until the parts fit. The walk runs at four places of the input at once,
three of them from a guessed state, and repeats a stretch until it meets the
true one, with a limit on how often it tries when guesses fail. States few
bytes leave are skipped by a class scan while that pays. Several automata walk
an input under `TOGETHER_MOST` bytes each side by side, not one after the other.

**bitnfa** — LimEx-style bit-parallel NFA over Glushkov positions.
Chain successors ride one global bit-shift; joins, loops and anchor
crossings live in an exception table touched only when their bits fire.
Construction is **linear**, which is why it is also the streaming engine.

**pike** — tagged all-match Pike VM. Permanent bottom rung, and the
differential oracle every other lane is tested against.

### Start-of-match (`scan_som`, `scan_spans`)

The forward lanes deliberately know nothing about where a match began —
that is what lets them fold the restart into every state. `set_reverse.mojo`
recovers it afterwards by walking a determinized **reverse** automaton
leftward from each reported end:

```
forward:  state set = "which NFA states are about to consume input[p]"
reverse:  state set = "which NFA states could be ENTERED at position p"
```

Anchors mirror the forward design with the roles swapped: walking leftward
the byte just consumed *is* `input[p]`, so EOL resolves during the closure
while BOL depends on the byte about to be consumed and defers to per-state
slices. Word-boundary sets, which cannot ride a DFA at all, use a
SOM-carrying Pike instead.

`scan_spans` filters that stream to per-id leftmost non-overlapping spans.
It is leftmost-**longest**, not CPython's leftmost-first; they agree for
greedy unambiguous patterns, which is most of them.

### Windows and early exit (`scan(input, pos, endpos)`, `is_match`, `matched_ids`)

A match looks at one byte to its left at most (lookbehind is not in the
union), so a scan from `pos` is the same lane over `input[pos:]` when no
member has a left anchor, and over `input[pos - 1:]` otherwise, where the
reverse automaton — with `pos` as its floor — drops what only a match
starting at `pos - 1` reports. Sets without one use the Pike VM. The floor
also bounds the confirm and `min_length`.

`is_match` and `matched_ids` run the same lane loops with a `ReportGate`
that takes the reports as they come and may stop the scan; `scan` passes
one that never does, and every use sits behind a `comptime if`. With several
lanes, each takes a stretch of the input in turn, and the stretches grow from
128 bytes by a factor of four: the lane that stops the scan early is not known
beforehand. The literal filters hand over their first four candidates by
themselves (`IndexCursor.eager`) before they collect whole batches. Where a report is only a candidate (a widened id, `min_length`)
the scan completes and the reverse walks and confirms stop.

### Streaming (`SetStream`)

`set_stream.mojo`. Runs on the bit-parallel NFA regardless of which lane
block mode picks — its construction is linear, so a set of up to
`BITNFA_POS_CAP` (512) positions streams without paying determinization.

Stream state is the automaton's own state plus a global offset. Sets whose
reports can depend on the byte *after* the match (`$`, `(?m)$`) additionally
hold one step, so a match ending on the final byte of a write is reported by
the next write or by `close()` — Hyperscan documents the same caveat. Sets
without such anchors pay no latency at all. `scan_vectored` falls straight
out.

### Semantic surface

`set_semantics.mojo` (SINGLEMATCH, QUIET, min_offset/max_offset/min_length,
expression info) and `set_combine.mojo` (logical combinations with
`! > & > |` precedence). All of it is a filter over the report stream rather
than a change to any engine, so the lanes stay exactly as fast for sets that
use none of it, and the semantics are identical on every lane instead of
needing five implementations.

### Exact backrefs and lookaround — where this beats Hyperscan

Hyperscan rejects both constructs; its answers are `HS_FLAG_PREFILTER` (a
superset you confirm yourself) or the separate Chimera library
(Hyperscan + libpcre). emberregex already ships exact engines for both, so
`set_prefilter.mojo` does the whole job in one library:

1. **Widen** the pattern into a superset the set engines can run — drop
   lookaround and the anchors no table models (zero-width and purely
   restrictive, so dropping only admits more), and replace a backreference
   with a non-capturing *copy* of the referenced group's body (the captured
   text is always in that group's language). The copy keeps the group's
   flags, is closed under case if the reference ignores it, and has no
   anchors; inside its own group a reference becomes a run of what the
   group's leaves match. Widened ids stay out of Rose's factor group, which
   builds DFAs of exact patterns. A conditional outside such a pattern needs
   neither step: the union builder splices in the pattern's own NFA, from
   which `_lower_conditionals` has removed it.
2. **Confirm** each candidate on the exact specialized backtracker, anchored
   at the superset's start-of-match and pinned to the candidate end. A
   backreference confirm is exact all the way down: when the walk exhausts
   its budget or the stack bound, it continues on the heap-stack
   backtracker (`heapbt_match`) with the same pin — the single-pattern
   lane's policy, since the Pike VM cannot execute a backreference. A
   lookaround-only confirm that exhausts its work budget is finished by the
   Pike VM. The `try_` verbs count steps (`confirm_span_limited`): there the
   heap-stack backtracker, with its failure memo, takes the Pike VM's place.

What a pattern tests last is asked first: a report whose end the pattern's last
zero-width state rules out is dropped before a start is looked for
(`_live_ends`, `confirm_end_holds`).

The pin matters: the engine sees the **whole input** with an `end_at`
target rather than a truncated slice, because truncating would hide the
right-hand context a lookahead asserts about. (`confirm_span_limited` does cut
the input, behind the last byte that can matter: `_right_reach`.)

---

## Comptime realities

Four constraints shape the code more than anything else:

- **Determinization cost is superlinear in the comptime interpreter.**
  `tools/compile_dashboard.py` tracks it. Lanes that avoid determinization
  (index, rose, bitnfa) are worth real throughput to reach.
- **Comptime parameter values are mangled into symbol names.** A function
  carrying a baked database as a comptime parameter, that the inliner does
  *not* fold, emits a symbol containing the whole database — and the linker
  refuses names past a few MB. Every `List` field costs a fixed ~1 MB
  regardless of length; the same data as `Array` costs ~4 chars per
  element. Hence `ReverseView`: POD scalars in the parameter,
  bulk data in separate `Array`s.
- **Walkers that take a table as a comptime parameter are
  `@always_inline`** for the same reason: out of line, `_edfa_walk_from`
  printed its 1 MB table into its own symbol name and the link failed.
  An inlined callee does not `materialize` a comptime value its caller
  also materializes, either: on Mojo 1.1.0 the two copies shared one stack
  slot (`tools/repro_inline_materialize_lifetime.mojo`; clean on 1.3.0).
- **Baked lanes hold zero per-instance state**, so `scan` needs no `mut self`
  and no scratch object. Keeping the bit-parallel NFA as the always-builds
  fallback is partly what lets the API stay non-mutating and thread-safe.

## Testing

Every engine is differentially tested against the tagged Pike reference
across LCG-generated inputs at chunk-boundary-adjacent lengths, including
bytes ≥ 0x80. Set semantics are ground-truthed against CPython via
`tools/set_oracle.py` — `sweep_ctx`, a context-preserving sweep that is
sound for anchors and lookaround where a naive region-bounded sweep is
not. `tools/set_fuzz.py` applies the same sweep to random sets, with
backreference, lookaround, approximate and UTF-8 members steered onto every
lane, whole inputs and windows. Streaming is checked by exhaustive block/stream equivalence
over every 2- and 3-way chunk split.

Benches live in `bench/bench.mojo` (single pattern) and
`bench/bench_set.mojo` (sets), each row pinned by a coverage test so a
benchmark cannot silently time the no-match path.
