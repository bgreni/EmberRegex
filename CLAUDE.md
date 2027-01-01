# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pixi run test          # run all tests (incremental: skips unchanged green files; --all forces)
pixi run bench         # single-pattern (`Regex`) benchmark suite
pixi run bench_all     # run all benchmarks
pixi run coverage      # line coverage of emberregex/ over the suite (runs in the `cov` env, conda-forge LLVM; inline-aware counters; --missing, --opt-level, see run_coverage.py)
pixi run coverage --check-baseline   # the CI gate: fail if coverage falls below coverage-baseline.json
pixi run coverage --update-baseline  # rewrite that baseline from this run (commit it, and say why in the PR)
pixi build             # build the conda package (pixi-build-mojo -> lib/mojo/emberregex.mojoc)

# Run a single test file (`mojo` is not on PATH outside pixi)
pixi run mojo -D ASSERT=all -I . test/test_eager_dfa.mojo

# Run one test file through the runner (substring match on the filename)
pixi run test --only eager_dfa

# Run benchmarks against Python re for comparison
python3 bench/bench_compare.py

# Differential fuzz against Rust (regex, then fancy-regex; needs cargo).
# Exit code 1 = a difference the README does not document. Seconds per
# batch; `--verbs 30` also compiles 30 patterns; `profiles` lists the rest.
python3 tools/rust_oracle.py fuzz 4242 1500 /tmp/ru/b1 --profile caps

# Run the bench suite + a rebar subset against Rust regex (needs cargo;
# clones rebar on first run). Do NOT edit emberregex/ while it runs: it
# builds the rebar binary after timing the bench suite, from whatever the
# tree holds then.
pixi run compare_rust
```

`run_test.py` walks `test/` recursively and runs every `.mojo` file with `mojo -D ASSERT=all`. It precompiles the library once into `.test_cache/emberregex.mojoc` (rebuilt when any source byte or the compiler version changes) and compiles tests with `-I .test_cache`; `--no-pkg` restores `-I .`. Green results are recorded per file in `.test_cache/results.json`, keyed on a content hash of the test file + all library sources + compiler version + flags, and unchanged green files are skipped (`--all` reruns everything; failed files always rerun). Recorded per-file durations schedule the heaviest files first. For MANUAL `mojo` invocations the `-I .` flag is still required so the `emberregex` package resolves.

## Architecture

The pipeline is: **pattern string → Parser → AST → NFA → (engine selection) → match**.

All parsing and NFA construction happen at **compile time** inside `Regex[pattern]` field initializers. Invalid patterns abort at compile time rather than raising at runtime.

### 1. Parser (`parser.mojo`)

Recursive descent. Grammar: alternation > concat > quantified > atom. Extracts inline flags (`(?i)`), leading verbs (`(*UTF8)`) and named groups (`(?P<name>...)`). Returns an `AST` with a flat-pool of `ASTNode`s and a `CharSet` pool (both indexed by integer instead of pointers for cache locality).

### 2. NFA construction (`nfa.mojo`)

Thompson's construction. Builds `NFAFragment` values (start state + list of dangling outputs), composing them bottom-up from the AST. Key state types (cases of the `NFAStateKind` enum, lowercase in code — `.split`, `.save`, … — and uppercase in prose and comments):

- `SPLIT` — alternation and quantifiers (carries `greedy: Bool`)
- `SAVE` — entry/exit of each capture group (two per group)
- `ANCHOR`, `LOOKAHEAD`, `LOOKBEHIND`, `BACKREF` — advanced features
- `ATOMIC` / `CUT` — the brackets around an atomic group's body (`(?>...)`, `x*+`) on the main graph. `_lower_atomics` removes both when the next byte alone decides every SPLIT of the body, so most possessive quantifiers build the plain pattern's NFA and keep its DFA lanes
- `_merge_loops` (before `_lower_atomics`) builds two single-byte loops in a row, one of whose sets holds the other's, as one (`.*.*=`, `\w*\d*`): the second can take nothing that the first could not. Not a lazy loop in front of a greedy one.

Conditionals `(?(1)yes|no)` have no state kind: `_lower_conditionals` multiplies the NFA by "group N was captured" and no engine sees them. A new state kind must be handled by every exhaustive `match`; one that reads captures or cannot run on the Pike VM also belongs in `sbt_fallback` and `_nfa_has_backref`.

The NFA records capability flags used for engine selection:

- `can_use_dfa` — true when there is no lookaround (captures are epsilon SAVE states to the determinizers; backreferences are scanned for separately by `_dfa_candidate`). Simple line anchors (`^`, `$`, and their multiline variants) and ASCII word boundaries (`\b`, `\B`, and the word edges `\b{start}`, `\b{end}`, `-half`, `\<`, `\>`) do NOT disable the DFA for a single pattern (`has_word_boundary` marks the latter; the eager tables carry a look-behind byte class per state for them, the runtime lazy DFA and the set automata, `set_dfa.mojo`, decide every ASCII word anchor at the transition, where the bytes on both sides are known). The CRLF line anchors and the Unicode forms of `\b`, `\B` and the word edges do disable it; sets leave them out and confirm.
- `start_anchor` — leading anchor kind (`AnchorKind.bol`, `.bol_multiline`, `.bol_crlf`, or `.none`), used for position-skip optimizations

### 3. Engine selection (`engine.mojo` — `Regex`)

Engine selection happens at compile time via `comptime if` branches:

| Condition | Engine |
| --- | --- |
| `_use_runs` (`ClassRuns`: one repeated class, alone or between `\b` / `(?m)` line anchors; such a class and a literal of its own bytes, `\w+ing`; a class between two bytes, `<[^>]*>`, escapes included; the empty place between two classes, `(?<=[a-z])(?=[A-Z])`; a character and then a class that lacks it, `#\w+`, `\p{Lu}\p{Ll}+`: `RunEdge.lead`) | Class runs (`class_runs.mojo`) for the search verbs: 64 bytes become a bit mask and the matches are read out of it. `match()` of one repeated class, counted or not, is a scan for a byte that is no member (`whole_run`, `_whole_run`), for a class above U+007F from 24 bytes on, with no loop over single characters in front of the kernel (eight of them took as long as three blocks). A run is read to its end only where the end matters (`_enough`), and never further ahead than the search has come: `search(text, m.end)` in a loop has to stay linear. Under a lower bound the runs that are too short leave the mask in a few shifts (`_long_runs`): no branch per run. A character of a class above U+007F in front has a plan and tables of its own (`ClassRuns.front`). Where the search jumps over text, `RunCursor.last`, `.spill`, `.left_ok` and (with such a class) `.open` belong to the block it left: a jump that kept one of them lost a match in 256 KB. `\b` in front of such a character is only taken where the character is a word character (`\b#\w+` asks for a word character BEFORE the `#`), and `(?m)^` in front of it belongs into the mask and into `_next_pair`: asked at each match that was found, `(?m)^ [a-z]+` took 80 times as long over one line of prose. `RunPlan.lead_by` says which of the two or three bytes is looked for by itself. The hint that a block without a mark is rare (`_seldom`) is not for runs of a lower bound. |
| `_use_words` (`ListPlan`: a bare alternation of 9 to 8192 strings of at most 64 bytes, options, sets of up to ten bytes and `(?i)` included, that differ at more than one place; or `\b(?:...)\b` over at least 8 of them, `_LIST_PLAN.words`) | List of strings (`literal_list.mojo`) for the search verbs: byte sets at 1 to 4 rare offsets in eight buckets, or a hash of grams at every step of at most 8, name the places (of words only those where a word begins, asked for in a block that has a hit and not before); `list_at` hashes the first bytes (of words the text's word) and compares a whole slice of the strings at once. Data, no automaton. Where the strings share a rare byte a kilobyte without a place goes to the fingerprint (`_skip_far`, `LIST_FP_BAR`). `match()` is not affected |
| `_TOK.ok` (`tok_plan`: a pattern with a loop, at most `TOK_STATES` states, whose loops never have to give a byte back) | Token lane (`tokens.mojo`) in front of the search lane, for the list verbs, `replace`, `split` and `iter()` only: 63 bytes become one bit mask per byte set, and short matches close together are read out of them. A place in a window is ONE BIT, not an index (`_behind`: the end of a run is one addition), 0 is "failed" and `TOP` (bit 63) is "the window ends here, not known": a new arm of `_tok_walk` that fails returns `_miss(at)`, never 0, and does not read behind `w.room`. A lookbehind of one byte and a pass that every match begins with are taken in the mask of the starts (`TokPlan.prior`, `.whole`), runs in front of the wrong byte after the first failure (`.then`); a later pass of a loop still asks the text for the lookbehind. "Never better off with fewer passes" has to hold for no pass at all and for the byte in front of the loop (`\s[a-c]*\b[a-c]{2}`, `(?:a )+\ba`: `keeps(word=)`), unless one byte says where the loop can be left (`last_exit`, `TokPlan.gives`), and a test may only be left out as "a match begins with this byte" where none can begin at the end of the text (`\w+\|$`: `begins`). The lane may only win where matches are close: `_NearGate` is asked in front of a WINDOW, never of a match (what a match costs is 5 to 10 cycles), and every way out of `tok_next` that gives up has to call `near.answer(False)` and `w.leave()`; nobody else may move `pos` while the window has `starts` (`_ahead` did: wrong counts for `"[^"]*"\|\w+`). What is no success is one rule, `_lane_tok_least`: change it only with EVERY arena case of the lane timed and with 256 KB of prose, code, CSV, logs (a rule that was right for `,\s*` cost HTML tags with captures 1.6 times). A gap is a failure for the gate only where the pattern's own lane goes over it with a scan or a plan (`scanned`, `TOK_FAR`, 64 bytes); a lane of the backtracker alone is no better there (`([A-Z])([a-z]+)` over CSV took 1.3 to 1.9 times as long while it was). A short text is asked for the prefix that every match begins with, or for two bytes of the literal it contains (the rarest one alone finds the `m` of `ms` in `more`), before its window is read (`_listed_absent`). `strict` for every pattern with `.then` and a start plan was tried: `(\w+):(\d+)` over a log gains 1.4 times and `\w+[.!?]\s`, `(?:\w+\.)+\w+` lose 2.4 to 2.8 times. `(?m)^` without captures goes on from line to line (`_near_walks`): its table would read all of a long line. |
| `use_simd_literal` (`is_pure_literal`, a power-of-two length up to twice the SIMD width) | SIMD literal scan |
| `use_sandwich_match` (`(?s)prefix.*suffix`) | startswith / endswith for `match()` |
| `use_teddy` (literal alternation, fast byte shuffle) | Teddy (`teddy.mojo`) |
| `use_dfa` (`_dfa_candidate`: `can_use_dfa`, and a SPLIT that is not a loop (`a|b`, `x?`, `x{1,3}`), a loop with a suffix, a `\b` pattern of at least `WB_DFA_MIN_LEN` (8) bytes, or without captures a general loop; other shapes stay on the backtracker) | Eager comptime DFA (`static_dfa.mojo`) for `match()`; the leftmost-first DFA + reverse DFA (`static_lfdfa.mojo`, `static_rdfa.mojo`, `Regex._use_lf_dfa`) for the search-family verbs; lazy DFA (`lazy_lf.mojo`) when the CLASSIC determinization exceeds `EDFA_STATE_CAP` states: `match()` and `match_prefix()` on a `LazyLF(whole=True)`, whose states are sets, the search verbs on a runtime-built leftmost-first + reverse DFA (`_use_lazy_lf`). A `\b` pattern that also has a candidate scanner keeps its search verbs on the backtracker unless the leftmost-first table's split restart states accelerate as a region |
| `use_sheng` (a DFA small enough for a shuffle tier, on a target with a native byte shuffle) | Sheng (`sheng.mojo`): the same walkers with each transition as one `tbl` shuffle. `sheng_cap_for` picks the NARROWEST tier that holds the DFA plus a dead lane when some transition dies (`_sheng_lanes`) — 16/32/64 lanes on NEON, 16 only on x86 (`pshufb` has no multi-register form) — because a wider tier is not free |
| `Regex._use_dfa_span` (captures, same shape, no backrefs/lookaround) | search-family verbs: leftmost-first DFA + reverse DFA for the span, then the backtracker anchored at the start and pinned to the end in `_span_fill_slots` for the slots; Pike VM on that span if it gives up. Under `_one_walk` (one way on at every byte, `SbtChoices.single`, or a number of steps that the pattern bounds, `SbtInfo.free_pinned`, and no loop that calls itself; with captures, or where no table serves `match()`) that walk and `match()` have no budget, no guard and no engine behind them. A search, a list verb or an iterator on the backtracker lane whose attempts are free (`_never_raises`) has no Pike VM in its binary |
| `Regex._wide` (`walk_size` past `WALK_MAX_STATES`, 2250 states the specialized walk would instantiate, and no table lane) | No `_sbt_walk` at all: the search verbs on the lazy leftmost-first DFA (`lazy_lf.mojo`), captures through `LazySlots` (`lazy_look.mojo`); `match()` takes the first way at every byte (`LazySlots.whole`), and where that does not tell, and for lookaround and backreferences, `_bt_wide` runs: the heap walk with its failure memo |
| otherwise | Specialized backtracker (`backtrack.mojo`), with Pike VM fallback. Backreference patterns with a loop around a choice, or more than eight choices (`sbt_backref_bounded`), have a budget of their own (`sbt_backref_budget`; the Pike VM has no BACKREF arm), the others none; when it or the stack guard trips, they continue on the heap-stack backtracker (`heapbt_match`, `executor.mojo`; with slots filled with -1 again: a walk can match with its budget just spent, and a reference would read what that left), whose set of failures lives in the search's `SbtMemo` (fallback.mojo) from attempt to attempt, which after 8 SPLITs per byte writes down which (state, position, values of the captures a reference reads) failed (`_HbtFails`). Atomic groups and possessive quantifiers that `_lower_atomics` could not drop are the third case: budgeted, then the heap walk with a failure memo. `sbt_fallback(nfa)` (`SbtFallback`: `pike`, `heap`, `heap_memo`) is the one place that decides. A capture pattern whose tables overflow stays here and asks the lazy leftmost-first DFA for the next start after repeated failures or a give-up (`_use_bt_far`, `_bt_far`); that automaton is built when it is first asked (`FarLF`) |

`extract_first_byte_bitmap` (`optimize.mojo`) is the set of bytes a match can start at; a positive lookahead narrows it (`(?<=\d)(?=[A-Z])` starts at a capital, although it takes nothing). `leading_repeat` counts the equal bytes a match starts with when a group of one byte and references to it lead the pattern (`(.)\1{3,}`: 4), and `_bt_candidate` then goes from one such place to the next (`find_repeated_byte`). `extract_filter_prefix` finds the literal bytes (or ASCII case pairs) every match starts with. The search verbs hop between its occurrences (`_find_prefix_candidate`, `simd_find_literal_rare`).

### 4. Execution engines

**Eager DFA** (`static_dfa.mojo`) — the default DFA engine when `can_use_dfa` is true and `group_count == 0` (with captures the same tables serve the search verbs through `_use_dfa_span`; `match()` does not use them). Subset construction runs at **compile time** over the comptime NFA (byte-equivalence classes bound the per-state work); the transition table (`num_states x 256` ids in the narrowest element type that fits them — `Int8`/`Int16`/`Int32`, `edfa_id_dtype` — packed into a comptime string literal, `static_bytes.mojo`, which lowers to one static `c"..."` global; an `Array` global costs O(n²) to translate) and per-state match/EOL flag bytes materialize as constant data in the binary. The runtime engine is a pure table walk: no lazy construction, no hashing, no `raises` path, no runtime NFA copy in `__init__`. Handles three start contexts (pos 0 / after `\n` / mid-line) and EOL flags. Three structural passes run at comptime, in order: the DFA is **Hopcroft-minimized** over its byte classes (`_minimize`, initial partition by full flag byte, so states with different EOL flags never merge); states are then permuted so match states occupy ids `[0, num_match_states)` (the per-byte match test is an integer compare, not a flags load) followed by the word-conditional match states; and states that self-loop are **accelerated** — the walkers SIMD-scan to the next exit byte instead of stepping the table: byte compares for 1-2 exit bytes (the `.*` state of `.*x`), a nibble table for more (`nib_states`, fast byte shuffle only). States carrying `EOL_AT_NEWLINE`, a word-conditional flag or `EDFA_NO_ACCEL` are excluded. Accelerated as well: **regions** of start states whose rows agree outside a sparse exit set (the look-behind-split restart states of a `\b` pattern), and **ladders** (`edfa_ladders`): chains of ≥ `LADDER_MIN` (16) plain states that each step to the next on one byte class, which one bounded SIMD class scan replaces (the `{0,30}` counting states of `["'][^"']{0,30}[?!.]["']`). Acceleration is adaptive per walk (`ACCEL_PROBATION` / `ACCEL_MIN_AVG`, ladders with their own tally). The table walk (`_edfa_walk_from`, `cap == 0`) steps a premultiplied copy of the table (`edfa_pm_bytes`: `UInt16` row byte offsets `id << 9`, `EDFA_PM_DEAD`), so `cur` holds a row offset and `cur >> SH` the id wherever an id is needed; Sheng keeps ids. Word boundaries: a state keeps the anchor as a pending member plus the word class of the byte that led to it, resolves it against the next byte's class on the transition, and carries `EDFA_MATCH_IF_WORD` / `_NONWORD` flags the walkers check before consuming (end of input is non-word). Patterns whose determinization exceeds `EDFA_STATE_CAP` (128) states are detected at compile time and stay on the lazy DFA.

The classic table is leftmost-LONGEST (its states are sets), which is exactly what `match()` — Python `fullmatch`, a language-membership question — needs. The search-family verbs (`search`/`finditer`/`findall`/`replace`/`split`) run on a second table instead: the **leftmost-first DFA** (`static_lfdfa.mojo`, `build_lf_dfa`), whose states are priority-ORDERED lists of NFA states (DFS order of the epsilon closure, `out1` before `out2`) with truncation at MATCH and a `restart` bit that folds the unanchored start in as the lowest-priority threads. One unanchored forward walk (`edfa_match_at` over the LF table, whose start states are the unanchored ones) yields Python's leftmost-first END directly — lazy quantifiers ride this lane too, `<.*?>` stops at its first `>` — and the **reverse DFA** (`static_rdfa.mojo`, `rdfa_find_start`) walks back from that end, never below the previous match end, for the start. The LF table reuses `_edfa_finish` (minimization, match-state permutation, acceleration) and the Sheng masks. A lazy pattern whose LF determinization overflows goes to the backtracker; a greedy one whose classic table fits but whose LF table overflows runs its search verbs on the backtracker too. The lazy DFA (`_use_lazy_dfa`) backs only patterns whose CLASSIC determinization overflowed. The verbs do not enter `_lf_next_match` at once: `_near_match` tries the first positions with the backtracker in the verb's own code (`_near_ok`, wherever that lane attempts on the backtracker), because on a short input the lane's set-up costs more than the match. `search` and `is_match`, with one call to make, look for the first match in their own code (`_first_match`, for the patterns of `_by_window`): one attempt at the start if its byte can begin a match, then the places that a mask of the next 63 bytes names (`_window_next`; the window's other places come back as bits, and bit 0 says that there are no more; a literal of two bytes or more has its own scan first until an attempt has failed, because two bytes of it make a place out of `hre="`), up to `WINDOW_FAR` (126) bytes less `WINDOW_FAIL` for each attempt that failed; then the lane goes on from there (at once, in a longer text, where most bytes can begin a match and nothing says which: `_window_blind`; and behind the first attempt that failed where the lane is `_use_rev_inner` or a start plan of the backtracker lane, `HANDS`: near misses took 1.5 to 2.5 times as long without that, except where the window leaves one or two places more). Under `(?m)^` the attempts go from line to line, without a window behind the first. Where a start plan is next they stop where the windows do in texts of more than `NEAR_REQUIRED // 2` bytes, and the scan for the next line never looks behind that stop: with its limit tested only behind the scan, `(?m)^(\d+),(\w+)` over 64 KB of lines without a digit in front took 47 us instead of 2.3. Measure a change here on texts of near misses, 20 to 130 ns a call, and in a loop of `search(text, m.end)`, not only on hits. There is ONE call of the walk in it, instantiated apart (`_sbt_walk`'s `alone`), so that it is inlined and the captures stay in registers (in a program that calls one verb of a pattern: `search`, `is_match` and `match_prefix` share the instantiation, and with two of them it is out of line): a second call site costs all of that, and so does an argument that an `alone` walk hands on without reading it (LLVM then folds it with the walk of another caller, and neither is inlined). A first window without a byte that can begin a match hands over to `_bt_first_byte`; a text of more than one window asks for the required byte first and starts at most `most_bytes(nfa, cyclic, byte)` in front of it. In a text of more than one window a literal prefix keeps its own scan, and a pattern that is a literal without captures is not taken at all (2 times on `world`). No filter in front of a single place: it is tried as fast as it is ruled out. A `^` pattern has the one attempt, there or as one walk (`_bol_walk`); `is_match` gives it only the bytes that decide (`_exists_plan`), or `^(\w+)` reads the whole text. A text shorter than a vector is asked for the pivot byte with one load (`_short_absent_from`), at first and behind a failed first attempt. The list verbs do it (`_near_list`) where a match has captures, over `NEAR_BYTES` (32) positions, and leave it out for up to 63 matches where matches lie apart (`_NearGate`), but not behind a literal prefix, an alternation of them, or `(?m)^`, where the lane's first attempt is the same one and a second copy of it takes both out of line; without captures they do it for `(?m)^` patterns only, from line start to line start. Every search verb asks one question before it sets anything up, and once (`Regex._ask`, `_lane_ask`; ARCHITECTURE.md, "The order of questions"): one scan for the rarest thing that every match contains (a literal prefix, the inner literal, the run in front of the pivot byte, or the required byte). In a text of up to `NEAR_ASK_FIRST` (64) bytes the first attempt comes before it where less than a quarter of a text's bytes could start one (`_near_eager`, `NEAR_COMMON`). `^` in front of a match of bounded length, or without a loop over most bytes, asks nothing, nor does `^...$`; any other `^` looks at its first byte and then at `NEAR_REQUIRED` bytes, never at the whole text (its one attempt may end in the first line). A prefix that was found is followed by the question for what is behind it only where the match is unbounded or that is much rarer (`_ask_behind`). Do not add a second question in front of a lane: hand what this one found on (`_hint`, `GapAt.known`). Capture-free patterns that do not begin with a loop, cannot be empty and have no literal prefix (a date, a decimal number) make the first attempt behind a match in the verb's loop (`_near_token`, `LF_TOKEN_NEAR` bytes); `_NearGate.failed(steps)` charges a failed one by the work it was. Where a single byte can be a match and no loop takes most bytes (`_has_wide_loop`), the lane then leaves its own first attempt out (`_lane_lf_sbt_first`): two call sites take the walk out of line. Behind an alternation prefix a fingerprint may take Teddy's place from `PREFIX_NEAR` (512) bytes on (`_prefix_fp`, `alt_fingerprint`); its check asks the branches apart (`Fingerprint.branches`), because a mixture of two branches passes the union of their sets. Before the unanchored scan, `_lf_next_match` tries the first prefilter candidate **anchored** when a cheap anchored engine exists for the shape (`_lf_anchored_classic`: the classic table, when its longest end is the leftmost-first end — one greedy loop at most; `_lf_anchored_sbt`: the backtracker, for lazy patterns whose loops are all simple): a success needs no reverse walk, a failure hands the next candidate to the scan (one attempt per match, so the lane stays linear). Under the pivot prefilter (`[class]+ P …`, `\w+ \d+`) every start of a run reaches the pivot in one state, so `_pivot_next_match` starts its attempts and its scan at the run's last byte and tries `LF_PIVOT_ATTEMPTS` more runs, 32 bytes each, before it scans. The capture lane retries on the backtracker (`_lf_anchored_sbt`) at the candidates after a failure, past the run the failed attempt rules out (`_lead_loop_class`, `_bt_fail_next`), until `LF_FAIL_ALLOWANCE` is spent: attempts are charged for WORK, not steps, because a simple loop walks a whole run in one step (`_attempts_linear` says when a run is walked a bounded number of times). Where it is, the slot-free verbs (`spans`, `split`, literal `replace`) take the attempt too (behind a literal prefix always: `BEGIN[\s\S]*?END`), and with a reverse-inner literal its candidate is the reverse walk's start (`_ri_attempt`). Capture-free class-led patterns that neither the token lane nor `_lf_try_sbt` serves (`\d{1,2}(?:st|nd|rd|th)?`) make a second attempt behind a match, of at most `LF_CLASSIC_WINDOW` bytes on the classic table, at the next byte that can start one, while the walk's `credit` lasts; without credit the scan starts at once. When the lane has no filter/Teddy prefix but the pattern carries a **required inner literal** of ≥ 2 bytes (`extract_inner_literal`: `\w+\.txt` must contain ".txt"), `_use_rev_literal` memmems it first (`simd_find_literal_rare`): no occurrence means no match — one SIMD pass instead of the scan — and a comptime-bounded pre-literal gap moves the scan start to `lit_pos - max_offset` (Rust regex's ReverseSuffix, effects (a)+(b)). Effect (c), `_use_rev_inner` (Rust's ReverseInner): when `rev_inner_safe` rules out an earlier match spanning a later occurrence, a reverse DFA of the pattern before the literal (`_prdfa`) walks left from each occurrence, bounded by the previous occurrence and the last failed probe (`min_pre`), and an anchored probe on the classic table confirms the start; the start is then final and only the leftmost-first end is walked. With a candidate scanner (a literal filter, or a first-byte class under `LF_STOP_MAX_WEIGHT`), the walk also returns at a bare restart state (`_lf_restart_stops`) and resumes from the scanner. Tables travel as string literals (see `static_bytes.mojo`), so they are always static data; `EDFA_TABLE_MIN_BYTES` padding is kept for the element-count contract only.

A capture-free pattern with simple loops asks the backtracker first behind a match, on credit (`_lf_sbt_first`, `_lf_try_sbt`; one attempt close by where a start plan is next): it is ahead of the table on tokens of some length and 5-12 % behind it on number tokens of one to four bytes. `count()` skips the reverse walk where no match can be empty (`_LFWalk.starts`). Where matches lie close together `count()` leaves the lane for `count_walk` (`counting.mojo`): an automaton without a dead state, made from the leftmost-first DFA, whose marked transitions are the matches; every match earns it bytes ahead, and without credit it goes back. Where a walk may read any distance behind its match (`"[^"]*"|\S+`: `looks_ahead`, ahead.mojo) every list verb and `iter()` may go over to `Ahead`, which notes the (state, position) pairs that no match came from, so that no later walk goes past one. It is asked for one match after 32 of them (`count()`, which takes its matches from it in bulk, after 8), then ever more seldom, and stays only where it reads far: tokenizers that need none of it pay up to 14 %. Until it stays it steps a table through gaps that the lane crosses with one scan, so it goes no further for a match than it has waited for (`AHEAD_REACH`, `AHEAD_LATER`): without that bound `count()` over one letter per kilobyte took 50 times as long. Its marks take at most the memory of the text, a byte per place for up to 8 states. A loop of `search(text, m.end)` stays quadratic there. `_count_near` (bytes per match) is measured per kind of start: raise it only with the sweep over match distances.

**Start plans** (`fingerprint.mojo`, `gap.mojo`, chosen by `_start_plans`) stand in front of the search lane of a pattern without a literal prefix, and of the backtracker for patterns no table runs, and take nothing from it. `_plan_lane` returns (-2, p) "go on from p", (-3, p) "a match begins at p, make the attempt", or the answer; `GapAt.credit` bounds what a plan may cost in table steps. A skipped byte earns what the lane behind the plan would have paid for it: a quarter of a step where that lane skips it too (a pivot, `(?m)^`: `_plan_hop_shift`; under `(?m)^` what eight attempts at the next lines cost decides before the plan gives up, `_line_rate`), or a plan stays on in a text that it does not help; a match found through a plan costs it too where the classic table is as fast between close matches (`[a-z]+\d+` over a log); a plan that spent it is asked again after a pause (`GapAt.pause` / `on`, `GAP_WAIT`), never at once, and `PLAN_MIN_REST` keeps short texts away from it. Where the lane is a scan for the first bytes and an attempt at each (`_plan_stops_often`) the least rest is what holds `PLAN_STOPS` of those bytes, 64 to 256: no less, the start masks read windows of 64. A pattern with a scan for its one first byte has a gap plan behind that lane's own first attempts (`_plan_late`), and only for an anchor `PLAN_BYTE_GAIN` times as rare: in front of them it cost dense JSON 27 %; and only from `PLAN_BYTE_STATES` states on, because the analysis costs every short pattern 5 M compiler blocks (measure test_quantifiers, not one program with one pattern). The second best anchor is a whole plan (`GapPlans.other`); it is asked for behind the first place that the best one names, never before it, because a text without the best one is then read twice (`[\w.]+@[\w.]+\.\w+` over prose: 4 times as long): `GapAt.turn` goes over to it where attempts keep failing. Every way round the loop of `_gap_candidate` has to be charged: an anchor that no start fits was free, and a text full of them took twice as long. The lane in front of a late plan keeps its own questions: without `_part` a log line that lacks the part took 2 to 2.7 times as long in 700 bytes, and where the slots are filled the plan comes after LF_FAIL_ALLOWANCE and not after the smaller allowance of the spans (a search with its match behind three quotes: 64 -> 392 ns). `_part` and the plan write to the same `GapAt.anchor` and `.lo`: reset them between the two, or starts are lost and bytes behind the text are read. An anchor may be an alternation (`.{0,2}(?:Tom|Finn)`), and between its bound and itself the first offsets' byte sets look for the starts (`_gap_fp`). The lazy leftmost-first lane asks the plans too (`_llf_try`, `_tries_first`). `fingerprint_cost` says what a fingerprint comes to: a common first byte is one where the check of the offsets behind it says enough. `bits_prob` takes the bytes from 0x80 up for text of a script: half trail bytes, few lead bytes. With the ranks of a mixed corpus `[А-Я]` counted as rare in Russian text. Where one test for all the branches of an alternation lets more than `FP_APART` through (`\bint\b|\bfloat\b|\bstr\b|\bbool\b`), they are tested in up to eight groups, a bit each (`Fingerprint.buckets`): without that the pattern has no plan and steps its table over every byte, 5 to 30 times as slow over prose. Few arena rows show it; measure alternations of short words that no list lane takes. Start masks (`bit_starts.mojo`, `_use_bits`) are the plan where offsets say little because the parts have no fixed place (`\d{1,3}(?:\.\d{1,3}){3}`, `[a-z]+://`): the pattern's byte sets as masks of 64 bytes, the NFA walked backwards over them, 48 starts at a time. Behind a fingerprint they take over where its candidates lie closer than a failed attempt costs (`2 * cost`; `BIT_NEAR` behind a match), and for `BIT_REST` bytes without a candidate at most: they read a byte in ten times what a memchr takes, and without that bound one pair of near candidates cost a scan of the rest of the text (`\d{1,2}:\d{2} ?[ap]m` over prose: 6 times). Never for branches of fixed parts (`BitPlan.fixed`; `[cgt]gggtaaa|tttaccc[acg]` over DNA: 9 times). Measure a change here over prose, logs, CSV, DNA and texts with candidates in clusters. `_ask_required` comes before their first use. `_fp_run` tests its rarest offset alone only while the text lacks it (`FP_LEAD_REST`), except where that takes one compare (a byte, a range, a letter in either case): it is the first one of the whole test. A `Fingerprint` is data without pointers: `_fp_short`, `_fp_far` and `_fp_check_end` read it at run time and exist once per program, and only the block loop `_fp_run` is compiled per plan, because a data-driven one took 1.2 to 2 times as long. An attempt in front of a plan needs what `_ask` looks for within `NEAR_REQUIRED` bytes: an attempt may walk to the end for it. From `ASK_WHOLE` (8192) bytes on `_ask` looks at no more than those, because the plan's scan is as long as its own, and the plan asks for the rest when it stops paying (`_ask_required`). Where those bytes show the plan's lead byte and not what is asked for (`fp_lead_in`), `_ask_long` asks to the end after all: the plan would stop all the way. What was found may be a part of the literal, or its rarest byte: a start reckoned from it (`_must_back`) goes back by the rest of the literal too. `GapAt.known` is where the thing was seen last; behind a match it is asked for again only past that place (`_ask_again`). A `mut GapAt` argument of an out-of-line function is copied in and out (15 ns a call, with store-forward stalls): pass `Pointer[GapAt, _]`. A new plan must pay its candidates and the bytes walked at them from the credit. A leftmost-first walk that is back in its start state can still have a match alive (`\w+(?:\.\w+)*@`): the floor of the reverse walk is the first candidate, never the last restart.

**End plan** (`end_anchor.mojo`): a pattern whose every match leaves through one `$` is tried from the end of the input or of each line. `build_end_plan` refuses by default what the reverse automaton does not know, and it is off where a literal scan serves the pattern.

**Set lanes** (`set_engine.mojo`; ARCHITECTURE.md, "The engines of a set"): the literal index (`set_index.mojo`), the automata (`set_dfa.mojo`) and Rose (`set_rose.mojo`) are DATA: one string literal per set, read by walkers that know no pattern at compile time. A set costs its tables, not code. What an estimate decides (`_NS_TEDDY`, `_NS_GRAM`, `_NS_CAND`, `ROSE_RATE`) is measured nanoseconds; change one only with the sweep over text kinds, not with one haystack. A gram has 4 bytes, or 5 (`LONG_GRAM`) where literals share common syllables: letters that go together stand together, which the byte frequencies do not know (`_gram_cost`, factor 50). A verb that may stop early gives every lane a stretch of the input in turn (`_take_turns`): a lane that cannot be stopped halfway is run on heads that grow by a factor of four, never by a constant, or the scan is quadratic (which shows at tens of MB, not at 128 KB). A literal filter in front of a gate that may stop hands over its first four candidates by themselves (`IndexCursor.eager`), or a dense text pays for some hundred candidates before the first report.

**Lazy DFA** (`lazy_lf.mojo`, `LazyLF`) — for patterns that blow the comptime state cap or are too wide for any table. One struct is all of it: ordered-list states interned at runtime (sorted sets under `whole`, for `match()`), transitions per byte class stored as row byte offsets with MATCH/START tags (`LLF_*`), a reverse set DFA for the start. An anchor that one byte on each side decides stays in the state, at its place in the order, until the next byte (`_ctx_of`, `_holds`); the end of the input is a byte class, and a match that such an anchor ends is reported on the byte behind it (`LLK_BEFORE`). At `LLF_STATE_CAP` (16384) states the cache is cleared and the walk goes on; after `LLF_MIN_CLEARS` (3) clears with fewer than `LLF_MIN_BYTES_PER_STATE` (10) bytes per state built it raises `EngineGaveUp.llf_state_cap`, and the caller re-runs on the Pike VM. `LazyLF.ensure_init` is the first search of every fresh `Regex` on that lane: keep it proportional to the NFA (hash tables start at 256 slots; edges are chains, not lists of lists). `Rests` is what `accel` is to the compile-time tables: where four bytes have not moved the walk, it scans for the next byte that leaves the state, with a bitmap that is the union of the classes that do. Not in an automaton with anchors (`_use_look`): the test alone cost 96 keys behind `\b` 17 %. It starts `REST_WAIT` (64) bytes into a walk, and a scan costs `REST_COST` (24) bytes of its credit: with 16 the runs just above that broke even on paper and lost 1.4x in time. The list verbs of that lane have `QuietNotes`, which is to it what `Ahead` is to the tables: once a verb's walks have read 4 KB in vain behind their matches, each notes its state every 256 bytes and ends where an earlier one came by in the same state (`(?:a[^;]*;){1,200}x|\w` was quadratic). To fuzz it, build a package with `NOTE_STEP` = 4, `NOTE_NEAR` = 64, `NOTE_FAR` = 16 and `NOTE_FROM` = 0. An empty `List` in the frame of a search costs 8 ns: it is an address until it is needed. A place holds `NOTE_WAYS` (8) states; where `NOTE_MISSES` walks in a row meet no note the notes go, for four times as long each time: to ask cuts the scans of `Rests` in pieces of 256 bytes.

**Set confirms** (`set_prefilter.mojo`) — a widened pattern's report is a candidate: `_live_ends` drops the ends that the pattern's last zero-width state rules out (`_end_state`, `confirm_end_holds`) before any start is looked for, then `confirm_span` tries the starts. The `try_` verbs run the same code with `limited` set (comptime) and a step counter at `steps_addr`, and confirm with `confirm_span_limited`: the heap walk with its memo stands in for the Pike VM there, because it counts its steps.

**Pike VM** (`executor.mojo`) — fallback for patterns where the specialized backtracker exhausts its budget (e.g. pathological patterns like `(a+)+`). Parallel NFA simulation: two lists of `(state_idx, slots)` pairs swap at each input byte. Capture positions are carried per-thread through SAVE states via `_add_state()`. A lookahead is answered from a table over all positions (`_look_build`) once its walks have made `LOOK_STEPS` steps per byte: one table per lookahead, nested ones included. Without it `\d(?=(?:\d{3})+(?!\d))` was quadratic.

**Specialized backtracker** (`backtrack.mojo`) — `_sbt_walk[pattern, state_idx, num_slots]` (entered through the `@always_inline` wrapper `_sbt_try_match`, which turns the caller's `slots` into the address the walk threads through its calls — a `mut Array` argument of an out-of-line function travels by value) is specialized per NFA state via comptime parameters (the pattern string — not a printed NFA — names each instantiation, and everything the walk knows about its state at compile time comes from that state's 296-byte record of the per-state plan, `_SbtSt[pattern, i].info` — see `sbt_state_plan` and the operand rule under "Comptime cost rules"). Each state becomes a distinct function instantiation whose body is an exhaustive `comptime match` over the state kind (behind two `comptime guard`s: an absent out, and the counted-repetition rewrite), so every branch belonging to the other kinds is eliminated and what remains is straight-line code for that one state with its fields baked in — no runtime dispatch on state kind. The leaf primitives (`_sbt_bitmap_check`, `_sbt_check_anchor`, case folding) are `@always_inline` and fold into that code, and the acyclic parts of the call graph are small and terminating, so chains inline aggressively.

It is **not** flattened into a single function, and `_sbt_walk` itself is deliberately not `@always_inline`. A cyclic SPLIT can reach its own instantiation, so the general-SPLIT branch is real recursion: that is why `SBT_STACK_BUDGET` (4 MiB) exists as a *stack* bound distinct from `SBT_BUDGET`. The stack bound counts **bytes**, not calls — the walk compares the stack pointer against a floor that is the higher of `sp - SBT_STACK_BUDGET` at `_sbt_run` entry and `stack_low + SBT_STACK_RESERVE`, the latter read from the platform (`pthread_get_stackaddr_np` on macOS, `pthread_getattr_np` on Linux) once per `Regex` and re-asked only when the stack pointer leaves the cached range — because a frame measures ~120 B in a release build and 600-1500 B under `-D ASSERT=all`, so no call count is safe in both, and a purely relative floor says nothing about what the caller already spent. Two cyclic shapes are never recursion — a greedy or lazy SPLIT whose body is a single ANY/CHAR/CHARSET looping straight back compiles to iteration (`is_simple_loop` / `is_simple_lazy`) — and `sbt_depth_plan` looks for a cycle in the *specialized call graph* (which models those rewrites) to decide whether any guard is needed at all, plus whether the general-SPLIT states cut every cycle so the check can stay in that one branch.

What the next byte decides is decided once, at compile time (`choices.mojo`, `sbt_choices`): for every state the bytes at which a walk from it can still lead to a match, in a walk pinned to an end and in one that is not. Where the sets of a general SPLIT's two ways do not meet (`CH_EXCL_*`), at most one of them is taken and there is no way back to keep. Three rewrites follow. An alternation's arms are walked up to the state where they meet (`SbtChoices.join`), and what is behind it once, not once per arm. Where the sets do meet, but each arm has one way to that state (`CH_TRIES`, `(?:(\d+)h)?(?:(\d+)m)?`), a free walk is a loop over the two arms with one call of what is behind them: three such parts in a row were three calls or eight copies. A loop whose body has one way through, and an exit the body's first byte rules out, is a loop (`CH_LOOP`, `_sbt_general_loop`): each pass is a walk of the body that ends at the loop's own SPLIT (`_sbt_walk`'s `stop`), so `(ab)+` and `(?:([a-z]+)=(\d+);)*` need no recursion, no stack guard and no memo row. Two more facts hold only in a walk pinned to an end: `CH_PIN_LOOP`, a loop whose exit may fail behind any pass without the pin (`(?:(a)|b)+\b`, `(?:(a)|b)+?`), which has a stack guard in the search walk and none in the pinned one (`SbtDepthPlan.pinned_guard`), and `CH_OWN_PINNED`, a single-byte loop whose bytes only its own body would take again (`(?:(\d+)|;)+`; `CH_OWN_SEARCH` where that holds without the pin). An alternation of `SBT_ARMS_MIN` (4) or more single bytes, in groups or not, reads its arm from a table (`_sbt_byte_arms`). A SAVE that no open decision lies in front of writes its slot for good (`CH_COMMIT`), and `_sbt_try_match` clears the slots of a failed attempt. The same sets are the first-byte tests of the arms and the giveback mode of every single-byte loop. Under the memo a walk still marks what failed, the passes of a loop included. The budget is charged per state but asked only at the SPLITs, and the stack guard sits only in those that lie on a cycle. A walk that the pattern bounds (`walk_is_free`) needs no budget: pinned to an end it has no test of one, in a search only its loops ask (`SbtInfo.free`, `.spares`), and it still counts its steps, because the lanes charge failed attempts for them. A straight chain of byte states, SAVEs between them or not, asks once whether the input is long enough (`sbt_chains`, `SbtInfo.room`), at its head in a pinned walk and under `^`, behind its first byte in any other search, where most attempts fail at that byte (`SbtInfo.asks`). Every state that can be entered from anywhere else has to be a head of its own (`meets`), the one behind a long fixed run included, or it reads past the input. A slot that every match writes once (`SbtInfo.fresh`) is stored without the old value being kept. A choice inside a loop is not a reason to leave the inlined walk: a call per pass (memo rows and stack floor set up behind the first loop that calls itself) took `(?:([a-z])|(\d)|[=;&])+` from 31 to 106 ns, so a walk is either free or has everything set up at its start.

A counted repetition (`x{n,m}`) whose body is a single ANY/CHAR/CHARSET gets the same treatment one level up: `_sbt_counted_shape` (`backtrack.mojo`) recognises the required-copies + star-loop / `?`-ladder chain `_build_repetition` emits and compiles it to one bounded loop, so `a{1,2000}` costs one instantiation and one frame instead of ~4000 and 2000. The NFA keeps the expansion for the DFA lanes. Two exclusions matter: fixed chains (`hi == lo`) are already tail calls and are not counted loops, and NFAs where `_sbt_needs_depth_guard` is true are refused outright — the counted loop's exit call is not in tail position, and trading free frames for real ones inside a walk that recurses per input byte overflows the stack.

A single-byte loop steps a byte at a time for its first `SBT_LOOP_NEAR` (16) bytes, then scans, and hands back, a vector at a time (`_sbt_greedy_loop`; `_sbt_eat_run` and `_sbt_exit_before` are out of line, because inlined their constants and spills were paid by every short run). A giveback scan asks for the exit's first two bytes at once where the second set is small (`_sbt_second`, at most `SBT_SECOND_MAX`, 16 bytes): `(?!.*TODO)` stopped at every `T`. A run that long is also looked up and recorded in the walk's `SbtLoopMemo`: one row per loop (`SbtLoopMemo[rows]`, as many as the pattern has such loops) saying which exits of the run fail and which one succeeds, a fact about positions that every later attempt of the same search, every iteration around the loop and every start `confirm_span` tries may use. It is what makes `(?=.*x)a`, `(\w+)=([^;]*);|(\d)!` and `a.*b.*c` linear on inputs that miss. Loops whose exit cannot fail get no row (`_sbt_loop_remembers`). Where the way on reads one group, captured in front of the loop, the last loop that takes most bytes has a pair of rows for each of a few texts of the group (`_sbt_text_row`: `<(\w+)>.*?</\1>`). The search loops read the rows too: when a lookahead that every match starts with begins with such a loop and no exit of its run holds, no start inside the run is tried (`sbt_look_rows`, `sbt_look_skip`, `Regex._bt_failed`). Behind `(?m)^` a failed attempt goes on to the next line that has a byte of each rare set the lookaheads ask for (`line_needs`, choices.mojo; `_line_with`). Patterns with a general loop have a second bound: the failed attempts of one search add up their steps (`SBT_WALK_STEPS` per byte), and past that the search goes on with the (state, position) memo, or on the Pike VM, although no single attempt spent its budget.

A long fixed run is a loop of its own kind (the run branch of `_sbt_walk`, `SbtInfo.run_len` / `run_kind`): consuming states at consecutive indices, each the next one's `out1`, none after the first a counted chain's head. 16 or more CHAR states are compared as bytes (eight at a time; `SBT_RUN_MIN`), 16 or more states with at most three different classes among them a vector at a time, each lane against its byte or its class (`SBT_RUN_LANES`, `_sbt_lanes_differ`; `HAS_FAST_BYTE_SHUFFLE` targets), 32 or more others by one loop over a set per position or over the one class (`SBT_RUN_MIN_SETS`), and the state after the run is called in tail position with the budget charged what the chain charged. Shorter runs keep one instantiation per state. This is a compile-time measure first — LLVM's cost for the inlined chain grows faster than its length (28 s for `a{400}`; `a{1000}` did not finish) — and the byte compare is also 10-50 % faster than the chain, while the class loop is 0.7-0.9x the chain on a run that matches and 1.05-1.3x on one that fails late (four layouts), hence the thresholds.

**Short calls.** What the pattern says about the whole input is asked before anything else. Where fewer bytes are left than the shortest match that takes any (`shortest_nonempty`, `_only_empty`: `(?:A+){200}|`), the empty match there is the answer without a walk. A pattern with a literal prefix and a match of unbounded length (`(?s)foo.*bar`) asks for the required byte, or the literal it is part of, behind the prefix that was found. A byte with one other always behind it or in front of it counts as the pair there (`bytes_in_front`): `<(\w+)>.*?</\1>` asks for `</`, not for the `>` of every other line of code. A lazy loop over one class steps its first `SBT_LAZY_NEAR` (4) bytes one at a time before it scans (`_sbt_lazy_next`; again behind every exit that failed: with the scan's end as the new bound `(.*?)\s*$` stepped over the rest of the text, 1.6 times): `<(.+?)>` on a tag of ten bytes went from 16 to 13 ns; with 8 instead of 4 a bold text of 12 to 22 bytes took a quarter more. The class runs ask `_ask` only in texts of 64 to `PLAN_ASKS_FIRST` bytes unless they end in a literal (`_run_absent`), and `iter()` does not ask for them: a start that is not a constant cost it 1.7 ns a match. The UTF-8 kernel of the class runs reads a text of less than a vector once (`load_short`) and answers from that mask. `match_lengths` (choices.mojo) gives the fewest and the most bytes a match takes: `match()` tests both, a search the fewest, and the list loops ask for the fewest again behind every match: what the lanes set up for a next match that cannot be there was a third of a `count` over one line. `^...$` (`_whole_input`) makes every search verb a `match()`, `^` alone (`_one_match`) every list verb and `iter()` one search. `match()` of a small table-lane pattern (`_short_walk`: capture-free without a general loop, at most `SHORT_WALK_STATES`) runs on the backtracker's code while the input has at most `SHORT_WALK_BYTES` (256) bytes, if at most one way on can lead to a match at every byte (`SbtChoices.one_way`), or if one short counted loop is all that stays open (`one_loop`; then `SHORT_WALK_BUDGET` steps, and the table after that): a table step waits for the load of the last one, a predicted branch does not. A pattern that begins with a group of which one arm is `^` (`(?:^|/)x`) searches as one attempt at 0 and then as the pattern without the arm (`Regex._mid`: the pattern behind the library's own verb `(*-^)`, which has `_start_arm`, nfa.mojo, drop the arm): a test that wants to reach a lane with such a pattern writes the arm as `(?:^)`, or pins `_mid`. It is left out where the arm hides nothing: with an end plan, with a literal inside that the search starts from anyway (`(?:^|[^a-z])if(?:[^a-z]|$)` lost up to 4x), and where a start plan would give way to hops over one common byte (`(?:^|;)\s*(\w+)=` over code: 15 times). In a text of more than `NEAR_ASK_FIRST` bytes an attempt without a bound comes behind the question for the required byte.

**Streaming** (`stream.mojo`) — `RegexStream[pattern]` is `spans()` over text in pieces. It owns its tables (the leftmost-first and reverse DFAs of the search verbs, built whatever lane `Regex` picks) and its walk loop, so `Regex` pays nothing for it. The text kept between writes starts where a third table, the reverse DFA of the pattern's PREFIXES (`_prefix_nfa`), says a match could still begin; "the walk is back in its start state" is NOT that answer (`a*b` sits in its start state behind every `a`). New NFA state or anchor kinds are refused by default (`_stream_refusal`). `tools/stream_oracle.py` fuzzes it against Python over random cuts.

### 5. Result (`result.mojo`)
`MatchResult` stores capture-group offsets in `slots: Array[Int, num_slots]` (`num_slots = 2 * group_count`), pairs of `[start, end]` byte offsets for groups 1..N — a stack value, not a heap allocation. Group 0 (the full match) lives in `start`/`end` on the struct itself, not in `slots`. `group_str(input, n)` slices the input using the group's slot offsets and returns a `StringSpan` of the input's origin (as `findall`, `findall_groups`, `split` and `groupdict` do): a view, which the compiler refuses to read after the input was changed or moved (`test/compile_fail/view_after_change.mojo`).

## Mojo-specific patterns in this codebase

- `match` is a reserved keyword — the result type lives in `result.mojo`, not `match.mojo`.
- Types with `List` fields are not `ImplicitlyCopyable`. Access fields directly (`list[i].field`) rather than copying the whole struct (`var x = list[i]`) or use `ref x = list[i]`.
- `ord()` returns `Int`, not `UInt8`. Use `Int` throughout when comparing bytes from `String.as_bytes()`.
- `UInt8(1) << bit_idx` requires `bit_idx: UInt8` — explicit cast needed.
- After transferring a field with `^` in a `mut self` method, reinitialize the field before the method returns or the struct will be partially uninitialized.
- Structs need the explicit `Movable` trait to use the `^` transfer operator.
- **Never use `String[byte=a:b]` slicing** — it has poor performance. Always fetch a byte span first with `input.as_bytes()` and slice that. A verb that hands back text cut out of its input returns `text_of(span[a:b])` (`result.mojo`), a `StringSpan` of the input's origin, as Rust returns `&str`, never a `String`. Where a String is built (`replace` with no match, group names) use `string_of(span[a:b])` (`String(unsafe_uninit_length=)` and one `unsafe_memcpy`: 10 to 70 ns less than `String(StringSpan(...))` between 24 bytes and 4 KB), and to append a span to a String use `out += StringSpan(unsafe_from_utf8=span[a:b])` — no temporary String. On Mojo 1.3.0 `String(unsafe_from_utf8=span)` itself measured 1.5-1.8x slower than the `StringSpan` spelling (they were equal on 1.1.0).
- **`String +=` of a piece is a call: 4 ns up to 16 bytes, 13 ns at 30 to 60.** In a loop write to a `Sheet` (template.mojo), which has the buffer's pointer at hand and copies pieces of up to 512 bytes in 32-byte stores, and `take()` the String at the end. A short output is copied out eight bytes at a time: a wider load waits for the stores of the pieces.
- **A slice whose bounds the library has worked out is `span_cut(s, a, b)`** (raw.mojo), not `s[a:b]`: the operator tests its bounds in release builds, and the text of its complaint brings the formatting of numbers and strings into every program, 2900 of the 15300 lines of optimised IR of a one-search program. Where the bounds come from a caller (`MatchResult.group_str`) the operator stays.
- **What an iterator does per step goes into the caller's loop only for the token
  lane** (`MatchIter._advance`: `_turn` there, `_turn_apart` elsewhere): its
  numbers stay in registers that way, and a wide alternation on the backtracker
  took 1.22 times as long.
- **A branch in front of a returned position wants `likely`.** `if byte == c: return pos + 1` / `return -1` becomes a select, and everything that goes on from the match's end then waits for that byte's load (a findall of `\[(.*?)\]` took 20.4 ns per match instead of 17.5, with 4 % fewer instructions). `likely(...)` keeps the branch, which the predictor gets right.
- **Read a short input with loads that stay inside it.** A 64-byte masked load over a 23-byte String reads no byte it should not, but it overlaps the stores around the String (inline Strings live on the stack) and waits for them: 10 ns per call. `load_short` (simd_scan.mojo) reads n >= 8 bytes as two overlapping loads of the widest 8, 16 or 32 bytes that fit.
- **One call site or two decides whether `_sbt_walk` is inlined into the lane's loop.** A second one takes it out of line for both: 2.5-4 ns per attempt. `_near_list` leaves the attempts in place out of the list verbs where the lane's first attempt is the same one, and a start plan returns the position and lets the lane's own call site make the attempt. The same holds for the sink `f` of `_each_match`: a second call of it cost 30 % on short rows, so a new way to a match sets `rng` and goes on to the one call there is.
- **Never test "any lane" with `reduce_min()` / `reduce_max()`; use `any_zero_lane` / `any_nonzero_lane`** (simd_scan.mojo). Since Mojo 1.3 those reductions are a rotate-and-min tree over the full vector, which only AArch64 folds back into one instruction (`uminv`); x86 emits six cross-lane shuffles per test at 64 lanes. The helpers keep the reduction on NEON and use a lane compare + `reduce_or()` elsewhere. It cost the 2 KB email `search` row 20-24 ns of ~117 (12 tests per call) and the Teddy skip loop 10%.
- **A `mut` argument of up to 256 bytes goes by value**: every out-of-line
  function that takes one is passed its fields and hands them back, changed or
  not. From 264 bytes on it is an address (Mojo 1.3.0). A `Regex` that lost a
  big field became 10 ns slower per search that way; `FarLF.room` keeps it big.
- **A `List` in a search's frame that may have been given a buffer costs 8 to
  14 ns a search**: it has to be freed, whatever the search did. What a
  search only sometimes needs is an address and a length until then (`SbtMemo`,
  fallback.mojo), with a destructor that is one test.
- **A byte loop with three ways out**: write the last test as a flag
  (`var more = True` ... `more = False; break`), not as a second look at the same
  compare behind the loop. LLVM threads the jump through a phi of constants; the
  compare it evaluates again, for 5 instructions a pass on
  `(\w+)@(\w+)\.(\w+)`. And bound the loop by `min(limit, pos + N)`, not by a
  second counter.
- **A class scan has three forms** (`class_masks`): `shufti` for a set in at
  most eight high nibbles, `outside` for one whose complement is (the end of a
  `\w+`: the same two shuffles, the answer turned round), `truffle` (three
  shuffles and a select) for the rest.
- **The order of the loads counts in a scan of two offsets.** The two loads of a
  vector side by side (`a[0] b[0] a[1] b[1] ...`), not the four of the first byte
  and then the four of the second: 0.73 of the time over 256 KB, from the same
  instructions (AVX-512, `_rare_scan`; AVX2 1.03).
- **Which block is loaded next must not be a conditional move on bits of the last one.** `next = max(base + 63, pos)`, with `pos` the end of the last match, becomes a `cmov`, and every load then waits 30 to 40 cycles for that match: `[A-Z]\w+` over prose took 1.6 times as long with FEWER instructions, and it looked like the branch predictor. `likely` does not keep that branch; `_guessed` (tokens.mojo), an empty asm on one of the two ways, does. Put it on the way that is not the first block: it hides constants.
- **A compare that two byte sets share must not live across a branch**: AVX2 has no register for 64 bits of booleans, and LLVM takes the vector apart lane by lane (60 `vpextrb`). Make all masks first, then branch.
- **An iterator's state stays in registers only as long as no field has its address taken.** What only a slow lane needs goes behind one word (`_LateRest`), made when that lane is asked.
- **Assigning the only field of a struct from outside destroys the old value first** (`self._late._at = x` freed what `_at` pointed to): use a `mut self` method. And a stack address passed as an `Int` to an out-of-line function is lost to `tail call`: pass a `Pointer`. `mojo build --sanitize address` finds both in a minute.
- **A shift by a number from the pattern needs a test** (`_after`, tokens.mojo): `at << 70` is poison in LLVM, not 0. `[a-c]{70,}|\d` lost matches and gained false ones by it, and `-D ASSERT=all` says nothing. The same for `Int(x / p)` at compile time with a `p` that can be 0: `Int` of infinity does not compile, and no pattern of the suite or the oracles begins with a byte of probability 0 (`[\x01\x02]a`).
- **State and node kinds are enums; dispatch on them with `match`.** `NFAStateKind` (nfa.mojo) and `ASTNodeKind` (ast.mojo) are Mojo 1.3 `enum`s, and a chain whose every arm tests the kind is a `match` (or `comptime match`). Leave exhaustive matches without a `case _`: the compiler then warns when a new kind is not handled, and it warns about an unreachable `case _` too. `match` evaluates its subject once — `match nfa.states[i].kind:` is one List read where an `if`/`elif` chain on the same expression re-reads it per arm. Measured in the comptime interpreter: a `match` arm or an `Int` compare is ~free, an enum `==`/`!=` is ~3-4 us, so prefer `match` or `kind.is_consuming()` in per-state loops. The library's enums define `__eq__` as a compare of ordinals (`ordinal`, raw.mojo), and `code()` is the ordinal: a derived `==` is a function that matches both sides, and an arm per case in `code()` is compiled into every program; either way it is noise beside a List element read (35-70 us). At runtime the two spellings compile to the same jump table. SIMD-lane passes take `kind.code()`. `match` is for the interpreter's clock, not for the compiler's: every alternative of a `match` arm is 40 to 45 lines of IR in front of the inliner, `k == Kind.x` 5 to 8. An arm that lists more than about four kinds is a `==` chain, or a question of the enum (`is_word_kind()`), and one that decides whether a pattern may take a lane refuses the kinds that it does not name (`sbt_memo_ok`, `lazy_eligible`). The accept kind is declared ``case `match` `` and used as plain `.match`.
- **Anchors are two enums** (ast.mojo). `AstAnchor` is the parser's (`bol`, `eol`, `word_boundary`, `not_word_boundary`, plus the AST-only `bos`/`eos` for `\A` and `\z`); `AnchorKind` is what the NFA and every engine see (`none`, `bol`, `eol`, `word_boundary`, `not_word_boundary`, `bol_multiline`, `eol_multiline`, the word edges `word_start`, `word_end`, `word_start_half`, `word_end_half`, and those that only the backtracker, the heap walk and the Pike VM run: `bol_crlf` / `eol_crlf` for CRLF mode, and a `_u` form of each of the six word kinds for `(*UCP)`, whose state names its word set in `charset_index`). When a word kind holds is one truth table over (word before, word after), `kind.word_table()`. The anchor arm of `_build_fragment` is the one place they meet, so "no engine ever sees `bos`/`eos`" is a type fact. Use `match` (or `is_bol_kind()` / `is_eol_kind()` / `is_word_kind()`) in the per-member closures, and `kind.code()` (`none` = -1, `bol` = 0 … `word_end_half_u` = 17) where an anchor is a bit index (`1 << AnchorKind.eol.code()`).
- **Small Int-coded modes are enums too**: `SbtGiveback` (backtrack.mojo), `WbMode` (static_dfa.mojo), `AccelKind` (simd_kernels.mojo). An enum comptime parameter of an out-of-line function prints into the symbol as its ordinal, exactly like the Int it replaced.
- **A `union` fits where a tagged record is pushed and popped whole**: `_HbtFrame` (executor.mojo) is one List element per heap-backtracker frame where there used to be a (tag, a, b) triple of Ints — 24 bytes either way, but one append and one pop per frame, which measured 2.2-2.6x faster on push/pop-heavy walks. Do not reach for a union for `NFAState`, `ASTNode` or the `valid`/`ok` comptime structs: their fields are read flat by interpreted walks and SIMD-column passes, and a pattern test cannot be combined with `and` in a `comptime if`.
- **`comptime guard cond else: return ...` does not elaborate what follows it** when the guard fails, and its condition short-circuits `and` like `comptime if` does. `_sbt_walk` leans on both.
- **Conditional-type refinement replaces `rebind` only for single-conjunct conditions**: a field typed `X if c else NoneType` reads as `X` inside `comptime if c` (and when `c` is one conjunct of the branch condition), but not when `c` is itself a short-circuit `and` — which is why `_dfa`, `_dfa_nfa` and `_llf` keep their casts.
- **Engines give up with a typed error**: `raise EngineGaveUp.sbt_budget` under a `raises EngineGaveUp` signature (fallback.mojo), never a string `Error`. A `try` that mixes it with `Error`-raising calls unifies to `Error`; use `except EngineGaveUp as e:` first when the case matters.
- **Use `elif`/`else` with `comptime if` for exclusive branches** — when a `comptime if` is followed by another `comptime if` testing a mutually exclusive condition (e.g. `comptime if X:` … `comptime if not X:`), use `elif` or `else` instead. The successive branches are still evaluated at compile time. Only use separate `comptime if` blocks when the conditions are truly independent.


## Search verbs

Every list verb, `replace` and `split` is one loop, `Regex._each_match`, with a
small sink per verb; a new verb is a new sink, not a new loop. The loop owns the
`_LFWalk` (its `speculate` latch must survive from match to match, in
`Regex.iter()` too), the empty-match rules (Rust's: an empty match where the
last one ended is dropped, and after one at `p` the search goes on at `p + 1`;
`_skip_empty`, nothing for a pattern that cannot match empty) and the hand-over
when an engine gives up. In UTF-8 mode an empty match inside a character is
none (`Regex._refused`, `inside_char`; the caller's own start excepted), while
a non-empty one may begin at any byte: a part in `(?-u:...)` can take half a
character (`NFA.byte_part`, and the comptime `ScanStep` made from it, which
says how far a verb steps past a failed start). Verbs take a `String` or a `Span[Byte]`, and `pos` /
`endpos` where the bytes before `pos` stay visible to `^`, `\b` and lookbehind.

`iter[captures=False]()` gives matches that have a span and a text and no
groups, and `split_iter()` the pieces of `split()` without a list. A comparison
with an engine that reports spans uses the first.

## Tests must earn their keep

Be **extremely intentional** about adding tests. The suite is compile-bound:
the bill is **distinct comptime `Regex[...]` instantiations** (~680 across
`test/`), not test-function count. Files elaborate in parallel, so the suite's
wall clock is the slowest single file. The UTF-8 property patterns are the
heaviest single elaborations (a lone `(?u)\p{L}+` is ~10 s), which
is why they are sharded across `test_utf8_props_*.mojo` — when adding a
heavyweight pattern, put it in the shard (or new file) that keeps the
slowest file from growing, and check `.test_cache/results.json` for the
current per-file durations.

- **One purpose per test, covered nowhere else.** If an existing test already
  asserts the same thing on the same pattern, verb, and input, extend it rather
  than adding a sibling. A test whose assertions, patterns and
  (pattern, verb, input) triples are all a subset of another test's is dead
  weight and should be deleted.
- **Reuse a pattern the file already instantiates.** A test that reuses an
  existing `Regex[...]` is nearly free; one that introduces a new pattern adds
  a full comptime elaboration to that file's critical path.
- **A lane test MUST assert the lane it resolved to.** Engine selection is a
  silent comptime function of the pattern string with no runtime override, so a
  test can drift onto a different engine and keep passing — it just quietly
  stops testing what its filename claims. Pin with `_strategy.use_*`,
  `_use_lf_dfa`, `_one_walk`, `_use_dfa_span`, `_SHENG_CAP`,
  `accel.nib_states`, or the engine's own runtime state (`clear_count`).
- **Pin exclusively, never with a disjunction.**
  `assert_true(use_teddy or use_eager_dfa)` passes on either arm and therefore
  cannot catch a lane change. Use `comptime if HAS_FAST_BYTE_SHUFFLE:` with the
  positive pin plus the matching `assert_false` for the lane that must NOT
  claim the pattern.
- **Verify the pattern actually reaches the lane before writing the test.** A
  pure literal alternation (`cat|dog`) is Teddy's on any shuffle target and
  Sheng never claims it; a small DFA is Sheng's, not the eager table's; most
  capture shapes are the backtracker's. Probe in `playground.mojo` first — do
  not assume from the filename.
- **A pattern for a DFA lane test must not be a class run.** `.*x`, `<.*?>`
  and `[a-z]+x` are; with a trailing `{1}` they are not.
- **`a|b` is one class** (`AST.one_class`), `(d|e)*` a loop over a class. A test
  that needs a SPLIT over single characters writes `a{1}|b`.
- **A new SIMD scan gets a line in `test/test_guard_pages.mojo`**, which holds
  texts against protected pages: neither ASSERT=all nor the oracles see a read
  just outside the input. Oracle profiles `run`, `lead`, `scan`, `ends`,
  `window`, `heads`, `words`, `lists`, `fields`, `ahead`, `tokens`, `arms`
  and `start` (a group in front of which one arm is `^`)
  (tools/regex_oracle.py) reach the class runs, the start plans, the end plan,
  the anchors behind windows, the fingerprints in Teddy's place (build a
  package with `PREFIX_NEAR` = 16 for those), the word lists, the literal
  lists, the start masks, the walk that looks ahead, the token lane (loops
  cut off by the window's edge, matches side by side) and loops over arms that
  the next byte tells apart (`CH_PIN_LOOP`, the table of arms); a profile counts as
  covering a lane only after it has found a bug put there on purpose; the walk
  of `count()` is reached by verb_oracle only with `COUNT_ASK` = 1 and both
  `COUNT_NEAR*` raised; run verb_oracle's `utf8` profile for every change to a
  UTF-8 lane. The oracles' texts are too short for the windows of
  `_first_match`: a wrong answer there (a required byte that only a lookahead
  asks for, in a text of more than 63 bytes) passed 18 batches.
  `test/test_first_match.mojo` has texts of up to 330 bytes against the Pike VM;
  take a new pattern there.
- **A lane that goes in front of others is measured on every arena case it
  takes**, not on a sample and not on the cases it was written for: `comptime
  if Regex[p]._TOK.ok: print(name)` over the patterns of cases.jsonl lists them
  in two minutes. 60 pairs written by hand and 16 oracle batches had passed
  while two of those cases took 90 and 160 times as long, and `count` of
  `(?m)^\s*#.*$` 400 times.
- **A differential sweep may already cover it.** The
  `_assert_pike_agreement`-style sweeps run every verb over LCG inputs at SIMD
  boundary lengths. A hand-written test beside one earns its keep only by
  pinning something the sweep cannot: a selection flag, a structural invariant,
  or an exact expected value rather than mere agreement with Pike.
- **An analysis relies on the parser's NFA and says so with an `assert`.**
  Every state that takes a byte or is epsilon has a valid `out1`, a MATCH is
  always reachable, a CHAR state holds a byte, a consuming state's set has a
  bitmap. A silent `return` for the opposite is code that no test can reach
  and that hides a bug; only analyses that are also called for an absent `out2`
  (`-1`) keep the guard. A guard that a caller "has already tested" may go only
  after every caller was read: Teddy patterns skip the length test of
  `_match_fits`.
- **`test/test_lane_edges.mojo`, `test/test_start_plans.mojo`,
  `test/test_plan_turns.mojo` and `test/test_start_arm.mojo`** take a new
  pattern for a way through a search lane in one line (`_sweep[p](pieces)`:
  all verbs against the Pike VM). Every line costs all verbs of a pattern:
  with 20 of them in one file `run_coverage.py` needed 9.6 GB to build it
  at -O0, so keep a file at about a dozen (two files that need 10 GB
  side by side kill the gate on a machine of 15 GB).
- **An analysis that claims something about every match** ("contains `foo`, at
  most three bytes in", "begins within the loop's run") is checked at run time,
  over random patterns, against `heapbt_match`: build the NFA with
  `_build_static_nfa`, call the analysis, compare. Ten thousand patterns take a
  second, a `Regex` one or two each. The profiles of the oracles had missed a
  gap plan that took a loop for granted and a required literal behind a
  conditional's loop.
- **A `SbtLoopMemo` needs a row for every loop of the walk that gets it**
  (`_loop_rows`, `_bt_loops`): `use_dfa` says that `match()` has a table, not
  that the searches do (`b(?:\B\d*){2,}c`). One row too few is a write behind
  the array, which only an ASSERT build of the right input shows.
- **Tests that call an engine directly** (`build_lf_dfa`, `_sbt_*`, the memo
  internals) bypass selection and cannot be mislabeled — they need no lane pin.

## Benchmarks must have matching tests

Every pattern in `bench/bench.mojo` must be exercised by a test that asserts
the bench's input actually matches (or doesn't match) as expected. Otherwise a
benchmark can silently time the no-match path and produce meaningless numbers.
When you add a new bench, add a corresponding test in
`test/test_bench_coverage.mojo` (or extend an existing test file if a test
already covers the same pattern + input + verb).

A row observes its result through a **copy** of the field it names —
`keep(Bool(r.matched))`, `keep(Int(r.end))` — never `keep(r.matched)`.
`keep` hides the address of its argument from the optimizer, and since Mojo
1.3 a field projection passed to it is a pointer into `r`, which pins the
whole `MatchResult`: the row then also times computing and storing `start`,
`end` and every capture slot (+0.3-0.4 ns on the sub-2 ns rows, the slot
copy on capture rows). On 1.1.0 the two spellings were the same.

Rows under ~20 ns/op are layout-sensitive and can flip by 1.5-2x with any
unrelated edit: the 28-byte Sheng loop runs about one cycle per byte slower
when it straddles a 64-byte line (`static_realworld_email` reads 8.6-9.3 ns
inside a line and 14.7-16.5 ns across one, from byte-identical instructions).
Do not read a change in those rows as a library change without checking the
loop's address.

Time two libraries only in short slices, back to back, one case per process, and
with a copy of the old binary as a control: whole-binary runs of 20 s gave
new/old = 1.16 and 0.83 for the same two binaries. Two tags of the arena can only
be compared if they were built from the same cases: `build.py` puts several into
one binary, and which ones changes a row (`doubled-word-short` read 28 and 48 ns
with 382 executed instructions both times). Compare packages built from a
commit, not from whatever the tree held then. Selection that asks a target
feature (`HAS_TABLE_64`: AVX-512 VBMI) is not seen on a machine without it:
three tests of test_literal_list failed on Sapphire Rapids for a round, and list
lanes were 2 to 4 times slower there; `--target-cpu sapphirerapids` or
`cascadelake` builds the other one. A scan over 256 KB has two speeds
that the process keeps (which pages it got in the second-level cache: 3.5 or
5.0 us for one text), and a memchr loop another two by its place in a 32-byte
window (1.4x): take minima over processes, and four paddings.

## Comptime cost rules

Compile time is comptime-interpreter time inside the `Regex[...]` field
block, plus elaboration of the runtime walkers; LLVM matters only on the
1M-IR-line files (`tools/COMPILE_PROFILING.md`). A cold build against the
package on Mojo 1.3.0 (Linux x86, 2026-12-23): an empty import 4 s, the first
pattern in a file ~5 s more, each further one ~0.25 s (`match`) to ~0.9 s
(`search`), wide NFAs excepted. Rules:

- **What the interpreter charges (Mojo 1.3.0, measured 2026-12-22 with
  one-op loops under `--elaboration-stats`; a loop iteration itself is
  ~1.5 us).** Raw pointer read or write, `p[unsafe_offset=i]`: ~0.5 us
  for an `Int` (a 512-byte SIMD element: about the same to write, ~3 us
  to read); a vector store through a pointer ~1 us at 16 or 256 lanes
  alike. `list.unsafe_get(i)`: ~26 us. `list[i]`:
  ~50. `list[i] = x`: ~47. `append`: ~16 (35-42 for a 1 KB element).
  `pop`: ~46. `List(fill=, length=)`: ~5 us PER ELEMENT. A one-element
  list literal: ~110. A call: ~1 us, ~6 with a List argument; returning
  an `EagerDFA` by value: ~2.3 ms. SIMD lane read: ~2.5 us at any width.
  Lane WRITE: proportional to the lane COUNT, not the bytes — ~5 us at 64
  lanes, ~12 at 256, ~18 at 512, ~150 at 4096 (the same for `int8` and
  `int32`). A whole-vector op on dense values: ~3 us at 64 lanes, ~14 at
  256 (and ~0 when every operand is a splat — do not benchmark with
  splats). `reduce_or`: ~13 us. `reduce_add` on 64 lanes: ~210 us.
  Slicing 64 boolean lanes out of 256 and OR-reducing them: ~180 us;
  `pack_bits[dtype=DType.uint64, width=4](mask)`: ~5. `pop_count` /
  `count_trailing_zeros`: ~10 each.
- **In an interpreted loop, reach List elements through a raw pointer.**
  `var p = l.unsafe_ptr()` once, `p[unsafe_offset=i]` per access, and
  re-take the pointer after any `append` (the buffer may move). That is
  50-100x cheaper than `l[i]` and is what the determinizers
  (`build_eager_dfa`, `build_lf_dfa`, both reverse builders,
  `build_set_dfa`, `build_rose`, `build_lit_index`, `build_ac`),
  `_FlatNFA`, the closures, `_minimize`,
  the Rose confirm analyses and the UTF-8 trie builder now do. Structs:
  `ref st = nfa.states.unsafe_ptr()[unsafe_offset=i]`, then fields. A
  pointer cannot check bounds or take a negative index — keep the range
  test the List read was relying on. Scratch arrays are
  `List[T](unsafe_uninit_length=n)` (no per-element `fill=`) when every
  entry is written before it is read; a table that needs a fill value
  gets it from 256-lane vector stores. A DFS stack is a List used as a
  buffer with its own `top` (`_flat_closure`), not `append`/`pop`.
- **Transition rows live in List memory and are written a class span at a
  time** (`_row_cells`, `_cells_fill`, static_dfa.mojo): splat stores for
  wide spans, cell writes for the rest. Not lane writes (a row with every
  byte live was 3 ms), not a compare-and-select per class (~55 us each),
  and never a `resize` (~17 us per cell).
- **Lane masks become words with `pack_bits`, sums stay scalar.** A state
  set's hash is a scalar sum over the words the NFA can set
  (`_bs_hash_w`, `_bs_words`), per-member loops walk those words rather
  than all 64 lanes, and a determinizer finds an interned set through an
  open-addressing index (`_HTab`), not by comparing hashes state by
  state.

- **Never touch a `List` table cell by cell.** A DFA row is a `SIMD[int32, 256]`;
  move it with one vector op: `Pointer(to=list[s * 256]).unsafe_bitcast[
  Int64]().unsafe_load[width=256]()` / `.unsafe_store(vec)` (a `List[Int]`
  holds 64-bit lanes). `List(fill=, length=)` + vector stores replaced 256
  appends per state and the per-cell `Array` copies
  (`_edfa_finish`, `table_bytes`, `sheng_masks_str`, the set lanes).
- **A materialized table is a string literal, never an `Array`.**
  A comptime `Array` a walker `materialize`s becomes a global whose
  LLVM initializer is folded one `insertvalue` per element — O(n²): a
  128-state table (32768 cells) cost ~6 s per walker family, a 456-state
  set reverse table (117k cells) ~90 s. `static_bytes[table_bytes[dt](
  list, n)]()` (static_bytes.mojo) packs the cells into a `StringLiteral`
  (linear `c"..."` global) that walkers read through
  `table.ptr().unsafe_bitcast[Scalar[dt]]()` — the same load as
  before, no per-call copy (verified in IR). Arrays under ~2k elements
  (flags, pools, nibble tables) are fine as `Array` for TRANSLATION cost,
  but mind how a walker reads them: on Mojo 1.3.0
  `materialize[<comptime Array>]()` is an `alloca` plus a store of the
  whole constant at EVERY size (1.1.0 shared arrays of >= 1024 bytes as one
  global), 13 ns per call for 1 KB and 57 ns for 4 KB. Read an array that
  is large, or touched off the per-byte path (the per-report id pools),
  with `ref a = global_constant[arr]()` (`std.builtin.globals`): static
  memory, no stack slot. A small table a scan loop reads per byte may stay
  materialized once per scan — that measured no slower on 16 KB inputs.
- **Scan rows, not cells.** Byte-column questions (`_start_run_skip_idx`,
  `_pivot_prefilter`, `_byte_classes`) are lane-wise compares (`row.eq(v)`,
  `.ge`, `.lt` — the operators `==`/`>=` on SIMD are all-lanes scalar Bools)
  plus `select`/`reduce_or`; a 256-lane compare-and-add per class boundary
  beats a prefix sum, because `SIMD.shift_right` lowers to an LLVM splice
  intrinsic the interpreter cannot fold. Splat a plain `Bool` with
  `SIMD[DType.bool, N](fill=False)`.
- **Calls inside interpreted bodies are never memoized** — only decl-level
  `comptime x = f(args)` applies are (global cache keyed on callee + operands).
  Compute shared analyses once as a `Regex` field and thread the result
  (`_cyclic` into `_dfa_candidate`, `_dfa_end_is_leftmost_first`,
  `extract_inner_literal`); constant tables are module-level `comptime` SIMD
  values (`PROBE_RANKS`), never a List rebuilt per call and never a
  List-carrying alias referenced inside a loop (each reference re-internalizes
  its memory).
- **An interpreted decl-level call pays for its operands, and not on the
  interpreter's clock.** `comptime x = f(big, i)` that actually runs (not
  a cache hit) costs ~25 us per NFA state in `big` (0.07-0.2 us per byte
  of a string literal, more for bytes that print as escapes), charged to
  `ElaborateGenerators` — it is invisible in `--elaboration-stats`
  interpreter seconds. Measured: 400 instantiations each reading
  `nfa.states[i]` from a 1600-state light NFA, 16 s; the same reads from
  a 192 KB literal, 16 s; from a 280-byte literal, 0.6 s whatever the
  NFA's size. A cache HIT with the same big operand is ~free (800 hits:
  +1.3 s), and so is a struct comptime member read (`X[pattern].field`)
  or a field of a comptime struct value. So a per-instantiation read
  must take a SMALL operand: compute every per-state answer in one
  evaluation per pattern, pack it at a fixed stride, and hand it out
  through a tree of literal segments keyed by small parameters, each
  sliced from its parent (`sbt_state_plan`, `_SbtPlanOf`, `_SbtSeg`,
  `_SbtSt` in backtrack.mojo: ~1.3 slices and one decode per state).
  That took test_utf8_props_case from 46-53 s to 28 s and `a{400}` from
  70 to 37 s; the walker made 2-9 whole-NFA reads per instantiated state
  before. Struct comptime members are evaluated on first use, once per
  struct instantiation, so every walker variant of a state shares them;
  a decl-level `A if c else B` only evaluates the arm it takes. To see
  this cost at all, pass `--mlir-timing --llvm-timing
  --elaboration-stats --timing-json --timing-file f.json` together (one
  JSON) and read ElaborateGenerators minus the interpreter's seconds.
- **A long chain of tail calls is not free in LLVM.** One instantiation
  per state inlines into one function, and ConstraintElimination,
  InstCombine, GVN and CorrelatedValuePropagation are superlinear in its
  nesting: 28 s for a 400-state chain, no end in sight at 1000. Emit a
  loop past a threshold (the fixed-run branch of `_sbt_walk`).
- **An analysis asked "per state" must not walk the rest of a chain per
  state.** `_sbt_counted_shape` asked at each of the 401 states of
  `a{400}` cost 16.9 s (each walks the rest and is refused); asked at
  every arm of the `a{1,2000}` ladder it cost 79 s. Memoize along the
  chain (`_sbt_required_run`), ask only where the answer can change
  (`sbt_state_plan`'s run analysis), and mark the rest "unknown" with a
  direct fallback rather than computing it. (The function is the
  reference that test_nfa_runtime compares `_sbt_counted_at` with; the walker
  reads the plan only.)
- **A decl-level read of a comptime value costs as much as the heap of
  the evaluation that PRODUCED it**, not the size of the value.
  `comptime st = nfa.states[i]` is an interpreter call that takes the
  List as an operand, and with it everything its producing evaluation
  touched: 0.11 ms from a freshly built 462-state list, 5 ms from an
  ASCII pattern's NFA, 107 ms from a `\p{..}` pattern's (whose build walks
  the Unicode tables) — and a copy made by a function that takes the NFA
  inherits the cost. Only a pointer-free value cuts the chain. So anything
  read per instantiation goes through a string literal: `_sbt_walk`
  through its plan records (the rule above; a state that the plan did not
  answer for reads the NFA, and pays for it). The
  same goes for anything a walker unrolls over
  with `comptime for`: the Teddy verifiers read a `literal_alt_unpack` copy
  (`Regex._lit_alt_rt`) — such per-byte `lit[j]` reads behind a union NFA
  were 20-55 ms each, 24 s of one set test file. On `(?u)(\p{Lu})(\p{Ll}+)` that took interpreter
  time from 220 s to 20 s. Cache hits are free, so whole-NFA analyses that
  are already memoized on the original (`split_cycle_flags`,
  `sbt_depth_plan`) keep taking the original. `mojo build
  --elaboration-stats --timing-json` lists the cost per call SITE (the
  `calls` array): look there before guessing which read is the slow one.
- **The runtime copy of the NFA is `runtime_nfa[pattern]()`** (nfa.mojo),
  never `materialize[Self.nfa]()` and never a second parse: the NFA travels as
  a string literal (`nfa_pack`) and is unpacked where it is needed.
  `materialize` of a struct of Lists is translated cell by cell, 9 s for 6000
  states; re-parsing `Self.pattern` elaborated the parser, the NFA builder and
  the Unicode tables (2.8 s) into every binary that could reach the Pike VM. A
  new field of `NFA` that an engine reads at run time has to be added to
  `nfa_pack` and `nfa_unpack` (`test_an_nfa_comes_back_from_its_bytes`).
- **What a verb does after an engine gave up is `pike_run`** (executor.mojo):
  one out-of-line function per slot count that takes the NFA as bytes and
  knows no pattern. Do not write a Pike call into a lane.
- **A set goes into a pool through `pool_charset`** (charset.mojo;
  `AST.add_charset` does it), so that equal classes are one index. The NFA
  builder reuses the fragment of a class it has built and folds a class once
  (`NFA.folds`). An entry that was just added is therefore not always the last
  one: read a set through the node's `charset_index`.
- **An engine whose need the pattern decides gets a comptime flag even if a
  run-time test keeps it out** (`PikeVM.looks`): what is instantiated is what
  LLVM compiles.
- **Chains end in `else:`, dead handlers are gated.** Code after a
  `comptime if` chain elaborates unless every arm returns and the chain is
  syntactically exhaustive (`elif x != A and x != B` is not): the per-state plan of a 5000-state
  pattern that has no walk at all was built by such a last `return`, 130 s; an `except:`
  body elaborates even when nothing in the `try` can raise, so the DFA-arm
  Pike handlers sit under `comptime if Self._use_lazy_dfa`.
- **Walkers that take a table (or an `EagerDFA`) as a comptime parameter
  are `@always_inline`.** Out of line, the parameter is printed into the
  symbol name: `_edfa_walk_from` and `rdfa_find_start_lim` once emitted
  1.1 MB / 166 KB symbols and ld64 asserted (`name.size() <=
  maxLength`). And an inlined callee must not `materialize` a comptime
  value its caller also materializes (Mojo 1.1.0 bug,
  `tools/repro_inline_materialize_lifetime.mojo`; the repro is clean on
  1.3.0, which gives each materialization its own slot, but the walkers
  have not been restructured around that): the two share one
  stack slot, the caller's copy gets `llvm.lifetime.end` at its last use,
  and the callee keeps reading the dead slot. The adaptive walker hit it
  handing off to its `accel=False` twin — garbage flags under
  `-D ASSERT=all`, correct bytes in release by luck (the IR is wrong in
  both). Unroll phases in one body instead (`comptime for phase in
  range(2)`); a shared step helper measured 1.6x slower.
- **A condition of `Regex` that others use is a function, not an
  expression** (`_lane_use_lf_lane`, `_lane_near_ok`, ..., `_start_plans`).
  The compiler spells a `comptime` member out in full wherever one that uses
  it is named, so a chain of them, each used in the next few, multiplies.
  The text of the lane conditions had grown to 4.6 MB in the type of every
  method. The function returns from a `comptime if <condition>:`, which keeps
  what follows a failed `and` from being built; a body of one constant
  (`comptime v = ...; return v`) is folded back into the expression. And a verb pays for every
  function it can reach before any `comptime if` is looked at: `is_match`'s
  lane called from `_match_in` cost files that only call `match()` 1 s. A type in a
  signature counts: the rows of `match()`'s loop memo are `_match_rows`, because
  `_loop_rows` asks for the search lanes (4 % of a match-only build).
- **Big values ride in types, not in value parameters, when the function
  is out of line.** A comptime struct parameter is printed in full into
  every instantiation's symbol name (List fields as hex memory dumps): ~25
  ms per instantiation at 2100 NFA states and a linker failure past ~100.
  The `@always_inline` walkers are safe; `_sbt_walk` and the `_sbt_run*`
  wrappers take `pattern: String` and re-derive the NFA through the memoized
  `_build_static_nfa(pattern)` for exactly this reason (props_case 63→51 s).
- **Per-state analysis passes run over raw pointers.** `split_cycle_flags`
  and `sbt_depth_plan` keep the pass's arrays in Lists allocated with
  `unsafe_uninit_length`, read the states through
  `nfa.states.unsafe_ptr()`, and keep each stack as a buffer with its own
  top: one implementation for every NFA size, and for the tests that run it
  natively. They used to be SIMD columns
  dispatched by width (256/1024/2048/4096 lanes), which paid a lane write
  in proportion to the width — the ~4000 states of `(x)a{1,2000}b` cost
  6.7 s per pass, a 458-state property NFA 0.28 s where the pointer form
  takes 0.03. The once-per-pattern extractors read the same way
  (`extract_literal_prefix` / `_suffix`, `extract_required_byte` /
  `_literals`, `_filter_prefix_from`, `_quantifier_has_suffix`,
  `_min_match_len`, ...), with one stamp array and one stack buffer
  shared by all of an extractor's walks instead of a filled visited list
  per walk: on the 4000 states of `(x)a{1,2000}b` that was 9 s of
  interpreter time, on a small pattern ~6 ms.
  `StaticTuple` is NOT the tool: its dynamic-index reads scale with the
  tuple (15 us at 64, 155 us at 1024, 580 us at 4096 elements), so it
  only beats a List when tiny.
- **What a verb can reach is compiled, dead `comptime if` arms included**
  (tools/COMPILE_PROFILING.md, "What a pattern pays for lanes it does not
  use"): half of a one-pattern build. In code that every pattern reaches:
  - index through a `Raw` (raw.mojo), 1 line of IR where `Pointer`'s operator
    is 27;
  - no `sort`, `Dict`, `chr` or `String(unsafe_from_utf8=...)` of std (2000 to
    3500 lines each): `sort_ids`, `_Cache`, `byte_char`, `string_of`;
  - a struct without pointers is `TrivialRegisterPassable`;
  - a set of bytes is a `ByteBits`, never a `List`.
  - What survives elaboration costs far more per line than what does not. Look
    at it before and after a change: `mojo build --emit llvm` of a one-search
    program, lines per `define`. A function that is there twice (two values of a
    flag, two callers that inline it) is the first thing to remove.
  - Before a new analysis walk is written, look for one that exists:
    `_sbt_flood` marks what is behind a state, `_min_match_len` counts bytes
    breadth first (`match_lengths`, `shortest_nonempty`), `_fill_sets` says what
    bytes a state's ways admit, `loop_body_bitmap` is the set of one state. 1000
    lines of MLIR in a function that every pattern reaches are 3 to 6 M
    executed blocks.
  - `range`, `max` and `min` come from `raw.mojo` (`from .raw import max, min,
    range`): the library's own, over the ones that need no import. Std's are
    written out at every use, 50 lines of IR a loop against 23, 11 for the
    larger of two `Int`s against 2 (-1.5 % for one search). They take `Int`,
    `Float64` and `UInt32`, `min` also `UInt64`; for vectors import std's. A
    new module imports them; `reversed(range(...))` is `range(n - 1, -1, -1)`.
  - The bill can be read without valgrind: executed blocks are about 7000 for
    each line of IR of the reachable library in front of the ninth LLVM pass. In
    library code that every pattern reaches `list[i]` is 26 lines (the bounds
    test is inlined), `list.unsafe_get(i)` 2, a `for i in range(n)` 23.
  - A handler nobody can reach is a comptime question (`_never_raises`): the
    Pike VM behind a walk without a loop was 5000 of 16500 lines of IR in every
    one-findall program.
  - Counts of executed blocks repeat to 2 to 5 M of 3000: compare minima of
    several runs.
- **`std.math.iota` is a `comptime for`**, written out step by step by the
  elaborator; in what is evaluated at compile time use `ramp` (raw.mojo). A
  module-level constant that every program reads is a number, not `ord()` of a
  literal.
- **What decides a field's type is evaluated by every program**, one with a
  single `match()` included: keep analyses that only the search lanes need out of
  such conditions (`_lane_may_go_far`), and test the rest where the lane is
  chosen (`_lane_use_bt_far`).
- **The three determinizers share** their tables of interned sets (`_SetTab`),
  of ordered lists (`_LfStates`) and the bits a member adds to its state
  (`_member_flags`). `match()` must not name what only a search asks
  (`_has_lazy_lf`, `_has_far`): a field's type or a strategy that asks for the
  leftmost-first table brings its builder into every program with one `match()`
  (130 M of 2270 M blocks).
- **The classic and the set determinizations are work-budgeted; the others are
  only state-capped.** `EDFA_WORK_BUDGET` (static_dfa.mojo) bounds the classic
  attempt in member-class visits; a counted ladder that blows the state cap
  (`a{1,2000}b`) used to spend ~70 s reaching it. Valid tables need < 500
  visits; the budget is 32768. The leftmost-first and reverse tables sit behind
  `_edfa.valid`, so a classic bail never reaches them. `build_rose`
  determinizes nothing: a pattern's confirm is its position automaton. The set
  reverse table first asks `_needs_more_sets` whether the state cap is certain
  to blow (it is for a counted ladder), then runs under `SET_DFA_WORK_BUDGET`
  per 16 patterns; a flat budget took valid tables from sets of 80 wide
  patterns. `build_set_dfas` gives each attempt a budget of its own
  (`WHOLE_WORK`, `PART_WORK`), and an automaton that is only built for its size
  writes no table (`only_count`).
- **The per-file floor is bigger than the per-pattern cost** (numbers
  above) unless a pattern is wide: `(?u)\p{L}+` (969 states) adds ~9 s. So
  a heavy file is heavy because of a few
  wide patterns or direct-walker sweeps, not because of its pattern count —
  find them with `tools/comptime_pattern_probe.py` before splitting a file.
- **Measure before and after** with `tools/comptime_pattern_probe.py` /
  `tools/comptime_regex_stages.py` against a precompiled package, solo and
  cold; load on this machine moves single runs by 10-15 %. Mojo 1.3 can
  also attribute interpreter time itself: `mojo build --elaboration-stats
  --timing-json --timing-file out.json` (hidden flags; needs a cold
  `MODULAR_CACHE_DIR`) lists CPU seconds per comptime callee and per
  call site, with cache hits.

## Non-goals

- **No compile-size limit** (owner decision, 2026-12-22): a pattern that
  compiles slowly is a compile-time problem to fix, not an error to raise.
- **Runtime-compiled patterns will never be added** (owner decision,
  2026-12-22): no `Regex` or `RegexSet` built from a string known only at
  run time, no `DynRegex`. Every pattern is a comptime parameter. Do not
  propose or build it.

## When engines disagree: follow Rust

Owner decision, 2026-12-24: where regex engines give different answers and
the README does not already document which one we follow, match Rust — the
`regex` crate, and `fancy-regex` for what `regex` does not have
(backreferences, lookaround, atomic groups, conditionals). Settle it by
running the crate, not from memory.

Of the documented differences, the owner switched these to Rust
(2026-12-24): no empty match right behind a match; flags in the middle of a
pattern (`a(?i)b`); `\b{start}`, `\b{end}`, their `-half` forms, `\<` and
`\>`; Rust's sets for `\w` and `\s` under `(*UCP)`, for `\p{Alpha}` and for
`(?iu)` case folding; `\v` is `\x0b`; `\V` is an error; a quantifier behind
a multi-byte character repeats the whole character in byte mode too (`é+`);
`(?-u)` half way through a UTF-8 pattern; without `(?u)`, `\x{e9}`,
`\u00e9` and the other braced and `\u` forms are the character `é`
(`\xe9` is the byte), and an error in a class. These stay as they are:
`(?(n)...)` asks for the group named `n`, `findall` returns group 1, class
set syntax needs `(?V1)`, Unicode is opt-in, and the POSIX classes have their
Unicode sets under `(*UCP)`. Any other difference the README documents stays
until the owner decides on it.

## Investigating code behaviour

Instead of writing a million temp files that I need to accept access to each time. Just use playground.mojo as code scratch pad when you want to investigate the behavior of something.

## Running mojo files directly

We use pixi in this project, so if you want
to run a mojo file directly you must run it
through pixi like so `pixi run mojo <filename.mojo>
