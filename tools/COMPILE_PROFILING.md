# Profiling compile time

Numbers without a version were measured on Mojo 1.0.0 on an Apple machine;
the ones that say 1.3.0 are from Linux x86.

## Rules that keep a measurement honest

- Compile with a private, cleared cache: `MODULAR_CACHE_DIR=$(mktemp -d)`.
  The compiler cache is keyed on the whole module, so a second compile of an
  unchanged file is ~free and says nothing; it shares NOTHING between two
  different files that instantiate the same `Regex[...]`.
- Compile one thing at a time, and compare solo to solo. Machine load moved
  single 75 s runs by 10-15 % during this work; interleave before/after and
  take the min of two.
- A/B with packages, not source: `mojo precompile emberregex -o DIR/emberregex.mojoc`
  for each tree, then `mojo build -D ASSERT=all -I DIR file.mojo`. Importing
  the source tree adds ~4 s of parsing to every number.
- `--emit llvm` skips LLVM optimisation and codegen; LLVM is negligible on
  small binaries and ~20 % on the 1M-IR-line files (set_ac).

## Tools in this directory

- `comptime_regex_stages.py PATTERN` — a ladder of programs forcing one
  more stage of `Regex[PATTERN]` each (NFA, eager DFA attempt, field block,
  match tree, search tree); the deltas attribute the seconds.
- `comptime_pattern_probe.py FILE...` — every `Regex["..."]` literal of a
  test file compiled alone; ranks the file's expensive patterns.
- `comptime_stages.py` / `compile_dashboard.py` — the set-engine equivalents.
- `ir_passes.cpp` — a preload for the installed compiler: CPU seconds per
  pass over the module, or the IR in front of one.

## Where the time goes (single pattern, search verbs)

On Mojo 1.3.0 (cold, `-D ASSERT=all`, one core): empty import 4 s, the first
pattern in a file ~5 s more, each further one ~0.25 s with `match` and ~0.9 s
with `search`. `search` costs more because it forces the lazy search-family
fields (leftmost-first DFA, reverse DFA, their tables and Sheng masks, pivot,
inner literal, suffix). The rules that keep these small are in CLAUDE.md
("Comptime cost rules").

## The quadratic constant (found with the profile below)

A materialized comptime `Array` of n cells costs O(n²) in the
MLIR→LLVM translation (one folded `insertvalue` per cell): ~6 s at 32768
cells, ~90 s at 117k. Tables therefore travel as string literals
(`emberregex/static_bytes.mojo`); the CLAUDE.md rule explains the shape.
`comptime` field probes (`Regex[P]._EDFA_TABLE[0]`) never materialize, so
this cost only shows on probes that call a verb.

## A count that does not depend on the machine's load

CPU seconds of a cold build move by up to 20 % on a shared machine, which
hides a 2 % change. The number of basic blocks the compiler executes moves
by about 0.1 %:

    MODULAR_CACHE_DIR=$(mktemp -d) valgrind --tool=none --stats=yes \
        --smc-check=all-non-file mojo build -I PKG file.mojo -o out

and take the largest "event checks" figure. (Where valgrind stops at an
"unrecognised instruction" `C5 79 D6 ..`, a register-to-register `vmovq` in
`libLLVMSupport.so`, preload a copy of that library with the `D6` changed to
`7F`, `vmovdqa`.) It is several times slower than the
build, so use it on files of one to ten patterns: one with no pattern, one
with one pattern per verb, one with ten.

## Interpreter costs found with it (Mojo 1.3.0, 2026-12)

- **A comptime field is substituted as its defining expression.** A field
  that many others read, defined by a call with thirty argument
  expressions, is carried and re-hashed at every use. Put it behind one
  parametric call that takes the pattern (`_strategy_of[pattern, flags]()`):
  a fifth off the compile of a small file.
- **A module-level comptime table that the parser or the NFA builder can
  reach is evaluated by every program with a `Regex`.** The case tables
  were built from `List` literals that way; as string literals they are
  0.3-0.5 s cheaper, per build.
- **Moving a struct is what `append` costs.** Appending an `NFAState` (112
  bytes) is 100-130 us: each move of it is 30-45. Writing its fields in
  place is ~20, copying it as machine words (`_STATE_WORDS`, two vector
  loads and stores) ~4, growing the list by one uninitialized element ~14.
- **`return r^` of a big struct is a move too**: ~2.3 ms for an `EagerDFA`,
  disabled placeholders included. A named result (`out result: EagerDFA`,
  bare `return`) adds nothing to the constructor's ~1.3 ms.
- `Span.unsafe_get` is ~30 us, a raw pointer read ~1.
- An unused method of `Regex` costs nothing.

## What a pattern pays for lanes it does not use (Mojo 1.3.0, 2026-12)

Everything a verb can reach is compiled, dead `comptime if` arms included:
the front end imports it, inlines the `@always_inline` functions into it and
verifies it before the pattern is looked at. For one `search()` that is half
of the build. `tools/ir_passes.cpp` shows it from the installed compiler: CPU
seconds per pass, and the IR in front of any pass. Rules found with it:

- **An expression that everything names has to be a call that is not folded.**
  A comptime member of `Regex` is the expression it was declared with, and
  one that asks a condition which asks conditions is written out down to the
  leaves, in every parameter and every type that mentions it; the types of
  three fields ask some, so every method's type did. A function whose body is
  `comptime v = ...; return v` does not help: the inliner folds it back into
  the expression. One that returns from a `comptime if` stays a call. 4.4 GB
  of printed IR became 95 MB, and -8 % of the blocks the compiler executes for
  a file with one search (`_lane_*`, engine.mojo).
- **Std is part of the bill.** `sort` is 3000 lines of IR after inlining,
  `Dict` with its hasher 3500, the UTF-8 check behind `chr` and
  `String(unsafe_from_utf8=...)` 2000. One use in the parser or in an engine,
  and every program has it. Compare with `def main(): print(True)`.
- **A struct without pointers should be `TrivialRegisterPassable`.** A move or
  copy of another one is an operation per field, written out at every
  `return x^`, and interpreted each time (30-45 us for the 14 fields of an
  `NFAState`).
- `p[unsafe_offset=i]` on a `Pointer` is 27 lines of IR, on a `Raw` (raw.mojo)
  one, and no slower in the interpreter. The passes behind it fold most of
  that, so it is worth 0.3 %, and 10-15 % of a determinizer's time.
- **`range`, `max` and `min` are the library's own** (raw.mojo), imported by
  name over the ones that need no import. Std's are generic over the type and
  `@always_inline`: 50 lines of IR a loop, 11 for the larger of two `Int`s; ours
  are 23 and 2. 620 loops and 760 `max` and `min` are 17,500 lines of 289,000:
  -1.5 % of the executed blocks for one search, -1.7 % for one match, -1.1 % for
  ten searches. The loop must end on `==`, like std's: with `<` its step is more
  work for the interpreter, and ten patterns got nothing from it. An `a + b` of
  two `Int`s is 11 lines too, an `a == b` 15; there is no such way round them.
- **An engine that a pattern cannot need is worth a comptime flag even where a
  run-time test already keeps it out.** The Pike VM carried the heap walk, the
  lookahead table and a nested simulation into every program that has a
  fallback, 9,000 lines of LLVM IR (`PikeVM.looks`): -3 % for ten searches.
- A set of bytes is a `ByteBits` (simd_kernels.mojo), never a `List`.
- **`iota` of std is a `comptime for`**: the elaborator writes out each step,
  256 of them for the byte ramp of the determinizers, in every program.
  `ramp` (raw.mojo) is a loop: -9 M blocks for one findall.
- An analysis that is asked for in the TYPE of a field is paid by a program
  with one match() too: whether a pattern has a literal window decided a
  field's type, -25 M once it did not.
- **What a field sets up and takes down is code in every program.** The lazy
  automaton behind a capture pattern's failures was an empty `NFA` and
  `LazyLF` in each `Regex`. It is an address now, with the function that frees
  it next to it, which only the code that builds one names (`FarLF`): -10 M.
- An empty `def main()` is 960 M blocks, `import emberregex` 971 M: the floor of
  a file is Mojo's own prelude (121,000 lines of IR), not the library.
- What did NOT matter: the size of `Regex` as a type (fields made `NoneType`:
  -0.1 %), hiding an engine behind a type chosen at compile time (`Heavy if c
  else Nothing`, a trait's method: both are compiled all the same), the
  parser's `name == "alpha"` and error strings (-0.03 % for 120 places),
  `--run-parameter-verifier=false` (nothing).

## `mut` arguments go by value (Mojo 1.3.0, 2026-12)

A `mut` argument of up to 256 bytes of an out-of-line function is passed field
by field and handed back the same way, whether or not the function changes it;
one that is never touched is dropped. From 264 bytes on it is an address. A
`Regex` that shrank from a kilobyte to 40 bytes made every search of its
pattern 10 ns slower: ten registers in and out of `_search_general`
(`FarLF.room`).

## Symbolicated profiles of the compiler

The installed driver is stripped (its hidden timing flags are in CLAUDE.md).
A dev build of the compiler (`~/Coding/mojo/bazel-bin/KGEN/tools/mojo/mojo`,
unstripped) compiles this repo when given a stdlib source tree from the
commit it was built at:

    git -C ~/Coding/mojo archive <commit> mojo/stdlib | tar -x -C SCRATCH
    ~/Coding/mojo/bazel-bin/KGEN/tools/mojo/mojo build --emit llvm \
        --mlir-timing --mlir-timing-display list \
        -I SCRATCH/mojo/stdlib -D ASSERT=all -I . test/test_sheng.mojo -o /tmp/x.ll

(Find the commit from `git reflog` around the binary's mtime; linking fails
for lack of its CompilerRT, so stop at `--emit llvm`.) `--mlir-timing`
splits the passes — `ElaborateGenerators` was 59 % of a heavy file — and
`sample <pid> 45 1 -mayDie -file out.txt` while it runs gives the C++ hot
frames: bytecode interpreter dispatch, parameter-expression substitution
and MLIR attribute uniquing, and struct/SIMD memory reads and writes.

## Forcing a field in a ladder probe

`comptime v = _touch[Regex[P]._field]()` with `def _touch[T: AnyType, //,
x: T]()` does NOT evaluate the field — an unused comptime parameter is
never computed, so every rung reads as the import floor. Pass the
value as an argument to an interpreted call instead:

    def _keep[T: AnyType](x: T) -> Int:
        return 1
    comptime v = _keep(Regex[P]._field)

`$SCRATCH/r8/gen.py`-style generators (one probe per `comptime _x =` field
of `struct Regex`, plus init/match/search rungs) attribute a pattern's
field block rung by rung.

## Marginal cost, not solo cost

A single-pattern probe includes per-binary first-use costs (the generic code
behind the first verb, `debug_assert`, `MatchResult`, the SIMD scanners).
Measure 1 vs 2 vs 4 patterns of the same shape, or 1 vs 11 different ones.
Wide NFAs are the exception: `(?u)\p{L}+` adds ~9 s.

## Parametric inlining (measured, not adopted)

`--mlir-timing` on a search probe shows `InlineParametric` (2.5 s) above
`ElaborateGenerators` (1.1 s): the `@always_inline` walkers inlined into a
parametric `Regex[P]` method cost ~1 s more than the same walker called
with concrete parameters from `main` (the hot frames are parameter-use
collection and attribute uniquing). Marking the walker entry points
`@no_inline` recovers 0.6-1.0 s per binary — but the bench binary then
fails to LINK (their symbol names carry the `EagerDFA`/table parameter
values in full, the same failure as NFA-valued parameters), and the gain
is per binary, not per pattern. Rejected; a pattern-keyed walker parameter
(`[pattern: String]` + memoized re-derivation, as `_sbt_run` does) would be
the way in if it is ever worth ~1 s per test file.
