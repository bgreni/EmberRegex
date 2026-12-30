"""EmberRegex side of the arena: one generic bench function per verb.

`build.py` generates chunk files whose `main` is a list of
`bench_one[pattern, verb](ctx, name)` calls, one per case. Which cases run, and
over which file, is decided at run time by the selection file `run.py`
writes. Every verb is a call a user of the library would write, over a
`Span[Byte]`, on one `Regex` that lives as long as the program does.

The public form behind each verb (see README.md for the measurements that
picked them):

    is_match        re.is_match(span)
    search          re.search(span)
    fullmatch       re.match(span)
    captures        re.search(span), then m.group_span(1..n)
    count           re.count(span)
    spans           for m in re.iter[captures=False](span)
    count_captures  for m in re.iter(span), then m.group_matched(1..n)
    replace         re.replace["<>"](span)
    split           for piece in re.split_iter(span)
    set_ids         db.matched_ids(span)
    set_count       db.scan(span)
"""

from std.benchmark.compiler import keep
from std.sys import argv, inlined_assembly
from std.time import perf_counter_ns

from emberregex import Regex, RegexSet

comptime IS_MATCH = 0
comptime SEARCH = 1
comptime FULLMATCH = 2
comptime CAPTURES = 3
comptime COUNT = 4
comptime SPANS = 5
comptime COUNT_CAPTURES = 6
comptime REPLACE = 7
comptime SPLIT = 8
comptime SET_IDS = 9
comptime SET_COUNT = 10
# Not cases: the other public form of a verb, for probe_forms.mojo.
comptime SPANS_LIST = 20
comptime COUNT_CAPTURES_LIST = 21
comptime REPLACE_RUNTIME = 22
comptime NOTHING = 23


struct Ctx(Movable):
    """The command line: a selection file (`case<TAB>haystack path` lines),
    the milliseconds per case and the number of repeats."""

    var names: List[String]
    var paths: List[String]
    var min_ns: Int
    var reps: Int

    def __init__(out self) raises:
        var args = argv()
        if len(args) != 4:
            raise Error("usage: chunk SELECTION MIN_MS REPS")
        self.names = List[String]()
        self.paths = List[String]()
        self.min_ns = Int(String(args[2])) * 1_000_000
        self.reps = Int(String(args[3]))
        var text: String
        with open(String(args[1]), "r") as f:
            text = f.read()
        for line in text.split("\n"):
            var parts = line.split("\t")
            if len(parts) == 2:
                self.names.append(String(parts[0]))
                self.paths.append(String(parts[1]))

    def path_of(self, name: String) -> String:
        for i in range(len(self.names)):
            if self.names[i] == name:
                return self.paths[i]
        return ""


@always_inline
def _launder(x: Int) -> Int:
    """`x`, in a register the optimizer knows nothing about."""
    return inlined_assembly[
        "", Int, constraints="=r,0", has_side_effect=True
    ](x)


@always_inline
def _op[
    p: String, verb: Int, origin: Origin
](mut re: Regex[p], hay: Span[Byte, origin]) -> Int:
    """One call of the verb, and the answer the arena checks."""
    comptime GROUPS = Regex[p]._num_slots // 2
    comptime if verb == NOTHING:
        return len(hay)
    elif verb == IS_MATCH:
        return Int(re.is_match(hay))
    elif verb == SEARCH:
        var m = re.search(hay)
        return m.start * 1000003 + m.end if m.matched else -1
    elif verb == FULLMATCH:
        return Int(re.match(hay).matched)
    elif verb == CAPTURES:
        var m = re.search(hay)
        if not m.matched:
            return -1
        var acc = 0
        comptime for g in range(1, GROUPS + 1):
            var s = m.group_span(g)
            if s[0] >= 0:
                acc += (s[0] + 1) * 31 + s[1]
        return acc
    elif verb == COUNT:
        return re.count(hay)
    elif verb == SPANS_LIST:
        var acc = 0
        for s in re.spans(hay):
            acc += s[1] - s[0]
        return acc
    elif verb == SPANS:
        var acc = 0
        for m in re.iter[captures=False](hay):
            acc += m.end - m.start
        return acc
    elif verb == COUNT_CAPTURES:
        var acc = 0
        for m in re.iter(hay):
            acc += 1
            comptime for g in range(1, GROUPS + 1):
                acc += Int(m.group_matched(g))
        return acc
    elif verb == COUNT_CAPTURES_LIST:
        var acc = 0
        for m in re.finditer(hay):
            acc += 1
            comptime for g in range(1, GROUPS + 1):
                acc += Int(m.group_matched(g))
        return acc
    elif verb == REPLACE:
        return re.replace["<>"](hay).byte_length()
    elif verb == REPLACE_RUNTIME:
        return re.replace(hay, "<>").byte_length()
    else:
        comptime assert verb == SPLIT
        var n = 0
        for piece in re.split_iter(hay):
            keep(Int(piece.unsafe_ptr()) + piece.byte_length())
            n += 1
        return n


struct _Timer(Movable):
    """The runner contract: the inner count is calibrated so that one repeat
    lasts min_ms / reps, and the smallest repeat is the result. A case whose
    single call is longer than that stops after ten times min_ms, but never
    before the second repeat."""

    var n: Int
    var rep_ns: Int
    var best: Float64
    var spent: Int
    var done: Int
    var reps: Int
    var min_ns: Int

    def __init__(out self, ctx: Ctx):
        self.n = 1
        self.rep_ns = ctx.min_ns // ctx.reps
        self.best = Float64.max
        self.spent = 0
        self.done = 0
        self.reps = ctx.reps
        self.min_ns = ctx.min_ns

    def more(self) -> Bool:
        return self.done < self.reps and (
            self.done < 2 or self.spent < 10 * self.min_ns
        )

    def add(mut self, ns: Int):
        """A finished batch of `n` calls: a repeat, or, until batches are
        long enough, a step of the calibration."""
        if ns < self.rep_ns and self.done == 0:
            var grow = 8.0 if ns < 1000 else min(
                8.0, 1.05 * Float64(self.rep_ns) / Float64(ns)
            )
            if grow > 1.06:
                self.n = max(self.n + 1, Int(Float64(self.n) * grow))
                return
        self.done += 1
        self.spent += ns
        self.best = min(self.best, Float64(ns) / Float64(self.n))


@no_inline
def _batch[
    p: String, verb: Int
](mut re: Regex[p], at: Int, length: Int, n: Int) -> Int:
    var acc = 0
    for _ in range(n):
        var ptr = Pointer[Byte, ImmAnyOrigin](
            unsafe_from_address=_launder(at)
        )
        acc += _op[p, verb](
            re, Span(unsafe_ptr=ptr, length=_launder(length))
        )
    return acc


@no_inline
def _set_batch[
    ps: List[String], verb: Int
](db: RegexSet[ps], at: Int, length: Int, n: Int) -> Int:
    var acc = 0
    for _ in range(n):
        var ptr = Pointer[Byte, ImmAnyOrigin](
            unsafe_from_address=_launder(at)
        )
        var hay = Span(unsafe_ptr=ptr, length=_launder(length))
        comptime if verb == SET_IDS:
            acc += len(db.matched_ids(hay))
        else:
            acc += len(db.scan(hay))
    return acc


struct _Hay(Movable):
    """A file at a 64-byte boundary, as in the C++ runner: where the text
    starts decides how many vector loads cross a cache line, and that must not
    differ between engines."""

    var buf: List[Byte]
    var at: Int
    var length: Int

    def __init__(out self, path: String) raises:
        var text: List[Byte]
        with open(path, "r") as f:
            text = f.read_bytes()
        self.length = len(text)
        self.buf = List[Byte](length=len(text) + 128, fill=0)
        var start = -Int(self.buf.unsafe_ptr()) & 63
        for i in range(len(text)):
            self.buf[start + i] = text[i]
        self.at = Int(self.buf.unsafe_ptr()) + start


def _report(name: String, t: _Timer, result: Int, consistent: Bool):
    print(
        "ember",
        name,
        t.best,
        result,
        "" if consistent else "answers differ between calls",
        sep="\t",
        flush=True,
    )


def bench_one[p: String, verb: Int](ctx: Ctx, name: String) raises:
    var path = ctx.path_of(name)
    if not path:
        return
    var hay = _Hay(path)
    var re = Regex[p]()
    var result = _batch[p, verb](re, hay.at, hay.length, 1)
    var t = _Timer(ctx)
    var ok = True
    while t.more():
        var n = t.n
        var t0 = perf_counter_ns()
        var acc = _batch[p, verb](re, hay.at, hay.length, n)
        var t1 = perf_counter_ns()
        ok = ok and acc == result * n
        t.add(Int(t1 - t0))
    keep(len(hay.buf))
    _report(name, t, result, ok)


def bench_set[ps: List[String], verb: Int](ctx: Ctx, name: String) raises:
    var path = ctx.path_of(name)
    if not path:
        return
    var hay = _Hay(path)
    var db = RegexSet[ps]()
    var result = _set_batch[ps, verb](db, hay.at, hay.length, 1)
    var t = _Timer(ctx)
    var ok = True
    while t.more():
        var n = t.n
        var t0 = perf_counter_ns()
        var acc = _set_batch[ps, verb](db, hay.at, hay.length, n)
        var t1 = perf_counter_ns()
        ok = ok and acc == result * n
        t.add(Int(t1 - t0))
    keep(len(hay.buf))
    _report(name, t, result, ok)
