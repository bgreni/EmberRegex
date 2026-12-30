r"""Differential oracle for the verb surface of `Regex`: every verb x every
window (`pos` / `endpos`) x every search lane, against Python `re`.

regex_oracle.py asks whether the ENGINES match what Python matches;
this one keeps the inputs small and asks whether each VERB honours the
arguments it takes. A batch is N patterns x ~12 inputs x 37 windows: pos
and endpos each at 0, 1, the middle, n-1, n and past the end, plus one
with both negative. For each the generated Mojo probe prints what the
verbs return and `cmp` checks every field against the same verb built on
`Pattern.search / match / fullmatch(data, pos, endpos)`.

    python3 tools/verb_oracle.py fuzz SEED N OUTDIR [--profile P] [--pike]
            [--bytes] [--release] [--pkg DIR] [--core N]

Profiles are regex_oracle.py's, plus two hand-written tables and one:
`lanes` (one or more patterns per search lane, the lane pinned in the
comment beside it) and `utf8` (patterns under (?u), (*UCP) and (?iu), the
latter two put into Python by rust_sets.py, over multi-byte text, where
the windows also fall INSIDE a character: Python has no such offset, so
those are compared with the library's Pike VM only and counted apart), and
`parts` (random (?u) patterns with parts in byte mode over broken text, all
windows compared, see tools/byte_parts.py).
`--pike` compares the lanes with the Pike VM on every window as well;
`--bytes` calls the `Span[Byte]` overloads instead of the `String` ones.

A case Python does not answer within a second is dropped and counted.
The deliberate differences from Python are regex_oracle.py's (its
docstring); the ones that concern the verbs are the rules for empty
matches (`ro.matches`) and "" for a group that did not participate.
"""
import argparse
import os
import random
import re
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byte_parts
import regex_oracle as ro
import rust_sets

# (library pattern, Python pattern or None when it is the same text)
LANES = [
    ("ab", None),  # SIMD literal
    ("abc", None),  # literal on the backtracker (3 bytes)
    ("foo|foobar", None),  # Teddy
    ("cat|dog|bird|cow", None),  # Teddy
    ("a|ab", None),
    ("a|ab|[0-9]+", None),  # leftmost-first DFA
    ("(?:a|ab)(?:c|bcd)?", None),
    ("(a|ab)(c|bcd)(d*)", None),  # capture span lane
    ("(\\w+)@(\\w+)", None),
    ("^\\w+", None),
    ("(?m)^\\w", None),
    ("(?m)^(\\w+)$", "(?m)^(\\w+)$"),
    ("(?m)^(?=a)\\w+", None),  # (?m)^ on the backtracker
    ("(?m)^a(?=b)|^c(?=d)", None),
    ("^(?=a)(\\w)", None),
    ("(?<=a)b|b(?=c)", None),
    ("(?<!a)b", None),
    ("(\\w)\\1", None),  # backreference
    ("(a*)\\1b?", None),
    ("\\b\\w", None),
    ("\\bfoo\\b", None),
    ("\\Bb", None),
    ("a\\b", None),
    ("a\\B", None),
    ("a$", "a\\Z"),
    ("(?m)a$", None),
    ("(?s)^.*x$", "(?s)^.*x\\Z"),  # literal sandwich with '^'
    ("(?s)a.*x", None),  # literal sandwich
    ("^(?s:.*)x", None),
    ("x*", None),  # empty matches
    ("(x*)", None),
    ("(a)|(b)|", None),
    ("a?", None),
    ("<.*?>", None),  # lazy
    ("<(.*?)>", None),
    ("(?:(x)|y)+", None),  # one-pass
    ("(a|b)*c", None),
    ("([a-z]+[0-9]+)+x", None),  # match() DFA pre-check, both ends
    ("\\w+\\s+foo", None),  # reverse inner literal
    ("[a-z]+ing", None),  # reverse suffix
    ("[a-z]{2,150}", None),  # lazy leftmost-first DFA
    ("(?m)^[a-z]{2,150}$", None),  # lazy DFA with anchors
    ("(?m)[a-z]{3,140}$", None),
    ("(a+)+(?=b)b", None),  # budget -> Pike VM
    ("(?i)foo", None),
    ("[^\\n]+\\.txt", None),
    ("a(b)?c?", None),
    ("é{1,2}?a?", "(?:é){1,2}?a?"),  # a character is one atom, unlike in Python
    ("(é+|日)*b?", "((?:é)+|日)*b?"),
]
LANE_INPUTS = [
    "", "a", "ab", "b", "aab\nab c", "xab-abb", "abcd abcd", "foobar foo",
    "a foobar cow bird", "ab12 ab", "a@b c@d.e", "aa bb\ncc", "xaab",
    "ab\na\nabx", "axbxx", "<a> <bc>x", "xyxxy yx", "aabbc c", "ab1cd22x",
    "ab1cd22abcdefg1234567890hijklmnop12x", "the foo  foo is", "going sing in",
    "abcdefghijklmnopqrstuvwxyz abc", "abcdef\nabcde\nab", "aaaaaaab-aab",
    "FOO foO", "x.txt y.txt", "ééé日b é\udca9", "ac abc", "\n\nab\n", "a" * 40 + "b" + "a" * 30,
]
UTF8 = [
    ("(?u).", "."), ("(?u)..", ".."), ("(?u)[^a]", "[^a]"), ("(?u)é", "é"),
    ("(?u)é|ñ|日本", "é|ñ|日本"), ("(?u)(.)(.)", "(.)(.)"), ("(?u)x*", "x*"),
    ("(?u)\\b\\w+", "\\b\\w+"), ("(?u)\\B", "\\B"), ("(?u)[α-ω]+", "[α-ω]+"),
    ("(?u)é?\\b.", "é?\\b."), ("(?u)[^é]|éa", "[^é]|éa"),
    ("(?u).(?=a)", ".(?=a)"), ("(?u)(.)\\1", "(.)\\1"), ("(?u).$", ".\\Z"),
    ("(?u)(?m)^.", "(?m)^."), ("(?u)a.*é", "a.*é"), ("(?u)(?:é|)", "(?:é|)"),
    ("(?u)[é-ü]{1,3}?", "[é-ü]{1,3}?"),
]
# Rust's sets under (*UCP), written out for Python. Under (?iu) Python gets
# a folded pattern, and folded text (`Rx`).
UTF8 += [("(*UTF8)(*UCP)" + p, rust_sets.ucp(p)) for p in ("\\b\\w+", "(\\w)\\W?", "\\B.", "\\s|\\d")]
UTF8 += [("(?iu)" + p, rust_sets.folded(p)) for p in (
    "(.)\\1", "(s|σ|k)x?\\1", "[r-t]+", "i|é", "(σ+)(?=.\\1)?", "[^k]")]
UTF8_INPUTS = ["", "é", "aéa", "éé", "日本語", "aé\nñb", "BéB", "αβγ xα", "a😀b", "xxéx a éa", "ñ日本é",
               "sſSx\u212akK", "σςΣ iİıI É", "e\u0301 ²_\u203f\x1f\u0967"]


def windows(n):
    ends = [0, 1, n // 2, n - 1, n, n + 3]
    seen = []
    for w in [(i, j) for i in ends for j in ends] + [(-3, -1)]:
        if w not in seen:
            seen.append(w)
    return seen


# ---------------------------------------------------------------------------
# reference


class Bytes:
    """A match on bytes, or a str match with its offsets in bytes."""

    def __init__(self, m, at, ng):
        self.spans = [tuple(at(x) if x >= 0 else -1 for x in m.span(g)) for g in range(ng + 1)]

    def text(self, data, g=0):
        s, e = self.spans[g]
        return data[s:e] if s >= 0 else b""


class Rx:
    """`Pattern` over bytes data, whatever the pattern's type is."""

    def __init__(self, lib, py, parts=False):
        self.parts = parts
        if parts:
            self.uni, self.folding, self.rx = False, False, re.compile(py.encode())
            self.groups = self.rx.groups
            return
        self.uni = lib.startswith(("(?u)", "(?iu)", "(*UTF8)"))
        self.folding = lib.startswith("(?iu)")
        self.rx = re.compile(py, 0 if "UCP" in lib else re.A) if self.uni else re.compile(py.encode())
        self.groups = self.rx.groups

    def bind(self, data):
        if not self.uni:
            return data, (lambda x: x), (lambda x: x)
        text = data.decode()
        off = [0]
        for ch in text:
            off.append(off[-1] + len(ch.encode()))
        back = {b: i for i, b in enumerate(off)}
        n = len(data)
        # An offset out of range is one for str too.
        text = rust_sets.fold(text) if self.folding else text
        return text, off.__getitem__, (lambda x: back.get(x) if 0 <= x <= n else x if x < 0 else len(text) + x - n)


def grp(m):
    return ";".join("%d,%d" % s for s in m.spans) if m else "-"


def expected(rx, data, i, j):
    """Every field for the window, or None when it cuts a character."""
    text, at, back = rx.bind(data)
    pi, pj = back(i), back(j)
    if pi is None or pj is None:
        return None
    ng = rx.groups
    wrap = lambda m: Bytes(m, at, ng) if m else None
    out = {}
    out["M"] = grp(wrap(rx.rx.fullmatch(text, pi, pj)))
    out["S"] = grp(wrap(rx.rx.search(text, pi, pj)))
    # A start beyond the cut matches nothing. CPython agrees for search,
    # fullmatch and most of match, but `(?:a|)` "matches" (2, 2) there.
    out["B"] = grp(wrap(rx.rx.match(text, pi, pj))) if min(max(pi, 0), len(text)) <= max(pj, 0) else "-"
    lo = min(max(pi, 0), len(text))
    if rx.parts:
        cut = data[: max(pj, 0)]
        found = byte_parts.matches(rx.rx, cut, lo)
        out["S"] = grp(wrap(byte_parts.search(rx.rx, cut, lo)))
    its = [wrap(m) for m in found] if rx.parts else [wrap(m) for m in ro.matches(lambda pos: rx.rx.search(text, pos, pj), len(text), lo)]
    out["I"] = ro.fold(["[" + grp(m) + "]" for m in its])
    out["N"] = ro.fold(["[%d,%d]" % m.spans[0] for m in its])
    out["C"] = str(len(its))
    out["E"] = str(bool(its))
    out["A"] = ro.fold(["[" + ro.fnv(m.text(data, 1 if ng else 0)) + "]" for m in its])
    lo = min(max(i, 0), len(data))
    hi = max(min(j, len(data)), 0)

    def sub(ms, repl):
        res, prev = [], 0
        for m in ms:
            res += [data[prev : m.spans[0][0]], repl(m)]
            prev = m.spans[0][1]
        return b"".join(res + [data[prev:]])

    def split(ms, groups):
        res, prev = [], lo
        for m in ms:
            res.append(data[prev : m.spans[0][0]])
            if groups:
                res += [m.text(data, g) for g in range(1, ng + 1)]
            prev = m.spans[0][1]
        res.append(data[prev : max(hi, prev)] if lo <= hi else b"")
        return ro.fold(["[" + ro.fnv(x) + "]" for x in res])

    out["L"] = out["I"]
    out["D"] = out["N"]
    out["F"] = ro.fnv(sub(its[:3], lambda m: b"\\1%d,%d" % m.spans[ng]))
    out["R"] = ro.fnv(sub(its, lambda m: b"<#>"))
    out["T"] = ro.fnv(sub(its, lambda m: b"<" + m.text(data, 0) + b"|" + m.text(data, ng) + b"|\\" + (m.text(data, ng) if ng else b"\\1") + b">"))
    out["X"] = ro.fnv(sub(its[:1], lambda m: b"\\<" + m.text(data) + b">"))
    out["P"] = out["Y"] = split(its, False)
    out["Z"] = split(its[:1], False)
    out["U"] = "%d:%s" % (len(its[:2]), ro.fnv(sub(its[:2], lambda m: b"-")))
    out["V"] = split(its[:1], True)
    out["W"] = split(its, True)
    out["G"] = ro.fold(["[" + "|".join(ro.fnv(m.text(data, g)) for g in (range(1, ng + 1) if ng else [0])) + "]" for m in its])
    return out


# ---------------------------------------------------------------------------
# probe

RUN = r'''
from emberregex.utf8 import inside_char


def _pieces[o: ImmOrigin, //](parts: List[StringSpan[o]]) -> String:
    var items = List[String]()
    for i in range(len(parts)):
        items.append("[" + _ck(parts[i]) + "]")
    return _fold(items)


def _all[n: Int](ms: List[MatchResult[n]]) -> String:
    var items = List[String]()
    for i in range(len(ms)):
        items.append("[" + _grp(ms[i]) + "]")
    return _fold(items)


def _windows(n: Int) -> List[Tuple[Int, Int]]:
    var ends: List[Int] = [0, 1, n // 2, n - 1, n, n + 3]
    var out = List[Tuple[Int, Int]]()
    for i in range(37):
        var w = (-3, -1) if i == 36 else (ends[i // 6], ends[i % 6])
        var seen = False
        for k in range(len(out)):
            seen = seen or out[k] == w
        if not seen:
            out.append(w)
    return out^


def run[p: StaticString](pid: Int, inputs: List[Inp], lo: Int):
    if pid < lo:
        return
    var re = Regex[p]()
    comptime ng = Regex[p].group_count
    for k in range(len(inputs)):
        if inputs[k].pat != pid:
            continue
        ref s = inputs[k].s
        INPUT
        var n = s.byte_length()
        for w in _windows(n):
            var i = w[0]
            var j = w[1]
            var line = String(pid) + " " + String(inputs[k].idx) + " " + String(i) + " " + String(j)
            line += " M" + _grp(re.match(inp, i, j))
            line += " S" + _grp(re.search(inp, i, j))
            line += " B" + _grp(re.match_prefix(inp, i, j))
            line += " I" + _all(re.finditer(inp, i, j))
            var sp = re.spans(inp, i, j)
            var items = List[String]()
            for x in range(len(sp)):
                items.append("[" + String(sp[x][0]) + "," + String(sp[x][1]) + "]")
            line += " N" + _fold(items)
            line += " C" + String(re.count(inp, i, j)) + " E" + String(re.is_match(inp, i, j))
            line += " A" + _pieces(re.findall(inp, i, j))
            var steps = List[MatchResult[Regex[p]._num_slots]]()
            for m in re.iter(inp, i, j):
                steps.append(m.copy())
            line += " L" + _all(steps)
            items.clear()
            for m in re.iter[captures=False](inp, i, j):
                items.append("[" + String(m.start) + "," + String(m.end) + "]")
            line += " D" + _fold(items)
            # (`split_iter` gives views of what it was given.)
            items.clear()
            for piece in re.split_iter(inp, pos=i, endpos=j):
                items.append("[" + _ck(piece) + "]")
            line += " Y" + _fold(items)
            items.clear()
            for piece in re.split_iter(inp, 1, pos=i, endpos=j):
                items.append("[" + _ck(piece) + "]")
            line += " Z" + _fold(items)

            def f(m: Regex[p].Match) -> String:
                var sp = m.group_span(ng)
                return String("\\1", sp[0], ",", sp[1])

            line += " F" + _ck(re.replace(inp, f, 3, pos=i, endpos=j))
            line += " R" + _ck(re.replace(inp, "<#>", pos=i, endpos=j))
            line += " T" + _ck(re.replace(inp, String("<\\g<0>|\\g<") + String(ng) + ">|\\\\\\" + String(max(ng, 1)) + ">", pos=i, endpos=j))
            line += " X" + _ck(re.replace["\\\\<\\g<0>>"](inp, 1, pos=i, endpos=j))
            line += " P" + _pieces(re.split(inp, pos=i, endpos=j))
            var two = re.subn(inp, "-", 2, pos=i, endpos=j)
            line += " U" + String(two[1]) + ":" + _ck(two[0])
            line += " V" + _pieces(re.split(inp, 1, keep_groups=True, pos=i, endpos=j))
            line += " W" + _pieces(re.split(inp, keep_groups=True, pos=i, endpos=j))
            var rows = re.findall_groups(inp, i, j)
            items.clear()
            for x in range(len(rows)):
                var row = String()
                for g in range(len(rows[x])):
                    row += ("|" if g > 0 else "") + _ck(rows[x][g])
                items.append("[" + row + "]")
            line += " G" + _fold(items)
            print(line)
PIKE_BLOCK
'''

# The Pike VM on the cut input: S and I by stepping it from each position.
PIKE = r'''            var cut = String(StringSpan(unsafe_from_utf8=s.as_bytes()[: min(max(j, 0), n)]))
            var at = min(max(i, 0), n)
            line = String("K") + String(pid) + " " + String(inputs[k].idx) + " " + String(i) + " " + String(j)
            if at > cut.byte_length():
                print(line + " M- S- I")
                continue
            line += " M" + _grp(re._pike_match(cut, at))
            line += " S" + _grp(re._pike_search(cut, at))
            var all = List[MatchResult[Regex[p]._num_slots]]()
            var behind = -1
            var first = at
            while at <= cut.byte_length():
                var m = re._pike_search(cut, at)
                if not m.matched:
                    break
                at = m.end
                if m.end == m.start:
                    at += 1
                    if m.end == behind or Regex[p]._is_unicode and m.end != first and inside_char(cut.as_bytes(), m.end):
                        continue
                behind = m.end
                all.append(m^)
            print(line + " I" + _all(all))
'''


def generate(seed, npat, outdir, prof_name, pike, as_bytes):
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    signal.signal(signal.SIGALRM, ro._alarm)
    pats = []
    if prof_name in ("lanes", "utf8"):
        table = LANES if prof_name == "lanes" else UTF8
        inputs = LANE_INPUTS if prof_name == "lanes" else UTF8_INPUTS
        start = seed % len(table)
        for lib, py in (table[start:] + table[:start])[:npat]:
            pats.append((lib, py or lib, "\\1" in lib, inputs))
    elif prof_name == "parts":
        for _ in range(npat):
            made = byte_parts.Pattern(rng, extra=rng.random() < 0.4)
            texts = [byte_parts.text(rng, 8).decode("utf-8", "surrogateescape") for _ in range(12)]
            pats.append((made.lib, made.py, "\\1" in made.lib, texts))
    else:
        prof = dict(ro.PROFILES[prof_name])
        ro.SHORT_MODE[0] = bool(prof.get("short"))
        ro.DENSE[0] = bool(prof.get("dense"))
        ro.HUGE_P[0] = 0
        seen, tries = set(), 0
        while len(pats) < npat and tries < npat * 40:
            tries += 1
            _, flags, node, ctx = ro.gen_pattern(rng, prof)
            body = ro.render(node, False)
            fl = "(?%s)" % flags if flags else ""
            lib, py = fl + body, fl + ro.render_py(node, flags)
            if len(body) > prof.get("maxlen", 90) or lib in seen:
                continue
            try:
                if re.compile(py.encode()).groups != ctx.ngroups:
                    continue
            except (re.error, RecursionError, OverflowError):
                continue
            seen.add(lib)
            ins = [s for s in ro.gen_inputs(node, flags, body, rng, 12) if len(s) < 400]
            # (A template may write its reference without saying so.)
            pats.append((lib, py, ctx.has_backref or ctx.has_look or "\\1" in lib, ins[:12]))
    ins, exp, dropped, inside = [], [], 0, 0
    for pid, (lib, py, _, inputs) in enumerate(pats):
        rx = Rx(lib, py, prof_name == "parts")
        for k, s in enumerate(inputs):
            data = s.encode("utf-8", "surrogateescape")
            if "\\B" in lib and not data and not rx.parts:
                continue  # Python < 3.14: \B never matches the empty string
            lines = []
            try:
                signal.setitimer(signal.ITIMER_REAL, 1.0)
                try:
                    for i, j in windows(len(data)):
                        if "\\B" in lib and not rx.parts and max(min(j, len(data)), 0) == 0:
                            continue  # ... nor an input cut to nothing
                        f = expected(rx, data, i, j)
                        if f is None:
                            inside += 1
                            continue
                        lines.append("%d %d %d %d " % (pid, k, i, j) + " ".join(a + b for a, b in f.items()))
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except (ro.Timeout, RecursionError):
                dropped += 1
                continue
            ins.append("%d %d 1 %s" % (pid, k, data.hex()))
            exp += lines
    write = lambda name, lines: open(os.path.join(outdir, name), "w").write("\n".join(lines) + "\n")
    write("batch.in", ins)
    write("expected.txt", exp)
    write("patterns.txt", ["%d\t%s\t%s" % (i, p[0].encode("unicode_escape").decode(), p[1].encode("unicode_escape").decode()) for i, p in enumerate(pats)])
    head, tail = ro.DRIVER_HEAD.split("def run[p: StaticString]")
    main = tail[tail.index("def load(path") :]
    body = RUN.replace("INPUT", "var inp = s.as_bytes()" if as_bytes else "ref inp = s")
    calls = []
    for pid, p in enumerate(pats):
        fn = "runpike" if (pike or prof_name == "utf8") and not p[2] else "run"
        calls.append("    %s[%s](%d, inputs, lo)" % (fn, ro.mojo_lit(p[0]), pid))
    src = head + body.replace("PIKE_BLOCK", "") + body[body.index("def run[p") :].replace("def run[p", "def runpike[p").replace("PIKE_BLOCK", PIKE) + main
    write("batch.mojo", [src + "\n".join(calls)])
    print("patterns %d inputs %d windows %d, inside a character %d, dropped (Python timeout) %d" % (len(pats), len(ins), len(exp), inside, dropped))


def read(path, prefix=""):
    out = {}
    for ln in open(path):
        f = ln.rstrip("\n").split(" ")
        if len(f) > 4 and f[0].startswith("K") == (prefix == "K"):
            out[tuple(int(x) for x in [f[0].lstrip("K")] + f[1:4])] = {t[0]: t[1:] for t in f[4:] if t}
    return out


def compare(outdir, show):
    p = lambda n: os.path.join(outdir, n)
    exp, got, pike = read(p("expected.txt")), read(p("got.txt")), read(p("got.txt"), "K")
    pats = dict(ln.rstrip("\n").split("\t", 1) for ln in open(p("patterns.txt")))
    inp = {}
    for ln in open(p("batch.in")):
        f = ln.split()
        inp[(int(f[0]), int(f[1]))] = bytes.fromhex(f[3]) if len(f) > 3 else b""
    bad, missing, checked = {}, 0, 0
    for ref, name in ((exp, "python"), (pike, "pike")):
        for key, fields in ref.items():
            if key not in got:
                missing += 1
                continue
            for v, e in fields.items():
                if v in got[key]:
                    checked += 1
                    if got[key][v] != e:
                        bad.setdefault(key[0], []).append((len(inp[key[:2]]), key, v, name, e, got[key][v]))
                else:
                    missing += 1
    print("windows %d (pike %d) fields checked %d missing %d bad patterns %d" % (len(exp), len(pike), checked, missing, len(bad)))
    for pid in sorted(bad):
        print("=== pattern", pid, pats[str(pid)], "-", len(bad[pid]), "fields")
        for _, key, v, name, e, g in sorted(bad[pid])[:show]:
            print("  %r window (%d, %d) field %s\n     %s %s\n     got    %s" % (inp[key[:2]][:100], key[2], key[3], v, name, e[:200], g[:200]))
    return len(bad) + missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fuzz", "cmp"])
    ap.add_argument("seed", type=int)
    ap.add_argument("npatterns", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--profile", default="lanes", choices=sorted(ro.PROFILES) + ["lanes", "utf8"])
    ap.add_argument("--pike", action="store_true")
    ap.add_argument("--bytes", action="store_true")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--pkg")
    ap.add_argument("--core", type=int)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "fuzz":
        generate(a.seed, a.npatterns, a.outdir, a.profile, a.pike, a.bytes)
        if not ro.build_and_run(a.outdir, a.pkg, a.release, a.core, a.timeout):
            return 2
    return 1 if compare(a.outdir, a.show) else 0


if __name__ == "__main__":
    sys.exit(main())
