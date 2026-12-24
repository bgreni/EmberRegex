r"""Differential oracle for `RegexStream`: random patterns over random
texts cut at random places, against `finditer` of Python `re` on the
whole text.

    python3 tools/stream_oracle.py SEED N OUTDIR [--profile P] [--cuts K]
            [--release] [--pkg DIR] [--core N] [--admit BIN]

A batch is N patterns x ~20 texts x (K + 3) ways to cut each: whole, byte
by byte, one byte and then the rest, and K random ones (a few long pieces
or many short ones, empty ones among them). One of the random ones goes on
with a copy of the stream halfway. Pieces are bytes, so they end inside
UTF-8 characters too.

Profiles are regex_oracle.py's (`parts`, (?u) patterns with parts in byte
mode over broken text, without captures) and three of this file's: `loops`, short
patterns full of loops over three letters, where which byte a match begins
at depends on the most history, and `utf8`, (?u) patterns made of
multi-byte atoms, with Python's str matches as the reference. `chars` is
those atoms in byte mode, where a quantifier repeats a whole character too.

A pattern the stream refuses is a compile error, so the batch asks first:
OUTDIR/admit (or --admit, to share one between batches) runs the same
checks on a parsed pattern at run time. What it refuses is counted by
reason and never silently skipped; so are the texts Python does not
answer for within a second.
"""
import argparse
import collections
import itertools
import os
import random
import re
import signal
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byte_parts
import regex_oracle as ro

ADMIT = r'''
from std.sys import argv
from emberregex.nfa import build_nfa
from emberregex.parser import parse
from emberregex.static_dfa import build_eager_dfa
from emberregex.static_lfdfa import build_lf_dfa
from emberregex.static_rdfa import build_reverse_dfa
from emberregex.stream import _prefix_nfa, _stream_refusal, _table_refusal


def _why(p: String) raises -> String:
    var ast = parse(p)
    var flags = ast.flags
    var nfa = build_nfa(ast^, flags)
    var why = _stream_refusal(nfa)
    if why.byte_length() > 0:
        return why
    var fits = build_eager_dfa(nfa, True).valid and build_lf_dfa(nfa, True).valid and build_reverse_dfa(nfa, True).valid
    return _table_refusal(fits, fits and build_reverse_dfa(_prefix_nfa(nfa), True).valid)


HEX
def main() raises:
    with open(String(argv()[1]), "r") as f:
        for ln in f.read().split("\n"):
            if ln.byte_length() == 0:
                continue
            try:
                print(_why("" if ln == "-" else _unhex(ln)))
            except e:
                print("does not parse")
'''

RUN = r'''
def _spans(sp: List[Tuple[Int, Int]]) -> String:
    var items = List[String]()
    for x in range(len(sp)):
        items.append("[" + String(sp[x][0]) + "," + String(sp[x][1]) + "]")
    return _fold(items)


def _rand(mut x: Int, n: Int) -> Int:
    x = (x * 1103515245 + 12345) & 0x7FFFFFFF
    return (x >> 12) % n


def _cuts(n: Int, way: Int, mut x: Int) -> List[Int]:
    """The ends of the pieces but the last."""
    var out = List[Int]()
    if way == 0 or n == 0:
        return out^
    if way == 1:
        for i in range(1, n):
            out.append(i)
        return out^
    if way == 2:
        out.append(1)
        return out^
    var most = [3, 9, 40, 200, n + 1][_rand(x, 5)]
    var at = _rand(x, most + 1)
    while at < n:
        out.append(at)
        at += _rand(x, most + 1)
    return out^


def run[p: StaticString](pid: Int, inputs: List[Inp], lo: Int):
    if pid < lo:
        return
    var ways = 0
    for k in range(len(inputs)):
        if inputs[k].pat != pid:
            continue
        var b = inputs[k].s.as_bytes()
        var n = len(b)
        var x = SEED + pid * 1000 + k
        var first = String()
        var line = String()
        for way in range(CUTS + 3):
            if way == 1 and n > 3000:
                continue
            var cuts = _cuts(n, way, x)
            var st = RegexStream[p]()
            var got = List[Tuple[Int, Int]]()
            try:
                var at = 0
                for c in range(len(cuts)):
                    got.extend(st.scan(b[at : cuts[c]]))
                    at = cuts[c]
                    if way == 3 and c == len(cuts) // 2:
                        var fork = st.copy()
                        st.reset()
                        st = fork^
                got.extend(st.scan(b[at:]))
                got.extend(st.close())
            except e:
                line += String(" ERROR:", way)
            ways += 1
            var s = _spans(got)
            if way == 0:
                first = s
            elif s != first and line.byte_length() < 2000:
                line += " CUT:"
                for c in range(len(cuts)):
                    line += String(cuts[c]) + ","
                line += ":" + s
        print(String(pid) + " " + String(inputs[k].idx) + " I" + first + line)
    print("WAYS", ways)
'''

U_ATOMS = ["é", "ñ", "日", "本", "a", "b", "(?:é|ab)", "(?:日本|日)", "[α-ω]", "[^a]", ".", "[é-ü]", "[aé日]", "\\w", "[^é]", "(é)", "(?:aé|a)", "😀", "[😀-😎]"]
U_QUANT = ["", "", "", "+", "*", "?", "+?", "*?", "{2}", "{1,3}", "{2,}", "{1,2}?"]
U_EDGE = ["", "", "", "", "^", "(?m)^", "\\b", "\\B", "\\<", "\\b{start-half}"]
U_TAIL = ["", "", "", "", "$", "(?m)$", "\\b", "\\B", "\\>", "\\b{end-half}"]
U_CHARS = "éñ日本ab αβω\nzü😀😅"
L_ATOMS = ["a", "a", "b", "c", "ab", "(?:ab)", "(?:a|bc)", "[ab]", "[^c]", ".", "(?:a|b)", "(b)", "(?:ab?)"]
L_QUANT = ["", "", "*", "*", "+", "+", "?", "*?", "+?", "{0,3}", "{2}", "{2,}"]


def gen_atoms(rng, profile):
    """(library pattern, Python pattern) out of the atoms above."""
    uni = profile == "utf8"
    atoms, quants = (L_ATOMS, L_QUANT) if profile == "loops" else (U_ATOMS, U_QUANT)
    arms = []
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        arms.append("".join(rng.choice(atoms) + rng.choice(quants) for _ in range(rng.randrange(1, 4))))
    body = arms[0] if len(arms) == 1 else "(?:" + "|".join(arms) + ")"
    head, tail = rng.choice(U_EDGE), rng.choice(U_TAIL)
    multi = "(?m)" in head + tail
    head, tail = head.replace("(?m)", ""), tail.replace("(?m)", "")
    flag = "(?m)" if multi else ""
    py = flag + head + body + (tail if multi or tail != "$" else "\\Z")
    py = py if uni else ro.whole_chars(py)
    return ("(?u)" if uni else "") + flag + head + body + tail, ro.WORD_EDGE.sub(lambda m: ro.edge_py(m[0]), py)


def atom_inputs(rng, chars):
    out = []
    for _ in range(20):
        n = rng.choice([2, 4, 8, 8, 16, 40, 120])
        chars = rng.sample(U_CHARS, rng.randrange(2, 7)) if chars else rng.choice(["ab", "abc", "aabbc\n", "aaab", "abc d"])
        out.append("".join(rng.choice(chars) for _ in range(rng.randrange(1, n + 1))))
    return out


def spans(rx, data, uni):
    """`finditer` spans in bytes."""
    if uni == "parts":
        return [m.span() for m in byte_parts.matches(rx, data)]
    if not uni:
        return [m.span() for m in rx.finditer(data)]
    text = data.decode()
    off = [0]
    for ch in text:
        off.append(off[-1] + len(ch.encode()))
    return [(off[m.start()], off[m.end()]) for m in rx.finditer(text)]


def candidates(rng, prof_name):
    """(library pattern, compiled Python pattern, texts), until the profile
    has nothing new."""
    seen = set()
    if prof_name in ("utf8", "loops", "chars"):
        uni = prof_name == "utf8"
        while True:
            lib, py = gen_atoms(rng, prof_name)
            if lib in seen:
                continue
            seen.add(lib)
            yield lib, re.compile(py, re.A) if uni else re.compile(py.encode()), atom_inputs(rng, prof_name != "loops")
    while prof_name == "parts":
        made = byte_parts.Pattern(rng, caps=False)
        if made.lib not in seen and not made.empty:
            seen.add(made.lib)
            texts = [byte_parts.text(rng, rng.choice([8, 12, 60])).decode("utf-8", "surrogateescape") for _ in range(20)]
            yield made.lib, byte_parts.compiled(made), texts
    prof = dict(ro.PROFILES[prof_name])
    ro.SHORT_MODE[0] = bool(prof.get("short"))
    ro.HUGE_P[0] = 0.1
    stale = 0
    while stale < 2000:
        stale += 1
        _, flags, node, ctx = ro.gen_pattern(rng, prof)
        body = ro.render(node, False)
        fl = "(?%s)" % flags if flags else ""
        lib, py = fl + body, fl + ro.render_py(node, flags)
        if len(body) > prof.get("maxlen", 90) or lib in seen:
            continue
        try:
            rx = re.compile(py.encode())
        except (re.error, RecursionError, OverflowError):
            continue
        if rx.groups != ctx.ngroups:
            continue
        seen.add(lib)
        stale = 0
        yield lib, rx, [s for s in ro.gen_inputs(node, flags, body, rng, 20)]


def build(src, binary, a, release):
    pin = ["taskset", "-c", str(a.core)] if a.core is not None else []
    cmd = pin + os.environ.get("EMBER_MOJO", "pixi run mojo").split() + ["build"]
    if not release:
        cmd += ["-D", "ASSERT=all"]
    cmd += ["-I", os.path.abspath(a.pkg) if a.pkg else ro.REPO, os.path.abspath(src), "-o", os.path.abspath(binary)]
    if subprocess.call(cmd, cwd=ro.REPO) != 0:
        sys.exit("build failed: " + src)
    return pin


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seed", type=int)
    ap.add_argument("npatterns", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--profile", default="dfa", choices=sorted(ro.PROFILES) + ["loops", "utf8"])
    ap.add_argument("--cuts", type=int, default=8)
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--pkg")
    ap.add_argument("--core", type=int)
    ap.add_argument("--admit")
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    path = lambda n: os.path.join(os.path.abspath(a.outdir), n)
    helpers = ro.DRIVER_HEAD
    hexes = helpers[helpers.index("def _hexval") : helpers.index("def _ck(")]
    admit = os.path.abspath(a.admit) if a.admit else path("admit")
    if not os.path.exists(admit):
        open(admit + ".mojo", "w").write(ADMIT.replace("HEX", hexes))
        build(admit + ".mojo", admit, a, True)

    rng = random.Random(a.seed)
    signal.signal(signal.SIGALRM, ro._alarm)
    gen = candidates(rng, a.profile)
    pats, refused = [], collections.Counter()
    while len(pats) < a.npatterns and sum(refused.values()) < 40 * a.npatterns:
        some = list(itertools.islice(gen, a.npatterns))
        if not some:
            break
        open(path("ask.txt"), "w").write("\n".join(s[0].encode("utf-8", "surrogateescape").hex() or "-" for s in some) + "\n")
        said = subprocess.run([admit, path("ask.txt")], stdout=subprocess.PIPE, check=True, text=True).stdout.split("\n")[:-1]
        assert len(said) == len(some), "one answer per pattern"
        for s, why in zip(some, said):
            if why:
                refused[why] += 1
            elif len(pats) < a.npatterns:
                pats.append(s)
    ins, exp, late, long_ones = [], {}, 0, 0
    for pid, (lib, rx, texts) in enumerate(pats):
        for k, s in enumerate(texts):
            data = s.encode("utf-8", "surrogateescape")
            try:
                signal.setitimer(signal.ITIMER_REAL, 1.0)
                try:
                    sp = spans(rx, data, a.profile if a.profile == "parts" else a.profile == "utf8")
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except (ro.Timeout, RecursionError):
                late += 1
                continue
            ins.append("%d %d 1 %s" % (pid, k, data.hex()))
            exp[(pid, k)] = (data, ro.fold(["[%d,%d]" % x for x in sp]), len(sp))
            long_ones += len(data) > 3000
    open(path("batch.in"), "w").write("\n".join(ins) + "\n")
    open(path("patterns.txt"), "w").write("\n".join("%d\t%s" % (i, p[0]) for i, p in enumerate(pats)) + "\n")
    head, tail = helpers.split("def run[p: StaticString]")
    head = head.replace("from emberregex import", "from emberregex import RegexStream,", 1)
    src = head + RUN.replace("SEED", str(a.seed)).replace("CUTS", str(a.cuts)) + "\n\n" + tail[tail.index("def load(path") :]
    src += "\n".join("    run[%s](%d, inputs, lo)" % (ro.mojo_lit(p[0]), i) for i, p in enumerate(pats)) + "\n"
    open(path("batch.mojo"), "w").write(src)
    pin = build(path("batch.mojo"), path("batch.bin"), a, a.release)
    rc = subprocess.call(pin + [path("batch.bin"), path("batch.in")], stdout=open(path("got.txt"), "w"))

    got, ways = {}, 0
    for ln in open(path("got.txt")):
        f = ln.rstrip("\n").split(" ", 2)
        if f[0] == "WAYS":
            ways += int(f[1])
        elif len(f) == 3:
            got[(int(f[0]), int(f[1]))] = f[2]
    bad = {}
    for key, (data, want, _) in exp.items():
        g = got.get(key, "MISSING")
        if g != "I" + want:
            bad.setdefault(key[0], []).append((len(data), data, want, g))
    print("refused:", dict(refused))
    print(
        "%s seed %d rc %d: patterns %d texts %d (%d over 3000 bytes, not cut byte by byte) matches %d cuttings %d python-timeouts %d bad patterns %d"
        % (a.profile, a.seed, rc, len(pats), len(exp), long_ones, sum(e[2] for e in exp.values()), ways, late, len(bad))
    )
    for pid in sorted(bad):
        print("=== %r - %d texts" % (pats[pid][0], len(bad[pid])))
        for _, data, want, g in sorted(bad[pid])[: a.show]:
            print("  %r\n     exp %s\n     got %s" % (data[:120], want[:200], g[:300]))
    return 1 if bad or rc else 0


if __name__ == "__main__":
    sys.exit(main())
