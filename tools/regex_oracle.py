r"""Differential fuzz oracle for the single-pattern `Regex`: Python `re`
on bytes, and (optionally) the library's own Pike VM.

One batch = N generated patterns x ~45 inputs each. For every (pattern,
input) the generated Mojo probe prints what `match`, `search`, `search`
at pos 1 / n/2 / n (with `is_match` checked against each), `finditer`
(all group spans), `spans`, `findall`, `replace` (literal and group
template) and `split` return, and `cmp`
checks each field against what Python's `re` gives for the same bytes.
With `--pike` the same verbs also run through `Regex._pike_*` and the
lanes are compared with the Pike VM (patterns it can run: no
backreferences, no atomic groups;
`--pikelook` includes lookaround patterns).

    # one batch, end to end (build with -D ASSERT=all, run, compare)
    python3 tools/regex_oracle.py fuzz 4242 60 /tmp/ro/b1 --profile caps --pike

    # or step by step
    python3 tools/regex_oracle.py gen 4242 60 /tmp/ro/b1 --profile caps --pike
    python3 tools/regex_oracle.py run /tmp/ro/b1 [--release] [--pkg DIR] [--core N]
    python3 tools/regex_oracle.py cmp /tmp/ro/b1
    python3 tools/regex_oracle.py profiles

`run` builds `<dir>/batch.mojo` with `pixi run mojo build` (or the
command in $EMBER_MOJO) from the repository root, `-I .`, or `-I DIR`
with `--pkg DIR` — a directory that holds `emberregex.mojoc` from
`pixi run mojo precompile emberregex -o DIR/emberregex.mojoc`. A batch
of 60-80 patterns builds in 2-4 minutes on one free core against such a
package and runs in seconds. A pattern the library fails to compile is
dropped from the batch and reported (`dropped.txt`): Python compiled it,
so that is a finding too. `--release` drops `-D ASSERT=all`; a lifetime
or bounds bug can show in one build only, so a capture-heavy batch is
worth running in both (copy the directory, `run --release`, and compare
the two `got.txt`).

Profiles (`--profile`, see PROFILES) weight the templates: `default`,
`dfa`, `caps`, `bt`, `anchors`, `lazyq` (grammar plus lane-directed
shapes), `chars` (the default mix with characters of two to four bytes,
quantified in every spelling; the other grammar profiles have a few; best
with `--allbytes`), `nl` / `nlc` / `nlmix` (nullable loop bodies), `cata` / `cata2`
/ `lookcata` (budget and stack exhaustion, Pike fallback), `real` /
`idiom` / `idiomcap` (real-world shapes), `lanes2` / `sandwich` /
`run` / `tokens` / `lead` / `shortlit` / `longlit` / `scan` / `window` / `heads` / `words` / `lists` / `fields` / `ahead` / `ends` / `wbm` / `capbt` / `bigalt` / `look` (one lane or
one hazard each), `parts` ((?u) patterns with parts in byte mode, over
whole, truncated and stray sequences; Python gets the pattern spelled out
in bytes, and its matches go through the rule of tools/byte_parts.py), and the hand-written tables `misc` / `edge` / `bytes`
(a place to park a reproducer's neighbours).

What the oracle deliberately mirrors instead of flagging (README,
"Differences from Python re"): `$` without (?m) is end of input (Python's
`\Z`); the iteration verbs have Rust's rules for empty matches (`matches`):
none right behind a match, and after one the search resumes one position on
(Python retries a non-empty match at the same position); `findall`
returns group 1 alone when there are several; `\B` on the empty string; a
quantifier repeats a whole character of several bytes, for which Python
gets a group (`whole_chars`).

Inputs are bytes: ASCII, valid UTF-8, and raw bytes that are not UTF-8
at all, from empty to 70 KB, with the pattern's own samples placed at
SIMD-boundary offsets; the string-returning verbs run on the ASCII ones
(on all of them with `--allbytes`).
A failed call must also hand back the pristine no-match value (every
slot -1), which the probe flags as `-dirtyslots`.

Not covered: (?u) / UTF-8 mode outside of `parts`, RegexSet (see tools/set_fuzz.py), the
RegexFlags parameter form.
"""
import argparse
import os
import random
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byte_parts

LIT_COMMON = "abc"
LIT_MORE = "abcabcxyz01 _-.@AB"
LIT_RARE = "\n\t,;:/=<>\"'#"
META = set(".^$*+?()[]{}|\\")


PY_MULTILINE = [False]


class Node:
    __slots__ = ("k", "a", "b", "c", "d")

    def __init__(self, k, a=None, b=None, c=None, d=None):
        self.k, self.a, self.b, self.c, self.d = k, a, b, c, d


def esc_lit(ch):
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch in META:
        return "\\" + ch
    return ch


def esc_cls(ch):
    if ch == "\n":
        return "\\n"
    if ch == "\t":
        return "\\t"
    if ch in "\\]^-[":
        return "\\" + ch
    return ch


SHORT = {
    "\\d": lambda c: c.isdigit() and ord(c) < 128,
    "\\w": lambda c: (c.isalnum() and ord(c) < 128) or c == "_",
    "\\s": lambda c: c in " \t\n\r\f\v",
}
SAMPLE_ALPHA = list("abcxyzABC019 _-.@\n\t\v,;:/=<>\"'#~")


class Ctx:
    def __init__(self, rng, prof):
        self.rng = rng
        self.prof = prof
        self.ngroups = 0
        self.closed = []  # closed capture group indices
        self.names = 0
        self.in_look = 0
        self.has_backref = False
        self.has_look = False

    def in_look_behind(self):
        # Lookbehind bodies are built from literals and sets only (see
        # `gen`), so a repetition is never generated inside one.
        return False


POSIX = {
    "alpha": "a-zA-Z",
    "digit": "0-9",
    "alnum": "a-zA-Z0-9",
    "upper": "A-Z",
    "lower": "a-z",
    "space": " \\t\\n\\r\\f\\v",
    "xdigit": "0-9a-fA-F",
    "word": "\\w",
    "punct": "!-/:-@\\[-`{-~",
}


def mk_exotic_set(ctx):
    rng = ctx.rng
    r = rng.random()
    if r < 0.4:
        name = rng.choice(list(POSIX))
        neg = rng.random() < 0.2
        extra = rng.choice(["", "", "_", "a", "0-9"])
        return Node("set", "[" + ("^" if neg else "") + "[:" + name + ":]" + extra + "]", "[" + ("^" if neg else "") + POSIX[name] + extra + "]")
    if r < 0.6:
        ch = rng.choice("abc AZ09_")
        return Node("set", "\\x%02x" % ord(ch), None)
    if r < 0.8:
        lo, hi = rng.choice([(0x61, 0x63), (0x41, 0x5A), (0x30, 0x39), (0x20, 0x7E), (0x00, 0x7F), (0x80, 0xFF), (0x00, 0xFF)])
        neg = rng.random() < 0.2
        return Node("set", "[%s\\x%02x-\\x%02x]" % ("^" if neg else "", lo, hi), None)
    if r < 0.9:
        return Node("set", rng.choice(["[^\\s\\S]", "[\\s\\S]", "[^\\w\\W]", "[\\d\\D]", "[^\\x00-\\xff]"]), None)
    return Node("set", rng.choice(["\\101", "\\t", "[\\t ]", "[\\n]", "\\.", "\\v", "[\\v-\\r]"]), None)


def mk_set(ctx):
    rng = ctx.rng
    r = rng.random()
    if rng.random() < ctx.prof.get("exotic", 0.06):
        return mk_exotic_set(ctx)
    if r < 0.12:
        return Node("set", ".", None)
    if r < 0.34:
        s = rng.choice(["\\d", "\\w", "\\s", "\\D", "\\W", "\\S", "\\d", "\\w"])
        return Node("set", s, None)
    neg = rng.random() < 0.25
    items = []
    for _ in range(rng.choice([1, 1, 2, 2, 3, 4])):
        q = rng.random()
        if q < 0.5:
            items.append(esc_cls(rng.choice(LIT_MORE + LIT_COMMON * 3 + LIT_RARE)))
        elif q < 0.8:
            lo, hi = rng.choice(
                [("a", "c"), ("a", "z"), ("0", "9"), ("A", "Z"), ("b", "y"), ("a", "b"), ("0", "1"), (" ", "/")]
            )
            items.append(lo + "-" + hi)
        else:
            items.append(rng.choice(["\\d", "\\w", "\\s", "\\D", "\\W", "\\S"]))
    return Node("set", "[" + ("^" if neg else "") + "".join(items) + "]", None)


def mk_lit(ctx, n=None):
    rng = ctx.rng
    if n is None:
        n = rng.choice([1, 1, 1, 2, 2, 3, 4, 6])
    out = []
    for _ in range(n):
        q = rng.random()
        if q < 0.6:
            ch = rng.choice(LIT_COMMON)
        elif q < 0.95:
            ch = rng.choice(LIT_MORE)
        else:
            ch = rng.choice(LIT_RARE)
        out.append(Node("lit", ch))
    if len(out) == 1:
        return out[0]
    return Node("cat", out)


def mk_quant(ctx, big=False):
    rng = ctx.rng
    r = rng.random()
    if r < 0.2:
        lo, hi = 0, None
    elif r < 0.4:
        lo, hi = 1, None
    elif r < 0.55:
        lo, hi = 0, 1
    elif r < 0.65:
        lo = rng.choice([0, 1, 2, 3, 5])
        hi = lo
    elif r < 0.75:
        lo = rng.choice([0, 1, 2, 3])
        hi = None
    elif r < 0.9:
        lo = rng.choice([0, 0, 1, 2, 3])
        hi = lo + rng.choice([1, 1, 2, 3, 5])
    else:
        lo = rng.choice([0, 1, 2])
        hi = lo + rng.choice([1, 2, 4])
    if big and rng.random() < 0.6:
        lo = rng.choice([0, 1, 3, 8])
        hi = rng.choice([None, lo, lo + 7, 16, 30, 40, 64])
        if hi is not None and hi < lo:
            hi = lo
    lazy = rng.random() < ctx.prof.get("lazy", 0.18)
    return lo, hi, lazy


def gen(ctx, depth):
    rng = ctx.rng
    p = ctx.prof
    r = rng.random()
    if depth <= 0:
        return mk_lit(ctx, 1) if r < 0.55 else mk_set(ctx)
    w = [
        ("lit", p.get("w_lit", 3.0)),
        ("set", p.get("w_set", 2.0)),
        ("cat", p.get("w_cat", 3.0)),
        ("alt", p.get("w_alt", 1.6)),
        ("rep", p.get("w_rep", 2.6)),
        ("grp", p.get("w_grp", 1.4)),
        ("anc", p.get("w_anc", 0.5)),
        ("ref", p.get("w_ref", 0.25)),
        ("look", p.get("w_look", 0.25)),
        ("empty", p.get("w_empty", 0.12)),
    ]
    tot = sum(x[1] for x in w)
    t = rng.random() * tot
    kind = "lit"
    for k, wt in w:
        if t < wt:
            kind = k
            break
        t -= wt
    if kind == "lit":
        return mk_lit(ctx)
    if kind == "set":
        return mk_set(ctx)
    if kind == "cat":
        return Node("cat", [gen(ctx, depth - 1) for _ in range(rng.choice([2, 2, 3, 3, 4]))])
    if kind == "alt":
        n = rng.choice([2, 2, 2, 3, 4])
        alts = [gen(ctx, depth - 1) for _ in range(n)]
        if rng.random() < p.get("empty_alt", 0.1):
            alts.insert(rng.randrange(len(alts) + 1), Node("empty"))
        return Node("alt", alts)
    if kind == "rep":
        sub = gen(ctx, depth - 1)
        lo, hi, lazy = mk_quant(ctx, big=rng.random() < p.get("big", 0.06))
        if sub.k in ("cat", "alt", "rep", "anc", "empty", "ref", "look") or (sub.k == "lit" and False):
            if rng.random() < 0.45 and not ctx.in_look_behind():
                sub = wrap_cap(ctx, sub)
            else:
                sub = Node("grp", sub, "non")
        return Node("rep", sub, lo, hi, lazy)
    if kind == "grp":
        if rng.random() < p.get("cap", 0.65):
            # reserve index before generating children (python numbering = open-paren order)
            idx = ctx.ngroups + 1
            ctx.ngroups = idx
            named = rng.random() < 0.15
            sub = gen(ctx, depth - 1)
            ctx.closed.append(idx)
            return Node("grp", sub, "named" if named else "cap", idx)
        if rng.random() < p.get("scoped", 0.08):
            return Node("grp", gen(ctx, depth - 1), "fl:" + rng.choice(["i", "-i", "s", "-s", "m", "i", "is"]))
        return Node("grp", gen(ctx, depth - 1), "non")
    if kind == "anc":
        return Node("anc", rng.choice(["^", "$", "\\b", "\\B", "\\b", "^", "$", "\\A", "\\z"]))
    if kind == "ref":
        if ctx.closed and ctx.in_look == 0:
            ctx.has_backref = True
            return Node("ref", rng.choice(ctx.closed))
        return mk_lit(ctx, 1)
    if kind == "look":
        if ctx.in_look:
            return mk_set(ctx)
        ctx.has_look = True
        ahead = rng.random() < 0.55
        neg = rng.random() < 0.45
        if ahead:
            ctx.in_look += 1
            saved = list(ctx.closed)
            sub = gen(ctx, min(depth - 1, 2))
            # groups closed inside a lookahead stay referencable in python only
            # for positive lookahead; keep it simple: never reference them.
            ctx.closed = saved
            ctx.in_look -= 1
            return Node("look", sub, True, neg)
        # fixed-width lookbehind
        n = rng.choice([1, 1, 2, 3])
        parts = []
        for _ in range(n):
            parts.append(mk_lit(ctx, 1) if rng.random() < 0.6 else mk_set(ctx))
        sub = parts[0] if n == 1 else Node("cat", parts)
        if rng.random() < 0.2:
            alt2 = [mk_lit(ctx, 1) if rng.random() < 0.6 else mk_set(ctx) for _ in range(n)]
            sub = Node("alt", [sub, alt2[0] if n == 1 else Node("cat", alt2)])
        return Node("look", sub, False, neg)
    return Node("empty")




def wrap_cap(ctx, sub):
    # NOTE: numbering by open-paren order: the sub was already generated, so any
    # groups inside it have smaller indices than this new one. Renumber: shift.
    inner = collect_groups(sub)
    if not inner:
        idx = ctx.ngroups + 1
        ctx.ngroups = idx
        ctx.closed.append(idx)
        return Node("grp", sub, "cap", idx)
    # wrapping around existing groups would break open-paren order; stay non-capturing
    return Node("grp", sub, "non")


def collect_groups(n):
    out = []
    if n.k == "grp":
        if n.b in ("cap", "named"):
            out.append(n.c)
        out += collect_groups(n.a)
    elif n.k in ("cat", "alt"):
        for x in n.a:
            out += collect_groups(x)
    elif n.k in ("rep", "look"):
        out += collect_groups(n.a)
    return out


def raw_to_py(t, dollar):
    """A hand-written pattern as Python reads it: `\\z` -> `\\Z`, and with
    `dollar` (no (?m)) `$` -> `\\Z` outside classes — the library's `$` is
    end of input."""
    out = []
    i = 0
    incls = False
    while i < len(t):
        c = t[i]
        if c == "\\" and i + 1 < len(t):
            out.append("\\Z" if t[i + 1] == "z" and not incls else t[i : i + 2])
            i += 2
            continue
        if incls:
            if c == "]":
                incls = False
        elif c == "[":
            incls = True
            if i + 1 < len(t) and t[i + 1] == "^":
                out.append("[^")
                i += 2
                if i < len(t) and t[i] == "]":
                    out.append("]")
                    i += 1
                continue
        elif c == "$" and dollar:
            out.append("\\Z")
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


CLASS = re.compile(r"\[\^?\]?(?:\\.|\[:\^?\w+:\]|[^\]\\])*\]", re.S)


def midway(t, multiline=False, py=False):
    """`t` with each flag group that stands behind content (`a(?i)b|c`),
    which holds for the rest of its group, spelled as the scoped groups it
    means: `a(?i:b)|(?i:c)`. Python knows no other spelling. With `py`,
    `$` and `\\z` become `\\Z` where (?m) is off (at the head: unless
    `multiline`)."""
    out = []
    stack = []
    f = dict(add="", rem="", open=False, m=multiline, x=False)

    def close():
        if f["open"]:
            out.append(")")
        f["open"] = False

    def reopen():
        if f["add"] or f["rem"]:
            out.append("(?%s%s:" % (f["add"], f["rem"] and "-" + f["rem"]))
            f["open"] = True

    def modes(g, on, off):
        for c in "mx":
            g[c] = (g[c] or c in on) and c not in off

    i = 0
    while i < len(t):
        c = t[i]
        if c == "\\":
            out.append("\\Z" if py and t[i + 1 : i + 2] == "z" else t[i : i + 2])
            i += 2
        elif c == "[":
            m = CLASS.match(t, i)
            out.append(m[0])
            i = m.end()
        elif c == "#" and f["x"]:
            j = t.find("\n", i)
            out.append(t[i:] + "\n" if j < 0 else t[i : j + 1])
            i = len(t) if j < 0 else j + 1
        elif c == "(":
            m = re.match(r"\(\?([a-zA-Z]*)-?((?:(?<=-)[a-zA-Z]+)?)([:)])", t[i:])
            if m and m[3] == ")":
                on, off = m[1], m[2]
                close()
                f["add"] = "".join(x for x in dict.fromkeys(f["add"] + on) if x not in off)
                f["rem"] = "".join(x for x in dict.fromkeys(f["rem"] + off) if x not in f["add"])
                modes(f, on, off)
                reopen()
                i += m.end()
                continue
            stack.append(f)
            f = dict(f, add="", rem="", open=False)
            if m:
                modes(f, m[1], m[2])
            out.append(m[0] if m else "(")
            i += m.end() if m else 1
        elif c in "|)":
            close()
            if c == ")" and stack:
                f = stack.pop()
            out.append(c)
            if c == "|":
                reopen()
            i += 1
        else:
            out.append("\\Z" if py and c == "$" and not f["m"] else c)
            i += 1
    close()
    return "".join(out)


MIDWAY = ["i", "i", "i", "-i", "s", "-s", "m", "-m", "x", "-x", "is", "i-s", "im", "s-i"]


def sprinkle(n, rng, flags=MIDWAY, p=0.3):
    """`n` with flag groups between its parts."""
    if n.k == "alt":
        arms = [sprinkle(x, rng, flags, p) for x in n.a]
        return Node("alt", [Node("cat", [Node("mf", rng.choice(flags)), x]) if rng.random() < p / 3 else x for x in arms])
    if n.k == "cat":
        out = []
        for x in n.a:
            if rng.random() < p:
                out.append(Node("mf", rng.choice(flags)))
            out.append(sprinkle(x, rng, flags, p))
        return Node("cat", out)
    if n.k in ("grp", "rep", "look"):
        return Node(n.k, sprinkle(n.a, rng, flags, p), n.b, n.c, n.d)
    return n


# The word edges, which Python lacks, as assertions it has.
WORD_EDGE = re.compile(r"\\[<>]|\\b\{(start|end)(-half)?\}")


def edge_py(edge):
    start = edge in ("\\<", "\\b{start}", "\\b{start-half}")
    half = r"(?<!\w)" if start else r"(?!\w)"
    return half if "half" in edge else "(?:%s%s)" % (half, r"(?=\w)" if start else r"(?<=\w)")


def word_edges(n, rng, p=0.4):
    """`n` with word edges for some of its `\\b` and `\\B`."""
    if n.k == "anc" and n.a in ("\\b", "\\B") and rng.random() < p:
        return Node("anc", rng.choice(["\\<", "\\>", "\\b{start}", "\\b{end}", "\\b{start-half}", "\\b{end-half}"]))
    if n.k in ("alt", "cat"):
        return Node(n.k, [word_edges(x, rng, p) for x in n.a])
    if n.k in ("grp", "rep", "look"):
        return Node(n.k, word_edges(n.a, rng, p), n.b, n.c, n.d)
    return n


CHARS = "ééÉèñ日本😀ß"


def multibyte(n, rng, p=0.45):
    """`n` with characters of several bytes for some of its literals, and
    for some of the sets a quantifier repeats. `b` is another spelling."""
    if n.k == "lit" and rng.random() < p:
        ch = rng.choice(CHARS)
        return Node("lit", ch, rng.choice([None] * 7 + ["\\" + ch, "\\Q%s\\E" % ch, ch + "(?#c)", "\\x{%x}" % ord(ch), ("\\u%04x" if ord(ch) < 0x10000 else "\\U%08x") % ord(ch)]))
    if n.k == "rep" and n.a.k in ("lit", "set") and rng.random() < p:
        return Node("rep", multibyte(Node("lit", "a"), rng, 1), n.b, n.c, n.d)
    if n.k in ("alt", "cat"):
        return Node(n.k, [multibyte(x, rng, p) for x in n.a])
    if n.k in ("grp", "rep", "look"):
        return Node(n.k, multibyte(n.a, rng, p), n.b, n.c, n.d)
    return n


_REPEATED = re.compile(r"\\.|" + CLASS.pattern + r"|([^\x00-\x7f])(?=(?:\(\?#[^)]*\))*[*+?{])", re.S)


def whole_chars(t):
    """A byte-mode pattern for Python, where a quantifier repeats the last
    BYTE of the character before it: `é+` becomes `(?:é)+`."""
    return _REPEATED.sub(lambda m: "(?:%s)" % m[1] if m[1] else m[0], t)


def render(n, py=False):
    k = n.k
    if k == "mf":
        return "(?%s)" % n.a
    if k == "raw":
        if py:
            return raw_to_py(n.a, not PY_MULTILINE[0] and "(?m)" not in n.a)
        return n.a
    if k == "lit":
        return n.b if n.b and not py else esc_lit(n.a)
    if k == "set":
        return n.b if (py and n.b) else n.a
    if k == "cat":
        out = []
        for x in n.a:
            s = render(x, py)
            if x.k == "alt":
                s = "(?:" + s + ")"
            out.append(s)
        return "".join(out)
    if k == "alt":
        return "|".join(render(x, py) for x in n.a)
    if k == "rep":
        s = render(n.a, py)
        if n.a.k in ("cat", "alt", "rep", "anc", "empty", "ref", "look"):
            s = "(?:" + s + ")"
        lo, hi, lazy = n.b, n.c, n.d
        if (lo, hi) == (0, None):
            q = "*"
        elif (lo, hi) == (1, None):
            q = "+"
        elif (lo, hi) == (0, 1):
            q = "?"
        elif hi is None:
            q = "{%d,}" % lo
        elif hi == lo:
            q = "{%d}" % lo
        else:
            q = "{%d,%d}" % (lo, hi)
        return s + q + ("?" if lazy else "")
    if k == "grp":
        s = render(n.a, py)
        if n.b == "non":
            return "(?:" + s + ")"
        if n.b.startswith("fl:"):
            fl = n.b[3:]
            on, _, off = fl.partition("-")
            saved = PY_MULTILINE[0]
            if "m" in on:
                PY_MULTILINE[0] = True
            if "m" in off:
                PY_MULTILINE[0] = False
            s = render(n.a, py)
            PY_MULTILINE[0] = saved
            return "(?" + fl + ":" + s + ")"
        if n.b == "named":
            return "(?P<n%d>" % n.c + s + ")"
        return "(" + s + ")"
    if k == "anc":
        if py and n.a == "\\z":
            return "\\Z"
        if py and n.a == "$" and not PY_MULTILINE[0]:
            return "\\Z"
        return edge_py(n.a) if py and WORD_EDGE.fullmatch(n.a) else n.a
    if k == "ref":
        return "\\%d" % n.a
    if k == "look":
        return "(?" + ("" if n.b else "<") + ("!" if n.c else "=") + render(n.a, py) + ")"
    if k == "empty":
        return ""
    raise ValueError(k)


def set_sample(spec, rng, flags):
    if spec == ".":
        cands = [c for c in SAMPLE_ALPHA if c != "\n" or "s" in flags]
        return rng.choice(cands)
    try:
        rx = re.compile(spec.encode(), re.S)
    except re.error:
        return "a"
    cands = [c for c in SAMPLE_ALPHA if rx.fullmatch(c.encode())]
    if not cands:
        return ""
    # prefer common letters
    pref = [c for c in cands if c in "abc"]
    if pref and rng.random() < 0.6:
        return rng.choice(pref)
    return rng.choice(cands)


def sample(n, rng, flags, groups, budget):
    k = n.k
    if k == "raw":
        seeds, alpha = n.c, n.d
        r = rng.random()
        if r < 0.7 and seeds:
            x = rng.choice(seeds)
            if rng.random() < 0.2:
                x = mutate(x, rng)
            return x
        return "".join(rng.choice(alpha) for _ in range(rng.choice([1, 2, 3, 5, 8, 13, 30])))
    if k == "lit":
        ch = n.a
        if "i" in flags and rng.random() < 0.5:
            ch = ch.swapcase()
        if ch > "\x7f" and rng.random() < 0.06:  # cut short, or its last byte twice
            b = n.a.encode()
            ch = rng.choice([b[:-1], b[1:], b + b[-1:]]).decode("utf-8", "surrogateescape")
        return ch
    if k == "set":
        return set_sample(n.b or n.a, rng, flags)
    if k == "cat":
        return "".join(sample(x, rng, flags, groups, budget) for x in n.a)
    if k == "alt":
        return sample(rng.choice(n.a), rng, flags, groups, budget)
    if k == "rep":
        lo, hi = n.b, n.c
        if hi is None:
            cnt = lo + rng.choice([0, 0, 1, 1, 2, 3, 5])
        else:
            cnt = rng.choice([lo, hi, rng.randint(lo, hi)])
        cnt = min(cnt, budget[0])
        out = []
        for _ in range(cnt):
            out.append(sample(n.a, rng, flags, groups, budget))
        budget[0] = max(1, budget[0] - cnt // 4)
        return "".join(out)
    if k == "grp":
        s = sample(n.a, rng, flags, groups, budget)
        if n.b in ("cap", "named"):
            groups[n.c] = s
        return s
    if k == "anc":
        return ""
    if k == "ref":
        s = groups.get(n.a, "")
        if "i" in flags and rng.random() < 0.4:
            s = s.swapcase()
        return s
    # "look", "mf"
    return ""


# ---------------------------------------------------------------------------
# Lane-directed templates. Each returns a Node.


def lit_word(ctx, lo=2, hi=8):
    rng = ctx.rng
    n = rng.randint(lo, hi)
    alpha = rng.choice(["abc", "abcxyz", "abcdefghij", "ab", "GETPOS /", "abc01._-"])
    return Node("cat", [Node("lit", rng.choice(alpha)) for _ in range(n)])


def cls_loop(ctx):
    rng = ctx.rng
    s = rng.choice(["\\w", "\\d", "[a-z]", "[a-c]", "[^ ]", "[^\\n]", ".", "\\S", "[ab]", "[a-z0-9_]", "[^\"]", "\\s"])
    lo, hi, lazy = rng.choice([(1, None), (0, None), (1, None), (2, None), (1, 5), (0, 3), (0, 1), (3, 3)]) + (
        rng.random() < ctx.prof.get("lazy", 0.18),
    )
    return Node("rep", Node("set", s), lo, hi, lazy)


def t_pure_literal(ctx):
    return lit_word(ctx, 1, 12)


def t_prefix(ctx):
    return Node("cat", [lit_word(ctx, 1, 5), gen(ctx, 2)])


def t_inner(ctx):
    rng = ctx.rng
    parts = [cls_loop(ctx), lit_word(ctx, 2, 5)]
    if rng.random() < 0.6:
        parts.append(cls_loop(ctx))
    if rng.random() < 0.3:
        parts.insert(0, Node("anc", rng.choice(["\\b", "^"])))
    if rng.random() < 0.3:
        parts.append(Node("anc", rng.choice(["\\b", "$"])))
    return Node("cat", parts)


def t_teddy(ctx):
    rng = ctx.rng
    n = rng.randint(2, 8)
    words = []
    base = None
    for _ in range(n):
        if base is not None and rng.random() < 0.35:
            # prefix / extension of an earlier word: leftmost-first matters
            w = Node("cat", list(base.a[: rng.randint(1, len(base.a))]) + ([Node("lit", rng.choice("abcx"))] if rng.random() < 0.5 else []))
        else:
            w = lit_word(ctx, 1, 6)
        base = w if rng.random() < 0.5 or base is None else base
        words.append(w)
    alt = Node("alt", words)
    r = rng.random()
    if r < 0.5:
        return alt
    if r < 0.75:
        return Node("cat", [Node("grp", alt, "non"), gen(ctx, 2)])
    if r < 0.9:
        return Node("cat", [Node("anc", "\\b"), Node("grp", alt, "non"), Node("anc", "\\b")])
    idx = ctx.ngroups + 1
    ctx.ngroups = idx
    ctx.closed.append(idx)
    return Node("cat", [Node("grp", alt, "cap", idx), gen(ctx, 1)])


def t_alt_nonlit(ctx):
    rng = ctx.rng
    return Node("alt", [Node("cat", [gen(ctx, 1), cls_loop(ctx)]) if rng.random() < 0.6 else gen(ctx, 2) for _ in range(rng.randint(2, 4))])


def t_overflow(ctx):
    rng = ctx.rng
    k = rng.randint(7, 10)
    cls = rng.choice(["[ab]", "\\w", "[a-c]", "."])
    hit = rng.choice(["a", "b", "[ab]"])
    parts = [
        Node("rep", Node("set", cls), 0, None, False),
        Node("set", hit) if hit.startswith("[") else Node("lit", hit),
        Node("rep", Node("set", cls), k, k if rng.random() < 0.7 else k + 3, rng.random() < 0.1),
    ]
    if rng.random() < 0.4:
        parts.append(Node("lit", rng.choice("cx")))
    if rng.random() < 0.25:
        parts.insert(0, lit_word(ctx, 1, 3))
    return Node("cat", parts)


def t_onepass(ctx):
    rng = ctx.rng

    def cap(sub):
        idx = ctx.ngroups + 1
        ctx.ngroups = idx
        ctx.closed.append(idx)
        return Node("grp", sub, "cap", idx)

    r = rng.random()
    if r < 0.35:
        # (?:(a+)|(b+)|c)*d
        alts = []
        for ch in rng.sample("abcxy01", rng.randint(2, 4)):
            body = Node("rep", Node("lit", ch), 1, None, False) if rng.random() < 0.5 else Node("lit", ch)
            alts.append(cap(body) if rng.random() < 0.7 else body)
        loop = Node("rep", Node("grp", Node("alt", alts), "non"), rng.choice([0, 1]), None, False)
        return Node("cat", [loop, Node("lit", rng.choice("d;.z"))])
    if r < 0.6:
        # key=value;
        return Node(
            "cat",
            [
                cap(Node("rep", Node("set", rng.choice(["\\w", "[a-z]"])), 1, None, False)),
                Node("lit", rng.choice("=:")),
                cap(Node("rep", Node("set", rng.choice(["\\d", "[^;]", "[0-9a-f]"])), rng.choice([0, 1]), None, False)),
                Node("lit", ";"),
            ],
        )
    if r < 0.8:
        inner = Node("alt", [Node("lit", "a"), Node("lit", "b"), Node("cat", [Node("lit", "c"), Node("lit", "d")])])
        return Node("cat", [cap(Node("rep", Node("grp", inner, "non"), 1, None, False)), Node("lit", rng.choice("xz."))])
    inner = Node("alt", [cap(Node("lit", "a")), Node("cat", [Node("lit", "b"), cap(Node("rep", Node("set", "\\d"), 0, None, False))])])
    return Node("cat", [Node("rep", Node("grp", inner, "non"), 0, None, False), Node("lit", "c")])


def t_ladder(ctx):
    rng = ctx.rng
    r = rng.random()
    if r < 0.3:
        q = rng.choice(["\"", "'", "<"])
        cls = "[^%s]" % esc_cls(q)
        return Node("cat", [Node("lit", q), Node("rep", Node("set", cls), 0, rng.choice([16, 20, 30, 40]), False), Node("lit", q if q != "<" else ">")])
    if r < 0.55:
        lo = rng.choice([0, 1, 2, 10])
        hi = rng.choice([17, 33, 50, 64])
        return Node("cat", [Node("rep", Node("lit", "a") if rng.random() < 0.5 else Node("set", rng.choice(["\\d", "[ab]", "\\w"])), lo, hi, rng.random() < 0.15), Node("lit", rng.choice("b;x"))])
    if r < 0.75:
        body = Node("grp", lit_word(ctx, 2, 3), "non")
        return Node("cat", [Node("rep", body, rng.choice([1, 3]), rng.choice([8, 20, None]), False), gen(ctx, 1)])
    oct_ = Node("rep", Node("set", "\\d"), 1, 3, False)
    return Node("cat", [oct_, Node("rep", Node("grp", Node("cat", [Node("lit", "."), Node("rep", Node("set", "\\d"), 1, 3, False)]), "non"), 3, 3, False)])


def t_anchor(ctx):
    rng = ctx.rng
    body = gen(ctx, 2)
    r = rng.random()
    if r < 0.3:
        return Node("cat", [Node("anc", "^"), body, Node("anc", "$")])
    if r < 0.45:
        return Node("cat", [Node("anc", "^"), body])
    if r < 0.6:
        return Node("cat", [body, Node("anc", "$")])
    if r < 0.8:
        return Node("cat", [Node("anc", "\\b"), body, Node("anc", rng.choice(["\\b", "\\B"]))])
    if r < 0.9:
        return Node("cat", [Node("anc", "\\A"), body, Node("anc", "\\z")])
    return Node("cat", [Node("anc", rng.choice(["\\B", "\\b"])), body])


def t_backref(ctx):
    rng = ctx.rng
    idx = ctx.ngroups + 1
    ctx.ngroups = idx
    inner = rng.choice([cls_loop(ctx), gen(ctx, 1), Node("alt", [lit_word(ctx, 1, 2), lit_word(ctx, 1, 2)])])
    ctx.closed.append(idx)
    ctx.has_backref = True
    g = Node("grp", inner, "cap", idx)
    ref = Node("ref", idx)
    if rng.random() < 0.4:
        ref = Node("rep", ref, *rng.choice([(1, None, False), (0, None, False), (0, 1, False), (2, 2, False), (1, None, True)]))
    parts = [g]
    if rng.random() < 0.4:
        parts.append(gen(ctx, 1))
    parts.append(ref)
    if rng.random() < 0.3:
        parts.append(gen(ctx, 1))
    return Node("cat", parts)


def t_look(ctx):
    rng = ctx.rng
    ctx.has_look = True
    r = rng.random()
    if r < 0.3:
        return Node("cat", [gen(ctx, 1), Node("look", gen(ctx, 1), True, rng.random() < 0.5), gen(ctx, 1)])
    if r < 0.6:
        lb = Node("look", mk_lit(ctx, rng.choice([1, 2])) if rng.random() < 0.6 else mk_set(ctx), False, rng.random() < 0.5)
        return Node("cat", [lb, gen(ctx, 2)])
    if r < 0.8:
        return Node("cat", [Node("look", gen(ctx, 1), True, rng.random() < 0.5), cls_loop(ctx)])
    return Node("cat", [cls_loop(ctx), Node("look", mk_lit(ctx, 1), False, rng.random() < 0.5), gen(ctx, 1)])


def t_lazy(ctx):
    rng = ctx.rng
    r = rng.random()
    if r < 0.3:
        o, c = rng.choice([("<", ">"), ("\"", "\""), ("a", "b"), ("ab", "ba")])
        dot = Node("set", rng.choice([".", "[^>]", "\\w", "[ab]"]))
        return Node("cat", [Node("cat", [Node("lit", x) for x in o]), Node("rep", dot, rng.choice([0, 1]), rng.choice([None, None, 5]), True), Node("cat", [Node("lit", x) for x in c])])
    if r < 0.6:
        return Node("cat", [Node("rep", gen(ctx, 1), 1, None, True), gen(ctx, 1)])
    if r < 0.8:
        return Node("cat", [Node("rep", Node("grp", Node("alt", [mk_lit(ctx, 1), mk_lit(ctx, 2)]), "non"), 0, None, True), mk_lit(ctx, 1)])
    return Node("cat", [Node("rep", Node("set", "."), 2, 5, True), mk_lit(ctx, 1), Node("rep", Node("set", "\\w"), 0, 1, True)])


def t_emptyish(ctx):
    rng = ctx.rng

    def cap(sub):
        idx = ctx.ngroups + 1
        ctx.ngroups = idx
        ctx.closed.append(idx)
        return Node("grp", sub, "cap", idx)

    a = Node("lit", rng.choice("ab"))
    choices = [
        lambda: Node("alt", [a, Node("empty")]),
        lambda: Node("alt", [Node("empty"), a]),
        lambda: cap(Node("empty")),
        lambda: Node("grp", Node("empty"), "non"),
        lambda: Node("rep", a, 0, None, rng.random() < 0.3),
        lambda: Node("rep", cap(Node("alt", [a, Node("empty")])), 1, None, False),
        lambda: Node("rep", cap(Node("rep", a, 0, None, False)), 0, None, False),
        lambda: Node("rep", cap(Node("rep", a, 0, 1, False)), 0, None, False),
        lambda: Node("anc", "\\b"),
        lambda: Node("anc", "\\B"),
        lambda: Node("anc", "^"),
        lambda: Node("anc", "$"),
        lambda: Node("cat", [Node("anc", "^"), Node("anc", "$")]),
        lambda: Node("cat", [Node("anc", "^"), Node("rep", a, 0, None, False), Node("anc", "$")]),
        lambda: Node("rep", a, 0, 1, rng.random() < 0.5),
        lambda: Node("cat", [Node("rep", a, 0, None, False), Node("rep", Node("lit", "b"), 0, 1, False)]),
        lambda: Node("cat", [cap(Node("rep", a, 0, None, False)), cap(Node("rep", Node("lit", "b"), 0, None, True))]),
        lambda: Node("alt", [Node("anc", "\\b"), a]),
        lambda: Node("cat", [Node("rep", Node("set", "\\d"), 0, None, False), Node("anc", "\\b")]),
        lambda: Node("alt", [Node("empty"), Node("empty")]),
        lambda: Node("rep", Node("grp", Node("alt", [a, Node("anc", "$")]), "non"), 0, None, False),
    ]
    return rng.choice(choices)()


def t_random(ctx):
    return gen(ctx, ctx.rng.choice([2, 3, 3, 4]))


def t_capture(ctx):
    rng = ctx.rng

    def cap(mk):
        idx = ctx.ngroups + 1
        ctx.ngroups = idx
        sub = mk()
        ctx.closed.append(idx)
        return Node("grp", sub, "cap", idx)

    r = rng.random()
    if r < 0.2:
        return cap(lambda: Node("cat", [cap(lambda: gen(ctx, 1)), cap(lambda: gen(ctx, 1))]))
    if r < 0.4:
        return Node("rep", cap(lambda: Node("alt", [mk_lit(ctx, 1), mk_lit(ctx, 2), cls_loop(ctx)])), *mk_quant(ctx))
    if r < 0.6:
        return Node("cat", [Node("rep", cap(lambda: gen(ctx, 1)), 0, 1, rng.random() < 0.3), gen(ctx, 1), Node("rep", cap(lambda: gen(ctx, 1)), 0, 1, False)])
    if r < 0.8:
        return Node("alt", [cap(lambda: gen(ctx, 1)), cap(lambda: gen(ctx, 1)), gen(ctx, 1)])
    return Node("cat", [cap(lambda: cls_loop(ctx)), gen(ctx, 1), cap(lambda: cls_loop(ctx))])


def t_nl(ctx):
    rng = ctx.rng

    def maybe_cap(mk):
        if rng.random() < 0.5:
            idx = ctx.ngroups + 1
            ctx.ngroups = idx
            sub = mk()
            ctx.closed.append(idx)
            return Node("grp", sub, "cap", idx)
        return Node("grp", mk(), "non")

    def atom():
        return Node("lit", rng.choice("aab")) if rng.random() < 0.75 else Node("set", rng.choice(["[ab]", "\\w", "."]))

    def nbody(d):
        r = rng.random()
        if r < 0.22:
            alts = [atom(), Node("empty")]
            if rng.random() < 0.3:
                alts.append(Node("cat", [atom(), atom()]))
            rng.shuffle(alts)
            return Node("alt", alts)
        if r < 0.5:
            return Node("rep", atom(), 0, rng.choice([None, None, 1, 2]), rng.random() < 0.4)
        if r < 0.65:
            return Node("cat", [Node("rep", atom(), 0, rng.choice([None, 1]), rng.random() < 0.4), Node("rep", atom(), 0, rng.choice([None, 1]), rng.random() < 0.4)])
        if r < 0.75:
            return Node("alt", [Node("rep", atom(), 0, None, rng.random() < 0.4), atom()][:: rng.choice([1, -1])])
        if r < 0.85 and d > 0:
            inner = nbody(d - 1)
            return Node("rep", maybe_cap(lambda: inner), rng.choice([0, 0, 1]), rng.choice([None, None, 2]), rng.random() < 0.3)
        if r < 0.92:
            return Node("alt", [Node("anc", rng.choice(["\\b", "$", "^"])), atom()])
        return Node("empty")

    body = maybe_cap(lambda: nbody(2))
    if rng.random() < ctx.prof.get("nl_counted", 0.15):
        lo, hi = rng.choice([(0, 3), (1, 3), (2, 4), (0, 2), (1, 2), (0, 5), (3, 5)])
    else:
        lo, hi = rng.choice([(0, None), (0, None), (0, None), (1, None), (2, None)])
    loop = Node("rep", body, lo, hi, rng.random() < 0.3)
    parts = [loop]
    r = rng.random()
    if r < 0.35:
        parts.append(Node("lit", rng.choice("abc")))
    elif r < 0.45:
        parts.append(Node("anc", "$"))
    if rng.random() < 0.25:
        parts.insert(0, Node("lit", rng.choice("abc")))
    if rng.random() < 0.15:
        parts.insert(0, Node("anc", rng.choice(["^", "\\b"])))
    return parts[0] if len(parts) == 1 else Node("cat", parts)


CATA = [
    ("(a+)+b", ["aaab", "ab", "a" * 28, "a" * 300], "ab"),
    ("(?:a|aa)+b", ["aaab", "ab", "a" * 30, "a" * 400 + "b"], "ab"),
    ("(a|a)*c", ["aac", "c", "a" * 26, "a" * 500 + "c"], "ac"),
    ("(\\w+\\s*)+$", ["ab cd", "a b c ", "ab cd ef gh ij kl mn op qr st!", "a" * 40 + "!"], "ab !"),
    ("([a-z]+[0-9]+)+x", ["ab12x", "a1b2c3x", "a1" * 20, "ab12" * 200 + "x"], "ab12x"),
    ("(?:a+a+)+b", ["aab", "aaaab", "a" * 30, "a" * 600 + "b"], "ab"),
    ("(.*)*x", ["abx", "x", "ab" * 14, "ab" * 300 + "x"], "abx"),
    ("(a|b|ab)*c", ["abc", "ababc", "ab" * 15, "ab" * 2000 + "c"], "abc"),
    ("((a+)|(b+))*c", ["aabbc", "c", "ab" * 14, "aabb" * 900 + "c"], "abc"),
    ("(?:(a)|(b)|ab)+c", ["abc", "aabc", "ab" * 15, "ab" * 2500 + "c"], "abc"),
    ("(?:ab)+", ["abab", "ab" * 3000, "ab" * 30000], "ab"),
    ("((?:ab)+)c", ["ababc", "ab" * 3000 + "c", "ab" * 30000], "abc"),
    ("(a?){20}a{20}", ["a" * 20, "a" * 30, "a" * 40], "a"),
    ("(?:a?){25}a{25}b", ["a" * 25 + "b", "a" * 40 + "b", "a" * 26], "ab"),
    ("(x+x+)+y", ["xxy", "x" * 28, "x" * 200 + "y"], "xy"),
    ("(?:(?:a*)*)*b", ["aab", "b", "a" * 30, "a" * 3000 + "b"], "ab"),
    ("(a*)*$", ["aa", "", "a" * 30 + "b", "a" * 3000], "ab"),
    ("^(([a-z])+.)+[A-Z]([a-z])+$", ["abC" + "d", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!", "ab.cd.Ef"], "ab.CD!"),
    ("(\\d+)*\\.", ["123.", "1" * 28, "12" * 100 + "."], "12."),
    ("(a|aa|aaa)*b\\1", ["aabaa", "aab", "a" * 24, "a" * 30 + "ba"], "ab"),
    ("(\\w*)+\\1x", ["abx", "ab" * 10, "ababx"], "abx"),
    ("(?:\\w+,)*\\w+;", ["a,b,c;", "ab", "a," * 500 + "b;", "ab," * 2000], "ab,;"),
    ("(?s)(?:.+?,){3,}x", ["a,b,c,x", "a,b,c,", "a," * 200 + "x", "ab," * 1500], "ab,x"),
    ("\\b(\\w+)(?:\\s+\\1)+\\b", ["ab ab", "a a a", "ab " * 300, "ab " * 2000 + "ab"], "ab "),
]

REAL = [
    ("[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}", ["bob@example.com", "a.b+c@x-y.org", "a@b.c", "@x.com", "bob@example"], "ab.@-_%+c1 "),
    ("https?://[^\\s/$.?#].[^\\s]*", ["http://a.b/c?d=1", "https://x", "http://", "ftp://a.b"], "htps:/.ab?# "),
    ("\\b\\d{4}-\\d{2}-\\d{2}\\b", ["2026-03-22", "12026-03-22", "2026-3-22", "2026-03-221"], "0123456789- a"),
    ("(\\d{4})-(\\d{2})-(\\d{2})", ["2026-03-22", "x2026-03-22y", "2026-03-2"], "0123456789- a"),
    ("\\$?\\d+(?:,\\d{3})*(?:\\.\\d{2})?", ["$1,234.56", "12", "1,23", "$", "1,234,567.8"], "$0123456789,. "),
    ("\"(?:[^\"\\\\]|\\\\.)*\"", ["\"ab\"", "\"a\\\"b\"", "\"\"", "\"ab", "x\"a\\\\\"y\""], "ab\"\\ "),
    ("<([a-z]+)[^>]*>(.*?)</\\1>", ["<b>x</b>", "<a href=1>t</a>", "<b>x</i>", "<b><b>x</b></b>"], "<>/ab x="),
    ("(?m)^\\s*(\\w+)\\s*=\\s*(.*?)\\s*$", ["a = b", "  key=val  ", "a=\nb = c d ", "=x"], "ab =\n"),
    ("(?i)\\b(?:error|warn(?:ing)?|fatal)\\b:?\\s+(.*)", ["ERROR: disk", "warning x", "Fatal  y", "errors: no", "warn"], "erowaningftl: x"),
    ("[A-Z][a-z]+(?: [A-Z][a-z]+)*", ["John Doe", "A", "Ab Cd Ef", "ab Cd", "Ab cd"], "ABab "),
    ("(?:\\d{1,3}\\.){3}\\d{1,3}", ["192.168.1.1", "1.2.3", "1234.1.1.1", "1.2.3.4.5"], "0123456789. "),
    ("\\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\\b", ["123e4567-e89b-12d3-a456-426614174000", "123e4567-e89b-12d3-a456-42661417400", "x123e4567-e89b-12d3-a456-426614174000"], "0123456789abcdef- x"),
    ("(\\w+)\\s+\\1", ["the the", "a  a", "ab abc", "ab ba"], "ab the"),
    ("(?m)^#+\\s+.*$", ["# Title", "## x\n# y", "#x", " # x"], "# ab\n"),
    ("(?s)/\\*.*?\\*/", ["/* a */", "/**/", "/* a\nb */ x /* c */", "/* a"], "/* ab\n"),
    ("\\b(\\w)(\\w)?\\w?\\2\\1\\b", ["abba", "aba", "aa", "abca", "racecar"], "abc "),
    ("\\w+\\.txt", ["a.txt", "ab_c.txt.txt", ".txt", "a.tx", "a.txt.b.txt"], "ab._tx "),
    ("(?i)(?:GET|POST|PUT) /[a-z/]*", ["GET /api/x", "post /", "PUT/x", "DELETE /a"], "GETPOSUgetpos /a"),
    ("\\s[a-zA-Z]{0,12}ing\\s", [" sing ", " ing ", " abcdefghijklmning ", " singx "], " ingabS"),
    ("[\"'][^\"']{0,30}[?!.][\"']", ["\"Stop!\"", "'why?'", "\"" + "x" * 31 + ".\"", "\"a.'"], "\"'ab?!. "),
    ("(?:ERROR|WARN|INFO) \\[(\\w+)\\] (.*)", ["ERROR [db] down", "INFO [x] ", "WARN [a b] c", "DEBUG [x] y"], "ERORWANINF []abx "),
    ("\\b[A-Z]{2,}\\b", ["ABC", "aBC", "A", "AB CD", "ABc"], "ABCabc "),
    ("(?:[a-z]+://)?(?:[a-z0-9-]+\\.)+[a-z]{2,}(?::\\d+)?(?:/\\S*)?", ["http://a.bc:80/x", "a.bc", "a-b.c.de/x y", "a.b"], "abc.:/-0 "),
    ("^(?:[01]?\\d|2[0-3]):[0-5]\\d(?::[0-5]\\d)?$", ["23:59", "7:05:09", "24:00", "12:60"], "0123456789:"),
    ("\\b(?:\\w+\\s+){2,4}end\\b", ["a b end", "a end", "a b c d end", "a b c d e end"], "ab end"),
    ("([^,\\n]*),([^,\\n]*)(?:,|$)", ["a,b,c", ",,", "a,b", "ab"], "ab,\n"),
    ("(?m)^(\\d+)\\s(.*?)(?:\\s#.*)?$", ["1 abc", "12 a # c", "x 1", "3 \n4 b #"], "123 ab#\n"),
    ("\\B-\\B|\\b-\\b", ["a-b", " - ", "a- b", "--"], "ab- "),
    ("(?i)[aeiou]{2,}|[^aeiou\\W]{3,}", ["aei", "strength", "AEbcd", "ab"], "aeiouAbcdst "),
    ("x*", ["xxx", "", "axxbx"], "xab"),
]


def t_raw_from(table):
    def f(ctx):
        rng = ctx.rng
        if not ctx.prof.get("_pool"):
            pool = list(range(len(table)))
            rng.shuffle(pool)
            ctx.prof["_pool"] = pool
        i = ctx.prof["_pool"].pop()
        lib, seeds, alpha = table[i]
        return Node("raw", lib, None, seeds, alpha)

    return f


def t_idiom(ctx):
    """Realistic composite shapes: lists with separators, key=value,
    delimited strings, numbers, paths, line-anchored records."""
    rng = ctx.rng

    def S(spec):
        return Node("set", spec)

    def L(text):
        ns = [Node("lit", ch) for ch in text]
        return ns[0] if len(ns) == 1 else Node("cat", ns)

    def R(n, lo, hi, lazy=False):
        return Node("rep", n, lo, hi, lazy)

    def C(*ns):
        return Node("cat", list(ns))

    def A(*ns):
        return Node("alt", list(ns))

    def G(n):
        return Node("grp", n, "non")

    def CAP(mk):
        if rng.random() < ctx.prof.get("idiom_cap", 0.3):
            idx = ctx.ngroups + 1
            ctx.ngroups = idx
            sub = mk()
            ctx.closed.append(idx)
            return Node("grp", sub, "cap", idx)
        return mk()

    def tok():
        spec = rng.choice(["\\w", "[a-z]", "\\d", "[a-zA-Z0-9_]", "[^,;\\s]", "[0-9a-f]", "\\S", "[a-c]", "[A-Za-z]", "[^\\n,]"])
        lo, hi = rng.choice([(1, None), (1, None), (1, None), (0, None), (1, 3), (2, None), (1, 8)])
        return R(S(spec), lo, hi, rng.random() < 0.08)

    def ident():
        return C(S("[A-Za-z_]"), R(S("\\w"), 0, None, False))

    def sep():
        r = rng.random()
        if r < 0.6:
            return L(rng.choice([",", ";", ".", "-", "/", ":", " ", ", ", "::", "=>", "|"]))
        if r < 0.8:
            return R(S("\\s"), rng.choice([0, 1]), None, False)
        return C(R(S("\\s"), 0, None, False), L(rng.choice([",", ";", "="])), R(S("\\s"), 0, None, False))

    def end():
        r = rng.random()
        if r < 0.45:
            return L(rng.choice([";", ".", "!", ")", "]", "\n", "}", ">", ":"]))
        if r < 0.6:
            return Node("anc", "$")
        if r < 0.7:
            return Node("anc", "\\b")
        return Node("empty")

    kind = rng.choice(["list", "list", "list", "list", "kv", "delim", "num", "path", "line", "word", "prefix", "opt", "nested"])
    if kind == "list":
        t = tok
        shape = rng.randrange(7)
        if shape == 0:  # (?:T SEP)* T END
            return C(R(G(C(CAP(t), sep())), 0, None, False), CAP(t), end())
        if shape == 1:  # T (?:SEP T)* END
            return C(CAP(t), R(G(C(sep(), CAP(t))), 0, None, False), end())
        if shape == 2:  # T (?:SEP T)+
            return C(t(), R(G(C(sep(), t())), 1, None, rng.random() < 0.15), end())
        if shape == 3:  # (?:T SEP)+ T?
            return C(R(G(C(t(), sep())), 1, None, False), R(t(), 0, 1, False), end())
        if shape == 4:  # (?:T SEP){n,m} T
            lo = rng.choice([0, 1, 2])
            return C(R(G(C(t(), sep())), lo, lo + rng.choice([1, 2, 3]), False), t(), end())
        if shape == 5:  # OPEN T (?:SEP T)* CLOSE
            o, c = rng.choice([("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")])
            return C(L(o), R(G(C(CAP(t), R(G(C(sep(), t())), 0, None, False))), 0, 1, False), L(c))
        return C(R(G(A(C(t(), sep()), L(rng.choice(["ab", "x", "--"])))), 0, None, False), t(), end())
    if kind == "kv":
        eq = rng.choice(["=", ":", "=>", ": "])
        pair = lambda: C(CAP(ident), R(S("\\s"), 0, None, False) if rng.random() < 0.4 else Node("empty"), L(eq), CAP(tok))
        r = rng.random()
        if r < 0.4:
            return pair()
        if r < 0.8:
            return C(pair(), R(G(C(L(rng.choice(["&", ";", ","])), pair())), 0, None, False))
        return C(Node("anc", "^"), pair(), Node("anc", "$"))
    if kind == "delim":
        o, c = rng.choice([("\"", "\""), ("'", "'"), ("<", ">"), ("(", ")"), ("[", "]"), ("/*", "*/"), ("{{", "}}"), ("<!--", "-->")])
        r = rng.random()
        if r < 0.35 and len(c) == 1:
            return C(L(o), CAP(lambda: R(S("[^%s]" % esc_cls(c)), 0, None, False)), L(c))
        if r < 0.55 and len(c) == 1:
            return C(L(o), R(G(A(S("[^%s\\\\]" % esc_cls(c)), C(L("\\"), S(".")))), 0, None, False), L(c))
        if r < 0.85:
            return C(L(o), CAP(lambda: R(S("."), 0, None, True)), L(c))
        return C(L(o), R(S("[^%s]" % esc_cls(c[0])), 0, rng.choice([8, 20, 40]), False), L(c))
    if kind == "num":
        d = lambda lo=1, hi=None: R(S("\\d"), lo, hi, False)
        r = rng.randrange(6)
        if r == 0:
            return C(R(L("-"), 0, 1, False), d(), R(G(C(L("."), d())), 0, 1, False), R(G(C(S("[eE]"), R(S("[+-]"), 0, 1, False), d())), 0, 1, False))
        if r == 1:
            return C(d(), G(A(L("px"), L("em"), L("%"), L("pt"))))
        if r == 2:
            return C(d(1, 3), R(G(C(L(","), d(3, 3))), 0, None, False), R(G(C(L("."), d(2, 2))), 0, 1, False))
        if r == 3:
            return C(Node("anc", "\\b"), d(1, 3), R(G(C(L("."), d(1, 3))), 3, 3, False), Node("anc", "\\b"))
        if r == 4:
            return C(L("0x"), R(S("[0-9a-fA-F]"), 1, 8, False), Node("anc", "\\b"))
        return C(CAP(lambda: d(1, 2)), L(":"), CAP(lambda: d(2, 2)), R(G(C(L(":"), d(2, 2))), 0, 1, False))
    if kind == "path":
        r = rng.randrange(5)
        if r == 0:
            return C(R(G(C(L("/"), tok())), 1, None, False), R(L("/"), 0, 1, False))
        if r == 1:
            return C(tok(), R(G(C(L("."), tok())), 0, None, False), L("@"), tok(), R(G(C(L("."), tok())), 1, None, False))
        if r == 2:
            return C(R(G(C(tok(), L("/"))), 0, None, False), CAP(tok), L("."), CAP(lambda: A(L("txt"), L("md"), L("py"))))
        if r == 3:
            return C(G(A(L("http"), L("https"), L("ftp"))), L("://"), R(S("[^\\s/]"), 1, None, False), R(G(C(L("/"), R(S("[^\\s/]"), 0, None, False))), 0, None, False))
        return C(R(G(C(S("[a-z]"), L(":"))), 0, 1, False), R(G(C(L("\\"), tok())), 1, None, False))
    if kind == "line":
        ctx.prof["_force_m"] = True
        r = rng.randrange(5)
        if r == 0:
            return C(Node("anc", "^"), CAP(ident), L(": "), CAP(lambda: R(S("."), 0, None, False)), Node("anc", "$"))
        if r == 1:
            return C(Node("anc", "^"), R(S("[ \\t]"), 0, None, False), L("#"), R(S("."), 0, None, False), Node("anc", "$"))
        if r == 2:
            return C(Node("anc", "^"), R(G(C(tok(), sep())), 0, None, False), tok(), Node("anc", "$"))
        if r == 3:
            return C(Node("anc", "^"), R(S("\\s"), 0, None, False), Node("anc", "$"))
        return C(Node("anc", "^"), R(S("."), 0, None, True), sep(), R(S("."), 0, None, False), Node("anc", "$"))
    if kind == "word":
        r = rng.randrange(4)
        if r == 0:
            return C(Node("anc", "\\b"), tok(), Node("anc", "\\b"))
        if r == 1:
            kws = [L(w) for w in rng.sample(["if", "else", "for", "in", "int", "return", "a", "ab", "abc", "do", "end"], rng.randint(2, 5))]
            return C(Node("anc", "\\b"), G(Node("alt", kws)), Node("anc", "\\b"))
        if r == 2:
            return C(Node("anc", "\\b"), tok(), R(G(C(L("-"), tok())), 0, None, False), Node("anc", "\\b"))
        return C(Node("anc", "\\b"), R(S("[a-c]"), 0, None, rng.random() < 0.3), L(rng.choice(["c", "x", "ing"])), Node("anc", rng.choice(["\\b", "\\B"])) if rng.random() < 0.5 else Node("empty"))
    if kind == "prefix":
        lit = rng.choice(["id", "name", "GET", "x", "ab", "key", "v"])
        return C(L(lit), R(S("\\s"), 0, None, False), S("[:=]") if rng.random() < 0.7 else L(" "), R(S("\\s"), 0, None, False), CAP(tok))
    if kind == "opt":
        return C(R(CAP(tok), 0, 1, False) if rng.random() < 0.5 else R(L(rng.choice(["ab", "-", "+"])), 0, 1, False), R(sep(), 0, 1, rng.random() < 0.3), tok(), end())
    # nested lists
    inner = lambda: C(tok(), R(G(C(L(","), tok())), 0, None, False))
    return C(inner(), R(G(C(L(";"), inner())), 0, None, False), end())


def t_sandwich(ctx):
    rng = ctx.rng
    if rng.random() < 0.8:
        ctx.prof["_force_s"] = True
    pre = lit_word(ctx, 1, 5)
    suf = lit_word(ctx, 1, 5)
    dot = Node("rep", Node("set", "."), rng.choice([0, 0, 0, 1]), None, rng.random() < 0.15)
    r = rng.random()
    if r < 0.5:
        return Node("cat", [pre, dot, suf])
    if r < 0.65:
        return Node("cat", [pre, dot])
    if r < 0.8:
        return Node("cat", [dot, suf])
    if r < 0.9:
        return Node("cat", [Node("anc", "^"), pre, dot, suf, Node("anc", "$")])
    return Node("cat", [pre, dot, lit_word(ctx, 1, 3), dot, suf])


def t_pivot(ctx):
    rng = ctx.rng

    def run():
        spec = rng.choice(["\\w", "[a-z]", "[0-9]", "[a-zA-Z0-9._%+-]", "[a-c]", "[^\\s@]", "\\S", "[A-Za-z]"])
        return Node("rep", Node("set", spec), rng.choice([1, 1, 1, 2]), None, False)

    piv = rng.choice(["@", ":", "=", "://", "#", "/", "->"])
    pv = Node("cat", [Node("lit", c) for c in piv]) if len(piv) > 1 else Node("lit", piv)
    r = rng.random()
    if r < 0.4:
        return Node("cat", [run(), pv, run()])
    if r < 0.6:
        return Node("cat", [run(), pv, run(), Node("lit", "."), run()])
    if r < 0.8:
        # the list shape: the automaton returns to its start state
        sep = Node("lit", rng.choice(",-. "))
        return Node("cat", [Node("rep", Node("grp", Node("cat", [run(), sep]), "non"), 0, None, False), run(), pv, run()])
    return Node("cat", [run(), Node("rep", Node("grp", Node("cat", [Node("lit", rng.choice("-.")), run()]), "non"), 0, None, False), pv, gen(ctx, 1)])



# ---------------------------------------------------------------------------
# Round-4 templates: the shapes the merged runtime/compile-time series touched.

LONG_TEXT = "the quick brown fox jumps over the lazy dog and runs far away from here to there"


def long_lit(ctx, lo=16, hi=70):
    """A literal of lo..hi bytes: prose, a one-byte run with a distinct
    tail, a short period, or random over a small alphabet."""
    rng = ctx.rng
    n = rng.randint(lo, hi)
    mode = rng.random()
    if mode < 0.3:
        off = rng.randrange(0, max(1, len(LONG_TEXT) - n))
        s = LONG_TEXT[off : off + n]
    elif mode < 0.5:
        s = rng.choice("ab") * (n - 1) + rng.choice("cb")
    elif mode < 0.7:
        s = (rng.choice(["ab", "abc", "aab", "abcd"]) * 40)[:n]
    else:
        alpha = rng.choice(["abc", "abcxyz", "abcdefghij01", "GET /abc"])
        s = "".join(rng.choice(alpha) for _ in range(n))
    return Node("cat", [Node("lit", c) for c in s])


def _cap(ctx, mk):
    idx = ctx.ngroups + 1
    ctx.ngroups = idx
    sub = mk()
    ctx.closed.append(idx)
    return Node("grp", sub, "cap", idx)


def t_longlit(ctx):
    rng = ctx.rng
    r = rng.random()
    lit = long_lit(ctx)
    if r < 0.35:
        return lit
    if r < 0.5:
        return Node("cat", [lit, cls_loop(ctx)])
    if r < 0.75:
        parts = [cls_loop(ctx), lit]
        if rng.random() < 0.5:
            parts.append(cls_loop(ctx))
        return Node("cat", parts)
    if r < 0.85:
        return Node("alt", [lit, long_lit(ctx, 16, 30)])
    return Node("cat", [_cap(ctx, lambda: cls_loop(ctx)), lit, _cap(ctx, lambda: cls_loop(ctx))])


def t_run(ctx):
    """One repeated class, alone or behind and in front of `\\b` or a (?m)
    line anchor, in or around a group: the class-run lane, and what is one
    step from it."""
    rng = ctx.rng
    if rng.random() < 0.3:
        # `<[^>]*>`, `"([^"]*)"`: a class between two bytes.
        end = rng.choice(["b", "b", "c", "[bc]", ",", "1"])
        lazy = rng.random() < 0.4
        cls = rng.choice([".", "\\w", "[a-c]"]) if lazy and rng.random() < 0.8 else rng.choice(["[^b]", "[^bc]", "[^,b]", "[^b\\n]", "\\d", "[^\\W\\db-c]"])
        lo = rng.choice([0, 0, 0, 0, 1, 1, 2, 66])
        body = Node("rep", Node("set", cls), lo, None, not lazy)
        if rng.random() < 0.4:
            # `"(?:[^"\\\\]|\\\\.)*"`, with a digit for the escape.
            end = rng.choice(["b", "b", "[bc]", ",", "1"])
            cls = rng.choice(["[^b2]", "[^bc2]", "[^,b2\\n1]", "[^b]", "[^1-2b]"])
            pair = lambda: [Node("lit", "2"), Node("set", rng.choice([".", ".", "[ab]", "[^\\W]", "2"]))]
            one = Node("set", cls)
            if rng.random() < 0.3:
                one = Node("rep", one, 1, None, False)
            arms = [one, Node("cat", pair())]
            if rng.random() < 0.3:
                arms.reverse()
            body = Node("rep", Node("grp", Node("alt", arms), "non"), rng.choice([0, 0, 1]), None, rng.random() < 0.2)
            if rng.random() < 0.35:
                more = Node("cat", pair() + [Node("rep", Node("set", cls), 0, None, False)])
                body = Node("cat", [Node("rep", Node("set", cls), 0, None, False), Node("rep", Node("grp", more, "non"), 0, None, False)])
        if rng.random() < 0.4:
            body = _cap(ctx, lambda b=body: b)
        ends = [Node("set", e) if e.startswith("[") else Node("lit", e) for e in (rng.choice(["a", "a", "b", "[ab]", "1"]), end)]
        node = Node("cat", [ends[0], body, ends[1]])
        return _cap(ctx, lambda: node) if rng.random() < 0.15 else node
    cls = rng.choice(["\\w", "\\w", "\\d", "\\s", "\\S", ".", "[ab]", "[a-z]", "[a-c]", "[ \\t]", "[^,]", "[^\\n#]", "[a-z0-9_]", "[^a-c]", "[aeiou]"])
    body = Node("set", cls)
    lo, hi = rng.choice([(1, None)] * 5 + [(1, 1)] * 4 + [(2, None), (3, 3), (2, 5), (1, 3), (4, 9), (0, None), (0, 2), (70, None), (20, 90)])
    if (lo, hi) != (1, 1):
        body = Node("rep", body, lo, hi, rng.random() < 0.15)
    tail = 0
    if cls in ("\\w", "[a-z]", "[ab]", "[a-c]", ".", "\\S", "[^,]", "[a-z0-9_]") and rng.random() < 0.5:
        # `\\w+ing`: a literal inside the class.
        tail = rng.choice([1, 2, 2, 3])
        if rng.random() < 0.8:
            body = Node("rep", Node("set", cls), rng.choice([0, 1, 1, 1, 2, 5, 66]), None, False)
    r = 1.0 if tail and rng.random() < 0.8 else rng.random()
    if r < 0.3:
        body = _cap(ctx, lambda b=body: b)
    left = right = None
    if rng.random() < 0.5:
        if rng.random() < 0.35:
            ctx.prof["_force_m"] = True
            left, right = "^", "$"
        else:
            left, right = "\\b", "\\b"
        if rng.random() < 0.1:
            left, right = right, left
    parts = []
    if left and rng.random() < 0.75:
        parts.append(Node("anc", left))
    parts.append(body)
    letters = {"\\w": "ab1", "[a-z]": "abc", "[ab]": "ab", "[a-c]": "abc", ".": "ab ", "\\S": "a,b", "[^,]": "a b", "[a-z0-9_]": "a1b"}.get(cls)
    parts.extend(Node("lit", rng.choice(letters)) for _ in range(tail))
    if right and rng.random() < 0.75:
        parts.append(Node("anc", right))
    if rng.random() < 0.08:
        parts.append(mk_lit(ctx, 1))
    if len(parts) > 1 and rng.random() < 0.15:
        return _cap(ctx, lambda: Node("cat", parts))
    return Node("cat", parts) if len(parts) > 1 else parts[0]


def t_lead(ctx):
    """What no table runs, with a literal behind a gap of any length."""
    rng = ctx.rng
    lit = [Node("lit", c) for c in rng.choice(["ab", "ba", "aba", "1b", "foo", "a,", ", ", "bb"])]
    gap = lambda: rng.choice([
        cls_loop(ctx), cls_loop(ctx), mk_set(ctx), mk_lit(ctx),
        Node("rep", Node("grp", Node("alt", [mk_lit(ctx, 1), cls_loop(ctx)]), "non"), *rng.choice([(0, 3), (0, None), (1, 2)]), False),
        Node("grp", Node("alt", [lit_word(ctx, 1, 3), mk_set(ctx), Node("empty")]), "non"),
    ])
    parts = [_cap(ctx, gap) if rng.random() < 0.2 else gap() for _ in range(rng.choice([1, 1, 2, 2, 3, 6]))] + lit
    if rng.random() < 0.6:
        parts.append(gap())
    if ctx.ngroups and rng.random() < 0.5:
        ctx.has_backref = True
        parts.insert(rng.randrange(1, len(parts) + 1), Node("ref", ctx.ngroups))
        if parts[0].k != "grp" or parts[0].b != "cap":
            # In front of its group a reference never matches.
            parts.append(parts.pop(next(i for i, x in enumerate(parts) if x.k == "ref")))
    else:
        ctx.has_look = True
        side = rng.random() < 0.5
        look = Node("look", mk_set(ctx) if rng.random() < 0.6 else mk_lit(ctx, 1), not side, rng.random() < 0.6)
        parts.insert(0 if side else rng.randrange(len(parts) + 1), look)
    return Node("cat", parts)


def t_wbm(ctx):
    """`\\b` / `(?m)^` led patterns: the walk's restart stops are split by
    look-behind context."""
    rng = ctx.rng
    multiline = rng.random() < 0.45
    if multiline:
        ctx.prof["_force_m"] = True
    lead = Node("anc", "^" if multiline else rng.choice(["\\b", "\\b", "\\B"]))
    cls = rng.choice(["[ab]", "\\w", "[a-z]", "[ \\t]", "\\s", "[a-c]", "[^\\n#]", "\\d", "."])
    run = Node("rep", Node("set", cls), rng.choice([0, 0, 1]), rng.choice([None, None, 3]), rng.random() < 0.2)
    r = rng.random()
    if r < 0.3:
        parts = [lead, run, lit_word(ctx, 1, 3)]
    elif r < 0.5:
        parts = [lead, run, lit_word(ctx, 1, 2), cls_loop(ctx)]
    elif r < 0.65:
        parts = [lead, Node("alt", [lit_word(ctx, 1, 4), lit_word(ctx, 1, 4), Node("cat", [run, lit_word(ctx, 1, 2)])]), cls_loop(ctx)]
    elif r < 0.8:
        parts = [lead, _cap(ctx, lambda: run), lit_word(ctx, 1, 2), _cap(ctx, lambda: cls_loop(ctx))]
    else:
        parts = [lead, run, gen(ctx, 2)]
    if rng.random() < 0.35:
        parts.append(Node("anc", "$" if multiline else rng.choice(["\\b", "\\B", "$"])))
    if rng.random() < 0.25:
        # The anchor INSIDE a group that opens the pattern: `(^\\w+)=`.
        # A search that checks the anchor itself must still run the
        # group's SAVE in front of it.
        k = rng.randint(2, len(parts))
        head = parts[:k]
        parts = [_cap(ctx, lambda: Node("cat", head))] + parts[k:]
        if rng.random() < 0.3 and len(parts) > 1:
            ctx.has_backref = True
            parts.insert(rng.randint(1, len(parts)), Node("rep", Node("ref", ctx.closed[-1]), rng.choice([0, 1]), 1, False))
    return Node("cat", parts)


def t_capbt(ctx):
    """Capture shapes for the backtracker: alternations of captured words
    (first-byte arm filter), groups under quantifiers (slots written on
    the way out), single groups (stored once), optional groups, with an
    occasional lookaround / backreference (store-and-restore)."""
    rng = ctx.rng

    def word():
        return lit_word(ctx, 1, 5)

    def words(k, capture):
        alts = []
        for _ in range(k):
            w = word()
            if capture and rng.random() < 0.6:
                w = _cap(ctx, lambda w=w: w)
            alts.append(w)
        if rng.random() < 0.2:
            alts.append(cls_loop(ctx))
        if rng.random() < 0.12:
            alts.insert(rng.randrange(len(alts) + 1), Node("empty"))
        return Node("alt", alts)

    sep = Node("lit", rng.choice(" ,-:=/"))
    r = rng.random()
    if r < 0.18:
        node = Node("cat", [_cap(ctx, lambda: words(rng.randint(2, 6), False)), sep, _cap(ctx, lambda: cls_loop(ctx))])
    elif r < 0.36:
        node = Node("rep", Node("grp", words(rng.randint(2, 5), True), "non"), *mk_quant(ctx))
    elif r < 0.5:
        inner = lambda: Node("cat", [_cap(ctx, lambda: cls_loop(ctx)), Node("rep", Node("grp", Node("cat", [sep, _cap(ctx, lambda: cls_loop(ctx))]), "non"), 0, rng.choice([None, 1, 3]), rng.random() < 0.2)])
        node = Node("cat", [_cap(ctx, inner), word(), _cap(ctx, lambda: cls_loop(ctx))])
    elif r < 0.64:
        node = Node("cat", [Node("rep", _cap(ctx, lambda: Node("cat", [_cap(ctx, lambda: words(2, False)), Node("rep", word(), 0, 1, False)])), *mk_quant(ctx)), word()])
    elif r < 0.78:
        node = Node("cat", [_cap(ctx, lambda: cls_loop(ctx)), Node("rep", Node("grp", Node("cat", [sep, _cap(ctx, lambda: gen(ctx, 1))]), "non"), 0, 1, rng.random() < 0.3), gen(ctx, 1)])
    else:
        node = Node("cat", [_cap(ctx, lambda: gen(ctx, 2)), gen(ctx, 1), _cap(ctx, lambda: words(rng.randint(2, 4), True))])
    q = rng.random()
    if q < 0.12 and ctx.closed:
        ctx.has_backref = True
        node = Node("cat", [node, Node("ref", rng.choice(ctx.closed))])
    elif q < 0.24:
        ctx.has_look = True
        node = Node("cat", [node, Node("look", rng.choice([word(), mk_set(ctx)]), True, rng.random() < 0.4)])
    elif q < 0.3:
        ctx.has_look = True
        node = Node("cat", [Node("look", mk_set(ctx), False, rng.random() < 0.4), node])
    return node


def t_nlmix(ctx):
    """Nullable loop bodies crossed with lazy quantifiers and anchors."""
    rng = ctx.rng

    def opt():
        base = rng.choice([mk_lit(ctx, 1), mk_set(ctx), mk_lit(ctx, 2)])
        lo, hi = rng.choice([(0, None), (0, 1), (0, 2), (0, 3)])
        return Node("rep", base if base.k != "cat" else Node("grp", base, "non"), lo, hi, rng.random() < 0.5)

    def body():
        k = rng.random()
        if k < 0.3:
            b = opt()
        elif k < 0.55:
            b = Node("cat", [opt(), opt()])
        elif k < 0.75:
            b = Node("alt", [opt(), mk_lit(ctx, 1), Node("anc", rng.choice(["\\b", "^", "$", "\\B"]))])
        elif k < 0.9:
            b = Node("cat", [Node("anc", rng.choice(["\\b", "^", "$", "\\B"])), opt()])
        else:
            b = Node("alt", [Node("empty"), mk_lit(ctx, 1), opt()])
        if rng.random() < 0.5:
            return _cap(ctx, lambda: b)
        return Node("grp", b, "non")

    lo, hi = rng.choice([(0, None), (1, None), (0, 3), (2, None), (1, 4), (0, 1), (2, 2)])
    loop = Node("rep", body(), lo, hi, rng.random() < 0.45)
    parts = [loop]
    if rng.random() < 0.6:
        parts.append(rng.choice([mk_lit(ctx, 1), mk_set(ctx), Node("anc", "$"), Node("anc", "\\b")]))
    if rng.random() < 0.35:
        parts.insert(0, rng.choice([mk_lit(ctx, 1), Node("anc", "^"), Node("anc", "\\b"), cls_loop(ctx)]))
    if rng.random() < 0.2:
        parts.append(Node("rep", body(), 0, None, rng.random() < 0.5))
    return Node("cat", parts)


CATA2_UNITS = ["a", "ab", "[ab]", "\\w", "a|aa", "a|b|ab", "a+", "a*", "a?", "(a)|(b)", "a+a+", "[a-z]+[0-9]*", ".*"]


def t_cata2(ctx):
    """Nested-quantifier shapes whose backtracking walk exhausts its budget
    or its stack: the memo lane, the Pike VM fallback, deep recursion."""
    rng = ctx.rng
    unit = rng.choice(CATA2_UNITS)
    outer = rng.choice(["+", "*", "{2,}", "+?", "*?", "{1,40}", "{20}"])
    capt = rng.random() < 0.6
    tail = rng.choice(["b", "c", "x", "$", "\\b!", "", "bb", "[xy]"])
    head = rng.choice(["", "", "^", "\\b", "x?"])
    pat = head + ("(" if capt else "(?:") + unit + ")" + outer + tail
    base = rng.choice(["a", "ab", "a1", "aab"])
    seeds = [base * 3 + "b", base * 12, base * 22, base * 28 + rng.choice(["", "b", "c", "x", "!"]), base * 300, base * 1200 + rng.choice(["", "b", "c", "x", "!"])]
    return Node("raw", pat, None, seeds, "ab1cx! ")


BIGALT_WORDS = ["GET", "POST", "PUT", "HEAD", "get", "set", "seta", "ab", "abc", "abd", "b", "ba", "cat", "car", "cart", "dog", "do", "x1", "x2", "x12", "foo", "fo", "bar", "baz", "qux", "ERROR", "WARN", "INFO", "a", "aa", "aaa", "0", "01", "10", "-", "--", "_a", "a_", "if", "in", "int", "is"]


def t_bigalt(ctx):
    """Alternations of 8-40 words, captured or not: the SPLIT chain's arm
    filter (bounded analysis per arm), Teddy for the pure-literal case."""
    rng = ctx.rng
    k = rng.randint(8, 40)
    ws = rng.sample(BIGALT_WORDS, min(k, len(BIGALT_WORDS)))
    mode = rng.random()

    def w(s):
        return Node("cat", [Node("lit", c) for c in s]) if len(s) > 1 else Node("lit", s)

    if mode < 0.3:
        alts = [_cap(ctx, lambda s=s: w(s)) for s in ws]
        body = Node("alt", alts)
    elif mode < 0.55:
        body = _cap(ctx, lambda: Node("alt", [w(s) for s in ws]))
    elif mode < 0.75:
        alts = [(_cap(ctx, lambda s=s: w(s)) if rng.random() < 0.3 else w(s)) for s in ws]
        body = Node("grp", Node("alt", alts), "non")
    else:
        body = Node("grp", Node("alt", [w(s) for s in ws]), "non")
    r = rng.random()
    if r < 0.25:
        return body if body.k != "grp" or body.b != "non" else body.a
    if r < 0.45:
        return Node("cat", [Node("rep", body, rng.choice([1, 0, 2]), None, rng.random() < 0.2), rng.choice([Node("lit", "x"), Node("set", "\\s"), Node("anc", "\\b"), Node("anc", "$")])])
    if r < 0.65:
        return Node("cat", [Node("anc", "\\b"), body, Node("anc", "\\b")])
    if r < 0.85:
        return Node("cat", [body, Node("lit", rng.choice(" =:")), _cap(ctx, lambda: cls_loop(ctx))])
    return Node("cat", [cls_loop(ctx), body, cls_loop(ctx)])


# Lookaround bodies whose backtracking walk blows its step allowance: the
# Pike VM then decides the body by a nested simulation (`_look_pike`), and
# has to hand back the same answer and the same captures.
LOOKCATA = [
    ("x(?!(?:a|aa)+c)(a+)b", ["x" + "a" * 5 + "b", "x" + "a" * 22 + "b", "x" + "a" * 27 + "b", "xaac", "xaab"], "xabc"),
    ("(?=(?:a|aa)+c|(a+)b)a", ["a" * 23 + "b", "aab", "aac", "a" * 26 + "c", "a" * 26], "abc"),
    ("(?=((?:a|aa)+)(b|c))a+", ["a" * 24 + "b", "aac", "a" * 27, "ab"], "abc"),
    ("(a)(?=(?:a|aa)*c|(a*)b)\\w+", ["a" * 25 + "b", "aab", "aac", "a" * 27], "abc "),
    ("(?:(?=(a+)+c)x)?a+b", ["a" * 25 + "b", "xaab", "aab", "a" * 27 + "c"], "abcx"),
    ("\\b(?!(?:\\w\\w?)+!)(\\w+)", ["ab" * 13, "abab!", "ab" * 12 + "!", "a b ab!"], "ab! "),
    ("(?<=(a|b)c)(?=(?:x|xx)+y|(x+)z)x", ["ac" + "x" * 24 + "z", "bc" + "x" * 26 + "y", "acxz", "cx" * 5], "abcxyz"),
    ("(?=(?:a|aa)+$)a", ["a" * 25 + "b", "a" * 25, "aa", "ab"], "ab"),
    ("(?!(a+)+b)(a+)c", ["a" * 24 + "c", "aac", "a" * 26 + "b", "aabc"], "abc"),
    ("((?=(?:ab|a|b)+c)a|b)+", ["ab" * 12 + "c", "ab" * 13, "abc", "bbac"], "abc"),
    ("(?=(a|aa)+?(a{2})b)(a*)", ["a" * 25 + "b", "aaab", "aab", "a" * 27], "ab"),
    ("(\\w)(?=(?:\\w|\\w\\w)+ |(\\w+)!)\\w*", ["a" * 25 + "!", "ab cd", "a" * 26, "ab!"], "ab! "),
    ("(?<!(?:a|b)c)(?=(?:\\d|\\d\\d)+x|(\\d+)y)\\d", ["1" * 24 + "y", "ac" + "1" * 24 + "y", "12x", "c12y"], "abc12xy"),
    ("(?=.*?(a+)+b|(.*)c)\\w", ["a" * 22 + "c", "aab", "a" * 24, "xaac"], "abcx"),
]


# Hand-picked crossings of round-3 fixes with the runtime series.
MISC = [
    # A loop body that repeats an empty capture.
    ("(x?)(?:\\1(y?))+?\\2z", ["yz", "xxyyz", "z", "xyz"], "xyz"),
    ("(z)(?:(?=(y))|\\1)+?\\2", ["zzzy", "zy", "z" * 40000 + "y"], "zyx"),
    ("(x?)(?:\\1(?:(?=(y))|z))+?\\2", ["zy", "xzxy", "zzy"], "xyz"),
    # Atomic groups and possessive quantifiers (simple bodies: Python makes
    # each repetition of a possessive body atomic by itself).
    ("(?>a|ab)c", ["abc", "ac", "abac"], "abc"),
    ("(?:(?>(a)b?)c|(a)bd)", ["abc", "abd", "acabd"], "abcd"),
    ("(?:(?:(?>(a*)))*)*b", ["aab", "b", "aac"], "abc"),
    ("(\\w++)(?:-(?>\\w|-)++)?=", ["ab-c=", "ab=", "a-b-=", "ab-="], "ab-= "),
    ("(?>a|ab)(?:a|aa)+[bc]", ["a" * 40 + "d", "aaab", "abaac"], "abcd"),
    ("\"(?:\\\\.|[^\"\\\\])*+\"", ["\"a\\\"b\"", "\"ab", "x\"\"y"], "\"\\ab"),
    # Conditionals (never on the group they stand in: README, differences).
    ("(<)?(\\w+@\\w+)(?(1)>|$)", ["<a@b>", "<a@b", "a@b", "x <ab@b> a@b>"], "<a@b >"),
    ("(?:(a)|b)*(?(1)c|d)", ["abc", "abd", "bbd", "bac", "c"], "abcd"),
    ("(a)?(?:(?(1)b|c)(a)?)*?(?(2)a|b)", ["abab", "ccab", "cb", "abb"], "abc"),
    ("(['\"])?x(?(1)\\1)(?(1)|y)", ["'x'", "xy", "\"x\"", "'x\""], "'\"xy"),
    ("(?:[^\\s\\S]|a)b", ["ab", "b", "aab", "xab"], "ab x"),
    ("([^\\w\\W])|b", ["b", "ab", "", "bb"], "ab "),
    ("(a|[^\\s\\S])+c", ["aac", "c", "ac", "aab"], "abc"),
    ("x(?:[^\\d\\D]y)?z", ["xz", "xyz", "xxz"], "xyz1"),
    ("(?m)(^a|b)c", ["ac", "bc", "xac", "x\nac", "xbc"], "abc\nx"),
    ("(?m)(^)(a*)$", ["a", "\naa\n", "ba\naa", ""], "ab\n"),
    ("(a|ab)(c|bcd)(d*)", ["abcd", "acd", "abcdd", "ab"], "abcd"),
    ("(?:(a)|b)*c", ["abc", "bac", "c", "aab"], "abc"),
    ("(a)?(?:b|(c))+d", ["abcd", "bd", "cd", "acbd", "abc"], "abcd"),
    ("((a)|(b)|(c))*?d", ["abcd", "d", "cbad", "abc"], "abcd"),
    ("(?i)(get|post|put|patch)\\s+(/\\S*)", ["GET /a", "post /", "Put  /x y", "get/"], "getposuaGETPOSTU / "),
    ("\\b(if|in|int|is|i)\\b(\\s*)(=?)", ["int x", "i=1", "if", "isx", "in  ="], "ifnts= x"),
    ("([a-z]+)(?:-([a-z]+))*@((?:[a-z]+\\.)+)([a-z]{2,})", ["foo-bar-baz@a.b.cd", "a@b.cd", "a-@b.cd", "a@b.c"], "ab-@.cd "),
    ("(\\d+)(?:\\.(\\d+))?(?:\\.(\\d+))?(-[a-z]+)?", ["1.2.3-rc", "10.20", "7", "1..2", "1.2.3.4-x"], "0123.-ab "),
]

# Byte-mode patterns over NUL and bytes >= 0x80 (seeds and alphabet carry
# the raw bytes as surrogate escapes): the class scans' high-nibble
# tables, first-byte and arm-filter bitmaps, literal probes.
_HB = lambda *bs: "".join(chr(0xDC00 + b) if b >= 0x80 else chr(b) for b in bs)
BYTES = [
    ("[\\x80-\\xff]+", [_HB(0x80, 0xFF), "a" + _HB(0xC3, 0xA9) + "b", _HB(0x7F, 0x80), "ab"], "ab" + _HB(0x80, 0xBF, 0xC3, 0xFF, 0x7F)),
    ("[^\\x00-\\x7f]{2,}", [_HB(0xC3, 0xA9), "a" + _HB(0xFF, 0xFE, 0xFD) + "b", _HB(0x80), "ab"], "ab" + _HB(0x80, 0xC3, 0xFF, 0x00)),
    ("\\xff\\xfe?", [_HB(0xFF, 0xFE), _HB(0xFF), "a" + _HB(0xFF) + "a", _HB(0xFE)], "a" + _HB(0xFF, 0xFE, 0xFD)),
    ("a[\\x00-\\x1f]b", ["a\x00b", "a\x1fb", "a b", "a\nb"], "ab\x00\x1f \n"),
    ("\\x00+", ["\x00", "a\x00\x00b", "ab", "\x00" * 40], "ab\x00"),
    ("[\\xc0-\\xdf][\\x80-\\xbf]", [_HB(0xC3, 0xA9), _HB(0xC3, 0x41), _HB(0xE0, 0x80), "a" + _HB(0xDF, 0xBF)], "a" + _HB(0xC3, 0xA9, 0x80, 0xE0, 0xBF)),
    ("[^a\\xff]+b", ["ccb", _HB(0xFE) + "b", _HB(0xFF) + "b", "ab", "b"], "abc" + _HB(0xFF, 0xFE)),
    ("(\\xc3[\\x80-\\xbf])+", [_HB(0xC3, 0xA9, 0xC3, 0xBF), _HB(0xC3), "a" + _HB(0xC3, 0x80) + "b"], "ab" + _HB(0xC3, 0xA9, 0x80, 0xBF, 0xC2)),
    ("\\w+\\xff", ["ab" + _HB(0xFF), _HB(0xFF), "a" + _HB(0xFE), "a_" + _HB(0xFF, 0xFF)], "ab_ " + _HB(0xFF, 0xFE)),
    (".\\x80.", ["a" + _HB(0x80) + "b", _HB(0x80, 0x80, 0x80), "\n" + _HB(0x80) + "a", _HB(0x80)], "ab\n" + _HB(0x80, 0x81)),
    ("(?s).\\xff.", ["a" + _HB(0xFF) + "\n", "\n" + _HB(0xFF, 0xFF), _HB(0xFF, 0xFF)], "a\n" + _HB(0xFF, 0xFE)),
    ("[\\x7f-\\x81]", ["\x7f", _HB(0x80), _HB(0x81), _HB(0x82), "~"], "a~\x7f" + _HB(0x80, 0x81, 0x82)),
    ("\\x80*a", ["a", _HB(0x80, 0x80) + "a", _HB(0x80), "b" + _HB(0x80) + "a"], "ab" + _HB(0x80, 0x81)),
    ("\\W\\xfe\\W", [" " + _HB(0xFE) + " ", _HB(0xFF, 0xFE, 0xFD), "a" + _HB(0xFE) + "a", _HB(0xFE)], "a " + _HB(0xFE, 0xFF, 0xFD)),
    ("\\S\\xff\\s?", ["a" + _HB(0xFF) + " ", _HB(0xFF, 0xFF), " " + _HB(0xFF)], "a " + _HB(0xFF, 0xFE)),
    ("\\b\\xff|\\xff\\b", ["a" + _HB(0xFF), _HB(0xFF) + "a", _HB(0xFF), " " + _HB(0xFF) + " "], "a " + _HB(0xFF)),
    ("(?i)\\xe9|E\\xc9", [_HB(0xE9), _HB(0xC9), "e" + _HB(0xC9), "E" + _HB(0xE9)], "eE" + _HB(0xE9, 0xC9)),
    ("([\\x80-\\xbf]+)|([\\xc0-\\xff]+)|(a+)", [_HB(0x80, 0xC3, 0xA9) + "a", "aa" + _HB(0xFF), _HB(0xBF, 0xC0)], "a" + _HB(0x80, 0xBF, 0xC0, 0xFF)),
    ("\\xf0[\\x90-\\xbf][\\x80-\\xbf]{2}", [_HB(0xF0, 0x9F, 0x98, 0x80), _HB(0xF0, 0x80, 0x80, 0x80), "a" + _HB(0xF0, 0x9F, 0x98, 0x80, 0xF0)], "a" + _HB(0xF0, 0x9F, 0x98, 0x80, 0x90)),
    ("[\\xfe\\xff][^\\xfe\\xff]*[\\xfe\\xff]", [_HB(0xFF) + "ab" + _HB(0xFE), _HB(0xFF, 0xFF), _HB(0xFF) + "a"], "ab" + _HB(0xFF, 0xFE, 0xFD)),
    ("needle\\xff", ["needle" + _HB(0xFF), "needle", "xneedle" + _HB(0xFF) + "y", "needl" + _HB(0xFF)], "nedl" + _HB(0xFF, 0xFE)),
    ("\\xc3\\xa9|\\xc3\\xa8|\\xe2\\x82\\xac", [_HB(0xC3, 0xA9), _HB(0xC3, 0xA8), _HB(0xE2, 0x82, 0xAC), _HB(0xC3, 0xE2, 0x82)], "a" + _HB(0xC3, 0xA9, 0xA8, 0xE2, 0x82, 0xAC)),
]

# Anchors, empty groups and lookarounds at a group's edge, where a search
# loop that checks an anchor or a first byte itself can step over a SAVE.
EDGE = [
    ("(?m)(a$)\\n?(b)?", ["a\nb", "a", "ab", "xa\n"], "ab\nx"),
    ("(a\\b)( ?)(\\bb)", ["a b", "ab", "a  b", "xa b"], "ab x"),
    ("(\\b)(\\w+)(\\b)", ["ab", " ab ", "a b", "--"], "ab -"),
    ("(?m)(^)?(a)", ["a", "ba", "b\na"], "ab\n"),
    ("()a(|b)(c|)", ["a", "abc", "ac", "xab"], "abcx"),
    ("(a)*?(b)", ["b", "ab", "aab", "aa"], "ab"),
    ("(?m)(?:(^a)|(b$))+", ["ab", "a\nb", "b\na", "ba"], "ab\n"),
    ("(\\Aa)|(b\\z)", ["a", "b", "ab", "ba", "xb"], "abx"),
    ("(?m)(^\\s*)(\\w+)(\\s*$)", ["  ab  ", "ab", "x y\n z ", " \n"], "ab \nxyz"),
    ("(?m)(^#+)\\s*(.*?)\\s*(#*$)", ["# a #", "## b", "#", "x\n# c ##\n"], "# abcx\n"),
    ("(?i)(^get|post$)", ["GET", "a post", "getx", "postx"], "getposGETPOST ax"),
    ("(\\B)(a+)(\\B)", ["baab", "aa", "b a b", "xaax"], "abx "),
    ("(?m)^(?:(a)|(b))*$", ["ab", "ba\nab", "abc", ""], "abc\n"),
    ("((^|,)(\\w*))+", ["a,b", ",", "a,,b", "x y"], "ab, xy"),
    ("(?m)($)(\\n)(^)", ["a\nb", "\n", "\n\n", "ab"], "ab\n"),
    ("(^)(a)|(b)($)", ["a", "b", "ab", "ba", "xb"], "abx"),
    ("(?m)(.*)$(\\n)?(^.*)?", ["a\nb", "ab", "\n", "a\n\nb"], "ab\n"),
    ("(?m)(?P<k>^\\w+)\\s*=\\s*(?P<v>.*)$", ["k=v", "# c\nkey = val\n", "=x", " k=v"], "kv= #\nc"),
    ("(?=(a))a", ["a", "ba", "aa", "b"], "ab"),
    ("(?<=(x))a", ["xa", "a", "xxa", "ax"], "ax"),
    ("(?m)(?=^)(a)", ["a", "ba", "b\na"], "ab\n"),
    ("(?m)(?:^|,)(\\w+)", ["a,b", "x\ny,z", ",", "a b"], "ab,\nxyz "),
    ("(?m)^(\\w+)|(\\d+)$", ["ab 12", "12", "a\n1", " x 3"], "ab12 \nx3"),
    ("(^|\\s)(\\w+)(\\s|$)", ["ab", " ab ", "a b c", "-a-"], "abc -"),
    ("(?:^|\\b)(a+)", ["aa", "b aa", "baa", "a-a"], "ab -"),
    ("(\\A)(a)|(b)(\\z)", ["a", "b", "ab", "ba", "xb"], "abx"),
    ("(?m)(^)+a", ["a", "ba", "b\na"], "ab\n"),
    ("(?m)(^)*a", ["a", "ba", "b\na"], "ab\n"),
    ("(?m)((^a)|(^b))c", ["ac", "bc", "xac", "x\nbc"], "abcx\n"),
    ("(?i)(?m)(^a)b", ["ab", "x\nAB", "xab"], "abxAB\n"),
    ("(?m)(?:(^a))b", ["ab", "x\nab", "xab"], "abx\n"),
    ("(?m)(?P<x>(^))a\\2?", ["a", "x\na", "xa"], "ax\n"),
]

SCAN_SETS = ["\\d", "[a-f0-9]", "[A-Z]", "[a-c]", "[xyz]", "\\w", "[^a-c]", "[ .-]"]


def t_scan(ctx):
    """What the start scanners are for: a fixed sequence of classes and
    bytes, alone, in an alternation, or behind a loop; a loop that ends in a
    literal; a required literal behind a gap; a pattern tied to the end; some
    with a backreference or a lookaround."""
    rng = ctx.rng

    def seq(lo, hi):
        out = []
        for _ in range(rng.randint(lo, hi)):
            x = Node("lit", rng.choice("abx-:/.T")) if rng.random() < 0.45 else Node("set", rng.choice(SCAN_SETS))
            if rng.random() < 0.3:
                x = Node("rep", x, rng.randint(1, 4), None, False)
                x.c = x.b if rng.random() < 0.7 else x.b + rng.randint(1, 3)
            out.append(x)
        return Node("cat", out)

    def loop(sets, lo=1):
        return Node("rep", Node("set", rng.choice(sets)), lo, None, rng.random() < 0.15)

    words = ["\\w", "[a-z]", "[a-zA-Z0-9_]", "[a-c]", "[^ ]", "\\S"]
    r = rng.random()
    if r < 0.3:
        body = seq(3, 8)
    elif r < 0.5:
        body = Node("alt", [seq(2, 6) for _ in range(rng.randint(2, 9))])
    elif r < 0.7:
        body = Node("cat", [loop(words, rng.randint(0, 1)), lit_word(ctx, 1, 3)] + ([loop(words, 0)] if rng.random() < 0.3 else []))
    elif r < 0.8:
        body = Node("cat", [lit_word(ctx, 1, 3), loop([".", "[^a]", "\\w"], 0), lit_word(ctx, 1, 3)])
    elif r < 0.9:
        body = Node("cat", [seq(1, 2), loop(words + ["[ \\t]"])] if rng.random() < 0.5 else [loop(words + ["[ \\t]"])])
        return Node("cat", [body, Node("anc", "$")])
    else:
        body = Node("cat", [Node("rep", Node("set", "[a-z]"), rng.randint(1, 3), rng.choice([None, 5, 7]), False), seq(1, 3)])
    r = rng.random()
    if body.k == "alt" and r < 0.7:
        body = Node("grp", body, "non")
    if r < 0.2:
        ctx.ngroups += 1
        ctx.closed.append(ctx.ngroups)
        body = Node("grp", body, "cap", ctx.ngroups)
    parts = [body]
    if rng.random() < 0.3:
        parts.insert(0, Node("anc", "\\b"))
    # What no DFA runs: the scans must see it for what it is.
    if ctx.closed and rng.random() < 0.4:
        parts.append(Node("ref", ctx.closed[-1]))
    if rng.random() < 0.15:
        ahead = rng.random() < 0.6
        parts.insert(rng.randint(0, len(parts)), Node("look", seq(1, 2) if ahead else Node("set", rng.choice(SCAN_SETS)), ahead, rng.random() < 0.4))
    if rng.random() < 0.3:
        parts.append(Node("anc", rng.choice(["\\b", "$"])))
    return Node("cat", parts)


def t_window(ctx):
    """Words with a counted window between them (`Tom.{10,25}river` in both
    orders, `[a-z]{2,6} .{0,30}Result`): no table holds them, and the start
    plans, the backtracker and the lazy automaton answer in turns."""
    rng = ctx.rng

    def words():
        w = [lit_word(ctx, 2, 5) for _ in range(rng.randint(1, 3))]
        return w[0] if len(w) == 1 else Node("grp", Node("alt", w), "non")

    def window():
        lo = rng.choice([0, 0, 1, 3, 10])
        return Node("rep", Node("set", rng.choice([".", ".", "[^a]", "[^ ]", "\\w", "[ab ]"])), lo, lo + rng.randint(9, 45), rng.random() < 0.15)

    def lead():
        x = Node("rep", Node("set", rng.choice(["[a-z]", "[A-Za-z]", "\\w", "[0-9]"])), rng.randint(1, 4), rng.randint(5, 9), False)
        return Node("cat", [x, Node("set", rng.choice(["\\s", "[ -]", "[^a-z]"]))])

    r = rng.random()
    if r < 0.4:
        a, b = words(), words()
        body = Node("alt", [Node("cat", [a, window(), b]), Node("cat", [b, window(), a])])
    elif r < 0.75:
        body = Node("cat", [lead(), window(), words()] + ([window(), Node("set", rng.choice(["[A-Z]", "\\d", "\\s"]))] if rng.random() < 0.6 else []))
    else:
        body = Node("cat", [words(), window(), words()])
    if rng.random() < 0.25:
        ctx.ngroups += 1
        ctx.closed.append(ctx.ngroups)
        body = Node("grp", body, "cap", ctx.ngroups)
    return body


def t_heads(ctx):
    """Branches that begin with a literal, and what follows them
    (`agg[act]taaa|ttta[agt]cct`): Teddy looks for the starts, or a fingerprint
    in its place (`alt_fingerprint`; lower PREFIX_NEAR to 16 to reach that on
    texts as short as these)."""
    rng = ctx.rng

    def branch():
        parts = [lit_word(ctx, 2, 4)]
        for _ in range(rng.randint(0, 2)):
            x = Node("set", rng.choice(["[ab]", "[^a]", "\\d", "[a-c]", "\\w", "."]))
            if rng.random() < 0.25:
                x = Node("rep", x, rng.randint(0, 1), rng.randint(2, 4), rng.random() < 0.2)
            parts.append(x)
            if rng.random() < 0.7:
                parts.append(lit_word(ctx, 1, 3))
        return Node("cat", parts)

    body = Node("grp", Node("alt", [branch() for _ in range(rng.choice([2, 2, 3, 4, 5]))]), "non")
    if rng.random() < 0.3:
        body = Node("cat", [body, Node("set", rng.choice(["\\d", "[a-z]", "\\s"]))])
    return body


def t_start(ctx):
    """A group that begins the pattern and has `^` for one arm
    (`(?:^|/)[a-c]+`): the searches go on without it behind the start."""
    rng = ctx.rng
    arms = [lit_word(ctx, 1, 2) if rng.random() < 0.5 else Node("set", rng.choice(["[a-c]", "\\s", "[^a]", "[^\\]b]", "\\W", "[,;]"]))
            for _ in range(rng.choice([1, 1, 1, 2]))]
    arms.insert(rng.randint(0, len(arms)), Node("set", "^"))
    group = Node("grp", Node("alt", arms), rng.choice(["non", "cap"]))
    parts = [group]
    for _ in range(rng.randint(0, 3)):
        x = Node("set", rng.choice(["[a-c]", "\\w", "[^,]", ".", "\\d"])) if rng.random() < 0.6 else lit_word(ctx, 1, 3)
        if rng.random() < 0.5:
            x = Node("rep", x, rng.randint(0, 1), rng.choice([1, 3, None]), rng.random() < 0.2)
        if rng.random() < 0.3:
            x = Node("grp", x, "cap")
        parts.append(x)
    return Node("cat", parts)


def t_words(ctx):
    """A list of whole words (literal_list.mojo): letters in either case, options,
    small sets, entries that begin with another one, and of two words."""
    rng = ctx.rng

    def word():
        alpha = rng.choice(["ab", "abc", "abcxyz", "ABab_1", "abcdefghij"])
        n = rng.choice([1, 2, 2, 3, 3, 4, 5, 7, 8, 9, 12, 17])
        parts = [Node("lit", rng.choice(alpha)) for _ in range(n)]
        r = rng.random()
        if r < 0.1:
            parts.append(Node("rep", Node("lit", rng.choice(alpha)), 0, 1, rng.random() < 0.3))
        elif r < 0.2:
            parts[rng.randrange(n)] = Node("set", rng.choice(["[ab]", "[Aa]", "[a-c]", "[0-2]"]))
        elif r < 0.35:
            parts += [Node("lit", rng.choice(" -.")), Node("lit", rng.choice(alpha)), Node("lit", rng.choice(alpha))]
        return Node("cat", parts)

    words = [word() for _ in range(rng.choice([8, 9, 12, 20, 40]))]
    for _ in range(rng.choice([0, 1, 3])):
        w = rng.choice(words)
        words.insert(rng.randrange(len(words) + 1), Node("cat", w.a + [Node("lit", rng.choice(" -")), Node("lit", "a")]))
    body = Node("alt", words)
    if rng.random() < 0.4:
        ctx.ngroups += 1
        ctx.closed.append(ctx.ngroups)
        body = Node("grp", body, "cap", ctx.ngroups)
    else:
        body = Node("grp", body, "non")
    return Node("cat", [Node("anc", "\\b"), body, Node("anc", "\\b")])


def t_lists(ctx):
    """The same lists with nothing around them (literal_list.mojo)."""
    return t_words(ctx).a[1]


def t_fields(ctx):
    """Tokens of several fields, small classes a few bytes long with separators
    between them: addresses, dates, card and phone numbers, `x://y|z@y`. What
    bit_starts.mojo is for."""
    rng = ctx.rng
    cls = ["\\d", "[0-9]", "\\d", "[a-f0-9]", "[A-Z]", "[ab]", "[^ @]", "[^ /]", "\\w", "[a-z]"]

    def field(c):
        r = rng.random()
        if r < 0.6:
            lo = rng.randint(1, 4)
            return Node("rep", Node("set", c), lo, lo + rng.choice([0, 1, 2, 3]), False)
        if r < 0.8:
            return Node("rep", Node("set", c), rng.randint(1, 2), None, rng.random() < 0.15)
        x = Node("cat", [Node("lit", rng.choice("12a")), Node("set", rng.choice(["[0-4]", "[a-c]"])), Node("set", c)])
        return Node("grp", Node("alt", [x, Node("rep", Node("set", c), 1, 2, False)]), "non")

    def token():
        c = rng.choice(cls)
        sep = Node("lit", rng.choice(".-:/@ =")) if rng.random() < 0.7 else Node("set", rng.choice(["[-. ]", "[:/]", "\\s"]))
        if rng.random() < 0.3:
            sep = Node("rep", sep, 0, 1, False)
        if rng.random() < 0.5:
            n = rng.randint(1, 4)
            return Node("cat", [Node("rep", Node("grp", Node("cat", [field(c), sep]), "non"), n, n, False), field(c)])
        out = [field(c)]
        for _ in range(rng.randint(1, 3)):
            out += [sep, field(rng.choice(cls) if rng.random() < 0.5 else c)]
        return Node("cat", out)

    body = token()
    if rng.random() < 0.2:
        body = Node("grp", Node("alt", [body, token()]), "non")
    if rng.random() < 0.2:
        ctx.ngroups += 1
        ctx.closed.append(ctx.ngroups)
        body = Node("grp", body, "cap", ctx.ngroups)
    parts = [body]
    if rng.random() < 0.4:
        parts.insert(0, Node("anc", "\\b"))
    if rng.random() < 0.4:
        parts.append(Node("anc", rng.choice(["\\b", "\\b", "\\B", "$"])))
    return Node("cat", parts)


def t_ahead(ctx):
    """A first choice that may stay open for any number of bytes, and something
    short that matches where it does not close: `.*;|\\w+`. What ahead.mojo is
    for."""
    rng = ctx.rng

    def loop():
        c = rng.choice([".", "[^\\n]", "[a-z ]", "\\w", "[^=]", "[^a]", "[a-c]"])
        return Node("rep", Node("set", c), rng.randint(0, 1), None, rng.random() < 0.2)

    def small():
        x = Node("set", rng.choice(["\\w", "[a-c]", "\\S", ".", "[A-Z]", "\\d"]))
        return Node("rep", x, 1, None, False) if rng.random() < 0.3 else x

    def close():
        return Node("set", rng.choice(["=", "[^A-Z]", '"', "\\d", "[-=]", "z"]))

    arms = []
    for _ in range(rng.randint(1, 2)):
        arm = [Node("set", rng.choice(["a", '"', "[a-c]", "/"]))] if rng.random() < 0.7 else []
        arm += [loop(), close()]
        if rng.random() < 0.3:
            arm += [loop(), close()]
        arms.append(Node("cat", arm))
    arms.append(small())
    if rng.random() < 0.2:
        arms.append(small())
    return Node("alt", arms)


def t_arms(ctx):
    """A loop over arms that the next byte tells apart, most in groups, and an
    exit that an anchor, a lazy loop or a byte of an arm decides:
    `(?:(\\d+)|([a-z])|;)+\\b`. For the loops of `_sbt_general_loop` and the
    table of single-byte arms."""
    rng = ctx.rng

    def cap(sub):
        idx = ctx.ngroups + 1
        ctx.ngroups = idx
        ctx.closed.append(idx)
        return Node("grp", sub, "cap", idx)

    def arm(c):
        x = Node("set", c) if c[0] in "[\\" else Node("lit", c)
        r = rng.random()
        if r < 0.3:
            x = Node("rep", x, 1, None, rng.random() < 0.15)
        elif r < 0.38:
            x = Node("cat", [x, Node("set", rng.choice(["[a-c]", "\\d", "[;=]", "\\w"]))])
        elif r < 0.43:
            x = Node("cat", [Node("anc", "\\b"), x])
        return cap(x) if rng.random() < 0.65 else x

    kinds = ["a", "b", "c", "x", "\\d", "[A-Z]", ";", "=", " ", "-"]
    if rng.random() < 0.25:
        kinds += ["[a-c]", "\\w", "\\n"]
    if rng.random() < 0.5:
        # Both sides of a \\b in one arm: giving bytes back finds an exit.
        kinds = [k for k in kinds if k not in ("a", ";", " ", "b")]
        kinds += ["[a;]", "[ b]"] * 2
    arms = [arm(c) for c in rng.sample(kinds, rng.choice([2, 3, 4, 5, 6, 8]))]
    lo, hi = rng.choice([(0, None), (1, None), (1, None), (1, None), (2, None), (0, 1), (1, 3)])
    x = Node("rep", Node("grp", Node("alt", arms), "non"), lo, hi, rng.random() < 0.25)
    parts = [x]
    if rng.random() < 0.15:
        parts.insert(0, cap(Node("rep", Node("set", rng.choice(["\\w", "[a-c]", "\\s"])), 0, None, False)))
    r = rng.random()
    if r < 0.4:
        parts.append(Node("anc", rng.choice(["\\b", "\\B", "$", "\\b"])))
    if 0.3 < r < 0.7:
        tail = Node("set", rng.choice(["[a-c]", "\\d", "[^a]", "\\w", "[;.]", "z"]))
        parts.append(Node("rep", tail, 0, 1, False) if rng.random() < 0.3 else cap(tail))
    return Node("cat", parts)


def t_ends(ctx):
    """Patterns tied to the end of the input or of a line: what a search
    from there must refuse or answer as the forward engines do."""
    rng = ctx.rng
    sets = ["[ \\t]", "[a-c]", "\\w", "\\d", "[^a-c]", "[^ \\n]", ".", "\\s", "\\S"]

    def piece():
        x = Node("lit", rng.choice("abc x;~~`")) if rng.random() < 0.3 else Node("set", rng.choice(sets))
        r = rng.random()
        if r < 0.6:
            lo = rng.randint(0, 2)
            x = Node("rep", x, lo, rng.choice([None, None, lo + 2]), rng.random() < 0.25)
        return x

    def seq():
        return Node("cat", [piece() for _ in range(rng.randint(1, 3))])

    body = seq() if rng.random() < 0.7 else Node("grp", Node("alt", [seq() for _ in range(rng.randint(2, 3))]), "non")
    parts = [body]
    if rng.random() < 0.3:
        ctx.ngroups += 1
        ctx.closed.append(ctx.ngroups)
        parts = [Node("grp", body, "cap", ctx.ngroups)]
        if rng.random() < 0.4:
            parts.append(Node("ref", ctx.ngroups))
    if rng.random() < 0.2:
        parts.insert(0, Node("anc", rng.choice(["\\b", "^"])))
    if rng.random() < 0.15:
        parts.append(piece())
    if rng.random() < 0.15:
        ahead = rng.random() < 0.5
        parts.insert(rng.randint(0, len(parts)), Node("look", Node("set", rng.choice(sets)), ahead, rng.random() < 0.5))
    if rng.random() < 0.15:
        parts.append(Node("anc", "\\b"))
    parts.append(Node("anc", rng.choice(["$", "$", "$", "$", "\\z"])))
    if rng.random() < 0.1:
        return Node("alt", [Node("cat", parts), Node("cat", [piece(), Node("anc", rng.choice(["$", "\\z"]))])])
    return Node("cat", parts)


def t_tokens(ctx):
    """Short matches side by side, read without a choice to come back to
    (tokens.mojo): loops over sets that what follows them cannot begin with,
    options, arms, one-byte lookaround, captures around any of it."""
    rng = ctx.rng
    fams = [
        (["\\w", "[a-c]", "[a-zA-Z_]", "\\d", "[0-9a-f]"], "=:;,&-. \t\"<>\n"),
        (["[^,\\n]", "[^&=]", "[^\"\\n]", "[^<>]", "\\S"], "&=\"<>\n "),
        (["\\s", "[ \\t]"], "ab,;=0\n"),
        (["\\d", "[1-9]", "[a-f\\d]"], ".-eE+:, "),
    ]

    def cap(x):
        if rng.random() < 0.35 and ctx.ngroups < 6:
            ctx.ngroups += 1
            ctx.closed.append(ctx.ngroups)
            return Node("grp", x, "cap", ctx.ngroups)
        return x

    def item(depth):
        sets, seps = rng.choice(fams)
        x = Node("set", rng.choice(sets))
        r = rng.random()
        if r < 0.55:
            x = Node("rep", x, rng.choice([0, 1, 1, 2]), rng.choice([None, None, None, 3, 5]), rng.random() < 0.12)
        elif r < 0.7:
            n = rng.randint(2, 6)
            x = Node("rep", x, n, n, False)
        out = [cap(x)]
        r = rng.random()
        if r < 0.75:
            out.append(Node("lit", rng.choice(seps)))
        elif r < 0.85:
            out.append(Node("rep", Node("set", "[-+ ]"), 0, 1, False))
        x = Node("cat", out)
        r = rng.random()
        if depth and r < 0.15:
            x = Node("rep", Node("grp", item(0), "non"), 0, 1, rng.random() < 0.2)
        elif depth and 0.4 < r < 0.55:
            # a loop over more than one byte
            x = Node("rep", Node("grp", item(0), "non"), rng.choice([0, 1]), None, False)
        elif depth and r < 0.3:
            x = cap(Node("grp", Node("alt", [item(0) for _ in range(rng.randint(2, 3))]), "non"))
        elif depth and r < 0.36:
            x = Node("rep", Node("grp", item(0), "non"), 2, 2, False)
        return x

    parts = [item(1) for _ in range(rng.randint(1, 3))]
    ctx.has_look = True
    r = rng.random()
    if r < 0.12:
        parts.insert(0, Node("anc", "\\b"))
    elif r < 0.26:
        parts.insert(0, Node("anc", "^"))
    elif r < 0.36:
        parts.insert(0, Node("grp", Node("alt", [Node("anc", "^"), Node("lit", ",")]), "non"))
    elif r < 0.44:
        parts.insert(0, Node("look", Node("set", rng.choice(["\\w", "[a-c]", "\\d"])), False, rng.random() < 0.4))
    if ctx.closed and rng.random() < 0.15:
        ctx.has_backref = True
        g = rng.choice(ctx.closed)
        if rng.random() < 0.4:
            # `(["'])(?:(?!\\1).)*\\1`
            body = Node("cat", [Node("look", Node("ref", g), True, True), Node("set", rng.choice(["[^\\n]", "\\w", "[a-c,;]"]))])
            parts.append(Node("rep", Node("grp", body, "non"), 0, None, False))
        parts.append(Node("ref", g))
    r = rng.random()
    if r < 0.36 and rng.random() < 0.7:
        # the end right behind a loop, which a window may cut off
        parts.append(cap(Node("rep", Node("set", rng.choice(["\\w", "[a-c]", "[^,\\n]", "[^\"\\n]", "\\d", "[ \\t]"])), rng.choice([0, 1]), None, False)))
    if r < 0.24:
        parts.append(Node("anc", rng.choice(["\\b", "$", "$"])))
    elif r < 0.29:
        # `(?=(?:\\d{3})+(?!\\d))`
        n = rng.randint(1, 3)
        x = rng.choice(["\\d", "[a-c]"])
        unit = Node("rep", Node("grp", Node("rep", Node("set", x), n, n, False), "non"), rng.choice([0, 1]), None, False)
        parts.append(Node("look", Node("cat", [unit, Node("look", Node("set", x), True, True)]), True, rng.random() < 0.2))
    elif r < 0.36:
        parts.append(Node("look", Node("set", rng.choice(["\\w", "[a-c]", "\\d", "[,;]"])), True, rng.random() < 0.5))
    return Node("cat", parts)


TEMPLATES = {
    "tokens": t_tokens,
    "scan": t_scan,
    "ends": t_ends,
    "window": t_window,
    "heads": t_heads,
    "words": t_words,
    "start": t_start,
    "lists": t_lists,
    "fields": t_fields,
    "ahead": t_ahead,
    "arms": t_arms,
    "misc": t_raw_from(MISC),
    "edge": t_raw_from(EDGE),
    "bytes": t_raw_from(BYTES),
    "lookcata": t_raw_from(LOOKCATA),
    "bigalt": t_bigalt,
    "longlit": t_longlit,
    "wbm": t_wbm,
    "capbt": t_capbt,
    "nlmix": t_nlmix,
    "cata2": t_cata2,
    "sandwich": t_sandwich,
    "pivot": t_pivot,
    "idiom": t_idiom,
    "cata": t_raw_from(CATA),
    "real": t_raw_from(REAL),
    "nl": t_nl,
    "run": t_run,
    "lead": t_lead,
    "pure": t_pure_literal,
    "prefix": t_prefix,
    "inner": t_inner,
    "teddy": t_teddy,
    "altnl": t_alt_nonlit,
    "overflow": t_overflow,
    "onepass": t_onepass,
    "ladder": t_ladder,
    "anchor": t_anchor,
    "backref": t_backref,
    "look": t_look,
    "lazy": t_lazy,
    "empty": t_emptyish,
    "random": t_random,
    "capture": t_capture,
}

PROFILES = {
    "tokens": dict(tw=dict(tokens=1), p_i=0.08, p_s=0.1, p_m=0.35, maxlen=400, dense=True),
    "ends": dict(tw=dict(ends=1), p_i=0.05, p_s=0.15, p_m=0.6, maxlen=400),
    "window": dict(tw=dict(window=1), p_i=0.1, p_s=0.2, p_m=0.05, maxlen=400),
    "heads": dict(tw=dict(heads=1), p_i=0.1, p_s=0.1, p_m=0.05, maxlen=400),
    "start": dict(tw=dict(start=1), p_i=0.1, p_s=0.1, p_m=0.05, maxlen=400),
    "words": dict(tw=dict(words=1), p_i=0.3, p_s=0.0, p_m=0.0, maxlen=400),
    "lists": dict(tw=dict(lists=1), p_i=0.3, p_s=0.0, p_m=0.0, maxlen=400),
    "fields": dict(tw=dict(fields=1), p_i=0.1, p_s=0.0, p_m=0.05, maxlen=400),
    "ahead": dict(tw=dict(ahead=1), p_i=0.1, p_s=0.1, p_m=0.0, maxlen=400),
    "arms": dict(tw=dict(arms=1), p_i=0.05, p_s=0.05, p_m=0.1, maxlen=200),
    "scan": dict(tw=dict(scan=1), p_i=0.12, p_s=0.1, p_m=0.12, maxlen=300),
    "parts": dict(tw=dict(parts=1)),
    "misc": dict(tw=dict(misc=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "edge": dict(tw=dict(edge=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "bytes": dict(tw=dict(bytes=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "lookcata": dict(tw=dict(lookcata=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "bigalt": dict(tw=dict(bigalt=1), p_i=0.12, p_s=0.0, p_m=0.05, maxlen=400),
    "look": dict(tw=dict(look=12, random=10, capture=6, lazy=4, anchor=4, capbt=6), w_ref=0.0, w_look=1.2, cap=0.7, w_grp=1.8),
    "longlit": dict(tw=dict(longlit=1), p_i=0.15, p_s=0.05, p_m=0.05, maxlen=150),
    "wbm": dict(tw=dict(wbm=1), p_i=0.08, p_s=0.05, p_m=0.0),
    "capbt": dict(tw=dict(capbt=1), p_i=0.08, p_s=0.05, p_m=0.08, cap=0.9, w_ref=0.3, w_look=0.3),
    "nlmix": dict(tw=dict(nlmix=1), p_i=0.0, p_s=0.0, p_m=0.15),
    "cata2": dict(tw=dict(cata2=1), p_i=0.0, p_s=0.0, p_m=0.0, raw_gen=True),
    "shortlit": dict(tw=dict(inner=10, pivot=6, sandwich=4, prefix=4, idiom=6), p_i=0.1, p_s=0.05, p_m=0.08, short=True),
    "run": dict(tw=dict(run=1), p_i=0.1, p_s=0.1, p_m=0.05),
    "lead": dict(tw=dict(lead=1), p_i=0.15, p_s=0.1, p_m=0.05),
    "sandwich": dict(tw=dict(sandwich=1), p_i=0.1, p_s=0.0, p_m=0.1),
    "lanes2": dict(
        tw=dict(sandwich=10, pivot=12, teddy=10, onepass=10, overflow=10, inner=12, pure=5, backref=5, anchor=4, ladder=4),
        p_i=0.1,
        p_s=0.1,
        p_m=0.08,
    ),
    "idiom": dict(tw=dict(idiom=1), p_i=0.08, p_s=0.05, p_m=0.08),
    "idiomcap": dict(tw=dict(idiom=1), p_i=0.08, p_s=0.05, p_m=0.08, idiom_cap=0.9),
    "cata": dict(tw=dict(cata=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "real": dict(tw=dict(real=1), p_i=0.0, p_s=0.0, p_m=0.0, raw=True),
    "nl": dict(tw=dict(nl=10), p_i=0.0, p_s=0.0, p_m=0.1),
    "nlc": dict(tw=dict(nl=10), p_i=0.0, p_s=0.0, p_m=0.1, nl_counted=0.8),
    "default": dict(
        tw=dict(pure=2, prefix=5, inner=5, teddy=6, altnl=5, overflow=3, onepass=5, ladder=4, anchor=7, backref=5, look=5, lazy=6, empty=5, random=22, capture=8)
    ),
    "dfa": dict(
        tw=dict(pure=1, prefix=6, inner=8, teddy=6, altnl=8, overflow=6, ladder=6, anchor=8, lazy=8, empty=3, random=20),
        cap=0.0,
        w_ref=0.0,
        w_look=0.0,
        w_grp=0.6,
    ),
    "caps": dict(
        tw=dict(onepass=10, capture=14, backref=6, random=14, anchor=4, lazy=5, empty=5, teddy=2),
        cap=0.9,
        w_grp=2.5,
        w_ref=0.4,
    ),
    "bt": dict(
        tw=dict(backref=10, look=12, lazy=6, random=14, capture=6, anchor=5, empty=3),
        w_ref=0.8,
        w_look=0.9,
        cap=0.8,
        w_grp=2.0,
    ),
    "flags": dict(
        tw=dict(prefix=8, inner=6, teddy=8, altnl=5, onepass=5, anchor=6, backref=6, look=6, lazy=4, random=20, capture=8, pure=4),
        w_anc=0.9,
        midway=0.3,
    ),
    "anchors": dict(
        tw=dict(anchor=14, empty=8, random=14, inner=4, teddy=4, lazy=4, look=3, altnl=4),
        w_anc=1.8,
        w_empty=0.3,
        empty_alt=0.25,
    ),
    "chars": dict(
        tw=dict(prefix=6, inner=6, teddy=8, altnl=5, onepass=5, ladder=5, anchor=5, backref=5, look=7, lazy=6, empty=4, random=22, capture=8),
        chars=1.0,
    ),
    "lazyq": dict(
        tw=dict(lazy=14, random=14, ladder=8, overflow=4, capture=5, altnl=4, onepass=3),
        lazy=0.5,
        big=0.2,
        w_rep=3.6,
    ),
}


def gen_pattern(rng, prof):
    ctx = Ctx(rng, prof)
    tw = prof["tw"]
    names = list(tw.keys())
    t = rng.choices(names, weights=[tw[n] for n in names])[0]
    node = TEMPLATES[t](ctx)
    flags = ""
    r = rng.random()
    if r < prof.get("p_i", 0.16):
        flags += "i"
    if rng.random() < prof.get("p_m", 0.16) or prof.pop("_force_m", False):
        flags += "m"
    if rng.random() < prof.get("p_s", 0.12) or prof.pop("_force_s", False):
        flags += "s"
    if prof.get("midway"):
        node = sprinkle(node, rng, p=prof["midway"])
    node = word_edges(node, rng)
    if rng.random() < prof.get("chars", 0.08) and "raw" not in prof and "raw_gen" not in prof:
        node = multibyte(node, rng)
    return t, flags, node, ctx


def render_py(node, flags):
    """The pattern without its leading `flags`, as Python reads it."""
    PY_MULTILINE[0] = "m" in flags
    text = whole_chars(render(node, True))
    if "(?" in text and any(x in text for x in map("(?%s)".__mod__, MIDWAY)):
        # `$` is translated where the flags are known.
        PY_MULTILINE[0] = True
        return midway(whole_chars(render(node, True)), "m" in flags, True)
    return text


# ---------------------------------------------------------------------------
# inputs

PAD_LENS = [0, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 300]


def mutate(s, rng):
    if not s:
        return rng.choice(["a", "b", " ", "\n", "ab"])
    s = list(s)
    r = rng.random()
    i = rng.randrange(len(s))
    if r < 0.35:
        del s[i]
    elif r < 0.7:
        s[i] = rng.choice(SAMPLE_ALPHA)
    elif r < 0.9:
        s.insert(i, rng.choice(SAMPLE_ALPHA))
    else:
        s[i] = s[i].swapcase()
    return "".join(s)


def pad_str(rng, n, patalpha):
    mode = rng.random()
    if mode < 0.35:
        ch = rng.choice("~ #")
        return ch * n
    if mode < 0.7:
        return "".join(rng.choice(patalpha) for _ in range(n))
    if mode < 0.85:
        return "".join(rng.choice(patalpha + " \n") for _ in range(n))
    return "".join(rng.choice(SAMPLE_ALPHA) for _ in range(n))


def pat_alpha(patstr):
    al = [c for c in patstr if c.isalnum() or c in " _-.@"]
    if not al:
        al = ["a", "b"]
    return "".join(al)


def gen_inputs(node, flags, patstr, rng, m):
    al = pat_alpha(patstr)
    if SHORT_MODE[0]:
        return gen_inputs_short(node, flags, patstr, rng, m)

    def smp():
        return sample(node, rng, flags, {}, [6])

    outs = ["", "\n", smp(), smp(), smp()]
    outs.append(mutate(smp(), rng))
    outs.append(mutate(mutate(smp(), rng), rng))
    outs.append(smp() + "\n")
    outs.append("\n" + smp())
    outs.append(smp() + smp())
    outs.append(smp() + rng.choice([" ", "\n", "a", ",", "ab"]) + smp())
    while len(outs) < m - 3:
        r = rng.random()
        pre = pad_str(rng, rng.choice(PAD_LENS), al)
        post = pad_str(rng, rng.choice(PAD_LENS), al) if rng.random() < 0.6 else ""
        if r < 0.5:
            outs.append(pre + smp() + post)
        elif r < 0.7:
            outs.append(pre + mutate(smp(), rng) + post)
        elif r < 0.85:
            sep = rng.choice(["", " ", "\n", "x", "~~"])
            outs.append(pre + sep.join(smp() for _ in range(rng.randint(2, 6))) + post)
        else:
            outs.append(pad_str(rng, rng.choice(PAD_LENS), al + "\n"))
    # random strings over the pattern alphabet at SIMD boundary lengths
    for n in rng.sample([1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129], 4):
        outs.append("".join(rng.choice(al) for _ in range(n)))
    # dense repetition of one sample (adjacent / overlapping candidates)
    x = smp() or "a"
    outs.append(x * rng.choice([2, 3, 9, 40]))
    outs.append((x[: max(1, len(x) - 1)]) * rng.choice([3, 17, 33]) + x)
    # long input ~2000
    parts = []
    tot = 0
    while tot < 2000:
        x = smp() if rng.random() < 0.3 else pad_str(rng, rng.choice([1, 5, 17, 40, 130]), al)
        parts.append(x)
        tot += len(x) + 1
    outs.append(rng.choice([" ", "", "\n"]).join(parts))
    if DENSE[0]:
        # matches side by side, some of them broken
        sep = rng.choice(["", "", " ", ",", "\n"])
        for n in (3, 12, 60):
            outs.append(sep.join(smp() if rng.random() < 0.85 else mutate(smp(), rng) for _ in range(n)))
        # one run that ends about where a window of 63 bytes does, or goes
        # past it, in front of the end, of a newline or of the next match
        for k in range(40):
            x = smp()
            if not x:
                continue
            at = len(x) - 1 if k % 2 else rng.randrange(len(x))
            x = x[:at] + x[at] * rng.choice([56, 58, 59, 60, 61, 62, 63, 64, 65, 66, 90, 126, 130]) + x[at:]
            outs.append(rng.choice(["", "", "\n", sep + smp() + sep]) + x + rng.choice(["", "\n", "\n" + x, sep + smp()]))
    # huge input (stack-depth / budget / cache paths)
    if rng.random() < HUGE_P[0]:
        target = rng.choice([9000, 20000, 70000])
        mode = rng.random()
        parts = []
        tot = 0
        if mode < 0.4:
            # one giant near-match: a sample repeated without separators
            x = smp() or "ab"
            parts = [x * (target // max(1, len(x)))]
        elif mode < 0.7:
            while tot < target:
                x = smp() if rng.random() < 0.5 else pad_str(rng, rng.choice([1, 9, 70, 400]), al)
                parts.append(x)
                tot += len(x)
        else:
            parts = ["".join(rng.choice(al) for _ in range(target))]
        tail = rng.choice(["", smp(), "\n", mutate(smp(), rng)])
        outs.append("".join(parts) + tail)
    # raw bytes: NUL, and 0x80 / 0xfe / 0xff as lone bytes (surrogate-escaped
    # here, written as the raw byte): not UTF-8 at all
    outs.append(smp() + "\x00" + smp() + "\x00\x00" + mutate(smp(), rng))
    outs.append("\udcff" * rng.choice([1, 15, 33]) + smp() + "\udc80" + smp() + "\udcfe")
    outs.append("".join(rng.choice(al + "\x00\udc80\udcbf\udcc3\udcff\n ") for _ in range(rng.choice([17, 40, 70, 130]))) + smp())
    # non-ascii
    outs.append("\u00e9" * rng.choice([1, 8, 17]) + smp() + "\u00e9" + smp())
    outs.append(smp() + "\u4e2d\u6587" + mutate(smp(), rng) + "\u00ff")
    return outs


HUGE_P = [0.5]
DENSE = [False]
PIKELOOK = [False]
SHORT_MODE = [False]
SHORT_PADS = [0, 0, 1, 2, 3, 4, 5, 7, 9, 11, 14, 15, 16, 17, 20, 24, 31, 32, 33, 40, 47, 48, 63, 64, 65, 70]


def gen_inputs_short(node, flags, patstr, rng, m):
    """Inputs of a few bytes to ~130: the narrow-vector scans, the
    required-literal probe ahead of the walk, the replace/split fast-fail."""
    al = pat_alpha(patstr)

    def smp():
        return sample(node, rng, flags, {}, [4])

    outs = ["", "\n", smp(), smp(), mutate(smp(), rng), smp() + "\n", "\n" + smp()]
    while len(outs) < m + 14:
        r = rng.random()
        pre = pad_str(rng, rng.choice(SHORT_PADS), al)
        post = pad_str(rng, rng.choice(SHORT_PADS), al) if rng.random() < 0.6 else ""
        if r < 0.4:
            outs.append(pre + smp() + post)
        elif r < 0.65:
            outs.append(pre + mutate(smp(), rng) + post)
        elif r < 0.8:
            outs.append(pre + rng.choice(["", " ", "\n", "x"]).join(smp() for _ in range(rng.randint(2, 4))) + post)
        else:
            # no sample at all: often lacks the required byte / literal
            outs.append(pad_str(rng, rng.choice(SHORT_PADS), al + "\n"))
    return outs


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


FOLD = 150


def fnv(b):
    h = 1469598103934665603
    for c in b:
        h = ((h ^ c) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%d:%d" % (len(b), h % 1000000007)


def fold(items):
    txt = "".join(items)
    if len(items) > FOLD:
        return "#%d:%s" % (len(items), fnv(txt.encode()))
    return txt


def matches(search, n, pos=0):
    """The match list of the iteration verbs from `pos` to `n`, in terms of
    Python's `search(pos)`. After an empty match at p the next search
    starts at p + 1, and an empty match where the last match ended is not
    reported; nothing else that starts there is looked for either."""
    out, behind = [], None
    while pos <= n:
        m = search(pos)
        if not m:
            break
        pos = m.end() if m.end() > m.start() else m.end() + 1
        if m.start() == m.end() == behind:
            continue
        behind = m.end()
        out.append(m)
    return out


def expected_line(rx, ngroups, data, ascii_ok, parts=False):
    """What the driver should print. `parts`: a pattern of byte_parts.py."""
    search = (lambda pos: byte_parts.search(rx, data, min(pos, len(data)))) if parts else lambda pos: rx.search(data, pos)

    def grp(m):
        s = "%d,%d" % (m.start(), m.end())
        for g in range(1, ngroups + 1):
            s += ";%d,%d" % (m.start(g), m.end(g))
        return s

    ck = fnv
    line = "M"
    m = rx.fullmatch(data)
    line += grp(m) if m else "-"
    line += " S"
    m = search(0)
    line += grp(m) if m else "-"
    n = len(data)
    line += " Q"
    for pos in (1, n // 2, n):
        m = search(pos)
        line += "[" + (grp(m) if m else "-") + "]"
    line += " I"
    its = byte_parts.matches(rx, data) if parts else matches(search, n)
    line += fold(["[" + grp(m) + "]" for m in its])
    line += " N" + fold(["[%d,%d]" % (m.start(), m.end()) for m in its])
    if ascii_ok:
        a = []
        for m in its:
            if ngroups >= 1:
                a.append("[" + ck(m.group(1) or b"") + "]")
            else:
                a.append("[" + ck(m.group(0)) + "]")
        line += " A" + fold(a)
        parts = []
        prev = 0
        for m in its:
            parts.append(data[prev : m.start()])
            prev = m.end()
        parts.append(data[prev:])
        line += " R" + ck(b"<#>".join(parts))
        line += " P" + fold(["[" + ck(x) + "]" for x in parts])
        # replace() with a group template: <\g<0>|\1|\g<N>> (N the last
        # group), a group that did not participate expanding to nothing.
        out = []
        prev = 0
        for m in its:
            out.append(data[prev : m.start()])
            if ngroups >= 1:
                out.append(b"<" + m.group(0) + b"|" + (m.group(1) or b"") + b"|" + (m.group(ngroups) or b"") + b">")
            else:
                out.append(b"<" + m.group(0) + b">")
            prev = m.end()
        out.append(data[prev:])
        line += " T" + ck(b"".join(out))
    return line


def mojo_lit(s):
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


DRIVER_HEAD = r'''from emberregex import Regex
from emberregex.result import MatchResult
from std.sys import argv


def _hexval(c: Int) -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    return c - 97 + 10


def _unhex(s: StringSpan) -> String:
    var b = s.as_bytes()
    var out = List[UInt8]()
    var i = 0
    while i + 1 < len(b):
        out.append(UInt8(_hexval(Int(b[i])) * 16 + _hexval(Int(b[i + 1]))))
        i += 2
    # Not `String(unsafe_from_utf8=...)`: under -D ASSERT=all it validates,
    # and the raw-byte inputs are not UTF-8.
    return String(StringSpan(unsafe_from_utf8=Span(out)))


def _ck(s: StringSpan[_]) -> String:
    var h: UInt64 = 1469598103934665603
    for c in s.as_bytes():
        h = (h ^ UInt64(c)) * 1099511628211
    return String(s.byte_length()) + ":" + String(h % 1000000007)


@fieldwise_init
struct Inp(Copyable, Movable):
    var pat: Int
    var idx: Int
    var ascii: Bool
    var s: String


def _fold(items: List[String]) -> String:
    var txt = String("")
    for i in range(len(items)):
        txt += items[i]
    if len(items) > 150:
        return "#" + String(len(items)) + ":" + _ck(txt)
    return txt^


def _grp[n: Int](m: MatchResult[n]) -> String:
    if not m.matched:
        # A failed call must hand back the pristine no-match value.
        for k in range(n):
            if m.slots[k] != -1:
                return "-dirtyslots"
        if m.start != -1 or m.end != -1:
            return "-dirtyspan"
        return "-"
    var s = String(m.start) + "," + String(m.end)
    for g in range(1, n // 2 + 1):
        var sp = m.group_span(g)
        s += ";" + String(sp[0]) + "," + String(sp[1])
    return s^


def run[p: StaticString](pid: Int, inputs: List[Inp], lo: Int):
    if pid < lo:
        return
    var re = Regex[p]()
    for k in range(len(inputs)):
        if inputs[k].pat != pid:
            continue
        ref inp = inputs[k].s
        var n = inp.byte_length()
        var line = String(pid) + " " + String(inputs[k].idx) + " M"
        line += _grp(re.match(inp))
        line += " S" + _grp(re.search(inp))
        line += " Q[" + _grp(re.search(inp, 1)) + "][" + _grp(re.search(inp, n // 2)) + "][" + _grp(re.search(inp, n)) + "]"
        for p in [0, 1, n // 2, n]:
            if re.is_match(inp, p) != re.search(inp, p).matched:
                line += "-is_match-disagrees-at-" + String(p)
        var it = re.finditer(inp)
        var items = List[String]()
        for i in range(len(it)):
            items.append("[" + _grp(it[i]) + "]")
        line += " I" + _fold(items)
        var sp = re.spans(inp)
        var sitems = List[String]()
        for i in range(len(sp)):
            sitems.append("[" + String(sp[i][0]) + "," + String(sp[i][1]) + "]")
        line += " N" + _fold(sitems)
        if inputs[k].ascii:
            var fa = re.findall(inp)
            var aitems = List[String]()
            for i in range(len(fa)):
                aitems.append("[" + _ck(fa[i]) + "]")
            line += " A" + _fold(aitems)
            line += " R" + _ck(re.replace(inp, "<#>"))
            var parts = re.split(inp)
            var pitems = List[String]()
            for i in range(len(parts)):
                pitems.append("[" + _ck(parts[i]) + "]")
            line += " P" + _fold(pitems)
            comptime ng = Regex[p]._group_count
            comptime if ng >= 1:
                line += " T" + _ck(re.replace(inp, String("<\\g<0>|\\1|\\g<") + String(ng) + ">>"))
            else:
                line += " T" + _ck(re.replace(inp, "<\\g<0>>"))
        print(line)
PIKE_PLACEHOLDER

def load(path: String) raises -> List[Inp]:
    var out = List[Inp]()
    var text: String
    with open(path, "r") as f:
        text = f.read()
    for ln in text.split("\n"):
        if ln.byte_length() == 0:
            continue
        var f = ln.split(" ")
        var s = String("")
        if len(f) > 3:
            s = _unhex(f[3])
        out.append(Inp(pat=Int(f[0]), idx=Int(f[1]), ascii=Int(f[2]) == 1, s=s))
    return out^


def main() raises:
    var inputs = load(String(argv()[1]))
    var lo = 0
    if len(argv()) > 2:
        lo = Int(argv()[2])
'''

PIKE_FN = r'''

def runpike[p: StaticString](pid: Int, inputs: List[Inp], lo: Int):
    # A backreference or a kept atomic group: the Pike VM has no arm for it.
    comptime skip = Regex[p]._has_backref
    if pid < lo or skip:
        return
    var re = Regex[p]()
    for k in range(len(inputs)):
        if inputs[k].pat != pid:
            continue
        ref inp = inputs[k].s
        var line = String("K") + String(pid) + " " + String(inputs[k].idx) + " M"
        line += _grp(re._pike_match(inp))
        line += " S" + _grp(re._pike_search(inp))
        var it = re._pike_finditer(inp)
        var items = List[String]()
        for i in range(len(it)):
            items.append("[" + _grp(it[i]) + "]")
        line += " I" + _fold(items)
        if inputs[k].ascii:
            var fa = re._pike_findall(inp)
            var aitems = List[String]()
            for i in range(len(fa)):
                aitems.append("[" + _ck(fa[i]) + "]")
            line += " A" + _fold(aitems)
            line += " R" + _ck(re._pike_replace(inp, "<#>"))
            var parts = re._pike_split(inp)
            var pitems = List[String]()
            for i in range(len(parts)):
                pitems.append("[" + _ck(parts[i]) + "]")
            line += " P" + _fold(pitems)
        print(line)
'''


def generate(seed, npat, outdir, profname, pike, pikelook, huge, m_inputs, allbytes=False):
    """Write batch.mojo / batch.in / expected.txt / patterns.txt to `outdir`."""
    PIKELOOK[0] = pikelook
    if huge is not None:
        HUGE_P[0] = huge
    os.makedirs(outdir, exist_ok=True)
    rng = random.Random(seed)
    prof = dict(PROFILES[profname])
    SHORT_MODE[0] = bool(prof.get("short"))
    DENSE[0] = bool(prof.get("dense"))
    parts = profname == "parts"
    signal.signal(signal.SIGALRM, _alarm)

    seen = set()
    pats = []  # (pid, template, libpat, pypat, flags, ngroups, no_pike)
    in_lines = []
    exp_lines = []
    tries = 0
    while len(pats) < npat and tries < npat * 40:
        tries += 1
        if parts:
            made = byte_parts.Pattern(rng, extra=rng.random() < 0.4)
            t, flags, ctx, body_lib, body_py = "parts", "", Ctx(rng, prof), made.lib, made.py
            ctx.has_look = re.search(r"\(\?<?[=!]", body_lib) is not None
        else:
            t, flags, node, ctx = gen_pattern(rng, prof)
            body_lib = render(node, False)
            body_py = render_py(node, flags)
        if len(body_lib) > prof.get("maxlen", 90) and not prof.get("raw"):
            continue
        libpat = ("(?%s)" % flags if flags else "") + body_lib
        if libpat in seen:
            continue
        pyflags = 0
        if "i" in flags:
            pyflags |= re.I
        if "m" in flags:
            pyflags |= re.M
        if "s" in flags:
            pyflags |= re.S
        try:
            rx = re.compile(body_py.encode(), pyflags)
        except (re.error, RecursionError, OverflowError):
            continue
        if parts or prof.get("raw") or prof.get("raw_gen"):
            ctx.ngroups = rx.groups
            ctx.has_backref = "\\1" in body_lib or "\\2" in body_lib
        if rx.groups != ctx.ngroups:
            # numbering drift: skip
            continue
        seen.add(libpat)
        pid = len(pats)
        if parts:
            inputs = [byte_parts.text(rng) for _ in range(m_inputs)]
            inputs += [byte_parts.text(rng) * rng.choice([20, 300]) for _ in range(3)] + [b""]
            inputs = [x.decode("utf-8", "surrogateescape") for x in inputs]
        else:
            inputs = gen_inputs(node, flags + ("i" if prof.get("midway") else ""), body_lib, rng, m_inputs)
        for j, s in enumerate(inputs):
            if s == "" and "\\B" in body_lib and not parts:
                # python < 3.14 quirk: \B never matches the empty string
                continue
            data = s.encode("utf-8", "surrogateescape")
            ascii_ok = allbytes or parts or all(c < 128 for c in data)
            try:
                signal.setitimer(signal.ITIMER_REAL, 1.0)
                try:
                    line = expected_line(rx, ctx.ngroups, data, ascii_ok, parts)
                finally:
                    # The alarm can still fire here; the outer handler
                    # takes it (a fired one-shot timer is already off).
                    signal.setitimer(signal.ITIMER_REAL, 0)
            except Timeout:
                # Python gave up: keep the input for the lanes-vs-Pike
                # comparison when there is one, else drop it.
                if not pike or len(data) > 3000 or ctx.has_backref or ctx.has_look:
                    continue
                line = "T"
            except RecursionError:
                continue
            in_lines.append("%d %d %d %s" % (pid, j, 1 if ascii_ok else 0, data.hex()))
            exp_lines.append("%d %d %s" % (pid, j, line))
        no_pike = ctx.has_backref or (ctx.has_look and not pikelook)
        pats.append((pid, t, libpat, body_py, flags, ctx.ngroups, no_pike))

    with open(os.path.join(outdir, "batch.in"), "w") as f:
        f.write("\n".join(in_lines) + "\n")
    with open(os.path.join(outdir, "expected.txt"), "w") as f:
        f.write("\n".join(exp_lines) + "\n")
    with open(os.path.join(outdir, "patterns.txt"), "w") as f:
        for p in pats:
            f.write("%d\t%s\t%s\t%s\t%s\n" % (p[0], p[1], p[4], p[2], p[3]))
    src = DRIVER_HEAD.replace("PIKE_PLACEHOLDER", PIKE_FN if pike else "")
    body = []
    for p in pats:
        body.append("    run[%s](%d, inputs, lo)" % (mojo_lit(p[2]), p[0]))
        if pike and not p[6]:
            body.append("    runpike[%s](%d, inputs, lo)" % (mojo_lit(p[2]), p[0]))
    with open(os.path.join(outdir, "batch.mojo"), "w") as f:
        f.write(src + "\n".join(body) + "\n")
    for stale in ("dropped.txt", "got.txt"):
        if os.path.exists(os.path.join(outdir, stale)):
            os.remove(os.path.join(outdir, stale))
    print("patterns", len(pats), "inputs", len(in_lines), "tries", tries)


# ---------------------------------------------------------------------------
# build + run

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CALL_LINE = re.compile(r"^\s+run(?:pike)?\[.*\]\((\d+), inputs, lo\)\s*$")


def build_and_run(outdir, pkg, release, core, timeout):
    """Build `<outdir>/batch.mojo` and run it into `<outdir>/got.txt`.
    Returns False when the batch could not be built or run."""
    outdir = os.path.abspath(outdir)
    src = os.path.join(outdir, "batch.mojo")
    binary = os.path.join(outdir, "batch.bin")
    log = os.path.join(outdir, "build.log")
    pin = ["taskset", "-c", str(core)] if core is not None else []
    cmd = pin + os.environ.get("EMBER_MOJO", "pixi run mojo").split() + ["build"]
    if not release:
        cmd += ["-D", "ASSERT=all"]
    cmd += ["-I", os.path.abspath(pkg) if pkg else REPO, src, "-o", binary]
    t0 = time.time()
    rc = 1
    for _ in range(8):
        with open(log, "w") as f:
            rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        if rc == 0:
            break
        # A pattern Python compiled and the library did not: the error
        # quotes the `run[...]` line of the failing instantiation. Drop
        # that pattern and try again.
        pid = None
        errors = []
        for ln in open(log, errors="replace"):
            m = _CALL_LINE.match(ln.rstrip("\n"))
            if m and pid is None:
                pid = m.group(1)
            if "Assert Error" in ln or "error:" in ln or "ABORT" in ln:
                errors.append(ln.strip()[:300])
        if pid is None:
            break
        pat = [ln for ln in open(os.path.join(outdir, "patterns.txt")) if ln.startswith(pid + "\t")]
        msg = "COMPILE-FAIL dropped: pid %s %s\n  %s" % (pid, pat[0].rstrip("\n") if pat else "", "\n  ".join(errors[:3]))
        print(msg)
        with open(os.path.join(outdir, "dropped.txt"), "a") as f:
            f.write(msg + "\n")
        tail = "](%s, inputs, lo)" % pid
        kept = [ln for ln in open(src) if not ln.rstrip("\n").endswith(tail)]
        open(src, "w").writelines(kept)
        kept = [ln for ln in open(os.path.join(outdir, "expected.txt")) if not ln.startswith(pid + " ")]
        open(os.path.join(outdir, "expected.txt"), "w").writelines(kept)
    print("build rc=%d secs=%d" % (rc, time.time() - t0))
    if rc != 0:
        sys.stdout.write("".join(open(log, errors="replace").readlines()[:40]))
        return False
    with open(os.path.join(outdir, "got.txt"), "w") as out, open(os.path.join(outdir, "run.err"), "w") as err:
        try:
            rc = subprocess.call(pin + [binary, os.path.join(outdir, "batch.in")], stdout=out, stderr=err, timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = -1
            print("run timed out after %d s" % timeout)
    print("run rc=%d" % rc)
    if rc != 0:
        sys.stdout.write("".join(open(os.path.join(outdir, "run.err"), errors="replace").readlines()[-8:]))
    return True


# ---------------------------------------------------------------------------
# compare


def _fields(s):
    out = {}
    for tok in s.split(" "):
        if tok:
            out[tok[0]] = tok[1:]
    return out


def compare(outdir, show=3):
    """Print every (pattern, input, verb) where the library disagrees with
    Python, then where its lanes disagree with its Pike VM. Returns the
    number of patterns with a disagreement. Inputs on which Python itself
    ran out of time are counted, not compared."""
    pats = {}
    for ln in open(os.path.join(outdir, "patterns.txt")):
        f = ln.rstrip("\n").split("\t")
        pats[int(f[0])] = f
    inp = {}
    for ln in open(os.path.join(outdir, "batch.in")):
        f = ln.rstrip("\n").split(" ")
        if len(f) >= 3:
            inp[(int(f[0]), int(f[1]))] = bytes.fromhex(f[3]) if len(f) > 3 else b""
    exp = {}
    for ln in open(os.path.join(outdir, "expected.txt")):
        f = ln.rstrip("\n").split(" ", 2)
        if len(f) >= 3:
            exp[(int(f[0]), int(f[1]))] = f[2]
    got = {}
    pike = {}
    for ln in open(os.path.join(outdir, "got.txt"), errors="replace"):
        f = ln.rstrip("\n").split(" ", 2)
        if len(f) < 3:
            continue
        try:
            if f[0].startswith("K"):
                pike[(int(f[0][1:]), int(f[1]))] = f[2]
            else:
                got[(int(f[0]), int(f[1]))] = f[2]
        except ValueError:
            print("junk line:", ln[:200])
    bad = {}
    missing = 0
    timeouts = 0
    for k in sorted(exp):
        if k not in got:
            missing += 1
            bad.setdefault(k[0], []).append((k[1], "MISSING", "", ""))
            continue
        if exp[k] == "T":
            timeouts += 1
            continue
        if got[k] == exp[k]:
            continue
        e = _fields(exp[k])
        g = _fields(got[k])
        for v in e:
            if e[v] != g.get(v):
                bad.setdefault(k[0], []).append((k[1], v, e[v], g.get(v)))
    pk_bad = {}
    for k in sorted(pike):
        if k in got and got[k] != pike[k]:
            e = _fields(pike[k])
            g = _fields(got[k])
            for v in e:
                if e[v] != g.get(v):
                    pk_bad.setdefault(k[0], []).append((k[1], v, e[v], g.get(v)))
    print("compared", len(exp) - timeouts, "python-timeouts", timeouts, "missing", missing, "bad patterns", len(bad), "pike-disagree patterns", len(pk_bad))

    def data_of(pid, j):
        d = inp.get((pid, j), b"")
        return d if len(d) < 120 else d[:120] + b"...(%d)" % len(d)

    for pid in sorted(bad):
        p = pats[pid]
        print("=== pid %d [%s] pattern: %r  (py %r flags %r)" % (pid, p[1], p[3], p[4], p[2]))
        # shortest inputs first: the smallest reproducer
        items = sorted(bad[pid], key=lambda x: len(inp.get((pid, x[0]), b"")))
        for j, v, e, g in items[:show]:
            print("  in#%d %r verb %s\n     exp %s\n     got %s" % (j, data_of(pid, j), v, e[:300], (g or "")[:300]))
            if (pid, j) in pike:
                print("     pike %s" % (_fields(pike[(pid, j)]).get(v) or "")[:300])
    for pid in sorted(pk_bad):
        if pid in bad:
            continue
        print("=== PIKE-ONLY pid %d [%s] pattern: %r" % (pid, pats[pid][1], pats[pid][3]))
        items = sorted(pk_bad[pid], key=lambda x: len(inp.get((pid, x[0]), b"")))
        for j, v, e, g in items[:show]:
            print("  in#%d %r verb %s\n     pike %s\n     got  %s" % (j, data_of(pid, j), v, e[:300], (g or "")[:300]))
    return len(bad) + len([p for p in pk_bad if p not in bad])


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen_args(p):
        p.add_argument("seed", type=int)
        p.add_argument("npatterns", type=int)
        p.add_argument("outdir")
        p.add_argument("--profile", default="default", choices=sorted(PROFILES))
        p.add_argument("--pike", action="store_true", help="also compare the lanes with Regex._pike_* (no backreferences)")
        p.add_argument("--pikelook", action="store_true", help="--pike, lookaround patterns included")
        p.add_argument("--huge", type=float, default=None, help="probability of a 9-70 KB input per pattern (default 0.5)")
        p.add_argument("--inputs", type=int, default=34, help="base number of inputs per pattern")
        p.add_argument("--allbytes", action="store_true", help="run findall / replace / split on the non-ASCII inputs too")

    def run_args(p):
        p.add_argument("--pkg", default=None, help="directory holding emberregex.mojoc (default: build against the source tree)")
        p.add_argument("--release", action="store_true", help="build without -D ASSERT=all")
        p.add_argument("--core", type=int, default=None, help="pin the build and the run to one CPU (taskset)")
        p.add_argument("--timeout", type=int, default=900, help="seconds the batch may run")

    gen_args(sub.add_parser("gen", help="write a batch"))
    p = sub.add_parser("run", help="build and run a batch")
    p.add_argument("outdir")
    run_args(p)
    def cmp_args(p):
        p.add_argument("--show", type=int, default=3, help="disagreeing inputs printed per pattern")

    p = sub.add_parser("cmp", help="compare a batch's output with the oracle")
    p.add_argument("outdir")
    cmp_args(p)
    p = sub.add_parser("fuzz", help="gen + run + cmp")
    gen_args(p)
    run_args(p)
    cmp_args(p)
    sub.add_parser("profiles", help="list the profiles and their template weights")
    a = ap.parse_args()

    if a.cmd == "profiles":
        for name in sorted(PROFILES):
            print("%-10s %s" % (name, " ".join("%s=%s" % kv for kv in sorted(PROFILES[name]["tw"].items()))))
        return 0
    if a.cmd in ("gen", "fuzz"):
        generate(a.seed, a.npatterns, a.outdir, a.profile, a.pike or a.pikelook, a.pikelook, a.huge, a.inputs, a.allbytes)
    if a.cmd in ("run", "fuzz"):
        if not build_and_run(a.outdir, a.pkg, a.release, a.core, a.timeout):
            return 2
    if a.cmd in ("cmp", "fuzz"):
        return 1 if compare(a.outdir, a.show) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
