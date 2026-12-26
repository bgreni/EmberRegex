r"""Differential fuzz oracle for `RegexSet`: random pattern sets against
every (start, end) pair found by brute force.

One batch = N sets x 17 inputs. The generated Mojo probe prints what
`scan`, `scan_som`, `scan_spans`, `matched_ids` and `is_match` return for
the whole input and for one random window (`pos`, `endpos`), and each is
compared with the answer derived from all pairs (tools/set_oracle.py has
the argument why nothing less will do).

    python3 tools/set_fuzz.py SEED [NSETS] [--pkg DIR] [--release] [--core N]
                              [--kinds crlf,look] [--try]

`--pkg` is a directory holding `emberregex.mojoc` (default: the source
tree). 24 sets take 3-4 minutes, nearly all of it compilation. The exit
status is 1 when anything differs, fails to build, or goes missing.

`--try` runs the verbs with a step limit as well, on the whole input and on
the window, for every limit 1, 3, 9, ... up to 3^20: each has to raise or
to give the plain verb's answer, to raise at no limit past one that
sufficed, and not to raise at the last.

What a set is made of:

- members by KIND: `ref` (backreferences, by number and by name, some
  under `(?i:)`), `look` (lookahead, lookbehind), `anch` (`^`, `$`, scoped
  and global `(?m)`, word edges), `crlf` (the same and `.` in CRLF mode, `(?R)`),
  `ucpb` (`\b`, `\B` and the word edges under `(*UCP)`), `name` (named groups), `edit`
  (edit or Hamming distance 1-2), `v1` (`(?V1)` set operations), `utf`
  (`(?u)`), `char` (characters of several bytes, with quantifiers, in
  byte mode), `ucp` (classes under `(*UTF8)(*UCP)`), `parts` (`(?u)` with parts
  in byte mode, over text with truncated and stray sequences; not drawn in a
  set whose other members are matched on text), `plain`;
- flag groups between the parts of all of these (`a(?i)b|c`);
- fillers that steer it to a LANE: the lanes are a comptime function of
  the patterns, so the summary prints which ones the batch reached and
  which kinds rode on each. Read it: a batch that never leaves one lane
  says little;
- now and then a `min_length`, a `min_offset`, SINGLEMATCH or QUIET.

The reference is CPython's `re` (bytes, or str for the UTF-8 kinds), the
`regex` module for `v1` (left out when it is not installed), and for
`edit` a simulation of the layered-edit definition over a pattern this
script generates as a tree. Under `(*UCP)` CPython gets Rust's word and
space sets written out, under `(?iu)` a pattern and a text already folded
(tools/rust_sets.py). `$` outside (?m) is rewritten to end of input, the
library's reading, and CRLF mode, which CPython lacks, into assertions.
Not covered: a reference inside its own group (CPython rejects
it), invalid UTF-8 outside of `parts`, combinations, SetStream.
"""

import argparse
import collections
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rust_sets

try:
    import regex
except ImportError:
    regex = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byte_parts
from regex_oracle import WORD_EDGE, edge_py, midway, whole_chars

warnings.simplefilter("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = ["parts", "ref", "ref", "look", "look", "anch", "crlf", "ucpb", "name", "edit", "utf", "char", "plain"]
LANES = ["rose", "rose+parts", "rose+bit", "rose+pike", "parts", "bit", "pike",
         "literal", "ac", "free", "free", "free"]
NO_EXT = [-1] * 5
TEXT_KINDS = ("utf", "ucp", "ucpb")  # their reference reads str


# --- Members -----------------------------------------------------------------


# `^` and `$` under (?mR), as assertions CPython has. Rust's regex crate
# (1.13) gives the same answers, checked over every string of up to five of
# "a", "\r" and "\n".
CRLF_START = r"(?:(?<=\n)|(?<=\r)(?!\n)|\A)"
CRLF_END = r"(?:\Z|(?=\r)|(?<!\r)(?=\n))"


def spelled(p):
    """`p` as CPython has to read it: every `$` outside (?m) is the end of
    input, the word edges are lookarounds, `(?R)` is spelled out in `^`, `$` and `.`, and a flag group holds
    for the rest of its group."""
    out, i, scopes = [], 0, [set()]
    while i < len(p):
        step = 1
        text = p[i]
        put = None
        if text == "\\":
            step = 2
            edge = WORD_EDGE.match(p, i)
            if edge:
                step, put = edge.end() - i, edge_py(edge[0])
            elif p[i:i + 2] == r"\B":  # CPython before 3.14: not in ""
                put = r"(?:\B|(?<![\s\S])(?![\s\S]))"
        elif text == "[":
            step = p.index("]", i + 2) + 1 - i
        elif text == "(":
            m = re.match(r"\(\?([a-zA-Z]*)(?:-([a-zA-Z]+))?([:)])", p[i:])
            if m:
                step = m.end()
                now = (scopes[-1] | set(m[1])) - set(m[2] or "")
                if m[3] == ")":
                    scopes[-1] = now
                else:
                    scopes.append(now)
                on, off = m[1].replace("R", ""), (m[2] or "").replace("R", "")
                on += "-" + off if off else ""
                put = "(?%s%s" % (on, m[3]) if on or m[3] == ":" else ""
            else:
                scopes.append(scopes[-1])
        elif text == ")":
            scopes.pop()
        elif text == "$":
            if "m" not in scopes[-1]:
                put = r"(?![\s\S])"
            elif "R" in scopes[-1]:
                put = CRLF_END
        elif text == "^" and {"m", "R"} <= scopes[-1]:
            put = CRLF_START
        elif text == "." and "R" in scopes[-1] and "s" not in scopes[-1]:
            put = r"[^\r\n]"
        out.append(p[i:i + step] if put is None else put)
        i += step
    return midway(whole_chars("".join(out)))


class Grammar:
    """One random pattern of a kind over a, b, c and newline."""

    def __init__(self, rng, kind):
        self.rng, self.kind = rng, kind
        self.count, self.open, self.names = 0, [], {}

    def reference(self):
        closed = [g for g in range(1, self.count + 1) if g not in self.open]
        if not closed:
            return self.rng.choice("abc")
        g = self.rng.choice(closed)
        ref = "\\%d" % g
        if g in self.names and self.rng.random() < 0.5:
            ref = "(?P=%s)" % self.names[g]
        return ref if self.rng.random() < 0.8 else "(?i:%s)" % ref

    def group(self, depth):
        self.count += 1
        g, name = self.count, ""
        self.open.append(g)
        if self.kind in ("ref", "name") and self.rng.random() < 0.35:
            self.names[g] = "n%d" % g
            name = "?P<n%d>" % g
        body = self.alternation(depth + 1)
        self.open.remove(g)
        return "(%s%s)" % (name, body)

    def atom(self, depth):
        pick, r = self.rng.choice, self.rng.random()
        if self.kind == "ref" and r < 0.22:
            return self.reference()
        if self.kind == "look" and r < 0.16:
            return pick(["(?=", "(?!"]) + self.alternation(depth + 1) + ")"
        if self.kind == "look" and r < 0.26:
            body = pick(["a", "b", "ab", "[ab]", "\\n", "c|b", "^", "(?:ca|bb)"])
            return pick(["(?<=", "(?<!"]) + body + ")"
        if self.kind == "char" and r < 0.35:
            return pick(["é", "é", "è", "日"])
        if r < 0.5:
            return pick("aaabbbcc")
        if r < 0.62:
            return pick(["[ab]", "[bc]", "[^a]", ".", "\\w", "[^\\n]", "\\n",
                         "[a\\n]", "\\s"])
        if self.kind == "anch" and r < 0.74:
            return pick(["^", "$", "(?m:^)", "(?m:$)", "\\A", "\\<",
                         "\\>", "\\b{start-half}", "\\b{end-half}"])
        if self.kind == "crlf" and r < 0.78:
            return pick(["^", "$", "^", "$", "(?-R:^)", "(?-m:$)", "\\r",
                         "\\r\\n", "\\A", "."])
        if self.kind == "ucpb" and r < 0.7:
            return pick(["\\b", "\\B", "\\<", "\\>", "\\b{start-half}",
                         "\\b{end-half}", "(?a:\\b)", "(?a:\\<)", "é", "é", "[aé]", "a"])
        if depth > 2 or r >= 0.9:
            return pick("abc")
        if r < 0.82:
            return self.group(depth)
        return pick(["(?:", "(?i:", "(?s:"]) + self.alternation(depth + 1) + ")"

    def item(self, depth):
        if self.rng.random() < 0.05:
            return self.rng.choice(["(?i)", "(?i)", "(?-i)", "(?s)", "(?i-s)"])
        a = self.atom(depth)
        zero_width = a in ("^", "$", "\\A", "\\b", "\\B") or WORD_EDGE.match(a) or a.startswith(
            ("(?m:", "(?a:", "(?-", "(?=", "(?!", "(?<"))
        if zero_width or self.rng.random() < 0.68:
            return a
        return a + self.rng.choice(
            ["*", "+", "?", "{2}", "{1,2}", "{0,2}", "*?", "+?", "??"])

    def concat(self, depth):
        n = self.rng.choice([1, 2, 2, 3] if depth == 0 else [1, 1, 2])
        return "".join(self.item(depth) for _ in range(n))

    def alternation(self, depth):
        n = self.rng.choice([1, 1, 1, 2] if depth == 0 else [1, 1, 2])
        return "|".join(self.concat(depth) for _ in range(n))


MARKS = {"ref": r"\\\d|\?P=", "look": r"\(\?<?[=!]", "anch": r"[\^$]|\\[A<>b]",
         "crlf": r"[\^$]", "ucpb": r"\\[bB<>]", "char": r"[^\x00-\x7f][*+?{]"}


def grammar_pattern(rng, kind):
    while True:
        p = Grammar(rng, kind).alternation(0)
        if kind in MARKS and not re.search(MARKS[kind], p):
            continue
        if kind == "anch" and rng.random() < 0.5:
            p = rng.choice(["^", "(?m)", "(?m)^"]) + (
                "(?:%s)" % p if "|" in p else p)
        elif kind == "crlf":
            p = rng.choice(["(?mR)", "(?mR)", "(?mR)^", "(?R)"]) + (
                "(?:%s)" % p if "|" in p else p)
        elif rng.random() < 0.1:
            p = "(?i)" + p
        try:
            re.compile(spelled(p) if kind == "ucpb" else spelled(p).encode())
        except re.error:
            continue
        return p


def approximate(rng):
    """A tree of classes, its pattern, and its NFA as (class or None,
    successors) states; state 0 is the match."""

    def leaf(depth):
        r = rng.random()
        if r < 0.6 or depth > 1:
            return rng.choice(["a", "b", "c"])
        if r < 0.75:
            return "[%s]" % rng.choice(["ab", "bc", "ac"])
        return ("|", seq(depth + 1), seq(depth + 1))

    def seq(depth):
        n = rng.choice([2, 3, 3, 4] if depth == 0 else [1, 2])
        items = [leaf(depth) for _ in range(n)]
        return [x if rng.random() < 0.7 else (rng.choice("*+?"), x)
                for x in items]

    def show(t):
        if isinstance(t, str):
            return t
        if isinstance(t, list):
            return "".join(show(x) for x in t)
        if t[0] == "|":
            return "(?:%s|%s)" % (show(t[1]), show(t[2]))
        return show(t[1]) + t[0]

    states = [(None, [])]

    def build(t, nxt):
        if isinstance(t, list):
            for x in reversed(t):
                nxt = build(x, nxt)
            return nxt
        if isinstance(t, str):
            states.append((t.strip("[]").encode(), [nxt]))
        elif t[0] == "|":
            states.append((None, [build(t[1], nxt), build(t[2], nxt)]))
        elif t[0] == "?":
            states.append((None, [build(t[1], nxt), nxt]))
        else:
            states.append((None, [nxt]))
            loop = len(states) - 1
            body = build(t[1], loop)
            states[loop][1].append(body)
            return body if t[0] == "+" else loop
        return len(states) - 1

    tree = seq(0)
    start = build(tree, 0)
    return show(tree), states, start


def approximate_pairs(states, start, k, hamming, data):
    """(start, end) of every string within `k` edits: threads are
    (state, edits spent)."""

    def close(threads):
        seen, todo = set(threads), list(threads)
        while todo:
            s, spent = todo.pop()
            eats, outs = states[s]
            if eats is None:
                more = [(t, spent) for t in outs]
            elif not hamming and spent < k:
                more = [(t, spent + 1) for t in outs]  # deletion
            else:
                continue
            for t in more:
                if t not in seen:
                    seen.add(t)
                    todo.append(t)
        return seen

    pairs = []
    for begin in range(len(data) + 1):
        threads = close({(start, 0)})
        for end in range(begin, len(data) + 1):
            if any(s == 0 for s, _ in threads):
                pairs.append((begin, end))
            if end == len(data):
                break
            step = set()
            for s, spent in threads:
                eats, outs = states[s]
                if eats is not None and data[end] in eats:
                    step.update((t, spent) for t in outs)
                if spent < k and eats is not None:
                    step.update((t, spent + 1) for t in outs)  # substitution
                if spent < k and not hamming and (eats is not None or s == 0):
                    step.add((s, spent + 1))  # insertion
            threads = close(step)
    return pairs


def raw(s):
    """The bytes of an input; one that is not UTF-8 holds escapes."""
    return s.encode("utf-8", "surrogateescape")


class Member:
    def __init__(self, kind, pattern, pairs, ext=None):
        self.kind, self.pattern, self.pairs = kind, pattern, pairs
        self.ext = list(ext or NO_EXT)


class TooSlow(Exception):
    """The reference backtracks: some members take it for ever on the long
    inputs."""


def _give_up(signum, frame):
    raise TooSlow


REFERENCE_SECONDS = 20  # per input
_compiled = {}


def matcher(module, pattern, text, folding=False):
    """All pairs of `pattern` by one anchored attempt per (start, end)."""
    lead = re.match(r"\(\?(?:V1|[ims])\)", pattern)
    lead = lead.group(0) if lead else ""
    body = pattern[len(lead):]

    def pairs(s):
        data, offsets = raw(s), None
        if text:
            data, offsets = s, [len(s[:i].encode()) for i in range(len(s) + 1)]
            data = rust_sets.fold(s) if folding else s
        out = []
        for end in range(len(data) + 1):
            left = len(data) - end
            key = (module, pattern, text, left)
            if key not in _compiled:
                p = r"%s(?:%s)(?=[\s\S]{%d}\Z)" % (lead, body, left)
                _compiled[key] = module.compile(p if text else p.encode())
            for begin in range(end + 1):
                if _compiled[key].match(data, begin):
                    out.append((begin, end) if offsets is None
                               else (offsets[begin], offsets[end]))
        return out

    return pairs


def parts_member(rng):
    made = byte_parts.Pattern(rng, extra=rng.random() < 0.4)
    pairs = matcher(re, made.py, False)
    # An empty match inside a character is none.
    return Member("parts", made.lib, lambda s: [
        (a, b) for a, b in pairs(s) if a < b or not byte_parts.inside(raw(s), a)])


def plain(pattern, kind="filler"):
    return Member(kind, pattern, matcher(re, spelled(pattern), False))


def member(rng, kind):
    pick = rng.choice
    if kind == "parts":
        return parts_member(rng)
    if kind == "edit":
        pattern, states, start = approximate(rng)
        k, hamming = pick([1, 1, 1, 2]), rng.random() < 0.4
        ext = [-1, -1, -1, -1, k] if hamming else [-1, -1, -1, k, -1]
        return Member(kind, pattern, lambda s: approximate_pairs(
            states, start, k, hamming, raw(s)), ext)
    if kind == "v1":
        p = "(?V1)" + pick(["[[a-c]--[b]]+", "[\\w--a]b", "([[ab]&&[bc]])\\1",
                            "[[a-c]~~[bd]]c", "a[^[ab]--[b]]"]) + pick(
                                ["", "a", "c?", "(?=b)"])
        return Member(kind, p, matcher(regex, p, False))
    if kind == "ucp":
        p = pick(["\\w+é", "(\\w)\\1", "\\w\\d", "[^\\W\\d]a", "(?i:é)\\s", "\\W\\w"])
        return Member(kind, "(*UTF8)(*UCP)" + p, matcher(re, rust_sets.ucp(p), True))
    if kind == "ucpb":
        p = grammar_pattern(rng, kind)
        return Member(kind, "(*UTF8)(*UCP)" + p, matcher(re, rust_sets.ucp(spelled(p)), True))
    if kind == "utf":
        p = pick([".é", "(.)\\1", "[à-ÿ]+", "[^a]b", "(é|a)b\\1", "é(?=a)", "a.?b", "(.)b\\1", "[r-t]b", "s?a"])
        if rng.random() < 0.5:
            return Member(kind, "(?u)" + p, matcher(re, p, True))
        # Simple case folding: no flag for Python, and folded text.
        return Member(kind, "(?iu)" + p, matcher(re, rust_sets.folded(p), True, True))
    return plain(grammar_pattern(rng, kind), kind)


# --- Sets --------------------------------------------------------------------


def literal(rng, n=None):
    return "".join(rng.choice("abc") for _ in range(n or rng.choice([2, 3, 4])))


def literal_member(rng):
    """Every one of these is a plain literal once widened."""
    return rng.choice([
        lambda: plain(literal(rng)),
        lambda: plain("(%s)\\1" % literal(rng, 2), "ref"),
        lambda: plain("(?i:(%s))\\1" % literal(rng, 1), "ref"),
        lambda: plain(literal(rng) + rng.choice(["(?=a)", "(?!b)"]), "look"),
        lambda: plain("(?<=a)" + literal(rng, 2), "look"),
    ])()


FILLERS = {
    # `a[^b]{10}` has no literal and too many states for an automaton, and
    # with a `\b` the bit-parallel NFA does not take it either.
    "rose+parts": ["foo[ab]", "bar[0-9]", "quux", "baz.*a", "a[^b]{7}c", "c[^a]{7}b"],
    "rose+bit": ["foo[ab]", "bar[0-9]", "baz[a-c]?", "quux", "fo+b", "a[^b]{10}"],
    "rose+pike": ["foo[ab]", "bar[0-9]", "baz[a-c]?", "quux", "fo+b", "a[^b]{10}\\b"],
    "parts": ["a[^b]{7}c", "c[^a]{7}b", "[ab]+$"],
    "bit": ["a[^b]{10}"],
    "pike": ["a[^b]{10}\\b"],
}


class Case:
    def __init__(self, rng, lane):
        kinds = KINDS + (["v1"] if regex and "plain" in KINDS else [])
        members = [member(rng, rng.choice(kinds))
                   for _ in range(rng.choice([1, 2, 2, 3]))]
        if rng.random() < 0.06:
            members.append(member(rng, "ucp"))
        if lane == "literal":
            members = [literal_member(rng) for _ in range(rng.choice([2, 3, 5]))]
        elif lane == "ac":  # no bytes tell more than 16 of them apart
            words = set()
            while len(words) < 40:
                words.add("a" * (len(words) + 1))
            members = [plain(w) for w in sorted(words)]
            members += [literal_member(rng) for _ in range(3)]
        elif lane == "rose":
            members = [plain("(?i:foo)[0-9]"), plain("(fo)\\1[ab]", "ref"),
                       plain("foo[abc]c"), plain("ba[rz]a")]
            members = members[rng.choice([0, 1]):]
        for p in FILLERS.get(lane, []):
            members.append(plain(p))
        if "parts" in {m.kind for m in members}:
            members = [parts_member(rng) if m.kind in TEXT_KINDS else m for m in members]
        rng.shuffle(members)
        self.members, self.flags = members, []
        if lane != "ac":
            for m in members:
                if rng.random() < 0.1:
                    m.ext[2] = rng.choice([1, 2, 3])  # min_length
                if rng.random() < 0.05:
                    m.ext[0] = rng.choice([1, 3])  # min_offset
        if rng.random() < 0.08:
            self.flags = [0] * len(members)
            self.flags[rng.randrange(len(members))] = rng.choice([1, 2])
        self.inputs = [""] + [self.text(rng, lane, i > 13) for i in range(16)]
        self.windows = []
        for s in self.inputs:
            n = len(raw(s))
            self.windows.append((rng.randint(0, n),
                                 rng.choice([n, n, rng.randint(0, n), 10**9])))

    def text(self, rng, lane, long=False):
        letters = list("aabbc\n")
        if {m.kind for m in self.members} & {"utf", "ucp", "ucpb"}:
            letters += ["é", "é"]
        if "char" in {m.kind for m in self.members}:
            letters += ["é", "é", "é", "è", "日"]
        if "utf" in {m.kind for m in self.members}:
            letters += ["É", "s", "ſ", "S"]
        if {m.kind for m in self.members} & {"ucp", "ucpb"}:
            # A mark is a word character, a superscript is not; U+001F is
            # no space.
            letters += rng.sample(["\u0301", "\u00b2", "\u203f", "\x1f", "\u0967"], 2)
        if "pike" in lane or rng.random() < 0.2:
            letters.append(" ")
        if "crlf" in {m.kind for m in self.members}:
            letters += ["\r", "\r", "\r\n"]
        if "parts" in {m.kind for m in self.members}:
            letters += [x.decode("utf-8", "surrogateescape") for x in byte_parts.PIECES]
        if rng.random() < 0.3:
            letters += ["A", "B"]
        words = []
        if lane.startswith("rose"):
            words = ["foo", "fooa", "bar1", "baz", "FOO1", "fofoa", "quux", "a" + "c" * 9]
        elif lane in ("bit", "pike", "parts"):
            words = ["ac" * 6, "aacccaca" * 2, "c" * 12]
        size, s = rng.choice([1, 2, 3, 4, 5, 6, 8, 9, 12, 17]), ""
        if long:  # what the lanes take that short inputs do not start
            size = rng.randint(150, 330)
        while len(s) < size:
            s += rng.choice(words if words and rng.random() < 0.35 else letters)
        return s

    def answers(self, s, lo):
        """What each verb must return, from the pairs that start >= lo."""
        found, spans = [], []
        for id, m in enumerate(self.members):
            low, _, width = m.ext[:3]
            pairs = [(a, b) for a, b in m.pairs(s)
                     if a >= lo and b >= low and b - a >= width]
            flag = self.flags[id] if self.flags else 0
            if flag == 1 and pairs:  # SINGLEMATCH: the first end
                first = min(b for _, b in pairs)
                pairs = [(a, b) for a, b in pairs if b == first]
            if flag == 2:  # QUIET
                pairs = []
            for end in {b for _, b in pairs}:
                found.append((end, id, min(a for a, b in pairs if b == end)))
            floor, behind = 0, None
            for a, b in sorted(pairs, key=lambda t: (t[0], -t[1])):
                # An empty match right behind a span is not one, as in Rust.
                if a >= floor and not a == b == behind:
                    spans.append((a, id, b))
                    floor, behind = b if b > a else a + 1, b
        found.sort()
        ids = sorted({id for _, id, _ in found})
        return {
            "scan": "".join("%d,%d;" % (i, e) for e, i, _ in found),
            "som": "".join("%d,%d,%d;" % (i, a, e) for e, i, a in found),
            "spans": "".join("%d,%d,%d;" % (i, a, b) for a, i, b in sorted(spans)),
            "ids": "".join("%d;" % i for i in ids),
            "is": str(bool(ids)),
        }


# --- The probe ---------------------------------------------------------------

PRELUDE = '''
from emberregex import MatchLimitExceeded, RegexSet, SetMatch, SetSpan

def show(r: List[SetMatch]) -> String:
    var s = String()
    for m in r:
        s += String(m.id, ",", m.end, ";")
    return s

def show(r: List[SetSpan]) -> String:
    var s = String()
    for m in r:
        s += String(m.id, ",", m.start, ",", m.end, ";")
    return s

def show(r: List[Int]) -> String:
    var s = String()
    for id in r:
        s += String(id, ";")
    return s

def unhex(s: StaticString) -> String:
    var b = s.as_bytes()
    var out = List[UInt8]()
    for i in range(len(b) // 2):
        var v = 0
        for k in range(2):
            var c = Int(b[2 * i + k])
            v = v * 16 + (c - 48 if c < 58 else c - 87)
        out.append(UInt8(v))
    # `String(unsafe_from_utf8=...)` would check, and not every input is.
    return String(StringSpan(unsafe_from_utf8=Span(out)))

def tried[F: def(Int) raises MatchLimitExceeded -> String](
    f: F, want: String, mut raised: Int
) -> String:
    var limit = 1
    var answered = False
    for k in range(21):
        try:
            var got = f(limit)
            if got != want:
                return String("at ", limit, " ", got, " for ", want)
            answered = True
        except e:
            if answered or k == 20:
                return String("raised at ", limit)
            raised += 1
        limit *= 3
    return "ok"

def run[ps: List[String], fl: List[Int], ex: List[Int]](
    n: Int, inputs: List[String], w: List[Int]
) raises:
    comptime D = RegexSet[ps, True, fl, ex]
    var db = D()
    var lane = String("lane:")
    comptime for k in range(9):
        comptime on = [D._use_index, D._use_ac, D._use_rose, D._use_whole,
            D._parts.count == 1, D._parts.count > 1,
            D._use_res_bitnfa, D._use_res_pike, D._use_bitnfa or
            D._use_pike][k]
        comptime name = ["index", "ac", "rose", "+dfa", "+part", "+parts",
            "+bit", "+pike", "bit" if D._use_bitnfa else "pike"][k]
        comptime if on:
            lane += name
    comptime reverse = D._use_rdfa
    print(n, "L", lane + ("" if reverse else ",no-reverse"))
    for i in range(len(inputs)):
        var s = inputs[i]
        print(n, i, "scan", show(db.scan(s)))
        print(n, i, "som", show(db.scan_som(s)))
        print(n, i, "spans", show(db.scan_spans(s)))
        print(n, i, "ids", show(db.matched_ids(s)))
        print(n, i, "is", db.is_match(s))
        var p = w[2 * i]
        var e = w[2 * i + 1]
        print(n, i, "w-scan", show(db.scan(s, p, e)))
        print(n, i, "w-som", show(db.scan_som(s, p, e)))
        print(n, i, "w-spans", show(db.scan_spans(s, p, e)))
        print(n, i, "w-ids", show(db.matched_ids(s, p, e)))
        print(n, i, "w-is", db.is_match(s, p, e))
        comptime if TRY:
            var raised = 0
            var bad = String()
            for w in range(2):
                var lo = p if w else 0
                var hi = e if w else Int.max
                for verb in range(5):
                    def call(limit: Int) raises MatchLimitExceeded {imm} -> String:
                        if verb == 0:
                            return show(db.try_scan(s, lo, hi, max_steps=limit))
                        if verb == 1:
                            return show(db.try_scan_som(s, lo, hi, max_steps=limit))
                        if verb == 2:
                            return show(db.try_scan_spans(s, lo, hi, max_steps=limit))
                        if verb == 3:
                            return show(db.try_matched_ids(s, lo, hi, max_steps=limit))
                        return String(db.try_is_match(s, lo, hi, max_steps=limit))
                    var want = [
                        show(db.scan(s, lo, hi)),
                        show(db.scan_som(s, lo, hi)),
                        show(db.scan_spans(s, lo, hi)),
                        show(db.matched_ids(s, lo, hi)),
                        String(db.is_match(s, lo, hi)),
                    ][verb]
                    var r = tried(call, want, raised)
                    if r != "ok":
                        bad += String(verb, " ", w, " ", r, "; ")
            print(n, i, "try", "ok" if not bad else bad)
            print(n, i, "raised", raised)

def main() raises:
'''


def mojo_str(s):
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    s = s.replace("\r", "\\r")
    return '"' + s + '"'


def mojo_ints(xs):
    return "[%s]" % ", ".join(map(str, xs)) if xs else "List[Int]()"


def program(cases, tries):
    out = ["comptime TRY = %s\n" % tries, PRELUDE]
    for n, c in enumerate(cases):
        ext = [x for m in c.members for x in m.ext]
        if all(x < 0 for x in ext):
            ext = []
        out.append("    comptime P%d: List[String] = [%s]\n" % (
            n, ", ".join(mojo_str(m.pattern) for m in c.members)))
        out.append("    comptime F%d: List[Int] = %s\n" % (n, mojo_ints(c.flags)))
        out.append("    comptime E%d: List[Int] = %s\n" % (n, mojo_ints(ext)))
        out.append("    run[P%d, F%d, E%d](%d, [%s], %s)\n" % (
            n, n, n, n, ", ".join('unhex("%s")' % raw(x).hex() for x in c.inputs),
            mojo_ints([x for w in c.windows for x in w])))
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("seed", type=int)
    ap.add_argument("nsets", type=int, nargs="?", default=24)
    ap.add_argument("--pkg", default=ROOT)
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--core")
    ap.add_argument("--kinds", help="draw the members from these kinds only")
    ap.add_argument("--try", dest="tries", action="store_true",
                    help="the verbs with a step limit too")
    args = ap.parse_args()
    if args.kinds:
        KINDS[:] = args.kinds.split(",")
    rng = random.Random(args.seed)
    cases = [Case(rng, LANES[n % len(LANES)]) for n in range(args.nsets)]

    mojo = os.environ.get("EMBER_MOJO", "pixi run mojo").split()
    pin = ["taskset", "-c", args.core] if args.core else []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.mojo")
        with open(path, "w") as f:
            f.write(program(cases, args.tries))
        ran = subprocess.run(
            pin + mojo + ([] if args.release else ["-D", "ASSERT=all"])
            + ["-I", os.path.abspath(args.pkg), path],
            cwd=ROOT, capture_output=True, text=True)
    lanes, got = {}, {}
    for line in ran.stdout.splitlines():
        f = line.split(" ", 3)
        if f[1:2] == ["L"]:
            lanes[int(f[0])] = f[2].removeprefix("lane:")
        elif len(f) >= 3:
            got[int(f[0]), int(f[1]), f[2]] = f[3] if len(f) > 3 else ""

    checks = missing = matched = skipped = raised = slow = 0
    signal.signal(signal.SIGALRM, _give_up)
    bad = collections.Counter()
    for n, c in enumerate(cases):
        for i, s in enumerate(c.inputs):
            signal.alarm(REFERENCE_SECONDS)
            try:
                want = c.answers(s, 0)
                data = raw(s)
                pos, end = c.windows[i]
                end = min(end, len(data))
                inside = [p for p in (pos, end)
                          if p < len(data) and data[p] & 0xC0 == 0x80]
                if inside and {m.kind for m in c.members} & set(TEXT_KINDS):
                    skipped += 1  # a window edge inside a codepoint
                else:
                    part = Case.answers(c, data[:end].decode("utf-8", "surrogateescape"), pos if pos <= end
                                        else len(data) + 1)
                    want.update({"w-" + k: v for k, v in part.items()})
            except TooSlow:
                slow += 1
                continue
            finally:
                signal.alarm(0)
            matched += want["is"] == "True"
            if args.tries:
                want["try"] = "ok"
                raised += int(got.get((n, i, "raised"), 0))
            for verb, w in want.items():
                checks += 1
                g = got.get((n, i, verb))
                if g is None:
                    missing += 1
                elif g != w:
                    bad[verb] += 1
                    if sum(bad.values()) <= 12:
                        print("BAD set %d (%s) %s\n  patterns %s\n  ext %s flags"
                              " %s\n  input %r window %s\n  want %s\n  got  %s" % (
                                  n, lanes.get(n), verb,
                                  [m.pattern for m in c.members][:12],
                                  [m.ext for m in c.members][:12], c.flags, s,
                                  c.windows[i], w[:300], g[:300]))
    if ran.returncode:
        print("probe exited with %d\n%s" % (ran.returncode, ran.stderr[-3000:]))
    print("seed %d: %d sets, %d checks, %d inputs with a match, %d windows"
          " skipped, %d answers missing, %d wrong %s" % (
              args.seed, args.nsets, checks, matched, skipped, missing,
              sum(bad.values()), dict(bad) or ""))
    if slow:
        print("%d inputs too slow for the reference" % slow)
    if args.tries:
        print("%d calls of the try_ verbs raised" % raised)
    print("lanes:", dict(collections.Counter(lanes.values())))
    rode = collections.defaultdict(collections.Counter)
    for n, c in enumerate(cases):
        for kind in {m.kind for m in c.members} - {"filler"}:
            rode[lanes.get(n, "?").split(",")[0]][kind] += 1
    for lane in sorted(rode):
        print("  %-10s %s" % (lane, dict(rode[lane])))
    return 1 if bad or missing or ran.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
