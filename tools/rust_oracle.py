r"""Differential fuzz oracle for the single-pattern `Regex`: Rust's `regex`
crate, and `fancy-regex` for the patterns `regex` rejects.

When engines disagree and the README does not name our choice, Rust is
right (CLAUDE.md), so this oracle knows two kinds of difference: those the
README documents, each matched by a narrow rule, counted and printed; and
the rest, which are bugs of one side. `fuzz` exits with 1 when there is
one of the rest.

    python3 tools/rust_oracle.py fuzz 4242 1500 /tmp/ru/b1 --profile caps
    python3 tools/rust_oracle.py profiles

A batch does not compile its patterns: one probe binary (~20 s to build,
kept in .test_cache/rust_oracle/ until the library changes) parses them at
run time and runs the library's NFA on the heap backtracker and on the
Pike VM. 1500 patterns with 25 inputs each take well under a minute. The
probe answers for the parser, the NFA and the matching rules; that the
compiled lanes agree with them is regex_oracle.py's subject. `--verbs N`
also compiles the first N patterns of the batch as `Regex[p]` and checks
match / search / finditer / spans / replace / split (1-2 minutes for 30).

The reference is tools/rustref (cargo, versions pinned; the first build
fetches the crates).

Profiles: every one of regex_oracle.py's (byte mode; the crates run with
`unicode(false)`; `flags`, flag groups between the parts of a pattern, has
(?U) and (?R) here as well); `utf8` ((?u) patterns over multi-byte text);
`parts` ((?u) patterns with `(?-u:...)` parts, over whole, truncated and stray
sequences; the crate's bytes API, with the empty matches inside a character
refused as its text API does, see tools/byte_parts.py);
`sets` (bracket classes of properties, POSIX classes and letters, under
`(?i)` and with the operators of `(?V1)`; some under `(*UCP)`, with `\w`, `\s`
and `\b`); `cond`
(conditionals and backreferences on open, closed and later groups, under
atomic groups and lookaround); `syntax` (random strings of syntax tokens:
which side accepts what, and with which meaning). `chars` and, now and
then, the other byte-mode ones quantify characters of several bytes.

How a difference is judged. The pattern goes to Rust twice: as it is, and
as `to_rust` spells what the README says it means (`\h` is `[\x20\t]`, a
nested `[` in a class is a bracket, ...). We must agree with the second;
where the first says something else, the rewriting rules that fired name
the difference. Two rules are not a matter of spelling:

* a loop whose body can match empty reports the empty iteration it ends
  with, as Python does; Rust's last capture is an earlier one. Known only
  when the pattern has such a loop and Python (for `cond` a small model of
  our rules, see `cond_match`) gives our answer;
* fancy-regex's optimised and plain programs disagree and the plain one
  gives our answer.
"""
import argparse
import collections
import hashlib
import os
import random
import re
import resource
import subprocess
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import byte_parts
import regex_oracle as ro

try:
    import re._parser as sre_parse
except ImportError:
    import sre_parse

REPO = ro.REPO
CACHE = os.path.join(REPO, ".test_cache", "rust_oracle")

# ---------------------------------------------------------------------------
# what the README says a pattern means, in Rust's spelling

WORD, SPACE = "0-9A-Za-z_", "\\t\\n\\x0b\\x0c\\r\\x20"
QUANT = re.compile(r"[*+?]|\{(\d+)(,?)(\d*)\}|\{(,)(\d*)\}")
POSIX = re.compile(r"\[:\^?[a-z]+:\]")
ONE = {
    "h": "[\\x20\\t]", "H": "[^\\x20\\t]",
    "Z": "\\z", "e": "\\x1b",
}  # fmt: skip


class Skip(Exception):
    """A construct `to_rust` has no Rust spelling for."""


def byte_member(c, uni, rules):
    """Class member `c` for the crates: without (?u) it is its bytes."""
    if uni or c < "\x80" or c[0] == "\\":
        return c
    rules.add("[é] as the class of two bytes")
    return "".join("\\x%02x" % b for b in c.encode())


def scalar(cp):
    """The character `cp` above U+007F, or None."""
    return chr(cp) if 0x80 <= cp < 0xD800 or 0xDFFF < cp < 0x110000 else None


def byte_groups(text, rules):
    """`text` of a lookbehind without (?u) for fancy-regex, which steps one
    byte back for a character: each spelled as its bytes."""
    if not text.isascii():
        rules.add("a character in a lookbehind")
    return re.sub(r"[^\x00-\x7f]", lambda m: "(?:%s)" % "".join("\\x%02x" % b for b in m[0].encode()), text)


def _escape(pat, i, incls, uni, rules, seen=()):
    """The escape at `pat[i]`: (its end, Rust's spelling, may it start a range)."""
    c = pat[i + 1] if i + 1 < len(pat) else ""
    rest = pat[i + 1 :]
    m = re.match(r"0[0-7]{0,2}|[0-7]{3}", rest)
    if incls and not m:
        m = re.match(r"[0-7]{1,3}", rest)
    if m:
        rules.add("octal escape")
        return i + 1 + m.end(), "\\x%02x" % (int(m[0], 8) & 255), True
    if c == "c" and i + 2 < len(pat):
        rules.add("\\cX")
        if pat[i + 2] > "\x7f" and uni:
            raise Skip("\\c before a character above U+007F")
        first, *rest = pat[i + 2].encode().upper()  # `\c` takes one byte
        return i + 3, "".join("\\x%02x" % b for b in [first ^ 64, *rest]), True
    m = re.match(r"o\{([0-7]+)\}", rest)
    if m:
        rules.add("\\o{...}")
        wide = None if uni or incls else scalar(int(m[1], 8))
        return i + 1 + m.end(), wide or "\\x{%x}" % int(m[1], 8), True
    if c == "Q":
        end = pat.find("\\E", i)
        end = len(pat) if end < 0 else end
        rules.add("\\Q...\\E")
        # Without (?u) fancy-regex takes `\x{e9}` for a byte.
        text = [x if x > "\x7f" else "\\x{%x}" % ord(x) for x in pat[i + 2 : end]]
        return end + 2, "".join(byte_member(x, uni, rules) if incls else x for x in text), True
    if c > "\x7f":
        rules.add("an escaped \\é")
        return i + 2, byte_member(c, uni, rules) if incls else c, True
    m = re.match(r"[xu]\{([0-9a-fA-F]+)\}|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})", rest)
    if m and not uni and not incls and (wide := scalar(int(m[1] or m[2] or m[3], 16))):
        # `regex` agrees; the character itself is what fancy-regex reads so.
        rules.add("\\x{e9} and \\u00e9 in fancy-regex")
        return i + 1 + m.end(), wide, True
    if incls and c == "b":
        rules.add("[\\b]")
        return i + 2, "\\x08", True
    if c in "hH" and c:
        rules.add("\\h")
        return i + 2, ONE[c], False
    if uni and c and c in "dDwWsS":
        body = {"d": "0-9", "w": WORD, "s": SPACE}[c.lower()]
        rules.add("ASCII \\d \\w \\s \\b")
        if incls and c.islower():
            return i + 2, body, False
        s = "[" + ("^" if c.isupper() else "") + body + "]"
        return i + 2, s if incls else "(?-i:%s)" % s, False
    if incls:
        m = re.match(r"x\{[^}]*\}|x..|u\{[^}]*\}|u.{4}|U.{8}|[pP]\{[^}]*\}|[pP].", rest)
        n = m.end() if m else 1
        return i + 1 + n, pat[i : i + 1 + n], c not in "dDwWsSpP"
    edge = ro.WORD_EDGE.match(pat, i)
    if edge:
        # `\0`: spelled out at the end of `to_rust`.
        name = {"\\<": "\\b{start}", "\\>": "\\b{end}"}.get(edge[0], edge[0])
        return edge.end(), name + "\0" * uni, False
    if re.match(r"[bB]\{\s*([^\s\d,]|$)", rest):
        return i + 3, "\\" + c + "{", False  # not a brace that is text: both refuse it
    if uni and c and c in "bB":
        rules.add("ASCII \\d \\w \\s \\b")
        return i + 2, "\\" + c + "\0", False
    if c == "R":
        rules.add("\\R")
        return i + 2, "(?:\\r\\n|[\\n\\x0b\\x0c\\r%s])" % ("\\u{85}\\u{2028}\\u{2029}" if uni else ""), False
    if c == "N":
        rules.add("\\N in CRLF mode")
        return i + 2, "(?-s:.)", True
    if c == "Z":
        rules.add("\\Z")
        return i + 2, "\\z", False
    if c == "e":
        return i + 2, "\\x1b", True
    m = re.match(r"[gk](?:<([^>]+)>|\{([^}]+)\}|'([^']+)')|g(-?\d+)", rest)
    if m:
        name = next(x for x in m.groups() if x)
        rules.add("\\g and \\k{...}")
        if name[0] == "-":
            opened = len(re.findall(r"(?<!\\)\((?!\?(?!P?<\w))", "".join(seen)))
            name = str(opened + 1 + int(name))
            if int(name) < 1:
                raise Skip("relative reference to nothing")
        return i + 1 + m.end(), "\\" + name if name.isdigit() else "(?P=%s)" % name, True
    m = re.match(r"x\{[^}]*\}|x..|u\{[^}]*\}|u.{4}|U.{8}|[pP]\{[^}]*\}|[pP].|\d+", rest)
    n = m.end() if m else 1
    return i + 1 + n, pat[i : i + 1 + n], True


def verbose_after(verbose, group):
    """Is (?x) on behind the flag group, or inside the scoped one?"""
    on, _, off = group.partition("-")
    return (verbose or "x" in on) and "x" not in off


def ends_in_comment(pat):
    """Does a (?x) comment run to the end of `pat`?"""
    verbose, scopes, i = False, [], 0
    while i < len(pat):
        m = re.compile(r"\\.|\(\?#[^)]*\)|\(\?[a-zA-Z-]*[:)]|[()]|\[|#[^\n]*", re.S).match(pat, i)
        t = m[0] if m else pat[i]
        if t == "[":
            m = ro.CLASS.match(pat, i)
        elif t[0] == "(" and t[-1] != ")":
            scopes.append(verbose)
        elif t == ")" and scopes:
            verbose = scopes.pop()
        elif t[0] == "#" and verbose and m.end() == len(pat):
            return True
        elif t[0] == "#" and not verbose:
            m = None
        if t[:2] == "(?" and t[2] != "#":
            verbose = verbose_after(verbose, t)
        i = m.end() if m else i + 1
    return False


def to_rust(pat, uni):
    """`pat` as the README defines it, spelled for the crates; `uni` is
    `Case.uni`: (pattern, needs fancy-regex, names of the rewriting rules used)."""
    rules = set()
    out = []
    i = 0
    if re.match(r"(?:\(\?[a-zA-Z]+\))*\(\?[a-zA-Z]*V", pat) or pat.startswith("(*"):
        raise Skip("(?V1) or a verb")
    if not uni and re.search(r"\(\?[a-zA-Z]*u", pat) and re.search(r"[^\x00-\x7f]|\\[xuU]", pat):
        raise Skip("byte mode and (?u) in one pattern with characters above U+007F")
    verbose, scopes = False, []  # (?x) at the cursor, and what it was outside of each open group
    atom = False  # something a quantifier can repeat
    possessive = False
    behind = None  # the depth of the outermost lookbehind
    while i < len(pat):
        c = pat[i]
        if pat.startswith("\\E", i):
            rules.add("\\Q...\\E")
            i += 2
        elif c == "\\":
            i, s, _ = _escape(pat, i, False, uni, rules, out)
            out.append(byte_groups(s, rules) if behind and not uni else s)
            atom = True
        elif c == "[":
            j = i + 1
            out.append("[")
            if pat[j : j + 1] == "^":
                out.append("^")
                j += 1
            first, open_ = True, False  # `open_`: an atom a '-' would make a range
            while j < len(pat):
                c = pat[j]
                if c == "]" and not first:
                    break
                first = False
                if pat.startswith("\\E", j):
                    rules.add("\\Q...\\E")
                    j += 2
                    continue
                if c == "\\":
                    j, s, open_ = _escape(pat, j, True, uni, rules)
                    out.append(s)
                    continue
                m = POSIX.match(pat, j) if c == "[" else None
                if m:
                    out.append(m[0])
                    j, open_ = m.end(), False
                    continue
                if c == "-" and open_ and pat[j + 1 : j + 2] not in ("]", ""):
                    # A range; `--` and `-[` have a meaning of their own in Rust.
                    out.append("-")
                    j += 1
                    c = pat[j]
                    if c == "\\":
                        j, s, _ = _escape(pat, j, True, uni, rules)
                    else:
                        if c in "-[":
                            rules.add("class set syntax")
                        s, j = ("\\" + c if c in "-[&~^" else byte_member(c, uni, rules)), j + 1
                    out.append(s)
                    open_ = False
                    continue
                if c == "[" or pat[j : j + 2] in ("&&", "--", "~~"):
                    rules.add("class set syntax")
                if verbose and c in " \t\n\r\f\v#":
                    if c != "#":
                        rules.add("(?x) in a class")
                    out.append("\\x%02x" % ord(c))
                else:
                    out.append("\\" + c if c in "[&~-^]" else byte_member(c, uni, rules))
                j, open_ = j + 1, True
            out.append(pat[j : j + 1])  # nothing when the class is not closed
            i, atom = j + 1, True
        elif c == "(":
            m = re.match(r"\(\?'(\w+)'", pat[i:])
            if m:
                rules.add("(?'name'...)")
                out.append("(?<%s>" % m[1])
                scopes.append(verbose)
                i += m.end()
            elif pat.startswith("(?#", i):
                end = pat.find(")", i)
                rules.add("(?#...)")
                i = len(pat) if end < 0 else end + 1
                continue
            else:
                m = re.match(r"\((?:\?(?:[:=!>]|<[=!]|P?<[^>]*>|P=\w+|[a-zA-Z-]*[:)]|\([^)]*\)))?", pat[i:])
                out.append(m[0])
                i += m.end()
                atom = m[0][-1] == ")" and m[0].startswith("(?P=")
                if m[0][-1] != ")" or m[0][:3] == "(?(":
                    scopes.append(verbose)
                if behind is None and m[0] in ("(?<=", "(?<!"):
                    behind = len(scopes)
                if re.fullmatch(r"\(\?[a-zA-Z-]*[:)]", m[0]):
                    verbose = verbose_after(verbose, m[0])
                continue
            atom = False
        elif c == ")":
            verbose = scopes.pop() if scopes else verbose
            behind = behind if behind and len(scopes) >= behind else None
            out.append(c)
            i, atom = i + 1, True
        elif c == "#" and verbose:
            end = pat.find("\n", i)
            out.append(pat[i:] if end < 0 else pat[i : end + 1])
            i = len(pat) if end < 0 else end + 1
        elif c == "|":
            out.append(c)
            i, atom = i + 1, False
        elif c in "*+?" or c == "{":
            m = QUANT.match(pat, i)
            if not m or (c == "{" and not atom):
                if m or (c == "{" and pat[i + 1 : i + 2] != ""):
                    rules.add("brace that is text")
                out.append("\\{")
                i, atom = i + 1, True
                continue
            s = m[0]
            if m[4]:
                rules.add("{,m}")
                s = "{0,%s}" % m[5]
            i = m.end()
            if pat[i : i + 1] == "+":
                if re.search(r"\(\?[a-zA-Z]*U", pat):
                    raise Skip("(?U) with a possessive quantifier")
                possessive = True
                rules.add("possessive quantifier")
            if pat[i : i + 1] in ("+", "?") and pat[i : i + 1]:
                s += pat[i]
                i += 1
            out.append(s)
            atom = False
        else:
            out.append(byte_groups(c, rules) if behind and not uni else c)
            i += 1
            atom = atom or not (verbose and c.isspace())
    text = "".join(out)
    # `(?-u:\B)` can split a character: regex takes it over bytes only.
    fancy = possessive or re.search(r"\(\?(?:[=!>(]|<[=!]|P=)|\\[1-9]|\\N|\\k", text) is not None
    fancy = fancy or uni != "m" and "\\B\0" in text
    if fancy:
        w = "[%s]" % WORD
        text = text.replace("\\b\0", "(?:(?<!%s)(?=%s)|(?<=%s)(?!%s))" % (w, w, w, w))
        text = text.replace("\\B\0", "(?:(?<!%s)(?!%s)|(?<=%s)(?=%s))" % (w, w, w, w))
        text = re.sub(ro.WORD_EDGE.pattern + "\0", lambda m: ro.edge_py(m[0][:-1]).replace("\\w", w), text)
    return re.sub(r"(\\[bB](?:\{[a-z-]+\})?)\0", r"(?-u:\1)", text), fancy, rules


def _forward(pat):
    """Does `pat` refer to a group that opens later?"""
    for m in re.finditer(r"\\(?:g[<{]?)?([1-9]\d*)", pat):
        if int(m[1]) > len(re.findall(r"(?<!\\)\((?!\?(?!P?<\w|'))", pat[: m.start()])):
            return True
    return False


# What one side refuses: (message, what the pattern must contain, why). The
# message alone is not enough: a parser that broke on `\d` would say
# "Invalid escape sequence" too. A pair that is not here is an unknown
# difference.
_QUANT = r"(?:[*+?]|\{\d*(?:,\d*)?\})"
WE_REFUSE = [
    ("recursion", r".\(\?R\)", "(?R) half way"),
    ("Lookbehind requires a bounded", r"\(\?<[=!]", "unbounded lookbehind"),
    ("captured inside a lookaround or atomic group", r"\(\?\(", "condition on a group of a lookaround"),
    ("conditionals on more than 8", r"\(\?\(", "more than 8 conditions"),
    ("inside a lookbehind cannot test", r"\(\?<[=!].*\(\?\(", "condition inside a lookbehind"),
    ("a conditional has more than two branches", r"\(\?\(", "a second `|` in a conditional"),
    ("Quantifier without preceding element", _QUANT + r"\s*" + _QUANT, "quantifier on a quantifier"),
    ("Redefinition of group name", r"[<'](\w+)[>'].*[<']\1[>']", "a name used twice"),
    ("Invalid group name", r"\(\?(?:P?<|'|\()|\\[gk]", "a name with other characters"),
    ("group does not exist", _forward, "forward reference"),
    (r"min \(", r"\{\d+,\d+\}", "{m,n} with m > n"),
    ("Unknown POSIX class", r"\[:(?!\^?(?:%s):)" % "alpha|digit|alnum|upper|lower|space|blank|punct|xdigit|word|cntrl|print|graph|ascii", "[[:foo:]] as a nested class"),
    ("not supported", r"\\[KGXgOC]|\\N\{|\(\?[R0-9&P+|(-]|\(\*", "\\K \\G \\X, recursion, verbs"),
    ("Unknown group modifier", r"\(\?~", "(?~...)"),
    (r"Invalid escape sequence '\\O'", r"\\O", "\\O, and letters fancy-regex takes in a class"),
    ("Invalid escape sequence .*in character class", r"\[.*\\[ABGKORXYZzgkyNQE]", "\\O, and letters fancy-regex takes in a class"),
    ("DEFINE", r"DEFINE", "(?(DEFINE)...)"),
    (r"> U\+007F in a class needs UTF-8 mode", r"\[.*\\[xuUo]", "[\\x{e9}] without (?u), in fancy-regex"),
]
RUST_REFUSES = [
    ("Changing Unicode mode inline", "(?-u) in fancy-regex"),
    ("[Tt]arget of repeat operator|repetition operator missing", "quantifier on a lookaround or an empty group"),
    ("size limit|exceeds|too big|too deep", "Rust's size limit"),
    ("ran out of memory", "fancy-regex runs out of memory"),
    ("invalid range boundary", "a class at the end of a range ([\\d-z])"),
    ("Invalid back reference|Could not parse|backref", "reference form"),
    ("contains the UTF-8 encoding|not allowed here|surrogate|not a Unicode scalar", "not a Unicode scalar"),
]


def named(rules):
    return next(iter(rules)) if len(rules) == 1 else "several of these at once"


def why(table, msg):
    return next((name for pat, name in table if re.search(pat, msg)), None)


def why_we_refuse(msg, pat):
    for text, has, name in WE_REFUSE:
        if re.search(text, msg) and (has(pat) if callable(has) else re.search(has, pat, re.S)):
            return name
    return None


# ---------------------------------------------------------------------------
# conditionals: patterns with a model of the matching rules

INF = 1 << 30
SETS = {"a": "a", "b": "b", "c": "c", "[ab]": "ab", "[^a]": "bc", ".": "abc"}


class CondGen:
    """Random patterns over abc, as nested tuples: ("s", set), ("cat", xs),
    ("alt", xs), ("grp", n, x), ("rep", x, lo, hi, suffix), ("atom", x),
    ("look", x, ahead, negative), ("cond", n, yes, no or None), ("ref", n),
    ("end",), ("e",)."""

    def __init__(self, rng):
        self.rng, self.n, self.open = rng, 0, []

    def pattern(self):
        x = self.gen(4)
        r = self.rng.random()
        # The end pinned: the leftmost-first answer hides a lot.
        return ("cat", (x, ("end",))) if r < 0.25 else ("cat", (x, ("s", "c"))) if r < 0.4 else x

    def gen(self, d):
        rng, r = self.rng, self.rng.random()
        if d <= 0 or r < 0.25:
            return ("s", rng.choice(["a", "b", "a", "b", "c", "[ab]", "[^a]", "."]))
        if r < 0.40:
            return ("cat", tuple(self.gen(d - 1) for _ in range(rng.choice([2, 2, 3]))))
        if r < 0.50:
            return ("alt", (self.gen(d - 1), self.gen(d - 1) if rng.random() < 0.7 else ("e",)))
        if r < 0.72:
            self.n += 1
            i = self.n
            self.open.append(i)
            body = [self.gen(d - 1)]
            if rng.random() < 0.5:
                body.append(self.ref(d - 1))
            if rng.random() < 0.3:
                body.append(self.gen(d - 1))
            self.open.remove(i)
            g = ("grp", i, ("cat", tuple(body)))
            return self.quant(g) if rng.random() < 0.55 else g
        if r < 0.84:
            return self.quant(self.gen(d - 1))
        if r < 0.88:
            return ("atom", self.gen(d - 1))
        if r < 0.92:
            return ("look", self.gen(d - 1), True, rng.random() < 0.5)
        if r < 0.94:
            return ("look", ("s", rng.choice(["a", "b", "[ab]"])), False, rng.random() < 0.5)
        return self.ref(d - 1)

    def quant(self, x):
        lo, hi = self.rng.choice([(0, INF), (1, INF), (0, 1), (2, 2), (0, 2), (1, 3), (2, INF), (0, 0)])
        return ("rep", x, lo, hi, self.rng.choice(["", "", "", "", "?", "+"]))

    def ref(self, d):
        rng = self.rng
        inside = self.open and rng.random() < 0.6
        g = rng.choice(self.open) if inside else rng.randint(1, max(1, self.n))
        if self.n and rng.random() < 0.4:
            return ("ref", g)
        yes = self.gen(min(d, 1)) if rng.random() < 0.85 else ("e",)
        no = [None, ("e",), self.gen(min(d, 1)), self.gen(min(d, 1))][rng.randrange(4)]
        return ("cond", g, yes, no)


def show(n):
    k = n[0]
    if k == "s":
        return n[1]
    if k == "cat":
        return "".join("(?:%s)" % show(x) if x[0] == "alt" else show(x) for x in n[1])
    if k == "alt":
        return "|".join(show(x) for x in n[1])
    if k == "cond":
        arms = ["(?:%s)" % show(x) if x[0] == "alt" else show(x) for x in n[2:] if x]
        return "(?(%d)%s)" % (n[1], "|".join(arms))
    if k == "rep":
        s = show(n[1])
        if n[1][0] not in ("s", "grp", "atom"):
            s = "(?:" + s + ")"
        lo, hi = n[2:4]
        q = {(0, INF): "*", (1, INF): "+", (0, 1): "?"}.get((lo, hi))
        return s + (q or ("{%d}" % lo if lo == hi else "{%d,%s}" % (lo, "" if hi == INF else hi))) + n[4]
    if k == "look":
        return "(?" + ("" if n[2] else "<") + ("!" if n[3] else "=") + show(n[1]) + ")"
    return {"grp": "(%s)", "atom": "(?>%s)", "ref": "\\%s", "end": "\\z", "e": ""}[k] % (
        () if k in ("end", "e") else n[1] if k == "ref" else show(n[-1])
    )


def walk(n):
    yield n
    for x in n[1:]:
        if isinstance(x, tuple) and x:
            for y in x if isinstance(x[0], tuple) else (x,):
                yield from walk(y)


class Fuel(Exception):
    pass


def cond_match(n, s, p, caps, fuel):
    """The model: (end, captures) of `n` at `p`, best first. A reference
    or a condition sees the group's last COMPLETED capture; an optional
    iteration that matched empty ends its loop."""
    fuel[0] -= 1
    if fuel[0] < 0:
        raise Fuel()
    k = n[0]
    if k == "s":
        if p < len(s) and s[p] in SETS[n[1]]:
            yield p + 1, caps
    elif k == "e" or k == "end":
        if k == "e" or p == len(s):
            yield p, caps
    elif k == "cat":
        if len(n[1]) == 1:
            yield from cond_match(n[1][0], s, p, caps, fuel)
        else:
            for e, c in cond_match(n[1][0], s, p, caps, fuel):
                yield from cond_match(("cat", n[1][1:]), s, e, c, fuel)
    elif k == "alt":
        for x in n[1]:
            yield from cond_match(x, s, p, caps, fuel)
    elif k == "grp":
        for e, c in cond_match(n[2], s, p, caps, fuel):
            yield e, c[: n[1]] + ((p, e),) + c[n[1] + 1 :]
    elif k == "atom":
        yield from list(first(cond_match(n[1], s, p, caps, fuel)))
    elif k == "look":
        starts = [p] if n[2] else range(p + 1)
        hit = [r for q in starts for r in first(r for r in cond_match(n[1], s, q, caps, fuel) if n[2] or r[0] == p)]
        if bool(hit) != n[3]:
            yield p, caps if n[3] else hit[0][1]
    elif k == "ref":
        g = caps[n[1]]
        if g and s.startswith(s[g[0] : g[1]], p):
            yield p + g[1] - g[0], caps
    elif k == "cond":
        if caps[n[1]]:
            yield from cond_match(n[2], s, p, caps, fuel)
        elif n[2] == ("e",) and n[3] in (None, ("e",)):
            return  # `(?(1))` asserts its group
        else:
            yield from cond_match(n[3] or ("e",), s, p, caps, fuel)
    elif k == "rep":
        r = cond_rep(n, s, p, caps, 0, -1, fuel)
        yield from first(r) if n[4] == "+" else r


def first(it):
    for x in it:
        yield x
        return


def cond_rep(n, s, p, caps, count, last, fuel):
    _, x, lo, hi, suffix = n
    if count >= hi or (count > lo and p == last):
        yield p, caps
        return
    if count >= lo and suffix == "?":
        yield p, caps
    for e, c in cond_match(x, s, p, caps, fuel):
        yield from cond_rep(n, s, e, c, count + 1, p, fuel)
    if count >= lo and suffix != "?":
        yield p, caps


def nullable(n):
    """Can `n` match empty? (A reference can.)"""
    k = n[0]
    if k in ("s", "cat", "alt"):
        return k != "s" and (all if k == "cat" else any)(map(nullable, n[1]))
    if k == "cond":
        return nullable(n[2]) or nullable(n[3] or ("e",))
    if k == "rep":
        return n[2] == 0 or nullable(n[1])
    return k not in ("grp", "atom") or nullable(n[-1])


class CondModel:
    """`cond_match` behind the two calls of a compiled Python pattern."""

    def __init__(self, node, groups):
        self.node, self.groups = node, groups

    def at(self, s, start, stop, full=False):
        fuel = [40000]
        for p in range(start, stop):
            for e, c in cond_match(self.node, s, p, (None,) * (self.groups + 1), fuel):
                if not full or e == len(s):
                    return ((p, e),) + tuple(x or (-1, -1) for x in c[1:])
        return None


class PyModel:
    def __init__(self, rx):
        self.rx, self.groups = rx, rx.groups

    def at(self, s, start, stop, full=False):
        m = self.rx.fullmatch(s) if full else self.rx.search(s, start)
        return m and tuple(m.span(g) for g in range(self.groups + 1))


def model_line(model, s):
    """The fields M, Q and I as the probe prints them."""
    txt = lambda m: ";".join("%d,%d" % x for x in m) if m else "-"
    n = len(s)
    out = {"M": txt(model.at(s, 0, 1, True))}
    out["Q"] = "".join("[" + txt(model.at(s, p, n + 1)) + "]" for p in (0, 1, n // 2, n) if p <= n)
    items, p, behind = [], 0, None
    while p <= n:
        m = model.at(s, p, n + 1)
        if not m:
            break
        a, b = m[0]
        p = b if b > a else b + 1
        if not a == b == behind:
            items.append("[" + txt(m) + "]")
        behind = b
    out["I"] = "".join(items)
    return out


def nullable_loop(py):
    """Has the (Python) pattern a loop whose body can match empty?"""

    def look(sub):
        for op, av in sub:
            if str(op) in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                if av[2].getwidth()[0] == 0:
                    return True
            stack = [av]
            while stack:
                x = stack.pop()
                if isinstance(x, sre_parse.SubPattern):
                    if look(x):
                        return True
                elif isinstance(x, (list, tuple)):
                    stack += x
        return False

    return look(sre_parse.parse(py))


# ---------------------------------------------------------------------------
# batches


class Case:
    """One pattern: as written, for Python, and its inputs (bytes). `uni`:
    False, True for text, or the mode `m` of tools/rustref."""

    def __init__(self, pat, uni, inputs, model=None, py=None, rust=None):
        self.pat, self.uni, self.inputs = pat, uni, inputs
        self.model, self.py = model, py
        self.rust, self.rules = rust, set()
        self.rust_bin = None  # (binary, scratch path, core), for `stuck`

    def stuck(self, s, ours):
        """Does fancy-regex give our answer once it may delegate nothing?"""
        flag = self.pat[:4] if self.pat.startswith("(?u)") else ""
        pat = show(undelegated(self.model.node))
        _, got, _ = ask(self.rust_bin[0], [(0, "f", bool(flag), pat, [s])], *self.rust_bin[1:])
        ref = got.get((0, 0), {})
        return "I" in ref and same(ours, ref)


def to_utf8(s, pattern=False):
    """Three letters become characters of two and three bytes."""
    other = {"c": "\u00e9", "z": "\u65e5", "x": "\u03c3"}
    keep = r"\\.|\[:\^?\w+:\]|\(\?P?[<=\w]+[>:)]|" if pattern else ""
    return re.sub(keep + "[czx]", lambda m: other.get(m[0], m[0]), s)


OWN_PROFILES = ["utf8", "sets", "cond", "syntax"]
TOKENS = (
    list("aabbcAB01 _-]{}^$.|&~<>,:#")
    + ["(", ")", "(?:", ")", "[", "]", "[^", "*", "+", "?", "(", ")", "[", "]"]
    + ["{2}", "{1,2}", "{,2}", "{2,}", "{,}", "{ 1,2 }", "{1", "{x}", "*+", "++", "?+", "{2}+", "*?", "+?"]
    + ["\\" + c for c in "dDwWsSbBhHvVNRAZzaefnrtQECKGXOkgcop0189.*+?()[]{}|^$-#&~<>_ \"'/%@!,:;=`y"]
    + ["\\x61", "\\x{61}", "\\u0061", "\\u{61}", "\\101", "\\cA", "\\o{101}", "\\Qa.\\E", "\\b{start}", "\\b{end}", "\\b{start-half}", "\\b{end-half}", "\\b{foo}", "\\b{ end }", "\\B{end}"]
    + ["a-c", "&&", "--", "~~", "[:alpha:]", "[:^alpha:]", "[:foo:]", "[a-c]", "[^b]", "[b-c]", "[\\d-", "[]a]", "[a&&b]"]
    + ["(?i)", "(?-i)", "(?x)", "(?-x)", "(?s)", "(?m)", "(?U)", "(?R)", "(?mR)", "(?u)", "(?-u)", "(?i-)", "(?ii)", "(?)", "(?i:", "(?-i:", "(?-)", "(?-:", "(?x:", "(?#a)", "(?=", "(?!", "(?<=", "(?<!", "(?>"]
    + ["é", "é", "日", "é+", "é{2}", "é*?", "é++", "日?", "\\é", "\\Qaé\\E", "(?-u:é+)", "[é]", "[^é]", "\\x{e9}", "\\u00e9", "\\u{e9}", "\\xe9", "\\xc3\\xa9", "\\u263a", "\\x{e9}+", "\\u{65e5}?", "\\o{351}", "[\\x{e9}]", "[a-\\u00e9]", "\\ud800"]
    + ["(?P<n>", "(?<n>", "(?'n'", "(?P=n)", "\\k<n>", "\\k{n}", "\\k'n'", "\\1", "\\2", "\\g1", "\\g{1}", "\\g<1>", "\\g{-1}"]
    + ["(?(1)", "(?(1)a|b)", "(?|", "(?1)", "(?R)", "(?~", "(*FAIL)"]
)


SET_ITEMS = (
    "a b i k s A K S 0 _ a-f A-F g-z 0-5 é É σ ß µ θ ǆ ſ ı İ Ω а-я \\- \\]".split()
    + ["\\p{L}", "\\P{L}", "\\p{Lu}", "\\P{Lu}", "\\P{Ll}", "\\p{Lt}", "\\P{Lt}", "\\p{Greek}", "\\P{Greek}", "\\pN", "\\PN"]
    + ["\\p{Uppercase}", "\\P{Uppercase}", "\\P{M}", "\\P{ASCII}", "\\p{White_Space}", "\\p{Alpha}", "\\P{Alpha}"]
    + ["[:%s:]" % x for x in "alpha ^alpha upper ^upper ^lower ^alnum digit ^punct space ^ascii word".split()]
)
SET_LITERALS = "i k s ſ σ ß µ θ ǆ ı İ Ω Й".split()
SET_TEXT = "aabikszAIKSZ019_ -].éÉσςΣßẞµμθϑΘϴǆǅǄſ\u212aıİΩωйЙ日\u0345ιª²"
UCP_ITEMS = "\\w \\W \\s \\S \\d \\D".split() + [x for x in SET_ITEMS if x[:2] != "[:"]  # Rust's POSIX classes are ASCII
UCP_TEXT = SET_TEXT + "\u0301\u0903\u203f\u200d\u200b\u24d0\u0663\u0967\x1f\x85\u00a0\u2028\u2160"


def set_pattern(rng):
    """(ours, Rust's) for one to three classes, with a set operator under
    `(?V1)`; each operand has its brackets, for the operators bind
    differently in the two. Some are under `(*UCP)`, with `\\w`, `\\s`, `\\d`
    and word boundaries, and some repeat a class by a backreference."""
    ucp = rng.random() < 0.4
    items = UCP_ITEMS if ucp else SET_ITEMS
    body = lambda: "".join(rng.choice(items) for _ in range(rng.choice([1, 1, 2, 3])))
    plain = lambda: "[%s%s]" % (rng.choice(["", "", "^"]), body())
    flags = rng.choice(["", "i", "i"])
    v1 = rng.random() < 0.4
    out = []
    for _ in range(rng.choice([1, 1, 2, 3])):
        c = plain()
        if v1:
            c = "[%s%s%s%s]" % (rng.choice(["", "^"]), c, rng.choice(["&&", "--", "~~", ""]), plain())
        elif rng.random() < 0.3:
            c = rng.choice([x for x in items if x[:2] in ("\\p", "\\P", "\\w", "\\W", "\\s", "\\S")])
        elif rng.random() < 0.2:
            c = rng.choice(SET_LITERALS)
        out.append(c + rng.choice(["", "", "+", "+?", "?", "{2}"]))
        if ucp and rng.random() < 0.3:
            out.insert(rng.randrange(len(out) + 1), rng.choice(["\\b", "\\b", "\\B"]))
    if rng.random() < 0.25:
        # A backreference folds as its literal does; the two sides can
        # differ in length (`ſ` against `s`).
        k = rng.randrange(len(out))
        out[k] = "(%s)" % out[k]
        out.insert(rng.randrange(k + 1, len(out) + 1), "\\1" + rng.choice(["", "", "+", "?"]))
    pat = "".join(out)
    rust = "(?%s)%s" % (flags, pat) if flags else pat
    return "%s(?%su%s)%s" % ("(*UCP)" if ucp else "", "V1" if v1 else "", flags, pat), rust


def make_cases(profile, seed, npat, ninputs):
    rng = random.Random(seed)
    cases, seen, tries, skipped = [], set(), 0, collections.Counter()
    while len(cases) < npat and tries < npat * 40:
        tries += 1
        model = py = rust = None
        uni = profile == "utf8"
        if profile == "cond":
            g = CondGen(rng)
            node = g.pattern()
            pat = show(node)
            kinds = [x for x in walk(node) if x[0] in ("grp", "ref", "cond")]
            groups = {x[1] for x in kinds if x[0] == "grp"}
            refs = {x[1] for x in kinds if x[0] != "grp"}
            if not refs or not refs <= groups or len(groups) != g.n or g.n > 9 or len(pat) > 60:
                continue
            model = CondModel(node, g.n)
            uni = rng.random() < 0.5  # fancy-regex replaces and splits text only
            pat = "(?u)" + pat if uni else pat
            texts = ["".join(rng.choice("aabbc") for _ in range(rng.randint(0, 9))) for _ in range(ninputs)]
        elif profile == "sets":
            uni = True
            pat, rust = set_pattern(rng)
            letters = UCP_TEXT if pat.startswith("(*UCP)") else SET_TEXT
            texts = ["".join(rng.choice(letters) for _ in range(rng.randint(0, 14))) for _ in range(ninputs)]
        elif profile == "parts":
            pat, uni = byte_parts.Pattern(rng).lib, "m"
            texts = [byte_parts.text(rng).decode("utf-8", "surrogateescape") for _ in range(ninputs)]
        elif profile == "syntax":
            pat = "".join(rng.choice(TOKENS) for _ in range(rng.choice([1, 2, 2, 3, 3, 4, 5, 6])))
            if rng.random() < 0.5 and "[" in pat and "]" not in pat:
                pat += "]"
            if pat.count("(") - pat.count("\\(") > pat.count(")") - pat.count("\\)"):
                pat += ")"
            texts = ["", "\n", "\r\n", "a\n", "\x0b", "\x01A", "a]", "[a", "<a>", "a{2}", "a&&b-~", "{ 1,2 }a{x}{1", "aabb"]
            al = "aabbcAB01 _-]{}^$.|&~<>,:#[\n\r\x08\x0bZQEhn\\"
            # fancy-regex runs a lookbehind that can match empty (`(?<!a?)`)
            # between characters only; `chars` has the others.
            if "(?u" not in pat and "(?<=" not in pat and "(?<!" not in pat:
                texts += ["é", "éé", "xééé", "éa日日é", "a\udca9é\udca9", "\udce9\udce9", "日\udc97é"]
            texts += ["".join(rng.choice(al) for _ in range(rng.randint(1, 12))) for _ in range(ninputs - len(texts))]
        else:
            prof = dict(ro.PROFILES["default" if uni else profile])
            ro.SHORT_MODE[0] = True
            _, flags, node, ctx = ro.gen_pattern(rng, prof)
            if prof.get("raw"):
                node.d = node.d or "ab"
            pat = ("(?%s)" % flags if flags else "") + ro.render(node, False)
            if profile == "flags":
                extra = ro.sprinkle(node, rng, ["U", "-U", "Rs", "mR", "-R", "iU"], 0.1)
                # Python has neither (?U) nor (?R), so it cannot explain a
                # loop whose body can match empty.
                try:
                    if not nullable_loop(ro.render_py(node, flags).encode()):
                        node = extra
                        pat = ("(?%s)" % flags if flags else "") + ro.render(node, False)
                except re.error:
                    pass  # a `#` behind a `(?x)` took a parenthesis with it
            py = ("(?%s)" % flags if flags else "") + ro.render_py(node, flags)
            texts = ro.gen_inputs(node, flags, pat, rng, ninputs)[: 2 * ninputs]
            texts = rng.sample(texts, min(ninputs, len(texts)))
            if len(pat) > prof.get("maxlen", 90) and not prof.get("raw"):
                continue
            if uni:
                if "[:" not in pat:  # Python's spelling of those has letters of its own
                    pat, py = to_utf8(pat, True), to_utf8(py, True)
                pat = "(?u)" + pat
                texts = [to_utf8(t) for t in texts if not any(0xD800 <= ord(c) < 0xE000 for c in t)]
                if "i" in flags:  # σ comes from an x
                    texts = [re.sub("\u03c3", lambda m: rng.choice("\u03c3\u03c3\u03c2\u03a3"), t) for t in texts]
                if "i" in flags and re.search(r"\[[^\]]*\\[wdsWDS]", pat):
                    skipped["(?iu) with a shorthand in a class"] += 1
                    continue
        if pat in seen or "\n" in pat:
            continue
        seen.add(pat)
        inputs = [t.encode("utf-8", "surrogateescape") for t in texts if len(t) <= 300]
        cases.append(Case(pat, uni, inputs, model, py, rust))
    return cases, skipped


# ---------------------------------------------------------------------------
# the two sides

PROBE = r'''from emberregex.executor import HBT_GAVE_UP, PikeVM, _VMBuffers, heapbt_match_limited
from emberregex.fallback import SbtFallback
from emberregex.nfa import NFA, build_nfa, sbt_fallback
from emberregex.parser import parse
from emberregex.result import MatchResult
from emberregex.utf8 import inside_char
from std.collections import Array
from std.sys import argv

DRIVER

comptime GROUPS = 40
"""The most groups the probe runs; the slots of the ones a pattern does
not have are left out of its answers."""


def _show(m: MatchResult[2 * GROUPS], groups: Int) -> String:
    if not m.matched:
        return _grp(m)
    var s = String(m.start) + "," + String(m.end)
    for g in range(1, groups + 1):
        var sp = m.group_span(g)
        s += ";" + String(sp[0]) + "," + String(sp[1])
    return s^


struct Walk:
    """The verbs over a runtime-built NFA, on the heap walk or the Pike VM."""

    comptime slots = 2 * GROUPS
    var vm: PikeVM[Self.slots]
    var bufs: _VMBuffers
    var pike: Bool
    var gave_up: Bool
    var groups: Int

    def __init__(out self, var nfa: NFA, pike: Bool):
        self.bufs = _VMBuffers(len(nfa.states), Self.slots)
        self.groups = nfa.group_count
        self.vm = PikeVM[Self.slots](nfa^)
        self.pike = pike
        self.gave_up = False

    def at(mut self, s: String, pos: Int, full: Bool) -> MatchResult[Self.slots]:
        """The match at or after `pos`; with `full`, the one of all of it."""
        var b = s.as_bytes()
        if self.pike:
            return self.vm._execute_with_bufs(b, pos, self.bufs, full=full, unanchored=not full)
        for p in range(pos, pos + 1 if full else len(b) + 1):
            var slots = Array[Int, Self.slots](fill=-1)
            var steps = 2_000_000
            var e = heapbt_match_limited[num_slots=Self.slots](
                self.vm.nfa, b, self.vm.nfa.start, p, slots, steps, anchored_end=full
            )
            if e == HBT_GAVE_UP:
                self.gave_up = True
                break
            if e == p and p > pos and self.vm.nfa.is_unicode and inside_char(b, p):
                # `Regex._refused`
                continue
            if e >= 0:
                var m = MatchResult[Self.slots].no_match()
                m.matched = True
                m.start = p
                m.end = e
                m.slots = slots^
                return m^
        return MatchResult[Self.slots].no_match()

    def line(mut self, s: String) -> String:
        var b = s.as_bytes()
        var n = len(b)
        self.gave_up = False
        var out = String("M") + _show(self.at(s, 0, True), self.groups) + " Q"
        for i in [0, 1, n // 2, n]:
            if i <= n:
                out += "[" + _show(self.at(s, i, False), self.groups) + "]"
        var items = String()
        var pos = 0
        var behind = -1
        while pos <= n and not self.gave_up:
            var m = self.at(s, pos, False)
            if not m.matched:
                break
            if m.start == m.end and m.end > 0 and self.vm.nfa.is_unicode and inside_char(b, m.end):
                pos = m.end + 1
                continue
            if m.start < m.end or m.end != behind:
                items += "[" + _show(m, self.groups) + "]"
            behind = m.end
            pos = m.end
            if m.end == m.start:
                pos += 1
        return "Xsteps" if self.gave_up else out + " I" + items


def run(nfa: NFA, pid: String, inputs: List[String]):
    if nfa.group_count > GROUPS:
        print("P", pid, "E the probe runs 40 groups at most")
        return
    print("P", pid, "ok")
    var heap = Walk(nfa.copy(), False)
    var pike = Walk(nfa.copy(), True)
    for i in range(len(inputs)):
        var x = heap.line(inputs[i])
        print("I", pid, i, x)
        if sbt_fallback(nfa) == SbtFallback.pike and x != "Xsteps":
            var y = pike.line(inputs[i])
            if y != x:
                print("K", pid, i, y)


def main() raises:
    var text: String
    with open(String(argv()[1]), "r") as f:
        text = f.read()
    var pid = String()
    var pat = String()
    var inputs = List[String]()
    for ln in (text + "P").split("\n"):
        var f = ln.split(" ")
        if f[0] == "I":
            inputs.append(_unhex(f[3]) if len(f) > 3 else String())
        elif f[0] == "P":
            if pid.byte_length() > 0:
                try:
                    var ast = parse(pat)
                    var flags = ast.flags
                    run(build_nfa(ast^, flags), pid, inputs)
                except e:
                    print("P", pid, "E", String(e).replace("\n", " "))
            pid = String(f[1]) if len(f) > 1 else String()
            pat = _unhex(f[4]) if len(f) > 4 else String()
            inputs.clear()
'''


def pinned(core):
    return ["taskset", "-c", str(core)] if core is not None else []


def build_probe(pkg, core):
    """The probe binary for the library `pkg` (a directory with the
    package) or the working tree, from the cache when nothing changed."""
    h = hashlib.sha256()
    root = os.path.abspath(pkg) if pkg else os.path.join(REPO, "emberregex")
    for name in sorted(os.listdir(root)):
        if name.endswith((".mojo", ".mojoc")):
            h.update(open(os.path.join(root, name), "rb").read())
    helpers = ro.DRIVER_HEAD[ro.DRIVER_HEAD.index("def _hexval") : ro.DRIVER_HEAD.index("def run[p")]
    src = PROBE.replace("DRIVER", helpers)
    h.update(src.encode())
    os.makedirs(CACHE, exist_ok=True)
    base = os.path.join(CACHE, h.hexdigest()[:16])
    if not os.path.exists(base + ".bin"):
        open(base + ".mojo", "w").write(src)
        cmd = pinned(core) + os.environ.get("EMBER_MOJO", "pixi run mojo").split()
        cmd += ["build", "-I", os.path.abspath(pkg) if pkg else REPO, base + ".mojo", "-o", base + ".tmp"]
        subprocess.check_call(cmd, cwd=REPO)
        os.rename(base + ".tmp", base + ".bin")
    return base + ".bin"


def build_rust(core):
    crate = os.path.join(REPO, "tools", "rustref")
    subprocess.check_call(pinned(core) + ["cargo", "build", "--release", "--locked", "--quiet"], cwd=crate)
    return os.path.join(crate, "target", "release", "rustref")


def full_of(pat):
    # A `(?x)` comment ends at the line break.
    return "\\A(?:%s%s)\\z" % (pat, "\n" if ends_in_comment(pat) else "")


def ask(binary, requests, path, core, timeout=600):
    """Run one side on [(id, engine, mode, pattern, inputs)]:
    ({id: "ok" / "r" / "f" / "E message"}, {(id, n): fields}, {..Pike..})."""
    status, got, pike, left = {}, {}, {}, list(requests)
    while left:
        for all_, some in zip((status, got, pike), _ask(binary, left, path, core, timeout)):
            all_.update(some)
        at = next((k for k, x in enumerate(left) if x[0] not in status), None)
        if at is None:
            break
        # The engine died there: fancy-regex can take all the memory.
        status[left[at][0]] = "E the engine ran out of memory"
        for key in [k for k in got if k[0] == left[at][0]]:
            del got[key]
        left = left[at + 1 :]
    return status, got, pike


def _limit():
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))


def _ask(binary, requests, path, core, timeout):
    lines = []
    for pid, engine, uni, pat, inputs in requests:
        mode = uni if isinstance(uni, str) else "u" if uni else "b"
        lines.append("P %d %s %s %s %s" % (pid, engine, mode, pat.encode().hex(), full_of(pat).encode().hex()))
        lines += ["I %d %d %s" % (pid, k, s.hex()) for k, s in enumerate(inputs)]
    open(path + ".in", "w").write("\n".join(lines) + "\n")
    with open(path + ".out", "w") as f:
        rc = subprocess.call(
            pinned(core) + [binary, path + ".in"], stdout=f, stderr=subprocess.DEVNULL, timeout=timeout, preexec_fn=_limit
        )
    return read(path + ".out", binary, rc)


def read(path, binary, rc):
    status, got, pike, begun = {}, {}, {}, None
    for ln in open(path, errors="replace"):
        f = ln.rstrip("\n").split(" ")
        if f[0] == "B":
            begun = int(f[1])
        elif f[0] == "P":
            status[int(f[1])] = " ".join(f[2:])
        elif ln.endswith("\n"):
            (got if f[0] == "I" else pike)[(int(f[1]), int(f[2]))] = {x[0]: x[1:] for x in f[3:] if x}
    if rc != 0:
        if begun is None:
            raise SystemExit("%s: exit code %d" % (binary, rc))
        status.pop(begun, None)
    return status, got, pike


SPAN = re.compile(r"\[(-?\d+),(-?\d+)([^\]]*)\]")


def pad(ref, ours):
    """Rust with an unset group for each one it does not count: `regex`
    drops what stands under a `{0}`, its groups included. (fields, any?)"""
    want = max((x.count(";") for x in re.findall(r"\[[^\]]*\]", ours["Q"] + ours["I"])), default=0)
    have = max((x.count(";") for x in re.findall(r"\[[^\]]*\]", ref["Q"] + ref["I"])), default=want)
    if have >= want:
        return ref, False
    more = ";-1,-1" * (want - have)
    ref = {k: re.sub(r"(\d)\]", r"\1" + more + "]", v) if k in "QIU" else v for k, v in ref.items()}
    if ref["M"] != "-":
        ref["M"] += more
    return ref, True


def undelegated(node):
    """`node` with an empty lookahead behind each set: no part of it is
    plain enough for fancy-regex to hand to the regex crate."""
    if node[0] == "s":
        return ("s", node[1] + "(?=)")
    return tuple(
        (tuple(map(undelegated, x)) if isinstance(x[0], tuple) else undelegated(x)) if isinstance(x, tuple) and x else x
        for x in node
    )


class Report:
    def __init__(self):
        self.count = collections.Counter()
        self.known = {}  # rule -> [patterns, example]
        self.unknown = []
        self.answers = None  # (ours, got, rust, ref), for `check_verbs`

    def add_known(self, rule, example):
        self.known.setdefault(rule, [0, example])[0] += 1

    def finish(self, show):
        print("  ".join("%s %d" % kv for kv in self.count.items()))
        print("known differences (patterns):")
        for rule, (n, example) in sorted(self.known.items(), key=lambda kv: -kv[1][0]):
            print("  %5d  %-52s %s" % (n, rule, example))
        print("UNKNOWN differences: %d patterns" % len(self.unknown))
        for x in sorted(self.unknown, key=lambda x: len(x[0]))[:show]:
            print("=== %r %s" % x)
        return 1 if self.unknown else 0


def same(ours, ref):
    """Do the fields agree?"""
    return all(ours[v] == ref[v] or (v == "Q" and "[?]" in ref[v] and _same_q(ours[v], ref[v])) for v in "MQI")


def _same_q(a, b):
    a, b = re.findall(r"\[[^\]]*\]", a), re.findall(r"\[[^\]]*\]", b)
    return len(a) == len(b) and all(x == y or y == "[?]" for x, y in zip(a, b))


def judge(cases, probe, rust, outdir, core):
    """Run `cases` on both sides and sort the differences."""
    rep = Report()
    jobs, native = [], []
    for i, c in enumerate(cases):
        try:
            text, fancy, given = c.rust, False, c.rust is not None
            if not given:
                text, fancy, c.rules = to_rust(c.pat, c.uni)
        except Skip as e:
            rep.count["skipped (%s)" % e] += 1
            continue
        c.rust, c.rust_bin = text, (rust, os.path.join(outdir, "one"), core)
        jobs.append((2 * i, "f" if fancy else "a", c.uni, text, c.inputs))
        if not given and text != c.pat or "possessive quantifier" in c.rules:
            native.append((2 * i + 1, "a", c.uni, c.pat, c.inputs))
    ours, got, pike = ask(probe, [(2 * i, "-", c.uni, c.pat, c.inputs) for i, c in enumerate(cases)], os.path.join(outdir, "ours"), core)
    rst, ref, _ = ask(rust, jobs + native, os.path.join(outdir, "rust"), core)
    rep.answers = ours, got, rst, ref
    crashes = sum("ran out of memory" in x for x in [*ours.values(), *rst.values()])
    if crashes:
        rep.count["patterns an engine ran out of memory on"] = crashes
    for i, c in enumerate(cases):
        a, b = ours.get(2 * i, "E ?"), rst.get(2 * i)
        if b is None:
            continue
        nat = rst.get(2 * i + 1)
        if a[0] == "E":
            r = nat if nat is not None else b
            if r[0] == "E" and b[0] == "E":
                rep.count["rejected by both"] += 1
                continue
            if "the probe runs" in a:
                rep.count["skipped (too many groups for the probe)"] += 1
                continue
            rep.count["rejected by us"] += 1
            rule = why_we_refuse(a, c.pat)
            if "Invalid character range" in a and re.search(r"\[.*--", c.pat):
                rule = "[b--] as a set difference"
            if rule:
                rep.add_known("we reject: " + rule, repr(c.pat))
            else:
                rep.unknown.append((c.pat, "rejected by us alone: " + a))
            continue
        if b[0] == "E":
            rep.count["rejected by Rust"] += 1
            rule = why(RUST_REFUSES, b)
            if rule:
                rep.add_known("Rust rejects: " + rule, repr(c.pat))
            else:
                rep.unknown.append((c.pat, "rejected by Rust alone (as %r): %s" % (c.rust, b)))
            continue
        rep.count["compared on " + ("regex" if b == "r" else "fancy-regex")] += 1
        if nat is not None and nat[0] == "E" and c.rules:
            rep.add_known("spelling Rust rejects: " + named(c.rules), repr(c.pat))
        found = set()
        for k, s in enumerate(c.inputs):
            x, y, z = got.get((2 * i, k)), ref.get((2 * i, k)), ref.get((2 * i + 1, k))
            if x is None or y is None:
                rep.unknown.append((c.pat, "no answer for %r" % s))
                break
            if "X" in x or "X" in y:
                rep.count["inputs one side gave up on"] += 1
                continue
            rep.count["inputs"] += 1
            if (2 * i, k) in pike:
                rep.unknown.append((c.pat, "%r: Pike VM %s, backtracker %s" % (s, pike[(2 * i, k)], x)))
                break
            y, padded = pad(y, x)
            if padded and SPAN.search(y["Q"] + y["I"]):
                if not re.search(r"\{0(,0?)?\}|\{,0\}", c.pat):
                    rep.unknown.append((c.pat, "%r: we count more groups: %s, Rust %s" % (s, x, y)))
                    break
                found.add("a trailing group under {0} is not a group in regex")
            if same(x, y):
                if z and "X" not in z and not same(x, pad(z, x)[0]):
                    found.add("other meaning: " + named(c.rules))
                continue
            rule = explain(c, s, x, y)
            if not rule:
                rep.unknown.append((c.pat, "(Rust: %r)\n  %r\n    ours %s\n    rust %s" % (c.rust, s, x, y)))
                break
            found.add(rule)
        for rule in found:
            rep.add_known(rule, repr(c.pat))
    return rep


def check_verbs(cases, count, outdir, pkg, release, core, rep):
    """Compile the first `count` patterns both sides take, and check the
    verbs of `Regex`: the matches against the probe's, the string verbs
    against Rust's where the match lists are the same."""
    ours, got, rst, ref = rep.answers
    ids = [i for i, c in enumerate(cases) if ours.get(2 * i) == "ok" and rst.get(2 * i, "E")[0] != "E"][:count]
    lits = {i: ro.mojo_lit(cases[i].pat) for i in ids}
    runs = "".join("    run[%s](%d, inputs, lo)\n" % (lits[i], i) for i in ids)
    with open(os.path.join(outdir, "batch.mojo"), "w") as f:
        f.write(ro.DRIVER_HEAD.replace("PIKE_PLACEHOLDER", "") + runs)
    with open(os.path.join(outdir, "batch.in"), "w") as f:
        for i in ids:
            for k, s in enumerate(cases[i].inputs):
                f.write("%d %d %d %s\n" % (i, k, bool(cases[i].uni) or s.isascii(), s.hex()))
    with open(os.path.join(outdir, "patterns.txt"), "w") as f:
        f.writelines("%d\t%s\n" % (i, cases[i].pat) for i in ids)
    open(os.path.join(outdir, "expected.txt"), "w").close()
    if not ro.build_and_run(outdir, pkg, release, core, 300):
        raise SystemExit("the batch of compiled patterns did not build")
    bad, answers = set(), 0
    for ln in open(os.path.join(outdir, "got.txt"), errors="replace"):
        f = ln.rstrip("\n").split(" ")
        i, k = int(f[0]), int(f[1])
        x, y, z = {v[0]: v[1:] for v in f[2:] if v}, got[(2 * i, k)], ref[(2 * i, k)]
        answers += 1
        if i in bad or "X" in y or "X" in z:
            continue
        items = SPAN.findall(y["I"])
        text = ro.fold(["[%s,%s%s]" % m for m in items])
        wrong = [v for v, w in (("M", y["M"]), ("I", text)) if x[v] != w]
        if not wrong and y["I"] == pad(z, y)[0]["I"]:
            rep.count["inputs whose replace and split were compared"] += "R" in x and "R" in z
            wrong = [v for v in "RTP" if v in x and v in z and x[v] != z[v] and not (v == "T" and pad(z, y)[1])]
        if wrong:
            bad.add(i)
            rep.unknown.append((cases[i].pat, "Regex: %s on %r\n    ours %s\n    rust %s" % (wrong, cases[i].inputs[k], x, z)))
    want = sum(len(cases[i].inputs) for i in ids)
    rep.count["patterns compiled as Regex"] = len(ids)
    if answers != want:
        rep.unknown.append(("", "the compiled batch gave %d answers of %d (dropped.txt, run.err)" % (answers, want)))


def explain(case, s, ours, ref):
    """Why a difference on input `s` is known, or None."""
    plain = {"I": ref.get("U", ref["I"]), "M": ref.get("V", ref["M"])}
    if len(ref.keys() & {"U", "V"}) and plain == {v: ours[v] for v in "IM"}:
        return "fancy-regex disagrees with its unoptimised self"
    model = case.model
    text = s.decode("utf-8", "surrogateescape")
    if model is None:
        if case.uni:
            return explain_text(case, s, ours) if case.py else None
        py = case.py or ro.midway(case.pat, py=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rx = re.compile(py.encode())
                if not nullable_loop(py.encode()):
                    ref = re.search(r"\\[1-9]|\(\?P=", py) and re.search(r"\(\?[a-z]*i", py)
                    # An alternation is handed to regex, and never gone back
                    # into, when its arms are equally long: in characters.
                    arms = "|" in py and not py.isascii() and to_rust(case.pat, False)[1]
                    if (arms or ref and not s.isascii()) and all(model_line(PyModel(rx), s)[v] == ours[v] for v in "MQI"):
                        if ref and not s.isascii():
                            return "fancy-regex: (?i) and a reference to text that is not ASCII"
                        return "fancy-regex takes a character for one byte in an alternation"
                    return None
        except (re.error, RecursionError, OverflowError):
            return None
        model, text = PyModel(rx), s
    elif not any(x[0] == "rep" and nullable(x[1]) for x in walk(model.node)):
        return "fancy-regex does not go back into what it gives to regex" if case.stuck(s, ours) else None
    try:
        line = model_line(model, text)
    except Fuel:
        return "a pattern the model cannot finish"
    if all(line[v] == ours[v] for v in "MQI"):
        return "a loop whose body can match empty"
    return None


def explain_text(case, s, ours):
    """`explain` for (?u): Python on str, its offsets turned into bytes."""
    try:
        rx = re.compile(case.py, re.A)
        if not nullable_loop(case.py):
            return None
        rxs = [rx]
        if rx.flags & re.I and not case.py.isascii():
            # Under re.A Python does not fold `è`.
            rxs.append(re.compile(case.py))
    except (re.error, RecursionError, OverflowError):
        return None
    text = s.decode()
    at = [0]
    for ch in text:
        at.append(at[-1] + len(ch.encode()))
    spans = lambda m: ";".join("%d,%d" % tuple(at[x] if x >= 0 else -1 for x in m.span(g)) for g in range(rx.groups + 1))
    for r in rxs:
        m = r.fullmatch(text)
        items = ["[" + spans(x) + "]" for x in ro.matches(lambda p: r.search(text, p), len(text))]
        if ours["M"] == (spans(m) if m else "-") and ours["I"] == "".join(items):
            return "a loop whose body can match empty"
    return None


# ---------------------------------------------------------------------------


def common(p):
    p.add_argument("--pkg", help="directory holding emberregex.mojoc (default: the working tree)")
    p.add_argument("--core", type=int, default=None, help="pin everything to one CPU")
    p.add_argument("--show", type=int, default=12, help="unknown differences printed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fuzz", help="generate a batch, run both sides, compare")
    p.add_argument("seed", type=int)
    p.add_argument("npatterns", type=int)
    p.add_argument("outdir")
    p.add_argument("--profile", default="default", choices=sorted(ro.PROFILES) + OWN_PROFILES)
    p.add_argument("--inputs", type=int, default=25, help="inputs per pattern")
    p.add_argument("--verbs", type=int, default=0, help="patterns to compile as `Regex[p]` as well")
    p.add_argument("--release", action="store_true", help="build those without -D ASSERT=all")
    common(p)
    sub.add_parser("profiles")
    a = ap.parse_args()
    if a.cmd == "profiles":
        print(" ".join(sorted(ro.PROFILES) + OWN_PROFILES))
        return 0
    os.makedirs(a.outdir, exist_ok=True)
    rust, probe = build_rust(a.core), build_probe(a.pkg, a.core)
    cases, skipped = make_cases(a.profile, a.seed, a.npatterns, a.inputs)
    print("patterns %d (%s, seed %d)" % (len(cases), a.profile, a.seed), dict(skipped) or "")
    rep = judge(cases, probe, rust, a.outdir, a.core)
    if a.verbs:
        check_verbs(cases, a.verbs, a.outdir, a.pkg, a.release, a.core, rep)
    return rep.finish(a.show)


if __name__ == "__main__":
    sys.exit(main())
