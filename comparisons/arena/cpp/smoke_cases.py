#!/usr/bin/env python3
"""Write a small cases file that touches every verb, to check a build:

    smoke_cases.py <dir>      # <dir>/cases.jsonl and <dir>/data/*.bin

The expected answers come from Python's `re`, with Rust's rule for empty
matches; only patterns on which the two agree are used.
"""
import json
import re
import sys
from pathlib import Path

LOG = ('10.0.0.%d - - [10/Oct/2026:13:55:%02d +0000] "GET /a/%d.html HTTP/1.1" 200 %d "-" "Mozilla/5.0"\n'
       "mail bob.%d@example.com or eve@test.org, Cafe caf\u00e9 \u0416\u0443\u043a %d-%02d-%02d\n")
log = "".join(LOG % (i % 256, i % 60, i, i * 7, i, 2000 + i % 30, i % 12 + 1, i % 28 + 1) for i in range(300))
HAYS = {
    "log": log.encode(),
    "ascii": log.encode("ascii", "ignore"),
    "words": b"the quick brown fox jumps over the lazy dog " * 400,
    "email": b"someone@example.com",
    "date": b"2026-12-24",
    "short": b"foo bar 42",
    "empty": b"",
    "bytes": bytes(range(256)) * 8,
}

# name, verb, pattern, hay, unicode
CASES = [
    ("lit/is", "is_match", "Mozilla", "log", 0), ("lit/search", "search", "lazy dog", "words", 0),
    ("lit/count", "count", "fox", "words", 0), ("lit/miss", "is_match", "zebra", "words", 0),
    ("lit/replace", "replace", "fox", "words", 0), ("lit/split", "split", " ", "words", 0),
    ("lit/overlap", "count", "aa", "words", 0), ("lit/dot", "count", r"\.html", "log", 0),
    ("cls/search", "search", r"[0-9]{4}-[0-9]{2}-[0-9]{2}", "log", 0),
    ("cls/spans", "spans", r"\w+@\w+\.\w+", "log", 0), ("cls/count", "count", r"[a-z]+", "words", 0),
    ("cls/space", "count", r"\s+", "log", 0),
    ("alt/count", "count", "fox|dog|lazy", "words", 0), ("alt/first", "spans", "th|the|quick|qu", "words", 0),
    ("lazy/spans", "spans", '".*?"', "log", 0), ("dot/count", "count", "GET.*200", "log", 0),
    ("dot/all", "spans", "(?s)GET.*200", "log", 0), ("dot/bytes", "count", ".", "bytes", 0),
    ("neg/bytes", "count", "[^a-z]", "bytes", 0), ("high/bytes", "count", r"[\x80-\xff]+", "bytes", 0),
    ("full/date", "fullmatch", r"\d{4}-\d{2}-\d{2}", "date", 0), ("full/email", "fullmatch", r"[\w.]+@[\w.]+\.\w+", "email", 0),
    ("full/no", "fullmatch", r"[a-z]+", "email", 0), ("full/alt", "fullmatch", r"a|2026|2026-12-24", "date", 0),
    ("cap/date", "captures", r"(\d{4})-(\d{2})-(\d{2})", "date", 0),
    ("cap/opt", "captures", r"(foo)|(bar)", "short", 0), ("cap/count", "count_captures", r"(\w+)@(\w+)(\.\w+)?", "log", 0),
    ("cap/named", "captures", r"(?P<y>\d+)-(?P<m>\d+)", "date", 0),
    ("anchor/bol", "count", r"(?m)^mail", "log", 0), ("anchor/eol", "count", r"(?m)\d$", "log", 0),
    ("anchor/end", "search", r"\d$", "date", 0), ("anchor/start", "search", r"^\w+", "date", 0),
    ("anchor/end_nl", "is_match", r"\d$", "log", 0),
    ("wb/count", "count", r"\b\w{5}\b", "words", 0), ("wb/not", "count", r"\Bo\B", "words", 0),
    ("ci/count", "count", "(?i)mozilla|cafe", "ascii", 0), ("ci/uni", "count", "(?i)mozilla|CAF\u00c9", "log", 1),
    ("look/ahead", "count", r"\w+(?=@)", "log", 0), ("look/behind", "count", r"(?<=@)\w+", "log", 0),
    ("back/ref", "count", r"(\w)\1", "log", 0), ("poss/count", "count", r"[a-z]++ ", "words", 0),
    ("empty/count", "count", "x*", "short", 0), ("empty/count2", "count", "o*", "short", 0),
    ("empty/spans", "spans", "[0-9]*", "short", 0), ("empty/hay", "count", "a*", "empty", 0),
    ("empty/uni", "count", "x*", "log", 1), ("empty/split", "split", "o*", "short", 0),
    ("uni/dot", "count", ".", "log", 1), ("uni/lit", "count", "\u0416\u0443\u043a", "log", 1),
    ("uni/cls", "spans", "[\u0430-\u044f]+", "log", 1), ("uni/neg", "count", "[^a-z ]", "log", 1),
    ("uni/ascii", "count", r"[a-z]+@[a-z]+", "log", 1), ("path/quad", "is_match", "(x+x+)+y", "email", 0),
]
SETS = [
    ("set/lits", ["fox", "dog", "cat", "zebra", "lazy"], "words"),
    ("set/rx", [r"\d+ms", r"[a-z]+@[a-z]+", r"GET /\w+", "zebra", r"200 \d+"], "ascii"),
]


def spans(rx, hay, unicode):
    pos, last = 0, -1
    while pos <= len(hay):
        m = rx.search(hay, pos)
        if not m:
            return
        if m.end() == m.start():
            if m.start() != last:
                yield m
            pos = m.end() + 1
        else:
            yield m
            pos = m.end()
        last = m.end()


def answer(verb, pat, hay, unicode):
    text = hay.decode() if unicode else hay
    # `$` is the very end, as in Rust.
    p = pat if "(?m)" in pat else re.sub(r"\$", r"\\Z", pat)
    rx = re.compile(p if unicode else p.encode("latin-1"))
    ln = (lambda s: len(s.encode())) if unicode else len
    first = rx.search(text)
    at = lambda i: ln(text[:i])
    if verb == "is_match":
        return int(first is not None)
    if verb == "fullmatch":
        return int(rx.fullmatch(text) is not None)
    if verb == "search":
        return at(first.start()) * 1000003 + at(first.end()) if first else -1
    if verb == "captures":
        return sum((at(first.start(g)) + 1) * 31 + at(first.end(g)) for g in range(1, rx.groups + 1)
                   if first.start(g) >= 0) if first else -1
    ms = list(spans(rx, text, unicode))
    if verb == "count":
        return len(ms)
    if verb == "spans":
        return sum(ln(m.group()) for m in ms)
    if verb == "count_captures":
        return sum(1 + sum(m.start(g) >= 0 for g in range(1, rx.groups + 1)) for m in ms)
    if verb == "replace":
        return ln(text) + sum(2 - ln(m.group()) for m in ms)
    if verb == "split":
        return len(ms) + 1


def main(out):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for k, v in HAYS.items():
        (out / "data" / f"{k}.bin").write_bytes(v)
    rows = []
    for name, verb, pat, hay, uni in CASES:
        rows.append({"name": name, "group": name.split("/")[0], "verb": verb, "pattern": pat, "unicode": bool(uni),
                     "hay": f"data/{hay}.bin", "expect": answer(verb, pat, HAYS[hay], uni), "patterns_for": {},
                     "skip": {}, "note": ""})
    for name, pats, hay in SETS:
        data = HAYS[hay]
        ids = sum(re.search(p.encode(), data) is not None for p in pats)
        ends = 0
        for p in pats:
            rx = re.compile(b"(?:" + p.encode() + b")\\Z")
            # Every end: a match that stops at `e`, looked for in the line that
            # holds it (no pattern here crosses a line).
            for e in range(1, len(data) + 1):
                b = data.rfind(b"\n", 0, e - 1) + 1
                ends += rx.search(data[max(b, e - 60):e]) is not None
        for verb, x in (("set_ids", ids), ("set_count", ends)):
            rows.append({"name": f"{name}_{verb}", "group": "set", "verb": verb, "patterns": pats, "unicode": False,
                         "hay": f"data/{hay}.bin", "expect": x, "patterns_for": {}, "skip": {}, "note": ""})
    (out / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "cases in", out / "cases.jsonl")


if __name__ == "__main__":
    main(sys.argv[1])
