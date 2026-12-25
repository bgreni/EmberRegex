#!/usr/bin/env python3
"""Write a small cases file in the arena's format that touches every verb.

    python3 -I vm/selftest.py          -> build/vm/selftest/cases.jsonl

Expectations come from Python's `re`, so this file says whether a runner
implements the verbs; it is no benchmark.
"""
import json
import random
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "build" / "vm" / "selftest"
(OUT / "data").mkdir(parents=True, exist_ok=True)

rnd = random.Random(7)
words = ("the quick brown Fox jumps over_12 a lazy dog 2024-01-31 Sherlock Holmes said x9 "
         'foo@example.com key="some value" 192.168.0.1 end. The').split(" ")
big = "".join(rnd.choice(words) + rnd.choice([" ", " ", " ", "\n", ", "]) for _ in range(12000)).encode()
uwords = "Привет мир größe naïve 東京 déjà vu ASCII 42 ١٢٣ Ωμέγα —".split(" ")
uni = "".join(rnd.choice(uwords) + rnd.choice([" ", " ", "\n"]) for _ in range(4000)).encode()
hays = {
    "big": big, "uni": uni, "short": b"contact foo@example.com now", "date": b"2024-01-31",
    "a30": b"a" * 30, "aab": b"xaabaa", "empty": b"", "latin1": bytes(range(256)) * 8,
}
for k, v in hays.items():
    (OUT / "data" / f"{k}.bin").write_bytes(v)

EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
DATE = r"(\d{4})-(\d{2})-(\d{2})"
CASES = [
    ("is_match", EMAIL, "short", 0), ("is_match", "Sherlock", "big", 0), ("is_match", "zzz", "big", 0),
    ("search", EMAIL, "short", 0), ("search", "Holmes", "big", 0), ("search", "Moriarty", "big", 0),
    ("search", r"(?i)HOLMES", "big", 0), ("search", "a|ab", "aab", 0),
    ("fullmatch", DATE, "date", 0), ("fullmatch", r"\d+", "date", 0), ("fullmatch", r"(?:a?){30}a{30}", "a30", 0),
    ("captures", DATE, "date", 0), ("captures", r"(\w+)@(\w+)\.(com|org)(x)?", "big", 0),
    ("captures", r'(?P<k>[a-z]+)="([^"]*)"', "big", 0),
    ("count", r"\w+", "big", 0), ("count", r"[a-z]*", "aab", 0), ("count", "a*?", "aab", 0),
    ("count", r"\bthe\b", "big", 0), ("count", r"(?m)^\w+$", "big", 0), ("count", "Sherlock|Holmes|lazy", "big", 0),
    ("count", r"(\w)\1", "big", 0), ("count", r"\w+(?= dog)", "big", 0), ("count", r"(?<!o)x", "big", 0),
    ("count", ".", "latin1", 0), ("count", r"[^\x00-\x7f]+", "latin1", 0),
    ("spans", EMAIL, "big", 0), ("spans", r'"[^"]*"', "big", 0), ("spans", r"[A-Z][a-z]+", "big", 0),
    ("spans", r"\w+", "uni", 1), ("spans", r"\w+", "uni", 0), ("spans", ".", "uni", 1), ("count", r"\d+", "uni", 1),
    ("count", r"\bмир\b", "uni", 1), ("search", "東京", "uni", 1), ("count", r"\p{Lu}", "uni", 1),
    ("count", "x*", "uni", 1),
    ("count_captures", DATE, "big", 0), ("count_captures", r"(a)|(b)|(c)", "big", 0),
    ("replace", r"\d+", "big", 0), ("replace", r"\s+", "big", 0), ("replace", "nothing", "big", 0),
    ("split", r"[ ,\n]+", "big", 0), ("split", ",", "short", 0),
    ("count", ".", "empty", 0), ("is_match", "^$", "empty", 0), ("search", "$", "date", 0),
]


def matches(p, h):
    """Rust's iteration: an empty match right behind a match is dropped."""
    at, last, out = 0, None, []
    while at <= len(h):
        m = p.search(h, at)
        if not m:
            break
        if m.start() == m.end() == last:
            at += 1
            continue
        out.append(m)
        at = last = m.end()
    return out


def expect(verb, pat, hay, u):
    h = hay.decode() if u else hay
    if pat == r"\p{Lu}":
        return sum(c.isupper() for c in h)
    p = re.compile(pat if u else pat.encode())
    size = (lambda s: len(s.encode())) if u else len
    if verb == "is_match":
        return int(bool(p.search(h)))
    if verb == "fullmatch":
        return int(bool(p.fullmatch(h))) if "a?" not in pat else 1
    if verb in ("search", "captures"):
        m = p.search(h)
        if not m:
            return -1
        pos = [(size(h[:m.start(i)]), size(h[:m.end(i)])) for i in range(p.groups + 1) if m.start(i) >= 0]
        return pos[0][0] * 1000003 + pos[0][1] if verb == "search" else sum((s + 1) * 31 + e for s, e in pos[1:])
    ms = matches(p, h)
    return {
        "count": lambda: len(ms),
        "spans": lambda: sum(size(m[0]) for m in ms),
        "count_captures": lambda: sum(sum(m.start(i) >= 0 for i in range(p.groups + 1)) for m in ms),
        "replace": lambda: size(h) - sum(size(m[0]) for m in ms) + 2 * len(ms),
        "split": lambda: len(ms) + 1,
    }[verb]()


rows = []
for i, (verb, pat, hay, u) in enumerate(CASES):
    rows.append({"name": f"self/{i:02}-{verb}-{hay}", "group": "self", "verb": verb, "pattern": pat, "unicode": bool(u),
                 "hay": f"data/{hay}.bin", "expect": expect(verb, pat, hays[hay], u), "patterns_for": {}, "skip": {}, "note": ""})
LITS = ["Sherlock", "Holmes", "lazy", "Watson", "example", "amp"]
SET = [r"\d{4}-\d\d", "Holmes", r"[a-z]+@[a-z]+", "zebra", r"key=\"[^\"]*\""]
for j, (verb, pats) in enumerate([("set_ids", LITS), ("set_count", LITS), ("set_ids", SET), ("set_count", SET)]):
    ids = [p for p in pats if re.search(p.encode(), big)]
    ends = 0
    for p in pats:
        c = re.compile(p.encode())
        # Every end that some start reaches. A match stays inside one token
        # except the quoted value, where each start has exactly one end.
        got = {m.end() for i in range(len(big)) if (m := c.match(big, i))} if '"' in p else set()
        for m in re.finditer(rb"[^\n ,]+", big if not got else b""):
            t = m[0]
            got |= {m.start() + b for a in range(len(t)) for b in range(a + 1, len(t) + 1) if c.fullmatch(t, a, b)}
        ends += len(got)
    rows.append({"name": f"self/set{j}-{verb}", "group": "self", "verb": verb, "patterns": pats, "unicode": False,
                 "hay": "data/big.bin", "expect": len(ids) if verb == "set_ids" else ends,
                 "patterns_for": {}, "skip": {}, "note": ""})
(OUT / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
print(OUT / "cases.jsonl", len(rows), "cases")
