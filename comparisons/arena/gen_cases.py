#!/usr/bin/env python3
"""Writes cases.jsonl and data/: every case of the arena, with its answer.

    python3 gen_cases.py                     all cases (clones rebar once)
    python3 gen_cases.py --rebar-from DIR    clone rebar from a local copy
    python3 gen_cases.py --only holdout/     only check what matches

Every answer is computed twice by oracle/ (Rust's `regex`, or `fancy-regex`
for what it rejects, and PCRE2), and compared with the count rebar publishes
where the case is rebar's, unchanged. A case on which they differ is an error
unless it says in `differs` why. No answer comes from EmberRegex.

The groups:
    rebar-curated, rebar-imported, rebar-wild, rebar-misc
              rebar (https://github.com/BurntSushi/rebar, pinned below)
    bench     rows of bench/bench.mojo, with its patterns and inputs
    holdout   shapes nobody tuned EmberRegex for, each with adverse twins
    hard      the same for backreferences and lookaround
    sets      multi-pattern scans, bench/bench_set.mojo and new ones
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tomllib
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR_URL = "https://github.com/BurntSushi/rebar"
REBAR_REV = "463d00f"
REBAR = os.path.join(HERE, "vendor", "rebar")
DATA = os.path.join(HERE, "data")
ORACLE = os.path.join(HERE, "oracle")

# An engine without an entry of its own takes its family's: `rust` stands for
# the rust-* engines and aho-corasick, `go` for go-std, `pcre2` for pcre2jit.
NO_BACKTRACK = ("rust", "re2", "go", "vectorscan")
NO_CRLF_FLAG = ("fancy", "resharp", "regexr", "ferroni", "rexile", "irgx", "pcre2",
                "oniguruma", "re2", "vectorscan", "chimera", "boost", "std", "ctre",
                "reflex", "go", "v8", "dotnet")

CASES: list[dict] = []
FIXED: dict[str, int] = {}      # case -> the answer rebar publishes
DIFFERS: dict[str, str] = {}    # case -> why PCRE2 answers something else


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def store(hay: bytes, name: str) -> str:
    """data/<name>-<hash>.bin, written once per content."""
    digest = hashlib.sha256(hay).hexdigest()[:10]
    if digest not in store.seen:
        path = f"data/{slug(name)}-{digest}.bin"
        store.seen[digest] = path
        full = os.path.join(HERE, path)
        if not os.path.exists(full):
            with open(full, "wb") as f:
                f.write(hay)
    return store.seen[digest]


store.seen = {}


# EmberRegex builds a pattern's tables in the compiler. These were stopped after
# 180 CPU seconds or more (library 826e2fe, Mojo 1.3.0);
# `ember/build.py --try-skipped --timeout 600` tries them again.
SLOW_TO_COMPILE = {
    "rebar-curated/date-ascii", "rebar-curated/date-unicode",
    "rebar-curated/words-long-russian", "rebar-curated/dictionary",
    "rebar-wild/url", "rebar-misc/codepoints-letters-one",
    "rebar-misc/overlapping-words-russian", "rebar-curated/noseyparker",
}


# Engines whose rules, not bugs, give another answer on a case. What they get
# wrong otherwise is left to show up as a wrong answer.
LONGEST = "matches leftmost-longest"
UTF16 = "counts UTF-16 units: a character beyond U+FFFF is two"
UTF8_ONLY = "reads whole characters: \\S takes more than one byte"
UNICODE_B = "its \\b is Unicode, the case asks for ASCII"
ASCII_B = "its \\b is ASCII, the case asks for Unicode"
OTHER_RULES = {
    "rebar-curated/date-ascii": {"resharp": LONGEST},
    "rebar-curated/date-unicode": {"resharp": LONGEST},
    "rebar-misc/overlapping-words-ascii": {"resharp": LONGEST},
    "rebar-misc/overlapping-words-russian": {"resharp": LONGEST},
    "rebar-misc/codepoints-any-one": {"dotnet": UTF16, "resharp-net": UTF16},
    "rebar-misc/codepoints-letters-one": {"dotnet": UTF16, "resharp-net": UTF16},
    "rebar-wild/bibleref-short": {"v8": "JavaScript forgets the groups of the last round of a loop"},
    "rebar-misc/onepass-word-boundary-english": dict.fromkeys(
        ("go", "regexr", "resharp", "ferroni", "ezi"), UTF8_ONLY),
    "rebar-curated/words-all-english": dict.fromkeys(("ferroni", "ezi"), UNICODE_B),
    "rebar-misc/backtrack-words-english": dict.fromkeys(("ferroni", "ezi"), UNICODE_B),
    "rebar-curated/words-all-russian": {"regexr": ASCII_B},
    "rebar-curated/words-long-russian": {"regexr": ASCII_B},
    "rebar-misc/word-around-holmes-russian": {"regexr": ASCII_B},
}

# The same language without the construct some engines lack. The loop bodies and
# what follows them are disjoint, so greedy and possessive agree.
SPELLED_OUT = {
    "hard/atomic_group_search_2KB": (r"[a-z]+[0-9]", NO_BACKTRACK + ("resharp", "regexr", "reflex", "ezi", "v8", "std")),
    "hard/possessive-strings-256k": (r'"(?:[^"\\]|\\.)*"', NO_BACKTRACK + (
        "resharp", "regexr", "reflex", "ezi", "v8", "dotnet", "std", "irgx")),
}


def add(name, verb, pattern, hay, unicode=False, ember=None, pf=None,
        skip=None, note="", expect=None, differs=None):
    """One case. `ember` is the spelling behind the mode prefix."""
    if isinstance(hay, str):
        hay = hay.encode()
    pf, skip = dict(pf or {}), dict(skip or {})
    group = name.split("/")[0]
    if unicode:
        # A script means its extensions too in PCRE2 >= 10.40.
        by_script = re.sub(r"\\p\{(Greek|Han)\}", r"\\p{sc=\1}", pattern)
        if by_script != pattern:
            pf.setdefault("pcre2", by_script)
        # \\d \\w \\s \\b are Unicode in these cases, as in Rust.
        ucp = re.search(r"\\[dwsbDWSB]", pattern)
        pf["ember"] = ("(*UTF8)(*UCP)" if ucp else "(?u)") + (ember or pattern)
    elif ember:
        pf["ember"] = ember
    if name in SLOW_TO_COMPILE:
        skip["ember"] = "compile time: stopped after 180 CPU seconds"
    if name in SPELLED_OUT:
        pf.update(dict.fromkeys(SPELLED_OUT[name][1], SPELLED_OUT[name][0]))
    elif group == "hard":
        for engine in NO_BACKTRACK:
            skip.setdefault(engine, "no backreferences or lookaround")
    for engine, why in OTHER_RULES.get(name, {}).items():
        skip.setdefault(engine, why)
    CASES.append({
        "name": name, "group": group, "verb": verb, "pattern": pattern,
        "unicode": unicode, "hay": store(hay, name), "expect": None,
        "patterns_for": pf, "skip": skip, "note": note,
    })
    if expect is not None:
        FIXED[name] = expect
    if differs:
        DIFFERS[name] = differs


def add_set(name, verb, patterns, hay, skip=None, note=""):
    if isinstance(hay, str):
        hay = hay.encode()
    CASES.append({
        "name": name, "group": "sets", "verb": verb, "patterns": patterns,
        "unicode": False, "hay": store(hay, name), "expect": None,
        "patterns_for": {}, "skip": dict(skip or {}), "note": note,
    })


# ---------------------------------------------------------------------------
# rebar
# ---------------------------------------------------------------------------

VERBS = {"count": "count", "count-spans": "spans",
         "count-captures": "count_captures",
         "grep": "count", "grep-captures": "count_captures"}


def rebar_def(path: str) -> dict:
    """A definition by its rebar name, e.g. `curated/01-literal/sherlock-en`."""
    file, name = path.rsplit("/", 1)
    with open(os.path.join(REBAR, "benchmarks/definitions", file + ".toml"), "rb") as f:
        return next(b for b in tomllib.load(f)["bench"] if b["name"] == name)


def rebar_pattern(rx) -> str:
    if isinstance(rx, str):
        return rx
    with open(os.path.join(REBAR, "benchmarks/regexes", rx["path"]), encoding="utf-8") as f:
        raw = f.read()
    per_line = rx.get("per-line")
    if per_line is None:
        return raw.strip("\n")
    assert per_line == "alternate", rx
    pats = raw.splitlines()
    if rx.get("literal"):
        pats = ["".join("\\" + c if c in "\\.+*?()|[]{}^$#&-~" else c for c in p)
                for p in pats]
    # rebar joins with (?:...) around each line unless it is a plain word list.
    return (rx.get("prepend", "") + "|".join(f"(?:{p})" for p in pats)
            + rx.get("append", ""))


def rebar_hay(h) -> bytes:
    if isinstance(h, str):
        return h.encode()
    if "contents" in h:
        raw = h["contents"].encode()
    else:
        with open(os.path.join(REBAR, "benchmarks/haystacks", h["path"]), "rb") as f:
            raw = f.read()
    if h.get("utf8-lossy"):
        raw = raw.decode("utf-8", "replace").encode()
    if h.get("trim"):
        raw = raw.strip()
    if "line-start" in h or "line-end" in h:
        parts = raw.split(b"\n")
        whole = [x + b"\n" for x in parts[:-1]] + ([parts[-1]] if parts[-1] else [])
        raw = b"".join(whole[h.get("line-start", 0):h.get("line-end")])
    raw *= h.get("repeat", 1)
    return h.get("prepend", "").encode() + raw + h.get("append", "").encode()


def rebar(path, group=None, name=None, pattern=None, verb=None, lines=None,
          hay=None, **kw):
    """A rebar benchmark as a case. rebar's `grep` models run once per line;
    here they run over the whole haystack, so the pattern becomes multi-line
    and must not cross a line (`pattern`). `lines` and `hay` cut the haystack.
    The published count only binds what was left as it is."""
    b = rebar_def(path)
    group = group or "rebar-" + path.split("/")[0]
    if group not in ("rebar-curated", "rebar-imported", "rebar-wild"):
        group = "rebar-misc"
    p = pattern or rebar_pattern(b["regex"])
    p = re.sub(r"\\p([A-Z])", r"\\p{\1}", p)       # Oniguruma reads \pL as "pL"
    if b.get("case-insensitive"):
        p = "(?i)" + p
    grep = b["model"].startswith("grep")
    changed = bool(pattern or lines or hay or verb) or grep
    whole = grep and hay is None
    if hay is None:
        spec = b["haystack"]
        if lines:
            spec = dict(spec, **{"line-end": lines})
        hay = rebar_hay(spec)
    want = None
    if not changed:
        want = b["count"]
        if not isinstance(want, int):
            want = next(c["count"] for c in want if re.fullmatch(c["engine"], "rust/regex"))
    note = f"rebar {path}"
    if whole:
        note += " (over the whole haystack, not line by line)"
    elif changed:
        note += " (haystack or pattern changed)"
    add(f"{group}/{name or '-'.join(path.split('/')[1:])}", verb or VERBS[b["model"]],
        p, hay, unicode=kw.pop("unicode", b.get("unicode", False)), note=note,
        expect=want, **kw)


CPYTHON_LINES = 100_000    # of 900k: 3.6 MB is beyond every cache already
UCD = (r"(?m)^([A-Z0-9]+);([^;\n]+);([^;\n]+);([0-9]+);([^;\n]+);([^;\n]*);([0-9]*);"
       r"([0-9]*);([-0-9/]*);([YN]);([^;\n]*);([^;\n]*);([^;\n]*);([^;\n]*);([^;\n]*)$")
JSONLOG = (r"(?m)^([^ \n]+ [^ \n]+) ([DIWEF])[1234]: "
           r"((?:(?:\[[^\]\n]*?\]|\([^\)\n]*?\)): )*)(.*?) \{([^\}\n]*)\}$")


def rebar_cases():
    for n in ("sherlock-en", "sherlock-casei-en", "sherlock-ru", "sherlock-casei-ru",
              "sherlock-zh"):
        rebar(f"curated/01-literal/{n}", name=f"literal-{n}")
    for n in ("sherlock-en", "sherlock-casei-en", "sherlock-ru", "sherlock-casei-ru",
              "sherlock-zh"):
        rebar(f"curated/02-literal-alternate/{n}", name=f"literal-alt-{n}")
    rebar("curated/03-date/ascii", name="date-ascii")
    rebar("curated/03-date/unicode", name="date-unicode")
    rebar("curated/04-ruff-noqa/real", name="ruff-noqa-real", lines=CPYTHON_LINES)
    rebar("curated/04-ruff-noqa/tweaked", name="ruff-noqa-tweaked", lines=CPYTHON_LINES)
    rebar("curated/05-lexer-veryl/single", name="lexer-veryl")
    for n in ("original", "simplified-short", "simplified-long"):
        rebar(f"curated/06-cloud-flare-redos/{n}", name=f"cloudflare-{n}")
    ucd = "curated/07-unicode-character-data/parse-line"
    rebar(ucd, name="ucd-parse", pattern=UCD)
    rebar(ucd, name="ucd-parse-one-line", verb="captures", pattern=UCD,
          hay=rebar_hay(rebar_def(ucd)["haystack"]).splitlines()[0x41])
    for n in ("all-english", "long-english", "all-russian", "long-russian"):
        rebar(f"curated/08-words/{n}", name=f"words-{n}")
    rebar("curated/09-aws-keys/full", name="aws-keys-full", lines=CPYTHON_LINES,
          pattern=rebar_pattern(rebar_def("curated/09-aws-keys/full")["regex"])
          .replace(r"\n^", r"\n"))
    rebar("curated/09-aws-keys/quick", name="aws-keys-quick", lines=CPYTHON_LINES)
    for n in ("letters-en", "letters-ru", "context", "capitals"):
        rebar(f"curated/10-bounded-repeat/{n}", name=f"bounded-repeat-{n}")
    log = "curated/11-unstructured-to-json/extract"
    rebar(log, name="unstructured-to-json", pattern=JSONLOG)
    rebar(log, name="unstructured-to-json-one-line", verb="captures", pattern=JSONLOG,
          hay=rebar_hay(rebar_def(log)["haystack"]).splitlines()[3])
    rebar("curated/12-dictionary/single", name="dictionary")
    rebar("curated/13-noseyparker/single", name="noseyparker", lines=CPYTHON_LINES)
    rebar("curated/14-quadratic/1x", name="quadratic-1x")
    rebar("curated/14-quadratic/10x", name="quadratic-10x")

    # imported: sherlock without rows that repeat another one's shape
    # (name-holmes, -sherlock-holmes, -holmes-casei, alt1, alt2, alt5, the-upper,
    # letters-lower, no-match-uncommon, everything-greedy-nl).
    for n in ("name-sherlock", "name-sherlock-casei", "name-sherlock-holmes-casei",
              "name-whitespace", "name-alt3", "name-alt3-casei", "name-alt4",
              "name-alt4-casei", "no-match-common", "no-match-really-common",
              "the-lower", "the-casei", "everything-greedy", "letters",
              "letters-upper", "words", "before-holmes", "before-after-holmes",
              "holmes-cochar-watson", "holmes-coword-watson", "quotes",
              "line-boundary-sherlock-holmes", "word-ending-n",
              "repeated-class-negation", "ing-suffix", "ing-suffix-limited-space"):
        rebar(f"imported/sherlock/{n}", name=f"sherlock-{n}")
    # leipzig: without the rows whose pattern sherlock has already.
    for n in ("twain", "twain-insensitive", "shing", "huck-saw", "word-ending-nn",
              "tom-sawyer-huckle-finn", "tom-sawyer-huckle-fin-insensitive",
              "tom-sawyer-huckle-fin-prefix-short", "tom-sawyer-huckle-fin-prefix-long",
              "tom-river", "awyer-inn", "non-ascii-alternate", "math-symbols",
              "bounded-strings-ending-z"):
        rebar(f"imported/leipzig/{n}", name=f"leipzig-{n}")
    for n in ("email", "uri", "ip"):
        rebar(f"imported/mariomka/{n}", name=f"mariomka-{n}")
    # regex-redux is a program; these are three of its steps, on its input
    # with the headers and line feeds gone (its first step).
    fasta = rebar_hay({"path": "imported/regex-redux-100000.fasta"})
    dna = re.sub(rb">.*\n|\n", b"", fasta)
    for name, verb, p, hay in (
            ("clean", "replace", r">[^\n]*\n|\n", fasta),
            ("variant", "count", r"agg[act]taaa|ttta[agt]cct", dna),
            ("variant-class", "count", r"[cgt]gggtaaa|tttaccc[acg]", dna),
            ("subst-tha", "replace", r"tHa[Nt]", dna)):
        add(f"rebar-imported/regex-redux-{name}", verb, p, hay,
            note="a step of rebar imported/regex-redux")

    rebar("wild/bibleref/long", name="bibleref-long")
    rebar("wild/bibleref/short", name="bibleref-short")
    rebar("wild/caddy/caddy", name="caddy")
    rebar("wild/caddy/caddy", name="caddy-captures", verb="captures")
    rebar("wild/dot-star-capture/rust-src-tools", name="dot-star-capture")
    # Without (?x): fancy-regex counts the blanks in its classes.
    rebar("wild/grapheme/source-code", name="grapheme", lines=20_000,
          pattern=re.sub(r"\(\?x\)|\s", "", rebar_pattern({"path": "wild/grapheme.txt"})),
          pf={"pcre2": r"\X", "oniguruma": r"\X"},
          skip={"ember": r"no \p{gcb=...} property"})
    keywords = rebar_pattern(rebar_def("wild/ruff/whitespace-around-keywords")["regex"])
    # ASCII here: the rows measure the shape, the source is ASCII but for names.
    for n, p in (("whitespace-around-keywords", keywords),
                 ("unnecessary-coding-comment", r"(?m)^[ \t\f]*#.*?coding[:=][ \t]*utf-?8"),
                 ("string-quote-prefix", r"""(?mi)^[urb]*['"](?P<raw>.*)['"]$"""),
                 ("space-around-operator", r"[^,\s]([ \t]*)(?:[-+*/|!<=>%&^]+|:=)([ \t]*)"),
                 ("shebang", r"(?m)^(?P<spaces>[ \t]*)#!(?P<directive>.*)")):
        rebar(f"wild/ruff/{n}", name=f"ruff-{n}", pattern=p, lines=CPYTHON_LINES,
              unicode=False)
    for n in ("original-unix", "both-slashes", "both-alternate"):
        rebar(f"wild/rustsec-cargo-audit/{n}", name=f"cargo-audit-{n}")
    rebar("wild/url/search", name="url", lines=20_000)

    rebar("captures/contiguous-letters")
    rebar("folly/awyer-inn-busted")
    rebar("folly/literal-never-match-frequent")
    rebar("folly/literal-never-match-tricksy")
    rebar("grep/long-words-ascii", pattern=r"\b\w{25,}\b")
    rebar("imported/lh3lh3-reb/uri-or-email", group="x", lines=50_000,
          pattern=r"([a-zA-Z][a-zA-Z0-9]*)://([^ /\n]+)(/[^ \n]*)?|([^ @\n]+)@([^ @\n]+)")
    rebar("imported/lh3lh3-reb/date", group="x", lines=50_000)
    rebar("opt/accelerate/non-dna")
    rebar("opt/backtrack/words-english")
    rebar("opt/fixed-length/too-small-ascii")
    rebar("opt/fixed-length/too-big-ascii")
    rebar("opt/fixed-length/go33484-1")
    rebar("opt/onepass/fn-predicate",
          pattern=r"(?m)^[ \t]*fn\s+(is_([^\(\n]+))\(([^)\n]+)\) -> bool \{$")
    rebar("opt/onepass/first-three-words-english", pattern=r"(?m)^ *(\w+) +(\w+) +(\w+)")
    rebar("opt/onepass/word-boundary-english", pattern=r"(?m)^(\S{8})(\S)\b")
    rebar("opt/prefilter/rust-functions")
    rebar("opt/reverse-anchored/word-end")
    rebar("opt/reverse-inner/email")
    rebar("opt/reverse-inner/no-quadratic-backward")
    rebar("opt/reverse-inner/no-quadratic-forward")
    rebar("opt/reverse-suffix/no-quadratic")
    rebar("reported/i1095-word-repetition/ascii-search")
    rebar("reported/i13-subset-regex/big-ascii")
    rebar("reported/i13-subset-regex/huge-ascii")
    rebar("reported/i13-subset-regex/huge-ascii-nosuffixlit")
    rebar("reported/i787-keywords/ascii")
    rebar("slow/quadratic-regex-2x")
    rebar("unicode/codepoints/any-one")
    # Only codepoints Python knows: engines carry Unicode 15, 16 or 17, and a
    # count over the newest letters would test the version of their tables.
    known = "".join(c for c in map(chr, range(0x110000)) if unicodedata.category(c) not in ("Cn", "Cs"))
    rebar("unicode/codepoints/letters-one", hay=known.encode())
    rebar("unicode/codepoints/contiguous-greek", hay=known.encode())
    rebar("unicode/overlapping-words/ascii")
    rebar("unicode/overlapping-words/russian")
    rebar("unicode/word/around-holmes-russian")
    for n in ("literal", "not-literal", "match-class", "match-class-in-range",
              "match-class-unicode", "anchored-literal-short-non-match",
              "anchored-literal-long-non-match", "anchored-literal-short-match",
              "one-pass-short", "one-pass-short-not", "one-pass-long-prefix",
              "long-needle1", "easy0-32", "easy0-1k", "easy1-32", "easy1-1k",
              "medium-1k", "hard-32", "hard-1k"):
        rebar(f"imported/rsc/{n}", group="x")


# ---------------------------------------------------------------------------
# bench/bench.mojo: its patterns and inputs, helpers ported one to one
# ---------------------------------------------------------------------------


def make_lines(n):
    return "\n".join(f"line {i} some text here" for i in range(n))


def lcg_prose(n):
    out, x = bytearray(), 12345
    while len(out) < n:
        x = (x * 6364136223846793005 + 1442695040888963407) & (2**64 - 1)
        r = (x >> 33) % 40
        out.append(97 + r if r < 26 else 32 if r < 30 else 65 + r - 30 if r < 33
                   else 48 + r - 33 if r < 36 else (44, 46, 10, 95)[r - 36])
    return bytes(out)


def fill(filler: str, n: int) -> str:
    return filler * n


EMAIL = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
ALT32 = ("cat|cow|dog|doe|bat|bit|fig|fin|gum|gas|hen|hex|jam|jab|kit|keg"
         "|lap|lab|mop|mob|net|nap|owl|oak|pin|pit|rat|rib|sun|sit|tap|[0-9]{3}")


def bench_cases():
    e_filler = "the everyday sentence keeps several e letters here "
    crlf = "\r\n".join(["Content-Type: text/html\r\nX-Id: 17\r\nContent-Length: 5120"] * 30)
    rows = [
        # (BenchId, verb, pattern, input)
        ("static_dfa_literal_match", "fullmatch", "abcdefghij", "abcdefghij"),
        ("static_dfa_char_class_26", "fullmatch", "[a-z]+", "abcdefghijklmnopqrstuvwxyz"),
        ("static_dfa_alternation_8", "fullmatch",
         "cat|dog|bird|fish|frog|snake|mouse|horse", "horse"),
        ("static_dfa_quantifier_bounded", "fullmatch", "[a-z]{5,10}[0-9]{3,5}", "abcdefg1234"),
        ("static_capture_email", "captures", r"(\w+)@(\w+)\.(\w+)", "user@example.com"),
        ("static_nested_groups", "captures", r"((\w+)(-(\w+))*)@(\w+)", "foo-bar-baz@host"),
        ("capture_search_miss_100KB", "search", r"(\w+)@(\w+)\.com",
         "user@example.org x.com " * (100 * 1024 // 23)),
        ("reverse_suffix_search_64KB", "search", r"\w+\.txt",
         "log.tx err.txx data.ttx x.t wo.rd " * (64 * 1024 // 34)),
        ("reverse_inner_search_64KB", "search", r"[a-z]+://[^ ]+",
         "svc: api / level: info /x msg: ok :/ trace: nine " * (64 * 1024 // 49)),
        ("onepass_match_kv", "fullmatch", r"(?:([a-z])|(\d)|[=;&])+",
         "host=db01&port=5432&user=admin&retry=55&"),
        ("static_greedy_tag", "captures", "<(.+)>", "<a>hello</a>"),
        ("static_lazy_tag", "captures", "<(.+?)>", "<a>hello</a>"),
        ("static_search_short_11B", "search", "world", "hello world"),
        ("static_search_long_20KB", "search", "needle", "a" * 10000 + "needle" + "b" * 10000),
        ("static_search_miss_10KB", "search", "zzzzz", "a" * 10000),
        ("static_search_date_capture", "captures", r"(\d{4})-(\d{2})-(\d{2})",
         "x" * 200 + "2026-03-21" + "y" * 200),
        ("static_findall_numbers", "spans", "[0-9]+",
         "abc 12 def 345 ghi 6789 jkl 0 mno 42 pqr 100"),
        ("static_replace_numbers", "replace", "[0-9]+",
         "abc 12 def 345 ghi 6789 jkl 0 mno 42 pqr 100"),
        ("static_split_delimiters", "split", r"[,;\s]+",
         "one, two; three  four,five;six seven , eight"),
        ("static_dotstar_search_1K", "search", ".*x", "a" * 1000 + "x" + "bbb"),
        ("static_ignorecase_search_2KB", "search", "(?i)error",
         fill(e_filler, 40) + "an ERRor appeared"),
        ("static_teddy_prefix_search_2KB", "search", r"(?:GET|POST|PUT) /\w+",
         fill("ts=12 host=web01 status=200 bytes=512 ref=none agent=x ", 35) + "POST /submit"),
        ("static_url_search_2KB", "search", r"[a-z]+://[a-z.]+",
         fill("svc: api level: info msg: ok elapsed: three trace: nine ", 35)
         + "see http://example.com now"),
        ("static_ignorecase_alternation_2KB", "search", "(?i)(?:error|warning|fatal)",
         fill(e_filler, 40) + "then a FATAL crash"),
        ("pathological_pike_search_miss_600B", "search", "(a+)+b", "a" * 600),
        ("lf_dfa_lazy_findall_64KB", "spans", "<.*?>", " text ".join(["<tag>"] * (64 * 1024 // 14))),
        ("word_boundary_findall_64KB", "spans", r"\b\w+\b", lcg_prose(64 * 1024)),
        ("static_realworld_email", "fullmatch", EMAIL, "john.doe+test@example.co.uk"),
        ("static_email_search_2KB", "search", EMAIL,
         make_lines(80) + " contact us at first.last@example.com today"),
        ("static_realworld_log_parse", "captures",
         r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) \[(\w+)\] (.*)",
         "2026-03-21 14:30:05 [ERROR] Connection timeout after 30s"),
        ("static_realworld_csv_fields", "spans", "[^,]+",
         "field1,field2,field3,field4,field5,field6,field7,field8"),
        ("anchor_word_boundary", "search", r"\bworld\b", "say hello world today"),
        ("multiline_bol_findall_100_lines", "spans", r"(?m)^\w+", make_lines(100)),
        ("alternation_16", "fullmatch",
         "alpha|beta|gamma|delta|epsilon|zeta|eta|theta"
         "|iota|kappa|lambda|mu|nu|xi|omicron|pi", "pi"),
        ("sheng64_alt_32_search_2KB", "search", ALT32, make_lines(80) + " tap"),
        ("findall_500_dot_matches", "count", ".", "a" * 500),
        ("split_100_parts", "split", "[,;|]+", ",".join(["word"] * 100)),
        ("realworld_url_parse", "captures", r"(https?|ftp)://([^/\s]+)(/[^\s]*)?",
         "https://www.example.com/path/to/page?q=1&r=2"),
        ("realworld_semver", "captures", r"(\d+)\.(\d+)\.(\d+)(?:-(\w+(?:\.\w+)*))?",
         "12.34.56-beta.1"),
        ("realworld_key_value_findall", "count_captures", r"(\w+)=(\S+)",
         "host=localhost port=5432 db=mydb user=admin timeout=30"),
        ("realworld_html_tag_findall", "count_captures", r"<(\w+)[^>]*>",
         "<html><head><title>Test</title></head><body><div"
         ' class="x"><p>Hello</p><a href="#">Link</a></div></body></html>'),
        ("realworld_ws_normalize", "replace", r"\s+", "hello   world\t\tfoo  bar\n\nbaz   qux"),
        ("realworld_log_search_1000_lines", "search", r"\[ERROR\].*",
         "\n".join("2026-03-21 14:30:05 [ERROR] Something broke" if i == 750
                   else f"2026-03-21 14:30:05 [INFO] All good line {i}"
                   for i in range(1000))),
        ("crlf_headers_finditer_2KB", "count_captures", r"(?mR)^([\w-]+): (.*)$", crlf),
        ("memo_ambiguous_plus_miss_1500", "search", "(a|aa)+b", "a" * 1500 + "c"),
    ]
    for name, verb, p, hay in rows:
        kw = {}
        if name.startswith("crlf"):
            # `.` must not take the \r, and $ holds before it.
            other = r"(?m)^([\w-]+): ([^\r\n]*)(?:\r?$)"
            kw = {"pf": {e: other for e in NO_CRLF_FLAG}}
        add(f"bench/{name}", verb, p, hay, note="bench/bench.mojo", **kw)
    hard = [
        ("static_backref", "fullmatch", r"(\w+)\s\1", "hello hello"),
        ("static_html_tag", "fullmatch", r"<([a-z]+)>[^<]*</\1>", "<div>content</div>"),
        ("static_lookahead_positive", "search", r"\w+(?=@)", "user@host"),
        ("neg_lookbehind", "search", r"(?<!\d)\w+", "hello world"),
        ("password_validation_lookahead", "fullmatch",
         r"(?=.*[a-z])(?=.*[A-Z])(?=.*\d).{8,}", "MyP4ssw0rd"),
        ("counted_repeat_search_2KB", "search", r"(?=[a-z])([a-z]{3,7})\d",
         " ".join(f"code{i % 10} and more words" if i in (59, 74, 89)
                  else "plain words here again" for i in range(90))),
        ("atomic_group_search_2KB", "search", r"(?>[a-z]+)[0-9]",
         " ".join(["plain words"] * 170) + " code7"),
        ("lookahead_scan_miss_5KB", "search", r"(?=.*x)a", "a" * 5000 + "\nx"),
    ]
    for name, verb, p, hay in hard:
        add(f"hard/{name}", verb, p, hay, note="bench/bench.mojo")


# ---------------------------------------------------------------------------
# Hold-out: written for the arena, before any of it was timed
# ---------------------------------------------------------------------------

K4, K256 = 4096, 256 * 1024
WORDS = ("the of and to in is that it was for on are as with his they at be this have "
         "from or one had by word but not what all were we when your can said there use "
         "an each which she do how their if will up other about out many then them these "
         "so some her would make like him into time has look two more write go see number "
         "no way could people my than first water been call who oil its now find long down "
         "day did get come made may part over new sound take only little work know place "
         "year live me back give most very after thing our just name good sentence man "
         "think say great where help through much before line right too mean old any same "
         "tell boy follow came want show also around form three small set put end does "
         "another well large must big even such because turn here why ask went men read "
         "need land different home us move try kind hand picture again change off play "
         "spell air away animal house point page letter mother answer found study still "
         "learn should world high every near add food between own below country plant last "
         "school father keep tree never start city earth eye light thought head under "
         "story saw left few while along might close something seem next hard open example "
         "begin life always those both paper together got group often run").split()


def rng(tag):
    return random.Random("arena " + tag)


def grow(size: int, unit) -> str:
    """Pieces from `unit()` until `size` bytes, cut at the last whole piece."""
    out, n = [], 0
    while True:
        s = unit()
        n += len(s.encode())
        if n > size and out:
            return "".join(out)
        out.append(s)


def prose(size, tag="prose"):
    r = rng(tag)

    def sentence():
        ws = [r.choice(WORDS) for _ in range(r.randint(5, 14))]
        return " ".join(ws).capitalize() + r.choice([". ", ". ", "? ", ",\n", ".\n"])

    return grow(size, sentence)


def ident(r):
    return "_".join(r.choice(WORDS) for _ in range(r.randint(1, 3)))


def ip(r):
    return ".".join(str(r.randint(1, 254)) for _ in range(4))


def access_log(size, tag="access"):
    r = rng(tag)

    def line():
        return (f'{ip(r)} - {r.choice(["-", "frank", "alice"])} '
                f'[{r.randint(1, 28):02}/Oct/2025:{r.randint(0, 23):02}:'
                f'{r.randint(0, 59):02}:{r.randint(0, 59):02} +0000] '
                f'"{r.choice(["GET", "GET", "POST", "PUT"])} /{ident(r)}/{r.randint(1, 9999)}'
                f'{r.choice(["", "?q=" + ident(r)])} HTTP/1.{r.randint(0, 1)}" '
                f'{r.choice([200, 200, 200, 304, 404, 500])} {r.choice(["-", r.randint(20, 90000)])} '
                f'"{r.choice(["-", "https://example.com/" + ident(r)])}" '
                f'"Mozilla/5.0 (X11; Linux x86_64) Gecko/{r.randint(100, 999)}"\n')

    return grow(size, line)


def syslog(size, tag="syslog"):
    r = rng(tag)

    def line():
        pid = f"[{r.randint(100, 32000)}]" if r.random() < .8 else ""
        return (f'{r.choice(["Jan", "Feb", "Oct"])} {r.randint(1, 28):2} '
                f'{r.randint(0, 23):02}:{r.randint(0, 59):02}:{r.randint(0, 59):02} '
                f'web-{r.randint(1, 20):02} {r.choice(["sshd", "cron", "kernel", "nginx/worker"])}'
                f'{pid}: {" ".join(r.choice(WORDS) for _ in range(r.randint(4, 12)))}\n')

    return grow(size, line)


def logfmt(size, tag="logfmt"):
    r = rng(tag)

    def line():
        return (f'ts=2025-10-{r.randint(1, 28):02}T{r.randint(0, 23):02}:00:{r.randint(0, 59):02}Z '
                f'level={r.choice(["info", "warn", "error"])} msg="{r.choice(WORDS)} '
                f'{r.choice(WORDS)} {r.choice(WORDS)}" user_id={r.randint(1, 99999)} '
                f'path=/{ident(r)} dur={r.random() * 100:.3f}ms\n')

    return grow(size, line)


def c_code(size, tag="c", comments=True):
    r = rng(tag)

    def item():
        k = r.random()
        if comments and k < .15:
            return f'/* {" ".join(r.choice(WORDS) for _ in range(r.randint(3, 30)))} */\n'
        if comments and k < .2:
            body = "\n * ".join(" ".join(r.choice(WORDS) for _ in range(8)) for _ in range(4))
            return f"/**\n * {body}\n */\n"
        if k < .3:
            return f'static int {ident(r)}(char *{r.choice(WORDS)}, int n) {{\n'
        if k < .4:
            return "}\n\n"
        return (f'    {ident(r)} = {ident(r)}({r.choice(WORDS)} * {r.randint(1, 99)} / '
                f'{r.randint(1, 9)}, *{r.choice(WORDS)}, "{r.choice(WORDS)}\\n");\n')

    return grow(size, item)


def json_text(size, tag="json"):
    r = rng(tag)

    def item():
        return (f'{{"id": {r.randint(1, 10**6)}, "name": "{r.choice(WORDS)} \\"{r.choice(WORDS)}\\"", '
                f'"score": {r.uniform(-50, 50):.4f}, "tags": ["{r.choice(WORDS)}", "a\\\\b"], '
                f'"ratio": {r.random() * 1e-5:.3e}, "ok": {r.choice(["true", "false", "null"])}}},\n')

    return grow(size, item)


def html(size, tag="html"):
    r = rng(tag)

    def item():
        t = r.choice(["div", "p", "span", "li", "h2", "td"])
        attr = r.choice(["", "", f' class="{r.choice(WORDS)}"', f' id="{ident(r)}" data-n="{r.randint(1, 99)}"'])
        text = " ".join(r.choice(WORDS) for _ in range(r.randint(3, 20)))
        link = f' <a href="https://example.com/{ident(r)}?p={r.randint(1, 99)}">{r.choice(WORDS)}</a>' \
            if r.random() < .3 else ""
        return f"<{t}{attr}>{text}{link}</{t}>\n"

    return grow(size, item)


def hexes(size, n, tag):
    r = rng(tag)
    return grow(size, lambda: "".join(r.choice("0123456789abcdef") for _ in range(n)) + " ")


COMMON_PREFIX = (
    "inter interact interactive interaction intercept intercom interest interested "
    "interface interfere interim interior interlock intermediate internal international "
    "internet interpolate interpret interpreter interrupt intersect interval intervene "
    "interview con concat concept concern concert conclude concrete concurrent condition "
    "conduct config configure confirm conflict connect connection connector conscious "
    "consent consider console constant constraint construct consult consume container "
    "context continue contract contrast control convert prefix prepare present preserve "
    "press pressure pretend prevent preview previous").split()

URL = r"""https?://[^\s/$.?#"<>][^\s"<>]*"""
IPV4 = r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
IPV6 = r"(?i)\b(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}\b"
ISO = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})"
MAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
SEMVER = (r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
          r"(?:-((?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*)"
          r"(?:\.(?:0|[1-9]\d*|\d*[a-zA-Z-][0-9a-zA-Z-]*))*))?"
          r"(?:\+([0-9a-zA-Z-]+(?:\.[0-9a-zA-Z-]+)*))?$")
ACCESS = (r'(?m)^(\S+) (\S+) (\S+) \[([^\]\n]+)\] "([A-Z]+) ([^ "\n]+) (HTTP/[0-9.]+)" '
          r'(\d{3}) (\d+|-) "([^"\n]*)" "([^"\n]*)"$')
SYSLOG = (r"(?m)^(\w{3}) +(\d{1,2}) (\d\d:\d\d:\d\d) (\S+) ([\w./-]+)(?:\[(\d+)\])?: (.*)$")
KV = r'([A-Za-z_]\w*)=("[^"\n]*"|\S+)'
QUOTED = r'"(?:[^"\\]|\\.)*"'
COMMENT = r"(?s)/\*.*?\*/"
TAG = r"</?([a-zA-Z][a-zA-Z0-9]*)(?:\s+[^<>]*)?>"
REQUEST = r"^(GET|POST|PUT|DELETE|HEAD|PATCH|OPTIONS) (\S+) HTTP/(\d)\.(\d)$"
NUMBER = r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?"
FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?"
COLOR = r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b"
CARD = r"\b(?:\d{4}[- ]?){3}\d{4}\b"
SQL = r"(?i)\b(?:select|insert|update|delete|from|where|join|order by|group by)\b"
CSV = r'(?m)(?:^|,)(?:"([^"\n]*)"|([^,"\n]*))'
TRIM = r"^\s+|\s+$"


def holdout_cases():
    def h(name, verb, p, hay, **kw):
        add("holdout/" + name, verb, p, hay, **kw)

    text4, text256 = prose(K4), prose(K256)

    one = access_log(400, "one").splitlines()[0]
    h("access-log-one-line", "captures", ACCESS, one)
    h("access-log-one-line-near-miss", "is_match", ACCESS, one[:-1])
    h("access-log-256k", "count_captures", ACCESS, access_log(K256))
    h("access-log-in-prose-miss", "is_match", ACCESS, text256)
    h("syslog-4k", "count_captures", SYSLOG, syslog(K4))
    h("syslog-near-miss-256k", "count", SYSLOG, syslog(K256).replace(": ", " : "))

    r = rng("nets")
    h("ipv4-short", "fullmatch", IPV4, "203.0.113.254")
    h("ipv4-log-256k", "count", IPV4, access_log(K256))
    h("ipv4-near-miss-256k", "count", IPV4, grow(
        K256, lambda: r.choice(["1.2.3 ", "10.20.300.4 ", "999.1.1.1x ", "v1.2.3.4a ", "1.2.3.4567 "])))
    h("ipv6-short", "is_match", IPV6, "addr 2001:0db8:85a3:0000:0000:8a2e:0370:7334 up")
    h("ipv6-near-miss-256k", "is_match", IPV6, grow(
        K256, lambda: ":".join(f"{r.randint(0, 255):02x}" for _ in range(6)) + r.choice([" ", " 12:30:45 "])))

    h("iso-datetime-short", "fullmatch", ISO, "2025-10-31T23:59:59.123+01:00")
    h("iso-datetime-dense-4k", "spans", ISO, grow(
        K4, lambda: f"2025-{r.randint(1, 12):02}-{r.randint(1, 28):02}T{r.randint(0, 23):02}:00:59Z "))
    h("iso-datetime-near-miss-256k", "search", ISO, grow(
        K256, lambda: f"2025-{r.randint(1, 12):02}-{r.randint(1, 28):02} {r.randint(0, 23):02}:00:59 "))

    h("url-html-256k", "spans", URL, html(K256))
    h("url-near-miss-4k", "search", URL, "see http or https: and http:/x, https//y " * 100)
    h("email-short", "search", MAIL, "To: Jane <jane.doe@mail.example.org>")
    h("email-at-end-256k", "search", MAIL, text256 + " jane.doe@mail.example.org")
    h("email-near-miss-256k", "search", MAIL, "mention @someone or a@b or x@localhost here " * 5957)
    h("uuid-short", "fullmatch", UUID, "123e4567-e89b-12d3-a456-426614174000")
    h("uuid-at-end-256k", "search", UUID,
      hexes(K256, 40, "sha") + "123e4567-e89b-12d3-a456-426614174000")
    h("uuid-near-miss-4k", "search", UUID, "123e4567-e89b-12d3-a456-42661417400 " * 113)
    h("semver-5b", "captures", SEMVER, "1.2.3")
    h("semver-long", "captures", SEMVER, "10.20.30-alpha.7.x-y-z.92+build.5114f85")
    h("semver-miss", "is_match", SEMVER, "1.2.3-beta.01")

    h("quoted-json-256k", "spans", QUOTED, json_text(K256))
    h("quoted-one-long-4k", "spans", QUOTED, '"' + "a\\\"bc def " * 400 + '"')
    h("quoted-unterminated-4k", "search", QUOTED, '"' + "abc def \\\" ghi " * 290)
    h("c-comment-256k", "spans", COMMENT, c_code(K256))
    h("c-comment-strip-4k", "replace", COMMENT, c_code(K4))
    h("c-comment-near-miss-256k", "search", COMMENT, c_code(K256, "nc", comments=False))
    h("c-comment-unclosed-4k", "count", COMMENT, "/* a * b / c " * 315)

    row = '1997,Ford,E350,"ac, abs, moon",3000.00\n1999,Chevy,"Venture ""X""",,4900.00\n'
    h("csv-fields-one-row", "count_captures", CSV, row.splitlines()[0])
    h("csv-fields-256k", "count_captures", CSV, row.replace('""', "") * 3400 + "a,b")

    h("html-tags-256k", "count_captures", TAG, html(K256))
    h("html-tags-near-miss-256k", "count", TAG, "if a < b and c<4 or <-x then d <= e " * 7280)
    h("http-request-line", "captures", REQUEST, "GET /api/v1/users/42?full=1 HTTP/1.1")
    h("http-request-line-near-miss", "is_match", REQUEST, "GET /api/v1/users/42?full=1 HTTP/1.x")

    h("json-number-short", "fullmatch", NUMBER, "-12.50e+3")
    h("json-number-4k", "count", NUMBER, json_text(K4))
    h("json-number-none-256k", "search", NUMBER, text256)
    h("float-dense-4k", "spans", FLOAT, grow(K4, lambda: f"{r.uniform(-9, 9):.5f},"))
    h("float-near-miss-256k", "count", FLOAT, grow(K256, lambda: f"{r.randint(-10**6, 10**6)}, "))
    h("logfmt-one-line", "count_captures", KV, logfmt(200, "one").strip())
    h("logfmt-256k", "count_captures", KV, logfmt(K256))
    h("logfmt-none-256k", "count_captures", KV, text256)
    h("hex-color-16b", "search", COLOR, "color: #1a2B3c;")
    css = grow(K256, lambda: f".{r.choice(WORDS)} {{ color: #{r.randrange(16**6):06x}; "
                             f"margin: {r.randint(0, 9)}px }}\n#{r.choice(WORDS)} {{}}\n")
    h("hex-color-css-256k", "count", COLOR, css)
    h("card-like-4k", "spans", CARD, grow(
        K4, lambda: r.choice(["order 4111-1111-1111-1111 ok ", "id 4111 1111 1111 111 no ",
                              "n 41111111111111112 no "])))
    h("card-near-miss-256k", "count", CARD, grow(K256, lambda: str(r.randrange(10**14)) + " "))

    alt = "|".join(COMMON_PREFIX)
    mixed = grow(K256, lambda: r.choice(WORDS + COMMON_PREFIX[::4]) + " ")
    h("words-common-prefix-256k", "count", alt, mixed)
    h("words-common-prefix-bounded-256k", "count", rf"\b(?:{alt})\b", mixed)
    h("words-common-prefix-dense-256k", "count", alt, grow(
        K256, lambda: r.choice(["inte conn", "contra", "pretty int", "interne con-", "prese"]) + " "))
    h("words-common-prefix-near-miss-256k", "count", alt, grow(
        K256, lambda: r.choice(["inte", "intre", "co", "cno", "prefi", "pres", "previe", "preten"]) + " "))
    h("sql-keywords-casei-4k", "count", SQL, grow(
        K4, lambda: f"SELECT {ident(r)} From {ident(r)} where x = {r.randint(1, 99)} ORDER BY y;\n"))
    h("sql-keywords-casei-prose-256k", "count", SQL, text256)
    h("capitalized-words-256k", "count", r"\b[A-Z][a-z]+\b", text256)
    h("words-ending-ing-bounded-256k", "count", r"\b\w+ing\b", text256)
    h("ini-lines-4k", "count", r"(?m)^[^#=\n]+=.*$", grow(
        K4, lambda: r.choice(["# a comment = no\n", f"{ident(r)} = {r.randint(1, 99)}\n", "\n"])))
    h("error-lines-256k", "spans", r"(?m)^ERROR.*$", grow(
        K256, lambda: r.choice(["INFO", "INFO", "INFO", "DEBUG ERROR", "ERROR"]) + f" {ident(r)} {ident(r)}\n"))
    h("trailing-blanks-4k", "replace", r"(?m)[ \t]+$", prose(K4).replace(". ", ".  \n"))

    # Unicode
    ru = grow(K256, lambda: r.choice(
        ["Анна Каренина ", "пошла домой ", "Пётр Ильич Чайковский ", "и ещё раз, ", "привет! "]))
    zh = grow(K256, lambda: r.choice(["今天天气很好，", "我们去公园。", "Hello 世界 ", "2025年10月", "你好！"]))
    h("names-cyrillic-256k", "spans", r"\p{Lu}\p{Ll}+(?:[ -]\p{Lu}\p{Ll}+)+", ru, unicode=True)
    h("words-cyrillic-range-256k", "count", "[а-яё]+", ru, unicode=True)
    h("hello-cyrillic-casei-4k", "count", "(?i)ПРИВЕТ", ru[:2000], unicode=True)
    h("han-runs-256k", "spans", r"\p{Han}+", zh, unicode=True)
    h("han-runs-ascii-miss-256k", "is_match", r"\p{Han}+", text256, unicode=True)
    h("any-char-unicode-4k", "count", ".", zh[:1300], unicode=True)

    # Literals at the end, in the middle, or nowhere
    code = c_code(K256)
    h("calls-256k", "count", r"\w+(?:\.\w+)*\(", code)
    h("calls-near-miss-256k", "count", r"\w+(?:\.\w+)*\(", text256)
    h("arrow-256k", "spans", r"\S+ -> \S+", text256.replace(" there ", " -> "))
    h("arrow-near-miss-256k", "search", r"\S+ -> \S+", "a - > b -> \n c ->d " * 13000)
    h("ing-prose-256k", "count", "[a-z]+ing", text256)
    h("number-country-256k", "count", "[0-9]+-[A-Z]{2}", grow(
        K256, lambda: r.choice(["12-AB ", "2025-10-31 ", "x-Y ", "77-Zz ", "1234567 "])))
    h("postal-code-near-miss-256k", "count", "[A-Z][0-9][A-Z] ?[0-9][A-Z][0-9]", grow(
        K256, lambda: r.choice(["K1A 0C ", "K1A 0BB ", "A1 B2 C3 ", "X9XX9X "])))
    h("not-lower-4k", "count", "[^a-z ]", text4)

    # Short inputs, everyday checks
    h("digits-10b", "fullmatch", r"\d+", "4815162342")
    h("digits-10b-miss", "fullmatch", r"\d+", "481516234x")
    h("username-11b", "fullmatch", "[a-z0-9_-]{3,16}", "jane-doe_42")
    h("literal-16b", "is_match", "abc", "xxabxxabcxxabxxx")
    h("literal-16b-miss", "is_match", "abc", "xxabxxabxxabxxbc")
    h("number-in-16b", "search", r"\d+", "item no. 4711 ok")
    h("casei-word-16b", "is_match", "(?i)error", "an Error in here")
    h("alternation-16b", "search", "foo|bar|baz", "some baz in here")
    h("trim-24b", "replace", TRIM, "   some padded text     ")
    h("trim-inner-space-4k", "replace", TRIM, "x" + " " * 4000 + "x")
    h("split-comma-60b", "split", r",\s*", "alpha, beta,gamma,  delta, epsilon,zeta, eta, theta, iota")
    h("split-ws-256k", "split", r"\s+", text256)
    h("word-count-256b", "count", r"\w+", prose(256, "w256"))
    h("version-ua-captures-120b", "captures", r"(Firefox|Chrome|Safari)/(\d+)\.(\d+)",
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36")

    def hard(name, verb, p, hay, **kw):
        add("hard/" + name, verb, p, hay, **kw)

    hard("doubled-word-short", "search", r"\b(\w+)\s+\1\b", "this is is a typo")
    hard("doubled-word-256k", "count", r"\b(\w+)\s+\1\b", text256)
    hard("same-quote-4k", "spans", r"""(["'])(?:\\.|(?!\1).)*\1""",
         """a "quoted 'one' here" and 'the "other" kind' then """ * 80)
    hard("paired-tags-256k", "count", r"<(\w+)[^>]*>[^<]*</\1>", html(K256))
    hard("run-of-four-256k", "count", r"(.)\1{3,}", text256.replace("another", "aaaa====ther"))
    hard("thousands-4k", "replace", r"(?<=\d)(?=(?:\d{3})+(?!\d))",
         grow(K4, lambda: str(r.randrange(10**r.randint(1, 12))) + " "))
    hard("isolated-numbers-256k", "count", r"(?<![\w.])\d+(?![\w.])", json_text(K256))
    hard("price-lookbehind-256k", "count", r"(?<=\$)\d+(?:\.\d\d)?",
         text256.replace(" number ", " $12.50 ").replace(" one ", " 12.50$ "))
    hard("not-followed-by-256k", "count", r"\bth(?!e\b)\w+", text256)
    hard("password-256k-miss", "count", r"(?m)^(?=.*[A-Z])(?=.*\d)(?=.*[^\w\s]).{8,}$", text256)


def rival_cases():
    """Shapes the other engines are built for: short anchored checks (CTRE,
    PCRE2), lazy scans (.NET), one rare byte and long literal scans (Rust,
    Vectorscan), large alternations and Unicode classes (RE#), and patterns
    that only a linear engine survives."""
    def h(name, verb, p, hay, **kw):
        add("holdout/" + name, verb, p, hay, **kw)

    def hard(name, verb, p, hay, **kw):
        add("hard/" + name, verb, p, hay, **kw)

    text = prose(K256, "rivals")
    r = rng("rivals")
    # Checks of one short field, right and wrong
    h("date-10b", "fullmatch", r"\d{4}-\d{2}-\d{2}", "2025-10-31")
    h("date-10b-miss", "fullmatch", r"\d{4}-\d{2}-\d{2}", "31.10.2025")
    h("time-12h-captures", "captures", r"^(0?[1-9]|1[0-2]):([0-5]\d) ?([AaPp][Mm])$", "11:59 pm")
    h("md5-32b", "fullmatch", r"[0-9a-fA-F]{32}", "9e107d9d372bb6826bd81d3542a419d6")
    h("phone-16b", "fullmatch", r"\+?\d{1,3}[-. ]?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}", "+1 (555) 123-4567")
    h("blank-line-0b", "is_match", r"^\s*$", "")
    h("query-params-50b", "count_captures", r"([^?&=]+)=([^&]*)", "?q=regex+engine&page=2&sort=asc&lang=en&utm_source=x")
    # One byte or one literal, dense and rare
    h("byte-miss-1m", "is_match", "~", text * 4)
    h("newlines-256k", "count", r"\n", text)
    h("vowels-256k", "count", "[aeiou]", text)
    h("literal-at-end-1m", "search", "Moriarty", text * 4 + "Moriarty")
    h("lines-256k", "spans", r"(?m)^.*$", text)
    h("fields-256k", "count", r"\S+", text)
    # Lazy loops and templates
    bold = grow(K256, lambda: " ".join(r.choice(WORDS) for _ in range(r.randint(5, 60)))
                + f" <b>{r.choice(WORDS)} <i>{r.choice(WORDS)}</i></b>\n")
    h("bold-lazy-256k", "spans", r"<b>.*?</b>", bold)
    pem = grow(K256, lambda: "-----BEGIN KEY-----\n" + "".join(
        r.choice("ABCDEFGHabcdefgh0123456789+/") for _ in range(1200)) + "\n-----END KEY-----\n" + prose(900, "pem"))
    h("pem-blocks-256k", "spans", r"(?s)-----BEGIN ([A-Z ]+)-----.*?-----END ([A-Z ]+)-----", pem)
    h("template-vars-4k", "replace", r"\{\{\s*(\w+)\s*\}\}", grow(
        K4, lambda: f"{r.choice(WORDS)} {{{{ {r.choice(WORDS)} }}}} {r.choice(WORDS)}, "))
    h("markdown-links-64k", "count_captures", r"\[([^\]\n]+)\]\(([^)\n]+)\)", grow(
        65536, lambda: r.choice(["see [%s](https://example.com/%s) ", "%s [x] (%s) ", "%s and %s, "])
        % (r.choice(WORDS), ident(r))))
    h("anonymize-ips-256k", "replace", r"\b\d{1,3}(?:\.\d{1,3}){3}\b", access_log(K256))
    h("line-or-block-comment-256k", "spans", r"//[^\n]*|/\*[\s\S]*?\*/", c_code(K256))
    # Large alternations and Unicode
    words = [w for w in WORDS if len(w) > 4]
    h("words40-casei-256k", "count", "(?i)" + "|".join(words[:40]), text)
    h("words80-bounded-256k", "count", r"\b(?:" + "|".join(words[:80]) + r")\b", text)
    names = ("Анна Борис Василий Галина Дмитрий Елена Жанна Зинаида Иван Ксения Леонид Мария "
             "Николай Ольга Павел Раиса Сергей Татьяна Ульяна Фёдор").split()
    ru = grow(K256, lambda: r.choice(names) + r.choice([" сказал, что ", " и ", " ушла домой. ", " читает книгу, "])
              + r.choice(["вечером ", "утром ", "снова "]) * r.randint(1, 5))
    h("names20-cyrillic-256k", "count", "|".join(names), ru, unicode=True)
    h("letters-digits-unicode-256k", "count", r"\p{L}+\p{Nd}+", grow(
        K256, lambda: r.choice(["Straße12 ", "déjà vu ", "Ωmega7 ", "дом5 ", "plain ", "x1 ", "42 "])), unicode=True)
    # Only a linear engine, or one that sees the trick, gets through these
    h("backtrack-trap-23b", "is_match", r"^(?:x+x+)+y$", "x" * 22 + "z")
    h("optional-trap-20b", "fullmatch", r"(?:a?){20}a{20}", "a" * 20)

    hard("camel-split-50b", "split", r"(?<=[a-z0-9])(?=[A-Z])", "someLongVariableNameThatHasManyWordsInItForSure1Go")
    hard("csv-lookahead-split-one-row", "split", r""",(?=(?:[^"\n]*"[^"\n]*")*[^"\n]*$)""",
         '1997,Ford,E350,"ac, abs, moon",3000.00,"x,y",,end')
    hard("possessive-strings-256k", "spans", r'"(?:[^"\\]++|\\.)*+"', json_text(K256))
    hard("no-todo-lines-256k", "count", r"(?m)^(?!.*(?:number|picture)).+$", text)


# ---------------------------------------------------------------------------
# Sets
# ---------------------------------------------------------------------------

TEDDY8 = ["cat", "dog", "bird", "fish", "snake", "mouse", "horse", "tiger"]
TEDDY64 = [f"w{i // 10}{i % 10}a" for i in range(64)]
AC256 = [f"k{i:03}z" for i in range(256)]
LOG_PATS = ["ERROR", "WARN", "timeout", r"\d+ms", r"conn=\d+", "retry", "fatal", "GET /[a-z]+"]

MIXED20 = [
    r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[a-z]{2,6}",
    r"https?://[a-z0-9./-]+", r"\d{4}-\d{2}-\d{2}", r"\d{2}:\d{2}:\d{2}", r"[0-9a-f]{8}-[0-9a-f]{4}",
    r"level=(?:warn|error)", r'msg="[^"\n]{0,40}"', r"user_id=\d+", r"dur=\d+\.\d+ms", r"#[0-9a-f]{6}\b",
    r"\$\d+\.\d\d", r"ERROR|FATAL|PANIC", r"[A-Z]{2,}[0-9]{2,}", r"\bpassw(?:or)?d\b", r"/[a-z_]+/[a-z_]+",
    r"-?\d+\.\d+e[-+]\d+", r"</?[a-z]+>", r"(?i)timeout", r"\bv\d+\.\d+\.\d+"]

SIGNATURES = [
    r"Failed password for (?:invalid user )?\S+ from \d+\.\d+\.\d+\.\d+", r"Accepted publickey for \S+",
    r"segfault at [0-9a-f]+ ip [0-9a-f]+", r"Out of memory: Kill(?:ed)? process \d+",
    r"(?i)union\s+select", r"(?i)<script[^>]*>", r"\.\./\.\./", r"/etc/(?:passwd|shadow)", r"cmd\.exe",
    r"(?i)xp_cmdshell", r"\$\{jndi:(?:ldap|rmi)://", r"eval\(base64_decode\(", r"wget http://\S+\.sh",
    r"HTTP/1\.[01]\" 5\d\d", r"connection (?:refused|reset|timed out)", r"TLS handshake error from \S+",
    r"disk (?:full|quota exceeded)", r"panic: runtime error", r"Traceback \(most recent call last\)",
    r"kernel: \[\s*\d+\.\d+\] ", r"level=error", r"status=5\d\d", r"AKIA[0-9A-Z]{16}",
    r"-----BEGIN (?:RSA )?PRIVATE KEY-----", r"ORA-\d{5}", r"deadlock detected", r"sudo: \S+ : TTY",
    r"SYN flood", r"(?i)permission denied", r"rm -rf /"]

ROUTES = [r"^/$", r"^/login$", r"^/api/v1/users$", r"^/api/v1/users/\d+$", r"^/api/v1/users/\d+/posts$",
          r"^/api/v1/users/\d+/posts/\d+$", r"^/api/v1/orders/[0-9a-f-]{36}$", r"^/static/.*\.(?:js|css|png)$",
          r"^/blog/\d{4}/\d{2}/[a-z0-9-]+$", r"^/search\?q=.*$", r"^/health$", r"^/admin(?:/.*)?$"]


def set_haystacks():
    def pad(s, unit, end, tail, n):
        while len(s) < n - 200:
            s += unit
        s += tail
        while len(s) < n:
            s += end
        return s
    filler = "the quick brown fox jumps over hazy rivers and empty plains "
    k16, k64 = 16 * 1024, 64 * 1024
    unit = "[7] cat dog w03a w59a ERROR timeout 12ms conn=9 GET /api retry done\n"
    ac = "k000z k017z k042z k099z k128z k255z filler words here\n"

    def dense(u, n=k16):
        return u * (-(-n // len(u)))
    hit = " cat w17a [42] ERROR 1500ms done\n"
    return {
        "sparse16": pad("", filler, "z", hit, k16), "sparse64": pad("", filler, "z", hit, k64),
        "dense16": dense(unit), "ac_sparse64": pad("", filler, "z", " k000z k017z k128z k255z ", k64),
        "ac_dense16": dense(ac)}


def set_cases():
    hs = set_haystacks()
    note = "bench/bench_set.mojo"
    add_set("sets/teddy8-sparse-16k", "set_count", TEDDY8, hs["sparse16"], note=note)
    add_set("sets/teddy8-dense-16k", "set_count", TEDDY8, hs["dense16"], note=note)
    add_set("sets/teddy64-dense-16k", "set_count", TEDDY64, hs["dense16"], note=note)
    add_set("sets/ac256-sparse-64k", "set_count", AC256, hs["ac_sparse64"], note=note)
    add_set("sets/ac256-dense-16k", "set_count", AC256, hs["ac_dense16"], note=note)
    add_set("sets/log8-sparse-64k", "set_count", LOG_PATS, hs["sparse64"], note=note)
    add_set("sets/log8-dense-16k", "set_count", LOG_PATS, hs["dense16"], note=note)
    r = rng("sets")
    rare = [w + s for w in WORDS for s in ("ish", "ologist", "wards") if len(w) > 3]
    r.shuffle(rare)
    text = prose(K256, "sets")
    common = [w for w in WORDS if len(w) > 4]
    add_set("sets/literals-10-rare-256k", "set_ids", rare[:10], text)
    add_set("sets/literals-50-common-256k", "set_count", common[:50], text)
    planted = text[:60000] + " " + " ".join(rare[:200:9]) + " " + text[60000:]
    add_set("sets/literals-200-rare-256k", "set_ids", rare[:200], planted)
    add_set("sets/literals-200-rare-count-256k", "set_count", rare[:200], planted)
    add_set("sets/literals-250-mixed-256k", "set_count", common[:100] + rare[:150], text)
    log = logfmt(32 * 1024, "set") + access_log(32 * 1024, "set")
    add_set("sets/mixed20-log-64k", "set_ids", MIXED20, log)
    add_set("sets/mixed20-log-count-64k", "set_count", MIXED20, log)
    add_set("sets/mixed20-one-line", "set_ids", MIXED20, logfmt(200, "one").strip())
    logs = syslog(K256, "sig")
    add_set("sets/signatures30-miss-256k", "set_ids", SIGNATURES, logs)
    bad = "".join(l + "\n" + (r.choice([
        "Failed password for invalid user bob from 10.0.0.7", "level=error status=503",
        "GET /../../etc/passwd", "ORA-01017 permission denied"]) + "\n" if i % 9 == 0 else "")
        for i, l in enumerate(logs[:65536].splitlines()))
    add_set("sets/signatures30-hits-64k", "set_count", SIGNATURES, bad)
    add_set("sets/routes12-short", "set_ids", ROUTES, "/api/v1/users/4711/posts/12")
    add_set("sets/routes12-short-miss", "set_ids", ROUTES, "/api/v2/users/4711/posts/12")
    # Vectorscan's home ground: many patterns, few or no hits
    q = rng("big sets")
    ids = sorted({"".join(q.choice("bcdfghklmnprst") + q.choice("aeiou") for _ in range(q.randint(3, 6)))
                  for _ in range(1100)})[:1000]
    add_set("sets/literals-1000-rare-256k", "set_count", ids, planted[:100000] + " " + " ".join(ids[::97]) + planted[100000:])
    add_set("sets/literals-60-casei-256k", "set_ids", ["(?i)" + w for w in rare[:60]], planted)
    rules = [rf"{a} {b}=\d+ {c}" for a in ("alert", "deny", "drop", "quota", "retry")
             for b in ("code", "port", "uid", "size") for c in ("tcp", "udp", "icmp", "from [a-z]+", "at \\S+")]
    add_set("sets/rules100-256k", "set_count", rules, "".join(
        l + (f" {q.choice(['alert', 'deny', 'quota'])} {q.choice(['code', 'port'])}={q.randint(1, 999)} "
             f"{q.choice(['tcp', 'udpx', 'from web', 'at 9'])}" if i % 25 == 0 else "") + "\n"
        for i, l in enumerate(logs.splitlines())))
    add_set("sets/signatures30-one-line", "set_ids", SIGNATURES,
            "Oct 12 07:31:02 web-07 sshd[4711]: Failed password for invalid user bob from 10.0.0.7 port 22 ssh2")
    with open(os.path.join(REBAR, "benchmarks/regexes/wild/noseyparker.txt"), encoding="utf-8") as f:
        nosey = f.read().splitlines()
    add_set("sets/noseyparker96-4m", "set_ids", nosey, rebar_hay(
        {"path": "wild/cpython-226484e4.py", "utf8-lossy": True, "line-end": CPYTHON_LINES}),
        note="rebar curated/13-noseyparker/multi")


# ---------------------------------------------------------------------------


def ensure_rebar(source):
    if not os.path.isdir(REBAR):
        subprocess.run(["git", "clone", source or REBAR_URL, REBAR], check=True)
        subprocess.run(["git", "-C", REBAR, "checkout", "-q", REBAR_REV], check=True)


def ask(engine: str, cases: list[dict]) -> dict[str, str]:
    binary = os.path.join(HERE, "build", "oracle-target", "release", "arena-oracle")
    text = "".join(json.dumps(c) + "\n" for c in cases)
    p = subprocess.run([binary, engine, HERE], input=text, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"oracle {engine} failed ({p.returncode}): {p.stderr[-2000:]}")
    return dict(line.split("\t", 1) for line in p.stdout.splitlines())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rebar-from", help="clone rebar from here instead of GitHub")
    ap.add_argument("--only", default="", help="check only these; writes nothing")
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    ensure_rebar(args.rebar_from)
    subprocess.run(["cargo", "build", "--release", "-j1", "-q"], cwd=ORACLE, check=True,
                   env=dict(os.environ, PCRE2_SYS_STATIC="1",
                            CARGO_TARGET_DIR=os.path.join(HERE, "build", "oracle-target")))
    rebar_cases()
    bench_cases()
    holdout_cases()
    rival_cases()
    set_cases()
    names = [c["name"] for c in CASES]
    assert len(set(names)) == len(names), sorted(n for n in names if names.count(n) > 1)
    cases = [c for c in CASES if args.only in c["name"]]
    rust, pcre2 = ask("rust", cases), ask("pcre2", [c for c in cases if "pcre2" not in c["skip"]])
    bad = 0
    for c in cases:
        name = c["name"]
        a, b = rust.get(name, "error: no line"), pcre2.get(name, "skipped")
        want = FIXED.get(name)
        if a.startswith("error"):
            problem = f"rust: {a}"
        elif want is not None and int(a) != want:
            problem = f"rust {a}, rebar publishes {want}"
        elif b.startswith("error") and want is not None:
            problem = None      # rebar's count is the second opinion
            c["expect"] = int(a)
            if "error 120" in b:
                c["skip"].setdefault("pcre2", "regular expression is too large")
            print(f"note: {name}: {b}; {a} is what rebar publishes")
        elif a != b and name not in DIFFERS:
            problem = f"rust {a}, pcre2 {b}"
        else:
            problem = None
            c["expect"] = int(a)
            if a != b:
                c["skip"].setdefault("pcre2", DIFFERS[name])
        if problem:
            bad += 1
            print(f"{name}: {problem}")
    if bad:
        sys.exit(f"{bad} of {len(cases)} cases have no agreed answer")
    if args.only:
        print(f"{len(cases)} cases agree; nothing written")
        return
    with open(os.path.join(HERE, "cases.jsonl"), "w") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    groups = {}
    for c in CASES:
        groups[c["group"]] = groups.get(c["group"], 0) + 1
    print(f"{len(CASES)} cases:", ", ".join(f"{g} {n}" for g, n in groups.items()))


if __name__ == "__main__":
    main()
