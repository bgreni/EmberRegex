"""Generate emberregex/unicode_tables.mojo from the Unicode Character Database.

The hand-curated table this replaces was wrong in ways that are hard to
notice: `\\p{Lu}` listed 12 ranges where Unicode has ~660, so `\\p{Lu}`
silently failed to match most uppercase letters outside Latin/Greek/
Cyrillic. A partial table is worse than no table, because the failure is
a wrong answer rather than an error.

ONE SOURCE, DELIBERATELY
------------------------
Everything comes from the `regex` PyPI module. The obvious alternative —
categories from CPython's `unicodedata`, scripts from `regex` — was tried
first and is a trap: they are independent copies of the UCD on
independent release cadences. At the time of writing `unicodedata` was
15.1.0 and `regex` was 17.0, differing on 24 ranges of `\\p{L}` alone.
Mixing them puts scripts from one release and categories from another
into the same file, which surfaces much later as a single codepoint
behaving oddly. Using one source makes the skew unrepresentable.

WHAT IS EMITTED
---------------
Every value of General_Category, Script, Script_Extensions and Block and
every binary property the `regex` module knows, under every name and
alias it knows them by, plus this library's own shorthands (`Alnum`
`Word`, which predate the wider data and keep their meaning) and `ASCII`.
Two string literals:

  UNICODE_NAMES   one line per name, sorted: `<ns><loose name>=<off>,<n>`
                  with `ns` one of g (General_Category), s (Script),
                  x (Script_Extensions), b (Block), p (binary property or
                  shorthand), z (sets no `\\p{...}` names, see UCP_WORD),
                  and `off`/`n` in hex: the table is the `n` ranges
                  encoded from byte `off` of UNICODE_DATA.
  UNICODE_DATA    every distinct table, each range as two base-32
                  varints (gap from the previous range's end, then
                  length - 1), 5 bits per character, bit 5 = "more".

A string literal costs a build nothing until `unicode_property` decodes
the one table a pattern names; the `comptime List[Int]` tables this file
used to hold were all evaluated by every build that reached the parser
(~0.2 s), whether or not the pattern named a property.

Usage:
    python3 -m venv .venv && .venv/bin/pip install regex
    .venv/bin/python tools/gen_unicode_tables.py > emberregex/unicode_tables.mojo
    mojo format emberregex/unicode_tables.mojo

Regenerate when bumping the supported Unicode version; the output is
checked in so building emberregex needs neither Python nor `regex`.
The checked-in file is Unicode 17.0 from `regex` 2026.7.19: later
releases of the module carry a later UCD, so pin that version to
reproduce the file byte for byte.
"""

import sys

try:
    import regex
    import regex._regex_core as regex_core
except ImportError:
    sys.exit(
        "this generator needs the `regex` module:\n"
        "    python3 -m venv .venv && .venv/bin/pip install regex\n"
        "    .venv/bin/python tools/gen_unicode_tables.py"
    )

MAX_CP = 0x10FFFF

# Every codepoint as one string, so a property's ranges fall out of a
# single `\p{X}+` scan in C rather than 1.1M Python-level match calls.
# Lone surrogates are legal in a Python str, so the space is contiguous
# and match offsets ARE codepoint values.
ALL_CODEPOINTS = "".join(chr(cp) for cp in range(MAX_CP + 1))

# The one-letter categories are unions of their subcategories; LC is
# Lu | Ll | Lt. Checked against the module's own answer below.
MAJOR = [
    ("L", ["Lu", "Ll", "Lt", "Lm", "Lo"]),
    ("M", ["Mn", "Mc", "Me"]),
    ("N", ["Nd", "Nl", "No"]),
    ("P", ["Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po"]),
    ("S", ["Sm", "Sc", "Sk", "So"]),
    ("Z", ["Zs", "Zl", "Zp"]),
    ("C", ["Cc", "Cf", "Cs", "Co", "Cn"]),
    ("LC", ["Lu", "Ll", "Lt"]),
]

# (namespace, the module's property name). A value's names are every key
# of the module's value dictionary that maps to it.
ENUMERATED = [
    ("g", "GENERALCATEGORY"),
    ("s", "SCRIPT"),
    ("x", "SCRIPTEXTENSIONS"),
    ("b", "BLOCK"),
]

# General_Category spellings that are the `regex` module's own: it reads
# `L&` as L (and has C& M& N& P& S& Z& to match), where Perl, PCRE2 and
# the UCD's notation use `L&` for LC. `L&` is emitted as LC; the others
# are not emitted.
GC_SKIP = {"L&", "C&", "M&", "N&", "P&", "S&", "Z&"}
GC_EXTRA = {"LC": ["L&"]}

# Binary properties of the module that are NOT taken, because this
# library already gives the name another meaning: the module's Alnum /
# Alphanumeric is Alphabetic | Nd and its Word is Alphabetic | M | Nd | Pc |
# Join_Control. (Rust's regex has neither name.)
BINARY_SKIP = {"ALPHANUMERIC", "WORD"}
BINARY_NAME_SKIP = {"ALNUM", "ALPHANUMERIC", "WORD"}

_BINARY_VALUES = set("YES Y NO N TRUE T FALSE F".split())

# `\w` and `\b` under (*UCP), which are Rust's: the module's Word is UTS
# #18's definition, and so is regex-syntax's perl_word table. Emitted under
# a namespace of its own, because `\p{Word}` means something else here.
UCP_WORD = ["Alphabetic", "M", "Nd", "Pc", "Join_Control"]

# One codepoint first assigned in each release, newest last. Used only to
# label the generated file — `regex` does not expose its UCD version.
VERSION_PROBES = [
    ("14.0", 0x0870),   # ARABIC LETTER ALEF WITH ATTACHED FATHA
    ("15.0", 0x1E030),  # MODIFIER LETTER CYRILLIC SMALL A
    ("15.1", 0x2FFC),   # IDEOGRAPHIC DESCRIPTION CHARACTER SUBTRACTION
    ("16.0", 0x105C0),  # TODHRI LETTER A
    ("17.0", 0x11BC0),  # SIDETIC LETTER ALEPH
]


def detect_unicode_version():
    assigned = regex.compile(r"\P{Cn}")
    found = "13.0 or older"
    for name, cp in VERSION_PROBES:
        if assigned.match(chr(cp)):
            found = name
    return found


def ranges_for(prop):
    """Inclusive [lo, hi] runs for a property expression like `\\p{Lu}`.

    `\\p{X}+` over the whole codepoint space yields maximal runs directly,
    so each match span IS a range.
    """
    rx = regex.compile(r"(?:%s)+" % prop)
    return [(m.start(), m.end() - 1) for m in rx.finditer(ALL_CODEPOINTS)]


def normalize(pairs):
    """Sort and coalesce touching/overlapping ranges."""
    if not pairs:
        return []
    pairs = sorted(pairs)
    out = [list(pairs[0])]
    for lo, hi in pairs[1:]:
        if lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(p) for p in out]


def union(*range_lists):
    merged = []
    for r in range_lists:
        merged.extend(r)
    return normalize(merged)


def loose(name):
    """The name as `unicode_property` looks it up (UAX #44 LM3)."""
    return "".join(ch for ch in name if ch not in "_- ").lower()


def values_of(prop):
    """{value id: [names]} of an enumerated property, names as the module
    spells them (upper case, already loose)."""
    _, value_dict = regex_core.PROPERTIES[prop]
    by_id = {}
    for name, vid in value_dict.items():
        by_id.setdefault(vid, []).append(name)
    return by_id


def check_majors_agree(tables):
    """A major category must equal the union of its subcategories.

    Cheap end-to-end check that the sweep did what it claims: if a
    subcategory sweep silently returned nothing, this catches it.
    """
    for major, subs in MAJOR:
        direct = tables[("g", major.lower())]
        built = union(*[tables[("g", s.lower())] for s in subs])
        if direct != built:
            sys.exit(
                f"\\p{{{major}}} ({len(direct)} ranges) does not equal the "
                f"union of {subs} ({len(built)} ranges) — a category sweep "
                f"is wrong."
            )


def collect():
    """{(namespace, loose name): ranges} for everything emitted."""
    tables = {}

    for ns, prop in ENUMERATED:
        for vid, names in sorted(values_of(prop).items()):
            if ns == "g":
                names = [n for n in names if n not in GC_SKIP]
                for extra in GC_EXTRA.get(next(
                        (n for n in names if len(n) <= 2), ""), []):
                    names.append(extra)
            longest = max(names, key=len)
            ranges = normalize(ranges_for(r"\p{%s=%s}" % (prop, longest)))
            for name in names:
                tables[(ns, loose(name))] = ranges
    check_majors_agree(tables)

    by_id = {}
    for name, (pid, value_dict) in regex_core.PROPERTIES.items():
        if set(value_dict) == _BINARY_VALUES:
            by_id.setdefault(pid, []).append(name)
    for pid, names in sorted(by_id.items()):
        if any(n in BINARY_SKIP for n in names):
            continue
        ranges = normalize(ranges_for(r"\p{%s=Yes}" % max(names, key=len)))
        for name in names:
            if name not in BINARY_NAME_SKIP:
                tables[("p", loose(name))] = ranges

    # This library's shorthands (they predate the binary properties and
    # keep their meaning), and ASCII, which is no property of the UCD but a
    # name of Rust's: with it here, `\p{IsASCII}` finds it.
    g = lambda code: tables[("g", code)]
    tables[("p", "ascii")] = [(0, 0x7F)]
    tables[("p", "alnum")] = union(g("l"), g("n"))
    tables[("p", "word")] = union(g("l"), g("n"), g("mn"), [(0x5F, 0x5F)])

    word = union(*[ranges_for(r"\p{%s}" % name) for name in UCP_WORD])
    if word != normalize(ranges_for(r"\p{Word}")):
        sys.exit("the module's Word is not the union of %s" % UCP_WORD)
    tables[("z", "word")] = word
    return tables


B32 = "".join(chr(0x3F + v) for v in range(64))


def varint(x):
    out = ""
    while True:
        v = x & 31
        x >>= 5
        if x:
            out += B32[v | 32]
        else:
            return out + B32[v]


def encode(ranges):
    out = []
    prev_end = -1
    for lo, hi in ranges:
        out.append(varint(lo - prev_end - 1))
        out.append(varint(hi - lo))
        prev_end = hi
    return "".join(out)


def literal(text):
    return '"' + text.replace("\\", "\\\\").replace("\n", "\\n") + '"'


def emit_literal(name, pieces, doc):
    print(f"comptime {name} = (")
    for piece in pieces:
        print("    " + literal(piece))
    print(")")
    print('"""' + doc + '"""')


def main():
    version = detect_unicode_version()
    tables = collect()

    # Distinct tables once each, in first-use order of the sorted names
    # (so aliases share bytes), each starting on its own source line.
    keys = sorted(ns + name for ns, name in tables)
    offsets = {}
    data_pieces = []
    at = 0
    name_lines = []
    for key in keys:
        ranges = tables[(key[0], key[1:])]
        ident = tuple(ranges)
        if ident not in offsets:
            enc = encode(ranges)
            offsets[ident] = at
            for i in range(0, len(enc), 64):
                data_pieces.append(enc[i : i + 64])
            at += len(enc)
        name_lines.append("%s=%x,%x\n" % (key, offsets[ident], len(ranges)))

    print('"""Unicode codepoint ranges for `\\\\p{...}` classes.')
    print()
    print("GENERATED by tools/gen_unicode_tables.py — do not edit by hand.")
    print(f"Unicode {version}, from the `regex` module (version"
          f" {regex.__version__}).")
    print()
    print(f"{len(keys)} names for {len(offsets)} distinct tables. The")
    print("generator describes the two literals; `unicode_property`")
    print("(utf8.mojo) is their only reader. General categories, scripts")
    print("and the rest come from the SAME source on purpose — see the")
    print("generator for why mixing `unicodedata` and `regex` is a trap.")
    print("`Cn` (unassigned) IS included, because Unicode's `C` is defined")
    print("to contain it and omitting it would make `\\\\P{C}` match every")
    print("unassigned codepoint.")
    print('"""')
    print()
    print(f'comptime UNICODE_VERSION = "{version}"')
    print()
    emit_literal(
        "UNICODE_NAMES",
        name_lines,
        "Sorted `<ns><loose name>=<offset>,<ranges>` lines (hex).",
    )
    print()
    emit_literal(
        "UNICODE_DATA",
        data_pieces,
        "Range tables: per range two base-32 varints, gap then length - 1.",
    )


if __name__ == "__main__":
    main()
