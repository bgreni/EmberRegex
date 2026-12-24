r"""Patterns in UTF-8 mode with parts in byte mode, `(?u)a(?-u:\xa9)*`, for
the oracles, and the rule for the matches they may have.

A part in `(?-u:...)` can take one byte of a character, so a match may begin
and end inside one. The rule is Rust's: a match that is not empty may start
at any byte; an empty one inside a character is no match, and nothing of
lower priority that starts there is looked for either. The start the caller
passes is taken as given. Rust has it for text only (`utf8_empty`), where
such patterns cannot be written; its bytes API reports the empty matches
between the bytes of a character. `search` and `matches` apply it to Python's
answers, and tools/rustref to the crate's (mode `m`).

A character is a well-formed sequence. Each byte of any other sequence, cut
short, overlong or stray, stands for itself, and the positions around it are
boundaries.

Some of the parts are written `(?-u)a`, up to the end of their group.
`Pattern(rng)` is a random pattern: `.lib` as the library reads it, `.py` the
same over single bytes for `re.compile`. `text(rng)` is input for it, with
whole, truncated and stray sequences.
"""
import re

ANY = (
    r"(?:[\x00-\x7f]|[\xc2-\xdf][\x80-\xbf]|\xe0[\xa0-\xbf][\x80-\xbf]|[\xe1-\xec\xee\xef][\x80-\xbf]{2}"
    r"|\xed[\x80-\x9f][\x80-\xbf]|\xf0[\x90-\xbf][\x80-\xbf]{2}|[\xf1-\xf3][\x80-\xbf]{3}|\xf4[\x80-\x8f][\x80-\xbf]{2})"
)
NOT_B = r"(?:(?<!\w)(?!\w)|(?<=\w)(?=\w))"  # CPython before 3.14: \B is not in ""
CHARS = [  # (the library's, Python's over bytes)
    ("a", "a"), ("x", "x"), ("b", "b"), ("é", r"\xc3\xa9"), ("é", r"\xc3\xa9"), ("日", r"\xe6\x97\xa5"),
    (".", r"(?:(?!\n)%s)" % ANY), ("(?s:.)", ANY), ("[^a]", "(?:(?!a)%s)" % ANY), ("[^é]", r"(?:(?!\xc3\xa9)%s)" % ANY),
    ("[à-ÿ]", r"(?:\xc3[\xa0-\xbf])"), ("[aé日]", r"(?:a|\xc3\xa9|\xe6\x97\xa5)"), ("\\w", r"\w"), ("\\W", r"(?:(?!\w)%s)" % ANY), ("\\xa9", r"\xc2\xa9"),
]  # fmt: skip
BYTES = [
    (r"\xa9", r"\xa9"), (r"\xa9", r"\xa9"), (r"\xc3", r"\xc3"), (r"\x97", r"\x97"), (r"[\x80-\xbf]", r"[\x80-\xbf]"),
    (r"[\xa0-\xff]", r"[\xa0-\xff]"), ("[^a]", "[^a]"), (".", r"[^\n]"), ("(?s:.)", r"[\s\S]"), (r"\W", r"\W"), ("a", "a"), ("x", "x"), (r"\w", r"\w"),
]  # fmt: skip
EDGES = [(r"\b", r"\b"), (r"\B", NOT_B), (r"\B", NOT_B)]
LINES = [("^", "^"), ("$", r"\Z"), ("(?m:^)", "(?m:^)"), ("(?m:$)", "(?m:$)")]
LOOKS = [
    (r"(?=(?-u:[\x80-\xbf]))", r"(?=[\x80-\xbf])"), (r"(?!(?-u:\xa9))", r"(?!\xa9)"), (r"(?<=(?-u:\xc3))", r"(?<=\xc3)"),
    (r"(?<!(?-u:[\x80-\xbf]))", r"(?<![\x80-\xbf])"), ("(?=é)", r"(?=\xc3\xa9)"), ("(?<=é)", r"(?<=\xc3\xa9)"), ("(?!x)", "(?!x)"),
]  # fmt: skip
QUANTS = ["*", "+", "?", "*", "+", "?", "*?", "+?", "??", "{2}", "{0,2}", "{1,2}"]
PIECES = [
    b"a", b"x", b"b", b" ", b"\n", b"a", b"x", "é".encode(), "é".encode(), "日".encode(), "😀".encode(), "©".encode(),
    b"\xa9", b"\xa9", b"\xc3", b"\xe6\x97", b"\xe6", b"\x97", b"\xf0\x9f\x98", b"\xc0\xa9", b"\xed\xa0\x80", b"\xff",
]  # fmt: skip


class Pattern:
    """A random pattern. `extra`: lookaround and backreferences too, which
    Rust's `regex` does not have. `caps`: capture groups."""

    def __init__(self, rng, extra=False, caps=True):
        while True:
            self.rng, self.extra, self.caps = rng, extra, caps
            self.groups, self.closed, self.byte_part = 0, False, False
            self.begun = False  # is anything written yet? Before that, (?-u) is a flag of the pattern.
            lib, self.py, self.empty = self.alt(2, False)
            if self.byte_part and len(lib) < 60:
                break
        self.lib = "(?u)" + lib

    def alt(self, depth, raw):
        n = self.rng.choice([1, 1, 1, 2, 3])
        arms = [self.cat(depth, raw, i == n - 1) for i in range(n)]
        if self.rng.random() < 0.12:
            arms.insert(self.rng.randrange(len(arms) + 1), ("", "", True))
        return "|".join(a[0] for a in arms), "|".join(a[1] for a in arms), any(a[2] for a in arms)

    def cat(self, depth, raw, last):
        items, n = [], self.rng.choice([1, 1, 2, 2, 3] if depth else [1, 1, 2])
        for i in range(n):
            items.append(self.item(depth, raw, last and i == n - 1))
            self.begun = True
        return "".join(i[0] for i in items), "".join(i[1] for i in items), all(i[2] for i in items)

    def item(self, depth, raw, last):
        """(the library's, Python's, can it match empty). `last`: the group,
        or the pattern, ends behind it."""
        rng, r = self.rng, self.rng.random()
        if r < 0.1:
            return rng.choice(EDGES) + (True,)
        if r < 0.14:
            return rng.choice(LINES) + (True,)
        if self.extra and r < 0.24:
            if self.closed and rng.random() < 0.4:
                return r"(?:\1)", r"(?:\1)", True
            return rng.choice(LOOKS) + (True,)
        if depth and r < 0.5 and not raw:
            midway = last and self.begun and rng.random() < 0.5
            lib, py, empty = self.alt(depth - 1, True)
            self.byte_part = True
            if midway:
                return "(?-u)(?:%s)" % lib if "|" in lib else "(?-u)" + lib, "(?:%s)" % py, empty
            out = "(?-u:%s)" % lib, "(?:%s)" % py, empty
        elif depth and r < 0.62:
            group = self.caps and rng.random() < 0.6
            self.groups += group
            mine, self.begun = self.groups, True
            lib, py, empty = self.alt(depth - 1, raw)
            self.closed = self.closed or group and mine == 1
            out = ("(" if group else "(?:") + lib + ")", ("(" if group else "(?:") + py + ")", empty
        else:
            out = rng.choice(BYTES if raw else CHARS) + (False,)
        # A loop over what can match empty: the engines differ on the captures
        # of its last iteration (README), and that is no matter of this file.
        if out[2] or rng.random() > 0.4:
            return out
        q = rng.choice(QUANTS)
        many = len(out[0]) > 1 and out[0][0] not in "[(\\" or out[1][0] == "\\" and len(out[1]) > 4
        lib, py = ("(?:%s)" % out[0], "(?:%s)" % out[1]) if many else out[:2]
        return lib + q, py + q, q[0] in "*?" or q[:2] == "{0"


def text(rng, most=12):
    n = rng.choice([1, 2, 3, 4, 6, 8, most])
    few = rng.sample(PIECES, rng.randrange(2, 7)) if rng.random() < 0.6 else PIECES
    out = b"".join(rng.choice(few) for _ in range(n))
    if rng.random() < 0.12:  # across the width of a vector
        out = rng.choice([b"~", b"a", "é".encode(), b"\xa9"]) * rng.choice([14, 31, 33, 64, 70]) + out
    return out


def inside(data, p):
    """Is `p` strictly inside a well-formed sequence?"""
    for q in range(max(0, p - 3), p):
        for n in range(p - q + 1, 5):
            try:
                if len(data[q : q + n].decode()) == 1 and q + n <= len(data):
                    return True
            except UnicodeDecodeError:
                pass
    return False


def search(rx, data, pos=0, given=True):
    """The first match at or after `pos`; `given`: the caller chose `pos`."""
    p = pos
    while p <= len(data):
        m = rx.search(data, p)
        if not m or m.end() > m.start() or (given and m.start() == pos) or not inside(data, m.start()):
            return m
        p = m.start() + 1
    return None


def matches(rx, data, pos=0):
    """The match list of the iteration verbs from `pos` on."""
    out, first, behind = [], pos, None
    while pos <= len(data):
        m = search(rx, data, pos, pos == first)
        if not m:
            break
        pos = m.end() if m.end() > m.start() else m.end() + 1
        if m.start() == m.end() == behind:
            continue
        behind = m.end()
        out.append(m)
    return out


def compiled(pattern):
    return re.compile(pattern.py.encode())
