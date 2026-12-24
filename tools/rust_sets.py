r"""Rust's Unicode sets for the oracles whose reference is Python's `re`.

Under `(*UCP)` the library's `\w` and `\s`, and with them `\b`, are Rust's
sets, and `(?iu)` is simple case folding; Python has other ones. The
oracles do not skip such patterns: they give Python a pattern that says
what the library's means.

* `ucp(pattern)`: `\w \W \s \S` as classes of ranges, `\b` and `\B` as
  assertions over them, except inside `(?a:...)`. `\d` is `Nd` in both.
* `folded(pattern)`, together with `fold(text)`: every character is
  replaced by the one its case variants share, in the pattern and in the
  text, so that a comparison without `(?i)` is one under simple folding.
  That covers literals, classes and backreferences alike, and keeps every
  offset (in characters).

The sets come from `unicodedata` and `str.casefold`, not from the library's
tables: an independent derivation, for the code points Python knows.
"""
import functools
import re
import unicodedata

# The Alphabetic code points that are neither letters, marks nor numbers:
# circled and squared capitals.
CIRCLED = [(0x24B6, 0x24E9), (0x1F130, 0x1F149), (0x1F150, 0x1F169), (0x1F170, 0x1F189)]
# Simple foldings that `casefold` does not show: it gives the full ones.
SIMPLE = {0x1FD3: 0x0390, 0x1FE3: 0x03B0, 0xFB05: 0xFB06}


def is_word(ch):
    cat = unicodedata.category(ch)
    return cat[0] in "LM" or cat in ("Nd", "Nl", "Pc") or ch in "\u200c\u200d" or any(lo <= ord(ch) <= hi for lo, hi in CIRCLED)


def is_space(ch):
    return ch.isspace() and not "\x1c" <= ch <= "\x1f"


@functools.lru_cache(None)
def ranges(letter):
    """The body of a class for `\\w`, `\\W`, `\\s` or `\\S`."""
    test = is_word if letter in "wW" else is_space
    out, lo = [], None
    for cp in range(0x110001):
        inside = cp < 0x110000 and test(chr(cp)) != letter.isupper()
        if inside and lo is None:
            lo = cp
        elif not inside and lo is not None:
            out.append("\\U%08x-\\U%08x" % (lo, cp - 1))
            lo = None
    return "".join(out)


def pieces(pat):
    """(text, inside a class?) for every escape, group opening, set bracket
    and character of `pat`."""
    i, inside = 0, False
    while i < len(pat):
        m = re.compile(r"\\u....|\\x..|\\.|\(\?P?<\w+>|\(\?P=\w+\)|\(\?[a-zA-Z-]*[:)]|\(\?<?[=!]|\{[\d,]+\}", re.S).match(pat, i)
        s = m[0] if m and (m[0][0] == "\\" or not inside) else pat[i]
        yield s, inside
        if inside:
            inside = s != "]"
        elif s == "[":
            # `[^` and a first `]` belong to the opening.
            head = re.compile(r"\^?\]?").match(pat, i + 1)[0]
            for c in head:
                yield c, True
            i, inside = i + len(head), True
        i += len(s)


def ucp(pat):
    w = ranges("w")
    edge = {
        "\\b": "(?:(?<![%s])(?=[%s])|(?<=[%s])(?![%s]))" % (w, w, w, w),
        "\\B": "(?:(?<![%s])(?![%s])|(?<=[%s])(?=[%s]))" % (w, w, w, w),
    }
    out, plain = [], [False]  # `plain`: per open group, is it under (?a:...)?
    for s, inside in pieces(pat):
        if not inside and s[0] == "(" and s[-1] != ")":
            plain.append(plain[-1] or s == "(?a:")
        elif not inside and s == ")":
            plain.pop()
        elif not plain[-1]:
            if s in ("\\w", "\\W", "\\s", "\\S"):
                s = ranges(s[1]) if inside else "[%s]" % ranges(s[1])
            s = s if inside else edge.get(s, s)
        out.append(s)
    return "".join(out)


@functools.lru_cache(None)
def fold(text):
    return "".join(map(fold_char, text))


def fold_char(ch):
    if ord(ch) in SIMPLE:
        return chr(SIMPLE[ord(ch)])
    for x in (ch.casefold(), ch.lower()):
        if len(x) == 1:
            return x
    return ch


def folded(pat):
    """`pat`, a pattern under (?iu) without that flag, for `fold(text)`.
    A shorthand must be under (*UCP), whose sets hold the variants of all
    their members."""
    out = []
    lo = dash = None  # the last single member of a class, and a `-` after it
    for s, inside in pieces(pat):
        one = re.fullmatch(r"\\u(....)|\\x(..)|([^\\^\[\](){}|.*+?$-])", s, re.S)
        ch = one and (one[3] or chr(int(one[1] or one[2], 16)))
        if not inside:
            lo = dash = None
        elif dash and ch:
            out[-2:] = sorted({"\\U%08x" % ord(fold_char(chr(c))) for c in range(ord(lo), ord(ch) + 1)})
            lo = dash = None
            continue
        elif s == "-" and lo and not dash:
            dash = True
            out.append(s)
            continue
        if inside:
            lo, dash = ch, None
        out.append("\\U%08x" % ord(fold_char(ch)) if ch else s)
    return "".join(out)
