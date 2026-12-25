"""Turn one arena case into a C++ unit that runs it with CTRE.

CTRE's dialect differs from the shared syntax in ways that are only spelling:
- `.` means any character in its singleline mode and [^\\n] in its multiline
  mode, so (?s) and (?m) cannot be asked for separately: `.` is written out;
- (?P<n>..) is (?<n>..);
- leading (?i) and (?m) become the case_insensitive modifier and the
  multiline_ functions;
- a literal `-` in a class is escaped, wherever it stands;
- \\B is (?!\\b): CTRE 3.11 builds it as a boundary of the negated class,
  which holds at the same places as \\b;
- punctuation is written as \\xHH, which gives the same types and avoids its
  escape rules inside and outside classes.
"""
import re


class Unsupported(Exception):
    pass


VERBS = {"is_match": "IS_MATCH", "search": "SEARCH", "fullmatch": "FULLMATCH", "captures": "CAPTURES",
         "count_captures": "COUNT_CAPTURES", "count": "COUNT", "spans": "SPANS", "replace": "REPLACE",
         "split": "SPLIT"}


def tokens(p):
    """(text, in_class) for each escape, group opener, POSIX class or character."""
    i, cls, start = 0, False, 0
    while i < len(p):
        c = p[i]
        n = 1
        if c == "\\" and i + 1 < len(p):
            k = p[i + 1]
            n = 2
            if k in "pPxuUkgbB" and p[i + 2:i + 3] == "{":
                n = p.index("}", i) + 1 - i
            elif k == "x":
                n = 4
            elif k in "pP":
                n = 3
        elif cls and c == "[" and p[i + 1:i + 2] == ":":
            n = p.index(":]", i) + 2 - i
        was = cls
        if n == 1 and not cls and c == "[":
            cls, start = True, i
        elif n == 1 and cls and c == "]" and i > start + 1 and not (i == start + 2 and p[start + 1] == "^"):
            cls = False
        yield p[i:i + n], was
        i += n


def split_flags(p):
    flags = set()
    while m := re.match(r"\(\?([imsxu]+)\)", p):
        flags |= set(m.group(1))
        p = p[m.end():]
    # (?s:...) around everything is a leading flag too.
    if m := re.match(r"\(\?([imsxu]+):", p):
        depth = 0
        for k, (t, cls) in enumerate(toks := list(tokens(p))):
            depth += (t == "(" and not cls) - (t == ")" and not cls)
            if depth == 0:
                break
        if k == len(toks) - 1:
            return p[m.end():-1], flags | set(m.group(1))
    return p, flags


def byte_safe(p, flags):
    """Whether a pattern over valid UTF-8 gives the same answers over bytes
    (the rules of byte_safe in harness.cpp)."""
    prev_wide = False
    ci = "i" in flags
    first_in_class = False
    for t, cls in tokens(p):
        wide = ord(t[0]) >= 0x80
        if wide and (cls or ci):
            return False
        if ci and (cls or t in "kKsS"):
            return False
        if not cls and prev_wide and t in "*+?{":
            return False
        if not cls and t == ".":
            return False
        if cls and first_in_class and t == "^":
            return False
        if t[0] == "\\" and len(t) > 1:
            if t[1] in "WDSBpPXRCNVHu":
                return False
            if t[1] == "x" and int(t[2:].strip("{}"), 16) >= 0x80:
                return False
        if t.startswith("[:^"):
            return False
        first_in_class = not cls and t == "["
        prev_wide = wide
    return True


def lit(cp):
    return chr(cp) if chr(cp).isalnum() and cp < 0x80 else "\\x{%x}" % cp


def dialect(p, flags, as_bytes):
    out = []
    toks = list(tokens(p))
    single = False  # in a class: the last member can begin a range
    for k, (t, cls) in enumerate(toks):
        if cls and t == "-":
            after = toks[k + 1][0] if k + 1 < len(toks) else "]"
            is_range = single and after != "]" and not (after[0] == "\\" and after[1:2] in list("wWdDsSpP"))
            out.append("-" if is_range else lit(ord("-")))
            single = False
            ranged = is_range
            continue
        # A member that is not a set, and not the end of a range.
        single = cls and not (k and toks[k - 1] == ("-", True) and ranged) and not (
            t[0] == "\\" and t[1:2] in list("wWdDsSpP")) and not t.startswith("[:")
        if t == "]" and cls and k + 1 < len(toks) and toks[k + 1][1]:
            out.append(lit(ord(t)))  # a first `]` is a member, not the end
        elif t[0] == "\\" and len(t) > 1:
            if len(t) == 2 and not t[1].isalnum():
                out.append(lit(ord(t[1])))
            elif t[1] == "x":
                out.append(lit(int(t[2:].strip("{}"), 16)))
            elif not cls and t == "\\B":
                out.append("(?!\\b)")  # CTRE 3.11 reads \B as an edge of \W
            elif cls and t == "\\b":
                out.append("\\x{8}")
            else:
                out.append(t)
        elif not cls and t == ".":
            out.append("[^\\n]" if "s" not in flags else "[\\s\\S]" if "m" in flags else ".")
        elif ord(t[0]) >= 0x80:
            if as_bytes:
                out += [lit(b) for b in t.encode()]
            else:
                out.append(lit(ord(t)))
        elif cls and len(t) == 1 and not t.isalnum() and t not in "]-^":
            out.append(lit(ord(t)))
        elif not cls and len(t) == 1 and not t.isalnum() and t not in "[](){}.*+?^$|,<>=!:":
            out.append(lit(ord(t)))
        else:
            out.append(t)
    s = "".join(out).replace("(?P<", "(?<")
    if re.search(r"\(\?[a-zA-Z-]*[:)]", s.replace("(?:", "")):
        raise Unsupported("flags inside the pattern")
    return s


def c_string(s, prefix=""):
    out = []
    for ch in s:
        o = ord(ch)
        if ch in '"\\':
            out.append("\\" + ch)
        elif 0x20 <= o < 0x7F:
            out.append(ch)
        elif prefix:
            out.append("\\U%08x" % o)
        else:
            out += ["\\%03o" % b for b in ch.encode()]
    return prefix + '"' + "".join(out).replace("??", "?\\?") + '"'


def unit(case):
    """The source of the unit for a case; raises Unsupported."""
    verb = case["verb"]
    if verb not in VERBS:
        raise Unsupported("no set matching")
    shared = case.get("patterns_for", {}).get("ctre", case["pattern"])
    pat, flags = split_flags(shared)
    if "x" in flags:
        raise Unsupported("no (?x)")
    uni = case.get("unicode", False)
    if uni and "ctre" not in case.get("patterns_for", {}) and re.search(r"\\[wWdDsSbB]|\[:", pat):
        raise Unsupported("no Unicode \\w \\d \\s \\b")
    over_bytes = not uni or byte_safe(pat, flags)
    p = dialect(pat, flags, over_bytes)
    high = over_bytes and any(int(x, 16) >= 0x80 for x in re.findall(r"\\x\{([0-9a-f]+)\}", p))
    walk = "Utf8" if not over_bytes else "UBytes" if high else "Bytes"
    mods = ", ctre::case_insensitive" if "i" in flags else ""
    ml = "multiline_" if "m" in flags else ""
    return f'''// ctre_prelude.hpp comes in as a precompiled header.
namespace {{
constexpr ctll::fixed_string pattern = {c_string(p, "U")};
using Search = std::remove_cvref_t<decltype(ctre::{ml}search<pattern{mods}>)>;
using Match = std::remove_cvref_t<decltype(ctre::{ml}match<pattern{mods}>)>;
void run(arena::Bench &b) {{
    b.semantics = "CTRE reads this pattern differently";
    arena::Ctre<Search, Match, arena::{walk}> e;
    arena::run_verb<arena::{VERBS[verb]}>(b, e, {"true" if uni else "false"}, ARENA_CTRE_LABEL "{walk.lower()}");
}}
arena::CtreRegister r({{{c_string(case["name"])}, {c_string(verb)}, {c_string(shared)}, run}});
}}
'''
