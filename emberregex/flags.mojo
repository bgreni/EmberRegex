"""Regex flags for controlling match behavior."""


struct RegexFlags(ImplicitlyCopyable, Movable):
    """Bitmask flags for regex compilation. Combine them with `|`; `has()`
    asks for one, and so does the method named after it (`ignorecase()`)."""

    comptime NONE = 0
    comptime IGNORECASE = 1  # (?i) - case-insensitive matching
    comptime MULTILINE = 2  # (?m) - ^ and $ match line boundaries
    comptime DOTALL = 4  # (?s) - dot matches newline
    comptime VERBOSE = 8  # (?x) - ignore whitespace and # comments
    comptime UNICODE = 16
    """(?u) or (*UTF8) — `.` and character classes match one CODEPOINT
    rather than one byte, by compiling codepoint ranges into byte-sequence
    automata (utf8.mojo). The engines stay byte-level either way."""

    comptime VERSION1 = 32
    """(?V1) — the Python `regex` module's VERSION1 reading of bracket
    classes: a `[` inside a class opens a nested set, and `||`, `~~`, `&&`
    and `--` are set operators. Nothing else of that module's version 1
    is implied (no full case folding)."""

    comptime UCP = 64
    """(*UCP) — PCRE's "Unicode character properties" switch, valid only
    in UTF-8 mode: `\\d \\w \\s`, their negations and the POSIX
    classes mean their Unicode sets (Python `str`-pattern `\\d \\w
    \\s`) instead of the ASCII ones, and `\\b` and `\\B` test that `\\w`.
    Such a boundary runs on the backtracker, not on a DFA."""

    comptime CRLF = 128
    """(?R) or (*ANYCRLF) - Rust's CRLF mode: `\\r\\n`, a lone `\\r` and a
    lone `\\n` are each one line end. `.` matches neither byte, and with
    (?m) `^` and `$` hold at such a line end but never between the
    `\\r` and the `\\n`. Without (?m) `^` and `$` are the ends of the
    input, as always."""

    var value: Int

    def __init__(out self, value: Int = 0):
        self.value = value

    def __or__(self, other: Self) -> Self:
        return RegexFlags(self.value | other.value)

    def has(self, flag: Int) -> Bool:
        """Whether `flag` (`RegexFlags.IGNORECASE`, ...) is set."""
        return (self.value & flag) != 0

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def ignorecase(self) -> Bool:
        return self.has(Self.IGNORECASE)

    def multiline(self) -> Bool:
        return self.has(Self.MULTILINE)

    def dotall(self) -> Bool:
        return self.has(Self.DOTALL)

    def verbose(self) -> Bool:
        return self.has(Self.VERBOSE)

    def unicode(self) -> Bool:
        return self.has(Self.UNICODE)

    def version1(self) -> Bool:
        return self.has(Self.VERSION1)

    def ucp(self) -> Bool:
        return self.has(Self.UCP)

    def crlf(self) -> Bool:
        return self.has(Self.CRLF)
