"""Recursive descent regex parser.

Grammar (Milestone 1):
    regex      = alternation
    alternation = concat ('|' concat)*
    concat     = quantified+
    quantified = atom ('*' | '+' | '?')?
    atom       = CHAR | '.' | '[' charset ']' | '(' regex ')' | '\\' ESCAPE
"""

from .raw import Raw
from .constants import (
    CHAR_A_LOWER,
    CHAR_A_UPPER,
    CHAR_BACKSLASH,
    CHAR_BANG,
    CHAR_B_LOWER,
    CHAR_B_UPPER,
    CHAR_C_LOWER,
    CHAR_CARET,
    CHAR_COLON,
    CHAR_COMMA,
    CHAR_CR,
    CHAR_DOLLAR,
    CHAR_DOT,
    CHAR_D_LOWER,
    CHAR_FF,
    CHAR_BELL,
    CHAR_BACKSPACE,
    CHAR_H_LOWER,
    CHAR_H_UPPER,
    CHAR_D_UPPER,
    CHAR_EQUALS,
    CHAR_F_LOWER,
    CHAR_F_UPPER,
    CHAR_GREATER_THAN,
    CHAR_G_LOWER,
    CHAR_HASH,
    CHAR_I_LOWER,
    CHAR_LBRACE,
    CHAR_LBRACKET,
    CHAR_LESS_THAN,
    CHAR_LPAREN,
    CHAR_MINUS,
    CHAR_M_LOWER,
    CHAR_NEWLINE,
    CHAR_NINE,
    CHAR_ONE,
    CHAR_PIPE,
    CHAR_PLUS,
    CHAR_P_LOWER,
    CHAR_P_UPPER,
    CHAR_QUESTION,
    CHAR_RBRACE,
    CHAR_RBRACKET,
    CHAR_RPAREN,
    CHAR_S,
    CHAR_SEVEN,
    CHAR_SPACE,
    CHAR_STAR,
    CHAR_S_LOWER,
    CHAR_TAB,
    CHAR_U_LOWER,
    CHAR_VTAB,
    CHAR_V_LOWER,
    CHAR_V_UPPER,
    CHAR_U_UPPER,
    CHAR_UNDERSCORE,
    CHAR_W_LOWER,
    CHAR_W_UPPER,
    CHAR_X_LOWER,
    CHAR_ZERO,
    CHAR_Z_LOWER,
    CHAR_Z_UPPER,
    CHAR_n,
    CHAR_r,
    CHAR_t,
)
from .result import byte_char, string_of
from .ast import AST, ASTNode, ASTNodeKind, AstAnchor
from .charset import CharSet, CharRange
from .utf8 import (
    RANGES_INTERSECT,
    RANGES_SUBTRACT,
    RANGES_SYMDIFF,
    RANGES_UNION,
    case_fold_ranges,
    negate_ranges,
    normalize_ranges,
    ranges_combine,
    ucp_word_ranges,
    unicode_property,
    utf8_encode,
)
from .flags import RegexFlags

# Bytes of the named-group spellings (?'name'...), \k'name' and \k<name>.
comptime CHAR_SQUOTE = Byte(39)
comptime CHAR_K_LOWER = Byte(107)
# \Q...\E, \N, \R, \e (ESC) and \o{...}.
comptime CHAR_Q_UPPER = Byte(81)
comptime CHAR_E_UPPER = Byte(69)
comptime CHAR_N_UPPER = Byte(78)
comptime CHAR_R_UPPER = Byte(82)
comptime CHAR_E_LOWER = Byte(101)
comptime CHAR_O_LOWER = Byte(111)
comptime CHAR_ESC = Byte(27)
# Constructs that are only diagnosed: \K \G \X, (?&name).
comptime CHAR_K_UPPER = Byte(75)
comptime CHAR_G_UPPER = Byte(71)
comptime CHAR_X_UPPER = Byte(88)
comptime CHAR_AMPERSAND = Byte(38)
comptime CC_NONE = UInt32(0xFFFFFFFF)
# Where `_parse_int` clamps, and the first repeat count that is an error
# (Python's bound: its MAXREPEAT).
comptime INT_CLAMP = 0xFFFFFFFF
"""`_parse_cc_codepoint`'s "no member here": only `\\Q` / `\\E` marks stood
before the end of the class."""


def _regex_error(message: String, position: Int) -> Error:
    return Error(String("RegexError at position ", position, ": ", message))


def _unsupported(construct: String, what: String, position: Int) -> Error:
    """The error for syntax another engine has and this one does not:
    "<construct> (<what it is>) is not supported", so the message names
    the feature instead of whatever the grammar tripped over."""
    return _regex_error(
        construct + " (" + what + ") is not supported", position
    )


def _no_vertical_class(position: Int) -> Error:
    """`\\V`, PCRE's complement of a `\\v` that is a class there. Here `\\v`
    is the character `\\x0b`, and `\\V` is an error, as in Rust and Python."""
    return _regex_error(
        (
            "Invalid escape sequence '\\V': write [^\\n\\x0b\\f\\r] for any"
            " character but vertical whitespace"
        ),
        position,
    )


comptime _PLAIN_LO: UInt64 = 0x7FFFB0EFFFFFFFFF
comptime _PLAIN_HI: UInt64 = 0xE7FFFFFFA7FFFFFF
"""The ASCII bytes that are themselves outside a class and outside (?x),
a bit each: all but `. [ ( \\ ^ $ * + ? { | )`."""


@always_inline
def _is_plain(ch: Byte) -> Bool:
    if ch >= 128:
        return False
    var w = _PLAIN_LO if ch < 64 else _PLAIN_HI
    return (w >> UInt64(ch & 63)) & 1 == 1


struct _Scope(ImplicitlyCopyable, Movable):
    """What a group must find again behind its `)`: a flag group inside it
    (`(a(?i)b)c`) holds to its end only."""

    var flags: RegexFlags
    var ungreedy: Bool
    var add: Int
    var remove: Int

    def __init__(
        out self, flags: RegexFlags, ungreedy: Bool, add: Int, remove: Int
    ):
        self.flags = flags
        self.ungreedy = ungreedy
        self.add = add
        self.remove = remove


struct Parser[origin: Origin](Movable):
    """Recursive descent parser for regex patterns."""

    var pattern: Span[Byte, Self.origin]
    var pos: Int
    var ast: AST
    var inline_flags: RegexFlags
    """The flags in force at the cursor."""
    var head_flags: RegexFlags
    """The flags of the whole pattern: its verbs and the flag groups before
    any content. They end up in `AST.flags`."""
    var content_seen: Bool
    """True once any real construct has been parsed. A bare flag group
    before that is a flag of the pattern (`head_flags`); behind it, it
    holds for the rest of the enclosing group (`_switch_flags`). Comments
    (?#...) and other bare flag groups do not count as content."""
    var scope_add: Int
    var scope_remove: Int
    """What the flag groups met so far in the enclosing group change of the
    flags it was entered with, as a SCOPED_FLAGS node says it."""
    var switched: Bool
    """The atom just parsed was a flag group behind content
    (`_parse_concat` reads and clears it)."""
    var bare_group: Bool
    """True when the atom just parsed was a comment or a bare flag group:
    nothing a quantifier could repeat (see `_parse_quantified`)."""
    var char_tail: Int
    """How many LITERAL nodes right behind the atom just parsed belong to
    it: the other bytes of a multi-byte character in byte mode
    (`_literal_char`). 0 between two atoms."""
    var in_quote: Bool
    """True between `\\Q` and `\\E`: every byte is a literal there —
    metacharacters, `|`, `)` and (?x) whitespace included. See
    `_quote_marks`."""
    var ungreedy: Bool
    """(?U), PCRE's and Rust's ungreedy mode: a quantifier is lazy and a
    trailing `?` makes it greedy. A parse-time switch — it only decides
    the `greedy` field of the QUANTIFIER nodes made while it is on, so
    it needs no flag bit and nothing after the parser knows about it."""
    var cond_refs: List[Int]
    """(group number, position) pairs of the conditionals that name a
    group not opened yet: checked at the end of the parse."""
    var lookbehind_groups: Int
    """Groups opened before the innermost enclosing lookbehind, or -1
    outside of one."""

    def __init__(out self, pattern: Span[Byte, Self.origin]):
        self.pattern = pattern
        self.pos = 0
        self.ast = AST()
        # Growing moves every node, ~40 us each in the comptime interpreter.
        self.ast.nodes.reserve(len(pattern) + 1)
        self.inline_flags = RegexFlags()
        self.head_flags = RegexFlags()
        self.content_seen = False
        self.scope_add = 0
        self.scope_remove = 0
        self.switched = False
        self.bare_group = False
        self.char_tail = 0
        self.in_quote = False
        self.ungreedy = False
        self.cond_refs = List[Int]()
        self.lookbehind_groups = -1

    def parse(mut self) raises -> AST:
        """Parse the pattern and return the AST."""
        self._consume_verbs()
        self.head_flags = self.inline_flags
        var root = self._parse_alternation()
        self.ast.root = root
        if not self._at_end():
            # The grammar stops without consuming on exactly one byte: a
            # ')' no '(' opened (`_parse_concat` breaks on it, and at the
            # top level there is no group to close). '|' is always eaten.
            assert self._peek() == CHAR_RPAREN, "parse stopped early"
            raise _regex_error("Unmatched ')'", self.pos)
        for i in range(len(self.cond_refs) // 2):
            if self.cond_refs[2 * i] > self.ast.group_count:
                raise _regex_error(
                    "Invalid group reference "
                    + String(self.cond_refs[2 * i])
                    + " in a conditional: group does not exist",
                    self.cond_refs[2 * i + 1],
                )
        # Build bitmaps for all charsets (the only place the parser's
        # pooled charsets get one)
        for i in range(len(self.ast.charsets)):
            self.ast.charsets[i].build_bitmap()
        if self.head_flags.ucp() and not self.head_flags.unicode():
            # PCRE applies UCP to 8-bit patterns too (code points below
            # 256); here the Unicode sets only exist as UTF-8 automata.
            raise _regex_error(
                (
                    "(*UCP) needs UTF-8 mode: add (*UTF8) or (?u)"
                    " — or drop (*UCP) to keep \\d \\w \\s ASCII"
                ),
                0,
            )
        # Store the pattern's flags on the AST so callers can access them
        self.ast.flags = self.head_flags
        var result = self.ast^
        self.ast = AST()
        return result^

    def _peek(self) -> Byte:
        """Look at the current character without consuming it.

        Every caller tests `_at_end()` first; the guard keeps `_peek` and
        `_advance` total so a missed test reads a 0 byte, not past the
        pattern."""
        if self.pos >= len(self.pattern):
            return Byte(0)
        # Through the pointer: `unsafe_get` is ~30 us in the comptime
        # interpreter, this ~1.
        return Raw(self.pattern.unsafe_ptr())[unsafe_offset=self.pos]

    def _advance(mut self) -> Byte:
        """Consume and return the current character."""
        var ch = self._peek()
        self.pos += 1
        return ch

    def _at_end(self) -> Bool:
        return self.pos >= len(self.pattern)

    def _expect(mut self, ch: Byte) raises:
        if self._at_end() or self._peek() != ch:
            raise _regex_error(
                "Expected '" + byte_char(ch) + "'",
                self.pos,
            )
        self.pos += 1

    # --- Grammar productions ---

    def _enter_scope(mut self) -> _Scope:
        """Start a group: the flag groups in it add up from nothing."""
        var outer = _Scope(
            self.inline_flags, self.ungreedy, self.scope_add, self.scope_remove
        )
        self.scope_add = 0
        self.scope_remove = 0
        return outer

    def _leave_scope(mut self, outer: _Scope):
        """End a group, at its `)`: its flag groups are over."""
        self.inline_flags = outer.flags
        self.ungreedy = outer.ungreedy
        self.scope_add = outer.add
        self.scope_remove = outer.remove

    def _switch_flags(mut self, add: RegexFlags, remove: RegexFlags):
        """A flag group behind content, `a(?i)b`: from here to the end of
        the enclosing group, its later alternatives included (Rust, PCRE,
        Perl). `_parse_concat` puts what follows under the change."""
        self.inline_flags = RegexFlags(
            (self.inline_flags.value | add.value) & ~remove.value
        )
        # (?x) is over once the pattern is read; without it `a(?x) b c` is
        # the same tree as `abc`.
        comptime READ = ~RegexFlags.VERBOSE
        self.scope_add = (self.scope_add | (add.value & READ)) & ~remove.value
        self.scope_remove = (
            self.scope_remove | (remove.value & READ)
        ) & ~self.scope_add
        self.switched = True

    def _close_run(
        mut self, mut parts: List[Int], first: Int, add: Int, remove: Int
    ):
        """Put `parts[first:]`, the part of a branch between two flag groups,
        under the change of flags that was in force there."""
        if add | remove == 0 or first == len(parts):
            return
        var run = parts[first]
        if len(parts) - first > 1:
            var kids = List[Int](capacity=len(parts) - first)
            for i in range(first, len(parts)):
                kids.append(parts[i])
            run = self.ast.add_node(ASTNode.concat(kids^))
        while len(parts) > first:
            _ = parts.pop()
        parts.append(
            self.ast.add_node(
                ASTNode.scoped_flags(run, RegexFlags(add), RegexFlags(remove))
            )
        )

    def _parse_alternation(mut self) raises -> Int:
        """alternation = concat ('|' concat)*, the whole of a group."""
        var outer = self._enter_scope()
        var node = self._parse_branches()
        self._leave_scope(outer)
        return node

    def _parse_branches(mut self) raises -> Int:
        var first = self._parse_concat()
        if self._at_end() or self._peek() != CHAR_PIPE:
            return first

        var alternatives = List[Int]()
        alternatives.append(first)
        while not self._at_end() and self._peek() == CHAR_PIPE:
            self.pos += 1  # consume '|'
            # A branch separator is content for the global-flag position
            # rule: `|(?i)a` used to switch the whole pattern (the empty
            # first branch included) to IGNORECASE.
            self.content_seen = True
            alternatives.append(self._parse_concat())

        var node = ASTNode.alternation(alternatives^)
        return self.ast.add_node(node^)

    def _parse_concat(mut self) raises -> Int:
        """concat = quantified+"""
        var parts = List[Int]()
        var first = 0  # of the parts read under the flags in force now
        while True:
            self._plain_run(parts)
            if self._quote_marks():
                # Inside \Q...\E: the next byte is an atom whatever it
                # is, and (?x) skips nothing.
                var quoted = self._parse_quantified()
                self._add_part(parts, quoted)
                continue
            self._skip_verbose()
            if self._at_quote_mark():
                continue
            if (
                self._at_end()
                or self._peek() == CHAR_PIPE
                or self._peek() == CHAR_RPAREN
            ):
                break
            var add = self.scope_add
            var remove = self.scope_remove
            var part = self._parse_quantified()
            if self.switched:
                self.switched = False
                self._close_run(parts, first, add, remove)
                first = len(parts)
                continue
            self._add_part(parts, part)

        self._close_run(parts, first, self.scope_add, self.scope_remove)
        if len(parts) == 0:
            # Empty alternative — create empty concat
            var node = ASTNode.concat(List[Int]())
            return self.ast.add_node(node^)
        if len(parts) == 1:
            return parts[0]

        var node = ASTNode.concat(parts^)
        return self.ast.add_node(node^)

    def _add_part(mut self, mut parts: List[Int], part: Int):
        """`part` and the rest of its character, unless a quantifier took
        it whole."""
        parts.append(part)
        for i in range(self.char_tail):
            parts.append(part + 1 + i)
        self.char_tail = 0

    def _plain_run(mut self, mut parts: List[Int]):
        """The literals at the current position that the productions below
        have nothing to say about: plain bytes followed by another one, by
        `|` or `)`, or by the end. Anything else after a byte could be its
        quantifier, a `\\E` or a comment, so that byte is left to
        `_parse_quantified`. Same nodes in the same order; this exists for
        the comptime interpreter, where the trip through three productions
        cost ~1 ms per pattern byte."""
        if self.in_quote or self.inline_flags.verbose():
            return
        var n = len(self.pattern)
        var pos = self.pos
        var bytes = Raw(self.pattern.unsafe_ptr())
        var end = pos
        while end < n and _is_plain(bytes[unsafe_offset=end]):
            end += 1
        if end < n and end > pos:
            var next = bytes[unsafe_offset=end]
            if next != CHAR_PIPE and next != CHAR_RPAREN:
                end -= 1
        var count = end - pos
        if count == 0:
            return
        # Both lists grow once, and the nodes are copies of one.
        var first = self.ast.add_literals(bytes.unsafe_offset(pos), count)
        var had = len(parts)
        parts.resize(unsafe_uninit_length=had + count)
        var out = Raw(parts.unsafe_ptr()).unsafe_offset(had)
        for i in range(count):
            out[unsafe_offset=i] = first + i
        self.pos = end
        self.content_seen = True

    def _parse_quantified(mut self) raises -> Int:
        """quantified = atom ('*' | '+' | '?' | '{n,m}')?  ('?' | '+')?

        An atom of several nodes (`char_tail`) that nothing repeats is left
        to the caller as it is."""
        self.bare_group = False
        var atom_idx = self._parse_atom()
        var bare = self.bare_group
        # Read once: a group whose last atom is a comment (`(a|(?#c))`) is
        # an operand all the same, so the flag must not outlive this atom.
        self.bare_group = False

        # A `\E` here ends the literal run the atom came from, so a
        # quantifier repeats its last character (`\Qab\E+` is `ab+`); an
        # empty `\Q\E` is skipped (`a\Q\E+` is `a+`). Still inside a run,
        # what follows is a literal, never a quantifier.
        if self._quote_marks():
            return atom_idx

        self._skip_ws_and_comments()

        if self._at_end():
            return atom_idx

        var ch = self._peek()
        if bare:
            # A comment or a bare flag group at the head of a branch is
            # not an operand: `(?i)*a` and `(?#c)+` repeated an empty
            # node, and `(?i){2}` matched empty where `{2}` alone is the
            # text "{2}". The quantifier characters are the same error
            # as at the start of a pattern; a brace is left to the next
            # atom, which reads it as that literal.
            if ch == CHAR_STAR or ch == CHAR_PLUS or ch == CHAR_QUESTION:
                raise _regex_error(
                    "Quantifier without preceding element", self.pos
                )
            return atom_idx
        var min_rep = 0
        var max_rep = 0
        var has_quantifier = False

        if ch == CHAR_STAR:
            self.pos += 1
            min_rep = 0
            max_rep = -1
            has_quantifier = True
        elif ch == CHAR_PLUS:
            self.pos += 1
            min_rep = 1
            max_rep = -1
            has_quantifier = True
        elif ch == CHAR_QUESTION:
            self.pos += 1
            min_rep = 0
            max_rep = 1
            has_quantifier = True
        elif ch == CHAR_LBRACE:
            var result = self._try_parse_repetition()
            if result[0]:
                min_rep = result[1]
                max_rep = result[2]
                has_quantifier = True

        if not has_quantifier:
            return atom_idx

        # Check for the lazy and the possessive modifier
        var greedy = True
        var possessive = False
        if not self._at_end() and self._peek() == CHAR_QUESTION:
            self.pos += 1
            greedy = False
        elif not self._at_end() and self._peek() == CHAR_PLUS:
            # `a++`, `a*+`, `a?+`, `a{1,3}+`: `(?>a+)` and so on.
            self.pos += 1
            possessive = True
        if self.ungreedy and not possessive:
            # (?U) swaps the two readings (PCRE, Rust); a possessive
            # quantifier stays what it is.
            greedy = not greedy

        # A second quantifier. `*`, `+` and `?` are refused by the next
        # _parse_atom; a brace repetition is not a quantifier there, and
        # `a{2}{3}` used to compile as `a{2}` followed by the literal text
        # "{3}" — a reading no engine has (Python: "multiple repeat";
        # PCRE repeats the repeat). Braces that are not a repetition
        # (`a+{x}`) stay literal, as everywhere else. Verbose-mode
        # whitespace and comments are transparent here as they are
        # before the first quantifier: `(?x)a+ {3}` is the same error,
        # not `a+` and the text "{3}".
        self._skip_ws_and_comments()
        if not self._at_end() and self._peek() == CHAR_LBRACE:
            var at = self.pos
            var again = self._try_parse_repetition()
            if again[0]:
                raise _regex_error("Quantifier without preceding element", at)

        if self.char_tail > 0:
            # A character of several bytes is repeated as one.
            var bytes = List[Int](capacity=self.char_tail + 1)
            for i in range(self.char_tail + 1):
                bytes.append(atom_idx + i)
            self.char_tail = 0
            atom_idx = self.ast.add_node(ASTNode.concat(bytes^))
        var node = self.ast.add_node(
            ASTNode.quantifier(atom_idx, min_rep, max_rep, greedy)
        )
        return self._atomic(node) if possessive else node

    def _atomic(mut self, child: Int) -> Int:
        """An ATOMIC node around `child`."""
        self.ast.has_atomic = True
        return self.ast.add_node(ASTNode.atomic(child))

    def _skip_ws_and_comments(mut self) raises:
        """Skip verbose-mode whitespace and (?#...) comments between an
        atom and its quantifier. Both are quantifier-transparent in
        Python/PCRE/Perl: `a(?#c){3}` quantifies `a`, and `(?x)a (?#c)
        {3}` interleaves the two. Comments consumed here emit no AST
        node at all; comments elsewhere still parse via _parse_group."""
        while True:
            var before = self.pos
            self._skip_verbose()
            if (
                self.pos + 2 < len(self.pattern)
                and self._peek() == CHAR_LPAREN
                and self.pattern.unsafe_get(self.pos + 1) == CHAR_QUESTION
                and self.pattern.unsafe_get(self.pos + 2) == CHAR_HASH
            ):
                self.pos += 3
                while not self._at_end() and self._peek() != CHAR_RPAREN:
                    self.pos += 1
                self._expect(CHAR_RPAREN)
            if self.pos == before:
                return

    def _try_parse_repetition(mut self) raises -> Tuple[Bool, Int, Int]:
        """Try to parse {n}, {n,}, {n,m}, {,m}, {,}. Returns (success, min, max).

        A missing lower bound reads as 0 (Python 3.13 / PCRE2 10.43+ /
        Perl 5.34+ semantics: `{,m}` is `{0,m}`, `{,}` is `{0,}`). If
        parsing fails (not a valid repetition), restores position so the
        braces stay literal text — `{}`, `a{`, `a{x}` all remain literals.
        """
        var save_pos = self.pos
        self.pos += 1  # consume '{'

        var saw_lower_digits = False
        var min_val = 0
        if not self._at_end() and self._is_digit(self._peek()):
            min_val = self._parse_int()
            saw_lower_digits = True

        if self._at_end():
            self.pos = save_pos
            return (False, 0, 0)

        var next_ch = self._peek()
        if next_ch == CHAR_RBRACE:
            if not saw_lower_digits:
                # bare "{}" — literal text
                self.pos = save_pos
                return (False, 0, 0)
            # {n} — exact
            self._check_repeat(min_val, save_pos)
            self.pos += 1
            return (True, min_val, min_val)
        elif next_ch == CHAR_COMMA:
            self.pos += 1  # consume ','
            if self._at_end():
                self.pos = save_pos
                return (False, 0, 0)
            if self._peek() == CHAR_RBRACE:
                # {n,} — unbounded
                self._check_repeat(min_val, save_pos)
                self.pos += 1
                return (True, min_val, -1)
            elif self._is_digit(self._peek()):
                # {n,m}
                var max_val = self._parse_int()
                if self._at_end() or self._peek() != CHAR_RBRACE:
                    self.pos = save_pos
                    return (False, 0, 0)
                self._check_repeat(max(min_val, max_val), save_pos)
                self.pos += 1  # consume '}'
                if max_val < min_val:
                    raise _regex_error(
                        "Invalid repetition: min ("
                        + String(min_val)
                        + ") > max ("
                        + String(max_val)
                        + ")",
                        save_pos,
                    )
                return (True, min_val, max_val)
            else:
                self.pos = save_pos
                return (False, 0, 0)
        else:
            self.pos = save_pos
            return (False, 0, 0)

    @staticmethod
    def _check_repeat(count: Int, at: Int) raises:
        if count >= INT_CLAMP:
            raise _regex_error("The repetition number is too large", at)

    def _parse_int(mut self) -> Int:
        """Parse a decimal integer from the current position, clamped to
        `INT_CLAMP`: a longer run of digits wrapped, so `a{2**64 + 1}`
        was read as `a{1}`."""
        var result = 0
        while not self._at_end() and self._is_digit(self._peek()):
            result = min(result * 10 + Int(self._peek() - CHAR_ZERO), INT_CLAMP)
            self.pos += 1
        return result

    @staticmethod
    def _is_digit(ch: Byte) -> Bool:
        return ch >= CHAR_ZERO and ch <= CHAR_NINE

    @staticmethod
    def _is_flag_char(ch: Byte) -> Bool:
        return (
            ch == CHAR_I_LOWER
            or ch == CHAR_M_LOWER
            or ch == CHAR_S_LOWER
            or ch == CHAR_X_LOWER
            or ch == CHAR_U_LOWER
            or ch == CHAR_A_LOWER
            or ch == CHAR_U_UPPER
            or ch == CHAR_V_UPPER
            or ch == CHAR_R_UPPER
        )

    def _at_quote_mark(self) -> Bool:
        """Is the next thing a `\\Q` or a `\\E`?"""
        if self.pos + 1 >= len(self.pattern) or self._peek() != CHAR_BACKSLASH:
            return False
        var c = self.pattern.unsafe_get(self.pos + 1)
        return c == CHAR_Q_UPPER or c == CHAR_E_UPPER

    def _quote_marks(mut self) -> Bool:
        """Consume the `\\Q` / `\\E` marks at the current position and
        report whether a literal run is open with a byte left to read.

        PCRE's rules: `\\Q` starts a run in which nothing is special, up
        to the next `\\E` or the end of the pattern; `\\Q\\E` is nothing at
        all; a `\\E` that ends no run is ignored. Called wherever a mark
        can stand — before an atom, between an atom and its quantifier,
        around a class member — so the grammar productions never see
        one."""
        while self._at_quote_mark():
            var is_end = self.pattern.unsafe_get(self.pos + 1) == CHAR_E_UPPER
            if self.in_quote and not is_end:
                break  # `\Q` inside a run is two literal bytes
            self.pos += 2
            self.in_quote = not is_end
        return self.in_quote and not self._at_end()

    def _quoted_char(mut self) -> UInt32:
        """The next class member of a `\\Q...\\E` run, as itself: one byte,
        or one codepoint in UTF-8 mode."""
        var ch = self._advance()
        if self.inline_flags.unicode() and ch >= 0xC0:
            return self._utf8_tail(ch)
        return UInt32(ch)

    def _parse_hex_digits(mut self, count: Int) raises -> UInt32:
        """Parse exactly `count` hex digits and return their value."""
        var value: UInt32 = 0
        for _ in range(count):
            if self._at_end():
                raise _regex_error("Expected hex digit", self.pos)
            var ch = self._advance()
            if ch >= CHAR_ZERO and ch <= CHAR_NINE:
                value = value * 16 + UInt32(ch - CHAR_ZERO)
            elif ch >= CHAR_A_LOWER and ch <= CHAR_F_LOWER:
                value = value * 16 + UInt32(ch - CHAR_A_LOWER + 10)
            elif ch >= CHAR_A_UPPER and ch <= CHAR_F_UPPER:
                value = value * 16 + UInt32(ch - CHAR_A_UPPER + 10)
            else:
                raise _regex_error(
                    "Invalid hex digit '" + byte_char(ch) + "'",
                    self.pos - 1,
                )
        return value

    def _parse_brace_hex(mut self, esc: String = "\\x{...}") raises -> UInt32:
        """PCRE's \\x{...} and the \\u{...} of JavaScript and Rust (`esc`
        names the one being read, for the messages): one to six hex
        digits between braces. The caller has consumed the '{'."""
        var value: UInt32 = 0
        var ndig = 0
        while not self._at_end() and self._peek() != CHAR_RBRACE:
            var ch = self._advance()
            if ch >= CHAR_ZERO and ch <= CHAR_NINE:
                value = value * 16 + UInt32(ch - CHAR_ZERO)
            elif ch >= CHAR_A_LOWER and ch <= CHAR_F_LOWER:
                value = value * 16 + UInt32(ch - CHAR_A_LOWER + 10)
            elif ch >= CHAR_A_UPPER and ch <= CHAR_F_UPPER:
                value = value * 16 + UInt32(ch - CHAR_A_UPPER + 10)
            else:
                raise _regex_error("Invalid hex digit in " + esc, self.pos - 1)
            ndig += 1
            if ndig > 6:
                raise _regex_error(esc + " escape too long", self.pos)
        if ndig == 0:
            raise _regex_error("Empty " + esc + " escape", self.pos)
        self._expect(CHAR_RBRACE)
        if value > 0x10FFFF:
            raise _regex_error(esc + " value above U+10FFFF", self.pos - 1)
        return value

    def _parse_brace_octal(mut self) raises -> UInt32:
        """PCRE's \\o{...}: octal digits between braces, any number of
        them. The caller has consumed the '{'."""
        var value: UInt32 = 0
        var ndig = 0
        while not self._at_end() and self._peek() != CHAR_RBRACE:
            var ch = self._advance()
            if ch < CHAR_ZERO or ch > CHAR_SEVEN:
                raise _regex_error(
                    "Invalid octal digit in \\o{...}", self.pos - 1
                )
            value = value * 8 + UInt32(ch - CHAR_ZERO)
            ndig += 1
            if value > 0x10FFFF:
                raise _regex_error(
                    "\\o{...} value above U+10FFFF", self.pos - 1
                )
        if ndig == 0:
            raise _regex_error("Empty \\o{...} escape", self.pos)
        self._expect(CHAR_RBRACE)
        return value

    def _check_scalar(self, cp: UInt32, at: Int) raises:
        """A surrogate or a value above U+10FFFF is no character: Rust's
        rule. `at` is where the escape begins."""
        if cp > 0x10FFFF or (cp >= 0xD800 and cp <= 0xDFFF):
            raise _regex_error("Escape is not a Unicode scalar value", at)

    def _code_point(mut self, cp: UInt32, at: Int) raises -> Int:
        """The atom of `\\x{...}`, `\\uHHHH`, `\\UHHHHHHHH` or `\\o{...}`:
        that character in both modes, as if it had been written as itself
        (`_literal_char`). In byte mode only `\\xHH` and `\\ooo` are bytes."""
        self._check_scalar(cp, at)
        if cp < 0x80 or self.inline_flags.unicode():
            return self.ast.add_node(ASTNode.literal(cp))
        var bytes = utf8_encode(Int(cp))
        var first = self.ast.add_node(ASTNode.literal(UInt32(bytes[0])))
        self.char_tail = len(bytes) - 1
        for i in range(1, len(bytes)):
            _ = self.ast.add_node(ASTNode.literal(UInt32(bytes[i])))
        return first

    def _class_code_point(self, cp: UInt32, at: Int) raises -> UInt32:
        """The same escapes as a class member. A byte-mode class holds
        bytes, so a character above U+007F has no place in one."""
        self._check_scalar(cp, at)
        if cp >= 0x80 and not self.inline_flags.unicode():
            raise _regex_error(
                (
                    "Code point > U+007F in a class needs UTF-8 mode —"
                    " prefix the pattern with (?u) or (*UTF8), or write a"
                    " byte as \\xHH"
                ),
                at,
            )
        return cp

    def _utf8_tail(mut self, lead: Byte) -> UInt32:
        """Codepoint of the UTF-8 sequence whose lead byte (>= 0xC0) was
        just consumed: reads its 1-3 continuation bytes, stopping early at
        the end of the pattern."""
        var extra = 1
        var cp = UInt32(lead) & 0x1F
        if lead >= 0xF0:
            extra = 3
            cp = UInt32(lead) & 0x07
        elif lead >= 0xE0:
            extra = 2
            cp = UInt32(lead) & 0x0F
        for _ in range(extra):
            if self._at_end():
                break
            cp = (cp << 6) | (UInt32(self._advance()) & 0x3F)
        return cp

    def _utf8_len(self, at: Int) -> Int:
        """The length of the UTF-8 character that begins at byte `at` of the
        pattern, or 1 when none does (a stray continuation byte, a sequence
        that is cut short, overlong, a surrogate or above U+10FFFF)."""
        var p = Raw(self.pattern.unsafe_ptr())
        var lead = p[unsafe_offset=at]
        if lead < 0xC2 or lead > 0xF4:
            return 1
        var n = 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4
        if at + n > len(self.pattern):
            return 1
        var second = p[unsafe_offset=at + 1]
        var lo = 0xA0 if lead == 0xE0 else 0x90 if lead == 0xF0 else 0x80
        var hi = 0x9F if lead == 0xED else 0x8F if lead == 0xF4 else 0xBF
        if Int(second) < lo or Int(second) > hi:
            return 1
        for i in range(2, n):
            if p[unsafe_offset=at + i] & 0xC0 != 0x80:
                return 1
        return n

    def _literal_char(mut self, lead: Byte) -> Int:
        """The atom of the character whose first byte was just consumed.

        In UTF-8 mode that is one LITERAL, the codepoint. In byte mode it
        is one LITERAL per byte, in a row, of which this is the first:
        `char_tail` counts the others, and only a quantifier makes one node
        of them (`é+` is `(?:é)+`). Without one the tree is that of the
        bytes, so a word with such a character in it stays a plain
        literal. A byte that begins no character is an atom by itself."""
        if lead >= 0xC0 and self.inline_flags.unicode():
            return self.ast.add_node(ASTNode.literal(self._utf8_tail(lead)))
        var first = self.ast.add_node(ASTNode.literal(UInt32(lead)))
        if lead >= 0xC0:
            self.char_tail = self._utf8_len(self.pos - 1) - 1
            for _ in range(self.char_tail):
                _ = self.ast.add_node(ASTNode.literal(UInt32(self._advance())))
        return first

    def _parse_control(mut self) raises -> UInt32:
        """`\\cX`, after the `c`. PCRE/Perl formula: uppercase X, then XOR
        0x40 (identical to & 0x1F for letters, differs for punctuation:
        \\c{ is ';', \\c; is '{')."""
        if self._at_end():
            raise _regex_error("Expected character after \\c", self.pos - 1)
        var ctrl = Int(self._advance())
        if ctrl >= 97 and ctrl <= 122:
            ctrl -= 32
        return UInt32(ctrl ^ 0x40)

    def _skip_verbose(mut self):
        """Skip whitespace and # comments when verbose mode is active."""
        if not self.inline_flags.verbose():
            return
        while not self._at_end():
            var ch = self._peek()
            if ch == CHAR_HASH:
                # Skip until end of line
                while not self._at_end() and self._peek() != CHAR_NEWLINE:
                    self.pos += 1
            elif (
                ch == CHAR_SPACE
                or ch == CHAR_TAB
                or ch == CHAR_NEWLINE
                or ch == CHAR_CR
                or ch == CHAR_VTAB
                or ch == CHAR_FF
            ):
                # Python/PCRE strip ALL whitespace in verbose mode,
                # vertical tab and form feed included.
                self.pos += 1
            else:
                break

    def _parse_atom(mut self) raises -> Int:
        """atom = CHAR | '.' | '[' charset ']' | '(' regex ')' | '\\\\' ESCAPE | '^' | '$'

        Never entered at the end of the pattern: `_parse_concat` tests
        `_at_end()` before every `_parse_quantified`, the only caller.
        """
        assert not self._at_end(), "_parse_atom at end of pattern"
        if self.in_quote:
            # Between \Q and \E every character is itself.
            self.content_seen = True
            return self._literal_char(self._advance())
        var ch = self._peek()
        if ch != CHAR_LPAREN:
            # Any non-group atom is content; groups decide for themselves
            # in _parse_group (comments and bare flag groups don't count).
            self.content_seen = True
        if ch == CHAR_DOT:
            self.pos += 1
            return self.ast.add_node(ASTNode.dot())
        elif ch == CHAR_LBRACKET:
            return self._parse_char_class()
        elif ch == CHAR_LPAREN:
            return self._parse_group()
        elif ch == CHAR_BACKSLASH:
            return self._parse_escape()
        elif ch == CHAR_CARET:
            self.pos += 1
            return self.ast.add_node(ASTNode.anchor(AstAnchor.bol))
        elif ch == CHAR_DOLLAR:
            self.pos += 1
            return self.ast.add_node(ASTNode.anchor(AstAnchor.eol))
        elif ch == CHAR_STAR or ch == CHAR_PLUS or ch == CHAR_QUESTION:
            raise _regex_error(
                "Quantifier without preceding element",
                self.pos,
            )
        else:
            self.pos += 1
            return self._literal_char(ch)

    def _consume_verbs(mut self) raises:
        """Consume the leading `(*UTF8)`, `(*UCP)`, `(*ANYCRLF)` and
        `(*LF)` verbs.

        PCRE and Hyperscan spell UTF-8 mode this way; `(?u)` is the same
        switch in this library's inline-flag syntax. `(*UCP)` has no
        inline letter (as in PCRE): it sets `RegexFlags.UCP`.
        `(*ANYCRLF)` is `(?R)`; `(*LF)` is the default, and undoes an
        `(*ANYCRLF)` before it (PCRE takes the last one).
        """
        while (
            self.pos + 2 < len(self.pattern)
            and self.pattern.unsafe_get(self.pos) == CHAR_LPAREN
            and self.pattern.unsafe_get(self.pos + 1) == CHAR_STAR
        ):
            var close = self.pos + 2
            while (
                close < len(self.pattern)
                and self.pattern.unsafe_get(close) != CHAR_RPAREN
            ):
                close += 1
            if close >= len(self.pattern):
                return
            var name = String("")
            for i in range(self.pos + 2, close):
                name += byte_char(self.pattern.unsafe_get(i))
            if name == "UTF8" or name == "UTF":
                self.inline_flags = RegexFlags(
                    self.inline_flags.value | RegexFlags.UNICODE
                )
                self.pos = close + 1
            elif name == "UCP":
                self.inline_flags = RegexFlags(
                    self.inline_flags.value | RegexFlags.UCP
                )
                self.pos = close + 1
            elif name == "ANYCRLF" or name == "LF":
                self.inline_flags = RegexFlags(
                    (self.inline_flags.value & ~RegexFlags.CRLF)
                    | (RegexFlags.CRLF if name == "ANYCRLF" else 0)
                )
                self.pos = close + 1
            elif (
                name == "CR" or name == "CRLF" or name == "ANY" or name == "NUL"
            ):
                raise _unsupported(
                    "(*" + name + ")",
                    (
                        "a PCRE newline convention; (*ANYCRLF) ends lines at"
                        " \\r\\n, \\r and \\n, and (*LF), the default, at \\n"
                    ),
                    self.pos,
                )
            else:
                raise _unsupported(
                    "(*" + name + ")",
                    (
                        "a PCRE verb; only a leading (*UTF8), (*UTF), (*UCP),"
                        " (*ANYCRLF) or (*LF) is read"
                    ),
                    self.pos,
                )

    def _parse_group(mut self) raises -> Int:
        """Parse a group: (regex), (?:regex), (?=), (?!), (?<=), (?<!), (?P<name>).
        """
        self.pos += 1  # consume '('

        if not self._at_end() and self._peek() == CHAR_STAR:
            # `(*VERB)` past the start of the pattern: PCRE's backtracking
            # control ((*SKIP), (*FAIL), (*COMMIT), ...). Without a
            # closing parenthesis it is no verb, and the grammar reports
            # the `*`.
            var close = self.pos + 1
            while (
                close < len(self.pattern)
                and self.pattern.unsafe_get(close) != CHAR_RPAREN
            ):
                close += 1
            if close < len(self.pattern):
                var verb = StringSpan(
                    unsafe_from_utf8=self.pattern[self.pos + 1 : close]
                )
                if (
                    verb == "UTF8"
                    or verb == "UTF"
                    or verb == "UCP"
                    or verb == "ANYCRLF"
                    or verb == "LF"
                ):
                    raise _regex_error(
                        "(*"
                        + String(verb)
                        + ") must come first in the pattern",
                        self.pos - 1,
                    )
                raise _unsupported(
                    string_of(self.pattern[self.pos - 1 : close + 1]),
                    "a PCRE backtracking verb",
                    self.pos - 1,
                )

        var was_content_seen = self.content_seen
        self.content_seen = True
        var group_index = -1  # -1 = non-capturing by default

        # Check for group modifiers
        if not self._at_end() and self._peek() == CHAR_QUESTION:
            self.pos += 1  # consume '?'
            if self._at_end():
                raise _regex_error(
                    "Unexpected end of pattern after '(?'", self.pos
                )
            var modifier = self._peek()
            if modifier == CHAR_GREATER_THAN:
                self.pos += 1  # consume '>'
                var inner = self._parse_alternation()
                self._expect(CHAR_RPAREN)
                return self._atomic(inner)
            if modifier == CHAR_LPAREN:
                return self._parse_conditional()
            # Constructs of other engines that this one does not have,
            # each named where it would be parsed.
            if modifier == CHAR_PIPE:
                raise _unsupported(
                    "(?|...)", "branch reset group", self.pos - 2
                )
            if modifier == CHAR_R_UPPER and was_content_seen:
                # At the head `(?R)` is a flag group (Rust's CRLF mode);
                # there it cannot be meant as recursion, which would not
                # end. `(?R:...)` and `(?Ri:...)` are flags anywhere.
                if (
                    self.pos + 1 < len(self.pattern)
                    and self.pattern.unsafe_get(self.pos + 1) == CHAR_RPAREN
                ):
                    raise self._call_error()
            if (
                modifier == CHAR_AMPERSAND
                or Self._is_digit(modifier)
                or (
                    (modifier == CHAR_PLUS or modifier == CHAR_MINUS)
                    and self.pos + 1 < len(self.pattern)
                    and Self._is_digit(self.pattern.unsafe_get(self.pos + 1))
                )
            ):
                raise self._call_error()
            if modifier == CHAR_HASH:
                # (?# comment) — consumed and contributes nothing. An
                # empty CONCAT is what the NFA builder turns into
                # epsilon, so the comment disappears entirely. Comments
                # are not content for the global-flag position rule.
                self.content_seen = was_content_seen
                self.pos += 1  # consume '#'
                while not self._at_end() and self._peek() != CHAR_RPAREN:
                    self.pos += 1
                self._expect(CHAR_RPAREN)
                self.bare_group = True
                var empty = ASTNode(ASTNodeKind.concat)
                return self.ast.add_node(empty^)
            if modifier == CHAR_COLON:
                self.pos += 1  # consume ':'
                # Non-capturing group — group_index stays -1
            elif modifier == CHAR_EQUALS:
                self.pos += 1  # consume '='
                var inner = self._parse_alternation()
                self._expect(CHAR_RPAREN)
                return self.ast.add_node(ASTNode.lookahead(inner, False))
            elif modifier == CHAR_BANG:
                self.pos += 1  # consume '!'
                var inner = self._parse_alternation()
                self._expect(CHAR_RPAREN)
                return self.ast.add_node(ASTNode.lookahead(inner, True))
            elif modifier == CHAR_LESS_THAN:
                self.pos += 1  # consume '<'
                if self._at_end():
                    raise _regex_error("Unexpected end after '(?<'", self.pos)
                var next_ch = self._peek()
                if next_ch == CHAR_EQUALS:
                    self.pos += 1  # consume '='
                    return self._parse_lookbehind(False)
                elif next_ch == CHAR_BANG:
                    self.pos += 1  # consume '!'
                    return self._parse_lookbehind(True)
                else:
                    # (?<name>...): the PCRE / .NET / JS / Rust spelling
                    # of (?P<name>...). `(?<=` and `(?<!` were taken
                    # above, and neither '=' nor '!' can start a name.
                    group_index = self._open_named_group(CHAR_GREATER_THAN)
            elif modifier == CHAR_SQUOTE:
                # (?'name'...): the PCRE / Perl / .NET spelling.
                self.pos += 1  # consume the opening quote
                group_index = self._open_named_group(CHAR_SQUOTE)
            elif modifier == CHAR_P_UPPER:
                self.pos += 1  # consume 'P'
                if not self._at_end() and self._peek() == CHAR_EQUALS:
                    # (?P=name): Python's named backreference.
                    self.pos += 1  # consume '='
                    return self._parse_named_backref(CHAR_RPAREN, "(?P=...)")
                if not self._at_end() and self._peek() == CHAR_GREATER_THAN:
                    # (?P>name): Python-style spelling of a PCRE call.
                    self.pos -= 1
                    raise self._call_error()
                self._expect(CHAR_LESS_THAN)
                group_index = self._open_named_group(CHAR_GREATER_THAN)
            elif Self._is_flag_char(modifier) or modifier == CHAR_MINUS:
                # Inline flags: (?i), (?m), (?s), (?x), (?i-m), (?-i), etc.
                var at = self.pos
                var was_ungreedy = self.ungreedy
                var add_flags, remove_flags = self._parse_inline_flags()
                if modifier == CHAR_MINUS and self.pos == at + 1:
                    raise _regex_error("Expected a flag after '(?-'", self.pos)
                if remove_flags.version1() or (
                    add_flags.version1()
                    and not self._at_end()
                    and self._peek() == CHAR_COLON
                ):
                    # The class syntax is one decision for the whole
                    # pattern (the `regex` module's rule for its version
                    # flags): it cannot be scoped or switched off.
                    raise _regex_error(
                        (
                            "V1 is a global flag: write (?V1) once, at the"
                            " start of the pattern"
                        ),
                        self.pos,
                    )
                if not self._at_end() and self._peek() == CHAR_RPAREN:
                    # (?flags) or (?-flags): before any content a flag of
                    # the pattern, behind it one of the rest of the group.
                    self.bare_group = True
                    if was_content_seen:
                        self._check_midway(at)
                        self.pos += 1  # consume ')'
                        self._switch_flags(add_flags, remove_flags)
                        return -1  # no node: `_parse_concat` drops it
                    self.content_seen = was_content_seen
                    self.pos += 1  # consume ')'
                    self.inline_flags = RegexFlags(
                        (self.inline_flags.value | add_flags.value)
                        & ~remove_flags.value
                    )
                    self.head_flags = self.inline_flags
                    var node = ASTNode.concat(List[Int]())
                    return self.ast.add_node(node^)
                elif not self._at_end() and self._peek() == CHAR_COLON:
                    self.pos += 1  # consume ':'
                    # Temporarily apply verbose change during inner parse
                    var saved_flags = self.inline_flags
                    self.inline_flags = RegexFlags(
                        (self.inline_flags.value | add_flags.value)
                        & ~remove_flags.value
                    )
                    var inner = self._parse_alternation()
                    self.inline_flags = saved_flags
                    self.ungreedy = was_ungreedy
                    self._expect(CHAR_RPAREN)
                    return self.ast.add_node(
                        ASTNode.scoped_flags(inner, add_flags, remove_flags)
                    )
                else:
                    raise _regex_error(
                        "Expected ')' or ':' after inline flags",
                        self.pos,
                    )
            else:
                raise _regex_error(
                    "Unknown group modifier '(?" + byte_char(modifier) + "'",
                    self.pos - 1,
                )
        else:
            # Capturing group
            self.ast.group_count += 1
            group_index = self.ast.group_count

        var inner = self._parse_alternation()
        self._expect(CHAR_RPAREN)

        if group_index == -1:
            # Non-capturing: just return the inner node directly
            return inner

        return self.ast.add_node(ASTNode.group(inner, group_index))

    def _check_midway(self, at: Int) raises:
        """Refuse a flag group behind content, its letters from `at` to the
        cursor, that cannot mean what it says there."""
        for i in range(at, self.pos):
            if self.pattern.unsafe_get(i) == CHAR_V_UPPER:
                raise _regex_error(
                    (
                        "V1 is a global flag: write (?V1) once, at the"
                        " start of the pattern"
                    ),
                    self.pos,
                )

    def _parse_lookbehind(mut self, negated: Bool) raises -> Int:
        """A lookbehind, after its `(?<=` or `(?<!`."""
        var outer = self.lookbehind_groups
        self.lookbehind_groups = self.ast.group_count
        var inner = self._parse_alternation()
        self.lookbehind_groups = outer
        self._expect(CHAR_RPAREN)
        return self.ast.add_node(ASTNode.lookbehind(inner, negated))

    def _parse_conditional(mut self) raises -> Int:
        """`(?(N)yes|no)`, `(?(name)yes|no)`, and PCRE's `(?(<name>)...)`
        and `(?('name')...)`, with the position at the condition's `(`.

        Python's rules: a number may name a group that opens later (it is
        checked at the end of the parse), a name must be defined to the
        left, each branch is one sequence, and `|no` is optional.

        With no branch at all, `(?(N))` is the condition as an assertion:
        it fails when group N has not been captured (Rust's fancy-regex;
        to Python it would say nothing)."""
        var at = self.pos - 2
        self.pos += 1  # consume '('
        if not self._at_end() and (
            self._peek() == CHAR_QUESTION or self._peek() == CHAR_STAR
        ):
            raise _unsupported(
                "(?(?=...)yes|no)", "conditional on an assertion", at
            )
        var term = CHAR_RPAREN
        if not self._at_end() and self._peek() == CHAR_LESS_THAN:
            term = CHAR_GREATER_THAN
        elif not self._at_end() and self._peek() == CHAR_SQUOTE:
            term = CHAR_SQUOTE
        if term != CHAR_RPAREN:
            self.pos += 1
        var name_at = self.pos
        var group: Int
        var digits = self.pos
        while digits < len(self.pattern) and Self._is_digit(
            self.pattern.unsafe_get(digits)
        ):
            digits += 1
        if (
            term == CHAR_RPAREN
            and digits > self.pos
            and digits < len(self.pattern)
            and self.pattern.unsafe_get(digits) == CHAR_RPAREN
        ):
            group = self._parse_int()
            if group < 1:
                raise _regex_error(
                    "Invalid group reference 0 in a conditional", name_at
                )
            if group > self.ast.group_count:
                self.cond_refs.append(group)
                self.cond_refs.append(name_at)
        else:
            var name = self._parse_group_name(term)
            group = self.ast.group_names.find(name)
            if group < 0:
                raise _regex_error(
                    "Unknown group name '" + name + "' in a conditional",
                    name_at,
                )
            if term != CHAR_RPAREN:
                self._expect(term)
        self._expect(CHAR_RPAREN)
        if self.lookbehind_groups >= 0 and group > self.lookbehind_groups:
            # Python's rule, for a group opened inside the lookbehind.
            raise _regex_error(
                (
                    "a conditional inside a lookbehind cannot test a group"
                    " opened in or after that lookbehind"
                ),
                name_at,
            )
        if group not in self.ast.cond_groups:
            self.ast.cond_groups.append(group)
        var outer = self._enter_scope()
        var yes = self._parse_concat()
        var no: Int
        if not self._at_end() and self._peek() == CHAR_PIPE:
            self.pos += 1
            no = self._parse_concat()
            if not self._at_end() and self._peek() == CHAR_PIPE:
                raise _regex_error(
                    (
                        "a conditional has more than two branches; group"
                        " the alternation: (?(1)(?:a|b)|c)"
                    ),
                    self.pos,
                )
        else:
            no = self.ast.add_node(ASTNode.concat(List[Int]()))
        self._leave_scope(outer)
        self._expect(CHAR_RPAREN)
        if self._is_empty_concat(yes) and self._is_empty_concat(no):
            # The class without a member: nothing matches it.
            no = self.ast.add_node(
                ASTNode.char_class(self.ast.add_charset(CharSet()))
            )
        return self.ast.add_node(ASTNode.conditional(group, yes, no))

    def _is_empty_concat(self, node_idx: Int) -> Bool:
        ref node = self.ast.nodes[node_idx]
        return node.kind == ASTNodeKind.concat and len(node.children) == 0

    def _call_error(self) -> Error:
        """`(?R)`, `(?1)`, `(?-1)`, `(?&name)`, `(?P>name)`: recursion
        into the whole pattern or a call of one group (PCRE, Perl, the
        `regex` module). The position is just past the `(?`; the error
        quotes the construct through its closing parenthesis."""
        var close = self.pos
        while (
            close < len(self.pattern)
            and self.pattern.unsafe_get(close) != CHAR_RPAREN
        ):
            close += 1
        var text = string_of(self.pattern[self.pos - 2 : close])
        if close < len(self.pattern):
            text += ")"
        if self.pattern.unsafe_get(self.pos) == CHAR_R_UPPER:
            return _regex_error(
                text
                + " (recursion) is not supported; for CRLF mode put (?R) at"
                " the start of the pattern or use (?R:...)",
                self.pos - 2,
            )
        return _unsupported(text, "subroutine call", self.pos - 2)

    def _parse_one_flag(mut self) -> Int:
        """Consume one flag and return its bitmask, 0 if not a flag, or -1
        for a flag that sets nothing (`V0`, the default class syntax).
        """
        var ch = self._peek()
        if ch == CHAR_I_LOWER:
            self.pos += 1
            return RegexFlags.IGNORECASE
        elif ch == CHAR_M_LOWER:
            self.pos += 1
            return RegexFlags.MULTILINE
        elif ch == CHAR_S_LOWER:
            self.pos += 1
            return RegexFlags.DOTALL
        elif ch == CHAR_X_LOWER:
            self.pos += 1
            return RegexFlags.VERBOSE
        elif ch == CHAR_U_LOWER:
            self.pos += 1
            return RegexFlags.UNICODE
        elif ch == CHAR_R_UPPER:
            self.pos += 1
            return RegexFlags.CRLF
        elif ch == CHAR_V_UPPER and self.pos + 1 < len(self.pattern):
            # V0 / V1: the `regex` module's class-syntax version.
            var digit = self.pattern.unsafe_get(self.pos + 1)
            if digit == CHAR_ZERO or digit == CHAR_ONE:
                self.pos += 2
                return RegexFlags.VERSION1 if digit == CHAR_ONE else -1
        return 0

    def _parse_inline_flags(
        mut self,
    ) raises -> Tuple[RegexFlags, RegexFlags]:
        """Parse inline flag chars (i, m, s, x, u, R, a, U) with optional
        removal via '-'.

        Returns (add_flags, remove_flags) for the flags that have a bit.
        Two do not: `a` (Python's ASCII flag) switches (*UCP) off, and
        is otherwise accepted without effect — \\d \\w \\s \\b are ASCII
        already; `U` switches `self.ungreedy` here, on or off, and the
        caller restores it at the end of a scoped group.
        """
        var add_val = 0
        var remove_val = 0

        # Collect flags to add
        while not self._at_end():
            if self._peek() == CHAR_A_LOWER:
                self.pos += 1
                if self.inline_flags.ucp():
                    remove_val |= RegexFlags.UCP
                continue
            if self._peek() == CHAR_U_UPPER:
                self.pos += 1
                self.ungreedy = True
                continue
            var bit = self._parse_one_flag()
            if bit == 0:
                break
            if bit > 0:
                add_val |= bit

        # Collect flags to remove after '-'
        if not self._at_end() and self._peek() == CHAR_MINUS:
            self.pos += 1  # consume '-'
            while not self._at_end():
                if self._peek() == CHAR_A_LOWER:
                    # Python refuses this too ("cannot turn off flags
                    # 'a', 'u' and 'L'").
                    raise _regex_error(
                        (
                            "(?-a) is not supported: \\d \\w \\s are ASCII"
                            " unless the pattern starts with"
                            " (*UCP)(*UTF8); \\p{...} names one Unicode"
                            " class"
                        ),
                        self.pos,
                    )
                if self._peek() == CHAR_U_UPPER:
                    self.pos += 1
                    self.ungreedy = False
                    continue
                var bit = self._parse_one_flag()
                if bit == 0:
                    break
                if bit > 0:
                    remove_val |= bit

        return (RegexFlags(add_val), RegexFlags(remove_val))

    def _open_named_group(mut self, term: Byte) raises -> Int:
        """A named group's name and its closing delimiter `term` — `>`
        for `(?P<name>` and `(?<name>`, a quote for `(?'name'` — with the
        position just after the opening delimiter. Registers the name and
        returns the new group's index."""
        var name_pos = self.pos
        var name = self._parse_group_name(term)
        self._expect(term)
        # Python's rule (and PCRE's without (?J)): one group per name. A
        # second definition used to replace the first silently, so
        # `\\g<name>` meant whichever came last.
        if self.ast.group_names.find(name) >= 0:
            raise _regex_error(
                "Redefinition of group name '" + name + "'", name_pos
            )
        self.ast.group_count += 1
        self.ast.group_names.add(name^, self.ast.group_count)
        return self.ast.group_count

    def _backreference(mut self, group_index: Int) -> Int:
        """The node of a reference to a group that exists. Whether that
        group is still open here is a property of the pattern text; a
        GROUP node is added when its group closes, so an open one has
        none yet."""
        var open = True
        for i in range(len(self.ast.nodes)):
            if (
                self.ast.nodes[i].kind == ASTNodeKind.group
                and self.ast.nodes[i].group_index == group_index
            ):
                open = False
                break
        if open and group_index not in self.ast.open_refs:
            self.ast.open_refs.append(group_index)
        return self.ast.add_node(ASTNode.backreference(group_index))

    def _parse_named_backref(mut self, term: Byte, form: String) raises -> Int:
        """A backreference by name, with the position at the name: reads
        it through the closing delimiter `term`. `form` spells the
        construct for the error message. The group must be defined to the
        left of the reference, as for a numbered one."""
        var name_pos = self.pos
        var name = self._parse_group_name(term)
        self._expect(term)
        var group = self.ast.group_names.find(name)
        if group >= 0:
            return self._backreference(group)
        raise _regex_error(
            "Unknown group name '" + name + "' in " + form, name_pos
        )

    def _parse_g_reference(mut self) raises -> Int:
        """`\\g`, after the `g`: a backreference by number, by relative
        number or by name.

            \\g<N>    \\g{N}    \\gN     group N
            \\g<-N>   \\g{-N}   \\g-N    the Nth group opened to the left
            \\g<name> \\g{name}         the group called `name`

        `\\g<...>` is Python's spelling (the `regex` module accepts it in
        a pattern); the brace, bare and relative forms are PCRE's and
        Perl's. A relative reference counts groups by their OPENING
        parenthesis, so inside a group `\\g{-1}` names that group itself
        (PCRE: "the most recently started group")."""
        var at = self.pos - 2  # the backslash
        var term = Byte(0)
        if not self._at_end() and self._peek() == CHAR_LESS_THAN:
            term = CHAR_GREATER_THAN
            self.pos += 1
        elif not self._at_end() and self._peek() == CHAR_LBRACE:
            term = CHAR_RBRACE
            self.pos += 1
        elif self._at_end() or not (
            Self._is_digit(self._peek()) or self._peek() == CHAR_MINUS
        ):
            raise _regex_error(
                "Expected '<', '{' or a group number after \\g", self.pos
            )
        var relative = False
        if not self._at_end() and self._peek() == CHAR_MINUS:
            relative = True
            self.pos += 1
            if self._at_end() or not Self._is_digit(self._peek()):
                raise _regex_error(
                    "Expected a group number after '-' in \\g", self.pos
                )
        if self._at_end() or not Self._is_digit(self._peek()):
            # Only a delimited form gets here: the bare one needed a digit.
            return self._parse_named_backref(
                term, "\\g<>" if term == CHAR_GREATER_THAN else "\\g{}"
            )
        var n = self._parse_int()
        if term != 0:
            self._expect(term)
        var written = string_of(self.pattern[at : self.pos])
        if relative:
            # group_count is the number of groups OPENED so far.
            if n < 1 or n > self.ast.group_count:
                raise _regex_error(
                    "Invalid relative backreference "
                    + written
                    + ": "
                    + String(self.ast.group_count)
                    + " group(s) open to its left",
                    at,
                )
            return self._backreference(self.ast.group_count - n + 1)
        if n < 1 or n > self.ast.group_count:
            raise _regex_error(
                "Invalid backreference " + written + ": group does not exist",
                self.pos - 1,
            )
        return self._backreference(n)

    def _parse_group_name(
        mut self, term: Byte = CHAR_GREATER_THAN
    ) raises -> String:
        """Parse a group name (letters, digits, underscores) up to, and
        not including, its closing delimiter `term`."""
        var start = self.pos
        while not self._at_end() and self._peek() != term:
            var ch = self._peek()
            if not (
                (ch >= CHAR_A_LOWER and ch <= CHAR_Z_LOWER)
                or (ch >= CHAR_A_UPPER and ch <= CHAR_Z_UPPER)
                or (ch >= CHAR_ZERO and ch <= CHAR_NINE)
                or ch == CHAR_UNDERSCORE
            ):
                raise _regex_error(
                    "Invalid group name: '" + byte_char(ch) + "'",
                    self.pos,
                )
            self.pos += 1
        if self.pos == start:
            raise _regex_error("Empty group name", self.pos)
        return string_of(self.pattern[start : self.pos])

    def _parse_escape(mut self) raises -> Int:
        """Parse a backslash escape sequence."""
        self.pos += 1  # consume '\\'
        if self._at_end():
            raise _regex_error(
                "Trailing backslash",
                self.pos - 1,
            )

        var ch = self._advance()

        # String anchors: \A, \z, \Z. Unlike ^ and $ these pin to the
        # STRING, so (?m) does not promote them (see AstAnchor.bos/eos).
        # \Z is Python's (end of string), not PCRE's before-trailing-\n.
        if ch == CHAR_A_UPPER:
            return self.ast.add_node(ASTNode.anchor(AstAnchor.bos))
        elif ch == CHAR_Z_LOWER or ch == CHAR_Z_UPPER:
            return self.ast.add_node(ASTNode.anchor(AstAnchor.eos))

        # Shorthand classes \h \d \w \s; the uppercase forms (\H \D \W
        # \S) are the complemented ones. \h is horizontal whitespace, as
        # in PCRE.
        if (
            ch == CHAR_H_LOWER
            or ch == CHAR_H_UPPER
            or ch == CHAR_D_LOWER
            or ch == CHAR_D_UPPER
            or ch == CHAR_W_LOWER
            or ch == CHAR_W_UPPER
            or ch == CHAR_S_LOWER
            or ch == CHAR_S
        ):
            var cs: CharSet
            if ch == CHAR_H_LOWER or ch == CHAR_H_UPPER:
                cs = CharSet()
                cs.add_range(UInt32(CHAR_SPACE), UInt32(CHAR_SPACE))
                cs.add_range(UInt32(CHAR_TAB), UInt32(CHAR_TAB))
            elif self._ucp_active():
                # (*UCP): the Unicode set, appended straight to `ranges`
                # for the reason the \p arm below gives.
                cs = CharSet()
                var uranges = self._ucp_shorthand(ch)
                for i in range(len(uranges) // 2):
                    cs.ranges.append(
                        CharRange(
                            UInt32(uranges[2 * i]), UInt32(uranges[2 * i + 1])
                        )
                    )
            elif ch == CHAR_D_LOWER or ch == CHAR_D_UPPER:
                cs = CharSet.digit()
            elif ch == CHAR_W_LOWER or ch == CHAR_W_UPPER:
                cs = CharSet.word()
            else:
                cs = CharSet.whitespace()
            cs.mark_plain(0)
            if ch <= CHAR_Z_UPPER:  # the uppercase forms
                cs.negate()
            var cs_idx = self.ast.add_charset(cs^)
            return self.ast.add_node(ASTNode.char_class(cs_idx))

        # Word boundary anchors
        if ch == CHAR_B_LOWER:
            return self.ast.add_node(ASTNode.anchor(self._word_edge(True)))
        elif ch == CHAR_B_UPPER:
            return self.ast.add_node(ASTNode.anchor(self._word_edge(False)))
        elif ch == CHAR_LESS_THAN:
            return self.ast.add_node(ASTNode.anchor(AstAnchor.word_start))
        elif ch == CHAR_GREATER_THAN:
            return self.ast.add_node(ASTNode.anchor(AstAnchor.word_end))

        # \N: any character but a newline, whatever (?s) says (PCRE,
        # Perl) — the class [^\n], or [^\r\n] in CRLF mode. `\N{3}` is
        # that three times; any other `\N{...}` would be a character by
        # name (Python, Perl) or by U+ number (PCRE), which this parser
        # does not have.
        if ch == CHAR_N_UPPER:
            if not self._at_end() and self._peek() == CHAR_LBRACE:
                var brace = self.pos
                var counted = self._try_parse_repetition()
                self.pos = brace  # the quantifier is _parse_quantified's
                if not counted[0]:
                    raise _regex_error(
                        (
                            "\\N{...} (a character by name or U+ number)"
                            " is not supported; write the code point as"
                            " \\x{...}"
                        ),
                        self.pos - 2,
                    )
            var ncs = CharSet()
            ncs.add_range(UInt32(CHAR_NEWLINE), UInt32(CHAR_NEWLINE))
            if self.inline_flags.crlf():
                ncs.add_range(UInt32(CHAR_CR), UInt32(CHAR_CR))
            ncs.negate()
            var nidx = self.ast.add_charset(ncs^)
            return self.ast.add_node(ASTNode.char_class(nidx))

        # \R: one line break (PCRE, Perl) — \r\n, or one of \n \x0b \f \r,
        # plus U+0085, U+2028 and U+2029 in UTF-8 mode. Lowered as the
        # ordinary alternation (?:\r\n|[\n-\r]) with \r\n first. PCRE's
        # is ATOMIC — once it has taken \r\n it never gives the \n back —
        # and this one is not, so `\R\n` matches "\r\n" here and not
        # there: an atomic group would take these patterns off the DFA
        # lanes (`\w+\R` over text without a line break went from linear
        # to quadratic). Byte mode leaves 0x85 out (PCRE's 8-bit mode has it):
        # the input is usually UTF-8, where 0x85 is a continuation byte.
        if ch == CHAR_R_UPPER:
            var cr = self.ast.add_node(ASTNode.literal(UInt32(CHAR_CR)))
            var lf = self.ast.add_node(ASTNode.literal(UInt32(CHAR_NEWLINE)))
            var pair = List[Int]()
            pair.append(cr)
            pair.append(lf)
            var crlf = self.ast.add_node(ASTNode.concat(pair^))
            var rcs = CharSet()
            rcs.add_range(UInt32(CHAR_NEWLINE), UInt32(CHAR_CR))
            if self.inline_flags.unicode():
                rcs.add_range(0x85, 0x85)
                rcs.add_range(0x2028, 0x2029)
            var ridx = self.ast.add_charset(rcs^)
            var arms = List[Int]()
            arms.append(crlf)
            arms.append(self.ast.add_node(ASTNode.char_class(ridx)))
            return self.ast.add_node(ASTNode.alternation(arms^))

        # PCRE / Perl escapes this engine has no counterpart for. \K
        # would move the reported match start, which the reverse-DFA
        # start walk and the span lanes cannot honour; \G needs a
        # previous-match position no verb threads through; \X needs
        # grapheme-break tables.
        if ch == CHAR_K_UPPER:
            raise _unsupported("\\K", "resetting the match start", self.pos - 2)
        if ch == CHAR_G_UPPER:
            raise _unsupported(
                "\\G", "anchor at the end of the previous match", self.pos - 2
            )
        if ch == CHAR_X_UPPER:
            raise _unsupported("\\X", "extended grapheme cluster", self.pos - 2)
        if ch == CHAR_V_UPPER:
            raise _no_vertical_class(self.pos - 2)

        # \e: the escape character, 0x1B (PCRE, Perl).
        if ch == CHAR_E_LOWER:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_ESC)))

        # \o{...}: a code point in octal (PCRE, Perl).
        if ch == CHAR_O_LOWER:
            var at = self.pos - 2
            self._expect(CHAR_LBRACE)
            return self._code_point(self._parse_brace_octal(), at)

        # Octal escapes: \0 plus up to two octal digits (Python's
        # reading: \0 = NUL, \07 = BEL, \012 = LF). A non-octal digit
        # stops the parse, so \08 is NUL followed by literal '8'.
        # Non-zero-leading forms (\1..\9) stay backreferences below.
        if ch == CHAR_ZERO:
            var cp = UInt32(0)
            var ndig = 0
            while (
                ndig < 2
                and not self._at_end()
                and self._peek() >= CHAR_ZERO
                and self._peek() <= CHAR_SEVEN
            ):
                cp = (cp << 3) | UInt32(self._advance() - CHAR_ZERO)
                ndig += 1
            return self.ast.add_node(ASTNode.literal(cp))

        # Digit escapes, Python's rule: exactly three octal digits form
        # an octal character escape (\101 is 'A'); otherwise one or two
        # digits form a backreference (\12 is group 12), which must
        # exist.
        if ch >= CHAR_ONE and ch <= CHAR_NINE:
            var d1 = Int(ch - CHAR_ZERO)
            # Peek at the following digits without consuming.
            var n_following = 0
            while (
                n_following < 2
                and self.pos + n_following < len(self.pattern)
                and Self._is_digit(
                    self.pattern.unsafe_get(self.pos + n_following)
                )
            ):
                n_following += 1
            if n_following == 2 and ch <= CHAR_SEVEN:
                var d2 = Int(self.pattern.unsafe_get(self.pos) - CHAR_ZERO)
                var d3 = Int(self.pattern.unsafe_get(self.pos + 1) - CHAR_ZERO)
                if d2 <= 7 and d3 <= 7:
                    var val = d1 * 64 + d2 * 8 + d3
                    if val > 255:
                        raise _regex_error(
                            "Octal escape outside 0-\\377",
                            self.pos - 2,
                        )
                    self.pos += 2
                    return self.ast.add_node(ASTNode.literal(UInt32(val)))
            var group_index = d1
            if n_following >= 1:
                # Python consumes both digits: \12 is group 12 (or an
                # error), never group 1 followed by a literal '2'.
                var d2 = Int(self.pattern.unsafe_get(self.pos) - CHAR_ZERO)
                self.pos += 1
                group_index = d1 * 10 + d2
            if group_index > self.ast.group_count:
                raise _regex_error(
                    "Invalid backreference \\"
                    + String(group_index)
                    + ": group does not exist",
                    self.pos - 2,
                )
            return self._backreference(group_index)

        # Backreferences by number, relative number or name: \g<...>,
        # \g{...}, \gN.
        if ch == CHAR_G_LOWER:
            return self._parse_g_reference()

        # Named backreferences, the PCRE / .NET / JS / Java / Ruby
        # spellings: \k<name>, \k'name', \k{name}.
        if ch == CHAR_K_LOWER:
            if not self._at_end() and self._peek() == CHAR_LESS_THAN:
                self.pos += 1
                return self._parse_named_backref(CHAR_GREATER_THAN, "\\k<>")
            elif not self._at_end() and self._peek() == CHAR_SQUOTE:
                self.pos += 1
                return self._parse_named_backref(CHAR_SQUOTE, "\\k''")
            elif not self._at_end() and self._peek() == CHAR_LBRACE:
                self.pos += 1
                return self._parse_named_backref(CHAR_RBRACE, "\\k{}")
            raise _regex_error(
                "Expected '<', a quote or '{' after \\k", self.pos
            )

        # Hex escapes: \xHH is a byte in byte mode, PCRE's \x{...} is a
        # code point in both modes.
        if ch == CHAR_X_LOWER:
            var at = self.pos - 2
            if not self._at_end() and self._peek() == CHAR_LBRACE:
                self.pos += 1  # consume '{'
                return self._code_point(self._parse_brace_hex(), at)
            var cp = self._parse_hex_digits(2)
            return self.ast.add_node(ASTNode.literal(cp))

        # Unicode escapes: \uHHHH, \u{...} (JavaScript, Rust — the same
        # value as \x{...}) and \UHHHHHHHH
        if ch == CHAR_U_LOWER:
            var at = self.pos - 2
            if not self._at_end() and self._peek() == CHAR_LBRACE:
                self.pos += 1  # consume '{'
                return self._code_point(self._parse_brace_hex("\\u{...}"), at)
            return self._code_point(self._parse_hex_digits(4), at)
        if ch == CHAR_U_UPPER:
            var at = self.pos - 2
            return self._code_point(self._parse_hex_digits(8), at)

        # Control character: \cX
        if ch == CHAR_C_LOWER:
            return self.ast.add_node(ASTNode.literal(self._parse_control()))

        # Unicode properties: \p{L}, \P{Nd}, \p{Greek}. The ranges are
        # CODEPOINT ranges, which only UTF-8 mode can compile (to byte
        # sequences). Byte mode refuses them below: its charsets test one
        # byte against the ranges, so `\p{L}` read each byte as a
        # Latin-1 letter and matched the lead byte of "é" alone.
        if ch == CHAR_P_LOWER or ch == CHAR_P_UPPER:
            var prop_at = self.pos - 2
            var negated_prop = ch == CHAR_P_UPPER
            var pname = self._parse_property_name()
            var known = True
            var pranges = unicode_property(pname, known)
            if not known:
                raise _regex_error(
                    "Unknown Unicode property '\\p{" + pname + "}'",
                    self.pos,
                )
            if not self.inline_flags.unicode():
                raise _regex_error(
                    (
                        "\\p{...} needs UTF-8 mode — prefix the pattern"
                        " with (?u) or (*UTF8)"
                    ),
                    prop_at,
                )
            var caret = pname.strip().startswith("^")
            if self.inline_flags.ignorecase() and (negated_prop or caret):
                # A negated set is the complement of what the set matches
                # under (?i), as `[^a]` is: folding the complement instead
                # gave `\\P{Lu}` every letter back.
                if caret:
                    pranges = negate_ranges(pranges)
                pranges = self._v1_fold(pranges)
                negated_prop = negated_prop != caret
            if negated_prop:
                pranges = negate_ranges(pranges)
            # Appending to `ranges` directly rather than through
            # `add_range`: that is a `mut self` method, and the comptime
            # interpreter copies the aggregate across every call — over
            # the 684 ranges of `\p{L}` (934 of `\p{Word}`) that is a
            # quadratic ~470k scalar copies for what is 684 appends.
            # `add_range` does nothing else but clear `bitmap_valid`, and
            # `parse()` builds every charset's bitmap once at the end.
            var pcs = CharSet()
            for i in range(len(pranges) // 2):
                pcs.ranges.append(
                    CharRange(
                        UInt32(pranges[2 * i]), UInt32(pranges[2 * i + 1])
                    )
                )
            var pidx = self.ast.add_charset(pcs^)
            return self.ast.add_node(ASTNode.char_class(pidx))

        # Literal character escapes
        if ch == CHAR_t:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_TAB)))
        elif ch == CHAR_n:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_NEWLINE)))
        elif ch == CHAR_r:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_CR)))
        elif ch == CHAR_F_LOWER:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_FF)))
        elif ch == CHAR_V_LOWER:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_VTAB)))
        elif ch == CHAR_A_LOWER:
            return self.ast.add_node(ASTNode.literal(UInt32(CHAR_BELL)))

        # Metacharacter escapes
        if (
            ch == CHAR_BACKSLASH
            or ch == CHAR_DOT
            or ch == CHAR_STAR
            or ch == CHAR_PLUS
            or ch == CHAR_QUESTION
            or ch == CHAR_LBRACKET
            or ch == CHAR_RBRACKET
            or ch == CHAR_LPAREN
            or ch == CHAR_RPAREN
            or ch == CHAR_PIPE
            or ch == CHAR_LBRACE
            or ch == CHAR_RBRACE
            or ch == CHAR_CARET
            or ch == CHAR_DOLLAR
        ):
            return self.ast.add_node(ASTNode.literal(UInt32(ch)))

        # Python's rule: an escaped ASCII letter or digit that is not a
        # recognized escape is an ERROR; anything else — `\-`, `\#`, `\@`,
        # a non-ASCII character — is that character.
        if (
            (ch >= CHAR_A_LOWER and ch <= CHAR_Z_LOWER)
            or (ch >= CHAR_A_UPPER and ch <= CHAR_Z_UPPER)
            or (ch >= CHAR_ZERO and ch <= CHAR_NINE)
        ):
            raise _regex_error(
                "Invalid escape sequence '\\" + byte_char(ch) + "'",
                self.pos - 2,
            )
        return self._literal_char(ch)

    def _word_edge(mut self, lower: Bool) raises -> AstAnchor:
        """The anchor behind `\\b` (`lower`) or `\\B`: with a name in braces
        one of Rust's word edges. A brace that starts like a repetition is
        left to the quantifier."""
        var plain = (
            AstAnchor.word_boundary if lower else AstAnchor.not_word_boundary
        )
        if self._at_end() or self._peek() != CHAR_LBRACE:
            return plain
        var brace = self.pos
        self.pos += 1
        var name = String()
        while True:
            self._skip_verbose()  # `(?x)`, between the letters too
            if self._at_end():
                break
            var ch = self._peek()
            var low = ch | 0x20
            if ch != CHAR_MINUS and (low < CHAR_A_LOWER or low > CHAR_Z_LOWER):
                break
            name += byte_char(ch)
            self.pos += 1
        if name == "" and not self._at_end():
            var ch = self._peek()
            if (
                self._is_digit(ch)
                or ch == CHAR_COMMA
                or ch == CHAR_SPACE
                and self._blanks_then_digit()
            ):
                self.pos = brace
                return plain
        if lower and not self._at_end() and self._peek() == CHAR_RBRACE:
            self.pos += 1
            if name == "start":
                return AstAnchor.word_start
            elif name == "end":
                return AstAnchor.word_end
            elif name == "start-half":
                return AstAnchor.word_start_half
            elif name == "end-half":
                return AstAnchor.word_end_half
        raise _regex_error(
            (
                "Expected \\b{start}, \\b{end}, \\b{start-half} or"
                " \\b{end-half} (\\{ is the character)"
            ),
            brace,
        )

    def _blanks_then_digit(self) -> Bool:
        """Is a digit next, blanks aside (`\\b{ 2}`)?"""
        var i = self.pos
        while (
            i < len(self.pattern) and self.pattern.unsafe_get(i) == CHAR_SPACE
        ):
            i += 1
        return i < len(self.pattern) and self._is_digit(
            self.pattern.unsafe_get(i)
        )

    def _ucp_active(self) -> Bool:
        """True where `\\d \\w \\s` and the POSIX classes mean their
        Unicode sets: under (*UCP), in UTF-8 mode (a `(?-u:...)` scope
        keeps the ASCII ones — its classes are byte classes)."""
        return self.inline_flags.ucp() and self.inline_flags.unicode()

    @staticmethod
    def _property(spec: String) -> List[Int]:
        """Ranges of a property the tables are known to hold."""
        var ok = True
        return unicode_property(spec, ok)

    @staticmethod
    def _ucp_shorthand(letter: Byte) -> List[Int]:
        """The Unicode set of `\\d`, `\\w` or `\\s` (either case of
        `letter`; the caller complements for the upper-case forms). They
        are those of Rust's `regex` and of UTS #18:

            \\d  Nd
            \\w  Alphabetic | M | Nd | Pc | Join_Control
            \\s  White_Space

        Python's `\\w` is L | N | '_' instead (no marks, but U+00B2), and
        its `\\s` has U+001C-001F as well. `\\b` reads the same word set
        (`ucp_word_ranges`)."""
        if letter == CHAR_D_LOWER or letter == CHAR_D_UPPER:
            return Self._property("gc=nd")
        if letter == CHAR_W_LOWER or letter == CHAR_W_UPPER:
            return ucp_word_ranges()
        return Self._property("whitespace=y")

    @staticmethod
    def _posix_class_ucp(name: String, mut known: Bool) -> List[Int]:
        """The Unicode set of POSIX class `name` under (*UCP). `digit`,
        `word` and `space` are `\\d`, `\\w` and `\\s`; the others are
        what the `regex` module gives the same name: `alnum` Alphabetic |
        Nd (so it contains `digit`), `punct` its bracket class (P, and S
        outside Alphabetic: every ASCII `[:punct:]` character is still
        one), `xdigit` and `ascii` unchanged."""
        known = True
        if name == "alpha":
            return Self._property("alphabetic=y")
        elif name == "digit":
            return Self._ucp_shorthand(CHAR_D_LOWER)
        elif name == "alnum":
            return ranges_combine(
                Self._property("alphabetic=y"),
                Self._property("gc=nd"),
                RANGES_UNION,
            )
        elif name == "upper":
            return Self._property("uppercase=y")
        elif name == "lower":
            return Self._property("lowercase=y")
        elif name == "space":
            return Self._ucp_shorthand(CHAR_S_LOWER)
        elif name == "blank":
            return Self._property("blank=y")
        elif name == "punct":
            return Self._property("posixpunct=y")
        elif name == "xdigit":
            return [48, 57, 65, 70, 97, 102]
        elif name == "word":
            return Self._ucp_shorthand(CHAR_W_LOWER)
        elif name == "cntrl":
            return Self._property("gc=cc")
        elif name == "print":
            return Self._property("print=y")
        elif name == "graph":
            return Self._property("graph=y")
        elif name == "ascii":
            return [0, 127]
        known = False
        return List[Int]()

    def _parse_property_name(mut self) raises -> String:
        """The name after `\\p` / `\\P`: everything between braces
        (`\\p{Lu}`, `\\p{Script=Greek}`, `\\p{^L}` — `unicode_property`
        reads it), or one bare letter naming a major general category
        (`\\pL` is `\\p{L}`; Perl, PCRE2 and the `regex` module agree
        on exactly these seven)."""
        if not self._at_end() and self._peek() != CHAR_LBRACE:
            var c = Int(self._peek())
            if (
                c == 0x43  # C
                or (c >= 0x4C and c <= 0x4E)  # L M N
                or c == 0x50  # P
                or c == 0x53  # S
                or c == 0x5A  # Z
            ):
                self.pos += 1
                return byte_char(Byte(c))
            raise _regex_error(
                (
                    "Expected '{' or a one-letter general category"
                    " (C L M N P S Z) after \\p"
                ),
                self.pos,
            )
        self._expect(CHAR_LBRACE)
        var pname = String("")
        while not self._at_end() and self._peek() != CHAR_RBRACE:
            pname += byte_char(self._advance())
        self._expect(CHAR_RBRACE)
        return pname^

    def _class_property(mut self, mut props: List[Int]) raises:
        """A `\\p{..}` / `\\P{..}` member of a bracket class (or, in a V1
        set, any class escape: `\\d`, `\\W`, ...), at its backslash: its
        codepoint ranges are united into `props` (flat pairs, sorted and
        disjoint).

        The member is parsed by the atom arm of `_parse_escape` itself and
        the node it made is taken back, so a property means in a class
        exactly what it means outside one — names, `\\P`, errors, and the
        byte-mode reading all come from that one place."""
        var at = self.pos
        var had = len(self.ast.charsets)
        var node_idx = self._parse_escape()
        if (
            node_idx != len(self.ast.nodes) - 1
            or self.ast.nodes[node_idx].kind != ASTNodeKind.char_class
        ):
            raise _regex_error(
                "This escape is not a class of characters here", at
            )
        var pcs = self.ast.charsets[
            self.ast.nodes[node_idx].charset_index
        ].copy()
        _ = self.ast.nodes.pop()
        # A set that was in the pool before is an earlier atom's as well.
        if len(self.ast.charsets) > had:
            _ = self.ast.charsets.pop()
        # Raw pointers: a comptime List element costs ~100x a pointer
        # read, and `\\p{L}` is 684 ranges.
        var n = len(pcs.ranges)
        var flat = List[Int](unsafe_uninit_length=2 * n)
        var src = Raw(pcs.ranges.unsafe_ptr())
        var dst = Raw(flat.unsafe_ptr())
        var ordered = True
        for i in range(n):
            dst[unsafe_offset=2 * i] = Int(src[unsafe_offset=i].lo)
            dst[unsafe_offset=2 * i + 1] = Int(src[unsafe_offset=i].hi)
            if i > 0 and src[unsafe_offset=i].lo <= src[unsafe_offset=i - 1].hi:
                ordered = False
        if pcs.negated:
            flat = negate_ranges(flat)
        elif not ordered:
            # The ASCII shorthands list their ranges as written
            # (`\\w` is a-z, A-Z, 0-9, _); property tables are sorted.
            flat = normalize_ranges(flat)
        if len(props) == 0:
            props = flat^
        else:
            props = ranges_combine(props, flat, RANGES_UNION)

    def _parse_cc_codepoint(mut self) raises -> UInt32:
        """Parse one code-point value inside a char class (after consuming the
        leading char or backslash).  Does NOT handle shorthand classes like
        \\d/\\w/\\s — those must be detected before calling this helper.

        Consumes only single-codepoint escapes and literal bytes.
        Returns the code-point value as UInt32 — or `CC_NONE` when only
        `\\Q` / `\\E` marks stood before the end of the class.
        """
        var mark = self.pos
        if self._quote_marks():
            # Inside \Q...\E the member is the character itself. A `\E`
            # right behind it ends the run now, so that a following `-`
            # can make a range: `[\Qa\E-z]` is [a-z], as in PCRE.
            var quoted = self._quoted_char()
            _ = self._quote_marks()
            return quoted
        if self.pos != mark and (
            self._at_end() or self._peek() == CHAR_RBRACKET
        ):
            return CC_NONE
        var ch = self._advance()
        if ch != CHAR_BACKSLASH:
            # In UTF-8 mode a multi-byte character written directly in the
            # class is ONE member, not several. In byte mode each byte is
            # a member.
            if self.inline_flags.unicode() and ch >= 0xC0:
                return self._utf8_tail(ch)
            return UInt32(ch)

        # It is an escape
        if self._at_end():
            raise _regex_error(
                "Trailing backslash in character class", self.pos - 1
            )
        var esc = self._advance()
        if esc == CHAR_t:
            return UInt32(CHAR_TAB)
        elif esc == CHAR_n:
            return UInt32(CHAR_NEWLINE)
        elif esc == CHAR_r:
            return UInt32(CHAR_CR)
        # Control escapes every engine agrees on: in a class \b is
        # BACKSPACE (not a word boundary), \f is form feed, \v is the
        # vertical tab, \a is bell.
        elif esc == CHAR_B_LOWER:
            return UInt32(CHAR_BACKSPACE)
        elif esc == CHAR_F_LOWER:
            return UInt32(CHAR_FF)
        elif esc == CHAR_V_LOWER:
            return UInt32(CHAR_VTAB)
        elif esc == CHAR_A_LOWER:
            return UInt32(CHAR_BELL)
        elif esc == CHAR_E_LOWER:
            return UInt32(CHAR_ESC)
        elif esc == CHAR_O_LOWER:
            self._expect(CHAR_LBRACE)
            var at = self.pos - 3
            return self._class_code_point(self._parse_brace_octal(), at)
        # Python's in-class rule: ALL numeric escapes are octal
        # characters ([\101] is 'A', [\40] is ' ', [\012] is LF); \8
        # and \9 fall through to the bad-escape rejection below. This
        # resolves the old deliberately-unaligned reading that kept
        # [\012] as {NUL,'1','2'}.
        elif esc >= CHAR_ZERO and esc <= CHAR_SEVEN:
            var ocp = UInt32(esc - CHAR_ZERO)
            var ndig = 1
            while (
                ndig < 3
                and not self._at_end()
                and self._peek() >= CHAR_ZERO
                and self._peek() <= CHAR_SEVEN
            ):
                ocp = (ocp << 3) | UInt32(self._advance() - CHAR_ZERO)
                ndig += 1
            if ocp > 255:
                raise _regex_error(
                    "Octal escape outside 0-\\377 in character class",
                    self.pos - 1,
                )
            return ocp
        elif esc == CHAR_X_LOWER:
            var at = self.pos - 2
            if not self._at_end() and self._peek() == CHAR_LBRACE:
                self.pos += 1  # consume '{'
                return self._class_code_point(self._parse_brace_hex(), at)
            return self._parse_hex_digits(2)
        elif esc == CHAR_U_LOWER:
            var at = self.pos - 2
            if not self._at_end() and self._peek() == CHAR_LBRACE:
                self.pos += 1  # consume '{'
                return self._class_code_point(
                    self._parse_brace_hex("\\u{...}"), at
                )
            return self._class_code_point(self._parse_hex_digits(4), at)
        elif esc == CHAR_U_UPPER:
            var at = self.pos - 2
            return self._class_code_point(self._parse_hex_digits(8), at)
        elif esc == CHAR_C_LOWER:
            return self._parse_control()
        elif esc == CHAR_V_UPPER:
            raise _no_vertical_class(self.pos - 2)
        # Python's rule: an escaped ASCII letter or digit that is not a
        # recognized escape is an ERROR ([\p{L}] silently becoming the
        # literal set {p,{,L,}} was worse than a rejection). Escaped
        # punctuation stays literal ([\-], [\]], [\^], ...).
        if (
            (esc >= CHAR_A_LOWER and esc <= CHAR_Z_LOWER)
            or (esc >= CHAR_A_UPPER and esc <= CHAR_Z_UPPER)
            or (esc >= CHAR_ZERO and esc <= CHAR_NINE)
        ):
            raise _regex_error(
                "Invalid escape sequence '\\"
                + byte_char(esc)
                + "' in character class",
                self.pos - 2,
            )
        return UInt32(esc)

    @staticmethod
    def _posix_class(name: String, mut cs: CharSet) -> Bool:
        """Add a POSIX `[:name:]` class to `cs`. ASCII definitions, which
        is what byte mode can express. Returns False for an unknown name
        so the caller can report it rather than silently matching
        nothing."""
        if name == "alpha":
            cs.add_range(65, 90)
            cs.add_range(97, 122)
        elif name == "digit":
            cs.add_range(48, 57)
        elif name == "alnum":
            cs.add_range(48, 57)
            cs.add_range(65, 90)
            cs.add_range(97, 122)
        elif name == "upper":
            cs.add_range(65, 90)
        elif name == "lower":
            cs.add_range(97, 122)
        elif name == "space":
            cs.add_range(9, 13)
            cs.add_range(32, 32)
        elif name == "blank":
            cs.add_range(9, 9)
            cs.add_range(32, 32)
        elif name == "punct":
            cs.add_range(33, 47)
            cs.add_range(58, 64)
            cs.add_range(91, 96)
            cs.add_range(123, 126)
        elif name == "xdigit":
            cs.add_range(48, 57)
            cs.add_range(65, 70)
            cs.add_range(97, 102)
        elif name == "word":
            cs.add_range(48, 57)
            cs.add_range(65, 90)
            cs.add_range(95, 95)
            cs.add_range(97, 122)
        elif name == "cntrl":
            cs.add_range(0, 31)
            cs.add_range(127, 127)
        elif name == "print":
            cs.add_range(32, 126)
        elif name == "graph":
            cs.add_range(33, 126)
        elif name == "ascii":
            cs.add_range(0, 127)
        else:
            return False
        return True

    def _try_posix_class(
        mut self, mut cs: CharSet, mut props: List[Int]
    ) raises -> Bool:
        """At `[:`, consume a POSIX class and add it to `cs` — or, under
        (*UCP), unite its Unicode set into `props` (sorted disjoint
        pairs, like a `\\p` member).

        Returns False without consuming anything when the input is a
        plain `[` inside the class (which is a literal bracket), so the
        caller can fall through to normal parsing.
        """
        if self.in_quote or self._peek() != CHAR_LBRACKET:
            return False
        if self.pos + 1 >= len(self.pattern):
            return False
        if self.pattern.unsafe_get(self.pos + 1) != CHAR_COLON:
            return False
        var start = self.pos
        self.pos += 2  # consume '[:'
        var negated = False
        if not self._at_end() and self._peek() == CHAR_CARET:
            negated = True
            self.pos += 1
        var name = String("")
        while not self._at_end() and self._peek() != CHAR_COLON:
            name += byte_char(self._advance())
        # Expect ':]'
        if (
            self._at_end()
            or self.pos + 1 >= len(self.pattern)
            or self.pattern.unsafe_get(self.pos + 1) != CHAR_RBRACKET
        ):
            self.pos = start
            return False  # not actually a POSIX class; treat '[' literally
        self.pos += 2  # consume ':]'
        if self._ucp_active():
            var known = True
            var uranges = Self._posix_class_ucp(name, known)
            if not known:
                raise _regex_error(
                    "Unknown POSIX class '[:" + name + ":]'", start
                )
            if negated:
                # Folded first: see `\\P` in `_parse_escape`.
                uranges = negate_ranges(self._v1_fold(uranges))
            if len(props) == 0:
                props = uranges^
            else:
                props = ranges_combine(props, uranges, RANGES_UNION)
            return True
        if negated:
            # `[:^alpha:]` is the complement WITHIN the enclosing class,
            # so build it standalone and add the inverted byte set.
            var tmp = CharSet()
            if not Self._posix_class(name, tmp):
                raise _regex_error(
                    "Unknown POSIX class '[:" + name + ":]'", start
                )
            # In UTF-8 mode over every codepoint, as `[^[:alpha:]]` and
            # `[\D]` are: a byte complement stopped at U+00FF, so
            # `[[:^alpha:]]` did not match α. Folded before that: see
            # `\\P` in `_parse_escape`.
            var top = 0x10FFFF if self.inline_flags.unicode() else 0xFF
            var flat = List[Int]()
            for r in tmp.ranges:
                flat.append(Int(r.lo))
                flat.append(Int(r.hi))
            flat = negate_ranges(self._v1_fold(normalize_ranges(flat)))
            for i in range(len(flat) // 2):
                cs.add_range(
                    UInt32(flat[2 * i]), UInt32(min(flat[2 * i + 1], top))
                )
            return True
        if not Self._posix_class(name, cs):
            raise _regex_error("Unknown POSIX class '[:" + name + ":]'", start)
        return True

    # --- (?V1) classes: nested sets and set operators -----------------------
    #
    # The Python `regex` module's VERSION1 grammar (its `parse_set_*`),
    # operators in order of increasing precedence:
    #
    #     set      := '[' '^'? union ']'
    #     union    := symdiff ('||' symdiff)*
    #     symdiff  := inter ('~~' inter)*
    #     inter    := diff ('&&' diff)*
    #     diff     := implicit ('--' implicit)*
    #     implicit := member+            (juxtaposition: the tightest)
    #     member   := item | char '-' char
    #     item     := set | '[:' name ':]' | class escape | char
    #
    # Every production evaluates to a sorted disjoint range list, so the
    # class reaches the AST as one ordinary CharSet and no engine knows.

    def _v1_at_op(self) -> Int:
        """The set operator at the cursor, as its `RANGES_*` truth table
        (0 when there is none). An operator is a doubled character; a
        single `|`, `~`, `&` or `-` is the character."""
        if self.in_quote or self.pos + 1 >= len(self.pattern):
            return 0
        var c = Int(self.pattern.unsafe_get(self.pos))
        if Int(self.pattern.unsafe_get(self.pos + 1)) != c:
            return 0
        if c == 0x7C:  # ||
            return RANGES_UNION
        if c == 0x7E:  # ~~
            return RANGES_SYMDIFF
        if c == 0x26:  # &&
            return RANGES_INTERSECT
        if c == 0x2D:  # --
            return RANGES_SUBTRACT
        return 0

    def _v1_fold(self, ranges: List[Int]) -> List[Int]:
        """`ranges` as they are without (?i), else closed under the case
        folding the NFA builder applies to a class: simple case folding in
        UTF-8 mode, the ASCII letter pairs in byte mode."""
        if not self.inline_flags.ignorecase():
            return ranges.copy()
        if self.inline_flags.unicode():
            return case_fold_ranges(ranges)
        var upper = ranges_combine(ranges, [0x41, 0x5A], RANGES_INTERSECT)
        var lower = ranges_combine(ranges, [0x61, 0x7A], RANGES_INTERSECT)
        for i in range(len(upper)):
            upper[i] += 32
        for i in range(len(lower)):
            lower[i] -= 32
        return ranges_combine(
            ranges_combine(ranges, upper, RANGES_UNION), lower, RANGES_UNION
        )

    def _v1_expr(mut self, level: Int) raises -> List[Int]:
        """One precedence level of a V1 set: 0 `||`, 1 `~~`, 2 `&&`,
        3 `--`, 4 the implicit union of juxtaposed members. Raises at the
        end of the pattern: level 4 stops only at a `]` or an operator,
        and every operator has its level, so level 0 returns at a `]`."""
        if level == 4:
            # The first member is unconditional — that is what makes a
            # leading ']' a literal, here as in `[]a]`. `\Q` / `\E`
            # marks are consumed between members, so neither ']' nor an
            # operator is looked for inside a literal run.
            _ = self._quote_marks()
            var acc = self._v1_member()
            while True:
                _ = self._quote_marks()
                if self._at_end():
                    raise _regex_error("Unterminated character class", self.pos)
                if not self.in_quote and (
                    self._peek() == CHAR_RBRACKET or self._v1_at_op() != 0
                ):
                    break
                acc = ranges_combine(acc, self._v1_member(), RANGES_UNION)
            return acc^
        var op = RANGES_UNION
        if level == 1:
            op = RANGES_SYMDIFF
        elif level == 2:
            op = RANGES_INTERSECT
        elif level == 3:
            op = RANGES_SUBTRACT
        var acc = self._v1_expr(level + 1)
        while self._v1_at_op() == op:
            self.pos += 2
            acc = ranges_combine(acc, self._v1_expr(level + 1), op)
        return acc^

    def _v1_member(mut self) raises -> List[Int]:
        """One member of a V1 set: an item, or a `lo-hi` range of two
        single characters — already case-folded under (?i).

        A member matches a character when any case variant of the
        character is in it (the `regex` module's rule, and Python's for
        a plain class), so folding happens HERE, before an operator or a
        negation sees the set: `(?i)[a-z--[aeiou]]` is the consonants in
        both cases, where folding the difference would give them back
        their vowels' other case. The shorthand escapes are fixed sets
        and are not folded (`CharSet.plain`), nor is a nested set, whose
        own members were."""
        var is_char = False
        var lo = UInt32(0)
        var item = self._v1_item(is_char, lo)
        if not is_char:
            return item^
        # A `\E` that ends no run is nothing: `[a\E-z]` is [a-z].
        _ = self._quote_marks()
        if self.in_quote or self._at_end() or self._peek() != CHAR_MINUS:
            return self._v1_fold(item)
        if self.pos + 1 < len(self.pattern):
            var after = self.pattern.unsafe_get(self.pos + 1)
            if after == CHAR_MINUS:
                # `--`, the difference operator
                return self._v1_fold(item)
        self.pos += 1  # consume '-'
        _ = self._quote_marks()
        if (
            not self.in_quote
            and not self._at_end()
            and self._peek() == CHAR_RBRACKET
        ):
            # A '-' before the closing bracket is literal.
            return ranges_combine(
                self._v1_fold(item), [0x2D, 0x2D], RANGES_UNION
            )
        var at = self.pos
        var hi_is_char = False
        var hi = UInt32(0)
        _ = self._v1_item(hi_is_char, hi)
        if not hi_is_char:
            # Python `re` rejects `[a-\\d]`; the `regex` module reads the
            # '-' as a literal there. Refusing is the reading that cannot
            # silently mean something else.
            raise _regex_error(
                "Bad character range: a class cannot be a range endpoint", at
            )
        if hi < lo:
            raise _regex_error("Invalid character range", self.pos - 2)
        return self._v1_fold([Int(lo), Int(hi)])

    def _v1_item(
        mut self, mut is_char: Bool, mut cp: UInt32
    ) raises -> List[Int]:
        """One item of a V1 set as its ranges: a nested set, a POSIX
        class, a class escape (`\\d`, `\\p{..}`, ...), or a single
        character — then `is_char` is set, `cp` is the character, and
        folding is left to `_v1_member` (it may be the end of a range)."""
        is_char = False
        if self._at_end():
            raise _regex_error("Unterminated character class", self.pos)
        var ch = self._peek()
        if ch == CHAR_LBRACKET and not self.in_quote:
            var posix = CharSet()
            var uposix = List[Int]()
            if self._try_posix_class(posix, uposix):
                if len(uposix) > 0 or self._ucp_active():
                    return self._v1_fold(uposix)
                var flat = List[Int]()
                for r in posix.ranges:
                    flat.append(Int(r.lo))
                    flat.append(Int(r.hi))
                return self._v1_fold(normalize_ranges(flat))
            self.pos += 1  # consume '['
            var negated = False
            if (
                not self._quote_marks()
                and not self._at_end()
                and self._peek() == CHAR_CARET
            ):
                negated = True
                self.pos += 1
            var inner = self._v1_expr(0)
            self.pos += 1  # consume ']'
            if negated:
                inner = negate_ranges(inner)
            return inner^
        if (
            ch == CHAR_BACKSLASH
            and not self.in_quote
            and self.pos + 1 < len(self.pattern)
        ):
            var esc = self.pattern.unsafe_get(self.pos + 1)
            if (
                esc == CHAR_D_LOWER
                or esc == CHAR_D_UPPER
                or esc == CHAR_W_LOWER
                or esc == CHAR_W_UPPER
                or esc == CHAR_S_LOWER
                or esc == CHAR_S
                or esc == CHAR_H_LOWER
                or esc == CHAR_H_UPPER
                or esc == CHAR_P_LOWER
                or esc == CHAR_P_UPPER
            ):
                var set = List[Int]()
                self._class_property(set)
                if esc == CHAR_P_LOWER or esc == CHAR_P_UPPER:
                    return self._v1_fold(set)
                return set^
        cp = self._parse_cc_codepoint()
        is_char = True
        return [Int(cp), Int(cp)]

    def _parse_set_v1(mut self) raises -> Int:
        """A bracket class under (?V1), at its '['."""
        self.pos += 1  # consume '['
        var negated = False
        if (
            not self._quote_marks()
            and not self._at_end()
            and self._peek() == CHAR_CARET
        ):
            negated = True
            self.pos += 1
        var ranges = self._v1_expr(0)
        self.pos += 1  # consume ']'
        var cs = CharSet()
        for i in range(len(ranges) // 2):
            cs.ranges.append(
                CharRange(UInt32(ranges[2 * i]), UInt32(ranges[2 * i + 1]))
            )
        # Every member that folds was folded before its operator ran; the
        # NFA builder must not fold the result again (`plain`).
        cs.mark_plain(0)
        if negated:
            cs.negate()
        var cs_idx = self.ast.add_charset(cs^)
        return self.ast.add_node(ASTNode.char_class(cs_idx))

    def _parse_char_class(mut self) raises -> Int:
        """Parse a character class: [abc], [a-z], [^abc], etc."""
        if self.inline_flags.version1():
            return self._parse_set_v1()
        self.pos += 1  # consume '['
        # A `\Q` / `\E` mark is not a member, before the '^' included
        # (PCRE): `[\Q\E^a]` is `[^a]`, `[\Q\E]` is `[]`, whose `]` is a
        # literal.
        var negated = False
        if (
            not self._quote_marks()
            and not self._at_end()
            and self._peek() == CHAR_CARET
        ):
            negated = True
            self.pos += 1

        var cs = CharSet()
        # Property members (`\\p{..}`), kept apart as one sorted disjoint
        # range list and merged into `cs` after the loop: see below. The
        # (*UCP) shorthands have their own list, because (?i) folds a
        # property and not a shorthand (`CharSet.plain`).
        var props = List[Int]()
        var plain_props = List[Int]()

        # A ']' that comes first is a member like any other — the start of
        # a range too: `[]-a]` is ']' to 'a' (Python, PCRE).
        _ = self._quote_marks()
        var leading = True
        # `in_quote`: between \Q and \E a `]`, a `-` and a backslash are
        # members.
        while not self._at_end() and (
            self.in_quote or leading or self._peek() != CHAR_RBRACKET
        ):
            leading = False
            var at = self.pos
            _ = self._quote_marks()
            if self.pos != at:
                continue
            # POSIX bracket expressions: [[:alpha:]], [[:^digit:]].
            if self._try_posix_class(cs, props):
                continue
            # Check for shorthand classes first (they add multiple ranges)
            if (
                not self.in_quote
                and self._peek() == CHAR_BACKSLASH
                and self.pos + 1 < len(self.pattern)
            ):
                var esc = self.pattern.unsafe_get(self.pos + 1)
                var first = len(cs.ranges)
                if self._ucp_active() and (
                    esc == CHAR_D_LOWER
                    or esc == CHAR_D_UPPER
                    or esc == CHAR_W_LOWER
                    or esc == CHAR_W_UPPER
                    or esc == CHAR_S_LOWER
                    or esc == CHAR_S
                ):
                    # (*UCP): the Unicode set, taken from the atom arm
                    # like a \\p member.
                    self._class_property(plain_props)
                    continue
                elif esc == CHAR_D_LOWER:
                    self.pos += 2
                    cs.add_range(UInt32(CHAR_ZERO), UInt32(CHAR_NINE))
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_D_UPPER:
                    # The negated shorthands complement over EVERY
                    # codepoint (0x10FFFF), exactly like their atom-level
                    # forms, which go through `CharSet.negate()` and are
                    # complemented by the NFA builder: under (?u) `[\D]`
                    # must accept α. Byte mode is unaffected — the bitmap
                    # clamps at 255 (see the byte-mode DOTALL class).
                    # A whole-class `negate()` cannot be used here: the
                    # class may mix positive and negated members.
                    self.pos += 2
                    cs.add_range(0, UInt32(CHAR_ZERO) - 1)
                    cs.add_range(UInt32(CHAR_NINE) + 1, 0x10FFFF)
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_W_LOWER:
                    self.pos += 2
                    cs.add_range(UInt32(CHAR_A_LOWER), UInt32(CHAR_Z_LOWER))
                    cs.add_range(UInt32(CHAR_A_UPPER), UInt32(CHAR_Z_UPPER))
                    cs.add_range(UInt32(CHAR_ZERO), UInt32(CHAR_NINE))
                    cs.add_range(
                        UInt32(CHAR_UNDERSCORE), UInt32(CHAR_UNDERSCORE)
                    )
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_W_UPPER:
                    self.pos += 2
                    cs.add_range(0, 47)
                    cs.add_range(58, 64)
                    cs.add_range(91, 94)
                    cs.add_range(96, 96)
                    cs.add_range(123, 0x10FFFF)
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_S_LOWER:
                    self.pos += 2
                    cs.add_range(UInt32(CHAR_SPACE), UInt32(CHAR_SPACE))
                    cs.add_range(UInt32(CHAR_TAB), UInt32(CHAR_TAB))
                    cs.add_range(UInt32(CHAR_NEWLINE), UInt32(CHAR_NEWLINE))
                    cs.add_range(UInt32(CHAR_CR), UInt32(CHAR_CR))
                    cs.add_range(0x0B, 0x0B)
                    cs.add_range(0x0C, 0x0C)
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_S:
                    self.pos += 2
                    cs.add_range(0, 8)
                    cs.add_range(14, 31)
                    cs.add_range(33, 0x10FFFF)
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_H_LOWER:
                    # \h in a class is the same horizontal-whitespace
                    # class as at atom level (PCRE), not a literal 'h'.
                    self.pos += 2
                    cs.add_range(UInt32(CHAR_TAB), UInt32(CHAR_TAB))
                    cs.add_range(UInt32(CHAR_SPACE), UInt32(CHAR_SPACE))
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_H_UPPER:
                    self.pos += 2
                    cs.add_range(0, 8)
                    cs.add_range(10, 31)
                    cs.add_range(33, 0x10FFFF)
                    cs.mark_plain(first)
                    continue
                elif esc == CHAR_P_LOWER or esc == CHAR_P_UPPER:
                    self._class_property(props)
                    continue

            # Single code-point (literal or single-char escape). Never
            # `CC_NONE`: the marks in front of it are consumed above.
            var lo = self._parse_cc_codepoint()
            # A `\E` that ends no run is nothing: `[a\E-z]` is [a-z].
            _ = self._quote_marks()

            # Check for range: lo-hi
            if (
                not self._at_end()
                and not self.in_quote
                and self._peek() == CHAR_MINUS
                and self.pos + 1 < len(self.pattern)
                and self.pattern.unsafe_get(self.pos + 1) != CHAR_RBRACKET
            ):
                self.pos += 1  # consume '-'
                # A shorthand class (\d, \w, \s, ...) is not a valid range
                # endpoint; _parse_cc_codepoint would silently read it as a
                # literal letter (e.g. [a-\d] becoming [a-d]).
                if self._peek() == CHAR_BACKSLASH and self.pos + 1 < len(
                    self.pattern
                ):
                    var esc = self.pattern.unsafe_get(self.pos + 1)
                    if (
                        esc == CHAR_D_LOWER
                        or esc == CHAR_D_UPPER
                        or esc == CHAR_W_LOWER
                        or esc == CHAR_W_UPPER
                        or esc == CHAR_S_LOWER
                        or esc == CHAR_S
                        or esc == CHAR_H_LOWER
                        or esc == CHAR_H_UPPER
                        or esc == CHAR_P_LOWER
                        or esc == CHAR_P_UPPER
                    ):
                        raise _regex_error(
                            (
                                "Bad character range: shorthand class"
                                " cannot be a range endpoint"
                            ),
                            self.pos,
                        )
                var hi = self._parse_cc_codepoint()
                if hi == CC_NONE:
                    # `[a-\Q\E]`: nothing after the '-', which is then
                    # the literal it is in `[a-]`.
                    cs.add_range(lo, lo)
                    cs.add_range(UInt32(CHAR_MINUS), UInt32(CHAR_MINUS))
                    continue
                if hi < lo:
                    raise _regex_error("Invalid character range", self.pos - 2)
                cs.add_range(lo, hi)
            else:
                cs.add_range(lo, lo)

        if self._at_end():
            raise _regex_error("Unterminated character class", self.pos)
        self.pos += 1  # consume ']'

        if len(props) > 0 or len(plain_props) > 0:
            # A property is hundreds of ranges (684 for `\\p{L}`) and the
            # UTF-8 lowering wants them sorted: appended after or before
            # the other members they would be insertion-sorted there, one
            # shift of the whole list per out-of-order range. Linear
            # merges here hand it sorted disjoint lists instead: one, or
            # under (?i) one of what folds followed by one of what does
            # not, which is what `plain` then says.
            var split = self.inline_flags.ignorecase()
            var folds = List[Int]()
            var fixed = List[Int]()
            var span = 0
            for i in range(len(cs.ranges)):
                while span < len(cs.plain) and i >= cs.plain[span + 1]:
                    span += 2
                var r = cs.ranges[i]
                if split and span < len(cs.plain) and i >= cs.plain[span]:
                    fixed.append(Int(r.lo))
                    fixed.append(Int(r.hi))
                else:
                    folds.append(Int(r.lo))
                    folds.append(Int(r.hi))
            if len(folds) > 0:
                props = ranges_combine(
                    props, normalize_ranges(folds), RANGES_UNION
                )
            if len(fixed) > 0:
                plain_props = ranges_combine(
                    plain_props, normalize_ranges(fixed), RANGES_UNION
                )
            if not split and len(plain_props) > 0:
                props = ranges_combine(props, plain_props, RANGES_UNION)
                plain_props = List[Int]()
            var nf = len(props) // 2
            var n = nf + len(plain_props) // 2
            var merged = List[CharRange](unsafe_uninit_length=n)
            var src = Raw(props.unsafe_ptr())
            var fsrc = Raw(plain_props.unsafe_ptr())
            var dst = Raw(merged.unsafe_ptr())
            for i in range(nf):
                dst[unsafe_offset=i] = CharRange(
                    UInt32(src[unsafe_offset=2 * i]),
                    UInt32(src[unsafe_offset=2 * i + 1]),
                )
            for i in range(n - nf):
                dst[unsafe_offset=nf + i] = CharRange(
                    UInt32(fsrc[unsafe_offset=2 * i]),
                    UInt32(fsrc[unsafe_offset=2 * i + 1]),
                )
            cs.ranges = merged^
            cs.plain = List[Int]()
            if n > nf:
                cs.mark_plain(nf)

        if negated:
            cs.negate()

        var cs_idx = self.ast.add_charset(cs^)
        return self.ast.add_node(ASTNode.char_class(cs_idx))


def parse(pattern: String) raises -> AST:
    """Parse a regex pattern string into an AST.

    Inline flags (e.g. ``(?i)``) are stored in ``ast.flags``.
    """
    var p = Parser(pattern.as_bytes())
    return p.parse()
