"""Compile-time character constants, as numbers: `ord()` of a literal is some
seven calls in the comptime interpreter, and every program with a pattern
evaluates all of these."""


comptime CHAR_A_LOWER: Byte = 0x61  # `a`
comptime CHAR_A_UPPER: Byte = 0x41  # `A`
comptime CHAR_BACKSLASH: Byte = 0x5C  # `\\`
comptime CHAR_BANG: Byte = 0x21  # `!`
comptime CHAR_B_LOWER: Byte = 0x62  # `b`
comptime CHAR_B_UPPER: Byte = 0x42  # `B`
comptime CHAR_C_LOWER: Byte = 0x63  # `c`
comptime CHAR_CARET: Byte = 0x5E  # `^`
comptime CHAR_COLON: Byte = 0x3A  # `:`
comptime CHAR_COMMA: Byte = 0x2C  # `,`
comptime CHAR_CR: Byte = 0x0D  # `\r`
comptime CHAR_DOLLAR: Byte = 0x24  # `$`
comptime CHAR_DOT: Byte = 0x2E  # `.`
comptime CHAR_D_LOWER: Byte = 0x64  # `d`
comptime CHAR_D_UPPER: Byte = 0x44  # `D`
comptime CHAR_EQUALS: Byte = 0x3D  # `=`
comptime CHAR_F_LOWER: Byte = 0x66  # `f`
comptime CHAR_F_UPPER: Byte = 0x46  # `F`
comptime CHAR_GREATER_THAN: Byte = 0x3E  # `>`
comptime CHAR_G_LOWER: Byte = 0x67  # `g`
comptime CHAR_HASH: Byte = 0x23  # `#`
comptime CHAR_I_LOWER: Byte = 0x69  # `i`
comptime CHAR_LBRACE: Byte = 0x7B  # `{`
comptime CHAR_LBRACKET: Byte = 0x5B  # `[`
comptime CHAR_LESS_THAN: Byte = 0x3C  # `<`
comptime CHAR_LPAREN: Byte = 0x28  # `(`
comptime CHAR_MINUS: Byte = 0x2D  # `-`
comptime CHAR_M_LOWER: Byte = 0x6D  # `m`
comptime CHAR_NEWLINE: Byte = 0x0A  # `\n`
comptime CHAR_NINE: Byte = 0x39  # `9`
comptime CHAR_ONE: Byte = 0x31  # `1`
comptime CHAR_PIPE: Byte = 0x7C  # `|`
comptime CHAR_PLUS: Byte = 0x2B  # `+`
comptime CHAR_P_LOWER: Byte = 0x70  # `p`
comptime CHAR_P_UPPER: Byte = 0x50  # `P`
comptime CHAR_QUESTION: Byte = 0x3F  # `?`
comptime CHAR_RBRACE: Byte = 0x7D  # `}`
comptime CHAR_RBRACKET: Byte = 0x5D  # `]`
comptime CHAR_RPAREN: Byte = 0x29  # `)`
comptime CHAR_S: Byte = 0x53  # `S`
comptime CHAR_SEVEN: Byte = 0x37  # `7`
comptime CHAR_SPACE: Byte = 0x20
comptime CHAR_STAR: Byte = 0x2A  # `*`
comptime CHAR_S_LOWER: Byte = 0x73  # `s`
comptime CHAR_TAB: Byte = 0x09  # `\t`
comptime CHAR_U_LOWER: Byte = 0x75  # `u`
comptime CHAR_U_UPPER: Byte = 0x55  # `U`
comptime CHAR_UNDERSCORE: Byte = 0x5F  # `_`
comptime CHAR_W_LOWER: Byte = 0x77  # `w`
comptime CHAR_W_UPPER: Byte = 0x57  # `W`
comptime CHAR_X_LOWER: Byte = 0x78  # `x`
comptime CHAR_ZERO: Byte = 0x30  # `0`
comptime CHAR_Z_LOWER: Byte = 0x7A  # `z`
comptime CHAR_Z_UPPER: Byte = 0x5A  # `Z`
comptime CHAR_H_LOWER: Byte = 0x68  # `h`
comptime CHAR_H_UPPER: Byte = 0x48  # `H`
comptime CHAR_V_LOWER: Byte = 0x76  # `v`
comptime CHAR_V_UPPER: Byte = 0x56  # `V`
comptime CHAR_VTAB: Byte = 0x0B
comptime CHAR_FF: Byte = 0x0C
comptime CHAR_BELL: Byte = 0x07
comptime CHAR_BACKSPACE: Byte = 0x08
comptime CHAR_n: Byte = 0x6E  # `n`
comptime CHAR_r: Byte = 0x72  # `r`
comptime CHAR_t: Byte = 0x74  # `t`


@always_inline
def is_word_byte(ch: Byte) -> Bool:
    """ASCII word byte `[A-Za-z0-9_]` — the `\\b` / `\\w` alphabet every
    engine shares (bytes >= 0x80 are non-word, UTF-8 mode included)."""
    return (
        (ch >= CHAR_A_LOWER and ch <= CHAR_Z_LOWER)
        or (ch >= CHAR_A_UPPER and ch <= CHAR_Z_UPPER)
        or (ch >= CHAR_ZERO and ch <= CHAR_NINE)
        or ch == CHAR_UNDERSCORE
    )


@always_inline
def is_crlf_line_start(input: Span[Byte, _], input_len: Int, pos: Int) -> Bool:
    """`AnchorKind.bol_crlf` at `pos`: the start of the input, or behind a
    line end that is over: a `\\n`, or a `\\r` no `\\n` follows."""
    if pos == 0:
        return True
    var left = input.unsafe_get(pos - 1)
    return left == CHAR_NEWLINE or (
        left == CHAR_CR
        and (pos == input_len or input.unsafe_get(pos) != CHAR_NEWLINE)
    )


@always_inline
def is_crlf_line_end(input: Span[Byte, _], input_len: Int, pos: Int) -> Bool:
    """`AnchorKind.eol_crlf` at `pos`: the end of the input, or in front of
    a line end: a `\\r`, or a `\\n` that is not the second half of a
    `\\r\\n`."""
    if pos == input_len:
        return True
    var right = input.unsafe_get(pos)
    return right == CHAR_CR or (
        right == CHAR_NEWLINE
        and (pos == 0 or input.unsafe_get(pos - 1) != CHAR_CR)
    )


@always_inline
def ascii_to_lower[dt: DType, //](ch: Scalar[dt]) -> Scalar[dt]:
    """ASCII `A-Z` to `a-z`; every other value (bytes or codepoints) is
    returned unchanged."""
    if ch >= CHAR_A_UPPER.cast[dt]() and ch <= CHAR_Z_UPPER.cast[dt]():
        return ch + 32
    return ch
