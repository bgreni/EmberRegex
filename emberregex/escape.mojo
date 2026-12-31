"""`escape()`: quote a string so a pattern matches it literally."""


from .raw import range


@always_inline
def _is_special(b: Byte) -> Bool:
    """The bytes Python 3.7+ `re.escape` puts a backslash in front of:
    `()[]{}?*+-|^$\\.&~#`, the space, and `\\t \\n \\r \\v \\f`.

    The metacharacters, plus `-` (a range inside a class), `&` and `~`
    (reserved by Python for class set operations), and `#` and the
    whitespace, which (?x) would otherwise skip. Every one of them is
    punctuation or whitespace, so the escaped form is always "that
    character" to the parser, in or out of a class."""
    # \t \n \v \f \r are 9..13
    return (
        (b >= 9 and b <= 13)
        or b == 32  # space
        or b == 35  # '#'
        or b == 36  # '$'
        or b == 38  # '&'
        or (b >= 40 and b <= 43)  # ( ) * +
        or b == 45  # '-'
        or b == 46  # '.'
        or b == 63  # '?'
        or (b >= 91 and b <= 94)  # [ \ ] ^
        or (b >= 123 and b <= 126)  # { | } ~
    )


def escape_into[
    origin: Origin, //
](text: Span[Byte, origin], mut out: List[Byte]):
    """Append `text` to `out` with a backslash before every byte
    `escape()` quotes. The byte-level form of `escape()`, for text that
    is not UTF-8."""
    for i in range(len(text)):
        var b = text[i]
        if _is_special(b):
            out.append(Byte(92))
        out.append(b)


def escape(text: String) -> String:
    """`text` with every regex metacharacter backslash-escaped, so that
    it matches itself inside a pattern: `escape("a.b*")` is `a\\.b\\*`.

    Evaluates at compile time, which is where a pattern is built:

        comptime NAME = "a.b"
        var re = Regex["^" + escape(NAME) + "$"]()

    and is an ordinary function at run time. The characters are Python
    3.7+ `re.escape`'s (see `_is_special`); the result reads the same in
    byte mode, UTF-8 mode, verbose mode and inside a `[...]` class.
    """
    var out = List[Byte](capacity=text.byte_length() + 8)
    escape_into(text.as_bytes(), out)
    return String(unsafe_from_utf8=Span(out))
