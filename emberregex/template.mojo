"""Replacement templates: `\\1`-`\\99`, `\\g<N>`, `\\g<name>` and `\\\\`.

One parser for the three users in engine.mojo: `replace(input, template)`
parses once per call and takes a mistake as text, `replace[template]`
parses while the program is built and `check_template` at run time, and
both of those report it.
"""

from .raw import range, span_cut
from .constants import (
    CHAR_A_LOWER,
    CHAR_A_UPPER,
    CHAR_BACKSLASH,
    CHAR_GREATER_THAN,
    CHAR_G_LOWER,
    CHAR_LESS_THAN,
    CHAR_NINE,
    CHAR_SEVEN,
    CHAR_ZERO,
    CHAR_Z_LOWER,
    CHAR_Z_UPPER,
)
from .nfa import group_table_find
from .result import string_of
from std.collections import Array
from std.os import abort
from std.memory import unsafe_memcpy
from std.sys.intrinsics import likely, unlikely


enum TemplateError(Copyable, Equatable, Movable):
    """What a template got wrong, first mistake first."""

    case none
    case bad_group
    """`\\3` or `\\g<3>` with fewer than three groups."""
    case unknown_name
    case no_name
    """`\\g` without `<`, or `\\g<>`."""
    case unterminated
    """`\\g<name` without its `>`."""
    case octal
    """`\\0`, `\\012`, `\\101`: Python writes the character."""
    case bad_escape
    """A letter that is no escape in Python (`\\q`)."""
    case trailing_backslash


struct Template(Copyable, Movable):
    """A parsed template as triples of `from, to, group`: the template's
    own bytes `[from, to)`, then a group (0: the whole match, -1: none).
    What the two checked forms read; the run-time replace() expands as it
    parses (`expand_template`)."""

    var pieces: List[Int]
    var error: TemplateError
    var error_from: Int
    var error_to: Int

    def __init__[
        origin: Origin, names_origin: Origin, //
    ](
        out self,
        t: Span[Byte, origin],
        group_count: Int,
        names: Span[Byte, names_origin],
    ):
        var pieces = List[Int]()
        var error = TemplateError.none
        var at = 0
        var end = 0

        def piece(from_: Int, to: Int, group: Int) {mut pieces}:
            pieces.append(from_)
            pieces.append(to)
            pieces.append(group)

        def fail(
            what: TemplateError, from_: Int, to: Int
        ) {mut error, mut at, mut end}:
            match error:
                case .none:
                    error = what
                    at = from_
                    end = to
                case _:
                    pass

        parse_template(t, group_count, names, piece, fail)
        self.pieces = pieces^
        self.error = error
        self.error_from = at
        self.error_to = end

    def needs_slots(self) -> Bool:
        """Does it name a capture group (not only the whole match)?"""
        for k in range(2, len(self.pieces), 3):
            if self.pieces[k] > 0:
                return True
        return False


def expand_template[
    text_origin: ImmOrigin,
    names_origin: ImmOrigin,
    origin: ImmOrigin,
    num_slots: Int,
    //,
](
    mut output: Sheet,
    t: Span[Byte, text_origin],
    names: Span[Byte, names_origin],
    input: Span[Byte, origin],
    start: Int,
    end: Int,
    slots: Array[Int, num_slots],
):
    """Appends the replacement of the match `[start, end)` of `input` to
    `output`, mistakes in the template copied as written.

    Reads the template again for every match. Parsing it once per call
    into a List cost a one-match replace() 20 ns of its 47, and one
    without a match 32 of 37."""

    @always_inline
    def piece(
        from_: Int, to: Int, group: Int
    ) {mut output, var t, var input, var start, var end, imm slots}:
        if to > from_:
            output.put(StringSpan(unsafe_from_utf8=span_cut(t, from_, to)))
        if group >= 0:
            append_group(output, input, start, end, slots, group)

    @always_inline
    def fail(what: TemplateError, from_: Int, to: Int):
        pass

    parse_template(t, num_slots // 2, names, piece, fail)


# `Sheet` copies this many bytes at a time, and longer pieces than the other of
# them with one call.
comptime PIECE = 32
comptime PIECE_MAX = 512
comptime SHEET_NEAR = 2 * PIECE
"""Room in the frame of the call for an output of up to PIECE bytes, most of
which fit a String without a buffer of its own. Not for longer ones: the copy
out of here waits for the stores that it overlaps, which costs more than the
allocation it saves (99 -> 137 ns for one of 60 bytes)."""


struct Sheet(Movable):
    """The output of a replace() while it is written.

    `String +=` is a call per piece that looks at how the String holds its
    bytes, at who else holds them and at how many it can take: 4 ns up to 16
    bytes, 13 at 30 to 60, and a replacement of a few bytes is two of them per
    match. Here the pointer is at hand, and with PIECE bytes to read behind a
    piece, and to write behind it here, it is copied in whole loads and
    stores: what the last one carries too much is written over by the next
    piece. A Sheet stays where it is (`to` may point into it) until `take`."""

    var to: Pointer[UInt8, MutUntrackedOrigin]
    var at: Int
    var limit: Int
    """A piece may end here; PIECE bytes more can be written."""
    var hint: Int
    var text: String
    """Holds the bytes at `to`, unless `near` does."""
    var near: Array[UInt8, SHEET_NEAR]

    @always_inline
    def __init__(out self, hint: Int):
        """An empty one, for `hint` bytes or so. It has no room before the
        first piece."""
        self.to = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=8)
        self.at = 0
        self.limit = -1
        self.hint = hint
        self.text = String()
        self.near = Array[UInt8, SHEET_NEAR](uninitialized=True)

    @no_inline
    def _more(mut self, n: Int):
        """Room for `n` bytes more."""
        var size = max(self.at + n, 2 * self.at, self.hint)
        if self.limit < 0 and size <= PIECE:
            self.to = self.near.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            self.limit = SHEET_NEAR - PIECE
            return
        # (Never the inline form of a String, whose bytes move with it. With
        # some room to spare: a text of 4 KB with one replacement at its end
        # was copied once more for its last two bytes.)
        var text = String(capacity_bytes=size + 2 * PIECE)
        var to = (
            text.unsafe_ptr_mut()
            .unsafe_bitcast[UInt8]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if self.at > 0:
            unsafe_memcpy(dest=to, src=self.to, count=self.at)
        self.limit = text.capacity_bytes() - PIECE
        self.text = text^
        self.to = to

    @always_inline
    def put[
        origin: Origin, //
    ](mut self, input: Span[Byte, origin], start: Int, end: Int):
        """Appends `input[start:end]`."""
        assert 0 <= start <= end <= len(input), "a piece outside of its input"
        var n = end - start
        if unlikely(self.at + n > self.limit):
            self._more(n)
        var src = Pointer(input.unsafe_ptr()).unsafe_offset(start)
        var dst = self.to.unsafe_offset(self.at)
        if likely(end + PIECE <= len(input) and n <= PIECE_MAX):
            var k = 0
            while True:
                dst.unsafe_offset(k).unsafe_store(
                    src.unsafe_offset(k).unsafe_load[width=PIECE]()
                )
                k += PIECE
                if likely(k >= n):
                    break
        else:
            unsafe_memcpy(dest=dst, src=src, count=n)
        self.at += n

    @always_inline
    def put(mut self, text: StringSpan[_]):
        """Appends text that nothing is known about."""
        var bytes = text.as_bytes()
        var n = len(bytes)
        if unlikely(self.at + n > self.limit):
            self._more(n)
        var src = Pointer(bytes.unsafe_ptr())
        var dst = self.to.unsafe_offset(self.at)
        if n > 8:
            unsafe_memcpy(dest=dst, src=src, count=n)
        else:
            for i in range(n):
                dst[unsafe_offset=i] = src[unsafe_offset=i]
        self.at += n

    def take(mut self) -> String:
        """The text; nothing may be put on the sheet any more."""
        if self.text.capacity_bytes() >= PIECE:
            self.text.resize(unsafe_uninit_length=self.at)
            var out = String()
            swap(out, self.text)
            return out^
        # Eight bytes at a time: a wider load would wait for the pieces.
        var n = self.at
        var out = String(unsafe_uninit_length=n)
        var to = out.unsafe_ptr_mut().unsafe_bitcast[UInt8]()
        if n >= 8:
            var k = 0
            while k < n:
                var at = min(k, n - 8)
                to.unsafe_offset(at).unsafe_store(
                    self.to.unsafe_offset(at).unsafe_load[width=8]()
                )
                k += 8
        else:
            for i in range(n):
                to[unsafe_offset=i] = self.to[unsafe_offset=i]
        return out^


@always_inline
def append_group[
    origin: Origin, num_slots: Int, //
](
    mut output: Sheet,
    input: Span[Byte, origin],
    start: Int,
    end: Int,
    slots: Array[Int, num_slots],
    group: Int,
):
    """Appends group `group` of the match: 0 is all of it, and a group
    that did not participate nothing."""
    var s = start
    var e = end
    if group != 0:
        s = slots[2 * group - 2]
        e = slots[2 * group - 1]
        if s < 0 or e < 0:
            return
    output.put(input, s, e)


comptime _ESCAPES = UInt32(0x2A2023)
"""The letters of "abfnrtv", a bit each from `a` on."""


@always_inline
def _is_octal(b: Byte) -> Bool:
    return b >= CHAR_ZERO and b <= CHAR_SEVEN


@always_inline
def _is_digit(b: Byte) -> Bool:
    return b >= CHAR_ZERO and b <= CHAR_NINE


def _group_number[
    origin: Origin, //
](name: Span[Byte, origin], group_count: Int) -> Int:
    """`name` as a group number (0 is the whole match); -1 when it has a
    byte that is no digit, -2 when the pattern has no such group."""
    var value = 0
    for b in name:
        if not _is_digit(b):
            return -1
        value = min(value * 10 + Int(b - CHAR_ZERO), group_count + 1)
    return value if value <= group_count else -2


@always_inline
def parse_template[
    origin: Origin,
    names_origin: Origin,
    //,
    P: def(Int, Int, Int),
    F: def(TemplateError, Int, Int),
](
    t: Span[Byte, origin],
    group_count: Int,
    names: Span[Byte, names_origin],
    piece: P,
    fail: F,
):
    """Calls `piece(from, to, group)` for each piece of `t` (see
    `Template`) and `fail(error, from, to)` for each mistake. `names` is
    the pattern's `group_name_table`.

    Python's `re._parser.parse_template`, except that a mistake becomes
    text (after it is reported), that octal escapes are one of the
    mistakes, and that `\\n` and the other control escapes stay the two
    characters they are.

    `\\N` takes a second digit when there is one, so `\\10` is group 10 and
    never group 1 before a "0" (that is `\\g<1>0`). Three octal digits are
    an octal escape before they are anything else: `\\100` names no group
    even in a pattern that has ten."""
    var n = len(t)
    var from_ = 0  # start of the piece being read
    var i = 0
    while i < n:
        if t[i] != CHAR_BACKSLASH:
            i += 1
            continue
        if i + 1 == n:
            fail(TemplateError.trailing_backslash, i, n)
            break
        var c = t[i + 1]
        var group = -1
        var to = i + 2
        if c == CHAR_BACKSLASH:
            piece(from_, i + 1, -1)
            i = to
            from_ = i
            continue
        elif _is_digit(c):
            if to < n and _is_digit(t[to]):
                to += 1
            if c == CHAR_ZERO or (
                to == i + 3
                and to < n
                and _is_octal(c)
                and _is_octal(t[i + 2])
                and _is_octal(t[to])
            ):
                # Three digits at most; `\\0` takes up to two more.
                if to < n and _is_octal(t[to]):
                    to += 1
                fail(TemplateError.octal, i, to)
            else:
                group = _group_number(span_cut(t, i + 1, to), group_count)
                if group < 0:
                    fail(TemplateError.bad_group, i, to)
        elif c == CHAR_G_LOWER:
            var close = to
            while close < n and t[close] != CHAR_GREATER_THAN:
                close += 1
            if to == n or t[to] != CHAR_LESS_THAN or close == to + 1:
                fail(TemplateError.no_name, i, to)
            elif close == n:
                fail(TemplateError.unterminated, i, n)
            else:
                var name = span_cut(t, to + 1, close)
                to = close + 1
                group = _group_number(name, group_count)
                if group == -2:
                    fail(TemplateError.bad_group, i, to)
                elif group == -1:
                    group = group_table_find(names, name)
                    if group < 0:
                        fail(TemplateError.unknown_name, i, to)
        elif (c >= CHAR_A_LOWER and c <= CHAR_Z_LOWER) or (
            c >= CHAR_A_UPPER and c <= CHAR_Z_UPPER
        ):
            # Python writes a control character for these. Mojo's own
            # string escapes do, so here they stay as written.
            if (
                c < CHAR_A_LOWER
                or (_ESCAPES >> UInt32(c - CHAR_A_LOWER)) & 1 == 0
            ):
                fail(TemplateError.bad_escape, i, to)
        if group >= 0:
            piece(from_, i, group)
            i = to
            from_ = i
        else:
            # Copied as written. What follows the backslash is ordinary
            # text and is looked at again: `\\g<a\\1` still has its `\\1`.
            i += 1
    if from_ < n:
        piece(from_, n, -1)


def template_error[
    origin: Origin, //
](parsed: Template, t: Span[Byte, origin], group_count: Int) -> String:
    """The message for a template's first mistake, "" when it has none."""
    var what = string_of(span_cut(t, parsed.error_from, parsed.error_to))
    var why: String
    match parsed.error:
        case .none:
            return String()
        case .bad_group:
            why = String("the pattern has ", group_count, " group(s)")
        case .unknown_name:
            why = "the pattern has no group of that name"
        case .no_name:
            why = "a group name in <...> must follow \\g"
        case .unterminated:
            why = "missing >"
        case .octal:
            why = "octal escapes are not supported"
        case .bad_escape:
            why = "unknown escape"
        case .trailing_backslash:
            why = "a lone backslash at the end, write \\\\"
    return String(
        "invalid replacement template: ",
        what,
        " at byte ",
        parsed.error_from,
        ": ",
        why,
    )


def static_template(
    t: String, group_count: Int, names: String, pattern: String
) -> Template:
    """Comptime: `t` parsed, or a compile error for a template with a
    mistake in it."""
    var parsed = Template(t.as_bytes(), group_count, names.as_bytes())
    var error = template_error(parsed, t.as_bytes(), group_count)
    if error.byte_length() > 0:
        abort(String("Regex.replace: ", error, " (pattern '", pattern, "')"))
    return parsed^
