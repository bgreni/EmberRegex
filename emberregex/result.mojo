"""Match result type for regex operations."""

from std.collections import Array
from std.memory import unsafe_memcpy


@always_inline
def text_of[
    origin: Origin, //
](bytes: Span[Byte, origin]) -> StringSpan[ImmOrigin(origin)]:
    """`bytes` (which must be valid UTF-8) as text, in place: what every
    verb that hands back a piece of its input returns. The origin is the
    input's, so the compiler keeps the input alive as long as the piece is
    used, and rejects a use after the input was changed or moved."""
    return StringSpan[ImmOrigin(origin)](unsafe_from_utf8=bytes)


@always_inline
def string_of[origin: Origin, //](bytes: Span[Byte, origin]) -> String:
    """An owned `String` holding `bytes` (which must be valid UTF-8).

    Allocated at its size and copied in one go: `String(StringSpan)` takes 10
    ns more for 40 to 200 bytes and 30 to 70 for 1 to 4 KB, and
    `String(unsafe_from_utf8=span)` more than that. The verbs that build a
    `String` even when nothing was replaced, and the group names, go through
    here."""
    var out = String(unsafe_uninit_length=len(bytes))
    unsafe_memcpy(
        dest=out.unsafe_ptr_mut().unsafe_bitcast[UInt8](),
        src=bytes.unsafe_ptr(),
        count=len(bytes),
    )
    return out^


def byte_char(b: Byte) -> String:
    """`chr(b)`. That one checks its answer for UTF-8, with 2000 lines of IR
    that every program with a `Regex` compiled for the parser's messages."""
    var n = 1 if b < 0x80 else 2
    var out = String(unsafe_uninit_length=n)
    var p = out.unsafe_ptr_mut()
    if n == 1:
        Pointer(to=p[unsafe_offset=0]).unsafe_store(b)
    else:
        Pointer(to=p[unsafe_offset=0]).unsafe_store(0xC0 | (b >> 6))
        Pointer(to=p[unsafe_offset=1]).unsafe_store(0x80 | (b & 0x3F))
    return out^


struct MatchResult[num_slots: Int](Copyable, Movable, Writable):
    """The result of a regex match or search operation.

    `num_slots` is the comptime-known capture-slot count (2 * group_count) for
    the Regex that produced this result. Storing slots in an
    `Array` keeps `MatchResult` a value type with no per-match heap
    allocation.
    """

    comptime group_count = Self.num_slots // 2

    var matched: Bool
    var start: Int
    var end: Int
    var slots: Array[Int, Self.num_slots]

    @always_inline
    def __init__(
        out self,
        matched: Bool,
        start: Int,
        end: Int,
        var slots: Array[Int, Self.num_slots],
    ):
        self.matched = matched
        self.start = start
        self.end = end
        self.slots = slots^

    @staticmethod
    @always_inline
    def no_match() -> MatchResult[Self.num_slots]:
        """A result that did not match: `start`, `end` and every slot -1."""
        return MatchResult[Self.num_slots](
            matched=False,
            start=-1,
            end=-1,
            slots=Array[Int, Self.num_slots](fill=-1),
        )

    def __bool__(self) -> Bool:
        """Whether the pattern matched, for `if result:`."""
        return self.matched

    def span(self) -> Tuple[Int, Int]:
        """Return (start, end) of the overall match."""
        return (self.start, self.end)

    def group_span(self, index: Int) -> Tuple[Int, Int]:
        """Return (start, end) of group `index`: 0 is the whole match
        (Python's `span(0)`), 1.. the capture groups.

        Returns (-1, -1) if the group didn't participate in the match, if
        nothing matched, or for an index the pattern has no group for.
        """
        if index < 1 or index > Self.group_count or not self.matched:
            if index == 0 and self.matched:
                return (self.start, self.end)
            return (-1, -1)
        return (self.slots[2 * index - 2], self.slots[2 * index - 1])

    def group_matched(self, index: Int) -> Bool:
        """Check if group `index` participated in the match: 0 is the
        whole match, 1.. the capture groups.
        """
        if index < 1 or index > Self.group_count or not self.matched:
            return index == 0 and self.matched
        return self.slots[2 * index - 2] != -1

    def group_str[
        origin: ImmOrigin, //
    ](self, input: StringSpan[origin], index: Int) -> StringSpan[origin]:
        """`group_str` over `input`'s bytes."""
        return self.group_str(input.as_bytes(), index)

    def group_str[
        origin: Origin, //
    ](self, input: Span[Byte, origin], index: Int) -> StringSpan[
        ImmOrigin(origin)
    ]:
        """The text matched by group `index`: 0 is the whole match
        (Python's `group(0)`), 1.. the capture groups.

        It is a view into `input`, not a copy; `String(...)` makes one.
        Empty if the group didn't match, if nothing matched, or for an
        index the pattern has no group for.
        """
        if index < 1 or index > Self.group_count or not self.matched:
            if index == 0 and self.matched:
                return text_of(input[self.start : self.end])
            return StringSpan[ImmOrigin(origin)]()
        var s = self.slots[2 * index - 2]
        var e = self.slots[2 * index - 1]
        if s == -1 or e == -1:
            return StringSpan[ImmOrigin(origin)]()
        return text_of(input[s:e])

    def write_to(self, mut writer: Some[Writer]):
        if self.matched:
            writer.write("MatchResult(start=", self.start, ", end=", self.end)
            comptime if Self.group_count > 0:
                writer.write(", groups=", Self.group_count)
            writer.write(")")
        else:
            writer.write("MatchResult(no match)")
