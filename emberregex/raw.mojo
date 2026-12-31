"""What the comptime analyses index and compare with."""

from std.sys import size_of


struct Raw[T: AnyType, o: Origin](TrivialRegisterPassable):
    """`Pointer[T]` for `p[unsafe_offset=i]`, and that not inlined.

    Every program with a `Regex` compiles the analyses, whichever of them its
    patterns need, and most of what an analysis does is index an array.
    `Pointer`'s operator is `@always_inline` over four more parametric calls:
    27 lines of IR at each of 1500 places, which seven passes read before the
    compiler folds them away. Here it is one call. The interpreter is no
    slower for it (14 us against 16 for a loop body with four accesses);
    neither is compiled code, where LLVM inlines it, but the engines keep
    `Pointer`."""

    var p: Pointer[Self.T, Self.o]

    def __init__(out self, p: Pointer[Self.T, Self.o]):
        self.p = p

    def __getitem__(self, *, unsafe_offset: Int) -> ref[Self.o] Self.T:
        return self.p[unsafe_offset=unsafe_offset]

    def unsafe_offset(self, by: Int) -> Self:
        return Self(self.p.unsafe_offset(by))


def filled(n: Int, v: Int) -> List[Int]:
    """At least `n` cells of `v`, by vector stores: `fill=` costs the comptime
    interpreter ~5 us a cell."""
    var out = List[Int](unsafe_uninit_length=(n + 255) & ~255)
    var p = out.unsafe_ptr().unsafe_bitcast[Int64]()
    var vs = SIMD[DType.int64, 256](v)
    for i in range(0, n, 256):
        p.unsafe_offset(i).unsafe_store(vs)
    return out^


def ramp[dt: DType, n: Int]() -> SIMD[dt, n]:
    """Comptime: `std.math.iota`, which is a `comptime for`: the compiler
    writes out each of its steps, 256 of them in every program."""
    var v = SIMD[dt, n](0)
    var p = Pointer(to=v).unsafe_bitcast[Scalar[dt]]()
    for i in range(n):
        p[unsafe_offset=i] = Scalar[dt](i)
    return v


def ordinal[T: AnyType, //](e: T) -> Int:
    """The place of an enum's case among its cases, for enums without a
    payload, which are one byte. Their `__eq__` compares it: the one that Mojo
    derives goes through reflection, and a `match` with an arm for each case is
    35 lines of IR an arm in every program."""
    comptime assert size_of[T]() == 1, "an enum of plain cases is one byte"
    return Int(Pointer(to=e).unsafe_bitcast[UInt8]()[])


def of_ordinal[T: ImplicitlyCopyable](n: Int) -> T:
    """The case at place `n`: the inverse of `ordinal`. The caller knows that
    there is one."""
    comptime assert size_of[T]() == 1, "an enum of plain cases is one byte"
    var b = UInt8(n)
    return Pointer(to=b).unsafe_bitcast[T]()[]


@always_inline
def span_cut[
    o: Origin, //
](s: Span[Byte, o], start: Int, end: Int) -> Span[Byte, o]:
    """`s[start:end]` for bounds that the library has worked out itself. The
    operator tests them in release builds too, and the text of its complaint
    brings the formatting of numbers and strings into every program: a tenth
    of the machine code of one with a single search. Where the bounds come
    from the caller of a verb (`MatchResult.group_str`), use the operator."""
    assert 0 <= start and start <= end and end <= len(s), "a cut outside"
    return Span[Byte, o](
        unsafe_ptr=s.unsafe_ptr().unsafe_offset(start), length=end - start
    )


struct Upto(Iterator, TrivialRegisterPassable):
    """What `range` gives."""

    comptime Element = Int

    var at: Int
    var end: Int

    def __init__(out self, at: Int, end: Int):
        self.at = at
        # (So that one `==` ends the loop.)
        self.end = max(at, end)

    @always_inline
    def __iter__(self) -> Self:
        return self

    @always_inline
    def __next__(mut self) raises StopIteration -> Int:
        var i = self.at
        if i == self.end:
            raise StopIteration()
        self.at = i + 1
        return i


struct Strides(Iterator, TrivialRegisterPassable):
    """What `range` gives with a step."""

    comptime Element = Int

    var at: Int
    var left: Int
    var step: Int

    def __init__(out self, at: Int, end: Int, step: Int):
        self.at = at
        self.step = step
        self.left = 0
        if step > 0:
            self.left = max(end - at + step - 1, 0) // step
        else:
            self.left = max(at - end - step - 1, 0) // -step

    @always_inline
    def __iter__(self) -> Self:
        return self

    @always_inline
    def __next__(mut self) raises StopIteration -> Int:
        if self.left == 0:
            raise StopIteration()
        self.left -= 1
        var i = self.at
        self.at = i + self.step
        return i


def range(end: Int) -> Upto:
    """The library's own `range`, `max` and `min`, which take the place of the
    ones that need no import. They do the same; but those of std are written out
    at every use, for every type that there may be, and this many times in a
    library that is compiled into every program: 50 lines of IR a loop where
    this one has 23, 11 for the larger of two `Int`s and here 2."""
    return Upto(0, end)


def range(start: Int, end: Int) -> Upto:
    return Upto(start, end)


def range(start: Int, end: Int, step: Int) -> Strides:
    return Strides(start, end, step)


def max(a: Int, b: Int) -> Int:
    return a if a > b else b


def max(a: Float64, b: Float64) -> Float64:
    return a if a > b else b


def max(a: UInt32, b: UInt32) -> UInt32:
    return a if a > b else b


def min(a: Int, b: Int) -> Int:
    return a if a < b else b


def min(a: Float64, b: Float64) -> Float64:
    return a if a < b else b


def min(a: UInt32, b: UInt32) -> UInt32:
    return a if a < b else b


def min(a: UInt64, b: UInt64) -> UInt64:
    return a if a < b else b
