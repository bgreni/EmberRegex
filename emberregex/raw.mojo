"""The pointer that the comptime analyses index with."""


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
