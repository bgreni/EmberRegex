"""The signal an engine raises to hand its input to a fallback engine,
and which engine that is."""

from std.memory import unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys.intrinsics import likely, unlikely

from .raw import ordinal


enum EngineGaveUp(Writable):
    """Why an engine stopped without an answer.

    Raised as a typed error (`raises EngineGaveUp`): a one-byte value in
    the alternate-return slot, with no `Error` object behind it. `Regex`
    catches it and re-runs the call on the engine that cannot give up
    (the Pike VM, or the heap-stack backtracker for backreferences).
    """

    case sbt_budget
    """The specialized backtracker exhausted SBT_BUDGET or its stack
    bound, so its "no match" may be a false negative."""
    case llf_state_cap
    """The lazy DFA's state cache kept filling without paying for itself
    (`LazyLF._room`)."""
    case step_limit
    """The caller's `max_steps` ran out (`Regex._bt_limited`). Never
    leaves the library: the `try_` verbs raise `MatchLimitExceeded`."""


enum MatchLimitExceeded(Writable):
    """The error of the `try_` verbs of `Regex` and `RegexSet`: the call
    spent its `max_steps` before it had an answer, so whether the input
    matches is not known."""

    case steps
    """The whole call needs more than `max_steps` steps."""


enum SbtFallback(Writable):
    """What a pattern of the specialized backtracker runs on when that
    walk gives up (`sbt_fallback`, nfa.mojo). One answer for every place
    that has to ask: `_sbt_run`, the verbs' `except` handlers
    (`Regex._has_backref`), and the set lane's `confirm_span`."""

    case pike
    """The Pike VM. The walk has SBT_BUDGET steps."""
    case heap
    """The heap-stack backtracker, because the Pike VM cannot run a
    backreference. The walk is unbudgeted, like Python's and PCRE's, so
    only the stack bound can stop it, and it never raises."""
    case heap_memo
    """The heap-stack backtracker again, for an atomic group: no thread
    list can resume behind the group at a later position than the one it
    entered at. Nothing in such a pattern reads a capture, so the walk is
    given SBT_BUDGET steps, and behind it the heap walk keeps one bit per
    (SPLIT, position) that failed. It never raises either."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


struct SbtMemo(Movable, Sized):
    """What the walks of one search write down about failures: `len` words of
    a bitset (`_sbt_run_memo`, `hbt_memo_words`) or, for a pattern with a
    backreference, `_HbtFails`' set. Empty until a walk has given up.

    An address and not a `List`: a search that never gives up pays one test
    here, where the destructor of a List that may own a buffer costs 8 to
    14 ns."""

    var addr: Int
    """The words, or 0."""
    var _len: Int

    @always_inline
    def __init__(out self):
        self.addr = 0
        self._len = 0

    @always_inline
    def __init__(out self, words: Int):
        self = Self()
        self.fill(words)

    @always_inline
    def __deinit__(deinit self):
        if self.addr != 0:
            _sbt_memo_free(self.addr)

    @always_inline
    def __len__(self) -> Int:
        return self._len

    @no_inline
    def fill(mut self, words: Int):
        """Starts again with `words` empty words, and at least one, which
        stands for "too big for a memo"."""
        self.clear()
        self._len = max(words, 1)
        var p = unsafe_alloc[Int](self._len)
        unsafe_memset_zero(p, self._len)
        self.addr = Int(p)

    @no_inline
    def clear(mut self):
        if self.addr != 0:
            _sbt_memo_free(self.addr)
        self.addr = 0
        self._len = 0

    @always_inline
    def word(self, i: Int) -> ref[MutAnyOrigin] Int:
        return Pointer[Int, MutAnyOrigin](unsafe_from_address=self.addr)[
            unsafe_offset=i
        ]


@no_inline
def _sbt_memo_free(at: Int):
    Pointer[Int, MutAnyOrigin](unsafe_from_address=at).unsafe_free()


# What the walk of a pattern that reads captures may spend before the heap
# walk with its set of failures takes over: SBT_BACKREF_FIRST and
# SBT_BACKREF_CREDIT per byte. After the first give-up all later attempts of
# the search share SBT_BACKREF_CREDIT per byte, on top of
# SBT_HEAP_RETRY_BUDGET each.
comptime SBT_BACKREF_FIRST = 1 << 21
comptime SBT_BACKREF_CREDIT = 32

# The same for the later attempts of a search whose pattern falls back to
# the heap walk's failure memo (`SbtFallback.heap_memo`), once one attempt
# has given up: enough to refuse a start that cannot match without copying
# the NFA for the heap walk, not enough to explore the same tree again at
# every start.
comptime SBT_HEAP_RETRY_BUDGET = 2_000


@always_inline
def sbt_backref_budget(input_len: Int, memo: SbtMemo) -> Int:
    """The budget of a walk that reads captures: what stays linear, or is a few
    milliseconds of work, never leaves it. The bits of both show the compiler
    that they are far above zero, so that the first tests of an attempt fold:
    1 to 4 ns each."""
    if likely(len(memo) == 0):
        return SBT_BACKREF_FIRST | (
            input_len * SBT_BACKREF_CREDIT & (Int.max >> 1)
        )
    return SBT_HEAP_RETRY_BUDGET | (memo.word(0) & (Int.max >> 1))


@always_inline
def sbt_backref_spent(memo: SbtMemo, left: Int):
    """Behind a walk with that budget, of which `left` is left."""
    if unlikely(len(memo) != 0):
        memo.word(0) = max(min(memo.word(0), left), 0)
