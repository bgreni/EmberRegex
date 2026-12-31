"""Short matches read out of bit masks: the list verbs of patterns that go
through their match without a choice to come back to, `(\\w+)=(\\S+)`,
`,\\s*`, `<(\\w+)[^>]*>`, `[-+]?\\d+(?:\\.\\d*)?`, `(?<=[a-z])(?=[A-Z])`.

Where matches are ten bytes long and lie side by side, what is slow is the
bytes: the backtracker tests and steps over them one at a time, a table takes
its five cycles for each. Here a window of 63 bytes is classified at once, one
64-bit mask per byte set of the pattern (`TokWindow`), and a match is a few bit
operations on those: a loop is "count the ones from here", a class a bit test,
the next place where a match can begin the lowest bit of one more mask. The
work per match does not depend on how long its runs are, and no branch does
either.

`tok_plan` says which patterns: every loop is over one byte set and never has
to give a byte back, and an alternation is tried arm by arm (`_tok_walk`, over
the same per-state plan as `_sbt_walk`). So an attempt costs a constant, and
the attempts of a text are linear together whatever they come to.

It is the lane for matches close by and no longer than a window. Whatever
else there is, a longer one, a text without candidates, or one full of false
ones, `tok_next` leaves to the pattern's own search lane."""

from std.bit import count_leading_zeros, count_trailing_zeros, pop_count
from std.collections import Array
from std.memory import bitcast
from std.sys import inlined_assembly
from std.sys.intrinsics import likely, unlikely

from .raw import Raw
from .ast import AnchorKind
from .backtrack import (
    SbtInfo,
    _SP_STRIDE,
    _SbtSt,
    _sbt_body_stops,
    _sbt_check_anchor,
    _sbt_first_byte_test,
    _sbt_single_byte,
    _sbt_slots_load,
    _slots_of,
    _sbt_slots_store,
    sbt_info_at,
)
from .choices import CH_AT_END, CH_EXCL_SEARCH, CH_SURE
from .class_runs import (
    ByteSet,
    _B64,
    _any,
    _hit,
    _mask64,
    _set_bits,
    _short_vec,
    _spread,
)
from .constants import CHAR_NEWLINE, is_word_byte
from .nfa import NFAStateKind
from .simd_kernels import ByteBits, WORD_BITS, bits_of


comptime TOK_SETS = 6
"""The most byte sets a window has masks for."""
comptime TOK_CHARS = 4
"""Single bytes get no masks past so many: more of them than registers cost
more than the compares they replace (20-30 % on `key="value"` lines)."""
comptime TOK_STATES = 96
"""The biggest pattern looked at, in NFA states."""
comptime TOK_CODE = 56
"""The most states walked, those behind an alternation once per arm."""
comptime TOK_FAILS = 12
"""Failed attempts after which a call leaves the text to the search lane: a
list of strings between the pairs of a JSON line has nine."""
comptime TOK_FAILS_SCAN = 5
"""The same where that lane scans for something or has a start plan, and goes
past what fails quicker than the masks do; and where only a window can still
fail (`TokPlan.then`)."""
comptime TOK_THEN = 12
"""The most bytes `TokPlan.then` has: the digits, `.` and `%`."""
comptime TOK_FAR = 64
"""How far on the next window with a candidate may be, where the search lane
has a scan or a plan of its own to go there."""
comptime TOK_BLOCKS = 2
"""Blocks of 64 bytes without a candidate after which it does."""

comptime TOK_NEAR = 3
"""Fewer candidates than that in a window: no text for this lane, where the
search lane scans for one or two bytes, or has a plan for rare ones."""

comptime TOK_NOWHERE = 1 << 62
"""`TokWindow.base` before the first window."""


struct _NearGate(Copyable):
    """Whether a list verb still looks for the next match close by in place:
    in the token lane (`tok_next`), or the candidates one by one
    (`Regex._near_match`). Where matches lie far apart that is a scan for nothing
    in front of every match, so each one that finds none doubles the number of
    matches it then sits out, and each one that finds one halves it."""

    var skip: Int
    var backoff: Int

    @always_inline
    def __init__(out self):
        self.skip = 0
        self.backoff = 0

    @always_inline
    def asked(mut self) -> Bool:
        """Is it this match's turn?"""
        if self.skip == 0:
            return True
        self.skip -= 1
        return False

    @always_inline
    def answer(mut self, found: Bool):
        if found:
            self.backoff >>= 1
        else:
            self.backoff = min(2 * self.backoff + 1, 63)
            self.skip = self.backoff

    @always_inline
    def failed(mut self, steps: Int):
        """An attempt of so many steps came to nothing: the longer it was,
        the longer until the next."""
        self.backoff = min(2 * self.backoff + steps, 63)
        self.skip = self.backoff


@fieldwise_init
struct TokPlan(Copyable, Movable, TrivialRegisterPassable):
    """What `tok_plan` found. No pointers inside."""

    var ok: Bool
    var n: Int
    """How many sets there are."""
    var sets: SIMD[DType.uint64, 4 * TOK_SETS + 8]
    """The sets a window has a mask for, four words each."""
    var first: Int
    """The set of the bytes a match can begin at, or -1: at any."""
    var by_line: Bool
    """A match may begin at the start of a line..."""
    var line: Int
    """...at the bytes of this set (-1: any)."""
    var newline: Int
    var word: Int
    """The set of the word bytes, where the pattern has a word anchor, or
    -1."""
    var by_word: Bool
    """A match only begins at the start of a word."""
    var at_end: Bool
    """A match may begin where the text ends."""
    var lead: Int
    """The set of the loop every match begins with, or -1: one attempt that
    fails in a run of it fails for the rest of the run."""
    var prior: Int
    """The set of the lookbehind that every match begins with, or -1..."""
    var prior_at: Int
    """...and its state: a candidate has passed it."""
    var prior_not: Bool
    var whole: Int
    """The set of `(?=(?:\\d{3})+(?!\\d))`, which every match begins with or
    has behind its first byte, or -1..."""
    var whole_n: Int
    """...how many bytes a pass takes..."""
    var whole_at: Int
    """...and which of the two."""
    var then: Int
    """The set of the few bytes that can follow the run that every match begins
    with, or -1 (`(\\w+)=`)."""
    var then_first: Bool
    """That run may be empty (`\\s*,`)."""
    var scan: ByteBits
    """The bytes of the text that a candidate is at or right behind."""
    var joined: SIMD[DType.uint64, 2]
    """The SPLITs whose arms are walked up to where they meet, by state."""
    var loops: SIMD[DType.uint64, 2]
    """The SPLITs that are the head of a loop over more than one byte."""
    var doubt: SIMD[DType.uint64, 2]
    """Those of them that could have to give back a pass, if what is behind
    them fails."""
    var gives: SIMD[DType.uint64, 2]
    """The states behind a loop that may have to give bytes back, by
    `_TokScan.last_exit`."""
    var may_be_empty: Bool
    var eager: Bool
    """Slots are written on the way in: they are read, or written again."""
    var dirty: Bool
    """What failed may leave slots written."""

    @staticmethod
    def none() -> Self:
        return Self(
            ok=False,
            n=0,
            sets=0,
            first=-1,
            by_line=False,
            line=-1,
            newline=-1,
            word=-1,
            by_word=False,
            at_end=False,
            lead=-1,
            prior=-1,
            prior_at=-1,
            prior_not=False,
            whole=-1,
            whole_n=0,
            whole_at=0,
            then=-1,
            then_first=False,
            scan=0,
            joined=0,
            loops=0,
            doubt=0,
            gives=0,
            may_be_empty=False,
            eager=False,
            dirty=False,
        )

    def bits(self, k: Int) -> ByteBits:
        """Comptime: set `k`."""
        return ByteBits(
            self.sets[4 * k],
            self.sets[4 * k + 1],
            self.sets[4 * k + 2],
            self.sets[4 * k + 3],
        )

    def begins(self, set: ByteBits) -> Bool:
        """Comptime: does `set` hold every byte a match can begin with? Not
        where one may begin at the end of the text: there is no byte."""
        return (
            self.first >= 0
            and not self.by_line
            and not self.at_end
            and (self.bits(self.first) & ~set).reduce_or() == 0
        )

    def find(self, set: ByteBits) -> Int:
        """Comptime: the index of a set, or -1; that is the answer for no byte
        (which `first` is where every match begins a line) as well."""
        if set.reduce_or() == 0:
            return -1
        for k in range(self.n):
            if self.bits(k).ne(set).reduce_or():
                continue
            return k
        return -1


def _holds(m: SIMD[DType.uint64, 2], s: Int) -> Bool:
    """Comptime: is state `s` in the set `m`?"""
    return (m[s >> 6] >> UInt64(s & 63)) & 1 != 0


def _put(mut m: SIMD[DType.uint64, 2], s: Int):
    m[s >> 6] |= UInt64(1) << UInt64(s & 63)


def _passes(info: SbtInfo) -> Bool:
    """Comptime: a SAVE, or a SPLIT with one way on."""
    return info.kind == NFAStateKind.save or (
        info.kind == NFAStateKind.split and info.out2 < 0
    )


def _takes(info: SbtInfo) -> ByteBits:
    """Comptime: the bytes a consuming state takes."""
    return bitcast[DType.uint64, 4](~_sbt_body_stops(info))


struct _TokScan[o: Origin]:
    """`tok_plan`'s walk over the per-state plan at `p`."""

    var p: Pointer[Byte, Self.o]
    var n: Int
    var plan: TokPlan
    var code: Int
    var fuel: Int
    """States that `decided` and `eats` may still look at."""

    def __init__(out self, p: Pointer[Byte, Self.o], n: Int):
        self.p = p
        self.n = n
        self.plan = TokPlan.none()
        self.plan.ok = True
        self.code = 0
        self.fuel = 4 * TOK_CODE

    def info(self, s: Int) -> SbtInfo:
        return sbt_info_at(self.p.unsafe_offset(s * _SP_STRIDE))

    def add(mut self, set: ByteBits) -> Int:
        """The index of `set` among the plan's."""
        var k = self.plan.find(set)
        if k >= 0:
            return k
        k = self.plan.n
        if k == TOK_SETS:
            self.plan.ok = False
            return 0
        for j in range(4):
            self.plan.sets[4 * k + j] = set[j]
        self.plan.n = k + 1
        return k

    def behind_saves(self, start: Int) -> Int:
        var s = start
        while True:
            var st = self.info(s)
            if not _passes(st):
                return s
            s = st.out1

    def keeps(mut self, set: ByteBits, exit: Int, word: Bool) -> Bool:
        """Is what is behind a greedy loop never better off with fewer passes,
        if each begins with a byte of `set`? It cannot begin with one of them,
        or cannot fail. `word`: wherever the loop can be left before one of
        them, a word byte is in front."""
        var e = self.info(exit)
        if e.has(CH_SURE):
            return True
        var goes = bitcast[DType.uint64, 4](e.search)
        var x = self.info(self.behind_saves(exit))
        match x.kind:
            case .anchor:
                # Between two bytes of the run the condition does not hold.
                match x.anchor_type:
                    case .word_boundary | .word_start | .word_end:
                        if (set & ~WORD_BITS).reduce_or() == 0 and (
                            word or x.anchor_type == AnchorKind.word_end
                        ):
                            return True
                    case .eol | .eol_multiline:
                        goes = bits_of([Int(CHAR_NEWLINE)])
                        # A run that holds the newline in front of the end
                        # goes on to the end, where `$` holds as well.
                        if x.anchor_type == AnchorKind.eol and (
                            self.info(self.behind_saves(x.out1)).kind
                            == NFAStateKind.`match`
                        ):
                            return True
                    case _:
                        pass
            case .lookahead:
                var b = self.info(x.sub_start)
                if b.kind.is_consuming():
                    if not x.negated:
                        goes &= _takes(b)
                    elif self.info(b.out1).kind == NFAStateKind.`match`:
                        goes = ~_takes(b)
            case .backref:
                var g = self.group(x.backref_group)
                if g >= 0:
                    goes = bitcast[DType.uint64, 4](self.info(g).search)
            case _:
                pass
        return (goes & set).reduce_or() == 0

    def run_keeps(mut self, set: ByteBits, exit: Int, word: Bool) -> Bool:
        """The same for a loop over the single bytes of `set`: there may be a
        loop behind it that takes them as well. `word`: it takes one at least,
        or has a word byte in front."""
        if self.keeps(set, exit, word):
            return True
        var x = self.info(self.behind_saves(exit))
        if not x.simple_loop or x.counted.ok:
            return False
        return (set & ~_takes(self.info(x.out1))).reduce_or() == 0

    def sure(self, start: Int) -> Bool:
        """Can nothing from `start` on fail any more?"""
        var s = self.behind_saves(start)
        var st = self.info(s)
        if st.simple_loop and st.greedy and not st.counted.ok:
            # `(.+)$`: `$` holds wherever `.` has to stop.
            var e = self.info(self.behind_saves(st.out2))
            if (
                e.kind == NFAStateKind.anchor
                and e.anchor_type == AnchorKind.eol_multiline
                and self.info(e.out1).has(CH_SURE)
            ):
                var rest = ~_takes(self.info(st.out1))
                return (rest & ~bits_of([Int(CHAR_NEWLINE)])).reduce_or() == 0
        return st.has(CH_SURE)

    def last_exit(self, exit: Int) -> Tuple[ByteBits, Bool]:
        """Where one byte decides whether a loop can be left for `exit`, the
        bytes at which it can, and whether it can where the text ends; else no
        byte. `[A-Z]+(?![a-z])`, `\\n\\s*\\n`: greedy, it ends at the last such
        place of its run."""
        var x = self.info(self.behind_saves(exit))
        if x.kind.is_consuming() and not x.counted.ok:
            if self.sure(x.out1):
                return (_takes(x), False)
        elif x.kind == NFAStateKind.lookahead and self.info(x.out1).has(
            CH_SURE
        ):
            var b = self.info(x.sub_start)
            if (
                b.kind.is_consuming()
                and not b.counted.ok
                and self.info(b.out1).kind == NFAStateKind.`match`
            ):
                return (~_takes(b) if x.negated else _takes(b), x.negated)
        return (ByteBits(0), False)

    def leaves(mut self, set: ByteBits, exit: Int, word: Bool) -> Bool:
        """Can `_tok_walk` find the place where the greedy loop over the bytes
        of `set` ends?"""
        if self.run_keeps(set, exit, word):
            return True
        var at = self.last_exit(exit)
        if at[0].reduce_or() == 0:
            return False
        _ = self.add(~at[0] if at[1] else at[0])
        _put(self.plan.gives, exit)
        return True

    def group(mut self, g: Int) -> Int:
        """The state in group `g` that all its matches begin at, if they take
        a byte; else -1."""
        var at = -1
        var end = -1
        for s in range(self.n):
            var st = self.info(s)
            if st.kind != NFAStateKind.save:
                continue
            if st.save_slot == 2 * g - 2:
                if at >= 0:
                    return -1
                at = s
            elif st.save_slot == 2 * g - 1:
                end = s
        return at if at >= 0 and end >= 0 and self.eats(at, end) else -1

    def eats(mut self, start: Int, stop: Int) -> Bool:
        """Does every way from `start` to `stop` take a byte?"""
        var s = start
        while s != stop:
            self.fuel -= 1
            if self.fuel < 0:
                return False
            var st = self.info(s)
            if st.counted.ok:
                if st.counted.lo > 0:
                    return True
                s = st.counted.exit
                continue
            match st.kind:
                case .char | .charset | .any:
                    return True
                case .split if st.out2 >= 0:
                    if st.simple_loop or (
                        st.on_cycle and self.is_head(s, stop)
                    ):
                        s = st.out2
                        continue
                    if not st.simple_lazy and not self.eats(st.out2, stop):
                        return False
                case .`match`:
                    return False
                case _:
                    pass
            s = st.out1
        return False

    def is_head(self, s: Int, stop: Int) -> Bool:
        """Is the SPLIT `s` the head of a loop: does every way from its first
        arm come back to it, and none to `stop` or to a match?"""
        var seen = SIMD[DType.uint64, 2](0)
        var stack: List[Int] = [self.info(s).out1]
        var back = False
        while len(stack) > 0:
            var t = stack.pop()
            if t == s:
                back = True
                continue
            if t < 0 or _holds(seen, t):
                continue
            _put(seen, t)
            var st = self.info(t)
            if t == stop or st.kind == NFAStateKind.`match`:
                return False
            stack.append(st.out1)
            if st.kind == NFAStateKind.split:
                stack.append(st.out2)
        return back

    def decided(mut self, start: Int, stop: Int) -> Bool:
        """Has a walk from `start` that comes to `stop` left nothing untried
        that another try from there could be better off with?"""
        var s = start
        while s != stop:
            self.fuel -= 1
            if self.fuel < 0:
                return False
            var st = self.info(s)
            if st.counted.ok:
                s = st.counted.exit
            elif st.simple_loop:
                s = st.out2
            elif st.kind == NFAStateKind.`match`:
                return True
            elif st.kind != NFAStateKind.split or st.out2 < 0 or st.simple_lazy:
                s = st.out1
            elif st.on_cycle and self.is_head(s, stop):
                if not self.certain(s):
                    return False
                s = st.out2
            else:
                # The first arm is the right one if it gets there: the other
                # cannot begin with the byte it took.
                var to = st.join if st.join >= 0 else stop
                if (
                    not st.has(CH_EXCL_SEARCH)
                    or not self.eats(st.out1, to)
                    or not self.decided(st.out1, to)
                    or not self.decided(st.out2, to)
                ):
                    return False
                s = to
        return True

    def certain(mut self, head: Int) -> Bool:
        """The same for all passes of the loop at `head`."""
        var st = self.info(head)
        return self.keeps(
            bitcast[DType.uint64, 4](self.info(st.out1).search),
            st.out2,
            # (`(?:a )+\\ba`: a pass ends with any byte.)
            word=False,
        ) and self.decided(st.out1, head)

    def walk(mut self, start: Int, stop: Int):
        """Everything a walk from `start` to a match, or to `stop`, comes
        through; clears `ok` at what `_tok_walk` does not do."""
        var s = start
        # Is the byte in front of `s` a word byte, whatever led here?
        var word = False
        while self.plan.ok and s != stop:
            self.code += 1
            if s < 0 or self.code > TOK_CODE:
                self.plan.ok = False
                return
            var st = self.info(s)
            if st.counted.ok:
                var set = _takes(self.info(st.counted.body))
                _ = self.add(set)
                word = word or st.counted.lo > 0
                if not (
                    st.counted.greedy
                    and self.leaves(set, st.counted.exit, word)
                ):
                    self.plan.ok = False
                word = word and (set & ~WORD_BITS).reduce_or() == 0
                s = st.counted.exit
                continue
            match st.kind:
                case .`match`:
                    return
                case .char:
                    word = (_takes(st) & ~WORD_BITS).reduce_or() == 0
                    s = st.out1
                case .any | .charset:
                    _ = self.add(_takes(st))
                    word = (_takes(st) & ~WORD_BITS).reduce_or() == 0
                    s = st.out1
                case .save:
                    if st.save_slot >= 0 and not st.save_once:
                        self.plan.eager = True
                    s = st.out1
                case .backref:
                    word = False
                    self.plan.eager = True
                    if st.icase or st.icase_unicode or st.negated:
                        self.plan.ok = False
                    s = st.out1
                case .anchor:
                    if st.anchor_type.word_table() != 0:
                        self.plan.word = self.add(WORD_BITS)
                    match st.anchor_type:
                        case (
                            .bol
                            | .eol
                            | .bol_multiline
                            | .eol_multiline
                            | .word_boundary
                            | .not_word_boundary
                            | .word_start
                            | .word_end
                            | .word_start_half
                            | .word_end_half
                        ):
                            pass
                        case _:
                            self.plan.ok = False
                    s = st.out1
                case .lookbehind:
                    var b = self.info(st.sub_start)
                    if (
                        not b.kind.is_consuming()
                        or self.info(b.out1).kind != NFAStateKind.`match`
                    ):
                        self.plan.ok = False
                    s = st.out1
                case .lookahead:
                    self.plan.dirty = True
                    self.walk(st.sub_start, -1)
                    s = st.out1
                case .split:
                    if st.out2 < 0:
                        s = st.out1
                    elif st.simple_loop:
                        var set = _takes(self.info(st.out1))
                        _ = self.add(set)
                        if not self.leaves(set, st.out2, word):
                            self.plan.ok = False
                        word = word and (set & ~WORD_BITS).reduce_or() == 0
                        s = st.out2
                    elif st.simple_lazy:
                        # The first place where the exit can go on is the only
                        # one: the loop cannot step over it, or the exit then
                        # cannot fail any more.
                        var set = _takes(self.info(st.out2))
                        _ = self.add(set)
                        var x = self.info(self.behind_saves(st.out1))
                        if not x.kind.is_consuming():
                            self.plan.ok = False
                            return
                        var goes = _takes(x)
                        _ = self.add(goes)
                        if (goes & set).reduce_or() != 0 and not self.info(
                            x.out1
                        ).has(CH_SURE):
                            self.plan.ok = False
                        word = False
                        s = st.out1
                    elif st.on_cycle and self.is_head(s, stop):
                        _put(self.plan.loops, s)
                        self.plan.dirty = True
                        if not self.certain(s):
                            _put(self.plan.doubt, s)
                            # (What fails behind `stop` would not know.)
                            if stop >= 0:
                                self.plan.ok = False
                        if not st.greedy or not self.eats(st.out1, s):
                            self.plan.ok = False
                        self.walk(st.out1, s)
                        word = False
                        s = st.out2
                    elif st.join >= 0 and (
                        self.info(st.join).has(CH_SURE)
                        or st.has(CH_EXCL_SEARCH)
                        and self.eats(st.out1, st.join)
                        and self.decided(st.out1, st.join)
                        and self.decided(st.out2, st.join)
                    ):
                        # The first arm that gets there is the right one.
                        _put(self.plan.joined, s)
                        self.plan.dirty = True
                        self.walk(st.out1, st.join)
                        self.walk(st.out2, st.join)
                        word = False
                        s = st.join
                    else:
                        self.walk(st.out1, stop)
                        s = st.out2
                case _:
                    self.plan.ok = False

    def masks_of_chars(mut self, start: Int, stop: Int):
        """Masks for the CHAR states too, as long as there are any."""
        var s = start
        while s != stop and self.plan.n < TOK_CHARS:
            var st = self.info(s)
            if st.counted.ok:
                s = st.counted.exit
            elif st.kind == NFAStateKind.`match`:
                return
            elif st.kind == NFAStateKind.split and st.out2 >= 0:
                if st.simple_loop:
                    s = st.out2
                elif _holds(self.plan.loops, s):
                    self.masks_of_chars(st.out1, s)
                    s = st.out2
                elif st.simple_lazy or not _holds(self.plan.joined, s):
                    if not st.simple_lazy:
                        self.masks_of_chars(st.out2, stop)
                    s = st.out1
                else:
                    self.masks_of_chars(st.out1, st.join)
                    self.masks_of_chars(st.out2, st.join)
                    s = st.join
            else:
                if st.kind == NFAStateKind.char:
                    _ = self.add(_takes(st))
                s = st.out1

    def whole_passes(mut self, start: Int):
        """Sets `whole` of the plan."""
        var s = start
        var at = 0
        while True:
            var st = self.info(s)
            if st.kind.is_consuming() and at == 0 and not st.counted.ok:
                at = 1
            elif not (
                _passes(st)
                or st.kind == NFAStateKind.lookbehind
                or st.kind == NFAStateKind.anchor
            ):
                break
            s = st.out1
        var look = self.info(s)
        if look.kind != NFAStateKind.lookahead or look.negated:
            return
        var head = self.behind_saves(look.sub_start)
        var body = head
        var set = _takes(self.info(body))
        var n = 0
        while True:
            var st = self.info(head)
            if (
                not st.kind.is_consuming()
                or st.counted.ok
                or _takes(st).ne(set).reduce_or()
            ):
                break
            n += 1
            head = self.behind_saves(st.out1)
        if (
            n < 2
            or not _holds(self.plan.loops, head)
            or _holds(self.plan.doubt, head)
            or self.behind_saves(self.info(head).out1) != body
            # What is behind the loop cannot begin with such a byte: then only
            # a run of whole passes will do.
            or self.info(self.info(head).out2).has(CH_SURE)
            or (set & bits_of([Int(CHAR_NEWLINE)])).reduce_or() != 0
        ):
            return
        self.plan.whole = self.plan.find(set)
        self.plan.whole_n = n
        self.plan.whole_at = at

    def run_then(mut self, start: Int, set: ByteBits):
        """Sets `then` of the plan, every match of which begins with a loop over
        `set`: to the bytes that have to follow the whole run, where they are
        few and no words are full of them."""
        var s = self.behind_saves(start)
        var some = False
        while True:
            var st = self.info(s)
            if st.counted.ok:
                some = some or st.counted.lo > 0
                s = st.counted.exit
                break
            if st.simple_loop and st.greedy:
                s = st.out2
                break
            if not st.kind.is_consuming() or _takes(st).ne(set).reduce_or():
                return
            some = True
            s = self.behind_saves(st.out1)
        var e = self.info(s)
        var goes = bitcast[DType.uint64, 4](e.search)
        var x = self.info(self.behind_saves(s))
        if x.kind == NFAStateKind.lookahead and not x.negated:
            var b = self.info(x.sub_start)
            if b.kind.is_consuming():
                goes &= _takes(b)
        if (
            e.has(CH_SURE)
            or e.has(CH_AT_END)
            or (
                goes & (set | bits_of([Int(CHAR_NEWLINE), ord(" "), ord("e")]))
            ).reduce_or()
            != 0
            or pop_count(goes).reduce_add() > TOK_THEN
            or (self.plan.n == TOK_SETS and self.plan.find(goes) < 0)
        ):
            return
        self.plan.then = self.add(goes)
        self.plan.then_first = not some

    def starts(
        mut self,
        start: Int,
        line: Bool,
        mut free: ByteBits,
        mut lined: ByteBits,
        mut left: Int,
    ):
        """Adds the bytes at which a match can begin to `free`, those at which
        only one at the start of a line can to `lined`."""
        left -= 1
        if left < 0:
            self.plan.ok = False
            return
        var st = self.info(start)
        if not st.counted.ok:
            match st.kind:
                case .save:
                    self.starts(st.out1, line, free, lined, left)
                    return
                case .split:
                    self.starts(st.out1, line, free, lined, left)
                    if st.out2 >= 0:
                        self.starts(st.out2, line, free, lined, left)
                    return
                case .anchor if st.anchor_type == AnchorKind.bol_multiline:
                    self.starts(st.out1, True, free, lined, left)
                    return
                case _:
                    pass
        self.plan.at_end = self.plan.at_end or st.has(CH_AT_END)
        var set = bitcast[DType.uint64, 4](st.search)
        if line:
            lined |= set
            self.plan.by_line = True
        else:
            free |= set


def tok_plan(
    states: StringLiteral,
    n: Int,
    start: Int,
    lead: Tuple[Bool, SIMD[DType.uint8, 32], Bool],
    word_start: Bool,
    may_be_empty: Bool,
) -> TokPlan:
    """Comptime, once per pattern: `states` is the per-state plan of its `n`
    states (`_SbtPlanOf.plan`), `lead` its `_lead_loop_class`, `word_start` whether
    every match begins at the start of a word."""
    var w = _TokScan(states.ptr(), n)
    w.walk(start, -1)
    if not w.plan.ok:
        return w.plan
    w.plan.dirty = w.plan.dirty or w.plan.eager
    w.plan.may_be_empty = may_be_empty
    var free = ByteBits(0)
    var lined = ByteBits(0)
    var left = TOK_CODE
    w.starts(start, False, free, lined, left)
    comptime ALL = ByteBits(~UInt64(0))
    if free.ne(ALL).reduce_or():
        w.plan.first = w.add(free)
    if w.plan.by_line:
        w.plan.newline = w.add(bits_of([Int(CHAR_NEWLINE)]))
        free |= bits_of([Int(CHAR_NEWLINE)])
        if lined.ne(ALL).reduce_or():
            w.plan.line = w.add(lined)
    if word_start:
        w.plan.word = w.add(WORD_BITS)
        w.plan.by_word = True
    var s = w.behind_saves(start)
    var look = w.info(s)
    if look.kind == NFAStateKind.lookbehind:
        # (One set too many would clear `ok`.)
        var set = _takes(w.info(look.sub_start))
        if w.plan.n < TOK_SETS or w.plan.find(set) >= 0:
            w.plan.prior = w.add(set)
            w.plan.prior_at = s
            w.plan.prior_not = look.negated
    w.whole_passes(start)
    if lead[0]:
        w.plan.lead = w.plan.find(bitcast[DType.uint64, 4](lead[1]))
        if not w.plan.by_line:
            w.run_then(start, bitcast[DType.uint64, 4](lead[1]))
    # The bytes of single characters are compared with one by one where there
    # is no mask left for them.
    w.masks_of_chars(start, -1)
    w.plan.scan = free
    # Something has to say where a match can begin.
    if w.plan.first < 0 and not w.plan.by_line:
        w.plan.ok = False
    return w.plan


@fieldwise_init
struct _TokBytes(Copyable, Movable, TrivialRegisterPassable):
    """What `TokWindow.read` has loaded."""

    var bytes: _B64
    var short: Int
    """0, or `_short_vec`'s width."""
    var rest: Int
    """How many bytes the text has from the window's first on."""

    @always_inline
    def fit(self, m: UInt64) -> UInt64:
        """A mask of `bytes` as one of the window's 63 bytes."""
        if unlikely(self.short != 0):
            return _spread(m, self.short, self.rest)
        return (m >> UInt64(max(64 - self.rest, 0))) & (~UInt64(0) >> 1)


@fieldwise_init
struct TokWindow(ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    """The 63 bytes from `base` on: a mask per set of the plan, and the
    places where a match may begin."""

    var base: Int
    var room: Int
    """So many of the bytes are there; fewer than 63 where the text ends."""
    var starts: UInt64
    """Those behind the last match, or attempt."""
    var behind: UInt64
    """The places behind a word byte, where the plan has `word`."""
    var m0: UInt64
    var m1: UInt64
    var m2: UInt64
    var m3: UInt64
    var m4: UInt64
    var m5: UInt64

    @always_inline
    def __init__(out self, rest: Int):
        """For a text of `rest` bytes."""
        self = Self(-TOK_NOWHERE, min(rest, 63), 0, 0, 0, 0, 0, 0, 0, 0)

    @always_inline
    def leave(mut self):
        """The next match is looked for in a window that begins where the
        caller stands."""
        self.starts = 0
        self.base = -TOK_NOWHERE

    @always_inline
    def get[k: Int](self) -> UInt64:
        comptime if k == 0:
            return self.m0
        elif k == 1:
            return self.m1
        elif k == 2:
            return self.m2
        elif k == 3:
            return self.m3
        elif k == 4:
            return self.m4
        else:
            comptime assert k == 5
            return self.m5

    @always_inline
    def put[k: Int](mut self, m: UInt64):
        comptime if k == 0:
            self.m0 = m
        elif k == 1:
            self.m1 = m
        elif k == 2:
            self.m2 = m
        elif k == 3:
            self.m3 = m
        elif k == 4:
            self.m4 = m
        else:
            comptime assert k == 5
            self.m5 = m

    @always_inline
    def read(self, input: Span[Byte, _]) -> _TokBytes:
        """The bytes of a window that is not empty. What is loaded lies inside
        the text: 64 bytes from `base` on; where fewer are left the last ones
        of the text; and a short text as its two ends."""
        var n = len(input)
        var rest = n - self.base
        var p = Pointer(input.unsafe_ptr())
        if likely(n >= 64):
            return _TokBytes(
                p.unsafe_offset(min(self.base, n - 64)).unsafe_load[width=64](),
                0,
                rest,
            )
        var r = _short_vec(p.unsafe_offset(self.base), rest)
        return _TokBytes(r[0], r[1], rest)

    def equal(self, input: Span[Byte, _], b: UInt8) -> UInt64:
        """The bytes of the window (which has some) that are `b`."""
        var v = self.read(input)
        return v.fit(_mask64(v.bytes.eq(_B64(b))))

    @always_inline
    def load[P: TokPlan](mut self, input: Span[Byte, _], at: Int):
        """Reads the window at `at` <= len(input). Inlined, because out of line
        it cost every short text 3 to 10 ns."""
        assert 0 <= at <= len(input), "a window behind the text"
        var rest = len(input) - at
        self.base = at
        self.room = min(rest, 63)
        if rest == 0:
            comptime for k in range(P.n):
                self.put[k](0)
            self.starts = UInt64(comptime (P.at_end))
            comptime if P.prior >= 0:
                self.starts &= _prior[P](0, input, at)
            comptime if P.word >= 0:
                self.behind = UInt64(
                    at > 0 and is_word_byte(input.unsafe_get(at - 1))
                )
            return
        var v = self.read(input)

        @always_inline
        def bits_of_set[k: Int]() {imm v} -> UInt64:
            comptime S = ByteSet(P.bits(k), 255)
            return _set_bits[S](v.bytes)

        # The sets that are looked at side by side come before any `fit`, which
        # has a branch: compares that two of them share would otherwise live
        # across it, and AVX2 takes such a vector of bits apart lane by lane
        # (`[^,"\\n]*` over a short row: 60 `vpextrb`).
        comptime HERE = P.first if P.first >= 0 else 0
        comptime ALONE = P.first >= 0 and not P.by_line and not P.at_end
        var c = UInt64(0)
        comptime if ALONE:
            c = v.fit(bits_of_set[HERE]())
            # (Not in front of `fit`, a cheaper test: that cost every short text
            # with a match 5 to 10 ns.)
            if c == 0:
                self.starts = 0
                return
        comptime for k in range(P.n):
            comptime if k != HERE or not ALONE:
                self.put[k](bits_of_set[k]())
        comptime for k in range(P.n):
            comptime if k != HERE or not ALONE:
                self.put[k](v.fit(self.get[k]()))
        comptime if ALONE:
            self.put[HERE](c)
        else:
            c = self.get[HERE]()
        comptime if P.first < 0:
            c = (UInt64(1) << UInt64(self.room)) - 1
        comptime if P.by_line:
            var l = (self.get[P.newline]() << 1) | UInt64(
                at == 0 or input.unsafe_get(at - 1) == CHAR_NEWLINE
            )
            comptime if P.line >= 0:
                l &= self.get[P.line]()
            else:
                l &= (UInt64(1) << UInt64(self.room)) - 1
            c |= l
        comptime if P.word >= 0:
            self.behind = (self.get[P.word]() << 1) | UInt64(
                at > 0 and is_word_byte(input.unsafe_get(at - 1))
            )
            comptime if P.by_word:
                c &= ~self.behind
        comptime if P.at_end:
            c |= UInt64(rest <= 63) << UInt64(self.room)
        comptime if P.prior >= 0:
            c &= _prior[P](self.get[P.prior](), input, at)
        comptime if P.whole >= 0:
            c &= _whole[P](self.get[P.whole](), 0, self.room == 63)
        self.starts = c


@always_inline
def tok_absent(input: Span[Byte, _], start: Int, b: UInt8) -> Bool:
    """Have the fewer than 63 bytes from `start` on no `b`?"""
    var rest = len(input) - start
    if rest <= 0:
        return True
    var p = Pointer(input.unsafe_ptr()).unsafe_offset(start)
    return _mask64(_short_vec(p, rest)[0].eq(_B64(b))) == 0


def _prior[P: TokPlan](m: UInt64, input: Span[Byte, _], at: Int) -> UInt64:
    """The places of the window at `at` that the lookbehind in front of every
    match lets through; `m`: the window's mask of its set. (A function of its
    own without `@always_inline`, so that it is not written out for a pattern
    without one; and not of the window, which would travel by value.)"""
    comptime SET = bitcast[DType.uint8, 32](P.bits(P.prior))
    var there = m << 1
    if at > 0:
        there |= UInt64(
            _sbt_first_byte_test[SET, _sbt_single_byte(SET)](
                input.unsafe_get(at - 1)
            )
        )
    return ~there if P.prior_not else there


def _whole[P: TokPlan](m: UInt64, then: UInt64, open: Bool) -> UInt64:
    """The places from which the run of the set `P.whole` has whole passes and
    no byte more, or (`open`) goes on behind the window; `m`: its mask. For
    `P.then`, whose mask is `then`: a run in front of one of those bytes."""
    # From the ends of the runs back, 1, 2, 4, ... passes at a time.
    comptime N = P.whole_n if P.whole >= 0 else 1
    var good = (~m if comptime (P.whole >= 0) else then) & (m << 1)
    var some = m
    comptime for k in range(1, N):
        some &= m >> UInt64(k)
    comptime for k in range(6):
        comptime if N << k < 63:
            good |= (good >> UInt64(N << k)) & some
            some &= some >> UInt64(N << k)
    good &= m
    if open:
        good |= ~UInt64(0) << UInt64(64 - count_leading_zeros(~m << 1 >> 1))
    comptime if P.whole < 0:
        return good | (then if comptime (P.then_first) else 0)
    return good >> UInt64(P.whole_at)


comptime TOP = UInt64(1) << 63
"""Behind the last byte of a window: a walk that comes here, or fails here, does
not know (`$` behind a line of 70 bytes)."""


@always_inline
def _behind(m: UInt64, at: UInt64) -> UInt64:
    """The place behind the ones of `m` that lie side by side from the place
    `at` on; that is `at` if there is none. Places are single bits. The carry of
    one addition runs through the ones, however many: two cycles, where
    counting them and shifting by what was counted takes six, and the next
    step of a walk waits for this one. (`m`'s highest is not set.)"""
    return (m + at) & ~m


@always_inline
def _index(at: UInt64) -> Int:
    """Which bit the place `at` is."""
    return Int(count_trailing_zeros(at))


@always_inline
def _lowest(m: UInt64) -> UInt64:
    """The first place of `m`, or 0."""
    return m & (0 - m)


@always_inline
def _nearer(a: UInt64, b: UInt64) -> UInt64:
    """The first of two places; 0 is one behind the window."""
    return min(a - 1, b - 1) + 1


@always_inline
def _after[n: Int](at: UInt64) -> UInt64:
    """The place `n` bytes on, 0 if that is behind the window. (A shift by 64
    or more has no value of its own: `[a-c]{70,}|\\d`.)"""
    return at << UInt64(n) if comptime (n < 64) else 0


@always_inline
def _miss(at: UInt64) -> UInt64:
    """What a walk returns that the byte at `at` ended: 0, it failed, or TOP."""
    return at & TOP


def _tok_run[pattern: String, idx: Int, stop: Int]() -> Tuple[Int, Int]:
    """Comptime: how many states from the consuming state `idx` on, up to
    four, take the same bytes one behind the other, and the state behind
    them."""
    comptime a = _SbtSt[pattern, idx].info
    comptime b = _SbtSt[pattern, a.out1].info
    comptime if (
        a.out1 == stop
        or b.counted.ok
        or not b.kind.is_consuming()
        or _takes(a).ne(_takes(b)).reduce_or()
    ):
        return (1, a.out1)
    else:
        comptime REST = _tok_run[pattern, a.out1, stop]()
        return (1 + REST[0], REST[1]) if REST[0] < 4 else (1, a.out1)


@always_inline
def _tok_walk[
    pattern: String,
    P: TokPlan,
    idx: Int,
    stop: Int,
    num_slots: Int,
    first: Bool = False,
](
    input: Span[Byte, _],
    w: TokWindow,
    at: UInt64,
    mut slots: Array[Int, num_slots],
) -> UInt64:
    """A walk of the pattern from state `idx`, at the place `at` of the window,
    to a match or to `stop`: the place where it ends, or 0 when it fails. TOP
    says that it does not know: the window ends in front of it. With `first`
    the byte is one of the plan's first set. `_sbt_walk` for what `tok_plan`
    let through."""
    comptime guard idx != stop else:
        return at
    comptime st = _SbtSt[pattern, idx].info

    comptime if st.counted.ok or (
        st.kind == NFAStateKind.split and st.simple_loop
    ):
        comptime C = st.counted.ok
        comptime BODY = st.counted.body if C else st.out1
        comptime TAKES = _takes(_SbtSt[pattern, BODY].info)
        comptime SET = P.find(TAKES)
        comptime LO = st.counted.lo if C else 0
        comptime HI = st.counted.hi if C else -1
        var to: UInt64
        comptime if HI == 1:
            to = at + (w.get[SET]() & at)
        else:
            to = _behind(w.get[SET](), at)
        comptime if 1 < HI < 63:
            to = _nearer(to, at << UInt64(HI))
        comptime OUT = st.counted.exit if C else st.out2
        comptime if _holds(P.gives, OUT):
            # The last place where what is behind the loop can go on.
            comptime AT = _tok_exit[pattern, OUT]()
            var may = w.get[P.find(AT[0])]()
            comptime if AT[1]:
                may = ~may
            if unlikely(to == TOP):
                return TOP
            comptime if LO > 0:
                if unlikely(to - 1 < _after[LO](at) - 1):
                    return 0
            may &= (to << 1) - _after[LO](at)
            if unlikely(may == 0):
                return 0
            to = TOP >> UInt64(count_leading_zeros(may))
        elif LO > Int(first and P.begins(TAKES)):
            if unlikely(to - 1 < _after[LO](at) - 1):
                return _miss(to)
        return _tok_walk[pattern, P, OUT, stop, num_slots](input, w, to, slots)
    elif st.kind == NFAStateKind.`match`:
        return at
    elif st.kind.is_consuming():
        comptime TAKES = _takes(st)
        comptime SET = P.find(TAKES)
        comptime RUN = _tok_run[pattern, idx, stop]() if SET >= 0 else (
            1,
            st.out1,
        )
        comptime if not (RUN[0] == 1 and first and P.begins(TAKES)):
            comptime if SET < 0:
                # A byte that the plan has no mask for.
                var i = _index(at)
                if unlikely(
                    i >= w.room
                    or input.unsafe_get(w.base + i) != UInt8(Int(st.char_value))
                ):
                    return _miss(at)
            elif RUN[0] == 1:
                # (Behind the text, and at TOP, the bit is 0.)
                if unlikely(w.get[SET]() & at == 0):
                    return _miss(at)
            else:
                comptime ALL = (UInt64(1) << UInt64(RUN[0])) - 1
                if unlikely(~w.get[SET]() & (at * ALL) != 0):
                    return TOP if at >= TOP >> UInt64(RUN[0] - 1) else 0
        return _tok_walk[pattern, P, RUN[1], stop, num_slots](
            input, w, at << UInt64(RUN[0]), slots
        )
    elif st.kind == NFAStateKind.save:
        comptime if st.save_slot >= 0 and P.eager:
            slots.unsafe_get(st.save_slot) = w.base + _index(at)
        var r = _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
        comptime if st.save_slot >= 0 and not P.eager:
            if likely(r != 0):
                slots.unsafe_get(st.save_slot) = w.base + _index(at)
        return r
    elif st.kind == NFAStateKind.anchor and st.anchor_type.word_table() != 0:
        comptime HOLDS = st.anchor_type.word_table() & 15
        # (A match begins at the start of a word, if `by_word`.)
        comptime if not (
            first and P.by_word and not P.at_end and (HOLDS >> 1) & 1 == 1
        ):
            if unlikely(at == TOP):
                return TOP
            var here = Int(w.get[P.word]() & at != 0)
            var side = 2 * Int(w.behind & at != 0) | here
            if not likely((HOLDS >> side) & 1 != 0):
                return 0
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.kind == NFAStateKind.anchor:
        if not likely(
            _sbt_check_anchor[anchor_type=st.anchor_type](
                input, len(input), w.base + _index(at)
            )
        ):
            return _miss(at)
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.kind == NFAStateKind.lookahead:
        comptime KEPT = num_slots if (
            st.negated and P.dirty and _tok_writes[pattern, st.sub_start, -1]()
        ) else 0
        var kept = _sbt_slots_load[KEPT](_slots_of(slots))
        var r = _tok_walk[pattern, P, st.sub_start, -1, num_slots](
            input, w, at, slots
        )
        _sbt_slots_store[KEPT](_slots_of(slots), kept)
        # Its end, or the byte that ended it, may lie behind the window.
        if unlikely(r == TOP):
            return TOP
        if not likely((r != 0) != st.negated):
            return _miss(at)
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.kind == NFAStateKind.backref:
        var s = slots.unsafe_get(2 * st.backref_group - 2)
        var n = slots.unsafe_get(2 * st.backref_group - 1) - s
        if s < 0 or n < 0:
            return _miss(at)
        var i = _index(at)
        if i + n > w.room:
            return TOP if i + n >= 63 else 0
        for k in range(n):
            if input.unsafe_get(s + k) != input.unsafe_get(w.base + i + k):
                return _miss(at)
        return _tok_walk[pattern, P, st.out1, stop, num_slots](
            input, w, at << UInt64(n), slots
        )
    elif first and idx == P.prior_at:
        # (Only here: a loop's second pass comes to the same state.)
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.kind == NFAStateKind.lookbehind:
        comptime STOPS = _sbt_body_stops(_SbtSt[pattern, st.sub_start].info)
        var i = w.base + _index(at)
        if not likely(
            (
                i > 0
                and _sbt_first_byte_test[~STOPS, _sbt_single_byte(~STOPS)](
                    input.unsafe_get(i - 1)
                )
            )
            != st.negated
        ):
            return _miss(at)
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.out2 < 0:
        return _tok_walk[pattern, P, st.out1, stop, num_slots, first](
            input, w, at, slots
        )
    elif st.simple_lazy:
        # (`_TokScan.walk`: a state that takes a byte is the way out.)
        comptime BODY = P.find(_takes(_SbtSt[pattern, st.out2].info))
        comptime OUT = _tok_out[pattern, st.out1]()
        comptime EXIT = P.find(_takes(_SbtSt[pattern, OUT].info))
        var last = _behind(w.get[BODY](), at)
        # (`last` is a place of the window, so none is behind it as well.)
        var to = _lowest(w.get[EXIT]() & (0 - at))
        if unlikely(to - 1 > last - 1):
            return _miss(last)
        return _tok_walk[pattern, P, st.out1, stop, num_slots](
            input, w, to, slots
        )
    elif _holds(P.loops, idx):
        var here = at
        comptime BODY = _SbtSt[pattern, st.out1].info
        comptime SET = P.find(_takes(BODY)) if BODY.kind.is_consuming() else -1
        comptime RUN = _tok_run[pattern, st.out1, idx]() if SET >= 0 else (0, 0)
        comptime if SET >= 0 and RUN[1] == idx and not BODY.counted.ok:
            # `(?:\d{3})+`: as many whole passes as the run has.
            var to = _behind(w.get[SET](), at)
            if unlikely(to == TOP):
                return TOP
            here = to >> UInt64((_index(to) - _index(at)) % RUN[0])
        elif P.find(_tok_captured[pattern, st.out1, idx]()) >= 0:
            # `(\\w)*`: the group is the run's last byte.
            comptime CAPTURED = P.find(_tok_captured[pattern, st.out1, idx]())
            here = _behind(w.get[CAPTURED](), at)
            if unlikely(here == TOP):
                return TOP
            if likely(here != at):
                comptime OPENS = BODY.save_slot
                var last = w.base + _index(here) - 1
                slots.unsafe_get(OPENS) = last
                slots.unsafe_get(OPENS ^ 1) = last + 1
        else:
            comptime KEPT = num_slots if P.dirty and _tok_writes[
                pattern, st.out1, idx
            ]() else 0
            comptime PLAIN = _tok_has_plain[pattern, P, st.out1, idx]()
            var plain = UInt64(0)
            comptime if PLAIN:
                plain = _tok_plain[pattern, P, st.out1, idx](input, w, slots)
            while True:
                comptime if PLAIN:
                    here = _behind(plain, here)
                var kept = _sbt_slots_load[KEPT](_slots_of(slots))
                var r = _tok_walk[pattern, P, st.out1, idx, num_slots](
                    input, w, here, slots
                )
                if r == 0:
                    _sbt_slots_store[KEPT](_slots_of(slots), kept)
                    break
                if unlikely(r == TOP):
                    return TOP
                here = r
        var r = _tok_walk[pattern, P, st.out2, stop, num_slots](
            input, w, here, slots
        )
        comptime if _holds(P.doubt, idx):
            # Fewer passes, or other ways through them: not tried here.
            if r == 0:
                return TOP
        return r
    else:
        comptime JOIN = _holds(P.joined, idx)
        comptime TO = st.join if JOIN else stop
        comptime KEPT = num_slots if P.dirty and _tok_writes[
            pattern, st.out1, TO
        ]() else 0
        var kept = _sbt_slots_load[KEPT](_slots_of(slots))
        var r = _tok_walk[pattern, P, st.out1, TO, num_slots, first](
            input, w, at, slots
        )
        if r == 0:
            _sbt_slots_store[KEPT](_slots_of(slots), kept)
            r = _tok_walk[pattern, P, st.out2, TO, num_slots, first](
                input, w, at, slots
            )
        comptime if JOIN:
            if unlikely(r == 0 or r == TOP):
                return r
            return _tok_walk[pattern, P, st.join, stop, num_slots](
                input, w, r, slots
            )
        else:
            return r


def _tok_exit[pattern: String, exit: Int]() -> Tuple[ByteBits, Bool]:
    """Comptime: the set whose mask says where the loop in front of `exit` can
    end (`_TokScan.last_exit`): at its bytes, or (True) at all others."""
    comptime x = _SbtSt[pattern, _tok_out[pattern, exit]()].info
    comptime if x.kind == NFAStateKind.lookahead:
        return (_takes(_SbtSt[pattern, x.sub_start].info), x.negated)
    else:
        return (_takes(x), False)


def _tok_captured[pattern: String, idx: Int, head: Int]() -> ByteBits:
    """Comptime: the byte set of the loop at `head` whose body, from `idx` on, is
    a group around one byte; else no byte."""
    comptime st = _SbtSt[pattern, idx].info
    comptime if st.kind == NFAStateKind.save and st.save_slot >= 0:
        comptime byte = _SbtSt[pattern, st.out1].info
        comptime if byte.kind.is_consuming() and not byte.counted.ok:
            comptime close = _SbtSt[pattern, byte.out1].info
            return _takes(byte) if (
                close.kind == NFAStateKind.save
                and close.save_slot == st.save_slot ^ 1
                and close.out1 == head
            ) else ByteBits(0)
        else:
            return ByteBits(0)
    else:
        return ByteBits(0)


def _tok_has_plain[pattern: String, P: TokPlan, idx: Int, head: Int]() -> Bool:
    """Comptime: has the loop at `head` passes from `idx` on over one byte
    that its mask can tell (`_tok_plain`)?"""
    comptime st = _SbtSt[pattern, idx].info
    comptime if st.kind.is_consuming() and not st.counted.ok:
        return st.out1 == head and P.find(_takes(st)) >= 0
    elif st.kind == NFAStateKind.lookahead and st.negated:
        comptime sub = _SbtSt[pattern, st.sub_start].info
        comptime last = _SbtSt[pattern, sub.out1].info
        return (
            last.kind == NFAStateKind.`match`
            and (
                sub.kind == NFAStateKind.backref
                or sub.kind.is_consuming()
                and P.find(_takes(sub)) >= 0
            )
            and _tok_has_plain[pattern, P, st.out1, head]()
        )
    elif (
        st.kind == NFAStateKind.split
        and st.out2 >= 0
        and not (st.simple_loop or st.simple_lazy or st.counted.ok)
    ):
        comptime arm = _SbtSt[pattern, st.out1].info
        return (
            arm.kind.is_consuming()
            and not arm.counted.ok
            and P.find(_takes(arm)) >= 0
            and _tok_has_plain[pattern, P, st.out2, head]()
        )
    else:
        return False


@always_inline
def _tok_plain[
    pattern: String, P: TokPlan, idx: Int, head: Int
](input: Span[Byte, _], w: TokWindow, slots: Array[Int, _]) -> UInt64:
    """The bytes of the window that a pass from `idx` of the loop at `head`
    takes one by one. (Never TOP.)"""
    comptime st = _SbtSt[pattern, idx].info
    comptime if st.kind.is_consuming():
        return w.get[P.find(_takes(st))]()
    elif st.kind == NFAStateKind.lookahead:
        comptime sub = _SbtSt[pattern, st.sub_start].info
        var not_here: UInt64
        comptime if sub.kind == NFAStateKind.backref:
            # Of a group that holds one byte.
            var s = slots.unsafe_get(2 * sub.backref_group - 2)
            if slots.unsafe_get(2 * sub.backref_group - 1) != s + 1 or s < 0:
                return 0
            not_here = w.equal(input, input.unsafe_get(s))
        else:
            not_here = w.get[P.find(_takes(sub))]()
        return ~not_here & _tok_plain[pattern, P, st.out1, head](
            input, w, slots
        )
    else:
        # (The first arm cannot begin with it.)
        comptime ARM = P.find(_takes(_SbtSt[pattern, st.out1].info))
        return ~w.get[ARM]() & _tok_plain[pattern, P, st.out2, head](
            input, w, slots
        )


def _tok_writes[pattern: String, idx: Int, stop: Int]() -> Bool:
    """Comptime: can a walk from `idx` to `stop` write a slot? (A loop on the
    way that leads back to `idx` counts as one that does.)"""
    comptime st = _SbtSt[pattern, idx].info
    comptime if idx == stop or idx < 0 or st.kind == NFAStateKind.`match`:
        return False
    elif st.kind == NFAStateKind.save or st.sub_start >= 0:
        return True
    elif st.counted.ok:
        return _tok_writes[pattern, st.counted.exit, stop]()
    elif st.simple_loop:
        return _tok_writes[pattern, st.out2, stop]()
    elif st.simple_lazy or st.kind != NFAStateKind.split or st.out2 < 0:
        return _tok_writes[pattern, st.out1, stop]()
    elif st.on_cycle:
        return True
    else:
        return (
            _tok_writes[pattern, st.out1, stop]()
            or _tok_writes[pattern, st.out2, stop]()
        )


def _tok_out[pattern: String, idx: Int]() -> Int:
    """Comptime: the state behind the SAVEs at `idx`."""
    comptime st = _SbtSt[pattern, idx].info
    comptime if _passes(st):
        return _tok_out[pattern, st.out1]()
    else:
        return idx


@always_inline
def tok_next[
    pattern: String,
    P: TokPlan,
    start: Int,
    num_slots: Int,
    allowed: Int,
    far: Bool,
    least: Int,
    strict: Bool,
    scanned: Bool,
](
    input: Span[Byte, _],
    mut pos: Int,
    mut w: TokWindow,
    mut near: _NearGate,
    mut slots: Array[Int, num_slots],
) -> Tuple[Int, Int]:
    """The next match from `pos` on as (start, end), with its `slots`, which
    were all -1. Or (-1, -1): then `pos` is behind the text when there is none
    left, and else where the search lane has to go on. `w` belongs to one walk
    over one text, and as long as it has `starts` nobody else may move `pos`.
    `far`: that lane has no scan for something rare.
    `allowed`: how many attempts may fail, 0 for any number: it has none at
    all. `least`: a window with fewer candidates (runs of them) is no success,
    because that lane goes from one to the next by itself; `strict`: it is a
    failure. 0 where that lane has nothing to do so with. `scanned`: it goes
    over a gap with a scan, so one of more than TOK_FAR bytes is a failure.

    `near` is asked in front of a window, not of a match: a window with places
    left is worth its next one whatever has been before, and what the gate
    goes by would cost each match a third of its time. That it was not this
    lane's turn is the second kind of (-1, -1) as well."""
    var fails = allowed
    while True:
        if unlikely(w.starts == 0):
            var next = pos
            var used = w.base >= 0
            # (The last window is this lane's whatever the gate says: the other
            # one's set-up takes longer than to see that nothing is there.)
            if w.room == 63 and len(input) - pos >= 63 and not near.asked():
                w.leave()
                return (-1, -1)
            if used:
                # (Not `pos` on the other way: that of the first window is a
                # constant.)
                next = _guessed(w.base + 63)
            var since = pos
            # (A match ended in the last window: that is a success, not a
            # window. Counting them cost each one a tenth of its time.)
            var hit = used and pos > w.base
            # (`used` and `next` say in each round what the last one left. To
            # find that out from `w` again made the compiler prepare a load
            # in front of every match.)
            var on = hit
            while True:
                if used:
                    # Nothing begins in the rest of this window.
                    # (The empty match at the end of a text that ends 62 bytes
                    # into the window has failed.)
                    if w.room < 63 or next > len(input):
                        pos = len(input) + 1
                        return (-1, -1)
                    # (The lane's search begins behind the window; it sees the
                    # byte in front.)
                    # A window without a candidate is a failure as well:
                    # newlines stop `_tok_far` on every line, and `(?m)^\d+,`
                    # over prose was read to the end (30 scans for one byte
                    # instead of 3).
                    # (Where that lane has a scan for something rare, the
                    # window behind one with a match is asked as it is, and no
                    # other: `,\s*` over CSV.)
                    if comptime (far) or not on:
                        fails -= 1
                        if not comptime (far) or fails == 0:
                            near.answer(False)
                            pos = next
                            w.leave()
                            return (-1, -1)
                        next = _tok_far[P](input, next)
                        if next < 0:
                            pos = -next
                            w.leave()
                            return (-1, -1)
                w.load[P](input, next)
                comptime if P.then >= 0 and strict:
                    # (Else behind the first failure, see below.)
                    if w.room == 63:
                        w.starts &= _whole[P](
                            w.get[P.lead](), w.get[P.then](), True
                        )
                pos = next
                if w.starts != 0:
                    break
                if w.room < 63:
                    pos = len(input) + 1
                    return (-1, -1)
                used = True
                on = False
                next += 63
            # (In the last window there is nothing left to decide.)
            if w.room == 63:
                var few = False
                comptime if least > 0:
                    few = Int(pop_count(w.starts & ~(w.starts << 1))) < least
                comptime if allowed > 0:
                    # (Where that lane has no scan it is no better at a gap that
                    # `_tok_far` crosses.)
                    if few if comptime (strict) else (
                        comptime (scanned) and pos - since > TOK_FAR
                    ):
                        near.answer(False)
                    elif not few and (comptime (strict) or hit):
                        comptime if allowed == TOK_FAILS and not strict:
                            near.backoff = 0
                        else:
                            near.backoff >>= 1 if comptime (strict) else 2
        var at = _lowest(w.starts)
        var end = _tok_walk[pattern, P, start, -1, num_slots, True](
            input, w, at, slots
        )
        if likely(end != 0 and end != TOP):
            # The next one begins there or behind it, or one byte on.
            comptime if P.may_be_empty:
                w.starts &= 0 - (end + (end & at))
            else:
                w.starts &= 0 - end
            return (w.base + _index(at), w.base + _index(end))
        comptime if num_slots > 0:
            # (A walk that does not know writes them as one that got through.)
            if comptime (P.dirty) or end == TOP:
                slots = Array[Int, num_slots](fill=-1)
        if end == TOP:
            pos = w.base + _index(at)
            w.leave()
            if at == 1:
                near.answer(False)
                # A match, if it is one, longer than a window.
                return (-1, -1)
            # The window that begins here.
            continue
        comptime if P.lead >= 0:
            w.starts &= (0 - _behind(w.get[P.lead](), at)) & ~at
            comptime if P.then >= 0:
                # Not before the first failure: it is a dozen cycles.
                w.starts &= _whole[P](
                    w.get[P.lead](), w.get[P.then](), w.room == 63
                )
        else:
            w.starts ^= at
        comptime if allowed > 0:
            fails -= 1
            if fails == 0:
                comptime if allowed == TOK_FAILS:
                    if pos > w.base:
                        near.backoff = 0
                pos = min(w.base + _index(w.starts | TOP), len(input) + 1)
                w.leave()
                near.answer(False)
                return (-1, -1)


@always_inline
def _guessed(x: Int) -> Int:
    """`x`, on a way through a branch that has to stay one. What picks the next
    window depends on the last one's bits: as a conditional move each load waits
    for them, 30 to 40 cycles, where a branch lets the processor go ahead."""
    return inlined_assembly["", Int, constraints="=r,0", has_side_effect=True](
        x
    )


@no_inline
def _tok_far[P: TokPlan](input: Span[Byte, _], start: Int) -> Int:
    """Where the next window begins after one, up to `start`, without another
    candidate; its negative where that is TOK_BLOCKS blocks on."""
    comptime SCAN = ByteSet(P.scan, 255)
    var at = start
    comptime if P.by_line:
        # The line that begins at `start` is no byte of the text further on.
        if input.unsafe_get(start - 1) == UInt8(CHAR_NEWLINE):
            return start
    comptime for _ in range(TOK_BLOCKS):
        if at + 64 > len(input) or _any(
            _hit[SCAN](
                input.unsafe_ptr().unsafe_offset(at).unsafe_load[width=64]()
            )
        ):
            # (The byte before may be a newline.)
            return at - Int(comptime (P.by_line)) if at > start else at
        at = _guessed(at + 64)
    return -at
