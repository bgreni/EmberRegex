"""NFA construction via Thompson's algorithm.

Converts an AST into an NFA with epsilon transitions (SPLIT states).
Each AST node maps to a small NFA fragment with a start state and
a list of dangling output arrows (patch list).
"""


from .raw import (
    Raw,
    max,
    min,
    of_ordinal,
    ordinal,
    range,
    span_cut,
)
from .constants import (
    CHAR_A_LOWER,
    CHAR_A_UPPER,
    CHAR_CR,
    CHAR_LPAREN,
    CHAR_NEWLINE,
    CHAR_RPAREN,
    CHAR_STAR,
    CHAR_Z_LOWER,
    CHAR_Z_UPPER,
    ascii_to_lower,
)
from .ast import (
    AST,
    ASTNode,
    ASTNodeKind,
    AnchorKind,
    AstAnchor,
)
from .charset import BITMAP_WIDTH, CharSet, CharRange, pool_charset
from .utf8 import (
    UTF8_SEQ_LEN_SHIFT,
    UTF8_SEQ_WORDS,
    case_fold_ranges,
    case_orbit,
    negate_ranges,
    normalize_ranges,
    ucp_word_ranges,
    utf8_encoded_len,
    utf8_seq_table,
)
from .fallback import SbtFallback
from .flags import RegexFlags
from .parser import parse
from .result import byte_char, string_of
from .static_bytes import filled_string, static_bytes
from std.memory import bitcast
from std.os import abort
from std.sys import size_of


enum NFAStateKind(Writable):
    """The kind of an NFA state."""

    case char
    """Match a single character."""
    case charset
    """Match a character in a charset."""
    case any
    """Match any character but a newline (dot)."""
    case split
    """Epsilon fork (two out-edges)."""
    case `match`
    """Accept state."""
    case save
    """Capture group boundary."""
    case anchor
    """Zero-width assertion."""
    case lookahead
    """Zero-width lookahead assertion."""
    case lookbehind
    """Zero-width lookbehind assertion."""
    case backref
    """Backreference to a captured group."""
    case atomic
    """Entry of an atomic group: `out1` is its body, `sub_start` its CUT.
    A walker runs the body on its own, up to the CUT, keeps the first way
    through and goes on behind the CUT; nothing comes back into the body.
    To an analysis that follows `out1` the group is a plain one, which
    admits more."""
    case cut
    """End of an atomic body; `out1` is the continuation, or a join
    (`NFAState.join_state`) when `negated`."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)

    def code(self) -> Int:
        """A dense integer for the kind (its declaration order), for the
        analysis passes that keep the state kinds as SIMD lanes."""
        return ordinal(self)

    def is_consuming(self) -> Bool:
        """Does a state of this kind consume an input byte?"""
        match self:
            case .char | .charset | .any:
                return True
            case _:
                return False


def _kind_of_code(code: Int) -> NFAStateKind:
    """Inverse of `NFAStateKind.code()`. A code no kind has aborts: read
    as some default kind, a new kind missing here would be a silently
    wrong automaton."""
    if not 0 <= code <= NFAStateKind.cut.code():
        abort(String("no NFAStateKind has code ", code))
    return of_ordinal[NFAStateKind](code)


struct NFAState(Copyable, Movable, TrivialRegisterPassable):
    """A single state in the NFA."""

    var kind: NFAStateKind
    var char_value: UInt32  # For CHAR states
    var charset_index: Int  # For CHARSET states (-1 = none)
    var out1: Int  # First output state (-1 = dangling)
    var out2: Int  # Second output state, for SPLIT (-1 = none)
    var greedy: Bool  # For SPLIT: prefer out1 (greedy) or out2 (lazy)
    var save_slot: Int  # For SAVE states: slot index
    var anchor_type: AnchorKind  # For ANCHOR states (`.none` otherwise)
    var sub_start: Int  # For LOOKAHEAD/LOOKBEHIND: sub-pattern start; for ATOMIC: its CUT
    var negated: Bool
    """For LOOKAHEAD/LOOKBEHIND: positive vs negative. For a SPLIT: it is a
    join (`join_state`). For a BACKREF or a CUT: its `out1` is a join, to
    be resolved by whether the reference, or the atomic body, consumed a
    byte."""
    var lookbehind_len: Int  # For LOOKBEHIND: fewest bytes to look back
    var lookbehind_max: Int  # For LOOKBEHIND: most bytes to look back
    var backref_group: Int
    """For BACKREF: group index (1-based). For the closing SAVE of a group
    that a backreference inside it reads: the hidden slot holding the
    start of the capture being closed (see `NFA.hidden_slots`). For a
    SPLIT while the NFA is being built: a conditional on that group, `yes`
    in `out1` and `no` in `out2`; `_lower_conditionals` removes them all,
    so no engine ever sees one."""
    var icase: Bool  # For BACKREF: case-insensitive comparison (baked in at construction)
    var icase_unicode: Bool  # For BACKREF under (?iu): codepoint-wise folded compare
    var report_id: Int  # For MATCH in union NFAs: pattern id (-1 = single-pattern)

    def __init__(out self, kind: NFAStateKind):
        self.kind = kind
        self.char_value = 0
        self.charset_index = -1
        self.out1 = -1
        self.out2 = -1
        self.greedy = True
        self.save_slot = -1
        self.anchor_type = AnchorKind.none
        self.sub_start = -1
        self.negated = False
        self.lookbehind_len = -1
        self.lookbehind_max = -1
        self.backref_group = -1
        self.icase = False
        self.icase_unicode = False
        self.report_id = -1

    @staticmethod
    def char_state(ch: UInt32) -> NFAState:
        var s = NFAState(NFAStateKind.char)
        s.char_value = ch
        return s

    @staticmethod
    def charset_state(cs_idx: Int) -> NFAState:
        var s = NFAState(NFAStateKind.charset)
        s.charset_index = cs_idx
        return s

    @staticmethod
    def any_state() -> NFAState:
        return NFAState(NFAStateKind.any)

    @staticmethod
    def split_state(out1: Int, out2: Int, greedy: Bool = True) -> NFAState:
        var s = NFAState(NFAStateKind.split)
        s.out1 = out1
        s.out2 = out2
        s.greedy = greedy
        return s

    @staticmethod
    def join_state(consumed: Int, empty: Int) -> NFAState:
        """A two-way exit of a state whose width is only known at run time:
        `out1` is where the walk goes on after it consumed something,
        `out2` after it matched empty (`_split_by_consumed`). A walker
        that runs the state in front of it picks the edge itself and
        never lands on the join; every analysis sees an ordinary SPLIT,
        which admits both edges and is therefore a sound superset."""
        var s = NFAState.split_state(consumed, empty)
        s.negated = True
        return s

    @staticmethod
    def match_state() -> NFAState:
        return NFAState(NFAStateKind.match)

    @staticmethod
    def save_state(slot: Int) -> NFAState:
        var s = NFAState(NFAStateKind.save)
        s.save_slot = slot
        return s

    @staticmethod
    def anchor_state(anchor_type: AnchorKind) -> NFAState:
        var s = NFAState(NFAStateKind.anchor)
        s.anchor_type = anchor_type
        return s

    @staticmethod
    def lookahead_state(sub_start: Int, negated: Bool) -> NFAState:
        var s = NFAState(NFAStateKind.lookahead)
        s.sub_start = sub_start
        s.negated = negated
        return s

    @staticmethod
    def lookbehind_state(
        sub_start: Int, negated: Bool, length: Int, longest: Int
    ) -> NFAState:
        var s = NFAState(NFAStateKind.lookbehind)
        s.sub_start = sub_start
        s.negated = negated
        s.lookbehind_len = length
        s.lookbehind_max = longest
        return s

    @staticmethod
    def backref_state(group: Int) -> NFAState:
        var s = NFAState(NFAStateKind.backref)
        s.backref_group = group
        return s


comptime _STATE_WORDS = size_of[NFAState]() // 8


@always_inline
def _new_states(mut nfa: NFA, count: Int) -> Int:
    """Grow the pool by `count` states for the caller to write (with
    `_put_state`), and return the index of the first."""
    var first = len(nfa.states)
    nfa.states.resize(unsafe_uninit_length=first + count)
    return first


@always_inline
def _put_state[
    o: MutOrigin, //
](states: Pointer[NFAState, o], at: Int, st: NFAState):
    """Write a copy of `st` at `at`, as words.

    An `NFAState` is plain integers and nothing else, so its bytes are its
    value. In the comptime interpreter these two loads and stores are
    ~4 us where `List.append(st.copy())` is ~100, a move per level of it
    at ~30 us each."""
    comptime assert (
        size_of[NFAState]() % 8 == 0
        and _STATE_WORDS >= 8
        and _STATE_WORDS <= 16
    ), "two 8-word stores no longer cover an NFAState"
    var src = Pointer(to=st).unsafe_bitcast[Int64]()
    var dst = states.unsafe_offset(at).unsafe_bitcast[Int64]()
    dst.unsafe_store(src.unsafe_load[width=8]())
    comptime rest = _STATE_WORDS - 8
    dst.unsafe_offset(rest).unsafe_store(
        src.unsafe_offset(rest).unsafe_load[width=8]()
    )


struct NFAFragment(Movable):
    """An NFA fragment produced during Thompson's construction.

    `start` is the index of the entry state.
    `outs` is a list of (state_index, slot) pairs where slot is 1 or 2
    indicating which output (out1 or out2) is dangling and needs patching.
    """

    var start: Int
    var outs: List[Int]  # Indices of states with dangling out1
    var out_slots: List[Int]  # 1 or 2 for each entry in outs

    def __init__(out self, start: Int):
        self.start = start
        self.outs = List[Int]()
        self.out_slots = List[Int]()

    def add_out(mut self, state_idx: Int, slot: Int):
        self.outs.append(state_idx)
        self.out_slots.append(slot)


enum RunEdge(Writable):
    """What a pattern that is one repeated class asks of the text beside its
    match (`ClassRunShape`)."""

    case free
    """Nothing."""
    case word
    """No ASCII word byte: `\\b`, where the class has word bytes only."""
    case word_u
    """No word character of UCP."""
    case line
    """A newline, or the end of the input: `(?m)^`, `(?m)$`."""
    case byte
    """A byte of `ClassRunShape.prior`: `(?<=[a-z])(?=[A-Z])`."""
    case no_byte
    """None of them: `(?<![a-z])(?=[A-Z])`."""
    case lead
    """A character of `ClassRunShape.prior`, no member of the class, which is
    the first one of the match: `#\\w+`, `\\p{Lu}\\p{Ll}+`."""

    def __eq__(self, other: Self) -> Bool:
        return ordinal(self) == ordinal(other)


# The longest literal behind the class: longer ones are rare enough to look for
# first (`_use_rev_literal`).
comptime RUN_TAIL_MAX = 8


@fieldwise_init
struct ClassRunShape(Copyable, Movable, TrivialRegisterPassable):
    """The pattern read as `C{lo,hi}` between two conditions, for the search
    verbs of class_runs.mojo. Numbers only: the NFA is copied and packed all
    over, and most patterns are not this."""

    var valid: Bool
    var whole: Bool
    """`match()` asks for no more than `lo` to `most` members of the class (and
    the literal): also set for `^[a-z]*$`, which is no search of this lane."""
    var most: Int
    """`hi`, but for a lazy repetition, which `match()` takes to its end."""
    var lo: Int
    var hi: Int
    """-1: no upper bound. 0: the class is only looked at, `(?=[A-Z])`."""
    var left: RunEdge
    var right: RunEdge
    var charset: Int
    """The class as the parser left it in `NFA.charsets`, before negation
    and case folding; -1 for a dot."""
    var literal: Int
    """The character repeated, when it is not a class; or -1."""
    var flags: Int
    """`RegexFlags` in force at the class."""
    var tail_n: Int
    """`C{lo,}` is followed by this many ASCII characters (`\\w+ing`); 0 for
    a pattern that is the class alone."""
    var tail: SIMD[DType.uint8, RUN_TAIL_MAX]
    """They, and as `tail_alt` each in its other case under (?i)."""
    var tail_alt: SIMD[DType.uint8, RUN_TAIL_MAX]
    var prior: Int
    """The class of `RunEdge.byte` and `.lead`: `charset`, or -2 less the
    character."""
    var outer: RunEdge
    """What a `RunEdge.lead` asks of the text in front of it."""
    var inner: Int
    """Bit g: group g + 1 holds the match without its `RunEdge.lead`."""

    @staticmethod
    def none() -> Self:
        return Self(
            False,
            False,
            0,
            0,
            0,
            RunEdge.free,
            RunEdge.free,
            -1,
            -1,
            0,
            0,
            SIMD[DType.uint8, RUN_TAIL_MAX](0),
            SIMD[DType.uint8, RUN_TAIL_MAX](0),
            -1,
            RunEdge.free,
            0,
        )

    def add_tail(mut self, ch: Int, flags: RegexFlags) -> Bool:
        """One more character behind the class; False when it is not one the
        lane compares."""
        if ch < 0 or ch > 0x7F or self.tail_n == RUN_TAIL_MAX:
            return False
        var alt = ch
        if flags.ignorecase():
            if flags.unicode():
                # `s` and `k` have a case above U+007F.
                return False
            if CHAR_A_LOWER <= UInt8(ch | 0x20) <= CHAR_Z_LOWER:
                alt = ch ^ 0x20
        self.tail[self.tail_n] = UInt8(ch)
        self.tail_alt[self.tail_n] = UInt8(alt)
        self.tail_n += 1
        return True

    def code_points(self, nfa: NFA) -> List[Int]:
        """Comptime: the class, as `_leaf_points` gives it."""
        return _leaf_points(nfa, self.charset, self.literal, self.flags)


@fieldwise_init
struct BoxShape(Copyable, Movable, TrivialRegisterPassable):
    """The pattern read as one byte, any number of a class, one byte:
    `<[^>]*>`, `"([^"]*)"`, `\\[.*?\\]`; or as the same with an escape among
    the class bytes, `"(?:[^"\\\\]|\\\\.)*"`. For class_runs.mojo, like
    `ClassRunShape`; the leaves are given as that one's class is."""

    var valid: Bool
    var lo: Int
    """The least number of class bytes."""
    var lazy: Bool
    var inner: Int
    """Bit g - 1: group g holds the class bytes, not the whole match."""
    var esc: Int
    """The byte that escapes the next one, or -1."""
    var flags: Int
    var charsets: SIMD[DType.int, 8]
    var literals: SIMD[DType.int, 8]

    @staticmethod
    def none() -> Self:
        return Self(
            False,
            0,
            False,
            0,
            -1,
            0,
            SIMD[DType.int, 8](-1),
            SIMD[DType.int, 8](-1),
        )

    def code_points(self, nfa: NFA, leaf: Int) -> List[Int]:
        """Comptime: leaf 0 (the first byte), 1 (the class), 2 (the last
        byte), 3 (what can be escaped) or 4 (the class again, behind the
        escape) as `_leaf_points` gives it."""
        return _leaf_points(
            nfa, Int(self.charsets[leaf]), Int(self.literals[leaf]), self.flags
        )


def _leaf_points(
    nfa: NFA, charset: Int, literal: Int, flags_value: Int
) -> List[Int]:
    """Comptime: a class (`charset` as the parser left it), a character
    (`literal`) or, both -1, a dot as sorted, disjoint (lo, hi) pairs, of code
    points in UTF-8 mode and of bytes otherwise."""
    var flags = RegexFlags(flags_value)
    if literal >= 0 and not flags.ignorecase():
        return [literal, literal]
    var cs = CharSet()
    if literal >= 0:
        cs.add_range(UInt32(literal), UInt32(literal))
    elif charset >= 0:
        cs = nfa.charsets[charset].copy()
    elif flags.dotall():
        cs.add_range(0, 0x10FFFF)
    else:
        cs.add_range(UInt32(CHAR_NEWLINE), UInt32(CHAR_NEWLINE))
        if flags.crlf():
            cs.add_range(UInt32(CHAR_CR), UInt32(CHAR_CR))
        cs.negate()
    if flags.unicode():
        return normalize_ranges(_class_codepoints(cs, flags))
    if flags.ignorecase():
        _add_case_folding(cs)
    cs.build_bitmap()
    var out = List[Int]()
    var first = -1
    # Most bytes of the bitmap are eight members, or none.
    for i in range(BITMAP_WIDTH):
        var bits = Int(cs.bitmap[i])
        if cs.negated:
            bits ^= 0xFF
        if bits == (0 if first < 0 else 0xFF):
            continue
        for b in range(8 * i, 8 * i + 8):
            if ((bits >> (b & 7)) & 1) != 0:
                if first < 0:
                    first = b
            elif first >= 0:
                out.append(first)
                out.append(b - 1)
                first = -1
    if first >= 0:
        out.append(first)
        out.append(0xFF)
    return out^


struct NFA(Copyable):
    """A complete NFA for a regex pattern.

    All flag-dependent behavior is baked into NFA states during construction:
    - MULTILINE: BOL/EOL anchor states use BOL_MULTILINE/EOL_MULTILINE kinds
    - IGNORECASE: LITERAL → CHARSET with both cases; BACKREF states carry icase field
    - DOTALL: DOT → CHARSET matching everything including newline
    - CRLF: DOT → CHARSET without `\\r` and `\\n`; with MULTILINE, `^` and
      `$` are the BOL_CRLF / EOL_CRLF kinds
    """

    var states: List[NFAState]
    var charsets: List[CharSet]
    var start: Int
    var group_count: Int
    var has_lazy: Bool
    var can_use_dfa: Bool
    var has_word_boundary: Bool
    """Some ANCHOR state is a WORD_BOUNDARY / NOT_WORD_BOUNDARY. The
    single-pattern DFA lanes model these with a per-state look-behind
    class (static_dfa.mojo); the set lanes do not, and clear
    `can_use_dfa` for such unions themselves (set_nfa.mojo)."""
    var is_unicode: Bool
    """Pattern compiled in UTF-8 mode ((?u)/(*UTF8)). The iteration verbs
    read it so the zero-width scan bump advances a whole codepoint —
    an empty match must never be reported mid-codepoint."""
    var byte_part: Bool
    """A pattern in UTF-8 mode with a part in byte mode (`(?-u:\\xa9)`) that
    can take a byte from 0x80 up. Its matches may begin and end inside a
    character, so the searches try every byte, and refuse an EMPTY match
    there (`inside_char`, utf8.mojo). Without one, nothing but an empty
    match can start on a continuation byte. False in a union NFA, where
    `pattern_unicode` answers."""
    var start_anchor: AnchorKind  # Anchor at pattern start, or `.none`
    var start_after_leading_anchor: Int
    """State index reached after the leading ANCHOR (when start_anchor is
    not `.none`). Used by callers that have already verified the anchor
    condition externally so they can skip the redundant in-engine check."""
    var confirm_ids: List[Int]
    """Union NFAs only: report ids whose pattern was WIDENED into a
    superset (lookaround dropped, backreferences expanded) and whose
    reports are therefore candidates until the exact backtracker agrees.
    See set_prefilter.mojo."""
    var pattern_starts: List[Int]
    """Union NFAs only: entry state of each pattern's fragment, indexed by
    report id. Empty for single-pattern NFAs. Start-of-match needs it —
    the reverse automaton accepts for pattern i exactly when i's fragment
    entry is live, and the shared SPLIT chain hides that."""
    var hidden_slots: Int
    """Slots past the `2 * group_count` capture slots, one per group with
    a backreference to it INSIDE it (`(?:(a|b\\1)c)+`). Such a reference
    reads the group's last COMPLETED capture (Perl's and Rust
    fancy-regex's rule), so the pair in the capture slots has to stay
    whole while the group is open again: the opening SAVE writes the
    hidden slot, and the closing one moves it into the start slot
    together with its own write of the end. Only the two backtrackers
    run a backreference, so only they know (`_sbt_try_match` and
    `heapbt_match` widen the caller's slots)."""
    var pattern_unicode: List[Bool]
    """Union NFAs only: True for report ids compiled in UTF-8 mode
    ((?u)/(*UTF8)), indexed by report id. The set engines drop those ids'
    zero-width reports at mid-codepoint offsets — no engine reports an
    offset inside a multi-byte character. False for a pattern with a byte
    part (`byte_part`), whose other matches may end there (set_nfa.mojo,
    `_open_byte_part`). Empty for single-pattern NFAs
    (their verbs use the codepoint-aware scan bump instead)."""
    var run: ClassRunShape
    """The pattern as one repeated class (`_class_run_shape`)."""
    var box: BoxShape
    """The pattern as a class between two bytes (`_box_shape`)."""
    var start_arm: Bool
    """The pattern begins with an alternation of which one arm is `^`."""
    var folds: List[Int]
    """While the NFA is built, five cells per class that the pattern may use
    again: the class (an index into `charsets`, or `-1 - c` for the letter
    `c`) and the flags; then its states, first and end, and which of them it
    starts at. In byte mode, with -1 for the flags: its set under
    IGNORECASE."""

    def __init__(out self):
        self.states = List[NFAState]()
        self.charsets = List[CharSet]()
        self.start = 0
        self.group_count = 0
        self.has_lazy = False
        self.can_use_dfa = True
        self.has_word_boundary = False
        self.is_unicode = False
        self.byte_part = False
        self.start_arm = False
        self.start_anchor = AnchorKind.none
        self.start_after_leading_anchor = -1
        self.pattern_starts = List[Int]()
        self.confirm_ids = List[Int]()
        self.hidden_slots = 0
        self.pattern_unicode = List[Bool]()
        self.run = ClassRunShape.none()
        self.box = BoxShape.none()
        self.folds = List[Int]()

    def add_state(mut self, var state: NFAState) -> Int:
        var idx = len(self.states)
        self.states.append(state)
        return idx

    def patch(mut self, frag: NFAFragment, target: Int):
        """Patch all dangling outputs in the fragment to point to target."""
        var outs = Raw(frag.outs.unsafe_ptr())
        var slots = frag.out_slots.unsafe_ptr()
        var states = Raw(self.states.unsafe_ptr())
        for i in range(len(frag.outs)):
            ref state = states[unsafe_offset=outs[unsafe_offset=i]]
            if slots[unsafe_offset=i] == 1:
                state.out1 = target
            else:
                state.out2 = target


def build_nfa(
    var ast: AST, flags: RegexFlags = RegexFlags(), out nfa: NFA
) raises:
    """Build an NFA from an AST using Thompson's construction.

    `flags` is the merged set of regex flags (explicit + inline).

    All flag-dependent behavior is baked into NFA states:
    - MULTILINE: BOL/EOL nodes emit BOL_MULTILINE/EOL_MULTILINE states
    - IGNORECASE: LITERAL → CHARSET; charsets gain case-folded ranges; BACKREF.icase = True
    - DOTALL: DOT → CHARSET matching 0..0x10FFFF
    """
    nfa = NFA()
    nfa.start_arm = _start_arm(ast, flags.multiline())

    # Transfer charsets from AST to NFA. IGNORECASE folding happens per
    # CHAR_CLASS node in _build_fragment with the *effective* flags, so
    # scoped groups ((?i:...) / (?-i:...)) apply to charsets too.
    nfa.charsets = ast.charsets^
    ast.charsets = []
    nfa.group_count = ast.group_count
    nfa.hidden_slots = len(ast.open_refs)
    nfa.is_unicode = flags.unicode()
    nfa.run = _class_run_shape(ast, flags)
    if not nfa.run.valid:
        nfa.box = _box_shape(ast, flags)
    # Growing moves every state: room for the usual one or two per node.
    nfa.states.reserve(2 * len(ast.nodes) + 2)

    if ast.root == -1:
        # Empty pattern — just a match state
        var match_idx = nfa.add_state(NFAState.match_state())
        nfa.start = match_idx
        return

    var frag = _build_fragment(nfa, ast, ast.root, flags)

    # Add match state and patch fragment outputs to it
    var match_idx = nfa.add_state(NFAState.match_state())
    nfa.patch(frag, match_idx)
    nfa.start = frag.start
    nfa.folds = List[Int]()

    # `(?u:...)` in a byte pattern may have such a part too; that one's
    # searches go byte by byte anyway.
    nfa.byte_part = nfa.byte_part and nfa.is_unicode

    _merge_loops(nfa)
    if ast.has_atomic:
        _lower_atomics(nfa)
    if len(ast.cond_groups) > 0:
        _lower_conditionals(nfa, ast.cond_groups)
    if nfa.hidden_slots > 0 and not _nfa_has_backref(nfa):
        _drop_hidden_slots(nfa, ast.open_refs)

    # Detect start anchor by walking epsilon transitions from start
    _detect_start_anchor(nfa)


def _start_arm(mut ast: AST, multiline: Bool) -> Bool:
    """Does the pattern begin with an alternation of which one arm is `^`
    (`(?:^|/)x`)? With `drop_start` that arm goes, and there is none."""
    var at = ast.root
    while at >= 0:
        ref node = ast.nodes.unsafe_ptr()[unsafe_offset=at]
        match node.kind:
            case .concat | .group if len(node.children) > 0:
                at = node.children.unsafe_get(0)
                ref first = ast.nodes.unsafe_ptr()[unsafe_offset=at]
                if (
                    len(node.children) > 1
                    and first.kind == ASTNodeKind.concat
                    and len(first.children) == 0
                ):
                    # What `(?i)` in front leaves.
                    at = node.children.unsafe_get(1)
            case .alternation:
                var others = List[Int]()
                for k in range(len(node.children)):
                    var arm = node.children.unsafe_get(k)
                    ref n = ast.nodes.unsafe_ptr()[unsafe_offset=arm]
                    if n.kind != ASTNodeKind.anchor or not (
                        n.anchor_type == AstAnchor.bos
                        or n.anchor_type == AstAnchor.bol
                        and not multiline
                    ):
                        others.append(arm)
                var has = len(others) < len(node.children) and len(others) > 0
                if has and ast.drop_start:
                    var one = others[0]
                    if len(others) > 1:
                        one = ast.one_class(others)
                    if one >= 0:
                        var arm = ast.nodes.unsafe_get(one).copy()
                        if arm.charset_index >= 0:
                            # (The parser is done with its own.)
                            ast.charsets[arm.charset_index].build_bitmap()
                        ast.nodes.unsafe_set(at, arm^)
                    else:
                        ast.nodes.unsafe_get(at).children = others^
                return has and not ast.drop_start
            case _:
                return False
    return False


def _class_run_shape(ast: AST, var flags: RegexFlags) -> ClassRunShape:
    """The pattern as `C{lo,hi}` with a condition on either side: one class,
    `.` or character under at most one quantifier, in groups that hold all of
    the match, behind and in front of `\\b` or a line anchor of (?m); or as
    `C{lo,}` and a literal between such conditions; or as a byte and
    `C{lo,hi}`. Not `valid` for anything else; that costs a node or two."""
    var out = ClassRunShape.none()
    if ast.root < 0:
        return out
    var nodes = Raw(ast.nodes.unsafe_ptr())
    var n = ast.root
    var groups = 0
    var counted = False
    var greedy = True
    var atomic = False
    var tailed = False
    var search = True
    out.lo = 1
    out.hi = 1
    while True:
        ref nd = nodes[unsafe_offset=n]
        match nd.kind:
            case .group:
                if nd.group_index >= 0:
                    if counted or out.tail_n > 0:
                        # Its capture is the last round only, or not all
                        # of the match.
                        return out
                    groups += 1
                n = nd.children[0]
            case .scoped_flags:
                var was = flags.unicode()
                flags = RegexFlags(
                    (flags.value | nd.flags_val) & ~nd.charset_index
                )
                if flags.unicode() != was:
                    return out
                n = nd.children[0]
            case .atomic:
                if counted:
                    return out
                atomic = True
                n = nd.children[0]
            case .quantifier:
                if counted or nd.quantifier_max == 0:
                    return out
                counted = True
                search = search and (nd.quantifier_min > 0 or out.tail_n > 0)
                out.lo = nd.quantifier_min
                out.hi = nd.quantifier_max
                greedy = nd.greedy
                n = nd.children[0]
            case .lookahead if not (nd.negated or counted or groups > 0):
                # (`\b(?=a)\b` has an edge on either side.)
                _ = (
                    out.left == RunEdge.free
                    and out.right == RunEdge.free
                    and _look_shape(nodes, n, -1, flags, out)
                )
                return out
            case .concat:
                var last = len(nd.children) - 1
                if (
                    last > 0
                    and groups == 0
                    and out.left == RunEdge.free
                    and out.right == RunEdge.free
                    and _look_shape(
                        nodes,
                        nd.children[last],
                        nd.children[last - 1],
                        flags,
                        out,
                    )
                ):
                    # In front of them only what flags leave.
                    for i in range(last - 1):
                        ref part = nodes[unsafe_offset=nd.children[i]]
                        out.valid &= part.kind == ASTNodeKind.concat and (
                            len(part.children) == 0
                        )
                    return out
                var body = -1
                for i in range(len(nd.children)):
                    var c = nd.children[i]
                    ref part = nodes[unsafe_offset=c]
                    if part.kind == ASTNodeKind.anchor:
                        if (
                            not (counted or tailed)
                            and (
                                part.anchor_type
                                in (AstAnchor.eol, AstAnchor.eos) if body
                                >= 0 else part.anchor_type
                                in (AstAnchor.bol, AstAnchor.bos)
                            )
                            and not flags.multiline()
                        ):
                            # An end of the input: nothing to `match()`.
                            search = False
                            continue
                        var edge = _run_edge(part.anchor_type, flags, body < 0)
                        if edge == RunEdge.free or counted or tailed:
                            return out
                        if body < 0 and out.left == RunEdge.free:
                            out.left = edge
                        elif body >= 0 and out.right == RunEdge.free:
                            out.right = edge
                        else:
                            return out
                    elif (
                        part.kind != ASTNodeKind.concat
                        or len(part.children) > 0
                    ):
                        if body >= 0:
                            if (
                                (
                                    part.kind == ASTNodeKind.quantifier
                                    or part.kind == ASTNodeKind.group
                                )
                                and out.left != RunEdge.lead
                                and not counted
                                and search
                            ):
                                out.prior = _run_leaf(nodes, body)
                                if out.prior == -1:
                                    return out
                                out.outer = out.left
                                out.left = RunEdge.lead
                                out.inner = groups
                                out.flags = flags.value
                                body = c
                            elif (
                                part.kind != ASTNodeKind.literal
                                or out.left == RunEdge.lead
                                or counted
                                or tailed
                                or out.right != RunEdge.free
                                or not out.add_tail(Int(part.char_value), flags)
                            ):
                                return out
                        else:
                            body = c
                if body < 0:
                    return out
                tailed = out.tail_n > 0
                # An anchor in a group with the body, one outside it: both
                # fine. A condition inside the capture is outside the bytes.
                n = body
            case .literal | .dot | .char_class:
                if nd.kind == ASTNodeKind.char_class:
                    out.charset = nd.charset_index
                elif nd.kind == ASTNodeKind.literal:
                    if (
                        not counted
                        and not flags.ignorecase()
                        and nd.char_value > 0x7F
                    ):
                        # More than one byte: the literal scan's.
                        return out
                    out.literal = Int(nd.char_value)
                break
            case _:
                return out
    if groups != ast.group_count or (
        out.tail_n > 0 and (out.hi >= 0 or not greedy or atomic)
    ):
        return out
    if out.left == RunEdge.lead:
        # (The byte and the class are read under the same flags.)
        if not counted or out.flags != flags.value:
            return out
        out.inner = (1 << groups) - (1 << out.inner)
    out.most = out.hi
    if out.right != RunEdge.free:
        if atomic and out.hi >= 0:
            # Gives nothing back to end where the condition holds.
            return out
    elif not greedy:
        out.hi = out.lo
    out.flags = flags.value
    out.valid = search
    # (Between conditions there is no empty word.)
    out.whole = (
        out.left != RunEdge.lead
        and out.lo > 0
        or (out.left == RunEdge.free and out.right == RunEdge.free)
    )
    return out


def _run_leaf(nodes: Raw[ASTNode, _], n: Int) -> Int:
    """The class or ASCII character at node `n` as `ClassRunShape.prior` has
    it, or -1."""
    ref nd = nodes[unsafe_offset=n]
    if nd.kind == ASTNodeKind.char_class:
        return nd.charset_index
    if nd.kind == ASTNodeKind.literal and nd.char_value <= 0x7F:
        return -2 - Int(nd.char_value)
    return -1


def _look_shape(
    nodes: Raw[ASTNode, _],
    ahead: Int,
    behind: Int,
    flags: RegexFlags,
    mut out: ClassRunShape,
) -> Bool:
    """`(?=[A-Z])` at node `ahead`, behind `(?<=[a-z])` or `(?<![a-z])` at node
    `behind` if there is one, each of one class or character."""

    ref look = nodes[unsafe_offset=ahead]
    if look.kind != ASTNodeKind.lookahead or look.negated:
        return False
    var set = _run_leaf(nodes, look.children[0])
    if behind >= 0:
        ref look = nodes[unsafe_offset=behind]
        if look.kind != ASTNodeKind.lookbehind:
            return False
        out.prior = _run_leaf(nodes, look.children[0])
        if out.prior == -1:
            return False
        out.left = RunEdge.no_byte if look.negated else RunEdge.byte
    if set == -1:
        return False
    out.charset = max(set, -1)
    out.literal = max(-2 - set, -1)
    out.flags = flags.value
    out.hi = 0
    out.valid = True
    return True


def _endless(ast: AST, n: Int, lo: Int) -> Int:
    """What `n` repeats at least `lo` times, without an upper bound; -1 when
    it is no such loop. Possessive or not."""
    ref nd = Raw(ast.nodes.unsafe_ptr())[unsafe_offset=n]
    if nd.kind == ASTNodeKind.atomic:
        return _endless(ast, nd.children[0], lo)
    if (
        nd.kind != ASTNodeKind.quantifier
        or nd.quantifier_max >= 0
        or nd.quantifier_min != lo
    ):
        return -1
    return nd.children[0]


def _escape(ast: AST, n: Int, parts: Int) -> Int:
    """The ASCII character, no letter, that leads the `parts` parts of `n`, or
    -1."""
    var nodes = Raw(ast.nodes.unsafe_ptr())
    ref nd = nodes[unsafe_offset=n]
    if nd.kind != ASTNodeKind.concat or len(nd.children) != parts:
        return -1
    ref e = nodes[unsafe_offset=nd.children[0]]
    if e.kind != ASTNodeKind.literal or Int(e.char_value) > 0x7F:
        return -1
    # A letter may stand for two under (?i).
    var c = e.char_value
    return Int(c) if ascii_to_lower(c) == _to_upper(c) else -1


def _box_shape(ast: AST, var flags: RegexFlags) -> BoxShape:
    """The pattern as a byte, `C*` or `C{lo,}`, and a byte, with captures
    around all of it or around the class bytes; for `C*` and `C+` also
    `(?:C|eD)*`, `(?:C+|eD)+` (e a character, D a class, in either order) and
    `C*(?:eDC*)*`. Not `valid` for anything else."""
    var out = BoxShape.none()
    if ast.root < 0:
        return out
    var nodes = Raw(ast.nodes.unsafe_ptr())
    var n = ast.root
    var groups = 0
    # The parts of the concatenation looked at last, without the empty ones
    # that `(?s)` leaves.
    var parts = List[Int]()

    def split(n: Int) {mut parts, imm nodes}:
        parts.clear()
        for c in nodes[unsafe_offset=n].children:
            ref part = nodes[unsafe_offset=c]
            if part.kind != ASTNodeKind.concat or len(part.children) > 0:
                parts.append(c)

    while True:
        ref nd = nodes[unsafe_offset=n]
        match nd.kind:
            case .concat:
                split(n)
                if len(parts) != 1:
                    break
                n = parts[0]
                continue
            case .group:
                if nd.group_index >= 0:
                    groups += 1
            case .scoped_flags:
                var was = flags.unicode()
                flags = RegexFlags(
                    (flags.value | nd.flags_val) & ~nd.charset_index
                )
                if flags.unicode() != was:
                    return out
            case _:
                return out
        n = nd.children[0]

    def leaf(n: Int, i: Int) {mut out, imm nodes} -> Bool:
        ref nd = nodes[unsafe_offset=n]
        match nd.kind:
            case .char_class:
                out.charsets[i] = nd.charset_index
            case .literal:
                var ch = Int(nd.char_value)
                if ch > 0xFF:
                    return False
                out.literals[i] = ch
            case .dot:
                pass
            case _:
                return False
        return True

    var last = len(parts) - 1
    if last < 2 or not leaf(parts[0], 0) or not leaf(parts[last], 2):
        return out
    n = parts[1]
    if last == 3:
        # `C*(?:eDC*)*`.
        var c = _endless(ast, n, 0)
        var more = _endless(ast, parts[2], 0)
        if c < 0 or more < 0 or groups != ast.group_count:
            return out
        out.esc = _escape(ast, more, 3)
        if out.esc < 0:
            return out
        ref tail = nodes[unsafe_offset=more].children
        var again = _endless(ast, tail[2], 0)
        out.valid = (
            leaf(c, 1) and leaf(tail[1], 3) and again >= 0 and leaf(again, 4)
        )
        out.flags = flags.value
        return out
    if last != 2:
        return out
    var counted = False
    var atomic = False
    while True:
        ref nd = nodes[unsafe_offset=n]
        match nd.kind:
            case .group:
                if nd.group_index >= 0:
                    if counted or nd.group_index > 60:
                        return out
                    groups += 1
                    out.inner |= 1 << (nd.group_index - 1)
            case .concat:
                split(n)
                if len(parts) != 1:
                    return out
                n = parts[0]
                continue
            case .atomic:
                if counted:
                    return out
                atomic = True
            case .quantifier:
                if counted or nd.quantifier_max >= 0:
                    return out
                counted = True
                out.lo = nd.quantifier_min
                out.lazy = not nd.greedy
            case .alternation if counted and out.lo <= 1:
                if len(nd.children) != 2:
                    return out
                var one = nd.children[0]
                var two = nd.children[1]
                if nodes[unsafe_offset=one].kind == ASTNodeKind.concat:
                    swap(one, two)
                n = _endless(ast, one, 1)
                if n < 0:
                    n = one
                out.esc = _escape(ast, two, 2)
                if out.esc < 0 or not leaf(
                    nodes[unsafe_offset=two].children[1], 3
                ):
                    return out
                break
            case _:
                break
        n = nd.children[0]
    if not counted or not leaf(n, 1):
        return out
    if groups != ast.group_count or (atomic and out.lazy):
        return out
    out.flags = flags.value
    out.valid = True
    return out


def _run_edge(anchor: AstAnchor, flags: RegexFlags, left: Bool) -> RunEdge:
    """The condition `anchor` puts on the text on one side of a class run
    whose members are all on its good side (`ClassRuns` checks that), or
    `.free` when it is another one."""
    match anchor:
        case .bol if left and flags.multiline() and not flags.crlf():
            return RunEdge.line
        case .eol if not left and flags.multiline() and not flags.crlf():
            return RunEdge.line
        case .word_boundary:
            return RunEdge.word_u if flags.ucp() else RunEdge.word
        case .word_start if left:
            return RunEdge.word_u if flags.ucp() else RunEdge.word
        case .word_end if not left:
            return RunEdge.word_u if flags.ucp() else RunEdge.word
        case _:
            return RunEdge.free


def _drop_hidden_slots(mut nfa: NFA, groups: List[Int]):
    """Give the groups of `groups` (`AST.open_refs`) their ordinary SAVE pair
    back, once no BACKREF is left to read them from inside: a reference
    under `{0}` builds no state (`(a\\1{0})+`), and one in a conditional's
    arm goes when the condition can never hold there. Without a BACKREF the
    pattern is open to the engines that know no hidden slot (the Pike
    VM)."""
    for i in range(len(nfa.states)):
        ref st = nfa.states.unsafe_get(i)
        if st.kind != NFAStateKind.save:
            continue
        st.backref_group = -1
        if st.save_slot >= 2 * nfa.group_count:
            st.save_slot = (
                2 * groups.unsafe_get(st.save_slot - 2 * nfa.group_count) - 2
            )
    nfa.hidden_slots = 0


def split_cycle_flags(nfa: NFA) -> List[Bool]:
    """Comptime: per-state flag, True when the state lies on a directed
    cycle of the graph (SPLIT -> out1+out2, MATCH ->
    nothing, everything else -> out1).

    One iterative Tarjan SCC pass: a state is on a cycle exactly when its
    SCC has more than one member, or it points at itself. A whole-graph
    walk per SPLIT made engine selection quadratic —
    `(?u)\\p{L}+` has ~800 cyclic SPLITs over ~2100 states, and the
    per-split whole-graph walks cost minutes in the comptime interpreter.
    Identical comptime calls are memoized, so several callers asking for
    the same NFA's flags pay for one pass.

    Every array is reached through a raw pointer and the three stacks are
    buffers with their own tops: in the interpreter a pointer read or write
    is ~0.5 us at any size, where a List element access is 26-50 us. Each
    state is pushed once on the Tarjan stack and once on the DFS stack, so
    `n` slots hold either.
    """
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var oncycle = List[Bool](fill=False, length=n)
    var idx_l = List[Int](unsafe_uninit_length=n + 1)
    var low_l = List[Int](unsafe_uninit_length=n + 1)
    var on_l = List[Bool](unsafe_uninit_length=n + 1)
    var ss_l = List[Int](unsafe_uninit_length=n + 1)
    var fs_l = List[Int](unsafe_uninit_length=n + 1)
    var fc_l = List[Int](unsafe_uninit_length=n + 1)
    var oc = Raw(oncycle.unsafe_ptr())
    var idx = Raw(idx_l.unsafe_ptr())  # discovery order, -1 = unvisited
    var low = Raw(low_l.unsafe_ptr())
    var on = Raw(on_l.unsafe_ptr())  # on the Tarjan stack
    var sstack = Raw(ss_l.unsafe_ptr())
    var fs = Raw(fs_l.unsafe_ptr())  # DFS frame: state
    var fc = Raw(fc_l.unsafe_ptr())  # DFS frame: next child cursor
    for i in range(n):
        idx[unsafe_offset=i] = -1
        low[unsafe_offset=i] = 0
        on[unsafe_offset=i] = False
    var ns = 0  # Tarjan stack height
    var nf = 0  # DFS stack height
    var counter = 0
    for root in range(n):
        if idx[unsafe_offset=root] >= 0:
            continue
        idx[unsafe_offset=root] = counter
        low[unsafe_offset=root] = counter
        counter += 1
        sstack[unsafe_offset=ns] = root
        ns += 1
        on[unsafe_offset=root] = True
        fs[unsafe_offset=nf] = root
        fc[unsafe_offset=nf] = 0
        nf += 1
        while nf > 0:
            var v = fs[unsafe_offset=nf - 1]
            var c = fc[unsafe_offset=nf - 1]
            ref st = sp[unsafe_offset=v]
            var kind = st.kind
            # Next child of v, or -2 when exhausted.
            var child = -2
            if kind == NFAStateKind.split:
                if c == 0:
                    child = st.out1
                elif c == 1:
                    child = st.out2
            elif kind != NFAStateKind.match:
                if c == 0:
                    child = st.out1
            if child == -2:
                # Children done: pop v, fold lowlink into parent, close SCC.
                nf -= 1
                if nf > 0:
                    var p = fs[unsafe_offset=nf - 1]
                    if low[unsafe_offset=v] < low[unsafe_offset=p]:
                        low[unsafe_offset=p] = low[unsafe_offset=v]
                if low[unsafe_offset=v] == idx[unsafe_offset=v]:
                    # The SCC is the stack's top segment down to v.
                    var base = ns
                    while True:
                        base -= 1
                        var w = sstack[unsafe_offset=base]
                        on[unsafe_offset=w] = False
                        if w == v:
                            break
                    if ns - base > 1:
                        for k in range(base, ns):
                            oc[unsafe_offset=sstack[unsafe_offset=k]] = True
                    else:
                        # Singleton: on a cycle only via a self-edge.
                        if kind != NFAStateKind.match:
                            if st.out1 == v:
                                oc[unsafe_offset=v] = True
                            elif kind == NFAStateKind.split and st.out2 == v:
                                oc[unsafe_offset=v] = True
                    ns = base
                continue
            fc[unsafe_offset=nf - 1] = c + 1
            if child < 0 or child >= n:
                continue
            if idx[unsafe_offset=child] < 0:
                idx[unsafe_offset=child] = counter
                low[unsafe_offset=child] = counter
                counter += 1
                sstack[unsafe_offset=ns] = child
                ns += 1
                on[unsafe_offset=child] = True
                fs[unsafe_offset=nf] = child
                fc[unsafe_offset=nf] = 0
                nf += 1
            elif on[unsafe_offset=child]:
                if idx[unsafe_offset=child] < low[unsafe_offset=v]:
                    low[unsafe_offset=v] = idx[unsafe_offset=child]
    return oncycle^


def _nfa_has_backref(nfa: NFA) -> Bool:
    """Comptime: does the NFA carry a BACKREF state? `can_use_dfa` does
    not say (the set lanes widen backreferences at the AST level and
    confirm with the backtracker), and no table can model one. What such
    a pattern falls back to is `sbt_fallback`'s answer."""
    var sp = Raw(nfa.states.unsafe_ptr())
    for i in range(len(nfa.states)):
        match sp[unsafe_offset=i].kind:
            case .backref:
                return True
            case _:
                pass
    return False


def sbt_fallback(nfa: NFA) -> SbtFallback:
    """Comptime: the engine behind the specialized backtracker for this
    pattern."""
    if _nfa_has_backref(nfa):
        return .heap
    return .heap_memo if _nfa_has_atomic(nfa) else .pike


def walk_size(nfa: NFA, most: Int) -> Int:
    """How much code the specialized backtracker is for this NFA, roughly, in
    states, counted no further than `most`: it instantiates its walk once per
    state, but a class that the pattern repeats, `x{100}` or `x{1,2000}`, is
    a loop, and so is a long run of bytes or classes (`SBT_RUN_MIN`,
    `SBT_RUN_MIN_SETS`)."""
    var n = len(nfa.states)
    var st = Raw(nfa.states.unsafe_ptr())
    var size = 0
    # The run of consuming states that ends here, whether it has bytes only,
    # and what it has added to `size`.
    var run = 0
    var bytes = True
    var counted = 0
    for i in range(n):
        if size - counted >= most:
            break
        ref s = st[unsafe_offset=i]
        if not s.kind.is_consuming():
            run = 0
            counted = 0
        elif run > 0 and st[unsafe_offset=i - 1].out1 == i:
            run += 1
            bytes = bytes and s.kind == NFAStateKind.char
        else:
            run = 1
            counted = 0
            bytes = s.kind == NFAStateKind.char
        if run >= (16 if bytes else 32):
            size -= counted - min(counted, 1)
            counted = min(counted, 1)
            continue
        if i >= 2:
            # `CHAR CHAR`, or the `SPLIT CHAR` ladder.
            var j = i - 2
            if (
                s.kind.is_consuming()
                and st[unsafe_offset=i - 1].kind.is_consuming()
            ):
                j = i - 1
            ref t = st[unsafe_offset=j]
            if (
                s.kind.code() == t.kind.code()
                and s.char_value == t.char_value
                and s.charset_index == t.charset_index
                and s.out1 - i == t.out1 - j
                and (s.kind.is_consuming() or s.kind == NFAStateKind.split)
            ):
                continue
        size += 1
        if run > 0:
            counted += 1
    return min(size, most)


def _nfa_has_atomic(nfa: NFA) -> Bool:
    """Comptime: is some atomic group left in the NFA? (`_lower_atomics`
    drops those that cannot change a match.) No table can model one."""
    var sp = Raw(nfa.states.unsafe_ptr())
    for i in range(len(nfa.states)):
        match sp[unsafe_offset=i].kind:
            case .atomic:
                return True
            case _:
                pass
    return False


def _detect_start_anchor(mut nfa: NFA):
    """Walk epsilon transitions from nfa.start to find a leading anchor.

    Also records `start_after_leading_anchor` when the path is only no-op
    SPLIT (out2 == -1) states. Callers that have already verified the
    anchor condition can enter the engine at that state and skip the
    redundant in-engine check. A real alternation SPLIT (both arms valid)
    forfeits this optimization because skipping past a SPLIT would drop one
    of the arms, and so does a SAVE: entering past it leaves the group's
    start unset (`(?m)(^a)b` reported group 1 as (-1, 1), and
    `(?m)(^a)\\1` — whose BACKREF reads that slot — did not match at
    all). The anchor itself is still recorded for such a pattern.
    """
    var idx = nfa.start
    var ambiguous_split = False
    var passed_save = False
    var visited = 0  # simple depth limit
    while idx >= 0 and idx < len(nfa.states) and visited < 20:
        visited += 1
        var kind = nfa.states.unsafe_get(idx).kind
        match kind:
            case .anchor:
                # An anchor reached through a real alternation SPLIT does not
                # dominate every match path (`^a|b` matches mid-input via the
                # `b` arm), so it must not be recorded: search paths use
                # start_anchor to restrict candidate start positions.
                if ambiguous_split:
                    return
                nfa.start_anchor = nfa.states.unsafe_get(idx).anchor_type
                if not passed_save:
                    nfa.start_after_leading_anchor = nfa.states.unsafe_get(
                        idx
                    ).out1
                return
            case .save:
                passed_save = True
                idx = nfa.states.unsafe_get(idx).out1
            case .split:
                # Only no-op SPLITs (out2 == -1, e.g. from empty inline-flag groups
                # like `(?m)`) are safe to walk past — they have a single live arm.
                if nfa.states.unsafe_get(idx).out2 != -1:
                    ambiguous_split = True
                idx = nfa.states.unsafe_get(idx).out1
            case _:
                return  # consuming state or other — no anchor


def _byte_range_charset(mut nfa: NFA, lo: Int, hi: Int) -> Int:
    """Charset index for a single byte range."""
    var cs = CharSet()
    cs.add_range(UInt32(lo), UInt32(hi))
    cs.build_bitmap()
    var idx = len(nfa.charsets)
    nfa.charsets.append(cs^)
    return idx


@no_inline
def _utf8_class_fragment(mut nfa: NFA, ranges: List[Int]) raises -> NFAFragment:
    """Compile CODEPOINT ranges into an alternation of byte-sequence
    chains (utf8.mojo).

    This is what makes UTF-8 mode work without touching a single engine:
    the automaton stays byte-level, but `[α-ω]` becomes `CE B1-BF` |
    `CF 80-89` rather than a byte class that would match a lone
    continuation byte.
    """
    # Sequences come back packed two Ints apiece (utf8.mojo): indexing a
    # List[List[Int]] element copies the inner list in the comptime
    # interpreter, and the trie builder reads a sequence's byte range at
    # a position once per worklist task, so that read wants to be one
    # element access. The whole range set goes over in ONE call so the
    # bytes are written straight into their final buffer.
    var tbl = utf8_seq_table(normalize_ranges(ranges))
    if tbl.count == 0:
        # Matches nothing: a charset with no members is the honest
        # encoding, and the engines all treat it as a dead transition.
        var dead = _byte_range_charset(nfa, 1, 0)
        var st = nfa.add_state(NFAState.charset_state(dead))
        var frag = NFAFragment(st)
        frag.add_out(st, 1)
        return frag^

    return _utf8_trie_fragment(nfa, tbl.words, tbl.count)


@no_inline
def _utf8_trie_fragment(
    mut nfa: NFA,
    seq_words: List[Int],
    count: Int,
) raises -> NFAFragment:
    """The MINIMAL byte automaton over the `count` byte-range sequences
    packed in `seq_words` (ascending, from `utf8_seq_table` over sorted
    disjoint codepoint ranges), as an NFA fragment.

    Three linear passes, all over flat Int lists (a comptime List access
    is ~60 us, a shift ~1 us):

    1. Prefix trie. Sorted input makes sharing a prefix the same as
       matching the previous sequence's ranges: at each depth two
       sequences' ranges are either equal (shared node) or disjoint and
       ascending, so a sequence only needs comparing with its
       predecessor. Anything else is a caller bug and raises.
    2. Suffix merge. Trie nodes are created parents-first, so walking them
       in reverse visits children first; a node's signature is its
       (range, canonical child) list, and equal signatures are one state
       (hash-consed). That is the minimal DFA of this acyclic language.
       UTF-8 repeats itself in its tails (every final `80-BF` is the same
       node), so `\\p{Ll}` goes from 1465 states to 246.
    3. Emission. Each canonical node becomes one CHARSET state per
       distinct TARGET — its ranges into that child merged into one
       multi-range set — behind a SPLIT chain. The ranges of a node are
       disjoint, so the alternatives' order is immaterial.

    Charset states whose target is the accept node dangle: they are the
    fragment's outs.
    """
    # Every pass below reads and writes its flat lists through raw
    # pointers (re-taken where a list grows): in the comptime interpreter a
    # pointer access is ~0.5 us where `list[i]` is ~50, an append ~16 and a
    # `fill=` ~5 per element, and a property class brings thousands of
    # edges through each pass.
    # --- 1. prefix trie: edges (parent, packed range lo|hi<<8, child) ---
    # child -1 is the accept node.
    var e_parent = List[Int]()
    var e_key = List[Int]()
    var e_child = List[Int]()
    var nnodes = 1  # node 0 is the root
    var path = List[Int](fill=0, length=5)
    var prev_keys = List[Int](fill=-1, length=4)
    var path_p = Raw(path.unsafe_ptr())
    var prev_p = Raw(prev_keys.unsafe_ptr())
    var words_p = Raw(seq_words.unsafe_ptr())
    var prev_n = 0
    for i in range(count):
        var w0 = words_p[unsafe_offset=UTF8_SEQ_WORDS * i]
        var w1 = words_p[unsafe_offset=UTF8_SEQ_WORDS * i + 1]
        var n = (w0 >> UTF8_SEQ_LEN_SHIFT) & 7
        var d = 0
        while d < n and d < prev_n:
            var wd = w0 if d < 2 else w1
            var kd = (wd >> (16 * (d & 1))) & 0xFFFF
            if kd != prev_p[unsafe_offset=d]:
                if (kd & 0xFF) <= (prev_p[unsafe_offset=d] >> 8):
                    raise Error(
                        "utf8 trie: ranges not sorted and disjoint at position "
                        + String(d)
                    )
                break
            d += 1
        if d == n or (d == prev_n and prev_n > 0):
            # A repeat, or one sequence a prefix of another: UTF-8's
            # length is fixed by the lead byte, so neither can occur.
            raise Error("utf8 trie: duplicate or nested sequence")
        for j in range(d, n):
            var wj = w0 if j < 2 else w1
            var kj = (wj >> (16 * (j & 1))) & 0xFFFF
            var child = -1
            if j < n - 1:
                child = nnodes
                nnodes += 1
                path_p[unsafe_offset=j + 1] = child
            e_parent.append(path_p[unsafe_offset=j])
            e_key.append(kj)
            e_child.append(child)
            prev_p[unsafe_offset=j] = kj
        prev_n = n

    # Edges grouped by parent (counting sort; a parent's edges keep their
    # ascending range order).
    var ne = len(e_key)
    var ep_p = Raw(e_parent.unsafe_ptr())
    var ek_p = Raw(e_key.unsafe_ptr())
    var ec_p = Raw(e_child.unsafe_ptr())
    var first = List[Int](fill=0, length=nnodes + 1)
    var first_p = Raw(first.unsafe_ptr())
    for e in range(ne):
        var v1 = ep_p[unsafe_offset=e] + 1
        first_p[unsafe_offset=v1] = first_p[unsafe_offset=v1] + 1
    for v in range(nnodes):
        first_p[unsafe_offset=v + 1] = (
            first_p[unsafe_offset=v + 1] + first_p[unsafe_offset=v]
        )
    var cursor = first.copy()
    var cursor_p = Raw(cursor.unsafe_ptr())
    var order = List[Int](unsafe_uninit_length=ne + 1)
    var order_p = Raw(order.unsafe_ptr())
    for e in range(ne):
        var v = ep_p[unsafe_offset=e]
        order_p[unsafe_offset=cursor_p[unsafe_offset=v]] = e
        cursor_p[unsafe_offset=v] = cursor_p[unsafe_offset=v] + 1

    # --- 2. suffix merge: canonical id per node, children first ---------
    # Canonical 0 is the accept node; real nodes are 1..ncanon. A
    # canonical node's signature is `sig[sig_off[c] : sig_off[c + 1]]`,
    # entries `key | target << 16`.
    var canon = List[Int](fill=0, length=nnodes)
    var canon_p = Raw(canon.unsafe_ptr())
    var sig = List[Int]()
    var sig_off = List[Int](fill=0, length=2)  # [accept, node 1 start]
    var nsig_off = 2
    var tsize = 256
    while tsize < 4 * nnodes:
        tsize *= 2
    # The hash table (canonical id, 0 = empty), zeroed by vector stores.
    var table = List[Int](unsafe_uninit_length=tsize)
    var table_p = table.unsafe_ptr()
    var zeros = SIMD[DType.int64, 256](0)
    for t0 in range(0, tsize, 256):
        table_p.unsafe_bitcast[Int64]().unsafe_offset(t0).unsafe_store(zeros)
    # One node's signature under construction: at most its edge count.
    var buf = List[Int](unsafe_uninit_length=ne + 1)
    var buf_p = Raw(buf.unsafe_ptr())
    for v in range(nnodes - 1, -1, -1):
        var nbuf = 0
        var h = 0x2545F4914F6CDD1D
        for k in range(first_p[unsafe_offset=v], first_p[unsafe_offset=v + 1]):
            var e = order_p[unsafe_offset=k]
            var ch = ec_p[unsafe_offset=e]
            var t = 0 if ch < 0 else canon_p[unsafe_offset=ch]
            var entry = ek_p[unsafe_offset=e] | (t << 16)
            buf_p[unsafe_offset=nbuf] = entry
            nbuf += 1
            h = (h ^ entry) * 0x100000001B3
        var slot = (h ^ (h >> 29)) & (tsize - 1)
        var found = 0
        var sig_p = Raw(sig.unsafe_ptr())
        var soff_p = Raw(sig_off.unsafe_ptr())
        while table_p[unsafe_offset=slot] != 0:
            var c = table_p[unsafe_offset=slot]
            var lo = soff_p[unsafe_offset=c]
            var m = soff_p[unsafe_offset=c + 1] - lo
            if m == nbuf:
                var same = True
                for q in range(m):
                    if sig_p[unsafe_offset=lo + q] != buf_p[unsafe_offset=q]:
                        same = False
                        break
                if same:
                    found = c
                    break
            slot = (slot + 1) & (tsize - 1)
        if found == 0:
            found = nsig_off - 1
            for q in range(nbuf):
                sig.append(buf_p[unsafe_offset=q])
            sig_off.append(len(sig))
            nsig_off += 1
            table_p[unsafe_offset=slot] = found
        canon_p[unsafe_offset=v] = found
    var ncanon = nsig_off - 2

    # --- 3. emission, targets before sources (canonical id order) -------
    # Single-range charsets are pooled by (lo << 8) | hi; pool entries are
    # never mutated after creation (case folding copies first). The memo
    # is filled with -1 by vector stores: `fill=` over its 65536 entries
    # cost the comptime interpreter a third of a second per class.
    var cs_memo = List[Int](unsafe_uninit_length=65536)
    var memo_p = cs_memo.unsafe_ptr()
    var minus1 = SIMD[DType.int64, 256](-1)
    for t0 in range(0, 65536, 256):
        memo_p.unsafe_bitcast[Int64]().unsafe_offset(t0).unsafe_store(minus1)
    var entry = List[Int](fill=-1, length=ncanon + 1)
    var entry_p = Raw(entry.unsafe_ptr())
    var sig_p = Raw(sig.unsafe_ptr())
    var soff_p = Raw(sig_off.unsafe_ptr())
    var out_states = List[Int]()
    var targets = List[Int]()
    var heads = List[Int]()
    for c in range(1, ncanon + 1):
        var lo_e = soff_p[unsafe_offset=c]
        var hi_e = soff_p[unsafe_offset=c + 1]
        targets.clear()
        for q in range(lo_e, hi_e):
            var t = sig_p[unsafe_offset=q] >> 16
            var seen = False
            for x in targets:
                if x == t:
                    seen = True
                    break
            if not seen:
                targets.append(t)
        heads.clear()
        for t in targets:
            var cs = CharSet()
            var bm = SIMD[DType.uint8, BITMAP_WIDTH](0)
            var nr = 0
            var one_key = 0
            for q in range(lo_e, hi_e):
                var sq = sig_p[unsafe_offset=q]
                if (sq >> 16) != t:
                    continue
                var key = sq & 0xFFFF
                var lo = key & 0xFF
                var hi = key >> 8
                cs.ranges.append(CharRange(UInt32(lo), UInt32(hi)))
                one_key = (lo << 8) | hi
                nr += 1
                var start_byte = lo >> 3
                var end_byte = hi >> 3
                var start_mask = UInt8(0xFF) << UInt8(lo & 7)
                var end_mask = UInt8(0xFF) >> UInt8(7 - (hi & 7))
                if start_byte == end_byte:
                    bm[start_byte] = bm[start_byte] | (start_mask & end_mask)
                else:
                    bm[start_byte] = bm[start_byte] | start_mask
                    for bb in range(start_byte + 1, end_byte):
                        bm[bb] = 0xFF
                    bm[end_byte] = bm[end_byte] | end_mask
            var cidx = memo_p[unsafe_offset=one_key] if nr == 1 else -1
            if cidx < 0:
                cs.bitmap = bm
                cs.bitmap_valid = True
                cidx = len(nfa.charsets)
                nfa.charsets.append(cs^)
                if nr == 1:
                    memo_p[unsafe_offset=one_key] = cidx
            var st = NFAState.charset_state(cidx)
            if t != 0:
                st.out1 = entry_p[unsafe_offset=t]
            var sidx = len(nfa.states)
            nfa.states.append(st)
            if t == 0:
                out_states.append(sidx)
            heads.append(sidx)
        var start = heads[len(heads) - 1]
        for i2 in range(len(heads) - 2, -1, -1):
            var sp = len(nfa.states)
            nfa.states.append(NFAState.split_state(heads[i2], start))
            start = sp
        entry_p[unsafe_offset=c] = start

    var frag = NFAFragment(entry[canon[0]])
    for j in range(len(out_states)):
        frag.outs.append(out_states[j])
        frag.out_slots.append(1)
    return frag^


def _class_codepoints(ucs: CharSet, flags: RegexFlags) -> List[Int]:
    """The code points a bracket or shorthand class matches in UTF-8 mode
    under `flags`, as flat (lo, hi) pairs."""
    # Fold the positive ranges, then negate: Python's `(?i)[^...]`
    # rejects every orbit member of every listed character.
    var cp_ranges = List[Int]()
    if flags.ignorecase() and len(ucs.plain) > 0:
        # What a shorthand escape contributed is not folded:
        # `\\w` is the ASCII word SET, as it is for `\\b`, so
        # `(?iu)\\w` does not gain ſ and the Kelvin sign through
        # `s` and `k` — and `[\\W]`, which holds those two, does
        # not gain `s` and `k` through them (it matched "skis").
        # Python folds the characters and ranges a class lists,
        # never a category.
        var plain_ranges = List[Int]()
        var span = 0
        for i in range(len(ucs.ranges)):
            while span < len(ucs.plain) and i >= ucs.plain[span + 1]:
                span += 2
            var r = ucs.ranges[i]
            if span < len(ucs.plain) and i >= ucs.plain[span]:
                plain_ranges.append(Int(r.lo))
                plain_ranges.append(Int(r.hi))
            else:
                cp_ranges.append(Int(r.lo))
                cp_ranges.append(Int(r.hi))
        cp_ranges = case_fold_ranges(cp_ranges)
        cp_ranges.extend(plain_ranges^)
        cp_ranges = normalize_ranges(cp_ranges)
    else:
        for r in ucs.ranges:
            cp_ranges.append(Int(r.lo))
            cp_ranges.append(Int(r.hi))
        if flags.ignorecase():
            cp_ranges = case_fold_ranges(cp_ranges)
    if ucs.negated:
        cp_ranges = negate_ranges(cp_ranges)
    return cp_ranges^


def _ucp_boundary_fragment(mut nfa: NFA, anchor: AnchorKind) -> NFAFragment:
    """A word anchor (one of the `_u` kinds) under UCP: an anchor state that
    names its word set in the charset pool (one for all of them), which the
    runtime engines read."""
    var words = -1
    for i in range(len(nfa.states)):
        if (
            nfa.states[i].kind == NFAStateKind.anchor
            and nfa.states[i].charset_index >= 0
        ):
            words = nfa.states[i].charset_index
            break
    if words < 0:
        var cs = CharSet()
        var ranges = ucp_word_ranges()
        for i in range(0, len(ranges), 2):
            cs.ranges.append(
                CharRange(UInt32(ranges[i]), UInt32(ranges[i + 1]))
            )
        words = len(nfa.charsets)
        nfa.charsets.append(cs^)
    var state = NFAState.anchor_state(anchor)
    state.charset_index = words
    var idx = nfa.add_state(state)
    nfa.can_use_dfa = False
    var frag = NFAFragment(idx)
    frag.add_out(idx, 1)
    return frag^


def _reverse(mut l: List[Int]):
    var p = Raw(l.unsafe_ptr())
    var n = len(l)
    for i in range(n // 2):
        var t = p[unsafe_offset=i]
        p[unsafe_offset=i] = p[unsafe_offset=n - 1 - i]
        p[unsafe_offset=n - 1 - i] = t


def _folded(nfa: NFA, key: Int) -> Int:
    """The set that `NFA.folds` has for `key`, or -1."""
    var p = Raw(nfa.folds.unsafe_ptr())
    for i in range(0, len(nfa.folds), 5):
        if p[unsafe_offset=i] == key and p[unsafe_offset=i + 1] < 0:
            return p[unsafe_offset=i + 2]
    return -1


def _remember(
    mut nfa: NFA, key: Int, flags: Int, first: Int, end: Int, start: Int
):
    nfa.folds.append(key)
    nfa.folds.append(flags)
    nfa.folds.append(first)
    nfa.folds.append(end)
    nfa.folds.append(start)


def _class_again(mut nfa: NFA, key: Int, flags: RegexFlags) -> NFAFragment:
    """A copy of the fragment that `_unicode_class` built for the same `key`
    before, or one that starts at -1. Its states are a block that nothing
    outside leads into but at the start; the edges that leave it are its
    outs, patched by now or not."""
    var p = Raw(nfa.folds.unsafe_ptr())
    var at = 0
    var end = len(nfa.folds)
    while at < end and (
        p[unsafe_offset=at] != key or p[unsafe_offset=at + 1] != flags.value
    ):
        at += 5
    if at == end:
        return NFAFragment(-1)
    var first = p[unsafe_offset=at + 2]
    var count = p[unsafe_offset=at + 3] - first
    var frag = NFAFragment(p[unsafe_offset=at + 4])
    var base = _new_states(nfa, count)
    var by = base - first
    frag.start += by
    var states = nfa.states.unsafe_ptr()
    for i in range(count):
        var st = states[unsafe_offset=first + i]
        if st.out1 >= first and st.out1 < first + count:
            st.out1 += by
        else:
            st.out1 = -1
            frag.outs.append(base + i)
            frag.out_slots.append(1)
        if st.out2 >= 0:
            st.out2 += by
        _put_state(states, base + i, st)
    return frag^


def _unicode_class(
    mut nfa: NFA, key: Int, flags: RegexFlags, ranges: List[Int]
) raises -> NFAFragment:
    """`_utf8_class_fragment`, remembered for `_class_again` under `key`."""
    var first = len(nfa.states)
    var frag = _utf8_class_fragment(nfa, ranges)
    _remember(nfa, key, flags.value, first, len(nfa.states), frag.start)
    return frag^


def _literal_run(
    mut nfa: NFA, ast: AST, children: List[Int], first: Int, flags: RegexFlags
) -> Int:
    """Append one CHAR state per leading literal of `children[first:]`
    that lowers to its own byte, each leading to the next; return how many
    (0: `children[first]` is something else). The states are those of
    `_build_fragment` + `NFA.patch` literal by literal, without a fragment
    per byte, which cost the comptime interpreter ~1 ms each."""
    var folds = flags.ignorecase()
    var limit = UInt32(0x7F if flags.unicode() else 0xFF)
    var nodes = Raw(ast.nodes.unsafe_ptr())
    var kids = Raw(children.unsafe_ptr()).unsafe_offset(first)
    var most = len(children) - first
    var count = 0
    while count < most:
        ref node = nodes[unsafe_offset=kids[unsafe_offset=count]]
        if node.kind != ASTNodeKind.literal or node.char_value > limit:
            break
        # Under (?i) a letter is a class of its cases, and under (?iu) `k`
        # and `s` are not even ASCII ones.
        if folds and (
            flags.unicode()
            or ascii_to_lower(node.char_value) != _to_upper(node.char_value)
        ):
            break
        count += 1
    if count == 0:
        return 0
    var base = _new_states(nfa, count)
    var states = nfa.states.unsafe_ptr().unsafe_offset(base)
    var st = NFAState.char_state(0)
    for i in range(count):
        st.char_value = nodes[unsafe_offset=kids[unsafe_offset=i]].char_value
        st.out1 = base + i + 1 if i + 1 < count else -1
        _put_state(states, i, st)
    return count


def _build_fragment(
    mut nfa: NFA, ast: AST, node_idx: Int, flags: RegexFlags
) raises -> NFAFragment:
    """Recursively build an NFA fragment for an AST node."""
    ref node = ast.nodes.unsafe_get(node_idx)

    match node.kind:
        case .literal:
            var ch = node.char_value
            if flags.unicode() and (ch > 0x7F or flags.ignorecase()):
                var again = _class_again(nfa, -1 - Int(ch), flags)
                if again.start >= 0:
                    return again^
            if flags.unicode() and flags.ignorecase():
                # Simple case folding: the literal matches its whole
                # case orbit (`Ш`/`ш`, and `k` also the Kelvin sign). An orbit
                # that is all ASCII takes the byte-level fold below.
                var orbit = case_orbit(Int(ch))
                if orbit[len(orbit) - 1] > 0x7F and len(orbit) > 1:
                    var cp = List[Int]()
                    for m in orbit:
                        cp.append(m)
                        cp.append(m)
                    return _unicode_class(nfa, -1 - Int(ch), flags, cp)
            if ch > 255 or (flags.unicode() and ch > 0x7F):
                # A codepoint literal has exactly one byte-level meaning: its
                # UTF-8 encoding. That includes U+0080..U+00FF under (?u) —
                # lowering those to a raw single byte never matches the
                # encoded character and falsely matches stray continuation
                # bytes. Byte-mode patterns keep the raw-byte reading for
                # 0x80..0xFF; the parser refuses cp > 255 without (?u).
                var one = List[Int]()
                one.append(Int(ch))
                one.append(Int(ch))
                return _unicode_class(nfa, -1 - Int(ch), flags, one)
            if flags.ignorecase():
                var lo = ascii_to_lower(ch)
                var up = _to_upper(ch)
                if lo != up:
                    var cs_idx = _folded(nfa, -1 - Int(lo))
                    if cs_idx < 0:
                        var cs = CharSet()
                        cs.add_range(lo, lo)
                        cs.add_range(up, up)
                        cs.build_bitmap()
                        cs_idx = pool_charset(nfa.charsets, cs^)
                        _remember(nfa, -1 - Int(lo), -1, cs_idx, 0, 0)
                    var state_idx = nfa.add_state(
                        NFAState.charset_state(cs_idx)
                    )
                    var frag = NFAFragment(state_idx)
                    frag.add_out(state_idx, 1)
                    return frag^
            var state_idx = nfa.add_state(NFAState.char_state(ch))
            var frag = NFAFragment(state_idx)
            frag.add_out(state_idx, 1)
            return frag^

        case .dot:
            if flags.unicode():
                # One CODEPOINT, not one byte.
                var cp = List[Int]()
                if flags.dotall():
                    cp.append(0)
                    cp.append(0x10FFFF)
                else:
                    cp.append(0)
                    cp.append(0x09)
                    cp.append(0x0B)
                    if flags.crlf():
                        cp.append(0x0C)
                        cp.append(0x0E)
                    cp.append(0x10FFFF)
                return _utf8_class_fragment(nfa, cp)
            if flags.dotall() or flags.crlf():
                var cs = CharSet()
                if flags.dotall():
                    cs.add_range(0, 0x10FFFF)
                else:
                    cs.add_range(UInt32(CHAR_NEWLINE), UInt32(CHAR_NEWLINE))
                    cs.add_range(UInt32(CHAR_CR), UInt32(CHAR_CR))
                    cs.negate()
                cs.build_bitmap()
                var cs_idx = pool_charset(nfa.charsets, cs^)
                var state_idx = nfa.add_state(NFAState.charset_state(cs_idx))
                var frag = NFAFragment(state_idx)
                frag.add_out(state_idx, 1)
                return frag^
            var state_idx = nfa.add_state(NFAState.any_state())
            var frag = NFAFragment(state_idx)
            frag.add_out(state_idx, 1)
            return frag^

        case .char_class if flags.unicode():
            var again = _class_again(nfa, node.charset_index, flags)
            if again.start >= 0:
                return again^
            return _unicode_class(
                nfa,
                node.charset_index,
                flags,
                _class_codepoints(nfa.charsets[node.charset_index], flags),
            )

        case .char_class:
            # Case-fold at the use site with the effective (possibly scoped)
            # flags. Folding a copy keeps the pooled original intact; negation
            # stays a flag on the set, so folding the positive ranges first
            # matches Python ((?i)[^a-z] rejects 'A').
            var cs_idx = node.charset_index
            if flags.ignorecase():
                cs_idx = _folded(nfa, node.charset_index)
                if cs_idx < 0:
                    var folded = nfa.charsets[node.charset_index].copy()
                    _add_case_folding(folded)
                    folded.build_bitmap()
                    cs_idx = pool_charset(nfa.charsets, folded^)
                    _remember(nfa, node.charset_index, -1, cs_idx, 0, 0)
            var state_idx = nfa.add_state(NFAState.charset_state(cs_idx))
            var frag = NFAFragment(state_idx)
            frag.add_out(state_idx, 1)
            return frag^

        case .concat:
            if len(node.children) == 0:
                # Empty concat — epsilon transition
                var state_idx = nfa.add_state(NFAState(NFAStateKind.split))
                nfa.states.unsafe_get(state_idx).out1 = -1
                var frag = NFAFragment(state_idx)
                frag.add_out(state_idx, 1)
                return frag^

            var n = len(node.children)
            var i = 0
            var start = -1
            # The dangling outs of what has been built so far.
            var tail = NFAFragment(-1)
            while i < n:
                var run = _literal_run(nfa, ast, node.children, i, flags)
                var next_frag = NFAFragment(len(nfa.states) - run)
                if run > 0:
                    next_frag.add_out(len(nfa.states) - 1, 1)
                    i += run
                else:
                    next_frag = _build_fragment(
                        nfa, ast, node.children.unsafe_get(i), flags
                    )
                    i += 1
                if start < 0:
                    start = next_frag.start
                else:
                    nfa.patch(tail, next_frag.start)
                tail = next_frag^
            tail.start = start
            return tail^

        case .alternation:
            # Built from the last arm back, a SPLIT in front of each. The
            # outs of all arms are the outs of the whole: they are gathered
            # once, last arm first and each back to front, and turned round
            # at the end. Handing them on from SPLIT to SPLIT copied them
            # once per arm, 3 million of them for a dictionary.
            var n = len(node.children)
            var start = -1
            var outs = List[Int]()
            var slots = List[Int]()
            for i in range(n - 1, -1, -1):
                # The two arms of `a|b` stand in the pool in their order.
                var k = 1 - i if n == 2 else i
                var arm = _build_fragment(
                    nfa, ast, node.children.unsafe_get(k), flags
                )
                if n == 2 and i == 0:
                    start = nfa.add_state(
                        NFAState.split_state(start, arm.start)
                    )
                elif i < n - 1:
                    start = nfa.add_state(
                        NFAState.split_state(arm.start, start)
                    )
                else:
                    start = arm.start
                var m = len(arm.outs)
                var ao = Raw(arm.outs.unsafe_ptr())
                var asl = Raw(arm.out_slots.unsafe_ptr())
                for j in range(m):
                    var at = j if n == 2 else m - 1 - j
                    outs.append(ao[unsafe_offset=at])
                    slots.append(asl[unsafe_offset=at])
            var frag = NFAFragment(start)
            if n != 2:
                _reverse(outs)
                _reverse(slots)
            frag.outs = outs^
            frag.out_slots = slots^
            return frag^

        case .group:
            var child_idx = node.children.unsafe_get(0)
            var gi = node.group_index
            var body = _build_fragment(nfa, ast, child_idx, flags)

            if gi == -1:
                # Non-capturing group — just return the body
                return body^

            # Capturing group: wrap body with SAVE states
            # SAVE(2*gi - 2) before, SAVE(2*gi - 1) after
            var open_slot = 2 * gi - 2
            var close_slot = 2 * gi - 1

            var save_open_idx = nfa.add_state(NFAState.save_state(open_slot))
            var save_close_idx = nfa.add_state(NFAState.save_state(close_slot))
            for k in range(len(ast.open_refs)):
                if ast.open_refs.unsafe_get(k) == gi:
                    # Read from inside: see `NFA.hidden_slots`.
                    var hidden = 2 * nfa.group_count + k
                    nfa.states.unsafe_get(save_open_idx).save_slot = hidden
                    nfa.states.unsafe_get(save_close_idx).backref_group = hidden

            # Chain: save_open -> body -> save_close
            nfa.states.unsafe_get(save_open_idx).out1 = body.start
            nfa.patch(body, save_close_idx)

            var frag = NFAFragment(save_open_idx)
            frag.add_out(save_close_idx, 1)
            return frag^

        case .anchor:
            # The one place an `AstAnchor` becomes an `AnchorKind`: bake
            # MULTILINE into the kind so engines need no runtime flag check.
            # \A and \z pin to the STRING, so they lower to the non-multiline
            # kinds and never promote — that is the whole point of having them
            # as separate syntax from ^ and $.
            # Line anchors and word boundaries are both DFA-representable for
            # a single pattern (the DFA lanes carry the look-behind byte class
            # per state); the flag lets engine selection and the set lanes
            # tell the two apart.
            var anchor_type: AnchorKind
            match node.anchor_type:
                case .bol:
                    if flags.multiline() and flags.crlf():
                        anchor_type = AnchorKind.bol_crlf
                        nfa.can_use_dfa = False
                    elif flags.multiline():
                        anchor_type = AnchorKind.bol_multiline
                    else:
                        anchor_type = AnchorKind.bol
                case .eol:
                    if flags.multiline() and flags.crlf():
                        anchor_type = AnchorKind.eol_crlf
                        nfa.can_use_dfa = False
                    elif flags.multiline():
                        anchor_type = AnchorKind.eol_multiline
                    else:
                        anchor_type = AnchorKind.eol
                case .bos:
                    anchor_type = AnchorKind.bol
                case .eos:
                    anchor_type = AnchorKind.eol
                case .word_boundary:
                    anchor_type = AnchorKind.word_boundary
                case .not_word_boundary:
                    anchor_type = AnchorKind.not_word_boundary
                case .word_start:
                    anchor_type = AnchorKind.word_start
                case .word_end:
                    anchor_type = AnchorKind.word_end
                case .word_start_half:
                    anchor_type = AnchorKind.word_start_half
                case .word_end_half:
                    anchor_type = AnchorKind.word_end_half
            if anchor_type.is_word_kind():
                if flags.ucp() and flags.unicode():
                    return _ucp_boundary_fragment(nfa, anchor_type.under_ucp())
                nfa.has_word_boundary = True
            var state_idx = nfa.add_state(NFAState.anchor_state(anchor_type))
            var frag = NFAFragment(state_idx)
            frag.add_out(state_idx, 1)
            return frag^

        case .quantifier:
            var child_idx = node.children.unsafe_get(0)
            var min_rep = node.quantifier_min
            var max_rep = node.quantifier_max
            var greedy = node.greedy

            if not greedy:
                nfa.has_lazy = True

            if max_rep == -1 and min_rep <= 1:
                return _build_loop(
                    nfa,
                    ast,
                    child_idx,
                    greedy,
                    flags,
                    at_least_one=min_rep == 1,
                )
            elif min_rep == 0 and max_rep == 1:
                return _build_question(nfa, ast, child_idx, greedy, flags)
            else:
                return _build_repetition(
                    nfa, ast, child_idx, min_rep, max_rep, greedy, flags
                )

        case .lookahead:
            nfa.can_use_dfa = False
            var child_idx = node.children.unsafe_get(0)
            var sub_frag = _build_fragment(nfa, ast, child_idx, flags)
            # Add a match state at end of the sub-pattern
            var sub_match = nfa.add_state(NFAState.match_state())
            nfa.patch(sub_frag, sub_match)
            # Create lookahead state
            var la_idx = nfa.add_state(
                NFAState.lookahead_state(sub_frag.start, node.negated)
            )
            var frag = NFAFragment(la_idx)
            frag.add_out(la_idx, 1)
            return frag^

        case .lookbehind:
            nfa.can_use_dfa = False
            var child_idx = node.children.unsafe_get(0)
            var width = _ast_width(nfa.charsets, ast, child_idx, flags)
            if width.lo != width.hi and (
                width.hi < 0 or width.hi > LOOKBEHIND_MAX_BYTES
            ):
                # Every length between the two is tried at every position
                # the assertion is asked at.
                raise Error(
                    "Lookbehind requires a bounded-length pattern (at most "
                    + String(LOOKBEHIND_MAX_BYTES)
                    + " bytes)"
                )
            var sub_frag = _build_fragment(nfa, ast, child_idx, flags)
            var sub_match = nfa.add_state(NFAState.match_state())
            nfa.patch(sub_frag, sub_match)
            var lb_idx = nfa.add_state(
                NFAState.lookbehind_state(
                    sub_frag.start, node.negated, width.lo, width.hi
                )
            )
            var frag = NFAFragment(lb_idx)
            frag.add_out(lb_idx, 1)
            return frag^

        case .backreference:
            var br_state = NFAState.backref_state(node.group_index)
            br_state.icase = flags.ignorecase()
            br_state.icase_unicode = flags.ignorecase() and flags.unicode()
            var br_idx = nfa.add_state(br_state)
            var frag = NFAFragment(br_idx)
            frag.add_out(br_idx, 1)
            return frag^

        case .atomic:
            # A body that always matches the same number of bytes has one
            # end, so "keep the first way through" decides nothing but the
            # captures, and those matter only where something reads them.
            var plain = len(ast.cond_groups) == 0
            for i in range(len(ast.nodes)):
                if ast.nodes.unsafe_get(i).kind == ASTNodeKind.backreference:
                    plain = False
            if plain:
                var w = _ast_width(
                    nfa.charsets, ast, node.children.unsafe_get(0), flags
                )
                plain = w.lo == w.hi
            var body = _build_fragment(
                nfa, ast, node.children.unsafe_get(0), flags
            )
            if plain:
                return body^
            var cut = nfa.add_state(NFAState(NFAStateKind.cut))
            nfa.patch(body, cut)
            var st = NFAState(NFAStateKind.atomic)
            st.out1 = body.start
            st.sub_start = cut
            var frag = NFAFragment(nfa.add_state(st))
            frag.add_out(cut, 1)
            return frag^

        case .conditional:
            if node.group_index < 1 or node.group_index > nfa.group_count:
                # A hand-built AST, or a union NFA (which has no groups):
                # the set builder compiles such a pattern standalone.
                raise Error("conditional on a group this NFA does not have")
            var yes = _build_fragment(
                nfa, ast, node.children.unsafe_get(0), flags
            )
            var no = _build_fragment(
                nfa, ast, node.children.unsafe_get(1), flags
            )
            var st = NFAState.split_state(yes.start, no.start)
            st.backref_group = node.group_index
            var frag = NFAFragment(nfa.add_state(st))
            for i in range(len(yes.outs)):
                frag.add_out(yes.outs[i], yes.out_slots[i])
            for i in range(len(no.outs)):
                frag.add_out(no.outs[i], no.out_slots[i])
            return frag^

        case .scoped_flags:
            var add_val = node.flags_val
            var remove_val = node.charset_index  # repurposed field
            var scoped_flags = RegexFlags((flags.value | add_val) & ~remove_val)
            var first = len(nfa.states)
            var frag = _build_fragment(
                nfa, ast, node.children.unsafe_get(0), scoped_flags
            )
            if flags.unicode() and not scoped_flags.unicode():
                nfa.byte_part = nfa.byte_part or _takes_high_byte(nfa, first)
            return frag^


def _takes_high_byte(nfa: NFA, first: Int) -> Bool:
    """Can some state from `first` on consume a byte from 0x80 up?"""
    var sp = Raw(nfa.states.unsafe_ptr())
    var cp = Raw(nfa.charsets.unsafe_ptr())
    for i in range(first, len(nfa.states)):
        ref st = sp[unsafe_offset=i]
        match st.kind:
            case .any:
                return True
            case .char:
                if st.char_value >= 0x80:
                    return True
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                for b in range(0x80, 0x100):
                    if cs.contains(UInt32(b)):
                        return True
            case _:
                pass
    return False


def _merge_loops(mut nfa: NFA):
    """Two loops over one byte in a row, where one takes all the other can,
    are one loop: `.*.*=`, `\\s*\\s+`, `.*(?:.*=.*)`. A backtracker otherwise
    tries every way to divide a run between them, and a determinizer keeps
    both alive.

    The match stays the same because the pair's exits, each at the first time
    it is tried, come in the order of the one loop that stays. That is the
    second loop if it takes every byte of the first (however far the first
    went, the second ends where it would alone), unless it is lazy behind a
    greedy one; and the first if it takes every byte of the second (which
    then has nothing left at its end), unless it is lazy before a greedy one.
    A group between them is a SAVE, and keeps them apart."""
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())

    @always_inline
    def loop(s: Int) {sp, n} -> Tuple[Int, Int, Bool]:
        """(body, exit, greedy) of the loop at `s`; body -1 for none."""
        if s < 0 or s >= n:
            return (-1, -1, False)
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                pass
            case _:
                return (-1, -1, False)
        var a = st.out1
        var b = st.out2
        if a < 0 or b < 0 or st.negated or st.backref_group >= 0:
            return (-1, -1, False)
        if (
            sp[unsafe_offset=a].out1 == s
            and sp[unsafe_offset=a].kind.is_consuming()
        ):
            return (a, b, True)
        if (
            sp[unsafe_offset=b].out1 == s
            and sp[unsafe_offset=b].kind.is_consuming()
        ):
            return (b, a, False)
        return (-1, -1, False)

    var moved = False
    # Where a state's edges go instead.
    var to_l = List[Int]()
    for s in range(n):
        while True:
            var one = loop(s)
            if one[0] < 0 or one[1] == s:
                break
            var nxt = one[1]
            var two = loop(nxt)
            var plus = False
            if two[0] < 0 and sp[unsafe_offset=nxt].kind.is_consuming():
                # The first round of `x+` lies in front of its SPLIT.
                two = loop(sp[unsafe_offset=nxt].out1)
                plus = two[0] == nxt
                if not plus:
                    break
            if two[0] < 0:
                break
            var a = _byte_set(nfa, one[0])
            var b = _byte_set(nfa, two[0])
            if (
                not plus
                and (b & ~a).reduce_or() == 0
                and (one[2] or not two[2])
            ):
                if one[2]:
                    sp[unsafe_offset=s].out2 = two[1]
                else:
                    sp[unsafe_offset=s].out1 = two[1]
                continue
            if (a & ~b).reduce_or() == 0 and (two[2] or not one[2]):
                if not moved:
                    moved = True
                    to_l = List[Int](unsafe_uninit_length=n)
                    for i in range(n):
                        Raw(to_l.unsafe_ptr())[unsafe_offset=i] = i
                Raw(to_l.unsafe_ptr())[unsafe_offset=s] = nxt
            break
    if not moved:
        return
    var to = Raw(to_l.unsafe_ptr())

    @always_inline
    def go(s: Int) {to} -> Int:
        var t = s
        while t >= 0 and to[unsafe_offset=t] != t:
            t = to[unsafe_offset=t]
        return t

    for i in range(n):
        ref st = sp[unsafe_offset=i]
        st.out1 = go(st.out1)
        st.out2 = go(st.out2)
        st.sub_start = go(st.sub_start)
    nfa.start = go(nfa.start)


def _byte_set(nfa: NFA, s: Int) -> SIMD[DType.uint8, BITMAP_WIDTH]:
    """Comptime: the bytes a consuming state takes."""
    ref st = Raw(nfa.states.unsafe_ptr())[unsafe_offset=s]
    var bits = SIMD[DType.uint8, BITMAP_WIDTH](0)
    match st.kind:
        case .char:
            var c = Int(st.char_value)
            if c < 256:
                bits[c >> 3] = UInt8(1) << UInt8(c & 7)
        case .charset:
            ref cs = Raw(nfa.charsets.unsafe_ptr())[
                unsafe_offset=st.charset_index
            ]
            bits = ~cs.bitmap if cs.negated else cs.bitmap
        case .any:
            bits = ~bits
            bits[1] = 0xFB  # all but \n (10)
        case _:
            pass
    return bits


def _lower_atomics(mut nfa: NFA):
    """Drop the atomic groups that cannot change a match, so that
    `\\d++[a-z]` builds the NFA of `\\d+[a-z]` and keeps its DFA lanes; and
    turn those lanes off when some atomic group stays.

    An atomic group forbids going back into its body. That matters only
    if some SPLIT in the body could go either way at one position. It
    cannot when its preferred arm must consume a byte, the other arm must
    consume one too before anything can succeed - looking through the CUT
    into the continuation - and the two first-byte sets are disjoint: then
    the next byte alone says which arm is the live one. `$` ends such a
    look ahead harmlessly (at end of input no arm has a byte), `(?m)$` can
    be followed by a newline, and reaching MATCH means the other arm may
    succeed on nothing. (That last rule is stricter than a search needs:
    `a++` alone is `a+` there. A set asks for every end, where it is not.)

    A CUT with a join stays: dropping it would make the join a choice."""
    # Everything through raw pointers: a property class brings ~1000 states
    # and a walk per SPLIT (see CLAUDE.md, comptime cost rules). A walk
    # expands a state once, pops one entry and pushes at most two.
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var stamp_l = List[Int](unsafe_uninit_length=n + 1)
    var stack_l = List[Int](unsafe_uninit_length=2 * n + 2)
    var body_l = List[Int](unsafe_uninit_length=n + 1)
    var drop_l = List[Bool](unsafe_uninit_length=n + 1)
    var drop = Raw(drop_l.unsafe_ptr())
    for i in range(n):
        Raw(stamp_l.unsafe_ptr())[unsafe_offset=i] = -1
        drop[unsafe_offset=i] = False
    var left = False
    var mark = 0  # one per walk below
    for a in range(n):
        match sp[unsafe_offset=a].kind:
            case .atomic:
                pass
            case _:
                continue
        var cut = sp[unsafe_offset=a].sub_start
        var keep = sp[unsafe_offset=cut].negated
        # The body's states, short of its CUT.
        var stamp = Raw(stamp_l.unsafe_ptr())
        var stack = Raw(stack_l.unsafe_ptr())
        var body = Raw(body_l.unsafe_ptr())
        var nb = 0
        stack[unsafe_offset=0] = sp[unsafe_offset=a].out1
        var top = 1
        while top > 0:
            top -= 1
            var s = stack[unsafe_offset=top]
            if s < 0 or s == cut or stamp[unsafe_offset=s] == mark:
                continue
            stamp[unsafe_offset=s] = mark
            body[unsafe_offset=nb] = s
            nb += 1
            stack[unsafe_offset=top] = sp[unsafe_offset=s].out1
            stack[unsafe_offset=top + 1] = sp[unsafe_offset=s].out2
            top += 2
        mark += 1
        for k in range(nb):
            if keep:
                break
            var s = Raw(body_l.unsafe_ptr())[unsafe_offset=k]
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .split:
                    pass
                case _:
                    continue
            if st.out2 < 0 or st.out1 < 0:
                continue
            if st.negated or st.backref_group >= 0:
                # A join and a conditional are not choices.
                continue
            var h = _atomic_first_bytes(
                nfa, st.out1, False, stamp_l, mark, stack_l
            )
            var l = _atomic_first_bytes(
                nfa, st.out2, True, stamp_l, mark + 1, stack_l
            )
            mark += 2
            keep = (
                not (h[0] and l[0])
                or (h[1] & l[1]).reduce_or() != 0
                or (h[2] and l[2])
            )
        drop[unsafe_offset=a] = not keep
        drop[unsafe_offset=cut] = not keep
        left = left or keep
    if left:
        nfa.can_use_dfa = False

    # Splice the dropped states out and close the gaps. They come right
    # after their body, so what stays is the plain pattern's NFA.
    var id_l = List[Int](unsafe_uninit_length=n + 1)
    var new_id = Raw(id_l.unsafe_ptr())
    var kept = 0
    for i in range(n):
        new_id[unsafe_offset=i] = kept
        if not drop[unsafe_offset=i]:
            kept += 1
    if kept == n:
        return

    def moved(t: Int) {var} -> Int:
        var s = t
        while s >= 0 and drop[unsafe_offset=s]:
            s = sp[unsafe_offset=s].out1
        return new_id[unsafe_offset=s] if s >= 0 else -1

    var out = List[NFAState](capacity=kept)
    for i in range(n):
        if drop[unsafe_offset=i]:
            continue
        var st = sp[unsafe_offset=i].copy()
        st.out1 = moved(st.out1)
        st.out2 = moved(st.out2)
        st.sub_start = moved(st.sub_start)
        out.append(st)
    var start = moved(nfa.start)
    nfa.start = start
    nfa.states = out^


def _atomic_first_bytes(
    nfa: NFA,
    start: Int,
    past_cut: Bool,
    mut stamp_l: List[Int],
    mark: Int,
    mut stack_l: List[Int],
) -> Tuple[Bool, SIMD[DType.uint8, BITMAP_WIDTH], Bool]:
    """For `_lower_atomics`: the bytes the arm at `start` can consume
    first, and whether it must consume one before it can reach anything
    else that matters: MATCH, a lookaround, a backreference, and, unless
    `past_cut`, the end of an atomic group. `stamp_l` is the visited list,
    `mark` this call's mark, `stack_l` a buffer. Last: a `$` stands on the
    way, so the arm can also be live at the end of input, without a byte."""
    var none = (False, SIMD[DType.uint8, BITMAP_WIDTH](0xFF), True)
    var at_end = False
    var n = len(nfa.states)
    var sp = Raw(nfa.states.unsafe_ptr())
    var stamp = Raw(stamp_l.unsafe_ptr())
    var bits = SIMD[DType.uint8, BITMAP_WIDTH](0)
    var cp = Raw(nfa.charsets.unsafe_ptr())
    var stack = Raw(stack_l.unsafe_ptr())
    stack[unsafe_offset=0] = start
    var top = 1
    while top > 0:
        top -= 1
        var s = stack[unsafe_offset=top]
        assert 0 <= s < n, "a way on that leads nowhere"
        if stamp[unsafe_offset=s] == mark:
            continue
        stamp[unsafe_offset=s] = mark
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .char:
                var c = Int(st.char_value)
                assert c < 256, "a CHAR state takes a byte"
                bits[c >> 3] = bits[c >> 3] | (UInt8(1) << UInt8(c & 7))
            case .charset:
                ref cs = cp[unsafe_offset=st.charset_index]
                bits |= ~cs.bitmap if cs.negated else cs.bitmap
            case .any:
                var m = SIMD[DType.uint8, BITMAP_WIDTH](0xFF)
                m[1] = 0xFB  # all but \\n (10)
                bits |= m
            case .split:
                stack[unsafe_offset=top] = st.out1
                top += 1
                if st.out2 >= 0:
                    stack[unsafe_offset=top] = st.out2
                    top += 1
            case .save | .atomic:
                stack[unsafe_offset=top] = st.out1
                top += 1
            case .cut:
                if not past_cut:
                    return none
                stack[unsafe_offset=top] = st.out1
                top += 1
            case .anchor:
                # (A `$` ends the way, all others are taken to hold.)
                var a = st.anchor_type
                if a == AnchorKind.eol_crlf:
                    at_end = True
                    bits[1] = bits[1] | 0x24  # \n and \r
                elif a.is_eol_kind():
                    at_end = True
                    if a == AnchorKind.eol_multiline:
                        bits[1] = bits[1] | 0x04
                else:
                    stack[unsafe_offset=top] = st.out1
                    top += 1
            case .match | .lookahead | .lookbehind | .backref:
                return none
    return (True, bits, at_end)


# Groups the conditionals of one pattern may test: between a group and the
# last condition on it the automaton exists once per combination.
comptime MAX_COND_GROUPS = 8


def _lower_conditionals(mut nfa: NFA, groups: List[Int]) raises:
    """Compile the conditionals (`(?(N)yes|no)`) away. A condition asks one
    bit, "has group N been captured", and the bit is set by the group's
    closing SAVE and never cleared (the rule of Rust's fancy-regex; Python
    clears it for a group that is open again). So the pattern is regular in the
    states AND those bits: this builds the product of the two, in which
    every condition is known, and each conditional SPLIT is replaced by
    the arm it takes. Every engine and analysis sees a plain NFA.

    A state only carries the bits some condition after it asks for
    (`live`), so everything past the last condition exists once. States
    come out in their original order, copies of one next to each other.

    Refused: a condition on a group that is captured inside a positive
    lookaround, or an atomic group, before it. Whether that group took
    part is not a fact about the state behind the construct."""
    if len(groups) > MAX_COND_GROUPS:
        raise Error(
            "conditionals on more than "
            + String(MAX_COND_GROUPS)
            + " different groups are not supported"
        )
    var n = len(nfa.states)
    # Per state: the bit a closing SAVE sets, the bit a conditional tests.
    var sets = List[Int](length=n, fill=0)
    var tests = List[Int](length=n, fill=0)
    for i in range(n):
        ref st = nfa.states.unsafe_get(i)
        for k in range(len(groups)):
            if st.kind == NFAStateKind.save:
                if st.save_slot == 2 * groups.unsafe_get(k) - 1:
                    sets.unsafe_set(i, 1 << k)
            elif st.kind == NFAStateKind.split:
                if st.backref_group == groups.unsafe_get(k):
                    tests.unsafe_set(i, 1 << k)

    # The bits asked for from each state on: a least fixpoint, swept in
    # alternating directions.
    var live = tests.copy()
    var changed = True
    var forward = True
    while changed:
        changed = False
        for step in range(n):
            var i = step if forward else n - 1 - step
            ref st = nfa.states.unsafe_get(i)
            var v = live.unsafe_get(i)
            for t in [st.out1, st.out2, st.sub_start]:
                if t >= 0:
                    v |= live.unsafe_get(t)
            if v != live.unsafe_get(i):
                live.unsafe_set(i, v)
                changed = True
        forward = not forward

    for i in range(n):
        ref st = nfa.states.unsafe_get(i)
        match st.kind:
            case .lookahead | .lookbehind | .atomic if not st.negated:
                # What the region runs, and what comes after it.
                var atomic = st.kind == NFAStateKind.atomic
                var stop = st.sub_start if atomic else -1
                var after = nfa.states.unsafe_get(
                    stop
                ).out1 if atomic else st.out1
                var seen = List[Bool](length=n, fill=False)
                var stack: List[Int] = [st.out1 if atomic else st.sub_start]
                while len(stack) > 0:
                    var s = stack.pop()
                    if s < 0 or s == stop or seen.unsafe_get(s):
                        continue
                    seen.unsafe_set(s, True)
                    if sets.unsafe_get(s) & live.unsafe_get(after) != 0:
                        raise Error(
                            "a conditional on a group captured inside a"
                            " lookaround or atomic group before it is not"
                            " supported"
                        )
                    ref inner = nfa.states.unsafe_get(s)
                    stack.append(inner.out1)
                    stack.append(inner.out2)
                    if inner.kind != NFAStateKind.atomic and not inner.negated:
                        # A lookaround inside it keeps its captures too.
                        stack.append(inner.sub_start)
            case _:
                pass

    # The (state, bits) pairs reached from the start, a chain per state:
    # `first[s]` is the state's latest pair, `prev` leads to the others.
    var first = List[Int](length=n, fill=-1)
    var pair_state = List[Int]()
    var pair_bits = List[Int]()
    var prev = List[Int]()

    def pair(t: Int, bits: Int) {ref} -> Int:
        """The pair an edge to `t` with `bits` set leads to, past the
        conditionals on the way; -1 for no edge. Creates it when new."""
        var s = t
        while s >= 0 and tests.unsafe_get(s) != 0:
            if bits & tests.unsafe_get(s) != 0:
                s = nfa.states.unsafe_get(s).out1
            else:
                s = nfa.states.unsafe_get(s).out2
        if s < 0:
            return -1
        var b = bits & live.unsafe_get(s)
        var p = first.unsafe_get(s)
        while p >= 0:
            if pair_bits.unsafe_get(p) == b:
                return p
            p = prev.unsafe_get(p)
        pair_state.append(s)
        pair_bits.append(b)
        prev.append(first.unsafe_get(s))
        first.unsafe_set(s, len(prev) - 1)
        return first.unsafe_get(s)

    var start = pair(nfa.start, 0)
    var o1 = List[Int]()
    var o2 = List[Int]()
    var sub = List[Int]()
    var done = 0
    while done < len(pair_state):
        var s = pair_state.unsafe_get(done)
        var bits = pair_bits.unsafe_get(done) | sets.unsafe_get(s)
        o1.append(pair(nfa.states.unsafe_get(s).out1, bits))
        o2.append(pair(nfa.states.unsafe_get(s).out2, bits))
        sub.append(pair(nfa.states.unsafe_get(s).sub_start, bits))
        done += 1

    var new_id = List[Int](length=done, fill=-1)
    var order = List[Int](capacity=done)
    for s in range(n):
        var p = first.unsafe_get(s)
        while p >= 0:
            new_id.unsafe_set(p, len(order))
            order.append(p)
            p = prev.unsafe_get(p)
    var out = List[NFAState](capacity=done)
    for p in order:
        var st = nfa.states.unsafe_get(pair_state.unsafe_get(p)).copy()
        st.out1 = (
            new_id.unsafe_get(o1.unsafe_get(p)) if o1.unsafe_get(p) >= 0 else -1
        )
        st.out2 = (
            new_id.unsafe_get(o2.unsafe_get(p)) if o2.unsafe_get(p) >= 0 else -1
        )
        st.sub_start = (
            new_id.unsafe_get(sub.unsafe_get(p)) if sub.unsafe_get(p)
            >= 0 else -1
        )
        out.append(st)
    nfa.start = new_id.unsafe_get(start)
    nfa.states = out^


@fieldwise_init
struct AstWidth(Copyable, Movable, TrivialRegisterPassable):
    """How many BYTES a pattern node can match: at least `lo`, at most
    `hi`, or `hi == -1` when nothing bounds it."""

    var lo: Int
    var hi: Int


# Widths past this are not told apart: `lo` stops here and `hi` becomes
# unbounded, so nested counts cannot overflow.
comptime _WIDTH_CAP = 1 << 20


# Longest text a lookbehind of variable width may look back over: 255
# characters of four bytes. (A body of one fixed width has no limit.)
comptime LOOKBEHIND_MAX_BYTES = 1020


def _width_of(lo: Int, hi: Int) -> AstWidth:
    return AstWidth(
        min(lo, _WIDTH_CAP), -1 if hi < 0 or hi > _WIDTH_CAP else hi
    )


def _find_group_flags(
    ast: AST, node_idx: Int, flags: RegexFlags, group_index: Int
) -> Tuple[Int, RegexFlags]:
    """The GROUP node numbered `group_index` under `node_idx`, with the
    flags in force inside it, or -1."""
    ref node = ast.nodes.unsafe_get(node_idx)
    var inner = flags
    match node.kind:
        case .group if node.group_index == group_index:
            return (node_idx, flags)
        case .scoped_flags:
            inner = RegexFlags(
                (flags.value | node.flags_val) & ~node.charset_index
            )
        case _:
            pass
    for i in range(len(node.children)):
        var r = _find_group_flags(
            ast, node.children.unsafe_get(i), inner, group_index
        )
        if r[0] >= 0:
            return r
    return (-1, flags)


def _ast_width(
    charsets: List[CharSet],
    ast: AST,
    node_idx: Int,
    flags: RegexFlags,
    depth: Int = 0,
) -> AstWidth:
    """The byte width of what a node matches under `flags`, the flags in
    force AT the node: in UTF-8 mode a literal, `.` or class is as wide as
    its encodings, whether the mode is the pattern's or a `(?u:...)`
    around the node. The interval may be wider than the truth, never
    narrower. `charsets` is the class pool (`build_nfa` moves it to the NFA).

    `depth` counts BACKREFERENCE hops (a reference is as wide as its
    group, under the group's own flags), so a self-referential group ends
    unbounded instead of recursing forever."""
    ref node = ast.nodes.unsafe_get(node_idx)

    match node.kind:
        case .literal:
            var cp = Int(node.char_value)
            if not flags.unicode() and cp <= 255:
                return AstWidth(1, 1)
            var lo = utf8_encoded_len(cp)
            var hi = lo
            if flags.unicode() and flags.ignorecase():
                for m in case_orbit(cp):
                    lo = min(lo, utf8_encoded_len(m))
                    hi = max(hi, utf8_encoded_len(m))
            return AstWidth(lo, hi)
        case .dot:
            return AstWidth(1, 4) if flags.unicode() else AstWidth(1, 1)
        case .char_class:
            if not flags.unicode():
                return AstWidth(1, 1)
            var r = normalize_ranges(
                _class_codepoints(
                    charsets.unsafe_get(node.charset_index), flags
                )
            )
            if len(r) == 0:
                return AstWidth(1, 1)  # matches nothing
            return AstWidth(
                utf8_encoded_len(r[0]), utf8_encoded_len(r[len(r) - 1])
            )
        case .concat:
            var lo = 0
            var hi = 0
            for i in range(len(node.children)):
                var c = _ast_width(
                    charsets, ast, node.children.unsafe_get(i), flags, depth
                )
                lo += c.lo
                hi = -1 if hi < 0 or c.hi < 0 else hi + c.hi
            return _width_of(lo, hi)
        case .alternation:
            # Always >= 2 arms from the parser; `_build_fragment` indexes the
            # last child of the same node, so a childless one cannot be built
            # either way.
            var w = _ast_width(
                charsets, ast, node.children.unsafe_get(0), flags, depth
            )
            for i in range(1, len(node.children)):
                var c = _ast_width(
                    charsets, ast, node.children.unsafe_get(i), flags, depth
                )
                w.lo = min(w.lo, c.lo)
                w.hi = -1 if w.hi < 0 or c.hi < 0 else max(w.hi, c.hi)
            return w
        case .quantifier:
            if node.quantifier_max == 0:
                # {0} contributes nothing whatever its body's width is.
                return AstWidth(0, 0)
            var c = _ast_width(
                charsets, ast, node.children.unsafe_get(0), flags, depth
            )
            var hi: Int
            if c.hi == 0:
                hi = 0  # however often a zero-width body repeats
            elif c.hi < 0 or node.quantifier_max < 0:
                hi = -1
            else:
                hi = c.hi * node.quantifier_max
            return _width_of(c.lo * node.quantifier_min, hi)
        case .group | .atomic:
            return _ast_width(
                charsets, ast, node.children.unsafe_get(0), flags, depth
            )
        case .conditional:
            var yes = _ast_width(
                charsets, ast, node.children.unsafe_get(0), flags, depth
            )
            var no = _ast_width(
                charsets, ast, node.children.unsafe_get(1), flags, depth
            )
            return AstWidth(
                min(yes.lo, no.lo),
                -1 if yes.hi < 0 or no.hi < 0 else max(yes.hi, no.hi),
            )
        case .anchor:
            return AstWidth(0, 0)
        case .lookahead | .lookbehind:
            # Nested assertions are zero-width (Python agrees:
            # (?<=\d{3}(?!999))foo is a fixed-width lookbehind).
            return AstWidth(0, 0)
        case .scoped_flags:
            return _ast_width(
                charsets,
                ast,
                node.children.unsafe_get(0),
                RegexFlags(
                    (flags.value | node.flags_val) & ~node.charset_index
                ),
                depth,
            )
        case .backreference:
            # As wide as its group (Python accepts ([ab])...(?<=\1)z),
            # except under (?iu): a code point's case variants differ in
            # length, so the text need not be as long as the capture.
            # A group that refers to itself has no bound; saying so here
            # avoids one visit of its body per path of references.
            if (
                depth >= 8
                or node.group_index in ast.open_refs
                or (flags.unicode() and flags.ignorecase())
                or ast.root < 0
            ):
                return AstWidth(0, -1)
            var g = _find_group_flags(
                ast, ast.root, ast.flags, node.group_index
            )
            if g[0] < 0:
                return AstWidth(0, -1)
            return _ast_width(
                charsets,
                ast,
                ast.nodes.unsafe_get(g[0]).children[0],
                g[1],
                depth + 1,
            )


def _build_loop(
    mut nfa: NFA,
    ast: AST,
    child_idx: Int,
    greedy: Bool,
    flags: RegexFlags,
    at_least_one: Bool,
) raises -> NFAFragment:
    """Build NFA fragment for * (zero or more) or, with `at_least_one`,
    + (one or more). Same states either way: the body loops back through
    one SPLIT whose other edge is the dangling exit; `+` enters at the
    body, `*` at the split."""
    var t0 = len(nfa.states)
    var body = _build_fragment(nfa, ast, child_idx, flags)
    if _ast_nullable(nfa.charsets, ast, child_idx):
        return _wrap_nullable_loop(nfa, body^, t0, greedy, at_least_one)
    return _wrap_loop(nfa, body^, greedy, at_least_one)


def _ast_nullable(charsets: List[CharSet], ast: AST, node_idx: Int) -> Bool:
    """Can the node match without consuming anything? A False here must be
    a proof, a True only sends the loop through `_wrap_nullable_loop`,
    which accepts the same strings."""
    return _ast_width(charsets, ast, node_idx, RegexFlags()).lo == 0


def _owned_states(nfa: NFA, t0: Int, t1: Int) -> List[Bool]:
    """Which states of the block `[t0, t1)` are run by another state of the
    block rather than by the walk itself (index `i - t0`): the
    sub-automaton of a lookaround, and the body of an atomic group. Empty
    when there are none.

    A lookaround's sub-automaton is everything reachable from its
    `sub_start`: it was patched to a MATCH state of its own, so the walk
    never leaves it, and a nested assertion's hangs off its `sub_start`
    the same way. An atomic body is everything reachable from its entry
    short of the group's CUT, which is not part of it. A nested one stands
    in front of the state that runs the body around it, so it is walked
    first and the outer walk stops where it did."""
    var owned = List[Bool]()
    for i in range(t0, t1):
        var entry: Int
        var stop = -1
        match nfa.states.unsafe_get(i).kind:
            case .lookahead | .lookbehind:
                entry = nfa.states.unsafe_get(i).sub_start
            case .atomic:
                entry = nfa.states.unsafe_get(i).out1
                stop = nfa.states.unsafe_get(i).sub_start
            case _:
                continue
        if len(owned) == 0:
            owned = List[Bool](length=t1 - t0, fill=False)
        var stack: List[Int] = [entry]
        while len(stack) > 0:
            var s = stack.pop()
            if s < t0 or s >= t1 or s == stop or owned.unsafe_get(s - t0):
                continue
            owned.unsafe_set(s - t0, True)
            stack.append(nfa.states.unsafe_get(s).out1)
            stack.append(nfa.states.unsafe_get(s).out2)
            stack.append(nfa.states.unsafe_get(s).sub_start)
    return owned^


def _split_by_consumed(
    mut nfa: NFA, body: NFAFragment, t0: Int, t1: Int, mut empty: NFAFragment
) -> NFAFragment:
    """One iteration of a nullable loop body, with its ways out told
    apart by whether the iteration consumed a byte.

    `body` is a built copy of the body, its states the block `[t0, t1)`
    and its outs still dangling. It is left as it is and becomes the
    HAS-CONSUMED half; a clone appended after it is the NOTHING-CONSUMED
    half and the entry, whose consuming states hand over to the first.
    Returned: the fragment whose outs are reached after at least one
    byte. `empty` receives the entry and the outs reached without
    consuming anything. (The block is not rewritten in place because it
    may be `_rep_copy`'s template, which later copies clone.)

    The consuming states of a lookaround's sub-automaton are not part of
    the iteration: what an assertion reads is not consumed. They keep
    their edges inside the clone, so each half tests its assertions on a
    sub-automaton of its own. The same goes for the body of an atomic
    group, which its ATOMIC state runs to the CUT and no further.

    A backreference and an atomic group are the two whose width the NFA
    cannot know: one repeats a capture, which may be empty, the other
    keeps whichever way through its body comes first. In the clone the
    BACKREF, or the CUT, gets a join
    (`NFAState.join_state`) behind it, and the walk leaves by the edge
    that says what the reference did. A join already in the block — an
    inner loop's — keeps its place: its has-consumed edge hands over to
    the first copy like a consuming state's, and there is never a second
    join in front of it."""
    var c0 = len(nfa.states)
    var first = _clone_copy(nfa, body, t0, t1)
    var c1 = len(nfa.states)
    var delta = c0 - t0
    var consumed = NFAFragment(first.start)
    for k in range(len(body.outs)):
        consumed.add_out(body.outs.unsafe_get(k), body.out_slots.unsafe_get(k))
    empty.start = first.start
    var owned = _owned_states(nfa, c0, c1)
    for i in range(c0, c1):
        if len(owned) > 0 and owned.unsafe_get(i - c0):
            continue
        var o = nfa.states.unsafe_get(i).out1
        var inside = o >= c0 and o < c1
        match nfa.states.unsafe_get(i).kind:
            case .char | .charset | .any:
                if inside:
                    nfa.states.unsafe_get(i).out1 = o - delta
            case .split if nfa.states.unsafe_get(i).negated:
                if inside:
                    nfa.states.unsafe_get(i).out1 = o - delta
            case .backref | .cut if not nfa.states.unsafe_get(i).negated:
                var join = nfa.add_state(
                    NFAState.join_state(o - delta if inside else -1, o)
                )
                nfa.states.unsafe_get(i).out1 = join
                nfa.states.unsafe_get(i).negated = True
            case _:
                pass
    for k in range(len(first.outs)):
        var o = first.outs.unsafe_get(k)
        var slot = first.out_slots.unsafe_get(k)
        match nfa.states.unsafe_get(o).kind:
            case .char | .charset | .any:
                # Consumed its byte and reached the end of the body.
                consumed.add_out(o, slot)
            case .backref | .cut:
                # The end of the body behind a join of its own (above).
                consumed.add_out(nfa.states.unsafe_get(o).out1, 1)
                empty.add_out(nfa.states.unsafe_get(o).out1, 2)
            case _:
                # A join's other edge never dangles here: the loop, or the
                # next optional copy, that split the inner body took it.
                assert not (
                    nfa.states.unsafe_get(o).kind == NFAStateKind.split
                    and nfa.states.unsafe_get(o).negated
                    and slot == 1
                ), "a has-consumed edge would leave as an empty one"
                empty.add_out(o, slot)
    return consumed^


def _wrap_nullable_loop(
    mut nfa: NFA,
    var body: NFAFragment,
    t0: Int,
    greedy: Bool,
    at_least_one: Bool,
) -> NFAFragment:
    """`body*` / `body+` for a body that can match empty; the body's
    states are the block `[t0, len(nfa.states))`.

    A backtracking engine (Python, PCRE, Perl) lets an optional iteration
    match empty and then LEAVES the loop: `(a|)*` on "aa" runs a third,
    empty iteration and reports group 1 as (2, 2); `(?:.{0,2}?)*b` on
    "C\tb-b" stops at the first `b`, because after each lazy iteration
    the empty next one exits before a longer one is tried. The one-SPLIT
    loop cannot say that: an empty pass returns to the SPLIT its own
    closure has already visited, the thread dies, and the body's NEXT
    choice (consume something) is left ahead of the exit — `(a*?)*`
    matched "a" in "aa", `(|a)*` matched "a" in "a" — and the backtracker
    recursed on the empty cycle until the stack guard handed the walk to
    the Pike VM.

    So an iteration is built as the product of the body with one bit,
    "has this iteration consumed a byte" (`_split_by_consumed`): its
    nothing-consumed ways out are the loop's EXIT and its has-consumed
    ones lead back to the SPLIT. Every cycle then consumes a byte, an
    empty iteration is an ordinary path that runs its SAVEs and exits at
    the priority the body gave it, and no engine needs an empty-loop
    rule. `body+` is one plain copy (the required iteration, which may be
    empty and still goes on) in front of that star. The language is
    unchanged either way."""
    var t1 = len(nfa.states)

    var empty = NFAFragment(-1)
    var consumed: NFAFragment
    if at_least_one:
        var again = _clone_copy(nfa, body, t0, t1)
        consumed = _split_by_consumed(nfa, again, t1, len(nfa.states), empty)
    else:
        consumed = _split_by_consumed(nfa, body, t0, t1, empty)

    var split_idx = nfa.add_state(NFAState(NFAStateKind.split))
    ref state = nfa.states.unsafe_get(split_idx)
    if greedy:
        state.out1 = empty.start
        state.out2 = -1
    else:
        state.out1 = -1
        state.out2 = empty.start
    state.greedy = greedy

    nfa.patch(consumed, split_idx)
    var frag = NFAFragment(split_idx)
    if at_least_one:
        nfa.patch(body, split_idx)
        frag.start = body.start
    for k in range(len(empty.outs)):
        frag.add_out(empty.outs[k], empty.out_slots[k])
    frag.add_out(split_idx, 2 if greedy else 1)
    return frag^


def _wrap_loop(
    mut nfa: NFA, var body: NFAFragment, greedy: Bool, at_least_one: Bool
) -> NFAFragment:
    """`body*` (or `body+` with `at_least_one`) around a built body."""
    var split_idx = nfa.add_state(NFAState(NFAStateKind.split))

    ref state = nfa.states.unsafe_get(split_idx)

    if greedy:
        state.out1 = body.start  # Prefer looping
        state.out2 = -1  # Exit (dangling)
    else:
        state.out1 = -1  # Prefer exiting
        state.out2 = body.start  # Loop

    state.greedy = greedy

    # Patch body outputs back to the split state (loop)
    nfa.patch(body, split_idx)

    var frag = NFAFragment(body.start if at_least_one else split_idx)
    if greedy:
        frag.add_out(split_idx, 2)  # The exit edge is dangling
    else:
        frag.add_out(split_idx, 1)  # The exit edge is dangling
    return frag^


def _build_question(
    mut nfa: NFA,
    ast: AST,
    child_idx: Int,
    greedy: Bool,
    flags: RegexFlags,
) raises -> NFAFragment:
    """Build NFA fragment for ? (zero or one)."""
    var body = _build_fragment(nfa, ast, child_idx, flags)
    return _wrap_question(nfa, body^, greedy)


def _wrap_question(
    mut nfa: NFA, var body: NFAFragment, greedy: Bool
) -> NFAFragment:
    """`body?` around a built body."""
    var split_idx = nfa.add_state(NFAState(NFAStateKind.split))

    ref state = nfa.states.unsafe_get(split_idx)

    if greedy:
        state.out1 = body.start  # Prefer matching
        state.out2 = -1  # Skip (dangling)
    else:
        state.out1 = -1  # Prefer skipping
        state.out2 = body.start  # Match

    state.greedy = greedy

    var frag = NFAFragment(split_idx)
    # Both body outputs and the skip edge are dangling
    for i in range(len(body.outs)):
        frag.add_out(body.outs.unsafe_get(i), body.out_slots.unsafe_get(i))
    if greedy:
        frag.add_out(split_idx, 2)
    else:
        frag.add_out(split_idx, 1)
    return frag^


def _rep_copy(
    mut nfa: NFA,
    ast: AST,
    child_idx: Int,
    flags: RegexFlags,
    mut tmpl: NFAFragment,
    mut t0: Int,
    mut t1: Int,
) raises -> NFAFragment:
    """The next copy of a repeated child. The first call builds it and
    records it as the template — its fragment and its state block
    `[t0, t1)`, which `_build_fragment` appends contiguously — and every
    later call clones that block."""
    if t0 < 0:
        t0 = len(nfa.states)
        var f = _build_fragment(nfa, ast, child_idx, flags)
        t1 = len(nfa.states)
        tmpl = NFAFragment(f.start)
        tmpl.outs = f.outs.copy()
        tmpl.out_slots = f.out_slots.copy()
        return f^
    return _clone_copy(nfa, tmpl, t0, t1)


@no_inline
def _clone_copy(
    mut nfa: NFA, tmpl: NFAFragment, t0: Int, t1: Int
) -> NFAFragment:
    """A copy of the template block `[t0, t1)` appended at the end, its
    internal edges shifted. The template's dangling outs may have been
    patched into the chain since it was built, so the copy's are reset to
    dangling; charset indices are shared (pool entries never mutate)."""
    var delta = len(nfa.states) - t0
    for i in range(t0, t1):
        var st = nfa.states.unsafe_get(i).copy()
        if st.out1 >= t0 and st.out1 < t1:
            st.out1 += delta
        if st.out2 >= t0 and st.out2 < t1:
            st.out2 += delta
        if st.sub_start >= t0 and st.sub_start < t1:
            st.sub_start += delta
        nfa.states.append(st)
    var frag = NFAFragment(tmpl.start + delta)
    for k in range(len(tmpl.outs)):
        var o = tmpl.outs.unsafe_get(k) + delta
        if tmpl.out_slots.unsafe_get(k) == 1:
            nfa.states.unsafe_get(o).out1 = -1
        else:
            nfa.states.unsafe_get(o).out2 = -1
        frag.outs.append(o)
        frag.out_slots.append(tmpl.out_slots.unsafe_get(k))
    return frag^


@no_inline
def _clone_run(
    mut nfa: NFA,
    tmpl: NFAFragment,
    t0: Int,
    t1: Int,
    count: Int,
    optional: Bool,
    greedy: Bool,
    mut outs: List[Int],
    mut out_slots: List[Int],
    mut skips: List[Int],
):
    """`count` more copies of the template block `[t0, t1)`, chained: the
    dangling `outs` of what stands before a copy lead to its entry, and
    the last copy's are left in `outs`. An `optional` copy is entered
    through a SPLIT after its block, whose exit arm dangles and joins
    `skips` (arm 2 when `greedy`, else arm 1).

    State for state what a loop over `_clone_copy` + `NFA.patch` builds,
    in one loop over raw pointers. In the comptime interpreter that loop
    spent ~2 ms per copy on the fragment Lists it threaded through:
    `a{1,2000}b` took 4.7 s to build, and a `RegexSet` builds each of its
    patterns up to three times."""
    if count <= 0:
        return
    var width = t1 - t0
    var step = width + (1 if optional else 0)
    var first = _new_states(nfa, count * step)
    skips.reserve(len(skips) + count)
    # The pool does not move again.
    var sp = Raw(nfa.states.unsafe_ptr())
    var nouts = len(tmpl.outs)
    var topo = Raw(tmpl.outs.unsafe_ptr())
    var tslot = tmpl.out_slots.unsafe_ptr()
    # A copy's entry, from its first state.
    var entry_off = width if optional else tmpl.start - t0
    var split = NFAState(NFAStateKind.split)
    split.greedy = greedy
    # What stood before this run first; from then on the copy before.
    for k in range(len(outs)):
        ref st = sp[unsafe_offset=outs[k]]
        if out_slots[k] == 1:
            st.out1 = first + entry_off
        else:
            st.out2 = first + entry_off
    for i in range(width):
        # The template's state and the edges of it that stay inside a copy.
        var st = sp[unsafe_offset=t0 + i].copy()
        var in1 = st.out1 >= t0 and st.out1 < t1
        var in2 = st.out2 >= t0 and st.out2 < t1
        var in3 = st.sub_start >= t0 and st.sub_start < t1
        for c in range(count):
            var at = first + c * step + i
            var delta = at - i - t0
            _put_state(sp.p, at, st)
            ref to = sp[unsafe_offset=at]
            if in1:
                to.out1 = st.out1 + delta
            if in2:
                to.out2 = st.out2 + delta
            if in3:
                to.sub_start = st.sub_start + delta
    for c in range(count):
        var base = first + c * step
        var delta = base - t0
        # The template's own outs were patched when the chain went on.
        var next = base + step + entry_off if c + 1 < count else -1
        for k in range(nouts):
            ref st = sp[unsafe_offset=topo[unsafe_offset=k] + delta]
            if tslot[unsafe_offset=k] == 1:
                st.out1 = next
            else:
                st.out2 = next
        if optional:
            if greedy:
                split.out1 = tmpl.start + delta
            else:
                split.out2 = tmpl.start + delta
            _put_state(sp.p, base + width, split)
            skips.append(base + width)
    var last = first + (count - 1) * step - t0
    outs = List[Int](capacity=nouts)
    out_slots = tmpl.out_slots.copy()
    for k in range(nouts):
        outs.append(topo[unsafe_offset=k] + last)


def _build_repetition(
    mut nfa: NFA,
    ast: AST,
    child_idx: Int,
    min_rep: Int,
    max_rep: Int,
    greedy: Bool,
    flags: RegexFlags,
) raises -> NFAFragment:
    """Build NFA fragment for general {n,m} quantifiers.

    Strategy:
    - {n}: n required copies concatenated
    - {n,}: n required copies + a * loop
    - {n,m}: n required copies + (m-n) optional copies (each wrapped in ?)
    """
    if min_rep == 0 and max_rep == 0:
        # {0} — matches empty; create epsilon transition
        var state_idx = nfa.add_state(NFAState(NFAStateKind.split))
        nfa.states.unsafe_get(state_idx).out1 = -1
        var frag = NFAFragment(state_idx)
        frag.add_out(state_idx, 1)
        return frag^

    # Every copy after the first is a clone of the first one's state
    # block (`_clone_copy`): rebuilding re-runs the whole child, and for a
    # UTF-8 class that is the sequence table and the trie every time —
    # `(?u)\p{L}{8,13}` built thirteen \p{L} automata from scratch.
    var tmpl = NFAFragment(-1)
    var t0 = -1
    var t1 = -1

    # Track current fragment state without Optional
    var has_result = False
    var res_start = 0
    var res_outs = List[Int]()
    var res_out_slots = List[Int]()

    # Build required copies (min_rep)
    if min_rep > 0:
        var copy = _rep_copy(nfa, ast, child_idx, flags, tmpl, t0, t1)
        res_start = copy.start
        res_outs = copy.outs.copy()
        res_out_slots = copy.out_slots.copy()
        has_result = True
        var no_skips = List[Int]()
        _clone_run(
            nfa,
            tmpl,
            t0,
            t1,
            min_rep - 1,
            False,
            greedy,
            res_outs,
            res_out_slots,
            no_skips,
        )

    if max_rep == -1:
        # {n,} — required copies + star loop. n >= 2 here: the QUANTIFIER
        # arm of _build_fragment sends `{0,}` and `{1,}` to _build_loop,
        # so a required copy always exists to patch.
        assert has_result, "{n,} reached _build_repetition with n == 0"
        var tail_t0 = len(nfa.states)
        var tail = _rep_copy(nfa, ast, child_idx, flags, tmpl, t0, t1)
        var star = _wrap_nullable_loop(
            nfa, tail^, tail_t0, greedy, False
        ) if _ast_nullable(nfa.charsets, ast, child_idx) else _wrap_loop(
            nfa, tail^, greedy, at_least_one=False
        )
        var patch_frag = NFAFragment(res_start)
        patch_frag.outs = res_outs.copy()
        patch_frag.out_slots = res_out_slots.copy()
        nfa.patch(patch_frag, star.start)
        var new_frag = NFAFragment(res_start)
        new_frag.outs = star.outs.copy()
        new_frag.out_slots = star.out_slots.copy()
        return new_frag^
    else:
        # {n,m} — required copies + (max-min) optional copies, in Rust's
        # nested shape: each optional copy is a SPLIT between its body and
        # the EXIT, the body leads on to the next copy's SPLIT, and every
        # skip edge stays dangling as an out of the whole fragment (so all
        # of them reach the continuation directly). The chained form —
        # skip into the NEXT optional copy — accepts the same strings with
        # the same preference order, but every epsilon closure in the
        # chain drags the whole remaining tail along: DFA states carried
        # O(m) members and each closure cost O(m), where here both are
        # O(1).
        #
        # A nullable body: an OPTIONAL copy that matches empty ends the
        # repetition in a backtracking engine (see `_wrap_nullable_loop`;
        # `(b{0,2}?){0,3}b` on "bbb" reports group 1 as (2, 2), the third
        # copy's empty pass, not (0, 2)). So each optional copy but the
        # last is split by `_split_by_consumed`: its nothing-consumed outs
        # join the skips, only its has-consumed outs lead on. The required
        # copies and the last optional one have a single way on anyway.
        var skips = List[Int]()
        var skip_slots = List[Int]()
        var optional_count = max_rep - min_rep
        var by_consumed = optional_count > 1 and _ast_nullable(
            nfa.charsets, ast, child_idx
        )
        for k in range(optional_count):
            if k > 0 and not by_consumed:
                # Every later copy is the one before it again.
                var from_ = len(skips)
                _clone_run(
                    nfa,
                    tmpl,
                    t0,
                    t1,
                    optional_count - k,
                    True,
                    greedy,
                    res_outs,
                    res_out_slots,
                    skips,
                )
                for _ in range(from_, len(skips)):
                    skip_slots.append(2 if greedy else 1)
                break
            var b0 = len(nfa.states)
            var body = _rep_copy(nfa, ast, child_idx, flags, tmpl, t0, t1)
            var entry = body.start
            if by_consumed and k < optional_count - 1:
                var empty = NFAFragment(-1)
                var consumed = _split_by_consumed(
                    nfa, body, b0, len(nfa.states), empty
                )
                entry = empty.start
                for e in range(len(empty.outs)):
                    skips.append(empty.outs[e])
                    skip_slots.append(empty.out_slots[e])
                body.outs = consumed.outs.copy()
                body.out_slots = consumed.out_slots.copy()
            var sp = nfa.add_state(NFAState(NFAStateKind.split))
            ref sps = nfa.states.unsafe_get(sp)
            sps.greedy = greedy
            if greedy:
                sps.out1 = entry  # prefer another copy
                sps.out2 = -1  # exit (dangling)
                skips.append(sp)
                skip_slots.append(2)
            else:
                sps.out1 = -1  # prefer the exit (dangling)
                sps.out2 = entry
                skips.append(sp)
                skip_slots.append(1)
            if has_result:
                var patch_frag = NFAFragment(res_start)
                patch_frag.outs = res_outs.copy()
                patch_frag.out_slots = res_out_slots.copy()
                nfa.patch(patch_frag, sp)
            else:
                res_start = sp
                has_result = True
            res_outs = body.outs.copy()
            res_out_slots = body.out_slots.copy()

        # At least one copy was built: `{0,0}` returned above, `{0,1}` is
        # _build_question's, and the parser rejects max < min.
        assert has_result, "{n,m} built no copies"
        var frag = NFAFragment(res_start)
        frag.outs = res_outs^
        frag.out_slots = res_out_slots^
        frag.outs.extend(skips^)
        frag.out_slots.extend(skip_slots^)
        return frag^


def _to_upper(ch: UInt32) -> UInt32:
    """Convert ASCII lowercase to uppercase."""
    if ch >= UInt32(CHAR_A_LOWER) and ch <= UInt32(CHAR_Z_LOWER):
        return ch - 32
    return ch


def _add_case_folding(mut cs: CharSet):
    """Add case-folded ASCII ranges to a charset for IGNORECASE.

    Only the intersection of each range with [A-Z] / [a-z] is folded.
    Folding the raw endpoints instead would widen ranges that partially
    overlap the letter blocks (e.g. [?-B] must fold to [?-B][ab], not
    to [?-b] which drags in C-Z and punctuation).
    """
    var new_ranges = List[CharRange]()
    for r in cs.ranges:
        # Uppercase letters within the range -> add lowercase counterparts
        var lo_u = max(r.lo, UInt32(CHAR_A_UPPER))
        var hi_u = min(r.hi, UInt32(CHAR_Z_UPPER))
        if lo_u <= hi_u:
            new_ranges.append(CharRange(lo_u + 32, hi_u + 32))
        # Lowercase letters within the range -> add uppercase counterparts
        var lo_l = max(r.lo, UInt32(CHAR_A_LOWER))
        var hi_l = min(r.hi, UInt32(CHAR_Z_LOWER))
        if lo_l <= hi_l:
            new_ranges.append(CharRange(lo_l - 32, hi_l - 32))

    cs.ranges.extend(new_ranges^)


def apply_flags(pattern: String, flag_bits: Int) -> String:
    """`pattern` with `flags` spelled as one leading inline group
    (`(?imsxuRV1)`), placed after any leading `(*UTF8)` verbs — the parser
    only accepts those first (see `Parser._consume_verbs`). UCP has no
    inline letter: it is spelled as its verb, first."""
    var flags = RegexFlags(flag_bits)
    var bits = [
        RegexFlags.IGNORECASE,
        RegexFlags.MULTILINE,
        RegexFlags.DOTALL,
        RegexFlags.VERBOSE,
        RegexFlags.UNICODE,
        RegexFlags.CRLF,
        RegexFlags.VERSION1,
        RegexFlags.VERSION1,
    ]
    var names = "imsxuRV1".as_bytes()
    var letters = String()
    for i in range(8):
        if flags.value & bits.unsafe_get(i) != 0:
            letters += byte_char(names.unsafe_get(i))
    var b = pattern.as_bytes()
    var pos = 0
    while (
        pos + 2 < len(b) and b[pos] == CHAR_LPAREN and b[pos + 1] == CHAR_STAR
    ):
        var close = pos + 2
        while close < len(b) and b[close] != CHAR_RPAREN:
            close += 1
        if close >= len(b):
            break
        pos = close + 1
    var group = String("")
    if letters.byte_length() > 0:
        group = "(?" + letters + ")"
    return (
        ("(*UCP)" if flags.ucp() else "")
        + string_of(span_cut(b, 0, pos))
        + group
        + string_of(span_cut(b, pos, len(b)))
    )


def group_name_table(pattern: String, flags: Int = 0) -> String:
    """Comptime: the pattern's named groups — `(?P<name>...)`,
    `(?<name>...)`, `(?'name'...)` — as one packed byte table, for
    `replace()`'s `\\g<name>` template references and the by-name
    accessors of `Regex` (`group_index`, `group_names`, `groupdict`).

    One record per named group: name length and group index, each two
    little-endian bytes, then the name. Empty for a pattern without a
    named group — decided on the pattern text, so only patterns that have
    one are parsed a second time (the NFA does not carry names: it is
    copied into every runtime fallback and packed per backtracker state).
    """
    if "(?P<" not in pattern and "(?<" not in pattern and "(?'" not in pattern:
        return String()
    try:
        var ast = parse(pattern if flags == 0 else apply_flags(pattern, flags))
        var total = 0
        ref names = ast.group_names
        for i in range(len(names)):
            total += 4 + names.names[i].byte_length()
        var out = filled_string(total, 0)
        var p = out.unsafe_ptr_mut()
        var w = 0
        for i in range(len(names)):
            var name = names.names[i].as_bytes()
            var group = names.groups[i]
            var n = len(name)
            Pointer(to=p[unsafe_offset=w]).unsafe_store(UInt8(n & 0xFF))
            Pointer(to=p[unsafe_offset=w + 1]).unsafe_store(UInt8(n >> 8))
            Pointer(to=p[unsafe_offset=w + 2]).unsafe_store(UInt8(group & 0xFF))
            Pointer(to=p[unsafe_offset=w + 3]).unsafe_store(UInt8(group >> 8))
            for k in range(n):
                Pointer(to=p[unsafe_offset=w + 4 + k]).unsafe_store(name[k])
            w += 4 + n
        return out^
    except e:
        abort(String("Regex: invalid pattern: ", e))


def group_table_find[
    table_origin: Origin, name_origin: Origin, //
](table: Span[Byte, table_origin], name: Span[Byte, name_origin]) -> Int:
    """The group number a `group_name_table` table records for `name`,
    or -1 when no group has that name. The one reader of the record
    format; it runs at compile time (`named_group_index`) and at run
    time (replace() templates, `Regex.group_index(name)`)."""
    var n = len(name)
    var p = 0
    while p + 4 <= len(table):
        var name_len = Int(table[p]) | (Int(table[p + 1]) << 8)
        if name_len == n:
            var same = True
            for k in range(n):
                if table[p + 4 + k] != name[k]:
                    same = False
                    break
            if same:
                return Int(table[p + 2]) | (Int(table[p + 3]) << 8)
        p += 4 + name_len
    return -1


def named_group_index(table: String, name: String, pattern: String) -> Int:
    """Comptime: the number of the group called `name` in `table` (the
    `group_name_table` of `pattern`). Aborts — a compile error — when the
    pattern has no group of that name, so a typo in
    `Regex[p].group_index["nmae"]()` never reaches a running program."""
    var idx = group_table_find(table.as_bytes(), name.as_bytes())
    if idx < 0:
        abort(
            String(
                "Regex: no group named '", name, "' in pattern '", pattern, "'"
            )
        )
    return idx


def _build_static_nfa(pattern: String, flags: Int = 0) -> NFA:
    """Parse and build NFA — called at compile time.

    Aborts on invalid pattern (produces compile error at comptime).

    Lives here (not in engine.mojo) so the backtracker can name it: its
    per-state instantiations are parameterized on the PATTERN STRING and
    re-derive the NFA through this one memoized comptime call, instead of
    carrying the NFA value itself — a value parameter is printed in full
    into every instantiation's symbol name (~25 ms per state at 2100
    states, and a linker failure past a few hundred).
    """
    try:
        var ast = parse(pattern if flags == 0 else apply_flags(pattern, flags))
        var merged_flags = ast.flags
        return build_nfa(ast^, merged_flags)
    except e:
        abort(String("Regex: invalid pattern: ", e))


comptime _NFA_HEAD = 16
comptime _NFA_STATE = 5
comptime _NFA_MORE = 6


def _kind_byte(kind: NFAStateKind) -> Int:
    """The enum as it is stored: written and read back by one compiler, so
    neither the numbers nor a conversion with its error message matter."""
    return Int(Pointer(to=kind).unsafe_bitcast[UInt8]()[])


def _anchor_byte(kind: AnchorKind) -> Int:
    return Int(Pointer(to=kind).unsafe_bitcast[UInt8]()[])


def nfa_pack(nfa: NFA) -> String:
    """Comptime: what a running engine reads of `nfa`, as the bytes of a
    string literal. `nfa_unpack` makes the NFA of them. `materialize` of the
    NFA itself is a store per field of every state in the program's code,
    which LLVM takes time for that grows faster than their number (32 s in
    one pass for the 10600 states of a URL pattern), and that at every place
    which needs a runtime copy.

    32-bit cells: the scalars and the lengths; per state its flags,
    `char_value`, charset (or slot), `out1` and `out2`, and six more behind
    them if it is one of the few that have them; the classes; the lists of
    a union NFA."""
    var n = len(nfa.states)
    var ns = len(nfa.charsets)
    var np = len(nfa.pattern_starts)
    var nc = len(nfa.confirm_ids)
    var nu = len(nfa.pattern_unicode)
    var sets = Raw(nfa.charsets.unsafe_ptr())
    var states = Raw(nfa.states.unsafe_ptr())
    var cells = _NFA_HEAD + n * (_NFA_STATE + _NFA_MORE) + np + nc + nu
    for i in range(ns):
        cells += 10 + 2 * len(sets[unsafe_offset=i].ranges)
    var out = filled_string(4 * cells, 0)
    var p = Raw(out.unsafe_ptr_mut().unsafe_bitcast[Int32]())
    p[unsafe_offset=0] = Int32(n)
    p[unsafe_offset=1] = Int32(ns)
    p[unsafe_offset=2] = Int32(np)
    p[unsafe_offset=3] = Int32(nc)
    p[unsafe_offset=4] = Int32(nu)
    p[unsafe_offset=5] = Int32(nfa.start)
    p[unsafe_offset=6] = Int32(nfa.group_count)
    p[unsafe_offset=7] = Int32(nfa.hidden_slots)
    p[unsafe_offset=8] = Int32(nfa.start_after_leading_anchor)
    p[unsafe_offset=9] = Int32(_anchor_byte(nfa.start_anchor))
    p[unsafe_offset=10] = Int32(Int(nfa.has_lazy))
    p[unsafe_offset=11] = Int32(Int(nfa.can_use_dfa))
    p[unsafe_offset=12] = Int32(Int(nfa.has_word_boundary))
    p[unsafe_offset=13] = Int32(Int(nfa.is_unicode))
    p[unsafe_offset=14] = Int32(Int(nfa.byte_part))
    # The first cell of a state: four bytes. Nearly all are a CHAR or a
    # CHARSET and have nothing to say but the kind.
    var tag = SIMD[DType.uint8, 4](0)
    var char_tag = Int32(_kind_byte(.char))
    var set_tag = Int32(_kind_byte(.charset))
    var at = Raw(p.p.unsafe_offset(_NFA_HEAD))
    for i in range(n):
        ref s = states[unsafe_offset=i]
        at[unsafe_offset=1] = Int32(s.char_value)
        at[unsafe_offset=2] = Int32(s.charset_index)
        at[unsafe_offset=3] = Int32(s.out1)
        at[unsafe_offset=4] = Int32(s.out2)
        match s.kind:
            case .char:
                at[unsafe_offset=0] = char_tag
                at = at.unsafe_offset(_NFA_STATE)
                continue
            case .charset:
                at[unsafe_offset=0] = set_tag
                at = at.unsafe_offset(_NFA_STATE)
                continue
            case _:
                pass
        tag[0] = UInt8(_kind_byte(s.kind))
        tag[1] = UInt8(_anchor_byte(s.anchor_type))
        tag[2] = UInt8(Int(s.greedy) + 2 * Int(s.negated))
        tag[3] = UInt8(1 + 2 * Int(s.icase) + 4 * Int(s.icase_unicode))
        at[unsafe_offset=0] = bitcast[DType.int32, 1](tag)
        at[unsafe_offset=5] = Int32(s.save_slot)
        at[unsafe_offset=6] = Int32(s.sub_start)
        at[unsafe_offset=7] = Int32(s.lookbehind_len)
        at[unsafe_offset=8] = Int32(s.lookbehind_max)
        at[unsafe_offset=9] = Int32(s.backref_group)
        at[unsafe_offset=10] = Int32(s.report_id)
        at = at.unsafe_offset(_NFA_STATE + _NFA_MORE)
    for i in range(ns):
        ref cs = sets[unsafe_offset=i]
        var ranges = Raw(cs.ranges.unsafe_ptr())
        var nr = len(cs.ranges)
        at[unsafe_offset=0] = Int32(nr)
        at[unsafe_offset=1] = Int32(Int(cs.negated) + 2 * Int(cs.bitmap_valid))
        at.p.unsafe_offset(2).unsafe_bitcast[UInt8]().unsafe_store(cs.bitmap)
        at = at.unsafe_offset(10)
        for r in range(nr):
            at[unsafe_offset=2 * r] = Int32(ranges[unsafe_offset=r].lo)
            at[unsafe_offset=2 * r + 1] = Int32(ranges[unsafe_offset=r].hi)
        at = at.unsafe_offset(2 * nr)
    for i in range(np):
        at[unsafe_offset=i] = Int32(nfa.pattern_starts[i])
    at = at.unsafe_offset(np)
    for i in range(nc):
        at[unsafe_offset=i] = Int32(nfa.confirm_ids[i])
    at = at.unsafe_offset(nc)
    for i in range(nu):
        at[unsafe_offset=i] = Int32(Int(nfa.pattern_unicode[i]))
    at = at.unsafe_offset(nu)
    var used = Int(at.p) - Int(p.p)
    return string_of(out.as_bytes()[:used])


@no_inline
def nfa_unpack(bytes: Pointer[Byte, ImmStaticOrigin], out nfa: NFA):
    """The NFA behind the literal of `nfa_pack`, without what only the
    analyses at compile time read (`run`, `box`, the spans of shorthand
    classes)."""
    var p = Raw(bytes.unsafe_bitcast[Int32]())
    nfa = NFA()
    var n = Int(p[unsafe_offset=0])
    var ns = Int(p[unsafe_offset=1])
    var np = Int(p[unsafe_offset=2])
    var nc = Int(p[unsafe_offset=3])
    var nu = Int(p[unsafe_offset=4])
    nfa.start = Int(p[unsafe_offset=5])
    nfa.group_count = Int(p[unsafe_offset=6])
    nfa.hidden_slots = Int(p[unsafe_offset=7])
    nfa.start_after_leading_anchor = Int(p[unsafe_offset=8])
    nfa.start_anchor = p.p.unsafe_offset(9).unsafe_bitcast[AnchorKind]()[]
    nfa.has_lazy = p[unsafe_offset=10] != 0
    nfa.can_use_dfa = p[unsafe_offset=11] != 0
    nfa.has_word_boundary = p[unsafe_offset=12] != 0
    nfa.is_unicode = p[unsafe_offset=13] != 0
    nfa.byte_part = p[unsafe_offset=14] != 0
    var at = Raw(p.p.unsafe_offset(_NFA_HEAD))
    nfa.states = List[NFAState](unsafe_uninit_length=n)
    var states = Raw(nfa.states.unsafe_ptr())
    for i in range(n):
        var tag = at.p.unsafe_bitcast[UInt8]()
        var s = NFAState(tag.unsafe_bitcast[NFAStateKind]()[])
        s.char_value = UInt32(at[unsafe_offset=1])
        s.charset_index = Int(at[unsafe_offset=2])
        s.out1 = Int(at[unsafe_offset=3])
        s.out2 = Int(at[unsafe_offset=4])
        var bits = tag[unsafe_offset=3]
        if bits != 0:
            s.anchor_type = tag.unsafe_offset(1).unsafe_bitcast[AnchorKind]()[]
            s.greedy = tag[unsafe_offset=2] & 1 != 0
            s.negated = tag[unsafe_offset=2] & 2 != 0
            s.icase = bits & 2 != 0
            s.icase_unicode = bits & 4 != 0
            s.save_slot = Int(at[unsafe_offset=5])
            s.sub_start = Int(at[unsafe_offset=6])
            s.lookbehind_len = Int(at[unsafe_offset=7])
            s.lookbehind_max = Int(at[unsafe_offset=8])
            s.backref_group = Int(at[unsafe_offset=9])
            s.report_id = Int(at[unsafe_offset=10])
            at = at.unsafe_offset(_NFA_MORE)
        at = at.unsafe_offset(_NFA_STATE)
        states[unsafe_offset=i] = s
    for _ in range(ns):
        var cs = CharSet()
        var nr = Int(at[unsafe_offset=0])
        cs.negated = at[unsafe_offset=1] & 1 != 0
        cs.bitmap_valid = at[unsafe_offset=1] & 2 != 0
        cs.bitmap = (
            at.p.unsafe_offset(2)
            .unsafe_bitcast[UInt8]()
            .unsafe_load[width=BITMAP_WIDTH]()
        )
        at = at.unsafe_offset(10)
        cs.ranges = List[CharRange](unsafe_uninit_length=nr)
        for r in range(nr):
            cs.ranges.unsafe_ptr()[unsafe_offset=r] = CharRange(
                UInt32(at[unsafe_offset=2 * r]),
                UInt32(at[unsafe_offset=2 * r + 1]),
            )
        at = at.unsafe_offset(2 * nr)
        nfa.charsets.append(cs^)
    nfa.pattern_starts = List[Int](unsafe_uninit_length=np)
    for i in range(np):
        nfa.pattern_starts.unsafe_ptr()[unsafe_offset=i] = Int(
            at[unsafe_offset=i]
        )
    at = at.unsafe_offset(np)
    nfa.confirm_ids = List[Int](unsafe_uninit_length=nc)
    for i in range(nc):
        nfa.confirm_ids.unsafe_ptr()[unsafe_offset=i] = Int(at[unsafe_offset=i])
    at = at.unsafe_offset(nc)
    nfa.pattern_unicode = List[Bool](unsafe_uninit_length=nu)
    for i in range(nu):
        nfa.pattern_unicode.unsafe_ptr()[unsafe_offset=i] = (
            at[unsafe_offset=i] != 0
        )


@always_inline
def nfa_bytes[pattern: String]() -> Pointer[Byte, ImmStaticOrigin]:
    """The pattern's NFA as `nfa_unpack` reads it."""
    return static_bytes[nfa_pack(_build_static_nfa(pattern))]().ptr()


def runtime_nfa[pattern: String]() -> NFA:
    """The pattern's NFA for an engine that runs on it as data."""
    return nfa_unpack(nfa_bytes[pattern]())
