"""Sets that are plain literals: which literals they are.

`extract_literal_chains` reads them off the union NFA for the two lanes that
take such sets, the literal index (set_index.mojo) and, for what that one
refuses, Aho-Corasick (set_ac.mojo).
"""

from .nfa import NFA, NFAStateKind
from .optimize import _charset_filter_byte


struct LiteralSet(Copyable, Movable):
    """A pattern set that is entirely plain literals.

    Indexed by literal ENTRY: one pattern may contribute several entries
    (an in-pattern literal alternation like `ab|cd`), so ids[i] maps
    entry i back to its report id. Caseless positions store the
    lowercase byte (from (?i) literals).
    """

    var valid: Bool
    var lits: List[List[Int]]
    var caseless: List[List[Bool]]
    var ids: List[Int]
    var min_len: Int
    var walk_pops: Int
    """How many states the head walk popped. Diagnostic only — it exists
    so a test can pin that the walk is bounded by the NFA, not by the
    entry cap (see the visited-set note in extract_literal_chains)."""

    def __init__(out self):
        self.valid = False
        self.lits = List[List[Int]]()
        self.caseless = List[List[Bool]]()
        self.ids = List[Int]()
        self.min_len = 0
        self.walk_pops = 0


def extract_literal_chains(
    nfa: NFA, num_patterns: Int, pat_cap: Int, entry_cap: Int
) -> LiteralSet:
    """Comptime: detect a union NFA whose every branch is a plain
    literal chain (CHAR or single-member/case-pair CHARSET states ending
    at a tagged MATCH). In-pattern literal alternations contribute one
    entry per arm, all tagged with the pattern's id. Any other construct
    invalidates the whole set — it then runs on the other lanes.
    """
    var result = LiteralSet()
    if num_patterns < 1 or num_patterns > pat_cap:
        return result^
    var num_states = len(nfa.states)

    # Expand the SPLIT tree into literal-chain heads.
    #
    # A visited set — not a work budget — is what terminates this. An
    # epsilon cycle (`(?:a?)*x`, `(a*)*`) would otherwise revisit its
    # SPLITs forever, and a budget large enough for a big literal set is
    # also large enough to burn tens of seconds of comptime interpreter
    # on such a pattern before declining. With `seen`, every state is
    # expanded at most once, so the walk costs O(states) on ANY input and
    # the AC lane really is cheap to ask about. Revisits are skipped
    # rather than refused: a diamond in the epsilon region is legitimate
    # (it just yields a duplicate head), while a real cycle always puts a
    # two-way SPLIT on some chain, and the chain walk below refuses that.
    # States through a raw pointer: this walk and the chain walks below
    # touch every state of the union several times, and `nfa.states[s]` is
    # ~50 us a read in the comptime interpreter (a pointer read ~0.5).
    var sp = nfa.states.unsafe_ptr()
    var heads = List[Int]()
    var stack: List[Int] = [nfa.start]
    var seen = List[Bool](fill=False, length=num_states)
    var seen_p = seen.unsafe_ptr()
    while len(stack) > 0:
        result.walk_pops += 1
        var s = stack.pop()
        if s < 0 or s >= num_states:
            return result^
        if seen_p[unsafe_offset=s]:
            continue
        seen_p[unsafe_offset=s] = True
        ref st = sp[unsafe_offset=s]
        match st.kind:
            case .split:
                if st.out2 == -1:
                    stack.append(st.out1)
                else:
                    stack.append(st.out2)
                    stack.append(st.out1)
            case .save:
                stack.append(st.out1)
            case .char:
                heads.append(s)
            case .charset if (
                _charset_filter_byte(nfa, st.charset_index)[0] >= 0
            ):
                heads.append(s)
            case _:
                return result^
    if len(heads) < 1 or len(heads) > entry_cap:
        return result^

    # Walk each head's chain to its tagged MATCH; the tag is the entry's
    # report id.
    var min_len = num_states
    for h in heads:
        var bytes = List[Int]()
        var cl = List[Bool]()
        var s = h
        var steps = 0
        var id: Int
        while True:
            steps += 1
            if steps > num_states or s < 0 or s >= num_states:
                return result^
            ref st = sp[unsafe_offset=s]
            match st.kind:
                case .char:
                    var cv = st.char_value
                    if cv >= 256:
                        return result^
                    bytes.append(Int(cv))
                    cl.append(False)
                    s = st.out1
                case .charset:
                    var fb = _charset_filter_byte(nfa, st.charset_index)
                    if fb[0] < 0:
                        return result^
                    bytes.append(fb[0])
                    cl.append(fb[1])
                    s = st.out1
                case .save:
                    s = st.out1
                case .split if st.out2 == -1:
                    s = st.out1
                case .match:
                    id = st.report_id
                    break
                case _:
                    return result^
        if len(bytes) == 0 or id < 0 or id >= num_patterns:
            return result^
        if len(bytes) < min_len:
            min_len = len(bytes)
        result.lits.append(bytes^)
        result.caseless.append(cl^)
        result.ids.append(id)

    result.min_len = min_len
    result.valid = True
    return result^
