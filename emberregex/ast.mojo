"""AST node types for parsed regex patterns.

Uses a flat-pool representation for cache friendliness. Each ASTNode
stores its kind as an `ASTNodeKind` enum case, with kind-specific data in
fields.
Children are referenced by index into the AST's node pool.
"""

from .charset import CharSet, pool_charset
from .flags import RegexFlags
from .raw import Raw
from std.os import abort
from std.sys import size_of


enum ASTNodeKind(Writable):
    """The kind of an AST node."""

    case literal
    case dot
    case char_class
    case alternation
    case concat
    case quantifier
    case group
    case anchor
    case lookahead
    case lookbehind
    case backreference
    case scoped_flags
    case conditional
    case atomic


enum AstAnchor(Writable):
    """An anchor as the parser reads it, before the flags are applied.

    The NFA builder lowers it to an `AnchorKind` (`_build_fragment`, the
    one place the two enums meet): `(?m)` promotes `bol`/`eol` to their
    multiline kinds, and `bos`/`eos` — "string start/end" regardless of
    `(?m)` — lower to plain `bol`/`eol` and skip that promotion. No
    engine ever sees an `AstAnchor`.
    """

    case bol
    """Beginning of line/string (`^`)."""
    case eol
    """End of line/string (`$`)."""
    case word_boundary
    """A word boundary (`\\b`)."""
    case not_word_boundary
    """Not a word boundary (`\\B`)."""
    case word_start
    """The start of a word (`\\b{start}`, `\\<`)."""
    case word_end
    """The end of a word (`\\b{end}`, `\\>`)."""
    case word_start_half
    """No word character on the left (`\\b{start-half}`)."""
    case word_end_half
    """No word character on the right (`\\b{end-half}`)."""
    case bos
    """Beginning of the string, whatever the flags (`\\A`)."""
    case eos
    """End of the string, whatever the flags (`\\z`, `\\Z`)."""


enum AnchorKind(Writable):
    """The kind of an NFA anchor state, with MULTILINE baked in.

    `none` is the "no anchor" value: `NFAState.anchor_type` of a state
    that is not an anchor, and `NFA.start_anchor` of a pattern without a
    dominating leading anchor.
    """

    case none
    """Not an anchor."""
    case bol
    """Beginning of the string (`^`)."""
    case eol
    """End of the string (`$`)."""
    case word_boundary
    """A word boundary (`\\b`)."""
    case not_word_boundary
    """Not a word boundary (`\\B`)."""
    case bol_multiline
    """`^` with MULTILINE: matches after a `\\n` too."""
    case eol_multiline
    """`$` with MULTILINE: matches before a `\\n` too."""
    case word_boundary_u
    """`\\b` under UCP: between a character of the Unicode `\\w` and one
    outside it. `can_use_dfa` is off for the two `_u` kinds: the tables
    keep the class of one byte on the left, not of a character."""
    case not_word_boundary_u
    """`\\B` under UCP."""
    case bol_crlf
    """`^` with MULTILINE and CRLF: at 0, after a `\\n`, and after a
    `\\r` no `\\n` follows. `can_use_dfa` is off for the two `_crlf`
    kinds: one byte of context on each side decides them, and the tables
    carry one byte class on the left only."""
    case eol_crlf
    """`$` with MULTILINE and CRLF: at end of input, before a `\\r`, and
    before a `\\n` that no `\\r` precedes."""
    case word_start
    """`\\b{start}`: a word character on the right and none on the left."""
    case word_end
    """`\\b{end}`: a word character on the left and none on the right."""
    case word_start_half
    """`\\b{start-half}`: no word character on the left."""
    case word_end_half
    """`\\b{end-half}`: no word character on the right."""
    case word_start_u
    """`\\b{start}` under UCP, as `word_boundary_u` is `\\b`."""
    case word_end_u
    """`\\b{end}` under UCP."""
    case word_start_half_u
    """`\\b{start-half}` under UCP."""
    case word_end_half_u
    """`\\b{end-half}` under UCP."""

    def code(self) -> Int:
        """A dense integer for the kind (`none` is -1), for the passes that
        keep sets of anchor kinds as bit masks (`1 << kind.code()`)."""
        match self:
            case .none:
                return -1
            case .bol:
                return 0
            case .eol:
                return 1
            case .word_boundary:
                return 2
            case .not_word_boundary:
                return 3
            case .bol_multiline:
                return 4
            case .eol_multiline:
                return 5
            case .word_boundary_u:
                return 6
            case .not_word_boundary_u:
                return 7
            case .bol_crlf:
                return 8
            case .eol_crlf:
                return 9
            case .word_start:
                return 10
            case .word_end:
                return 11
            case .word_start_half:
                return 12
            case .word_end_half:
                return 13
            case .word_start_u:
                return 14
            case .word_end_u:
                return 15
            case .word_start_half_u:
                return 16
            case .word_end_half_u:
                return 17

    def is_bol_kind(self) -> Bool:
        """`bol` or `bol_multiline`: holds at 0, else only after a `\\n`.

        (`bol_crlf` is not one: a search that hops
        from newline to newline would miss the line after a lone `\\r`.)
        """
        match self:
            case .bol | .bol_multiline:
                return True
            case _:
                return False

    def is_eol_kind(self) -> Bool:
        """`eol` or `eol_multiline`: at the end, else only before `\\n`.

        (Not `eol_crlf`.)
        """
        match self:
            case .eol | .eol_multiline:
                return True
            case _:
                return False

    def is_word_kind(self) -> Bool:
        """`\\b`, `\\B` and the four word edges: the ASCII kinds, which a
        class of the byte on either side decides (not the `_u` ones)."""
        match self:
            case .word_boundary | .not_word_boundary:
                return True
            case .word_start | .word_end | .word_start_half | .word_end_half:
                return True
            case _:
                return False

    def word_table(self) -> Int:
        """When a word anchor holds, as a truth table: bit `2 * l + r` is
        the answer with a word character on the left (`l`) and on the right
        (`r`). For the `_u` kinds 4 more in the index says that the bytes on
        the right are no character, and 8 the same of the left: `\\b` and
        `\\B` take those for a character outside `\\w`, a half edge does not
        hold beside them (Rust). 0 for the other kinds."""
        match self:
            case .word_boundary | .word_boundary_u:
                return 0x6666
            case .not_word_boundary | .not_word_boundary_u:
                return 0x9999
            case .word_start | .word_start_u:
                return 0x2222
            case .word_end | .word_end_u:
                return 0x4444
            case .word_start_half | .word_start_half_u:
                return 0x0033
            case .word_end_half | .word_end_half_u:
                return 0x0505
            case _:
                return 0

    def under_ucp(self) -> Self:
        """The `_u` kind of an ASCII word anchor."""
        match self:
            case .word_boundary:
                return .word_boundary_u
            case .not_word_boundary:
                return .not_word_boundary_u
            case .word_start:
                return .word_start_u
            case .word_end:
                return .word_end_u
            case .word_start_half:
                return .word_start_half_u
            case .word_end_half:
                return .word_end_half_u
            case _:
                return self


def _anchor_of_code(code: Int) -> AnchorKind:
    """Inverse of `AnchorKind.code()`; aborts like `_kind_of_code`."""
    match code:
        case -1:
            return .none
        case 0:
            return .bol
        case 1:
            return .eol
        case 2:
            return .word_boundary
        case 3:
            return .not_word_boundary
        case 4:
            return .bol_multiline
        case 5:
            return .eol_multiline
        case 8:
            return .bol_crlf
        case 9:
            return .eol_crlf
        case 6:
            return .word_boundary_u
        case 7:
            return .not_word_boundary_u
        case 10:
            return .word_start
        case 11:
            return .word_end
        case 12:
            return .word_start_half
        case 13:
            return .word_end_half
        case 14:
            return .word_start_u
        case 15:
            return .word_end_u
        case 16:
            return .word_start_half_u
        case 17:
            return .word_end_half_u
        case _:
            abort(String("no AnchorKind has code ", code))


struct ASTNode(Copyable, Movable):
    """A single node in the regex AST."""

    var kind: ASTNodeKind
    var char_value: UInt32  # For LITERAL
    var quantifier_min: Int  # For QUANTIFIER
    var quantifier_max: Int  # -1 = unbounded
    var greedy: Bool
    var group_index: Int  # For GROUP (-1 = non-capturing), BACKREFERENCE and CONDITIONAL
    var charset_index: Int  # Index into AST's charset pool (-1 = none)
    var children: List[Int]  # Indices into AST node pool
    var negated: Bool
    var anchor_type: AstAnchor  # For ANCHOR; `.bol` (unread) on every other kind
    var flags_val: Int  # For SCOPED_FLAGS

    def __init__(out self, kind: ASTNodeKind):
        self.kind = kind
        self.char_value = 0
        self.quantifier_min = 0
        self.quantifier_max = 0
        self.greedy = True
        self.group_index = -1
        self.charset_index = -1
        self.children = List[Int]()
        self.negated = False
        self.anchor_type = AstAnchor.bol
        self.flags_val = 0

    @staticmethod
    def literal(ch: UInt32, out node: ASTNode):
        node = ASTNode(ASTNodeKind.literal)
        node.char_value = ch

    @staticmethod
    def dot() -> ASTNode:
        return ASTNode(ASTNodeKind.dot)

    @staticmethod
    def char_class(charset_idx: Int, out node: ASTNode):
        """Negation lives on the pooled CharSet (`cs.negate()`), which is
        all the NFA builder reads; `negated` stays False here."""
        node = ASTNode(ASTNodeKind.char_class)
        node.charset_index = charset_idx

    @staticmethod
    def alternation(var children: List[Int], out node: ASTNode):
        node = ASTNode(ASTNodeKind.alternation)
        node.children = children^

    @staticmethod
    def concat(var children: List[Int], out node: ASTNode):
        node = ASTNode(ASTNodeKind.concat)
        node.children = children^

    @staticmethod
    def quantifier(
        child: Int, min_rep: Int, max_rep: Int, greedy: Bool, out node: ASTNode
    ):
        node = ASTNode(ASTNodeKind.quantifier)
        node.children = [child]
        node.quantifier_min = min_rep
        node.quantifier_max = max_rep
        node.greedy = greedy

    @staticmethod
    def group(child: Int, group_index: Int, out node: ASTNode):
        """Create a group node. group_index=-1 for non-capturing."""
        node = ASTNode(ASTNodeKind.group)
        node.children = [child]
        node.group_index = group_index

    @staticmethod
    def anchor(anchor_type: AstAnchor, out node: ASTNode):
        node = ASTNode(ASTNodeKind.anchor)
        node.anchor_type = anchor_type

    @staticmethod
    def lookahead(child: Int, negated: Bool, out node: ASTNode):
        node = ASTNode(ASTNodeKind.lookahead)
        node.children = [child]
        node.negated = negated

    @staticmethod
    def lookbehind(child: Int, negated: Bool, out node: ASTNode):
        node = ASTNode(ASTNodeKind.lookbehind)
        node.children = [child]
        node.negated = negated

    @staticmethod
    def backreference(group_index: Int, out node: ASTNode):
        node = ASTNode(ASTNodeKind.backreference)
        node.group_index = group_index

    @staticmethod
    def conditional(group_index: Int, yes: Int, no: Int, out node: ASTNode):
        """`(?(N)yes|no)`; a missing `no` is an empty CONCAT."""
        node = ASTNode(ASTNodeKind.conditional)
        node.group_index = group_index
        node.children = [yes, no]

    @staticmethod
    def atomic(child: Int, out node: ASTNode):
        """`(?>...)`; a possessive quantifier `X*+` is `(?>X*)`."""
        node = ASTNode(ASTNodeKind.atomic)
        node.children = [child]

    @staticmethod
    def scoped_flags(
        child: Int,
        flags_add: RegexFlags,
        flags_remove: RegexFlags,
        out node: ASTNode,
    ):
        node = ASTNode(ASTNodeKind.scoped_flags)
        node.children = [child]
        node.flags_val = flags_add.value
        node.charset_index = flags_remove.value  # repurposed: flags to remove


struct GroupNames(Movable, Sized):
    """The named groups, in the order they are opened. Not a `Dict`: every
    program with a `Regex` compiles what the parser reaches, and std's hash
    table is 4000 lines of IR."""

    var names: List[String]
    var groups: List[Int]

    def __init__(out self):
        self.names = List[String]()
        self.groups = List[Int]()

    def __len__(self) -> Int:
        return len(self.names)

    def add(mut self, var name: String, group: Int):
        self.names.append(name^)
        self.groups.append(group)

    def find(self, name: String) -> Int:
        """The group with this name, or -1."""
        for i in range(len(self.names)):
            if self.names[i] == name:
                return self.groups[i]
        return -1


struct AST(Movable):
    """The complete AST for a parsed regex pattern.

    Owns a pool of ASTNode values and a pool of CharSet values.
    Nodes reference children and charsets by index.
    """

    var nodes: List[ASTNode]
    var charsets: List[CharSet]
    var root: Int
    var group_count: Int
    var group_names: GroupNames
    var flags: RegexFlags  # Inline flags extracted from the pattern (e.g. (?i), (?m), (?s))
    var open_refs: List[Int]
    """Groups with a backreference to them INSIDE them (`(a|b\\1)`): the
    reference means the group's last completed capture, so the NFA keeps
    the start of the capture being made apart (`NFA.hidden_slots`)."""
    var cond_groups: List[Int]
    """The groups some conditional tests, each once."""
    var has_atomic: Bool
    """Some node is ATOMIC."""

    def __init__(out self):
        self.nodes = List[ASTNode]()
        self.charsets = List[CharSet]()
        self.root = -1
        self.group_count = 0
        self.group_names = GroupNames()
        self.flags = RegexFlags()
        self.open_refs = List[Int]()
        self.cond_groups = List[Int]()
        self.has_atomic = False

    def add_node(mut self, var node: ASTNode) -> Int:
        """Add a node to the pool and return its index."""
        var idx = len(self.nodes)
        self.nodes.append(node^)
        return idx

    def add_leaf(mut self, node: ASTNode) -> Int:
        """`add_node` of a copy of `node`, which has no children."""
        return self._add_copies(node, 1)

    def add_literals(mut self, bytes: Raw[Byte, _], count: Int) -> Int:
        """One literal per byte. Returns the index of the first."""
        var first = self._add_copies(ASTNode(ASTNodeKind.literal), count)
        var nodes = Raw(self.nodes.unsafe_ptr()).unsafe_offset(first)
        for i in range(count):
            nodes[unsafe_offset=i].char_value = UInt32(bytes[unsafe_offset=i])
        return first

    def _add_copies(mut self, node: ASTNode, count: Int) -> Int:
        """`count` copies of `node`, which has no children: the bytes are
        copied as words, an empty `List` owning nothing. ~4 us each in the
        comptime interpreter, where the moves of `add_node` are ~100."""
        comptime words = size_of[ASTNode]() // 8
        comptime assert (
            size_of[ASTNode]() % 8 == 0 and words >= 8 and words <= 16
        ), "two 8-word stores no longer cover an ASTNode"
        assert len(node.children) == 0, "a copy of a node with children"
        var at = len(self.nodes)
        self.nodes.resize(unsafe_uninit_length=at + count)
        var src = Pointer(to=node).unsafe_bitcast[Int64]()
        var head = src.unsafe_load[width=8]()
        var tail = src.unsafe_offset(words - 8).unsafe_load[width=8]()
        var dst = (
            self.nodes.unsafe_ptr().unsafe_offset(at).unsafe_bitcast[Int64]()
        )
        for i in range(count):
            dst.unsafe_offset(i * words).unsafe_store(head)
            dst.unsafe_offset(i * words + words - 8).unsafe_store(tail)
        return at

    def add_charset(mut self, var cs: CharSet) -> Int:
        """The index of `cs` in the pool, where equal sets are one entry."""
        return pool_charset(self.charsets, cs^)
