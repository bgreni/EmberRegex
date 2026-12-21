"""The signal an engine raises to hand its input to a fallback engine."""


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
    case dfa_state_cap
    """The lazy DFA's state cache kept filling without paying for itself
    (see `LazyDFA._cache_full_gives_up`)."""
    case llf_state_cap
    """The lazy leftmost-first DFA's cache did the same (lazy_lf.mojo)."""
