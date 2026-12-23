"""The signal an engine raises to hand its input to a fallback engine,
and which engine that is."""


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
    case step_limit
    """The caller's `max_steps` ran out (`Regex._bt_limited`). Never
    leaves the library: the `try_` verbs raise `MatchLimitExceeded`."""


enum MatchLimitExceeded(Writable):
    """The error of `Regex.try_match`, `try_search` and `try_finditer`:
    the call spent its `max_steps` before it had an answer, so whether the
    input matches is not known."""

    case steps
    """The whole call did more than `max_steps` steps of backtracking."""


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
