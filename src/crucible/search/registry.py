"""Method name → `SearchStrategy`. The CLI's `--method` resolves through here."""

from __future__ import annotations

from crucible.domain.ports import SearchStrategy
from crucible.search.beam import BeamStrategy
from crucible.search.best_of_n import BestOfNStrategy
from crucible.search.mcts import MCTSStrategy
from crucible.search.pass1 import Pass1Strategy

# The full search ladder.
_STRATEGIES: dict[str, type[SearchStrategy]] = {
    "pass1": Pass1Strategy,
    "best_of_n": BestOfNStrategy,
    "beam": BeamStrategy,
    "mcts": MCTSStrategy,
}

# Reserved for any future method names (none pending).
_PLANNED: dict[str, str] = {}


def available_methods() -> list[str]:
    """The search methods `--method` accepts now.

    Returns:
        Their names, sorted.
    """
    return sorted(_STRATEGIES)


def get_strategy(method: str) -> SearchStrategy:
    """Build the search strategy for a method name.

    Args:
        method: The method's name.

    Returns:
        A new strategy.

    Raises:
        NotImplementedError: If the method is planned for a later milestone.
        ValueError: If no method has that name.
    """
    if method in _STRATEGIES:
        return _STRATEGIES[method]()
    if method in _PLANNED:
        raise NotImplementedError(
            f"method '{method}' is planned for milestone {_PLANNED[method]} "
            f"(see ROADMAP.md). Available now: {', '.join(available_methods())}."
        )
    raise ValueError(
        f"unknown method '{method}'. Available now: {', '.join(available_methods())}."
    )
