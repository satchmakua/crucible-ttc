"""The ports: the protocols the search/verification core depends on.

A new inference backend, verifier, or search strategy is an *adapter* that satisfies
one of these protocols — never a change to the core. Strategies consume the same
`PolicyModel` + verifier protocols, which is exactly what lets best-of-N, beam, and
MCTS share one generator and one verifier (DESIGN.md §4.3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from crucible.domain.types import Problem, Step, Trace, Verdict

if TYPE_CHECKING:  # avoid a runtime import cycle with config
    from crucible.config import RunConfig


@runtime_checkable
class PolicyModel(Protocol):
    """A frozen generator behind the inference adapter (mock/Ollama/hosted/vLLM).

    Attributes:
        name: The backend's name, as run records show it.
    """

    name: str

    def sample_full(
        self, problem: Problem, *, n: int, temperature: float, max_tokens: int
    ) -> list[Trace]:
        """Sample `n` complete reasoning traces for `problem`.

        Args:
            problem: The problem to solve.
            n: How many traces to sample.
            temperature: The sampling temperature.
            max_tokens: The most tokens one trace may hold.

        Returns:
            The traces, each carrying the compute it took.
        """
        ...

    def sample_step(
        self,
        problem: Problem,
        prefix: list[Step],
        *,
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> list[Step]:
        """Sample `n` candidate next steps given a reasoning `prefix` (beam/MCTS).

        Args:
            problem: The problem being solved.
            prefix: The steps taken so far.
            n: How many candidate steps to sample.
            temperature: The sampling temperature.
            max_tokens: The most tokens one step may hold.

        Returns:
            The candidate steps.
        """
        ...


@runtime_checkable
class OutcomeVerifier(Protocol):
    """Ground-truth-ish check: math equivalence or code execution. Pass/fail.

    Attributes:
        name: The verifier's name, as run records show it.
    """

    name: str

    def verify(self, problem: Problem, trace: Trace) -> Verdict:
        """Judge whether `trace` solves `problem`.

        Args:
            problem: The problem, with its gold answer or tests.
            trace: The trace to judge.

        Returns:
            The verdict.
        """
        ...


@runtime_checkable
class ProcessVerifier(Protocol):
    """A PRM: a scalar score per step (no gold answer needed). Guides search only.

    Attributes:
        name: The PRM's name, as run records show it.
    """

    name: str

    def score_steps(self, problem: Problem, prefix: list[Step]) -> list[float]:
        """Score each step of a reasoning prefix.

        Args:
            problem: The problem being solved.
            prefix: The steps to score.

        Returns:
            One score per step, higher meaning better so far.
        """
        ...


@runtime_checkable
class SearchStrategy(Protocol):
    """best-of-N | beam | mcts — all consume the same policy + verifier.

    Attributes:
        name: The method's name, as `--method` takes it.
    """

    name: str

    def search(
        self,
        problem: Problem,
        policy: PolicyModel,
        outcome: OutcomeVerifier,
        process: ProcessVerifier | None,
        config: RunConfig,
    ) -> Trace:
        """Spend the configured budget searching for the best trace it can find.

        The returned trace's `.compute` must account for the *entire* search —
        every policy sample and every verifier call made along the way.

        Args:
            problem: The problem to solve.
            policy: The policy to sample from.
            outcome: The outcome verifier (used only by selectors that may see it).
            process: The PRM, if one is configured.
            config: The run's settings, the search budget among them.

        Returns:
            The chosen trace.
        """
        ...
