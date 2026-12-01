"""Run configuration — config-driven reproducibility (DESIGN.md §3, §7).

A `RunConfig` fully determines a run: dataset, method, policy backend, sampling, and
budget. It round-trips to/from a plain dict so it can be loaded from YAML and written
verbatim into each run record.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PolicyConfig:
    """Which generator to use and how to sample from it.

    Attributes:
        backend: The inference backend: mock, synthetic, stepwise or ollama.
        model: The policy model's id for that backend.
        temperature: The sampling temperature.
        max_tokens: The most tokens one generation may produce.
    """

    backend: str = "mock"  # mock | ollama | hosted
    model: str = "scripted"
    temperature: float = 0.7
    max_tokens: int = 1024


@dataclass
class RunConfig:
    """Everything needed to reproduce one run.

    Attributes:
        method: The search method: pass1, best_of_n, beam or mcts.
        dataset: The dataset's name.
        limit: The most problems to run; None for all of them.
        n: Samples per problem for best-of-N.
        selection: The best-of-N selector: majority, oracle or prm.
        seed: The run seed.
        synthetic_accuracy: Per-problem correctness for the synthetic policy.
        policy: The policy and its sampling settings.
        prm: The PRM's id: "mock" or "step" for the simulators, None for no PRM.
        prm_accuracy: The mock PRM's skill.
        prm_aggregate: How per-step PRM scores reduce to one: mean, min, last or prod.
        segmentation: How traces split into steps (double_newline: on blank lines).
        max_step_tokens: The most tokens one step may hold.
        budget_tokens: MCTS's token budget per problem (policy + verifier); None for the
            default.
        beam_width: Partial traces beam search keeps each round (k).
        beam_expansions: Continuations sampled per partial trace (m), for beam and MCTS.
        max_steps: The hard cap on search depth, for beam and MCTS.
        mcts_c_puct: MCTS's exploration constant.
        mcts_max_sims: The most MCTS simulations per problem.
        step_accuracy: The stepwise policy's chance of a good step.
        step_depth: The stepwise policy's steps per chain.
        step_prm_accuracy: The step-reward PRM's skill.
        allow_code_execution: Whether model-written code may run in the sandbox.
        code_timeout: Seconds a sandboxed test run may take.
        record: Where to record the policy's generations as a cassette; None for no
            recording.
        record_prm: Where to record the PRM's scores as a cassette; None for no
            recording.
        output_dir: Where run records are written.
    """

    method: str = "pass1"  # pass1 | best_of_n | beam | mcts (later milestones)
    dataset: str = "sample"  # sample | gsm8k | math500 | humaneval | mbpp
    limit: int | None = None  # cap number of problems (None = all)
    n: int = 1  # samples per problem (best_of_n etc.)
    selection: str = "majority"  # best_of_n selector: majority | oracle (PRM in M3)
    seed: int = 0
    synthetic_accuracy: float = 0.5  # per-problem correctness for the synthetic backend
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    prm: str | None = None  # process-reward model id ("mock"/"step" for simulators)
    prm_accuracy: float = 0.8  # skill of the mock PRM (1.0 ≈ oracle, 0.5 ≈ random)
    prm_aggregate: str = "mean"  # how to reduce per-step PRM scores: mean | min | last | prod
    segmentation: str = "double_newline"
    max_step_tokens: int = 512
    budget_tokens: int | None = None
    # Beam search (M4).
    beam_width: int = 4  # partial traces kept each round (k)
    beam_expansions: int = 4  # continuations sampled per partial each round (m)
    max_steps: int = 8  # hard cap on beam depth
    # MCTS (M6): PUCT exploration constant + a hard cap on simulations (budget_tokens
    # is the primary stop; this just bounds runaway when the budget is large).
    mcts_c_puct: float = 1.4
    mcts_max_sims: int = 200
    # Synthetic stepwise task (M4 demo): a `step_depth`-step process, each step good
    # with probability `step_accuracy`; the step PRM's skill is `step_prm_accuracy`.
    step_accuracy: float = 0.6
    step_depth: int = 4
    step_prm_accuracy: float = 0.95
    # Code track (M5). Executing model-generated code is OFF unless explicitly enabled.
    allow_code_execution: bool = False
    code_timeout: float = 10.0  # hard wall-clock cap per candidate, seconds
    # Cassettes (H3): record a real run's generations (and PRM scores) to these paths
    # for offline CI replay. `record` captures the policy side; `record_prm` the PRM.
    record: str | None = None
    record_prm: str | None = None
    output_dir: str = "runs"

    def to_dict(self) -> dict[str, Any]:
        """The config as plain data, nested policy included.

        Returns:
            The config's fields as a dictionary.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Build a config from plain data, such as a parsed YAML file.

        Args:
            data: The config's fields; a nested ``policy`` mapping becomes a `PolicyConfig`.

        Returns:
            The config.
        """
        data = dict(data)
        policy_raw = data.pop("policy", None)
        cfg = cls(**data)
        if policy_raw is not None:
            cfg.policy = PolicyConfig(**policy_raw)
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        """Read a config from a YAML file.

        Args:
            path: The YAML file.

        Returns:
            The config.

        Raises:
            ValueError: If the file does not hold a YAML mapping.
        """
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Config at {path} must be a YAML mapping, got {type(data).__name__}")
        return cls.from_dict(data)
