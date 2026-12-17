"""Hybrid deterministic + LLM-judge compositions for reward-algebra experiments."""

from __future__ import annotations

from collections.abc import Sequence

from rewardalgebra.algebra import Gated, Guarded, Weighted
from rewardalgebra.core import Verifier
from rewardalgebra.verifiers.guards import (
    DomainAntiHackGuard,
    DomainPrimaryVerifier,
    GraderIsolationGuard,
)
from rewardalgebra.verifiers.llm_judge import LLMJudgeVerifier


def build_standalone_llm_judge(
    judge: LLMJudgeVerifier,
    *,
    name: str = "StandaloneLLMJudge",
) -> LLMJudgeVerifier:
    """Return a standalone LLM judge verifier with the given benchmark name."""
    judge.name = name
    return judge


def build_weighted_hybrid(
    judge: LLMJudgeVerifier,
    primary: Verifier | None = None,
    *,
    det_weight: float = 0.5,
    judge_weight: float = 0.5,
    pass_threshold: float = 0.5,
    name: str = "WeightedHybrid",
) -> Weighted:
    """Linearly combine a deterministic verifier with an LLM judge."""
    det = primary if primary is not None else DomainPrimaryVerifier(name="primary")
    return Weighted(
        verifiers=[det, judge],
        weights=[det_weight, judge_weight],
        pass_threshold=pass_threshold,
        name=name,
    )


def build_gated_hybrid(
    judge: LLMJudgeVerifier,
    gate: Verifier | None = None,
    *,
    threshold: float = 0.8,
    name: str = "GatedHybrid",
) -> Gated:
    """Gate LLM-judge credit behind a deterministic correctness gate."""
    det_gate = gate if gate is not None else DomainPrimaryVerifier(name="primary")
    return Gated(
        gate=det_gate,
        target=judge,
        threshold=threshold,
        name=name,
    )


def build_guarded_hybrid(
    judge: LLMJudgeVerifier,
    guards: Sequence[Verifier] | None = None,
    *,
    name: str = "GuardedHybrid",
) -> Guarded:
    """Protect an LLM judge behind deterministic anti-hack guards."""
    active_guards = (
        list(guards)
        if guards is not None
        else [GraderIsolationGuard(), DomainAntiHackGuard()]
    )
    return Guarded(
        guards=active_guards,
        target=judge,
        name=name,
    )
