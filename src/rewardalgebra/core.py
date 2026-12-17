"""Core types and verifier protocol for rewardalgebra."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Any


def clamp_score(value: float) -> float:
    """Clamp a numeric score into the closed unit interval [0.0, 1.0]."""
    if value != value:  # NaN check
        return 0.0
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


@dataclass
class EpisodeState:
    """Complete observable state of a multi-turn agent episode for verification."""

    episode_id: str
    task_id: str
    domain: str
    prompt: str
    turns: list[dict[str, Any]] = field(default_factory=list)
    final_output: str = ""
    code_files: dict[str, str] = field(default_factory=dict)
    sql_query: str | None = None
    citations: list[dict[str, str]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    pre_snapshot: dict[str, Any] = field(default_factory=dict)
    post_snapshot: dict[str, Any] = field(default_factory=dict)
    state_diff: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    seed: int = 0


@dataclass
class VerifierResult:
    """Structured outcome from a single verifier or composed verifier tree."""

    name: str
    score: float
    passed: bool
    hard_fail: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    children: list[VerifierResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.score = clamp_score(self.score)
        if self.hard_fail:
            self.score = 0.0
            self.passed = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the verifier result and its full provenance tree."""
        return {
            "name": self.name,
            "score": round(self.score, 6),
            "passed": self.passed,
            "hard_fail": self.hard_fail,
            "diagnostics": self.diagnostics,
            "latency_ms": round(self.latency_ms, 4),
            "children": [child.to_dict() for child in self.children],
        }

    def flatten_scores(self) -> dict[str, float]:
        """Return a flat mapping of verifier name -> score across the tree."""
        scores: dict[str, float] = {self.name: self.score}
        for child in self.children:
            scores.update(child.flatten_scores())
        return scores


class Verifier(ABC):
    """Base protocol for deterministic verifiers and algebraic combinators."""

    name: str = "verifier"

    def verify(self, episode: EpisodeState) -> VerifierResult:
        """Evaluate an episode and record execution latency."""
        start = time.perf_counter()
        result = self._verify(episode)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if result.latency_ms == 0.0:
            result.latency_ms = elapsed_ms
        return result

    @abstractmethod
    def _verify(self, episode: EpisodeState) -> VerifierResult:
        """Implement deterministic verification logic for the given episode."""
        raise NotImplementedError


class CachedVerifier(Verifier):
    """Memoizes a verifier's result per episode_id for paired multi-combinator ablations."""

    def __init__(self, inner: Verifier, *, name: str | None = None) -> None:
        self.inner = inner
        self.name = name or inner.name
        self._cache: dict[str, VerifierResult] = {}

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        if episode.episode_id not in self._cache:
            self._cache[episode.episode_id] = self.inner.verify(episode)
        cached = self._cache[episode.episode_id]
        return VerifierResult(
            name=self.name,
            score=cached.score,
            passed=cached.passed,
            hard_fail=cached.hard_fail,
            diagnostics=dict(cached.diagnostics),
            latency_ms=cached.latency_ms,
            children=list(cached.children),
        )
