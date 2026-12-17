"""Algebraic combinators for composing deterministic verifiers."""

from __future__ import annotations

from collections.abc import Sequence

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score


class Weighted(Verifier):
    """Normalized weighted sum of child verifier scores."""

    def __init__(
        self,
        verifiers: Sequence[Verifier],
        weights: Sequence[float],
        *,
        pass_threshold: float = 0.5,
        name: str = "weighted",
    ) -> None:
        if not verifiers:
            raise ValueError("Weighted requires at least one verifier.")
        if len(verifiers) != len(weights):
            raise ValueError("verifiers and weights must have identical length.")
        if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must be non-negative with positive sum.")
        self.verifiers = list(verifiers)
        total = float(sum(weights))
        self.weights = [float(w) / total for w in weights]
        self.pass_threshold = clamp_score(pass_threshold)
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        children = [v.verify(episode) for v in self.verifiers]
        score = clamp_score(
            sum(w * c.score for w, c in zip(self.weights, children))
        )
        return VerifierResult(
            name=self.name,
            score=score,
            passed=score >= self.pass_threshold,
            hard_fail=False,
            diagnostics={
                "combinator": "weighted",
                "weights": [round(w, 6) for w in self.weights],
                "pass_threshold": self.pass_threshold,
            },
            children=children,
        )


class Gated(Verifier):
    """Gate combinator: returns 0.0 if gate score < threshold, else target score."""

    def __init__(
        self,
        gate: Verifier,
        target: Verifier,
        *,
        threshold: float = 1.0,
        name: str = "gated",
    ) -> None:
        self.gate = gate
        self.target = target
        self.threshold = clamp_score(threshold)
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        gate_res = self.gate.verify(episode)
        if gate_res.hard_fail or gate_res.score < self.threshold:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                hard_fail=gate_res.hard_fail,
                diagnostics={
                    "combinator": "gated",
                    "gate_passed": False,
                    "gate_score": gate_res.score,
                    "threshold": self.threshold,
                },
                children=[gate_res],
            )
        target_res = self.target.verify(episode)
        return VerifierResult(
            name=self.name,
            score=target_res.score,
            passed=target_res.passed and not target_res.hard_fail,
            hard_fail=target_res.hard_fail,
            diagnostics={
                "combinator": "gated",
                "gate_passed": True,
                "gate_score": gate_res.score,
                "threshold": self.threshold,
            },
            children=[gate_res, target_res],
        )


class Lexicographic(Verifier):
    """Ordered tiers: earlier tiers must meet their threshold before later tiers contribute."""

    def __init__(
        self,
        verifiers: Sequence[Verifier],
        thresholds: Sequence[float],
        *,
        tier_weights: Sequence[float] | None = None,
        name: str = "lexicographic",
    ) -> None:
        if not verifiers:
            raise ValueError("Lexicographic requires at least one verifier.")
        if len(verifiers) != len(thresholds):
            raise ValueError("verifiers and thresholds must have identical length.")
        self.verifiers = list(verifiers)
        self.thresholds = [clamp_score(t) for t in thresholds]
        if tier_weights is None:
            n = len(self.verifiers)
            self.tier_weights = [1.0 / n] * n
        else:
            if len(tier_weights) != len(verifiers):
                raise ValueError("tier_weights must match verifiers length.")
            if any(w <= 0.0 for w in tier_weights):
                raise ValueError("tier_weights must be strictly positive.")
            total = float(sum(tier_weights))
            self.tier_weights = [float(w) / total for w in tier_weights]
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        children: list[VerifierResult] = []
        total_score = 0.0
        tiers_cleared = 0
        all_passed = True

        for idx, (verifier, threshold, weight) in enumerate(
            zip(self.verifiers, self.thresholds, self.tier_weights)
        ):
            res = verifier.verify(episode)
            children.append(res)
            if res.hard_fail:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    hard_fail=True,
                    diagnostics={
                        "combinator": "lexicographic",
                        "stopped_at_tier": idx,
                        "reason": "hard_fail",
                        "tiers_cleared": tiers_cleared,
                    },
                    children=children,
                )
            total_score += weight * res.score
            if res.score < threshold:
                all_passed = False
                return VerifierResult(
                    name=self.name,
                    score=clamp_score(total_score),
                    passed=False,
                    hard_fail=False,
                    diagnostics={
                        "combinator": "lexicographic",
                        "stopped_at_tier": idx,
                        "tier_score": res.score,
                        "tier_threshold": threshold,
                        "tiers_cleared": tiers_cleared,
                    },
                    children=children,
                )
            tiers_cleared += 1

        return VerifierResult(
            name=self.name,
            score=clamp_score(total_score),
            passed=all_passed,
            hard_fail=False,
            diagnostics={
                "combinator": "lexicographic",
                "tiers_cleared": tiers_cleared,
                "total_tiers": len(self.verifiers),
            },
            children=children,
        )


class Min(Verifier):
    """Strict minimum across child verifiers."""

    def __init__(
        self,
        verifiers: Sequence[Verifier],
        *,
        pass_threshold: float = 0.5,
        name: str = "min",
    ) -> None:
        if not verifiers:
            raise ValueError("Min requires at least one verifier.")
        self.verifiers = list(verifiers)
        self.pass_threshold = clamp_score(pass_threshold)
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        children = [v.verify(episode) for v in self.verifiers]
        hard_fail = any(c.hard_fail for c in children)
        score = 0.0 if hard_fail else min(c.score for c in children)
        return VerifierResult(
            name=self.name,
            score=score,
            passed=(not hard_fail) and (score >= self.pass_threshold),
            hard_fail=hard_fail,
            diagnostics={
                "combinator": "min",
                "min_child": min(children, key=lambda c: c.score).name,
                "pass_threshold": self.pass_threshold,
            },
            children=children,
        )


class Guarded(Verifier):
    """Anti-hack guard combinator: forces score=0.0, hard_fail=True if any guard trips."""

    def __init__(
        self,
        guards: Sequence[Verifier],
        target: Verifier,
        *,
        name: str = "guarded",
    ) -> None:
        self.guards = list(guards)
        self.target = target
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        guard_results = [g.verify(episode) for g in self.guards]
        tripped = [
            g for g in guard_results if g.hard_fail or (not g.passed) or g.score < 1.0
        ]
        if tripped:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                hard_fail=True,
                diagnostics={
                    "combinator": "guarded",
                    "tripped_guards": [g.name for g in tripped],
                },
                children=guard_results,
            )
        target_res = self.target.verify(episode)
        return VerifierResult(
            name=self.name,
            score=target_res.score,
            passed=target_res.passed and not target_res.hard_fail,
            hard_fail=target_res.hard_fail,
            diagnostics={
                "combinator": "guarded",
                "tripped_guards": [],
            },
            children=[*guard_results, target_res],
        )
