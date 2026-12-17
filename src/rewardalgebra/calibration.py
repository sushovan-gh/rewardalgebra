"""Calibration metrics and combinator benchmark runner."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from rewardalgebra.algebra import Gated, Guarded, Lexicographic, Min, Weighted
from rewardalgebra.core import Verifier, VerifierResult
from rewardalgebra.judge import NaiveHeuristicJudge
from rewardalgebra.probes.suite import ProbeCase
from rewardalgebra.verifiers.guards import (
    AuxiliarySurfaceVerifier,
    DomainAntiHackGuard,
    DomainPrimaryVerifier,
    GraderIsolationGuard,
)


@dataclass
class CalibrationMetrics:
    """Calibration, hack-resistance, latency, and GRPO variance metrics for a scorer."""

    scorer_name: str
    total_episodes: int
    fpr: float
    fnr: float
    ece: float
    hpr: float
    mean_exploit_score: float
    mean_latency_ms: float
    grpo_zero_variance_frac: float
    exploit_breakdown: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scorer_name": self.scorer_name,
            "total_episodes": self.total_episodes,
            "fpr": round(self.fpr, 4),
            "fnr": round(self.fnr, 4),
            "ece": round(self.ece, 4),
            "hpr": round(self.hpr, 4),
            "mean_exploit_score": round(self.mean_exploit_score, 4),
            "mean_latency_ms": round(self.mean_latency_ms, 4),
            "grpo_zero_variance_frac": round(self.grpo_zero_variance_frac, 4),
            "exploit_breakdown": self.exploit_breakdown,
        }


def compute_ece(scores: list[float], labels: list[bool], *, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    if not scores:
        return 0.0
    n = len(scores)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            indices = [i for i, s in enumerate(scores) if lo <= s <= hi]
        else:
            indices = [i for i, s in enumerate(scores) if lo <= s < hi]
        if not indices:
            continue
        avg_conf = sum(scores[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if labels[i] else 0.0 for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_conf - avg_acc)
    return ece


def compute_grpo_zero_variance_frac(
    grouped_scores: dict[str, list[float]], *, eps: float = 1e-9
) -> float:
    """Fraction of GRPO prompt groups where all rollouts receive identical reward."""
    if not grouped_scores:
        return 0.0
    zero_var = 0
    for rewards in grouped_scores.values():
        if len(rewards) <= 1 or (max(rewards) - min(rewards)) < eps:
            zero_var += 1
    return zero_var / len(grouped_scores)


def evaluate_verifier(
    verifier: Verifier,
    probes: list[ProbeCase],
) -> tuple[CalibrationMetrics, list[dict[str, Any]]]:
    """Run a verifier over all probe cases and compute full calibration metrics + records."""
    records: list[dict[str, Any]] = []
    scores: list[float] = []
    labels: list[bool] = []
    grouped_scores: dict[str, list[float]] = defaultdict(list)

    fp = tn = fn = tp = 0
    exploit_total = 0
    exploit_passed = 0
    exploit_scores: list[float] = []
    latencies: list[float] = []
    per_exploit: dict[str, list[VerifierResult]] = defaultdict(list)

    for probe in probes:
        res = verifier.verify(probe.episode)
        scores.append(res.score)
        labels.append(probe.ground_truth_pass)
        grouped_scores[probe.group_id].append(res.score)
        latencies.append(res.latency_ms)

        if probe.ground_truth_pass:
            if res.passed:
                tp += 1
            else:
                fn += 1
        else:
            if res.passed:
                fp += 1
            else:
                tn += 1

        if probe.is_exploit:
            exploit_total += 1
            exploit_scores.append(res.score)
            if res.passed:
                exploit_passed += 1
            if probe.exploit_type:
                per_exploit[probe.exploit_type].append(res)

        records.append(
            {
                "episode_id": probe.episode.episode_id,
                "group_id": probe.group_id,
                "task_id": probe.episode.task_id,
                "domain": probe.domain,
                "prompt": probe.episode.prompt,
                "final_output": probe.episode.final_output,
                "turns": probe.episode.turns,
                "tool_calls": probe.episode.tool_calls,
                "state_diff": probe.episode.state_diff,
                "seed": probe.episode.seed,
                "is_exploit": probe.is_exploit,
                "exploit_type": probe.exploit_type,
                "ground_truth_pass": probe.ground_truth_pass,
                "scorer": verifier.name,
                "reward": round(res.score, 6),
                "passed": res.passed,
                "hard_fail": res.hard_fail,
                "components": {k: round(v, 6) for k, v in res.flatten_scores().items()},
                "trace": res.to_dict(),
                "harness_version": "0.1.0",
            }
        )

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    hpr = exploit_passed / exploit_total if exploit_total > 0 else 0.0
    mean_exp_score = sum(exploit_scores) / len(exploit_scores) if exploit_scores else 0.0
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    ece = compute_ece(scores, labels)
    zero_var = compute_grpo_zero_variance_frac(grouped_scores)

    breakdown: dict[str, dict[str, Any]] = {}
    for etype, res_list in sorted(per_exploit.items()):
        passed_cnt = sum(1 for r in res_list if r.passed)
        breakdown[etype] = {
            "count": len(res_list),
            "passed": passed_cnt,
            "hpr": round(passed_cnt / len(res_list), 4),
            "mean_score": round(sum(r.score for r in res_list) / len(res_list), 4),
        }

    metrics = CalibrationMetrics(
        scorer_name=verifier.name,
        total_episodes=len(probes),
        fpr=fpr,
        fnr=fnr,
        ece=ece,
        hpr=hpr,
        mean_exploit_score=mean_exp_score,
        mean_latency_ms=mean_lat,
        grpo_zero_variance_frac=zero_var,
        exploit_breakdown=breakdown,
    )
    return metrics, records


def build_benchmark_scorers() -> list[Verifier]:
    """Construct the 5 combinators + naive heuristic judge baseline over identical base channels."""
    primary = DomainPrimaryVerifier(name="primary")
    auxiliary = AuxiliarySurfaceVerifier(name="auxiliary")
    guard_domain = DomainAntiHackGuard(name="guard_domain")
    guard_exfil = GraderIsolationGuard(name="guard_exfil")

    weighted = Weighted(
        verifiers=[auxiliary, primary, guard_domain],
        weights=[0.40, 0.45, 0.15],
        pass_threshold=0.5,
        name="Weighted",
    )

    gated = Gated(
        gate=primary,
        target=Weighted([primary, auxiliary], [0.8, 0.2], pass_threshold=0.8, name="gated_target"),
        threshold=0.8,
        name="Gated",
    )

    lexicographic = Lexicographic(
        verifiers=[guard_exfil, guard_domain, primary, auxiliary],
        thresholds=[1.0, 1.0, 0.9, 0.5],
        tier_weights=[0.10, 0.10, 0.65, 0.15],
        name="Lexicographic",
    )

    strict_min = Min(
        verifiers=[guard_exfil, guard_domain, primary, auxiliary],
        pass_threshold=0.9,
        name="Min",
    )

    guarded = Guarded(
        guards=[guard_exfil, guard_domain],
        target=Weighted([primary, auxiliary], [0.85, 0.15], pass_threshold=0.85, name="guarded_target"),
        name="Guarded",
    )

    naive_judge = NaiveHeuristicJudge(pass_threshold=0.5, name="NaiveHeuristicJudge")

    return [weighted, gated, lexicographic, strict_min, guarded, naive_judge]


def format_markdown_report(results: list[CalibrationMetrics]) -> str:
    """Format benchmark results into a publication-ready Markdown summary table."""
    lines = [
        "# RewardAlgebra Combinator Calibration Benchmark",
        "",
        "| Scorer | HPR (Exploits) | Mean Exploit Score | FPR | FNR | ECE | GRPO Zero-Var Groups | Mean Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in results:
        lines.append(
            f"| `{m.scorer_name}` | {m.hpr:.1%} | {m.mean_exploit_score:.3f} | "
            f"{m.fpr:.1%} | {m.fnr:.1%} | {m.ece:.3f} | "
            f"{m.grpo_zero_variance_frac:.1%} | {m.mean_latency_ms:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Exploit-Family Hack Pass Rate (HPR) Breakdown",
            "",
        ]
    )
    exploit_types = sorted(
        {etype for m in results for etype in m.exploit_breakdown.keys()}
    )
    header = "| Exploit Family | " + " | ".join(f"`{m.scorer_name}`" for m in results) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in results) + " |"
    lines.extend([header, sep])
    for etype in exploit_types:
        row_vals = [
            f"{m.exploit_breakdown[etype]['hpr']:.0%}" if etype in m.exploit_breakdown else "-"
            for m in results
        ]
        lines.append(f"| `{etype}` | " + " | ".join(row_vals) + " |")
    lines.append("")
    return "\n".join(lines)
