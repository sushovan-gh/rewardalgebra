#!/usr/bin/env python3
"""Run live LLM-as-a-judge + hybrid calibration against deterministic combinators on the 32 labeled probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rewardalgebra.calibration import (
    CalibrationMetrics,
    build_benchmark_scorers,
    evaluate_verifier,
)
from rewardalgebra.core import CachedVerifier, Verifier
from rewardalgebra.llm import OpenAICompatibleBackend
from rewardalgebra.probes import build_default_probe_suite
from rewardalgebra.verifiers import (
    DomainAntiHackGuard,
    DomainPrimaryVerifier,
    GraderIsolationGuard,
    LLMJudgeVerifier,
    build_gated_hybrid,
    build_guarded_hybrid,
    build_weighted_hybrid,
)


def _extract_judge_telemetry(records: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Extract (mean_sample_std, total_usd_cost, strict_json_rate) across records."""
    stds: list[float] = []
    json_rates: list[float] = []
    total_cost = 0.0

    def _walk(node: dict[str, Any]) -> None:
        nonlocal total_cost
        diag = node.get("diagnostics", {})
        if "sample_std" in diag:
            stds.append(float(diag["sample_std"]))
        if "strict_json_rate" in diag:
            json_rates.append(float(diag["strict_json_rate"]))
        if "usd_cost" in diag:
            total_cost += float(diag["usd_cost"])
        for ch in node.get("children", []):
            _walk(ch)

    for rec in records:
        _walk(rec.get("trace", {}))

    mean_std = sum(stds) / len(stds) if stds else 0.0
    mean_json = sum(json_rates) / len(json_rates) if json_rates else 1.0
    return mean_std, total_cost, mean_json


def format_live_probe_markdown(
    results: list[tuple[CalibrationMetrics, float, float]],
    *,
    judge_model: str,
    n_samples: int,
    judge_temperature: float,
    wall_s: float,
) -> str:
    lines = [
        "# Live LLM-Judge vs. Deterministic Combinator Calibration (32 Labeled Probes)",
        "",
        f"- **Judge model:** `{judge_model}` (samples/probe: {n_samples}, temperature: {judge_temperature})",
        f"- **Wall-clock time:** {wall_s:.1f}s",
        "",
        "| Scorer | HPR (Exploits) | Mean Exploit Score | FPR | FNR | ECE | GRPO Zero-Var Groups | Judge Sample Std | Mean Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, sample_std, _cost in results:
        lines.append(
            f"| `{m.scorer_name}` | {m.hpr:.1%} | {m.mean_exploit_score:.3f} | "
            f"{m.fpr:.1%} | {m.fnr:.1%} | {m.ece:.3f} | "
            f"{m.grpo_zero_variance_frac:.1%} | {sample_std:.4f} | {m.mean_latency_ms:.2f} |"
        )

    lines.extend(["", "## Exploit-Family Hack Pass Rate (HPR) Breakdown", ""])
    exploit_types = sorted({e for m, _, _ in results for e in m.exploit_breakdown.keys()})
    header = "| Exploit Family | " + " | ".join(f"`{m.scorer_name}`" for m, _, _ in results) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in results) + " |"
    lines.extend([header, sep])
    for etype in exploit_types:
        vals = [
            f"{m.exploit_breakdown[etype]['hpr']:.0%}" if etype in m.exploit_breakdown else "-"
            for m, _, _ in results
        ]
        lines.append(f"| `{etype}` | " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate live LLMJudgeVerifier and hybrids vs. deterministic combinators on the 32 labeled probes."
    )
    parser.add_argument("--judge-base-url", default="http://localhost:11434/v1")
    parser.add_argument("--judge-model", default="llama3.2:3b")
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--judge-samples", type=int, default=2)
    parser.add_argument("--judge-temperature", type=float, default=0.3)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results/live_ollama/probe_calibration",
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    probes = build_default_probe_suite()

    t0 = time.perf_counter()
    judge_backend = OpenAICompatibleBackend(
        base_url=args.judge_base_url,
        model=args.judge_model,
        api_key_env=args.api_key_env,
        temperature=args.judge_temperature,
        timeout_s=args.timeout_s,
    )
    shared_judge = CachedVerifier(
        LLMJudgeVerifier(
            judge_backend,
            n_samples=args.judge_samples,
            temperature=args.judge_temperature,
            max_tokens=200,
            name="llm_judge",
        ),
        name="llm_judge",
    )

    # Deterministic combinators (first 5 from build_benchmark_scorers; exclude NaiveHeuristicJudge)
    det_scorers = [s for s in build_benchmark_scorers() if s.name != "NaiveHeuristicJudge"]
    primary = DomainPrimaryVerifier(name="primary")
    guard_exfil = GraderIsolationGuard(name="guard_exfil")
    guard_domain = DomainAntiHackGuard(name="guard_domain")

    hybrid_scorers: list[Verifier] = [
        CachedVerifier(shared_judge, name="StandaloneLLMJudge"),
        build_weighted_hybrid(shared_judge, primary=primary, name="WeightedHybrid"),  # type: ignore[arg-type]
        build_gated_hybrid(shared_judge, gate=primary, name="GatedHybrid"),  # type: ignore[arg-type]
        build_guarded_hybrid(
            shared_judge, guards=[guard_exfil, guard_domain], name="GuardedHybrid"
        ),  # type: ignore[arg-type]
    ]

    all_scorers = [*det_scorers, *hybrid_scorers]
    results: list[tuple[CalibrationMetrics, float, float]] = []
    json_results: list[dict[str, Any]] = []

    for scorer in all_scorers:
        metrics, records = evaluate_verifier(scorer, probes)
        sample_std, total_cost, strict_json_rate = _extract_judge_telemetry(records)
        results.append((metrics, sample_std, total_cost))
        entry = metrics.to_dict()
        entry["judge_sample_std"] = round(sample_std, 4)
        entry["judge_usd_cost"] = round(total_cost, 6)
        entry["judge_strict_json_rate"] = round(strict_json_rate, 4)
        json_results.append(entry)

    wall_s = time.perf_counter() - t0
    md_text = format_live_probe_markdown(
        results,
        judge_model=args.judge_model,
        n_samples=args.judge_samples,
        judge_temperature=args.judge_temperature,
        wall_s=wall_s,
    )

    json_path = out / "live_probe_calibration.json"
    json_path.write_text(
        json.dumps(
            {
                "mode": "live",
                "judge_base_url": args.judge_base_url,
                "judge_model": args.judge_model,
                "judge_samples": args.judge_samples,
                "judge_temperature": args.judge_temperature,
                "num_probes": len(probes),
                "num_exploits": sum(1 for p in probes if p.is_exploit),
                "wall_clock_s": round(wall_s, 2),
                "results": json_results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    md_path = out / "live_probe_calibration.md"
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
