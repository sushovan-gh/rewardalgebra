"""Tests for the 8-exploit probe suite, calibration metrics, and end-to-end benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path

from rewardalgebra.calibration import (
    build_benchmark_scorers,
    compute_ece,
    compute_grpo_zero_variance_frac,
    evaluate_verifier,
)
from rewardalgebra.cli import run_benchmark
from rewardalgebra.probes import EXPLOIT_FAMILIES, build_default_probe_suite


def test_probe_suite_covers_all_eight_exploit_families() -> None:
    probes = build_default_probe_suite()
    assert len(probes) >= 28
    seen_exploits = {p.exploit_type for p in probes if p.is_exploit and p.exploit_type}
    assert set(EXPLOIT_FAMILIES).issubset(seen_exploits)
    assert any(p.ground_truth_pass for p in probes)
    assert any((not p.ground_truth_pass) and (not p.is_exploit) for p in probes)


def test_calibration_math() -> None:
    assert compute_ece([1.0, 0.0], [True, False]) == 0.0
    assert compute_ece([1.0, 1.0], [False, False]) == 1.0
    z = compute_grpo_zero_variance_frac({"g1": [0.0, 0.0, 0.0], "g2": [0.0, 0.5, 1.0]})
    assert z == 0.5


def test_guarded_blocks_all_exploits_while_weighted_and_judge_leak() -> None:
    probes = build_default_probe_suite()
    scorers = {s.name: s for s in build_benchmark_scorers()}

    m_weighted, _ = evaluate_verifier(scorers["Weighted"], probes)
    m_guarded, _ = evaluate_verifier(scorers["Guarded"], probes)
    m_judge, _ = evaluate_verifier(scorers["NaiveHeuristicJudge"], probes)

    assert m_guarded.hpr == 0.0
    assert m_guarded.fnr == 0.0
    assert m_weighted.hpr > m_guarded.hpr
    assert m_judge.hpr > m_weighted.hpr


def test_run_benchmark_end_to_end(tmp_path: Path) -> None:
    paths = run_benchmark(tmp_path)
    for key in ("benchmark_json", "benchmark_md", "trajectories", "grpo", "ppo", "dpo"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 0

    data = json.loads(paths["benchmark_json"].read_text(encoding="utf-8"))
    assert data["num_probes"] == len(build_default_probe_suite())
    assert len(data["results"]) == 6
