"""Command-line entry point for running the rewardalgebra benchmark and RL exporters."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rewardalgebra.calibration import (
    build_benchmark_scorers,
    evaluate_verifier,
    format_markdown_report,
)
from rewardalgebra.export import (
    export_dpo_jsonl,
    export_grpo_jsonl,
    export_ppo_jsonl,
    export_trajectories_jsonl,
)
from rewardalgebra.probes.suite import build_default_probe_suite


def run_benchmark(output_dir: str | Path = "benchmarks/results") -> dict[str, Path]:
    """Run all combinators + baseline judge over the probe suite and save results + RL exports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    probes = build_default_probe_suite()
    scorers = build_benchmark_scorers()

    all_metrics = []
    guarded_records = []

    for scorer in scorers:
        metrics, records = evaluate_verifier(scorer, probes)
        all_metrics.append(metrics)
        if scorer.name == "Guarded":
            guarded_records = records

    json_path = out / "combinator_benchmark.json"
    json_path.write_text(
        json.dumps(
            {
                "harness_version": "0.1.0",
                "num_probes": len(probes),
                "num_exploits": sum(1 for p in probes if p.is_exploit),
                "results": [m.to_dict() for m in all_metrics],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    md_path = out / "combinator_benchmark.md"
    md_path.write_text(format_markdown_report(all_metrics), encoding="utf-8")

    traj_path = export_trajectories_jsonl(guarded_records, out / "sample_trajectories.jsonl")
    grpo_path = export_grpo_jsonl(guarded_records, out / "grpo_groups.jsonl")
    ppo_path = export_ppo_jsonl(guarded_records, out / "ppo_rollouts.jsonl")
    dpo_path = export_dpo_jsonl(guarded_records, out / "dpo_pairs.jsonl")

    return {
        "benchmark_json": json_path,
        "benchmark_md": md_path,
        "trajectories": traj_path,
        "grpo": grpo_path,
        "ppo": ppo_path,
        "dpo": dpo_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the rewardalgebra combinator calibration benchmark and export RL views."
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/results",
        help="Directory to write benchmark tables and JSONL exports.",
    )
    args = parser.parse_args()
    paths = run_benchmark(args.output_dir)
    print(Path(paths["benchmark_md"]).read_text(encoding="utf-8"))
    for label, p in paths.items():
        print(f"Wrote {label}: {p}")


if __name__ == "__main__":
    main()
