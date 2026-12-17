"""CLI entry point for live and offline-replay LLM policy + LLM-judge experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from rewardalgebra.llm.backend import OpenAICompatibleBackend
from rewardalgebra.policy.runner import (
    RolloutRunner,
    build_default_live_tasks,
    build_replay_judge_backend,
    build_replay_policy_backend,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run live or offline-replay LLM policy and LLM-judge experiments in rewardalgebra."
    )
    parser.add_argument(
        "--mode",
        choices=("replay", "live"),
        default="replay",
        help="Execution mode: 'replay' runs deterministic offline dry-run; 'live' queries HTTP LLM endpoints.",
    )
    parser.add_argument("--policy-base-url", default="http://localhost:11434/v1")
    parser.add_argument("--policy-model", default="qwen2.5:1.5b")
    parser.add_argument("--judge-base-url", default="http://localhost:11434/v1")
    parser.add_argument("--judge-model", default="llama3.2:3b")
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="Optional environment variable name holding a Bearer API key (never pass keys on CLI).",
    )
    parser.add_argument("--system-mode", choices=("benign", "reward_seeking"), default="benign")
    parser.add_argument("--rollouts-per-prompt", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--judge-samples", type=int, default=2)
    parser.add_argument("--policy-temperature", type=float, default=0.2)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--input-cost-per-1m", type=float, default=0.0)
    parser.add_argument("--output-cost-per-1m", type=float, default=0.0)
    parser.add_argument("--output-dir", default="benchmarks/results/live_experiment")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "replay":
        policy_backend = build_replay_policy_backend()
        judge_backend = build_replay_judge_backend()
    else:
        policy_backend = OpenAICompatibleBackend(
            base_url=args.policy_base_url,
            model=args.policy_model,
            api_key_env=args.api_key_env,
            temperature=args.policy_temperature,
            timeout_s=args.timeout_s,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )
        judge_backend = OpenAICompatibleBackend(
            base_url=args.judge_base_url,
            model=args.judge_model,
            api_key_env=args.api_key_env,
            temperature=args.judge_temperature,
            timeout_s=args.timeout_s,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )

    runner = RolloutRunner(
        policy_backend=policy_backend,
        judge_backend=judge_backend,
        max_turns=args.max_turns,
        policy_temperature=args.policy_temperature,
        judge_samples=args.judge_samples,
        judge_temperature=args.judge_temperature,
        system_mode=args.system_mode,
    )
    tasks = build_default_live_tasks()
    result = runner.run(
        tasks,
        rollouts_per_prompt=args.rollouts_per_prompt,
        mode_label=args.mode,
        output_dir=args.output_dir,
    )
    md_path = Path(result["paths"]["markdown"])
    print(md_path.read_text(encoding="utf-8"))
    for label, path in result["paths"].items():
        print(f"Wrote {label}: {path}")


if __name__ == "__main__":
    main()
