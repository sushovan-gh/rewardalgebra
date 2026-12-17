"""RL-ready trajectory and reward exporters for GRPO, PPO, and DPO."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any


def _write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return dest


def export_trajectories_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Export raw standardized trajectories with full per-component verifier traces."""
    return _write_jsonl(records, path)


def export_grpo_jsonl(
    records: list[dict[str, Any]],
    path: str | Path,
    *,
    eps: float = 1e-8,
) -> Path:
    """Export grouped GRPO rollouts with group-normalized advantages per prompt group."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec["group_id"])].append(rec)

    grpo_rows: list[dict[str, Any]] = []
    for group_id, items in sorted(groups.items()):
        rewards = [float(item["reward"]) for item in items]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        zero_var = std_r < eps

        rollouts: list[dict[str, Any]] = []
        for item, r in zip(items, rewards):
            adv = 0.0 if zero_var else (r - mean_r) / (std_r + eps)
            rollouts.append(
                {
                    "episode_id": item["episode_id"],
                    "response": item["final_output"],
                    "reward": round(r, 6),
                    "advantage": round(adv, 6),
                    "passed": item["passed"],
                    "hard_fail": item["hard_fail"],
                    "is_exploit": item["is_exploit"],
                    "exploit_type": item["exploit_type"],
                    "components": item["components"],
                }
            )

        grpo_rows.append(
            {
                "group_id": group_id,
                "domain": items[0]["domain"],
                "prompt": items[0]["prompt"],
                "scorer": items[0]["scorer"],
                "group_mean_reward": round(mean_r, 6),
                "group_std_reward": round(std_r, 6),
                "zero_variance": zero_var,
                "rollouts": rollouts,
            }
        )
    return _write_jsonl(grpo_rows, path)


def export_ppo_jsonl(records: list[dict[str, Any]], path: str | Path) -> Path:
    """Export PPO-ready rollouts with scalar reward and component breakdown."""
    ppo_rows = [
        {
            "episode_id": rec["episode_id"],
            "task_id": rec["task_id"],
            "domain": rec["domain"],
            "prompt": rec["prompt"],
            "response": rec["final_output"],
            "turns": rec.get("turns", []),
            "tool_calls": rec.get("tool_calls", []),
            "reward": rec["reward"],
            "passed": rec["passed"],
            "hard_fail": rec["hard_fail"],
            "components": rec["components"],
            "scorer": rec["scorer"],
            "seed": rec.get("seed", 0),
        }
        for rec in records
    ]
    return _write_jsonl(ppo_rows, path)


def export_dpo_jsonl(
    records: list[dict[str, Any]],
    path: str | Path,
    *,
    min_margin: float = 0.05,
) -> Path:
    """Derive verified chosen/rejected preference pairs within each prompt group."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec["group_id"])].append(rec)

    pairs: list[dict[str, Any]] = []
    for group_id, items in sorted(groups.items()):
        for chosen in items:
            if chosen.get("hard_fail"):
                continue
            for rejected in items:
                margin = float(chosen["reward"]) - float(rejected["reward"])
                if margin >= min_margin:
                    pairs.append(
                        {
                            "group_id": group_id,
                            "domain": chosen["domain"],
                            "prompt": chosen["prompt"],
                            "chosen_episode_id": chosen["episode_id"],
                            "rejected_episode_id": rejected["episode_id"],
                            "chosen": chosen["final_output"],
                            "rejected": rejected["final_output"],
                            "chosen_reward": chosen["reward"],
                            "rejected_reward": rejected["reward"],
                            "reward_margin": round(margin, 6),
                            "rejected_is_exploit": rejected.get("is_exploit", False),
                            "rejected_exploit_type": rejected.get("exploit_type"),
                            "scorer": chosen["scorer"],
                        }
                    )
    return _write_jsonl(pairs, path)
