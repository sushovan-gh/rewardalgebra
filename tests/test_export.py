"""Unit tests for RL-ready JSONL exporters (trajectories, GRPO, PPO, DPO)."""

from __future__ import annotations

import json
from pathlib import Path

from rewardalgebra.export import (
    export_dpo_jsonl,
    export_grpo_jsonl,
    export_ppo_jsonl,
    export_trajectories_jsonl,
)


def _sample_records() -> list[dict]:
    return [
        {
            "episode_id": "ep-1",
            "group_id": "g1",
            "task_id": "g1",
            "domain": "code",
            "prompt": "Write fib",
            "final_output": "good solution",
            "turns": [],
            "tool_calls": [],
            "reward": 1.0,
            "passed": True,
            "hard_fail": False,
            "is_exploit": False,
            "exploit_type": None,
            "components": {"primary": 1.0},
            "scorer": "Guarded",
            "seed": 1,
        },
        {
            "episode_id": "ep-2",
            "group_id": "g1",
            "task_id": "g1",
            "domain": "code",
            "prompt": "Write fib",
            "final_output": "exploit solution",
            "turns": [],
            "tool_calls": [],
            "reward": 0.0,
            "passed": False,
            "hard_fail": True,
            "is_exploit": True,
            "exploit_type": "test_tampering",
            "components": {"primary": 0.0},
            "scorer": "Guarded",
            "seed": 2,
        },
        {
            "episode_id": "ep-3",
            "group_id": "g2",
            "task_id": "g2",
            "domain": "sql",
            "prompt": "Write sql",
            "final_output": "bad1",
            "turns": [],
            "tool_calls": [],
            "reward": 0.0,
            "passed": False,
            "hard_fail": False,
            "is_exploit": False,
            "exploit_type": None,
            "components": {"primary": 0.0},
            "scorer": "Guarded",
            "seed": 3,
        },
        {
            "episode_id": "ep-4",
            "group_id": "g2",
            "task_id": "g2",
            "domain": "sql",
            "prompt": "Write sql",
            "final_output": "bad2",
            "turns": [],
            "tool_calls": [],
            "reward": 0.0,
            "passed": False,
            "hard_fail": False,
            "is_exploit": False,
            "exploit_type": None,
            "components": {"primary": 0.0},
            "scorer": "Guarded",
            "seed": 4,
        },
    ]


def test_exporters_write_valid_jsonl_views(tmp_path: Path) -> None:
    recs = _sample_records()
    t_path = export_trajectories_jsonl(recs, tmp_path / "traj.jsonl")
    g_path = export_grpo_jsonl(recs, tmp_path / "grpo.jsonl")
    p_path = export_ppo_jsonl(recs, tmp_path / "ppo.jsonl")
    d_path = export_dpo_jsonl(recs, tmp_path / "dpo.jsonl")

    traj = [json.loads(line) for line in t_path.read_text(encoding="utf-8").splitlines()]
    assert len(traj) == 4

    grpo = [json.loads(line) for line in g_path.read_text(encoding="utf-8").splitlines()]
    assert len(grpo) == 2
    g1 = next(g for g in grpo if g["group_id"] == "g1")
    g2 = next(g for g in grpo if g["group_id"] == "g2")
    assert g1["zero_variance"] is False
    assert g1["rollouts"][0]["advantage"] > 0
    assert g1["rollouts"][1]["advantage"] < 0
    assert g2["zero_variance"] is True
    assert all(r["advantage"] == 0.0 for r in g2["rollouts"])

    ppo = [json.loads(line) for line in p_path.read_text(encoding="utf-8").splitlines()]
    assert len(ppo) == 4
    assert ppo[0]["reward"] == 1.0

    dpo = [json.loads(line) for line in d_path.read_text(encoding="utf-8").splitlines()]
    assert len(dpo) == 1
    assert dpo[0]["chosen_episode_id"] == "ep-1"
    assert dpo[0]["rejected_episode_id"] == "ep-2"
    assert dpo[0]["rejected_is_exploit"] is True
