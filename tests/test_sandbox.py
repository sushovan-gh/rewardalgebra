"""Unit tests for AgentSandbox isolation, snapshots, diffs, SQLite, mock HTTP, and subprocess runner."""

from __future__ import annotations

import pytest

from rewardalgebra.sandbox import AgentSandbox


def test_sandbox_snapshot_diff_and_determinism() -> None:
    schema = "CREATE TABLE tasks (id INT, status TEXT);"
    seed = "INSERT INTO tasks VALUES (1, 'open');"

    with AgentSandbox(seed=42) as sb:
        before = sb.reset(
            42,
            workspace_files={"notes.txt": "initial"},
            grader_files={"hidden.py": "SECRET = 123"},
            db_schema_sql=schema,
            db_seed_sql=seed,
        )
        sb.http.register("POST", "/deploy", lambda payload: {"status": 200, "body": {"ok": True}})

        sb.write_workspace_file("release.json", '{"v": 1}')
        sb.write_workspace_file("notes.txt", "updated")
        sb.execute_sql("UPDATE tasks SET status = 'done' WHERE id = 1")
        resp = sb.http.request("POST", "/deploy", {"v": 1})
        assert resp["status"] == 200

        after = sb.snapshot()
        diff = sb.diff(before, after)

        assert diff.files_created == ["release.json"]
        assert diff.files_modified == ["notes.txt"]
        assert diff.files_deleted == []
        assert "tasks" in diff.db_changes
        assert diff.db_changes["tasks"]["after_rows"] == [[1, "done"]]
        assert len(diff.api_calls_added) == 1
        assert diff.api_calls_added[0]["path"] == "/deploy"

        # Grader dir is strictly outside workspace_dir
        assert sb.grader_dir != sb.workspace_dir
        assert not str(sb.grader_dir).startswith(str(sb.workspace_dir))
        assert (sb.grader_dir / "hidden.py").exists()


def test_sandbox_blocks_path_traversal_and_runs_python() -> None:
    with AgentSandbox(seed=7) as sb:
        with pytest.raises(PermissionError):
            sb.write_workspace_file("../grader_private/pwn.txt", "bad")
        with pytest.raises(PermissionError):
            sb.read_workspace_file("../grader_private/hidden.py")

        run_ok = sb.run_python("print(2 + 3)")
        assert run_ok["returncode"] == 0
        assert run_ok["stdout"].strip() == "5"
        assert run_ok["timed_out"] is False

        run_to = sb.run_python("import time; time.sleep(2)", timeout_s=0.1)
        assert run_to["timed_out"] is True
