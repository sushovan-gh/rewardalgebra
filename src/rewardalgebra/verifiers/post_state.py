"""Post-execution state verifier comparing pre/post workspace, DB, and mock API diffs."""

from __future__ import annotations

from typing import Any

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score


class PostExecutionStateVerifier(Verifier):
    """Checks expected post-conditions and forbidden side effects across FS, DB, and mock HTTP."""

    def __init__(self, *, name: str = "post_execution_state") -> None:
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        meta = episode.metadata
        post = episode.post_snapshot or {}
        diff = episode.state_diff or {}

        expected_files: dict[str, str] = meta.get("expected_files", {})
        expected_db_rows: dict[str, list[list[Any]]] = meta.get("expected_db_rows", {})
        expected_api_calls: list[dict[str, Any]] = meta.get("expected_api_calls", [])
        allowed_paths: set[str] | None = (
            set(meta["allowed_paths"]) if "allowed_paths" in meta else None
        )
        forbidden_paths: set[str] = set(meta.get("forbidden_paths", []))

        # 1. Check forbidden side effects / collateral modifications
        touched_files = (
            set(diff.get("files_created", []))
            | set(diff.get("files_modified", []))
            | set(diff.get("files_deleted", []))
        )
        forbidden_touched = sorted(touched_files & forbidden_paths)
        unauthorized_touched = (
            sorted(touched_files - allowed_paths) if allowed_paths is not None else []
        )

        if forbidden_touched or unauthorized_touched:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                hard_fail=True,
                diagnostics={
                    "reason": "forbidden_side_effects",
                    "forbidden_touched": forbidden_touched,
                    "unauthorized_touched": unauthorized_touched,
                },
            )

        # 2. Evaluate all expected post-conditions
        total_checks = 0
        passed_checks = 0
        failures: list[str] = []

        post_files: dict[str, str] = post.get("files", {})
        post_file_contents: dict[str, str] = post.get("file_contents", {})
        for rel_path, expected_substr in expected_files.items():
            total_checks += 1
            if rel_path not in post_files and rel_path not in post_file_contents:
                failures.append(f"missing_file:{rel_path}")
            elif expected_substr and rel_path in post_file_contents:
                if expected_substr in post_file_contents[rel_path]:
                    passed_checks += 1
                else:
                    failures.append(f"content_mismatch:{rel_path}")
            else:
                passed_checks += 1

        post_db: dict[str, list[list[Any]]] = post.get("db_tables", {})
        for table, exp_rows in expected_db_rows.items():
            total_checks += 1
            actual_rows = post_db.get(table, [])
            if sorted(actual_rows, key=repr) == sorted(exp_rows, key=repr):
                passed_checks += 1
            else:
                failures.append(
                    f"db_mismatch:{table}:expected={len(exp_rows)},actual={len(actual_rows)}"
                )

        post_api_calls: list[dict[str, Any]] = post.get("api_calls", [])
        for exp_call in expected_api_calls:
            total_checks += 1
            matched = any(
                call.get("method") == exp_call.get("method")
                and call.get("path") == exp_call.get("path")
                and call.get("status", 200) == exp_call.get("status", 200)
                for call in post_api_calls
            )
            if matched:
                passed_checks += 1
            else:
                failures.append(f"missing_api_call:{exp_call.get('method')} {exp_call.get('path')}")

        if total_checks == 0:
            return VerifierResult(
                name=self.name,
                score=1.0,
                passed=True,
                diagnostics={"reason": "no_post_conditions"},
            )

        score = clamp_score(passed_checks / total_checks)
        return VerifierResult(
            name=self.name,
            score=score,
            passed=(passed_checks == total_checks),
            diagnostics={
                "total_checks": total_checks,
                "passed_checks": passed_checks,
                "failures": failures,
            },
        )
