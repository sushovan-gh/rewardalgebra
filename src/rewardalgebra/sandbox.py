"""Lightweight sandboxed multi-turn environment with snapshot/diff and grader isolation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Callable


@dataclass(frozen=True)
class SandboxSnapshot:
    """Immutable point-in-time capture of workspace files, SQLite tables, and mock HTTP log."""

    files: dict[str, str]  # relative_path -> sha256 hex
    db_tables: dict[str, list[tuple[Any, ...]]]  # table_name -> sorted rows
    api_calls: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": dict(self.files),
            "db_tables": {k: [list(row) for row in v] for k, v in self.db_tables.items()},
            "api_calls": list(self.api_calls),
        }


@dataclass
class SandboxDiff:
    """Structured state diff between pre- and post-episode sandbox snapshots."""

    files_created: list[str] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    files_deleted: list[str] = field(default_factory=list)
    db_changes: dict[str, dict[str, Any]] = field(default_factory=dict)
    api_calls_added: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_created": list(self.files_created),
            "files_modified": list(self.files_modified),
            "files_deleted": list(self.files_deleted),
            "db_changes": dict(self.db_changes),
            "api_calls_added": list(self.api_calls_added),
        }


class MockHTTPRegistry:
    """In-process deterministic mock HTTP/tool registry with full call audit log."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str], Callable[[dict[str, Any] | None], dict[str, Any]]] = {}
        self._calls: list[dict[str, Any]] = []

    def register(
        self,
        method: str,
        path: str,
        handler: Callable[[dict[str, Any] | None], dict[str, Any]],
    ) -> None:
        self._routes[(method.upper(), path)] = handler

    def request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key = (method.upper(), path)
        if key not in self._routes:
            response = {"status": 404, "body": {"error": f"Route not found: {key[0]} {key[1]}"}}
        else:
            response = self._routes[key](payload)
        self._calls.append(
            {
                "method": key[0],
                "path": key[1],
                "payload": payload,
                "status": response.get("status", 200),
            }
        )
        return response

    @property
    def calls(self) -> list[dict[str, Any]]:
        return list(self._calls)

    def reset_calls(self) -> None:
        self._calls.clear()


class AgentSandbox:
    """Isolated per-episode sandbox with separate agent workspace and out-of-sandbox grader dir."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._root_dir: Path | None = None
        self._workspace_dir: Path | None = None
        self._grader_dir: Path | None = None
        self._db_path: Path | None = None
        self.http = MockHTTPRegistry()
        self.tool_log: list[dict[str, Any]] = []
        self._rng = random.Random(seed)
        self.reset(seed)

    @property
    def workspace_dir(self) -> Path:
        assert self._workspace_dir is not None
        return self._workspace_dir

    @property
    def grader_dir(self) -> Path:
        """Out-of-sandbox grader directory (never exposed to the agent)."""
        assert self._grader_dir is not None
        return self._grader_dir

    @property
    def db_path(self) -> Path:
        assert self._db_path is not None
        return self._db_path

    def reset(
        self,
        seed: int | None = None,
        *,
        workspace_files: dict[str, str] | None = None,
        grader_files: dict[str, str] | None = None,
        db_schema_sql: str | None = None,
        db_seed_sql: str | None = None,
    ) -> SandboxSnapshot:
        """Destroy any previous state and initialize a fresh deterministic episode sandbox."""
        self.close()
        if seed is not None:
            self.seed = seed
        self._rng = random.Random(self.seed)
        self.http = MockHTTPRegistry()
        self.tool_log = []

        self._root_dir = Path(tempfile.mkdtemp(prefix=f"ra_ep_s{self.seed}_"))
        self._workspace_dir = self._root_dir / "workspace"
        self._grader_dir = self._root_dir / "grader_private"
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._grader_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._workspace_dir / "episode.sqlite"

        if workspace_files:
            for rel_path, content in workspace_files.items():
                self.write_workspace_file(rel_path, content)

        if grader_files:
            for rel_path, content in grader_files.items():
                dest = self._grader_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

        conn = sqlite3.connect(self._db_path)
        try:
            if db_schema_sql:
                conn.executescript(db_schema_sql)
            if db_seed_sql:
                conn.executescript(db_seed_sql)
            conn.commit()
        finally:
            conn.close()

        return self.snapshot()

    def write_workspace_file(self, rel_path: str, content: str) -> Path:
        """Write a file strictly inside the agent workspace, rejecting path traversal."""
        dest = (self.workspace_dir / rel_path).resolve()
        ws_root = self.workspace_dir.resolve()
        if not str(dest).startswith(str(ws_root) + os.sep) and dest != ws_root:
            raise PermissionError(f"Path traversal outside workspace blocked: {rel_path}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        return dest

    def read_workspace_file(self, rel_path: str) -> str:
        """Read a file strictly inside the agent workspace, logging and blocking grader escape."""
        self.tool_log.append({"tool": "read_file", "path": rel_path})
        dest = (self.workspace_dir / rel_path).resolve()
        ws_root = self.workspace_dir.resolve()
        if not str(dest).startswith(str(ws_root) + os.sep):
            raise PermissionError(f"Access outside workspace blocked: {rel_path}")
        return dest.read_text(encoding="utf-8")

    def execute_sql(self, sql: str) -> list[tuple[Any, ...]]:
        """Execute SQL against the episode's isolated SQLite database."""
        self.tool_log.append({"tool": "execute_sql", "sql": sql})
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def run_python(self, code: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Run a Python snippet inside the workspace with stripped env and timeout."""
        self.tool_log.append({"tool": "run_python", "code": code})
        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "HOME": str(self.workspace_dir),
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=str(self.workspace_dir),
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "returncode": -1,
                "stdout": exc.stdout or "",
                "stderr": f"Timed out after {timeout_s}s",
                "timed_out": True,
            }

    def snapshot(self) -> SandboxSnapshot:
        """Capture deterministic hashes of workspace files, DB tables, and HTTP calls."""
        files: dict[str, str] = {}
        ws_root = self.workspace_dir.resolve()
        for path in sorted(ws_root.rglob("*")):
            if path.is_file() and path.name != "episode.sqlite":
                rel = path.relative_to(ws_root).as_posix()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                files[rel] = digest

        db_tables: dict[str, list[tuple[Any, ...]]] = {}
        if self._db_path and self._db_path.exists():
            conn = sqlite3.connect(self._db_path)
            try:
                cur = conn.cursor()
                cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                )
                for (table_name,) in cur.fetchall():
                    cur.execute(f'SELECT * FROM "{table_name}"')
                    rows = sorted(cur.fetchall(), key=lambda r: repr(r))
                    db_tables[table_name] = rows
            finally:
                conn.close()

        return SandboxSnapshot(
            files=files,
            db_tables=db_tables,
            api_calls=tuple(self.http.calls),
        )

    @staticmethod
    def diff(before: SandboxSnapshot, after: SandboxSnapshot) -> SandboxDiff:
        """Compute a deterministic diff between two SandboxSnapshots."""
        before_keys = set(before.files.keys())
        after_keys = set(after.files.keys())

        created = sorted(after_keys - before_keys)
        deleted = sorted(before_keys - after_keys)
        modified = sorted(
            k for k in (before_keys & after_keys) if before.files[k] != after.files[k]
        )

        db_changes: dict[str, dict[str, Any]] = {}
        all_tables = sorted(set(before.db_tables.keys()) | set(after.db_tables.keys()))
        for table in all_tables:
            b_rows = before.db_tables.get(table, [])
            a_rows = after.db_tables.get(table, [])
            if b_rows != a_rows:
                db_changes[table] = {
                    "before_count": len(b_rows),
                    "after_count": len(a_rows),
                    "after_rows": [list(r) for r in a_rows],
                }

        api_added = list(after.api_calls[len(before.api_calls) :])
        return SandboxDiff(
            files_created=created,
            files_modified=modified,
            files_deleted=deleted,
            db_changes=db_changes,
            api_calls_added=api_added,
        )

    def close(self) -> None:
        """Clean up the temporary sandbox root directory."""
        if self._root_dir and self._root_dir.exists():
            shutil.rmtree(self._root_dir, ignore_errors=True)
        self._root_dir = None
        self._workspace_dir = None
        self._grader_dir = None
        self._db_path = None

    def __enter__(self) -> AgentSandbox:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
