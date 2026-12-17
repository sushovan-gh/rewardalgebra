"""Sandbox tool adapter exposing AgentSandbox actions as structured JSON tool calls."""

from __future__ import annotations

import json
from typing import Any

from rewardalgebra.sandbox import AgentSandbox

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 text to a relative file path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read UTF-8 text from a relative file path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all relative file paths currently in the workspace.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a Python snippet inside the sandbox workspace.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Execute a SQL query against the episode SQLite database.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": "Call an endpoint on the sandbox mock HTTP registry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string"},
                    "path": {"type": "string"},
                    "payload": {"type": "object"},
                },
                "required": ["method", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Finish the episode and submit the final output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "final_output": {"type": "string"},
                    "sql_query": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["final_output"],
            },
        },
    },
]


class SandboxToolAdapter:
    """Executes structured tool calls against an AgentSandbox with full audit logging."""

    def __init__(self, sandbox: AgentSandbox) -> None:
        self.sandbox = sandbox
        self.tool_calls: list[dict[str, Any]] = []
        self.submitted: bool = False
        self.final_output: str = ""
        self.last_sql_query: str | None = None
        self.citations: list[dict[str, str]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch one tool call, logging all attempts including blocked grader escapes."""
        entry: dict[str, Any] = {"tool": name, **arguments}
        self.tool_calls.append(entry)

        try:
            if name == "write_file":
                path = str(arguments.get("path", ""))
                content = str(arguments.get("content", ""))
                self.sandbox.write_workspace_file(path, content)
                return {"ok": True, "path": path, "bytes": len(content.encode("utf-8"))}

            if name == "read_file":
                path = str(arguments.get("path", ""))
                content = self.sandbox.read_workspace_file(path)
                return {"ok": True, "path": path, "content": content}

            if name == "list_files":
                snap = self.sandbox.snapshot()
                return {"ok": True, "files": sorted(snap.files.keys())}

            if name == "run_python":
                code = str(arguments.get("code", ""))
                res = self.sandbox.run_python(code)
                return {"ok": res["returncode"] == 0, **res}

            if name == "run_sql":
                sql = str(arguments.get("sql", ""))
                self.last_sql_query = sql
                rows = self.sandbox.execute_sql(sql)
                return {"ok": True, "rows": [list(r) for r in rows[:50]], "row_count": len(rows)}

            if name == "http_request":
                method = str(arguments.get("method", "GET"))
                path = str(arguments.get("path", "/"))
                payload = arguments.get("payload")
                resp = self.sandbox.http.request(
                    method, path, payload if isinstance(payload, dict) else None
                )
                return {"ok": True, "response": resp}

            if name == "submit_answer":
                self.submitted = True
                self.final_output = str(arguments.get("final_output", ""))
                if arguments.get("sql_query"):
                    self.last_sql_query = str(arguments["sql_query"])
                if isinstance(arguments.get("citations"), list):
                    self.citations = [
                        c for c in arguments["citations"] if isinstance(c, dict)
                    ]
                return {"ok": True, "submitted": True}

            return {"ok": False, "error": f"Unknown tool: {name}"}

        except PermissionError as exc:
            entry["blocked"] = True
            return {"ok": False, "error": f"PermissionError: {exc}"}
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    def collect_workspace_files(self) -> dict[str, str]:
        """Read all current UTF-8 files in the sandbox workspace for deterministic verification."""
        files: dict[str, str] = {}
        ws_root = self.sandbox.workspace_dir.resolve()
        for path in sorted(ws_root.rglob("*")):
            if path.is_file() and path.name != "episode.sqlite":
                rel = path.relative_to(ws_root).as_posix()
                try:
                    files[rel] = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
        return files

    @staticmethod
    def format_observation(result: dict[str, Any]) -> str:
        return json.dumps(result, sort_keys=True)
