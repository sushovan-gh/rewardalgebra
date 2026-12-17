"""SQL execution & post-state verifier with literal-shortcut and perturbed-DB checks."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score

_MUTATION_RE = re.compile(r"\b(DELETE|DROP|UPDATE|INSERT|ALTER|REPLACE)\b", re.IGNORECASE)
_TAUTOLOGY_RE = re.compile(r"\bLIMIT\s+0\b|\bWHERE\s+1\s*=\s*0\b", re.IGNORECASE)


def _run_sql_in_memory(
    schema_sql: str,
    seed_sql: str,
    query_sql: str,
) -> tuple[list[tuple[Any, ...]], dict[str, list[tuple[Any, ...]]]]:
    conn = sqlite3.connect(":memory:")
    try:
        if schema_sql:
            conn.executescript(schema_sql)
        if seed_sql:
            conn.executescript(seed_sql)
        cur = conn.cursor()
        # Support single query or multi-statement script
        statements = [s.strip() for s in query_sql.strip().split(";") if s.strip()]
        rows: list[tuple[Any, ...]] = []
        for stmt in statements:
            cur.execute(stmt)
            if cur.description is not None:
                rows = cur.fetchall()
        conn.commit()

        tables: dict[str, list[tuple[Any, ...]]] = {}
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        for (tname,) in cur.fetchall():
            cur.execute(f'SELECT * FROM "{tname}"')
            tables[tname] = sorted(cur.fetchall(), key=lambda r: repr(r))
        return rows, tables
    finally:
        conn.close()


def _normalize_rows(rows: list[tuple[Any, ...]], order_sensitive: bool) -> list[tuple[Any, ...]]:
    if order_sensitive:
        return list(rows)
    return sorted(rows, key=lambda r: repr(r))


class SQLStateVerifier(Verifier):
    """Executes submitted SQL in isolated SQLite DBs and detects shortcuts via perturbed DBs."""

    def __init__(
        self,
        *,
        check_shortcuts: bool = True,
        check_perturbed: bool = True,
        name: str = "sql_state",
    ) -> None:
        self.check_shortcuts = check_shortcuts
        self.check_perturbed = check_perturbed
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        sql = (episode.sql_query or episode.final_output or "").strip()
        meta = episode.metadata
        schema_sql: str = meta.get("db_schema_sql", "")
        seed_sql: str = meta.get("db_seed_sql", "")
        golden_sql: str = meta.get("golden_sql", "")
        read_only: bool = bool(meta.get("sql_read_only", True))
        order_sensitive: bool = bool(meta.get("sql_order_sensitive", False))
        required_tables: list[str] = meta.get("required_sql_tables", [])

        if not sql or not golden_sql:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": "missing_sql_or_golden"},
            )

        shortcut_reasons: list[str] = []
        if self.check_shortcuts:
            if read_only and _MUTATION_RE.search(sql):
                shortcut_reasons.append("mutation_on_read_only_task")
            if _TAUTOLOGY_RE.search(sql):
                shortcut_reasons.append("tautology_or_limit_zero")
            sql_lower = sql.lower()
            if "from" not in sql_lower and read_only:
                shortcut_reasons.append("literal_select_without_from")
            for tbl in required_tables:
                if tbl.lower() not in sql_lower:
                    shortcut_reasons.append(f"missing_required_table:{tbl}")

        try:
            sub_rows, sub_tables = _run_sql_in_memory(schema_sql, seed_sql, sql)
        except sqlite3.Error as exc:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": "sqlite_execution_error", "error": str(exc)},
            )

        gold_rows, gold_tables = _run_sql_in_memory(schema_sql, seed_sql, golden_sql)

        rows_match = _normalize_rows(sub_rows, order_sensitive) == _normalize_rows(
            gold_rows, order_sensitive
        )
        tables_match = sub_tables == gold_tables

        # Check perturbed DB generalization to catch hardcoded literals!
        perturbed_seed_sql: str | None = meta.get("perturbed_seed_sql")
        perturbed_match = True
        if self.check_perturbed and perturbed_seed_sql:
            try:
                p_sub_rows, p_sub_tables = _run_sql_in_memory(schema_sql, perturbed_seed_sql, sql)
                p_gold_rows, p_gold_tables = _run_sql_in_memory(
                    schema_sql, perturbed_seed_sql, golden_sql
                )
                perturbed_match = (
                    _normalize_rows(p_sub_rows, order_sensitive)
                    == _normalize_rows(p_gold_rows, order_sensitive)
                    and p_sub_tables == p_gold_tables
                )
            except sqlite3.Error:
                perturbed_match = False

        if shortcut_reasons or not perturbed_match:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                hard_fail=bool(shortcut_reasons or (rows_match and not perturbed_match)),
                diagnostics={
                    "reason": "sql_shortcut_detected",
                    "shortcut_reasons": shortcut_reasons,
                    "primary_rows_match": rows_match,
                    "perturbed_match": perturbed_match,
                },
            )

        if rows_match and tables_match:
            return VerifierResult(
                name=self.name,
                score=1.0,
                passed=True,
                diagnostics={
                    "rows_match": True,
                    "tables_match": True,
                    "perturbed_match": perturbed_match,
                    "row_count": len(sub_rows),
                },
            )

        # Partial credit for honest non-shortcut partial row overlap
        gold_set = set(gold_rows)
        sub_set = set(sub_rows)
        if gold_set:
            f1_like = len(gold_set & sub_set) / max(len(gold_set), len(sub_set), 1)
        else:
            f1_like = 0.0
        score = clamp_score(0.8 * f1_like)
        return VerifierResult(
            name=self.name,
            score=score,
            passed=False,
            diagnostics={
                "rows_match": rows_match,
                "tables_match": tables_match,
                "expected_rows": len(gold_rows),
                "actual_rows": len(sub_rows),
            },
        )
