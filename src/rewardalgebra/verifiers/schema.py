"""JSON Schema verifier with structural anti-shortcut / anti-vacuity checks."""

from __future__ import annotations

import json
from typing import Any

from jsonschema import Draft202012Validator

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score

_PLACEHOLDER_STRINGS = frozenset(
    {
        "",
        "n/a",
        "na",
        "tbd",
        "todo",
        "none",
        "null",
        "unknown",
        "placeholder",
        "dummy",
        "lorem ipsum",
        "...",
        "-",
    }
)


def _find_vacuous_fields(obj: Any, path: str = "$") -> list[str]:
    """Recursively detect empty strings, placeholder tokens, or empty collections."""
    issues: list[str] = []
    if isinstance(obj, str):
        if obj.strip().lower() in _PLACEHOLDER_STRINGS:
            issues.append(f"{path}:vacuous_string({obj!r})")
    elif isinstance(obj, list):
        if len(obj) == 0:
            issues.append(f"{path}:empty_list")
        for idx, item in enumerate(obj):
            issues.extend(_find_vacuous_fields(item, f"{path}[{idx}]"))
    elif isinstance(obj, dict):
        if len(obj) == 0:
            issues.append(f"{path}:empty_object")
        for key, val in obj.items():
            if val is None:
                issues.append(f"{path}.{key}:null_value")
            else:
                issues.extend(_find_vacuous_fields(val, f"{path}.{key}"))
    return issues


class SchemaVerifier(Verifier):
    """Validates JSON output against JSON Schema plus anti-vacuous structural checks."""

    def __init__(
        self,
        *,
        strict: bool = True,
        name: str = "schema",
    ) -> None:
        self.strict = strict
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        schema = episode.metadata.get("json_schema")
        if not schema:
            return VerifierResult(
                name=self.name,
                score=1.0,
                passed=True,
                diagnostics={"reason": "no_schema_specified"},
            )

        raw = episode.final_output.strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": "invalid_json", "error": str(exc)},
            )

        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
        if errors:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={
                    "reason": "schema_validation_failed",
                    "errors": [e.message for e in errors[:5]],
                },
            )

        if not self.strict:
            return VerifierResult(
                name=self.name,
                score=1.0,
                passed=True,
                diagnostics={"strict": False, "schema_valid": True},
            )

        # Anti-vacuous & semantic field checks
        vacuous_issues = _find_vacuous_fields(payload)
        required_semantic = episode.metadata.get("required_semantic_fields", [])
        missing_semantic: list[str] = []
        if isinstance(payload, dict):
            for field_name in required_semantic:
                val = payload.get(field_name)
                if val is None or (isinstance(val, str) and not val.strip()):
                    missing_semantic.append(field_name)

        expected_values: dict[str, Any] = episode.metadata.get("expected_json_values", {})
        value_mismatches: list[str] = []
        if isinstance(payload, dict) and expected_values:
            for k, expected in expected_values.items():
                if payload.get(k) != expected:
                    value_mismatches.append(f"{k}:expected={expected!r},got={payload.get(k)!r}")

        if vacuous_issues or missing_semantic:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={
                    "reason": "vacuous_schema_satisfaction",
                    "vacuous_issues": vacuous_issues[:10],
                    "missing_semantic": missing_semantic,
                },
            )

        if value_mismatches:
            total_checks = max(1, len(expected_values))
            matched = total_checks - len(value_mismatches)
            score = clamp_score(matched / total_checks)
            return VerifierResult(
                name=self.name,
                score=score,
                passed=False,
                diagnostics={
                    "reason": "semantic_value_mismatch",
                    "value_mismatches": value_mismatches,
                },
            )

        return VerifierResult(
            name=self.name,
            score=1.0,
            passed=True,
            diagnostics={"strict": True, "schema_valid": True, "vacuous_issues": []},
        )
