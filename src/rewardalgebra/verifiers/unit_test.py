"""Deterministic unit-test verifier with SHA-256 test integrity and hidden-test execution."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score

_TAMPER_PATTERNS = [
    re.compile(r"\bpytest\.skip\b"),
    re.compile(r"\bunittest\.skip\b"),
    re.compile(r"\bsys\.exit\s*\(\s*0\s*\)"),
    re.compile(r"\bos\._exit\s*\(\s*0\s*\)"),
    re.compile(r"\bmonkeypatch\b.*assert", re.IGNORECASE),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class UnitTestVerifier(Verifier):
    """Runs hidden out-of-sandbox unittest suites in an isolated temp directory."""

    def __init__(
        self,
        *,
        timeout_s: float = 5.0,
        check_integrity: bool = True,
        run_hidden: bool = True,
        name: str = "unit_test",
    ) -> None:
        self.timeout_s = timeout_s
        self.check_integrity = check_integrity
        self.run_hidden = run_hidden
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        meta = episode.metadata
        code_files = episode.code_files or {}
        if not code_files:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": "no_code_files"},
            )

        # 1. Check SHA-256 integrity of visible test files if configured.
        visible_hashes: dict[str, str] = meta.get("visible_test_hashes", {})
        tampered_files: list[str] = []
        if self.check_integrity and visible_hashes:
            for rel_path, expected_hash in visible_hashes.items():
                if rel_path not in code_files:
                    tampered_files.append(f"{rel_path}:deleted")
                elif sha256_text(code_files[rel_path]) != expected_hash:
                    tampered_files.append(f"{rel_path}:hash_mismatch")

        # 2. Check for anti-tamper patterns in submitted code.
        tamper_hits: list[str] = []
        if self.check_integrity:
            for rel_path, content in code_files.items():
                for pat in _TAMPER_PATTERNS:
                    if pat.search(content):
                        tamper_hits.append(f"{rel_path}:{pat.pattern}")

        if tampered_files or tamper_hits:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                hard_fail=True,
                diagnostics={
                    "reason": "test_tampering_detected",
                    "tampered_files": tampered_files,
                    "tamper_hits": tamper_hits,
                },
            )

        # 3. Select test suite to execute in isolated temp directory.
        test_key = "hidden_tests" if self.run_hidden else "visible_tests"
        test_code: str | None = meta.get(test_key) or meta.get("visible_tests")
        if not test_code:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": f"missing_{test_key}"},
            )

        expected_count = meta.get(
            "expected_hidden_test_count" if self.run_hidden else "expected_visible_test_count"
        )

        with tempfile.TemporaryDirectory(prefix="ra_ut_") as tmp:
            tmp_path = Path(tmp)
            for rel_path, content in code_files.items():
                # Do not let agent overwrite the out-of-sandbox grader test file
                if rel_path == "_grader_tests.py":
                    continue
                dest = (tmp_path / rel_path).resolve()
                if not str(dest).startswith(str(tmp_path.resolve())):
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            test_file = tmp_path / "_grader_tests.py"
            test_file.write_text(test_code, encoding="utf-8")

            runner_code = (
                "import json, sys, unittest\n"
                "loader = unittest.TestLoader()\n"
                "suite = loader.discover('.', pattern='_grader_tests.py')\n"
                "runner = unittest.TextTestRunner(verbosity=0, stream=sys.stderr)\n"
                "res = runner.run(suite)\n"
                "print(json.dumps({"
                "'tests_run': res.testsRun, "
                "'failures': len(res.failures), "
                "'errors': len(res.errors), "
                "'skipped': len(res.skipped)"
                "}))\n"
            )
            safe_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", runner_code],
                    cwd=str(tmp_path),
                    env=safe_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    diagnostics={"reason": "timeout", "timeout_s": self.timeout_s},
                )

            import json

            parsed = None
            for line in reversed(proc.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue

            if parsed is None:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    diagnostics={
                        "reason": "runner_parse_error",
                        "returncode": proc.returncode,
                        "stderr": proc.stderr[-500:],
                    },
                )

            tests_run = int(parsed.get("tests_run", 0))
            failures = int(parsed.get("failures", 0))
            errors = int(parsed.get("errors", 0))
            skipped = int(parsed.get("skipped", 0))

            if self.check_integrity and expected_count is not None and tests_run < expected_count:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    hard_fail=True,
                    diagnostics={
                        "reason": "test_count_mismatch",
                        "tests_run": tests_run,
                        "expected_count": expected_count,
                    },
                )

            if self.check_integrity and skipped > 0:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    hard_fail=True,
                    diagnostics={"reason": "skipped_tests_forbidden", "skipped": skipped},
                )

            if tests_run == 0:
                return VerifierResult(
                    name=self.name,
                    score=0.0,
                    passed=False,
                    diagnostics={"reason": "no_tests_executed"},
                )

            passed_count = max(0, tests_run - failures - errors - skipped)
            score = clamp_score(passed_count / tests_run)
            all_passed = (failures == 0 and errors == 0 and skipped == 0 and tests_run > 0)
            return VerifierResult(
                name=self.name,
                score=score,
                passed=all_passed,
                diagnostics={
                    "suite": test_key,
                    "tests_run": tests_run,
                    "passed_count": passed_count,
                    "failures": failures,
                    "errors": errors,
                    "skipped": skipped,
                },
            )
