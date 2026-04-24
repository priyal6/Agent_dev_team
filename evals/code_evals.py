"""
code_evals.py — Deterministic eval functions for generated source code.

Each function returns an EvalResult:
  { "passed": bool, "failures": [list of specific failure strings] }

Functions operate on state dicts directly so they can be called
from eval nodes in the pipeline without extra wiring.
"""

import ast
import re
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ai-dev-team"))

from tools.code_executor import run_tests, install_requirements


def eval_syntax(files: dict[str, str]) -> dict:
    """
    Parse every .py file in-memory with ast.parse.
    Binary per file — either valid Python or it isn't.
    """
    failures = []

    for filename, content in files.items():
        if not filename.endswith(".py"):
            continue
        try:
            ast.parse(content)
        except SyntaxError as e:
            failures.append(f"{filename}: SyntaxError at line {e.lineno} — {e.msg}")

    return {"passed": len(failures) == 0, "failures": failures}


def eval_spec_coverage(architect_state: dict, developer_state: dict) -> dict:
    """
    Check that every endpoint in the architect's spec exists in the generated code.
    Binary per endpoint. Overall passed = all endpoints present.
    """
    endpoints = architect_state.get("architecture", {}).get("endpoints", [])
    if not endpoints:
        return {"passed": True, "failures": [], "note": "No endpoints in architect spec to check"}

    all_code = "\n".join(developer_state.get("files", {}).values())
    found_routes = set(re.findall(r'@(?:app|router)\.\w+\(\s*["\']([^"\']+)["\']', all_code))

    failures = []
    for endpoint in endpoints:
        path = endpoint.get("path") if isinstance(endpoint, dict) else endpoint
        if path and path not in found_routes:
            failures.append(f"Missing endpoint: {path}")

    total = len(endpoints)
    missing = len(failures)
    coverage = (total - missing) / total if total > 0 else 1.0

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "coverage": round(coverage, 2),   # ratio — useful for debugger delta
    }


def eval_test_results(state: dict) -> dict:
    """
    Actually run the QA-generated pytest suite against the developer's code.
    Binary per test. Returns pass rate ratio for delta comparisons.
    """
    req_content = state.get("developer_agent", {}).get("files", {}).get("requirements.txt")
    if req_content:
        install_requirements(req_content)

    result = run_tests()

    if not result.get("success") and "error" in result:
        return {"passed": False, "failures": [result["error"]], "pass_rate": 0.0}

    stdout = result.get("stdout", "")
    failures = _parse_pytest_failures(stdout)
    passed_count, total_count = _parse_pytest_counts(stdout)

    pass_rate = passed_count / total_count if total_count > 0 else 0.0

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "pass_rate": round(pass_rate, 2),   # for debugger delta
        "passed_count": passed_count,
        "total_count": total_count,
    }


# ── Pytest output parsers ─────────────────────────────────────────────────────

def _parse_pytest_failures(stdout: str) -> list[str]:
    failures = []
    for line in stdout.splitlines():
        if line.startswith("FAILED"):
            failures.append(line.strip())
    return failures


def _parse_pytest_counts(stdout: str) -> tuple[int, int]:
    match = re.search(r"(\d+) passed", stdout)
    passed = int(match.group(1)) if match else 0

    match = re.search(r"(\d+) failed", stdout)
    failed = int(match.group(1)) if match else 0

    return passed, passed + failed
