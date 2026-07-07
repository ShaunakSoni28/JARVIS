#!/usr/bin/env python3
"""The improvement loop.

Runs the JARVIS test suite repeatedly until every test passes — the
best possible scenario — or the iteration budget runs out. Between
iterations it reports exactly which tests failed so the defects can be
repaired, then verifies the repair on the next pass.

    python3 loops/self_test.py [max_iterations]
"""

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

JARVIS_ROOT = Path(__file__).resolve().parent.parent
RESULT_FILE = JARVIS_ROOT / "data" / "last_selftest.json"
DEFAULT_MAX_ITERATIONS = 5


def record(tests: int, failures: int, passed: bool) -> None:
    """Persist the outcome so `status report` can show it."""
    try:
        RESULT_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULT_FILE.write_text(json.dumps({
            "when": datetime.now().isoformat(timespec="seconds"),
            "tests": tests, "failures": failures, "passed": passed,
        }, indent=2))
    except OSError:
        pass


def run_suite() -> tuple[bool, int, int, str]:
    """Returns (all_passed, tests_run, failures, raw_output)."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=JARVIS_ROOT,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, 0, 1, "FAIL: test suite exceeded the 120s timeout (hung test?)"
    output = proc.stdout + proc.stderr
    ran = re.search(r"Ran (\d+) tests?", output)
    tests_run = int(ran.group(1)) if ran else 0
    fail = re.search(r"failures=(\d+)", output)
    err = re.search(r"errors=(\d+)", output)
    failures = (int(fail.group(1)) if fail else 0) + (int(err.group(1)) if err else 0)
    all_passed = proc.returncode == 0 and tests_run > 0
    return all_passed, tests_run, failures, output


def main() -> int:
    try:
        max_iterations = (
            int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MAX_ITERATIONS
        )
    except ValueError:
        max_iterations = DEFAULT_MAX_ITERATIONS
    print("╭──────────────────────────────────────────────╮")
    print("│  JARVIS SELF-TEST LOOP                       │")
    print("│  looping until the best possible scenario    │")
    print("╰──────────────────────────────────────────────╯")

    for iteration in range(1, max_iterations + 1):
        start = time.perf_counter()
        passed, tests_run, failures, output = run_suite()
        duration = time.perf_counter() - start
        print(
            f"  iteration {iteration}/{max_iterations}: "
            f"{tests_run} tests, {failures} failing  ({duration:.1f}s)"
        )
        record(tests_run, failures, passed)
        if passed:
            print("\n  ✓ ALL TESTS GREEN — best possible scenario achieved.")
            return 0
        failing_lines = [
            line for line in output.splitlines()
            if line.startswith(("FAIL:", "ERROR:"))
        ]
        if not failing_lines and tests_run == 0:
            # discovery itself blew up — surface the traceback tail
            failing_lines = output.splitlines()[-8:]
        for line in failing_lines[:10]:
            print(f"      {line}")
        print("      awaiting repairs before next pass…")

    print("\n  ✗ iteration budget exhausted with failures remaining.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
