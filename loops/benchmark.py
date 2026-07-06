#!/usr/bin/env python3
"""The performance loop.

Measures the metrics that matter — cold boot, intent classification,
offline dispatch — against hard targets, looping until every one is
met (the best possible scenario) or the budget runs out.

    python3 loops/benchmark.py [max_iterations]
"""

import statistics
import subprocess
import sys
import time
from pathlib import Path

JARVIS_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(JARVIS_ROOT))

TARGETS = {
    "cold boot (s)": 1.50,
    "classify (ms)": 0.20,
    "offline dispatch (ms)": 30.0,
}
DEFAULT_MAX_ITERATIONS = 3

_BOOT_CODE = (
    "import time; t = time.perf_counter(); "
    "import sys; sys.path.insert(0, '.'); "
    "from core.orchestrator import Orchestrator; Orchestrator(); "
    "print(time.perf_counter() - t)"
)


def measure_cold_boot() -> float:
    proc = subprocess.run(
        [sys.executable, "-c", _BOOT_CODE],
        cwd=JARVIS_ROOT, capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"cold-boot probe failed:\n{proc.stderr.strip()[-500:]}"
        )
    return float(proc.stdout.strip().splitlines()[-1])


def measure_hot_paths() -> tuple[float, float]:
    from core.orchestrator import Orchestrator
    orch = Orchestrator()

    queries = [
        "what time is it", "weather in tokyo", "who is nikola tesla",
        "ponder existence", "calculate 2+2", "status report",
        "look at me", "remember that x", "voice on", "help",
    ]
    t0 = time.perf_counter()
    n = 0
    for _ in range(200):
        for q in queries:
            orch.classify(q)
            n += 1
    classify_ms = (time.perf_counter() - t0) / n * 1000

    latencies = []
    for _ in range(50):  # offline-only intents: no network, no LLM
        for q in ("calculate 21 * 2", "what time is it", "help"):
            t = time.perf_counter()
            orch.dispatch(q)
            latencies.append((time.perf_counter() - t) * 1000)
    return classify_ms, statistics.median(latencies)


def main() -> int:
    try:
        max_iterations = (
            int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MAX_ITERATIONS
        )
    except ValueError:
        max_iterations = DEFAULT_MAX_ITERATIONS
    print("╭──────────────────────────────────────────────╮")
    print("│  JARVIS PERFORMANCE LOOP                     │")
    print("│  looping until every target is met           │")
    print("╰──────────────────────────────────────────────╯")

    for iteration in range(1, max_iterations + 1):
        boot = measure_cold_boot()
        classify_ms, dispatch_ms = measure_hot_paths()
        results = {
            "cold boot (s)": boot,
            "classify (ms)": classify_ms,
            "offline dispatch (ms)": dispatch_ms,
        }
        print(f"  iteration {iteration}/{max_iterations}:")
        all_met = True
        for metric, value in results.items():
            target = TARGETS[metric]
            met = value <= target
            all_met &= met
            mark = "✓" if met else "✗"
            print(f"    {mark} {metric:<22} {value:8.3f}   (target ≤ {target})")
        if all_met:
            print("\n  ✓ ALL TARGETS MET — best possible scenario achieved.")
            return 0
        print("      below target — optimize and loop again…")

    print("\n  ✗ iteration budget exhausted with targets unmet.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
