"""Run the EDGEGUARD M0 cube grasp-and-lift experiment.

Attempts a repeatable grasp-and-lift sequence N times and reports measured
results for every attempt (success/failure). No results are fabricated.

Run from the project root with the venv activated:
    python tools/scripts/run_grasp_experiment.py [num_attempts]
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
from robots.so101.grasp_test import run_experiment


def main() -> None:
    num_attempts = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print("=" * 60)
    print("EDGEGUARD M0 — Grasp-and-Lift Experiment")
    print("=" * 60)
    print("Attempts: %d" % num_attempts)
    print()

    result = run_experiment(num_attempts=num_attempts)
    print()
    print(result.summary())


if __name__ == "__main__":
    main()
