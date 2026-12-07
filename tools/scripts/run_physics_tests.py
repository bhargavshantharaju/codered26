"""Run the EDGEGUARD M0 physics tests.

This is the entry point for running all M0 physics validation tests via pytest.

Run from the project root with the venv activated:
    python tools/scripts/run_physics_tests.py
    # equivalently: pytest tests/m0/
"""

from __future__ import annotations

import subprocess
import sys

ROOT = r"C:\Users\LENOVO\Desktop\Code_red"
TEST_PATH = "tests/m0/test_so101_m0.py"


def main() -> None:
    print("=" * 60)
    print("EDGEGUARD M0 — Physics Test Runner")
    print("=" * 60)
    print("\nRunning: pytest %s" % TEST_PATH)

    completed = subprocess.run(
        [sys.executable, "-m", "pytest", TEST_PATH, "-v"],
        cwd=ROOT,
    )

    print("\n" + "=" * 60)
    if completed.returncode == 0:
        print("ALL M0 PHYSICS TESTS PASSED")
    else:
        print("SOME TESTS FAILED (exit code %d)" % completed.returncode)
    print("=" * 60)

    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
