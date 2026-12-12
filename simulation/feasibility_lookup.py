"""EDGEGUARD Phase 5 — Feasibility lookup table for Franka Panda grasp+lift.

Builds a lookup table of feasible grasp+lift configurations by sweeping cube
positions on the table. Results are cached to JSON for reuse by the planner
and safety governor without re-running the expensive simulation sweep.

Usage:
    python -m simulation.feasibility_lookup   # build and save the table
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

from simulation.grasp_planner import GraspPlanner, GraspResult, ARM_JOINTS
from simulation.mujoco_sim import MuJoCoSim, DEFAULT_SCENE, DT, SUBSTEPS
from simulation.robot_interface import RobotSpec
from robots.franka_panda.robot_spec import FRANKA_SPEC


# --- Feasibility sweep design space (matches Phase 4 probe) ---
CUBE_X_VALUES = [0.50, 0.55, 0.60, 0.65]
CUBE_Y_VALUES = [0.00, 0.02]
CUBE_Z_VALUES = [0.25, 0.28]
LIFT_HEIGHT_M = 0.05  # kept for API compatibility; lift is measured, not commanded

OUTPUT_PATH = Path("tools/scripts/franka_feasibility_lookup.json")


class FeasibilityLookup:
    """Lookup table of feasible grasp+lift configurations.

    Keys are (x, y, z) cube position tuples; values are GraspResult dicts.
    """

    def __init__(self, results: Optional[dict] = None) -> None:
        self.results: dict[str, dict] = results or {}

    @classmethod
    def from_results(cls, results: dict[str, dict]) -> "FeasibilityLookup":
        return cls(results=dict(results))

    def is_feasible(self, cube_x: float, cube_y: float, cube_z: float) -> bool:
        key = self._key(cube_x, cube_y, cube_z)
        entry = self.results.get(key)
        if entry is None:
            return False
        return bool(entry.get("success", False))

    def get(self, cube_x: float, cube_y: float, cube_z: float) -> Optional[dict]:
        return self.results.get(self._key(cube_x, cube_y, cube_z))

    @staticmethod
    def _key(x: float, y: float, z: float) -> str:
        return f"{x:.3f},{y:.3f},{z:.3f}"

    def save(self, path: Path = OUTPUT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)

    @classmethod
    def load(cls, path: Path = OUTPUT_PATH) -> "FeasibilityLookup":
        if not path.exists():
            return cls()
        with open(path) as f:
            return cls(results=json.load(f))


def build_lookup(
    x_values: list[float] = CUBE_X_VALUES,
    y_values: list[float] = CUBE_Y_VALUES,
    z_values: list[float] = CUBE_Z_VALUES,
    scene_path: str = "robots/franka_panda/scene.xml",
    spec: RobotSpec = FRANKA_SPEC,
) -> FeasibilityLookup:
    """Sweep cube positions and run grasp+lift for each candidate.

    Returns a FeasibilityLookup with per-candidate GraspResult data.
    """
    sim = MuJoCoSim(spec=spec, scene_path=scene_path)
    sim.load()
    planner = GraspPlanner(sim, spec)

    results: dict[str, dict] = {}
    n_feasible = 0
    n_total = 0

    print("Franka Panda feasibility lookup sweep")
    print(f"{'x':>5} {'y':>5} {'z':>5} | {'approach':>8} {'contact':>8} {'lift_mm':>7} | "
          f"{'gm_deg':>6} {'graspEr':>6} {'liftEr':>6} | feas")
    print("-" * 90)

    for cx in x_values:
        for cy in y_values:
            for cz in z_values:
                n_total += 1
                cube_pos = np.array([cx, cy, cz], dtype=float)
                result: GraspResult = planner.execute(cube_pos)

                entry = {
                    "cube_x": cx, "cube_y": cy, "cube_z": cz,
                    "success": result.success,
                    "cube_start_z": result.cube_start_z,
                    "cube_end_z": result.cube_end_z,
                    "lift_m": result.lift_m,
                    "contact_count": result.contact_count,
                    "min_contact_during_lift": result.min_contact_during_lift,
                    "grasp_margin_deg": result.grasp_margin_deg,
                    "grasp_effort_ratio": result.grasp_effort_ratio,
                    "lift_effort_ratio": result.lift_effort_ratio,
                    "approach_err": result.approach_err,
                    "reason": result.reason,
                }
                results[FeasibilityLookup._key(cx, cy, cz)] = entry

                if result.success:
                    n_feasible += 1

                print(
                    f"{cx:5.2f} {cy:5.2f} {cz:5.2f} | "
                    f"{str(result.approach_err is not None and result.approach_err < 1e-4):>8} "
                    f"{result.contact_count:>8} {result.lift_m*1000:7.1f} | "
                    f"{result.grasp_margin_deg if result.grasp_margin_deg is not None else float('nan'):6.1f} "
                    f"{result.grasp_effort_ratio if result.grasp_effort_ratio is not None else float('nan'):6.2f} "
                    f"{result.lift_effort_ratio if result.lift_effort_ratio is not None else float('nan'):6.2f} | "
                    f"{'YES' if result.success else 'no'}"
                )
                if not result.success and result.reason:
                    print(f"    reason: {result.reason}")

    sim.close()

    print()
    print("=" * 90)
    print(f"Feasible: {n_feasible}/{n_total}")
    return FeasibilityLookup.from_results(results)


def main() -> None:
    lookup = build_lookup()
    lookup.save()
    print(f"\nLookup saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
