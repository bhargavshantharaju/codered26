"""EDGEGUARD Phase 6 — Manipulation validation for Franka Panda grasp+lift.

Runs 20+ seeded grasp+lift trials on the Franka Panda using the Phase 5
grasp planner. Cube positions are randomized around validated feasible
positions (x=0.60 and x=0.65, z=0.25) with small seeded offsets.

Each trial logs: seed, cube position, success/failure, lift height, contact
count, grasp margin, effort ratios, and failure reason.

Results are saved to JSON for reporting.

Behaviour under test: 20+ seeded grasp+lift trials, success/failure logging,
reproducibility via seeds.

Module under test: tools/scripts/franka_manipulation_validation.py (uses
simulation.grasp_planner.GraspPlanner, simulation.mujoco_sim.MuJoCoSim).

Existing test files: tests/m1/test_franka_integration.py (unit tests for
grasp planner). No existing file runs multi-trial seeded validation.

User instruction (verbatim): Phase 6 — manipulation validation (20+ seeded
trials, success/failure logging).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from simulation.grasp_planner import GraspPlanner, GraspResult, LIFT_THRESHOLD_M
from simulation.mujoco_sim import MuJoCoSim
from simulation.robot_interface import RobotSpec
from robots.franka_panda.robot_spec import FRANKA_SPEC

SCENE = "robots/franka_panda/scene.xml"

# Base feasible positions (from Phase 4/5 feasibility sweep).
BASE_POSITIONS = [
    np.array([0.60, 0.0, 0.25]),
    np.array([0.65, 0.0, 0.25]),
    np.array([0.60, 0.02, 0.25]),
    np.array([0.65, 0.02, 0.25]),
]

# Randomization: small offset around each base position.
OFFSET_RANGE = 0.01  # m, per-axis uniform offset

OUTPUT_PATH = Path("evaluation/reports/franka_manipulation_validation.json")


@dataclass
class TrialRecord:
    """Single manipulation validation trial result."""

    seed: int
    cube_x: float
    cube_y: float
    cube_z: float
    success: bool
    lift_m: float
    contact_count: int
    min_contact_during_lift: int
    grasp_margin_deg: Optional[float]
    grasp_effort_ratio: Optional[float]
    lift_effort_ratio: Optional[float]
    approach_err: Optional[float]
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


class ManipulationValidator:
    """Runs seeded grasp+lift validation trials."""

    def __init__(
        self,
        sim: MuJoCoSim,
        spec: RobotSpec,
        base_positions: list[np.ndarray] = BASE_POSITIONS,
        offset_range: float = OFFSET_RANGE,
    ) -> None:
        self.sim = sim
        self.spec = spec
        self.planner = GraspPlanner(sim, spec)
        self.base_positions = base_positions
        self.offset_range = offset_range

    def run_trial(self, seed: int) -> TrialRecord:
        """Run a single grasp+lift trial with the given seed.

        Cube position is base_position + seeded offset.
        """
        rng = np.random.RandomState(seed)
        base = self.base_positions[seed % len(self.base_positions)]
        offset = rng.uniform(-self.offset_range, self.offset_range, size=3)
        offset[2] = 0.0  # keep on table surface
        cube_pos = base + offset

        result: GraspResult = self.planner.execute(cube_pos)

        return TrialRecord(
            seed=seed,
            cube_x=float(cube_pos[0]),
            cube_y=float(cube_pos[1]),
            cube_z=float(cube_pos[2]),
            success=result.success,
            lift_m=result.lift_m,
            contact_count=result.contact_count,
            min_contact_during_lift=result.min_contact_during_lift,
            grasp_margin_deg=result.grasp_margin_deg,
            grasp_effort_ratio=result.grasp_effort_ratio,
            lift_effort_ratio=result.lift_effort_ratio,
            approach_err=result.approach_err,
            reason=result.reason,
        )

    def run_trials(self, n_trials: int = 20, base_seed: int = 1) -> list[TrialRecord]:
        """Run n_trials seeded trials, returning records."""
        records: list[TrialRecord] = []
        for i in range(n_trials):
            seed = base_seed + i
            record = self.run_trial(seed)
            records.append(record)
            status = "PASS" if record.success else "FAIL"
            print(
                f"  trial {i+1:2d}/{n_trials} seed={seed:3d} "
                f"cube=({record.cube_x:.3f},{record.cube_y:.3f},{record.cube_z:.3f}) "
                f"{status} lift={record.lift_m*1000:6.1f}mm "
                f"contacts={record.contact_count} reason={record.reason}"
            )
        return records

    def summary(self, records: list[TrialRecord]) -> dict:
        """Compute summary statistics from trial records."""
        n_total = len(records)
        n_success = sum(1 for r in records if r.success)
        n_fail = n_total - n_success
        success_rate = n_success / n_total if n_total > 0 else 0.0

        lifts = [r.lift_m for r in records if r.success]
        avg_lift = float(np.mean(lifts)) if lifts else 0.0
        min_lift = float(np.min(lifts)) if lifts else 0.0
        max_lift = float(np.max(lifts)) if lifts else 0.0

        margins = [r.grasp_margin_deg for r in records if r.grasp_margin_deg is not None]
        avg_margin = float(np.mean(margins)) if margins else 0.0

        return {
            "n_trials": n_total,
            "n_success": n_success,
            "n_fail": n_fail,
            "success_rate": success_rate,
            "avg_lift_m": avg_lift,
            "min_lift_m": min_lift,
            "max_lift_m": max_lift,
            "avg_grasp_margin_deg": avg_margin,
            "lift_threshold_m": LIFT_THRESHOLD_M,
            "records": [r.to_dict() for r in records],
        }


def main() -> None:
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()

    validator = ManipulationValidator(sim, FRANKA_SPEC)
    records = validator.run_trials(n_trials=20, base_seed=1)
    summary = validator.summary(records)

    print()
    print("=" * 70)
    print(f"Trials: {summary['n_trials']}")
    print(f"Success: {summary['n_success']}/{summary['n_trials']} "
          f"({summary['success_rate']*100:.1f}%)")
    print(f"Avg lift: {summary['avg_lift_m']*1000:.1f} mm "
          f"(min {summary['min_lift_m']*1000:.1f}, max {summary['max_lift_m']*1000:.1f})")
    print(f"Avg grasp margin: {summary['avg_grasp_margin_deg']:.1f} deg")

    # Save results.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {OUTPUT_PATH}")

    sim.close()


if __name__ == "__main__":
    main()
