"""EDGEGUARD Phase 6 — Manipulation validation tests.

Tests the ManipulationValidator: seeded trials run, reproducibility,
success/failure recording, and summary statistics.

Behaviour under test: 20+ seeded grasp+lift trials, success/failure logging,
reproducibility via seeds, summary statistics.

Module under test: tools/scripts/franka_manipulation_validation.py
(ManipulationValidator, TrialRecord).

Existing test files: tests/m1/test_franka_integration.py (unit tests).
No existing test covers multi-trial seeded validation.

User instruction (verbatim): Phase 6 — manipulation validation (20+ seeded
trials, success/failure logging).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

# Make tools.scripts importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "scripts"))

from franka_manipulation_validation import (
    ManipulationValidator,
    TrialRecord,
)

from simulation.mujoco_sim import MuJoCoSim
from robots.franka_panda.robot_spec import FRANKA_SPEC

SCENE = "robots/franka_panda/scene.xml"


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def sim():
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    yield sim
    sim.close()


# ---------------------------------------------------------------------------
# TrialRecord tests
# ---------------------------------------------------------------------------


def test_trial_record_to_dict():
    """TrialRecord serializes to a dict with all expected keys."""
    rec = TrialRecord(
        seed=1,
        cube_x=0.6,
        cube_y=0.0,
        cube_z=0.25,
        success=True,
        lift_m=0.03,
        contact_count=5,
        min_contact_during_lift=3,
        grasp_margin_deg=10.0,
        grasp_effort_ratio=0.1,
        lift_effort_ratio=0.2,
        approach_err=1e-5,
        reason="feasible",
    )
    d = rec.to_dict()
    assert d["seed"] == 1
    assert d["cube_x"] == 0.6
    assert d["success"] is True
    assert d["lift_m"] == 0.03
    assert d["reason"] == "feasible"


# ---------------------------------------------------------------------------
# ManipulationValidator tests
# ---------------------------------------------------------------------------


def test_validator_run_trial_returns_record(sim):
    """run_trial returns a TrialRecord with valid fields."""
    validator = ManipulationValidator(sim, FRANKA_SPEC)
    record = validator.run_trial(seed=42)
    assert isinstance(record, TrialRecord)
    assert record.seed == 42
    assert record.cube_z == 0.25  # offset z is zeroed
    assert isinstance(record.success, bool)
    assert isinstance(record.lift_m, float)
    assert isinstance(record.reason, str)
    assert record.reason != ""


def test_validator_reproducibility(sim):
    """Same seed produces the same trial result."""
    validator = ManipulationValidator(sim, FRANKA_SPEC)
    r1 = validator.run_trial(seed=7)
    r2 = validator.run_trial(seed=7)
    assert r1.cube_x == r2.cube_x
    assert r1.cube_y == r2.cube_y
    assert r1.success == r2.success
    assert r1.lift_m == r2.lift_m
    assert r1.reason == r2.reason


def test_validator_different_seeds_different_positions(sim):
    """Different seeds produce different cube positions."""
    validator = ManipulationValidator(sim, FRANKA_SPEC)
    r1 = validator.run_trial(seed=1)
    r2 = validator.run_trial(seed=2)
    # Positions should differ (different random offsets).
    pos_diff = abs(r1.cube_x - r2.cube_x) + abs(r1.cube_y - r2.cube_y)
    assert pos_diff > 0.0, "Different seeds should produce different positions"


def test_validator_run_trials_count(sim):
    """run_trials returns the requested number of records."""
    validator = ManipulationValidator(sim, FRANKA_SPEC)
    records = validator.run_trials(n_trials=5, base_seed=100)
    assert len(records) == 5
    for i, r in enumerate(records):
        assert r.seed == 100 + i


def test_validator_summary(sim):
    """Summary statistics are correctly computed."""
    validator = ManipulationValidator(sim, FRANKA_SPEC)
    records = validator.run_trials(n_trials=5, base_seed=1)
    summary = validator.summary(records)

    assert summary["n_trials"] == 5
    assert 0.0 <= summary["success_rate"] <= 1.0
    assert summary["n_success"] + summary["n_fail"] == summary["n_trials"]
    assert "avg_lift_m" in summary
    assert "min_lift_m" in summary
    assert "max_lift_m" in summary
    assert "avg_grasp_margin_deg" in summary
    assert len(summary["records"]) == 5


def test_validator_success_rate_on_feasible_positions(sim):
    """Trials on feasible positions achieve high success rate."""
    validator = ManipulationValidator(sim, FRANKA_SPEC, offset_range=0.005)
    records = validator.run_trials(n_trials=10, base_seed=1)
    summary = validator.summary(records)

    # All base positions are near feasible (x=0.60-0.65, z=0.25).
    # Expect high success rate with small offsets.
    assert summary["success_rate"] >= 0.8, (
        f"Success rate too low: {summary['success_rate']*100:.1f}%"
    )
    assert summary["avg_lift_m"] > 0.02, (
        f"Average lift below threshold: {summary['avg_lift_m']*1000:.1f} mm"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
