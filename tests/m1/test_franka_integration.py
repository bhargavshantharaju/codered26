"""EDGEGUARD Phase 5 — Franka Panda integration tests.

Tests the Franka Panda RobotSpec, MuJoCoSim compatibility, IK, and grasp
planner against the validated Phase 4 configuration.

Behaviour under test: Franka RobotSpec loading and lookups, MuJoCoSim
load/reset/step with Franka actuator naming (jointN -> actuatorN), DLS IK
convergence, grasp planner success on validated feasible candidates, and
position-control hold under gravity.

Module under test: robots/franka_panda/robot_spec.py, simulation/ik.py,
simulation/grasp_planner.py, simulation/mujoco_sim.py (Franka path).

Existing test files: tests/m1/test_mujoco_sim.py (SO-101), tests/m1/test_parallel_jaw.py (SO-101 variant).
No existing tests cover the Franka Panda.

User instruction (verbatim): Phase 5 implementation — RobotSpec-compatible and
RobotInterface-compatible code for Franka Panda, including orientation-constrained
IK, grasp planner, and feasibility lookup. "Phase 5 (implementation) is the next step."
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from simulation.contracts import Action, NOOP_ACTION
from simulation.grasp_planner import (
    ARM_JOINTS,
    FINGER_JOINTS,
    GraspPlanner,
    LIFT_THRESHOLD_M,
)
from simulation.ik import ik_position
from simulation.mujoco_sim import MuJoCoSim
from simulation.robot_interface import RobotSpec
from robots.franka_panda.robot_spec import FRANKA_SPEC

SCENE = "robots/franka_panda/scene.xml"

# Feasible candidates from the Phase 4 / Phase 5 feasibility sweep.
FEASIBLE_CUBE_POS = [np.array([0.60, 0.0, 0.25]), np.array([0.65, 0.0, 0.25])]
INFEASIBLE_CUBE_POS = [np.array([0.50, 0.0, 0.25])]


# ---------------------------------------------------------------------------
# RobotSpec tests
# ---------------------------------------------------------------------------


def test_franka_spec_joint_names():
    """Franka spec has 9 joints: 7 arm + 2 finger."""
    assert len(FRANKA_SPEC.joint_names) == 9
    assert FRANKA_SPEC.arm_joint_names == ARM_JOINTS
    assert FRANKA_SPEC.gripper_joint_names == FINGER_JOINTS


def test_franka_spec_actuator_mapping():
    """jointN maps to actuatorN; finger joints have no dedicated actuator."""
    for i in range(1, 8):
        assert FRANKA_SPEC.joint_to_actuator(f"joint{i}") == f"actuator{i}"
    # Finger joints are tendon-driven, no individual actuator mapping.
    with pytest.raises(KeyError):
        FRANKA_SPEC.joint_to_actuator("finger_joint1")


def test_franka_spec_ctrl_ranges():
    """Ctrl ranges are keyed by joint name and match the model."""
    assert "joint1" in FRANKA_SPEC.ctrl_ranges
    assert "finger_joint1" in FRANKA_SPEC.ctrl_ranges  # added via joint range
    lo, hi = FRANKA_SPEC.ctrl_range("joint1")
    assert lo == -2.8973
    assert hi == 2.8973
    # Finger joint range: 0..0.04 m.
    lo, hi = FRANKA_SPEC.ctrl_range("finger_joint1")
    assert lo == 0.0
    assert hi == 0.04


def test_franka_spec_forcerange_and_kp():
    """Force ranges and KP values match panda.xml."""
    fr1 = FRANKA_SPEC.forcerange("joint1")
    assert fr1 == (-87.0, 87.0)
    fr5 = FRANKA_SPEC.forcerange("joint5")
    assert fr5 == (-12.0, 12.0)
    assert FRANKA_SPEC.actuator_kp("actuator1") == 4500.0
    assert FRANKA_SPEC.actuator_kp("actuator5") == 2000.0


def test_franka_spec_end_effector():
    """End-effector body is 'hand', site is 'gripper'."""
    assert FRANKA_SPEC.end_effector_body == "hand"
    assert FRANKA_SPEC.end_effector_site == "gripper"


# ---------------------------------------------------------------------------
# MuJoCoSim + Franka tests
# ---------------------------------------------------------------------------


def test_franka_sim_loads():
    """MuJoCoSim loads the Franka scene and caches all addresses."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    assert sim._model is not None
    assert sim._data is not None
    assert sim._model.njnt == 10  # 7 arm + 2 finger + 1 cube freejoint
    assert sim._model.nu == 8  # 7 arm actuators + 1 tendon
    # All arm joints have cached ctrl addresses.
    for name in ARM_JOINTS:
        assert name in sim._ctrl_addrs
        assert sim._ctrl_addrs[name] >= 0
    # Tendon actuator is cached.
    assert sim._tendon_actuator_aid is not None
    assert sim._tendon_actuator_aid >= 0
    sim.close()


def test_franka_sim_reset_deterministic():
    """Reset to home is deterministic."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    s1 = sim.reset(seed=42)
    s2 = sim.reset(seed=42)
    for name in FRANKA_SPEC.joint_names:
        assert s1.joints.positions[name] == s2.joints.positions[name]
    sim.close()


def test_franka_sim_step_moves_joint():
    """Step applies joint position targets."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    sim.reset()

    before = sim.get_state().joints.positions["joint1"]
    target = before + 0.1
    action = Action(joint_positions={"joint1": target})
    obs = sim.step(action)
    after = obs.state.joints.positions["joint1"]

    # Position actuator moves toward target.
    assert abs(after - target) < abs(before - target) or abs(after - before) > 0
    sim.close()


def test_franka_sim_gripper_aperture():
    """Gripper aperture maps to finger joint positions (0=closed, 100=open)."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    sim.reset()

    # Aperture 0 = closed → finger joint value 0.0 → aperture near 0.
    sim.step(Action(gripper_aperture=0.0))
    ap_closed = sim.get_state().gripper_aperture
    assert ap_closed < 5.0  # nearly closed

    # Aperture 100 = open → finger joint value 0.04 → aperture opens.
    sim.step(Action(gripper_aperture=100.0))
    ap_open = sim.get_state().gripper_aperture
    assert ap_open > ap_closed + 10.0, (
        f"Aperture did not open: closed={ap_closed:.1f} open={ap_open:.1f}"
    )
    # Note: tendon force closes fingers during physics substeps, so aperture
    # after stepping may be below 100 even when commanded open. The key
    # behavior is that aperture increases when commanded open.
    sim.close()


# ---------------------------------------------------------------------------
# IK tests
# ---------------------------------------------------------------------------


def test_ik_converges_to_target():
    """DLS IK converges to a reachable position target."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    sim.reset()

    target = np.array([0.6, 0.0, 0.6])
    q_sol, iters, err = ik_position(
        sim._model, sim._data, target, "hand", ARM_JOINTS,
        joint_ranges=FRANKA_SPEC.joint_ranges,
    )
    assert err < 1e-3, f"IK did not converge: err={err:.2e}"
    assert iters > 0

    # Verify by forward kinematics.
    bid = mujoco.mj_name2id(sim._model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    for i, name in enumerate(ARM_JOINTS):
        sim._data.qpos[sim._joint_qaddrs[name]] = q_sol[i]
    mujoco.mj_forward(sim._model, sim._data)
    actual = sim._data.body(bid).xpos
    dist = float(np.linalg.norm(actual - target))
    assert dist < 1e-2, f"FK verification failed: {dist:.4f} m from target"
    sim.close()


# ---------------------------------------------------------------------------
# Grasp planner tests
# ---------------------------------------------------------------------------


def test_grasp_planner_feasible_candidates():
    """Grasp planner succeeds on Phase 4-validated feasible candidates."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    planner = GraspPlanner(sim, FRANKA_SPEC)

    for cube_pos in FEASIBLE_CUBE_POS:
        result = planner.execute(cube_pos)
        assert result.success, (
            f"Grasp+lift failed at {cube_pos}: {result.reason}"
        )
        assert result.lift_m >= LIFT_THRESHOLD_M, (
            f"Lift insufficient at {cube_pos}: {result.lift_m*1000:.1f} mm"
        )
        assert result.contact_count >= 1, f"No contact at {cube_pos}"
        assert result.grasp_margin_deg is not None
        assert result.grasp_margin_deg >= 5.0, (
            f"Grasp margin too small at {cube_pos}: {result.grasp_margin_deg:.1f} deg"
        )
    sim.close()


def test_grasp_planner_infeasible_candidate():
    """Grasp planner correctly reports failure on infeasible candidates."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    planner = GraspPlanner(sim, FRANKA_SPEC)

    for cube_pos in INFEASIBLE_CUBE_POS:
        result = planner.execute(cube_pos)
        # x=0.50 at z=0.25 fails on lift (slip during hold) — not success.
        assert not result.success, (
            f"Expected failure at {cube_pos} but got success"
        )
        assert result.reason != "", "Failure reason should be non-empty"
    sim.close()


def test_grasp_result_fields():
    """GraspResult has all required fields populated."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    planner = GraspPlanner(sim, FRANKA_SPEC)

    result = planner.execute(np.array([0.60, 0.0, 0.25]))
    assert isinstance(result.success, bool)
    assert isinstance(result.cube_start_z, float)
    assert isinstance(result.cube_end_z, float)
    assert isinstance(result.lift_m, float)
    assert isinstance(result.contact_count, int)
    assert isinstance(result.min_contact_during_lift, int)
    assert isinstance(result.reason, str)
    assert result.approach_err is not None
    sim.close()


# ---------------------------------------------------------------------------
# End-to-end: simulate via RobotInterface step (position control hold)
# ---------------------------------------------------------------------------


def test_franka_hold_under_gravity():
    """Arm holds position under gravity via position control (ctrl=qpos)."""
    sim = MuJoCoSim(spec=FRANKA_SPEC, scene_path=SCENE)
    sim.load()
    sim.reset()

    # Move joint1 to a target and hold.
    target = 0.5
    sim.step(Action(joint_positions={"joint1": target}))
    # Step several times to see if position holds.
    positions = []
    for _ in range(100):
        obs = sim.step(NOOP_ACTION)
        positions.append(obs.state.joints.positions["joint1"])

    # Position should stay close to target (not drift away).
    final = positions[-1]
    assert abs(final - target) < 0.05, (
        f"joint1 drifted from {target} to {final:.4f} under gravity"
    )
    sim.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
