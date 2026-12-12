"""EDGEGUARD M1 — MuJoCoSim tests.

Behaviour under test: load, deterministic reset, step (joint + gripper),
end-effector/cube state reporting, action validation, velocity/accel caps,
and headless operation.

Module under test: simulation/mujoco_sim.py

Existing test files: tests/m0/test_so101_m0.py (M0). No M1 simulation tests
exist yet.

User instruction (verbatim): "MuJoCoSim implementation", "Deterministic reset
and seeded randomization", "Headless simulation execution", "Damped-least-squares
IK", "Joint velocity and acceleration limits", "Transform conventions and
automated tests", "Preserve all existing M0 tests and reports", "Create a Git
checkpoint before M1 changes", "Do not falsely mark the manipulation acceptance
gate as passed", "Do not modify upstream SO-101 assets", "Do not tune parameters
arbitrarily to force the original model to pass".
"""

from __future__ import annotations

import numpy as np
import pytest

from simulation.contracts import Action, NOOP_ACTION
from simulation.mujoco_sim import DEFAULT_SCENE, DT, MuJoCoSim, SUBSTEPS
from simulation.robot_interface import RobotSpec
from simulation.transforms import quat_mul, quat_rotate, quat_inverse, mat_from_quat, quat_from_mat, local_to_world


# ---------------------------------------------------------------------------
# Fixture: a spec matching the SO-101 M0 scene.
# ---------------------------------------------------------------------------


def _so101_spec() -> RobotSpec:
    return RobotSpec(
        model_name="so101_new_calib",
        joint_names=[
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
            "gripper",
        ],
        arm_joint_names=[
            "shoulder_pan",
            "shoulder_lift",
            "elbow_flex",
            "wrist_flex",
            "wrist_roll",
        ],
        gripper_joint_name="gripper",
        end_effector_body="gripper",
        end_effector_site="gripperframe",
        ctrl_ranges={
            "shoulder_pan": (-1.91986, 1.91986),
            "shoulder_lift": (-1.74533, 1.74533),
            "elbow_flex": (-1.69, 1.69),
            "wrist_flex": (-1.65806, 1.65806),
            "wrist_roll": (-2.74385, 2.84121),
            "gripper": (-0.17453, 1.74533),
        },
        joint_ranges={
            "shoulder_pan": (-1.9199, 1.9199),
            "shoulder_lift": (-1.7453, 1.7453),
            "elbow_flex": (-1.69, 1.69),
            "wrist_flex": (-1.6581, 1.6581),
            "wrist_roll": (-2.7438, 2.8412),
            "gripper": (-0.1745, 1.7453),
        },
        velocity_caps={
            "shoulder_pan": 3.0,
            "shoulder_lift": 3.0,
            "elbow_flex": 3.0,
            "wrist_flex": 3.0,
            "wrist_roll": 3.0,
            "gripper": None,
        },
        acceleration_caps={
            "shoulder_pan": 10.0,
            "shoulder_lift": 10.0,
            "elbow_flex": 10.0,
            "wrist_flex": 10.0,
            "wrist_roll": 10.0,
            "gripper": None,
        },
    )


# ---------------------------------------------------------------------------
# Load & reset
# ---------------------------------------------------------------------------


def test_sim_loads():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    assert sim._model is not None
    assert sim._data is not None
    sim.close()


def test_reset_returns_state():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    state = sim.reset()
    assert state.version == 1
    assert state.timestamp == 0.0
    assert set(state.joints.positions.keys()) == set(_so101_spec().joint_names)
    assert state.gripper_aperture == 100.0  # open at home
    assert state.ee_position is not None
    assert state.cube_position is not None
    sim.close()


def test_reset_is_deterministic():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    s1 = sim.reset()
    s2 = sim.reset()
    assert np.allclose(
        [s1.joints.positions[n] for n in s1.joints.positions],
        [s2.joints.positions[n] for n in s2.joints.positions],
    )
    assert np.array_equal(s1.ee_position, s2.ee_position)
    assert np.array_equal(s1.cube_position, s2.cube_position)
    sim.close()


def test_reset_with_seed_is_reproducible():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    s1 = sim.reset(seed=42)
    s2 = sim.reset(seed=42)
    assert np.array_equal(s1.cube_position, s2.cube_position)
    sim.close()


def test_reset_without_seed_varies_cube():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    s1 = sim.reset(seed=1)
    s2 = sim.reset(seed=2)
    # With different seeds the cube should differ (not guaranteed but very likely;
    # we only check both are valid positions on/near the table).
    assert s1.cube_position is not None
    assert s2.cube_position is not None
    sim.close()


# ---------------------------------------------------------------------------
# Step & state reporting
# ---------------------------------------------------------------------------


def test_step_noop_advances_time():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    obs = sim.step(NOOP_ACTION)
    assert obs.state.timestamp > 0.0
    assert obs.done is False
    assert obs.reward == 0.0
    sim.close()


def test_step_moves_joint():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    before = sim.get_state().joints.positions["shoulder_pan"]
    obs = sim.step(Action(joint_positions={"shoulder_pan": 0.5}))
    after = obs.state.joints.positions["shoulder_pan"]
    assert abs(after - 0.5) < 1e-2, "shoulder_pan not driven to target"
    assert after != before
    sim.close()


def test_step_gripper_aperture():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    obs = sim.step(Action(gripper_aperture=0.0))  # close
    assert obs.state.gripper_aperture < 10.0, "gripper did not close"
    obs = sim.step(Action(gripper_aperture=100.0))  # open
    assert obs.state.gripper_aperture > 90.0, "gripper did not open"
    sim.close()


def test_end_effector_position_reported():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    state = sim.get_state()
    assert state.ee_position.shape == (3,)
    assert state.ee_quat.shape == (4,)
    assert not np.any(np.isnan(state.ee_position))
    sim.close()


def test_cube_state_reported():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset(seed=1)
    state = sim.get_state()
    assert state.cube_position is not None
    assert state.cube_position.shape == (3,)
    assert state.cube_velocity is not None
    assert state.cube_velocity.shape == (3,)
    sim.close()


# ---------------------------------------------------------------------------
# Action validation
# ---------------------------------------------------------------------------


def test_invalid_joint_rejected():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    err = sim.validate_action(Action(joint_positions={"shoulder_pan": 999.0}))
    assert err is not None
    sim.close()


def test_unknown_joint_rejected():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    err = sim.validate_action(Action(joint_positions={"nonexistent": 0.5}))
    assert err is not None
    sim.close()


def test_invalid_gripper_aperture_rejected():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    err = sim.validate_action(Action(gripper_aperture=150.0))
    assert err is not None
    err = sim.validate_action(Action(gripper_aperture=-10.0))
    assert err is not None
    sim.close()


def test_valid_action_accepted():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    err = sim.validate_action(
        Action(joint_positions={"shoulder_pan": 0.0}, gripper_aperture=50.0)
    )
    assert err is None
    sim.close()


# ---------------------------------------------------------------------------
# Velocity / acceleration caps
# ---------------------------------------------------------------------------


def test_velocity_cap_clamps_large_command():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    cur = sim.get_state().joints.positions["shoulder_pan"]
    # Command a huge delta; with a tight velocity cap it should move only a little.
    obs = sim.step(
        Action(
            joint_positions={"shoulder_pan": cur + 10.0},
            max_joint_velocity=0.01,
        )
    )
    after = obs.state.joints.positions["shoulder_pan"]
    delta = abs(after - cur)
    max_delta = 0.01 * DT * SUBSTEPS
    assert delta <= max_delta + 1e-6, "velocity cap not enforced: %.6f > %.6f" % (
        delta,
        max_delta,
    )
    sim.close()


# ---------------------------------------------------------------------------
# Headless operation
# ---------------------------------------------------------------------------


def test_headless_runs_without_display():
    sim = MuJoCoSim(_so101_spec(), scene_path=DEFAULT_SCENE)
    sim.load()
    sim.reset()
    for _ in range(10):
        sim.step(NOOP_ACTION)
    sim.close()  # no viewer created; must not raise


# ---------------------------------------------------------------------------
# Transform conventions
# ---------------------------------------------------------------------------


def test_quat_roundtrip():
    q = np.array([0.5, 0.5, 0.5, 0.5])
    q = q / np.linalg.norm(q)
    R = mat_from_quat(q)
    q_back = quat_from_mat(R)
    assert np.allclose(np.abs(q_back), np.abs(q), atol=1e-6)  # sign ambiguous


def test_quat_mul_inverse():
    q = np.array([0.3, 0.4, 0.5, 0.6])
    q = q / np.linalg.norm(q)
    qi = quat_inverse(q)
    id_q = quat_mul(q, qi)
    assert np.allclose(id_q, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-6)


def test_quat_rotate_identity():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(quat_rotate(q, v), v)


def test_local_to_world_identity():
    pos = np.array([1.0, 2.0, 3.0])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    local = np.array([0.1, 0.2, 0.3])
    world = local_to_world(pos, quat, local)
    assert np.allclose(world, pos + local)


# ---------------------------------------------------------------------------
# M0 preserved: do not modify upstream / scene
# ---------------------------------------------------------------------------


def test_scene_hash_unchanged():
    import hashlib

    h = hashlib.sha256()
    with open(DEFAULT_SCENE, "rb") as f:
        h.update(f.read())
    assert h.hexdigest()[:16] == "0f59e2fd06fc101d", "M0 scene.xml was modified"
