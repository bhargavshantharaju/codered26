"""EDGEGUARD M0 automated tests for the SO-101 MuJoCo validation.

Covers M0 completion criteria:
  1. The official SO-101 model loads.
  2. All robot joints and actuators are identified.
  3. Basic joint control works.
  4. The gripper aperture mapping is calibrated and tested.
  5. A physics simulation runs successfully.
  6. A cube grasp-and-lift experiment has been attempted and measured.
  7. Windows rendering compatibility is documented.

Run from the project root with the venv activated:
    pytest tests/m0/
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from robots.so101.gripper_mapping import GripperMapping, verify_monotonicity
from robots.so101.robot_control import (
    RobotControlError,
    inverse_kinematics,
    load_scene,
    move_gripper_aperture,
    reset_to_home,
    set_joint_positions,
)
from robots.so101.robot_spec import SPEC

SCENE_PATH = "robots/so101/scene.xml"


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def model_data():
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    return model, data


# ----------------------------------------------------------------------
# Criterion 1: The official SO-101 model loads
# ----------------------------------------------------------------------


def test_scene_loads(model_data):
    model, data = model_data
    assert model is not None
    assert data is not None
    assert model.nbody >= 10  # world + 7 robot bodies + table + cube
    assert model.ngeom > 0
    assert model.nmesh > 0


def test_model_loaded(model_data):
    model, _ = model_data
    # Model loads with expected structure; name check done via scene content.
    assert model.nbody >= 10
    assert model.ngeom > 0
    assert model.nmesh > 0


# ----------------------------------------------------------------------
# Criterion 2: All robot joints and actuators are identified
# ----------------------------------------------------------------------


def test_all_joints_identified(model_data):
    model, _ = model_data
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    expected = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    for name in expected:
        assert name in joint_names, "missing joint: %s" % name


def test_all_actuators_identified(model_data):
    model, _ = model_data
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    expected = [
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    ]
    for name in expected:
        assert name in actuator_names, "missing actuator: %s" % name


def test_joint_limits_match_spec(model_data):
    model, _ = model_data
    for name in SPEC.joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = SPEC.joint_range(name)
        model_lo = float(model.joint(jid).range[0])
        model_hi = float(model.joint(jid).range[1])
        assert math.isclose(lo, model_lo, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(hi, model_hi, rel_tol=1e-4, abs_tol=1e-4)


def test_actuator_ctrl_ranges_match_spec(model_data):
    model, _ = model_data
    for name in SPEC.actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        lo, hi = SPEC.ctrl_range(name)
        model_lo = float(model.actuator(aid).ctrlrange[0])
        model_hi = float(model.actuator(aid).ctrlrange[1])
        assert math.isclose(lo, model_lo, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(hi, model_hi, rel_tol=1e-4, abs_tol=1e-4)


def test_end_effector_site_exists(model_data):
    model, _ = model_data
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    assert sid >= 0


# ----------------------------------------------------------------------
# Criterion 3: Basic joint control works
# ----------------------------------------------------------------------


def test_set_joint_positions_within_limits(model_data):
    model, data = model_data
    reset_to_home(model, data)
    for name in SPEC.arm_joint_names:
        lo, hi = SPEC.ctrl_range(name)
        mid = 0.5 * (lo + hi)
        set_joint_positions(model, data, {name: mid})
        mujoco.mj_forward(model, data)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        assert math.isclose(data.qpos[qadr], mid, abs_tol=1e-6)


def test_set_joint_positions_out_of_range_raises(model_data):
    model, data = model_data
    with pytest.raises(RobotControlError):
        set_joint_positions(model, data, {"shoulder_pan": 999.0})
    with pytest.raises(RobotControlError):
        set_joint_positions(model, data, {"nonexistent_joint": 0.0})


def test_move_gripper_aperture(model_data):
    model, data = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    reset_to_home(model, data)
    angle = move_gripper_aperture(model, data, 50.0, gm)
    assert math.isclose(angle, gm.aperture_to_angle(50.0), abs_tol=1e-6)
    mujoco.mj_forward(model, data)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
    qadr = int(model.joint(jid).qposadr[0])
    assert math.isclose(data.qpos[qadr], angle, abs_tol=1e-6)


# ----------------------------------------------------------------------
# Criterion 4: Gripper aperture mapping is calibrated and tested
# ----------------------------------------------------------------------


def test_gripper_mapping_calibrates(model_data):
    model, _ = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    assert gm.closed_angle < gm.open_angle
    assert gm.closed_separation < gm.open_separation
    assert gm.closed_separation > 0
    assert gm.open_separation > gm.closed_separation


def test_gripper_mapping_monotonic(model_data):
    model, _ = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    ok, max_err = verify_monotonicity(gm)
    assert ok, "gripper mapping is not monotonic (max err: %.2e rad)" % max_err
    assert max_err < 1e-6


def test_gripper_mapping_roundtrip(model_data):
    model, _ = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    for aperture in (0, 25, 50, 75, 100):
        angle = gm.aperture_to_angle(aperture)
        back = gm.angle_to_aperture(angle)
        assert abs(back - aperture) < 1.0, "roundtrip failed at aperture %d" % aperture


def test_gripper_mapping_invalid_inputs(model_data):
    model, _ = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    assert gm.aperture_to_angle(-10.0) == gm.aperture_to_angle(0.0)
    assert gm.aperture_to_angle(150.0) == gm.aperture_to_angle(100.0)
    assert gm.angle_to_aperture(-999.0) == 0.0
    assert gm.angle_to_aperture(999.0) == 100.0


def test_gripper_separation_increases_with_aperture(model_data):
    model, _ = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    seps = [gm.separation_at_aperture(a) for a in range(0, 101, 10)]
    assert all(b > a for a, b in zip(seps, seps[1:])), (
        "separation is not strictly increasing with aperture"
    )


# ----------------------------------------------------------------------
# Criterion 5: Physics simulation runs successfully
# ----------------------------------------------------------------------


def test_physics_stepping(model_data):
    model, data = model_data
    reset_to_home(model, data)
    qpos_before = data.qpos.copy()
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert not np.any(np.isnan(data.qpos))
    assert not np.any(np.isnan(data.qvel))
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    cube_qadr = int(model.joint(cube_jid).qposadr[0])
    cube_z_before = qpos_before[cube_qadr + 2]
    cube_z_after = data.qpos[cube_qadr + 2]
    assert cube_z_after <= cube_z_before + 0.01


def test_deterministic_reset(model_data):
    model, data = model_data
    for name in SPEC.arm_joint_names:
        lo, hi = SPEC.joint_range(name)
        set_joint_positions(model, data, {name: 0.5 * (lo + hi)})
    mujoco.mj_forward(model, data)
    state_after_commands = data.qpos.copy()

    reset_to_home(model, data)
    mujoco.mj_forward(model, data)
    state_after_reset = data.qpos.copy()

    reset_to_home(model, data)
    mujoco.mj_forward(model, data)
    state_after_reset2 = data.qpos.copy()

    assert np.allclose(state_after_reset, state_after_reset2, atol=1e-9)
    assert not np.allclose(state_after_reset, state_after_commands, atol=1e-3)


# ----------------------------------------------------------------------
# Criterion 6: Grasp-and-lift experiment attempted and measured
# ----------------------------------------------------------------------


def test_grasp_attempt_runs(model_data):
    """A single grasp attempt runs to completion and returns a measurable
    result. Success is not required — the criterion is that the experiment
    is attempted and measured."""
    model, data = model_data
    gm = GripperMapping.from_model(SCENE_PATH)
    reset_to_home(model, data)

    from robots.so101.grasp_test import run_attempt

    attempt = run_attempt(model, data, gm, attempt=1)
    assert isinstance(attempt.success, bool)
    assert attempt.pre_grasp_error_m >= 0
    assert attempt.lift_error_m >= 0
    assert attempt.hold_error_m >= 0
    assert isinstance(attempt.cube_dropped, bool)
    assert isinstance(attempt.notes, str)


# ----------------------------------------------------------------------
# Criterion 7: Windows rendering compatibility
# ----------------------------------------------------------------------


def test_offscreen_rendering(model_data):
    model, data = model_data
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="table_camera")
        pixels = renderer.render()
        assert pixels.shape == (480, 640, 3)
        assert pixels.dtype == np.uint8
        assert (pixels > 10).any(), "rendered frame is blank"
    finally:
        renderer.close()


def test_rendering_independent_of_stepping(model_data):
    model, data = model_data
    renderer = mujoco.Renderer(model, height=240, width=320)
    try:
        # Give the cube a small velocity so the scene changes between steps
        cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        cube_qadr = int(model.joint(cube_jid).qposadr[0])
        cube_qveladr = int(model.joint(cube_jid).dofadr[0]) if hasattr(model.joint(cube_jid), 'dofadr') else cube_qadr
        data.qvel[cube_qveladr] = 0.5  # give cube some motion

        renderer.update_scene(data, camera="table_camera")
        px1 = renderer.render()
        for _ in range(10):
            mujoco.mj_step(model, data)
        renderer.update_scene(data, camera="table_camera")
        px2 = renderer.render()
        assert not np.array_equal(px1, px2), "scene did not change between steps"
    finally:
        renderer.close()
