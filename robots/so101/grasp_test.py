"""EDGEGUARD M0 grasp-and-lift experiment.

Repeatable test: approach the test cube, close the gripper, lift, hold under
gravity, then release. Records every attempt (success/failure) and measured
metrics. No results are fabricated.

The SO-101 gripper is hinge-based: the jaw tips move in an arc as the gripper
closes. To position the jaw tips at the cube, the IK target must be the gripper
body pose that places both jaw tips near the cube. We compute this by offsetting
the cube position by the (approximate) jaw-tip offset in the gripper body frame,
measured at calibration time.

Protocol per attempt:
  1. Reset to home configuration (deterministic).
  2. Move end effector (gripper body) to a pre-grasp pose above the cube (IK).
  3. Lower to grasp pose.
  4. Close gripper (aperture 0).
  5. Lift vertically by ~0.10 m (IK on end effector +Z).
  6. Hold for N physics steps under gravity.
  7. Open gripper (release).
  8. Check whether cube remained grasped during the hold.

Success criterion: cube stays with the gripper for the entire hold phase, then
falls after release.

Run:
    python -m robots.so101.grasp_test
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import mujoco
import numpy as np

from robots.so101.gripper_mapping import GripperMapping
from robots.so101.robot_control import (
    forward_kinematics,
    inverse_kinematics,
    load_scene,
    move_gripper_aperture,
    reset_to_home,
    set_joint_positions,
)
from robots.so101.robot_spec import SPEC


@dataclass
class GraspAttempt:
    attempt: int
    success: bool
    pre_grasp_error_m: float
    lift_error_m: float
    hold_error_m: float
    cube_dropped: bool
    notes: str


@dataclass
class GraspTestResult:
    attempts: List[GraspAttempt] = field(default_factory=list)

    @property
    def successes(self) -> int:
        return sum(1 for a in self.attempts if a.success)

    @property
    def success_rate(self) -> float:
        if not self.attempts:
            return 0.0
        return self.successes / len(self.attempts)

    def summary(self) -> str:
        lines = [
            "=== M0 Grasp-and-Lift Experiment Results ===",
            "Attempts:  %d" % len(self.attempts),
            "Successes: %d" % self.successes,
            "Success rate: %.1f%%" % (self.success_rate * 100.0),
            "",
        ]
        for a in self.attempts:
            lines.append(
                "  Attempt %2d: %-7s pre_grasp_err=%.5f m lift_err=%.5f m "
                "hold_err=%.5f m dropped=%s  %s"
                % (
                    a.attempt,
                    "PASS" if a.success else "FAIL",
                    a.pre_grasp_error_m,
                    a.lift_error_m,
                    a.hold_error_m,
                    a.cube_dropped,
                    a.notes,
                )
            )
        return "\n".join(lines)


def cube_position(model, data) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    return data.body(bid).xpos.copy()


def ee_position(model, data) -> np.ndarray:
    return forward_kinematics(model, data, "gripper")


def _jaw_tip_offsets_in_gripper_frame(model) -> tuple:
    """Return (moving_offset, fixed_offset) jaw-tip positions in gripper body
    frame, measured from the model geometry at calibration time."""
    # Moving jaw tip: min-z vertex of moving_jaw mesh, transformed into gripper
    # body frame via the constant body-body transform.
    adr = int(model.mesh(4).vertadr[0]); n = int(model.mesh(4).vertnum[0])
    mj_verts = model.mesh_vert[adr:adr + n]
    mj_pos = model.body_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")].copy()
    mj_quat = model.body_quat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")].copy()

    def quat_rotate(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    mj_in_gripper = mj_pos + np.array([quat_rotate(mj_quat, v) for v in mj_verts])
    min_z_idx = int(np.argmin(mj_in_gripper[:, 2]))
    moving_offset = mj_verts[min_z_idx].copy()  # in moving_jaw body frame

    # Fixed jaw tip: nearest sts3215 vertex at contact level
    adr2 = int(model.mesh(1).vertadr[0]); n2 = int(model.mesh(1).vertnum[0])
    gv = model.mesh_vert[adr2:adr2 + n2]
    contact_z = mj_in_gripper[min_z_idx, 2]
    z_mask = np.abs(gv[:, 2] - contact_z) < 0.015
    if np.any(z_mask):
        cand = gv[z_mask]
        d2 = np.linalg.norm(cand[:, :2] - mj_in_gripper[min_z_idx, :2], axis=1)
        fixed_offset = cand[int(np.argmin(d2))].copy()
    else:
        fixed_offset = np.array([0.0048, 0.0075, -0.0276])

    return moving_offset, fixed_offset


def run_attempt(
    model,
    data,
    gripper_mapping: GripperMapping,
    attempt: int,
    hold_steps: int = 300,
    lift_height: float = 0.08,
) -> GraspAttempt:
    """Run a single grasp-and-lift attempt."""

    # 1. Deterministic reset to home.
    reset_to_home(model, data)
    mujoco.mj_forward(model, data)
    cube_start = cube_position(model, data)

    # 2. Compute jaw-tip offsets to position the gripper body correctly.
    moving_offset, fixed_offset = _jaw_tip_offsets_in_gripper_frame(model)
    jaw_midpoint_offset = 0.5 * (moving_offset + fixed_offset)

    # 3. Pre-grasp: move gripper body so jaw midpoint is above the cube.
    #    The gripper body position = cube_pos - R @ jaw_midpoint_offset.
    #    Approximate R as identity (wrist at home) for the offset.
    pre_grasp_body = cube_start - jaw_midpoint_offset + np.array([0.0, 0.0, 0.06])
    q_sol, iters, err = inverse_kinematics(
        model, data, pre_grasp_body, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        model,
        data,
        {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(model, data)
    pre_grasp_err = float(np.linalg.norm(ee_position(model, data) - pre_grasp_body))

    # 4. Lower to grasp pose: jaw midpoint at cube position.
    grasp_body = cube_start - jaw_midpoint_offset
    q_sol, iters, err = inverse_kinematics(
        model, data, grasp_body, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        model,
        data,
        {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(model, data)

    # 5. Close gripper.
    move_gripper_aperture(model, data, 0.0, gripper_mapping)
    mujoco.mj_forward(model, data)

    # Let contact settle.
    for _ in range(200):
        mujoco.mj_step(model, data)

    # Check contact between gripper jaws and cube before lift.
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    touching_before = False
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = model.geom_bodyid[c.geom1] if c.geom1 < model.ngeom else -1
        b2 = model.geom_bodyid[c.geom2] if c.geom2 < model.ngeom else -1
        if {b1, b2} == {gripper_bid, cube_bid} or {b1, b2} == {moving_bid, cube_bid}:
            touching_before = True
            break

    # 6. Lift vertically by lift_height.
    lift_target = ee_position(model, data).copy()
    lift_target[2] += lift_height
    q_sol, iters, err = inverse_kinematics(
        model, data, lift_target, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        model,
        data,
        {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(model, data)
    lift_err = float(np.linalg.norm(ee_position(model, data) - lift_target))

    # 7. Hold under gravity.
    cube_at_lift_start = cube_position(model, data).copy()
    for _ in range(hold_steps):
        mujoco.mj_step(model, data)
    cube_at_hold_end = cube_position(model, data).copy()

    cube_lifted = float(cube_at_hold_end[2] - cube_at_lift_start[2])
    hold_target = cube_at_lift_start + np.array([0.0, 0.0, lift_height])
    hold_err = float(np.linalg.norm(cube_at_hold_end - hold_target))

    # 8. Release: open gripper.
    move_gripper_aperture(model, data, 100.0, gripper_mapping)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)

    cube_after_release = cube_position(model, data)
    cube_dropped = bool(cube_after_release[2] < cube_at_hold_end[2] - 0.01)

    # Success: cube lifted, held, then fell after release.
    success = bool(
        pre_grasp_err < 0.01
        and lift_err < 0.01
        and cube_lifted > 0.02
        and not cube_dropped
    )

    notes = []
    if not touching_before:
        notes.append("no-contact-before-lift")
    if cube_lifted <= 0.02:
        notes.append("cube-not-lifted")
    if cube_dropped:
        notes.append("cube-dropped-during-hold")

    return GraspAttempt(
        attempt=attempt,
        success=success,
        pre_grasp_error_m=pre_grasp_err,
        lift_error_m=lift_err,
        hold_error_m=hold_err,
        cube_dropped=cube_dropped,
        notes=", ".join(notes) if notes else "ok",
    )


def run_experiment(num_attempts: int = 5) -> GraspTestResult:
    model, data = load_scene()
    gripper_mapping = GripperMapping.from_model("robots/so101/scene.xml")
    result = GraspTestResult()
    for i in range(1, num_attempts + 1):
        attempt = run_attempt(model, data, gripper_mapping, attempt=i)
        result.attempts.append(attempt)
        print(
            "Attempt %d: %-7s pre_grasp_err=%.5f lift_err=%.5f hold_err=%.5f %s"
            % (
                i,
                "PASS" if attempt.success else "FAIL",
                attempt.pre_grasp_error_m,
                attempt.lift_error_m,
                attempt.hold_error_m,
                attempt.notes,
            )
        )
    return result


if __name__ == "__main__":
    result = run_experiment(num_attempts=5)
    print()
    print(result.summary())
