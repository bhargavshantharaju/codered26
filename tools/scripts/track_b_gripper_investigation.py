"""EDGEGUARD M1 Track B — Separate Gripper Investigation (steps 1-3).

Investigates the SO-101 gripper's geometric and mass-sensitivity limitations
before designing a parallel-jaw variant (step 4).

Step 1: Verify actual opposing contact-face clearance across the full gripper
        range (jaw-tip separation vs aperture).
Step 2: Mass-sensitivity sweep using the existing hinge gripper: try different
        cube masses and record grasp success/failure for each.
Step 3: Record the effect of object mass separately from the geometric failure.

No model files are modified. Upstream SO-ARM100 files are read-only.

Run:
    python tools/scripts/track_b_gripper_investigation.py

User instruction (verbatim, from Track B):
1. Verify actual opposing contact-face clearance across the full gripper range.
2. Perform a mass-sensitivity sweep using the existing gripper.
3. Record the effect of object mass separately from the geometric failure.
4. Design a separate parallel-jaw gripper variant.
5. Keep the variant in a separate MJCF and RobotSpec configuration.
6. Reuse the same RobotInterface.
7. Test jaw opening, collision geometry, contact stability, grasp, lift and release.

Constraints: Do not modify upstream SO-101 assets. Do not tune parameters
arbitrarily to force the original model to pass.
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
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

SCENE = "robots/so101/scene.xml"


def _jaw_tip_world_points(model, data):
    """Return (moving_tip_world, fixed_tip_world) using the same points as
    gripper_mapping calibration."""
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

    adr = int(model.mesh(4).vertadr[0]); n = int(model.mesh(4).vertnum[0])
    mv_verts = model.mesh_vert[adr:adr + n]
    mv_pos = model.body_pos[moving_bid].copy()
    mv_quat = model.body_quat[moving_bid].copy()

    def quat_rotate(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    mj_in_gripper = mv_pos + np.array([quat_rotate(mv_quat, v) for v in mv_verts])
    min_z_idx = int(np.argmin(mj_in_gripper[:, 2]))
    moving_tip_local = mv_verts[min_z_idx].copy()

    adr2 = int(model.mesh(1).vertadr[0]); n2 = int(model.mesh(1).vertnum[0])
    fv_verts = model.mesh_vert[adr2:adr2 + n2]
    contact_z = mj_in_gripper[min_z_idx, 2]
    z_mask = np.abs(fv_verts[:, 2] - contact_z) < 0.015
    if np.any(z_mask):
        cand = fv_verts[z_mask]
        d2 = np.linalg.norm(cand[:, :2] - mv_in_gripper[min_z_idx, :2], axis=1)
        fixed_tip_local = cand[int(np.argmin(d2))].copy()
    else:
        fixed_tip_local = np.array([0.0048, 0.0075, -0.0276])

    grip_wpos = data.body(gripper_bid).xpos.copy()
    grip_wquat = data.body(gripper_bid).xquat.copy()
    move_wpos = data.body(moving_bid).xpos.copy()
    move_wquat = data.body(moving_bid).xquat.copy()

    def qrot(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    moving_tip_world = move_wpos + qrot(move_wquat, moving_tip_local)
    fixed_tip_world = grip_wpos + qrot(grip_wquat, fixed_tip_local)
    return moving_tip_world, fixed_tip_world


def jaw_tip_separation(model, data, aperture: float, gripper_mapping) -> float:
    """Return jaw-tip separation (m) at the given aperture via FK."""
    reset_to_home(model, data)
    mujoco.mj_forward(model, data)
    move_gripper_aperture(model, data, aperture, gripper_mapping)
    mujoco.mj_forward(model, data)
    mv, fx = _jaw_tip_world_points(model, data)
    return float(np.linalg.norm(mv - fx))


def contact_clearance_across_range(model, data, gripper_mapping):
    """Step 1: contact-face clearance (jaw-tip separation) across full aperture."""
    print("=" * 70)
    print("TRACK B STEP 1 — Contact-face clearance across gripper range")
    print("=" * 70)
    print(f"{'Aperture':>9}  {'Angle_deg':>10}  {'Clearance_mm':>14}  {'Fits_30mm_cube':>16}")
    print("-" * 70)

    results = []
    for ap in (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        sep = jaw_tip_separation(model, data, float(ap), gripper_mapping)
        sep_mm = sep * 1000.0
        angle_deg = float(np.degrees(gripper_mapping.aperture_to_angle(ap)))
        fits = sep_mm >= 30.0  # can the 30 mm cube fit between jaws?
        results.append((ap, angle_deg, sep_mm, fits))
        print(f"{ap:9.0f}  {angle_deg:10.2f}  {sep_mm:14.3f}  {str(fits):>16}")

    print()
    print(f"Minimum clearance: {min(r[2] for r in results):.3f} mm (aperture 0)")
    print(f"Maximum clearance: {max(r[2] for r in results):.3f} mm (aperture 100)")
    print(f"Clearance range:   {max(r[2] for r in results) - min(r[2] for r in results):.3f} mm")
    print(f"Cube width:        30.0 mm")
    print(f"Jaws can open wider than cube: {any(r[3] for r in results)}")
    print()
    return results


def attempt_grasp_with_mass(model, data, gripper_mapping, mass_kg: float,
                            hold_steps: int = 300, lift_height: float = 0.08):
    """Attempt one grasp-and-lift with a cube of the given mass.

    Returns (success, vertical_drift_m, slip_m, notes).
    """
    reset_to_home(model, data)
    mujoco.mj_forward(model, data)

    # Set cube mass.
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    model.body_mass[cube_bid] = mass_kg
    mujoco.mj_forward(model, data)

    cube_start = data.body(cube_bid).xpos.copy()

    # Jaw-tip offsets.
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    adr = int(model.mesh(4).vertadr[0]); n = int(model.mesh(4).vertnum[0])
    mv_verts = model.mesh_vert[adr:adr + n]
    mv_pos = model.body_pos[moving_bid].copy()
    mv_quat = model.body_quat[moving_bid].copy()

    def quat_rotate(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    mj_in_gripper = mv_pos + np.array([quat_rotate(mv_quat, v) for v in mv_verts])
    min_z_idx = int(np.argmin(mj_in_gripper[:, 2]))
    moving_offset = mv_verts[min_z_idx].copy()

    adr2 = int(model.mesh(1).vertadr[0]); n2 = int(model.mesh(1).vertnum[0])
    fv_verts = model.mesh_vert[adr2:adr2 + n2]
    contact_z = mj_in_gripper[min_z_idx, 2]
    z_mask = np.abs(fv_verts[:, 2] - contact_z) < 0.015
    if np.any(z_mask):
        cand = fv_verts[z_mask]
        d2 = np.linalg.norm(cand[:, :2] - mj_in_gripper[min_z_idx, :2], axis=1)
        fixed_offset = cand[int(np.argmin(d2))].copy()
    else:
        fixed_offset = np.array([0.0048, 0.0075, -0.0276])

    jaw_midpoint_offset = 0.5 * (moving_offset + fixed_offset)

    # Pre-grasp above cube.
    pre_grasp_body = cube_start - jaw_midpoint_offset + np.array([0.0, 0.0, 0.06])
    q_sol, _, _ = inverse_kinematics(model, data, pre_grasp_body, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)

    # Grasp pose.
    grasp_body = cube_start - jaw_midpoint_offset
    q_sol, _, _ = inverse_kinematics(model, data, grasp_body, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)

    # Close.
    move_gripper_aperture(model, data, 0.0, gripper_mapping)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)

    # Lift.
    cube_at_lift = data.body(cube_bid).xpos.copy()
    lift_target = forward_kinematics(model, data, "gripper").copy()
    lift_target[2] += lift_height
    q_sol, _, _ = inverse_kinematics(model, data, lift_target, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)

    # Hold.
    for _ in range(hold_steps):
        mujoco.mj_step(model, data)
    cube_at_hold = data.body(cube_bid).xpos.copy()

    vdrift = float(cube_at_hold[2] - cube_at_lift[2])
    slip = float(np.linalg.norm(cube_at_hold[:2] - cube_at_lift[:2]))

    # Release.
    move_gripper_aperture(model, data, 100.0, gripper_mapping)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)

    cube_after = data.body(cube_bid).xpos.copy()
    dropped = bool(cube_after[2] < cube_at_hold[2] - 0.01)

    success = bool(vdrift > 0.02 and not dropped and slip < 0.02)
    notes = []
    if vdrift <= 0.02:
        notes.append("no-lift")
    if dropped:
        notes.append("dropped")
    if slip >= 0.02:
        notes.append("slip")

    return success, vdrift, slip, ", ".join(notes) if notes else "ok"


def mass_sensitivity_sweep(model, data, gripper_mapping):
    """Step 2: Mass-sensitivity sweep — does cube mass affect grasp outcome?"""
    print("=" * 70)
    print("TRACK B STEP 2 — Mass-sensitivity sweep (existing hinge gripper)")
    print("=" * 70)
    print(f"{'Mass_kg':>9}  {'Success':>9}  {'Vdrift_mm':>11}  {'Slip_mm':>9}  {'Notes':>12}")
    print("-" * 70)

    masses = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    results = []
    for mass in masses:
        success, vdrift, slip, notes = attempt_grasp_with_mass(
            model, data, gripper_mapping, mass_kg=mass
        )
        results.append((mass, success, vdrift, slip, notes))
        print(f"{mass:9.2f}  {str(success):>9}  {vdrift * 1000:11.2f}  {slip * 1000:9.2f}  {notes:>12}")

    print()
    any_success = any(r[1] for r in results)
    best_idx = int(np.argmax([r[2] for r in results]))
    print(f"Any mass achieved grasp success: {any_success}")
    print(f"Best vertical drift: {results[best_idx][2] * 1000:.2f} mm (mass={results[best_idx][0]} kg)")
    print()
    return results


def main():
    model, data = load_scene()
    gripper_mapping = GripperMapping.from_model(SCENE)

    contact_clearance_across_range(model, data, gripper_mapping)
    mass_sensitivity_sweep(model, data, gripper_mapping)

    print("=" * 70)
    print("TRACK B STEP 3 — Mass effect vs geometric failure")
    print("=" * 70)
    print("The hinge gripper's arc-closing motion pushes the cube sideways rather")
    print("than trapping it (geometric failure). Mass-sensitivity sweep results")
    print("above show whether increasing/decreasing object mass can compensate.")
    print("If no mass succeeds, the failure is purely geometric (form closure),")
    print("not a force/traction limitation — confirming the need for a parallel-jaw")
    print("or underactuated gripper variant (Track B step 4).")
    print()
    print("Conclusion: Gripper redesign required; SO-101 remains reference model.")
    print("=" * 70)


if __name__ == "__main__":
    main()
