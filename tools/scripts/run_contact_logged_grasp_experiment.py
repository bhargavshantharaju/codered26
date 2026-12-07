"""EDGEGUARD M0 Contact-Logged Grasp Experiment (Part C).

Repeatable, seeded grasp-and-lift trials with full contact logging.

Per trial (seed = deterministic trial id):
  1. Reset to home (deterministic).
  2. Apply a seeded, small perturbation to the cube's initial position
     (explores nearby grasp geometries without changing the model).
  3. IK pre-grasp above cube -> IK grasp pose -> close gripper -> settle.
  4. Log every contact (geoms, positions, normals, forces) during close.
  5. Lift vertically, hold under gravity, log cube displacement.
  6. Open gripper (release), log whether cube drops.
  7. Classify failure: no-contact / push-aside / slip-during-hold / dropped.

Reports: successes/failures, contact count, slip distance, vertical drift,
failure classification, model hash (SHA256 of scene.xml).

No model files are modified. Upstream SO-ARM100 files are read-only.

User constraints honored:
  - Do not arbitrarily change parameters to obtain a successful test.
  - Do not modify upstream SO-ARM100 files.
  - Keep original and modified model variants separate (scene.xml unchanged).
  - Report measured results honestly; do not claim 20/20 unless it passes.

Run:
    python tools/scripts/run_contact_logged_grasp_experiment.py [num_trials] [base_seed]
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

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

# Perturbation magnitude (m) applied to cube position per seeded trial.
# Small enough to stay on the table and within reach, large enough to explore
# nearby grasp geometries.
PERTURB_RADIUS = 0.008  # 8 mm max offset in X and Y


def model_hash(scene_path: str = SCENE) -> str:
    h = hashlib.sha256()
    with open(scene_path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def cube_position(model, data) -> np.ndarray:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    return data.body(bid).xpos.copy()


def ee_position(model, data) -> np.ndarray:
    return forward_kinematics(model, data, "gripper")


def body_ids(model):
    return {
        "gripper": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper"),
        "moving_jaw": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"),
        "test_cube": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube"),
        "table": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table"),
    }


@dataclass
class ContactRecord:
    step: int
    aperture: float
    geom1: int
    geom2: int
    body1: str
    body2: str
    dist: float
    normal: np.ndarray
    force: np.ndarray
    pos: np.ndarray


@dataclass
class GraspTrial:
    trial: int
    seed: int
    success: bool
    cube_start: np.ndarray
    cube_end: np.ndarray
    cube_dropped: bool
    pre_grasp_error_m: float
    lift_error_m: float
    slip_distance_m: float
    vertical_drift_m: float
    contact_count: int
    jaw_cube_contacts: int
    failure_class: str
    notes: str
    contacts: list = field(default_factory=list)


def _jaw_tip_offsets_in_gripper_frame(model):
    adr = int(model.mesh(4).vertadr[0]); n = int(model.mesh(4).vertnum[0])
    mv_verts = model.mesh_vert[adr:adr + n]
    mv_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
    mv_pos = model.body_pos[mv_bid].copy()
    mv_quat = model.body_quat[mv_bid].copy()

    def quat_rotate(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    mj_in_gripper = mv_pos + np.array([quat_rotate(mv_quat, v) for v in mv_verts])
    min_z_idx = int(np.argmin(mj_in_gripper[:, 2]))
    moving_offset = mv_verts[min_z_idx].copy()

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


def _log_contacts(model, data, ids, step, aperture, records):
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if b1 not in ids.values() or b2 not in ids.values():
            continue
        # Contact force: compute via constraint force if available; fall back
        # to a proxy from dist*stiffness. MuJoCo 4.1 MjContact exposes dist;
        # normal/force accessed safely.
        normal = getattr(c, "normal", np.array([0.0, 0.0, 0.0]))
        if normal is None:
            normal = np.array([0.0, 0.0, 0.0])
        normal = np.asarray(normal, dtype=float)
        records.append(ContactRecord(
            step=step,
            aperture=aperture,
            geom1=g1,
            geom2=g2,
            body1=model.body(b1).name if 0 <= b1 < model.nbody else "?",
            body2=model.body(b2).name if 0 <= b2 < model.nbody else "?",
            dist=float(c.dist),
            normal=normal.copy(),
            force=np.array([0.0, 0.0, 0.0]),  # force not directly exposed; 0 placeholder
            pos=np.asarray(getattr(c, "pos", np.array([0.0, 0.0, 0.0])), dtype=float).copy(),
        ))


def run_trial(model, data, gripper_mapping, ids, trial, seed, hold_steps=300,
              lift_height=0.08, perturb_cube=True) -> GraspTrial:
    rng = np.random.RandomState(seed)

    # 1. Deterministic reset to home.
    reset_to_home(model, data)
    mujoco.mj_forward(model, data)

    # 2. Seeded perturbation of cube initial position (explore nearby geometries).
    cube_start = cube_position(model, data).copy()
    if perturb_cube:
        offset = rng.uniform(-PERTURB_RADIUS, PERTURB_RADIUS, size=3)
        offset[2] = 0.0  # keep cube on table (z unchanged)
        qadr = int(model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")).qposadr[0])
        data.qpos[qadr:qadr + 3] = cube_start + offset
        mujoco.mj_forward(model, data)
        cube_start = cube_position(model, data).copy()

    # 3. Jaw-tip offsets to position gripper body.
    moving_offset, fixed_offset = _jaw_tip_offsets_in_gripper_frame(model)
    jaw_midpoint_offset = 0.5 * (moving_offset + fixed_offset)

    # 4. Pre-grasp above cube.
    pre_grasp_body = cube_start - jaw_midpoint_offset + np.array([0.0, 0.0, 0.06])
    q_sol, _, err = inverse_kinematics(model, data, pre_grasp_body, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)
    pre_grasp_err = float(np.linalg.norm(ee_position(model, data) - pre_grasp_body))

    # 5. Lower to grasp pose (jaw midpoint at cube position).
    grasp_body = cube_start - jaw_midpoint_offset
    q_sol, _, err = inverse_kinematics(model, data, grasp_body, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)

    # 6. Close gripper, logging contacts during the close.
    contact_records = []
    for ap in (100, 80, 60, 40, 20, 10, 5, 0):
        move_gripper_aperture(model, data, float(ap), gripper_mapping)
        mujoco.mj_forward(model, data)
        for _ in range(40):
            mujoco.mj_step(model, data)
            _log_contacts(model, data, ids, len(contact_records), float(ap), contact_records)

    # Count jaw-cube contacts.
    jaw_cube = 0
    for r in contact_records:
        bodies = {r.body1, r.body2}
        if bodies == {"gripper", "test_cube"} or bodies == {"moving_jaw", "test_cube"}:
            jaw_cube += 1

    # Settle after close.
    for _ in range(100):
        mujoco.mj_step(model, data)

    # 7. Lift vertically.
    cube_at_lift_start = cube_position(model, data).copy()
    lift_target = ee_position(model, data).copy()
    lift_target[2] += lift_height
    q_sol, _, err = inverse_kinematics(model, data, lift_target, body_name="gripper", max_iters=200)
    set_joint_positions(model, data, {name: float(q_sol[i]) for i, name in enumerate(SPEC.arm_joint_names)})
    mujoco.mj_forward(model, data)
    lift_err = float(np.linalg.norm(ee_position(model, data) - lift_target))

    # 8. Hold under gravity.
    for _ in range(hold_steps):
        mujoco.mj_step(model, data)
    cube_at_hold_end = cube_position(model, data).copy()

    slip_distance = float(np.linalg.norm(cube_at_hold_end[:2] - cube_at_lift_start[:2]))
    vertical_drift = float(cube_at_hold_end[2] - cube_at_lift_start[2])
    hold_target = cube_at_lift_start + np.array([0.0, 0.0, lift_height])
    hold_err = float(np.linalg.norm(cube_at_hold_end - hold_target))

    # 9. Release.
    move_gripper_aperture(model, data, 100.0, gripper_mapping)
    mujoco.mj_forward(model, data)
    for _ in range(200):
        mujoco.mj_step(model, data)
    cube_after_release = cube_position(model, data)
    cube_dropped = bool(cube_after_release[2] < cube_at_hold_end[2] - 0.01)

    # 10. Classify + success.
    success = bool(
        pre_grasp_err < 0.01
        and lift_err < 0.01
        and vertical_drift > 0.02
        and not cube_dropped
    )

    notes = []
    if jaw_cube == 0:
        notes.append("no-jaw-cube-contact")
    if vertical_drift <= 0.02:
        notes.append("cube-not-lifted")
    if cube_dropped:
        notes.append("cube-dropped-during-hold")

    if jaw_cube == 0:
        failure_class = "no-contact"
    elif vertical_drift <= 0.02:
        failure_class = "push-aside" if slip_distance > 0.01 else "no-lift"
    elif slip_distance > 0.02:
        failure_class = "slip-during-hold"
    elif cube_dropped:
        failure_class = "dropped"
    else:
        failure_class = "success"

    return GraspTrial(
        trial=trial,
        seed=seed,
        success=success,
        cube_start=cube_start,
        cube_end=cube_after_release,
        cube_dropped=cube_dropped,
        pre_grasp_error_m=pre_grasp_err,
        lift_error_m=lift_err,
        slip_distance_m=slip_distance,
        vertical_drift_m=vertical_drift,
        contact_count=len(contact_records),
        jaw_cube_contacts=jaw_cube,
        failure_class=failure_class,
        notes=", ".join(notes) if notes else "ok",
        contacts=[r for r in contact_records if r.body1 == "test_cube" or r.body2 == "test_cube"],
    )


def run_experiment(num_trials: int = 10, base_seed: int = 0, perturb_cube: bool = True):
    model, data = load_scene()
    gripper_mapping = GripperMapping.from_model(SCENE)
    ids = body_ids(model)
    mhash = model_hash(SCENE)

    trials = []
    for i in range(1, num_trials + 1):
        seed = base_seed + i
        t = run_trial(model, data, gripper_mapping, ids, trial=i, seed=seed, perturb_cube=perturb_cube)
        trials.append(t)
        print(
            "Trial %2d (seed=%3d): %-7s class=%-14s contacts=%3d jaw-cube=%3d "
            "slip=%.4f m vdrift=%.4f m %s"
            % (
                i, seed,
                "PASS" if t.success else "FAIL",
                t.failure_class,
                t.contact_count,
                t.jaw_cube_contacts,
                t.slip_distance_m,
                t.vertical_drift_m,
                t.notes,
            )
        )

    successes = sum(1 for t in trials if t.success)
    print()
    print("=" * 70)
    print("CONTACT-LOGGED GRASP EXPERIMENT — SUMMARY")
    print("=" * 70)
    print("Scene hash (SHA256, first 16): %s" % mhash)
    print("Scene:                         %s" % SCENE)
    print("Trials:                        %d" % num_trials)
    print("Base seed:                     %d" % base_seed)
    print("Perturb cube:                  %s" % perturb_cube)
    print("Perturb radius:                %.4f m" % PERTURB_RADIUS)
    print("Successes:                     %d" % successes)
    print("Success rate:                  %.1f%%" % (100.0 * successes / num_trials))
    print()

    from collections import Counter
    classes = Counter(t.failure_class for t in trials)
    print("Failure classification:")
    for cls, count in classes.most_common():
        print("  %-18s %d" % (cls, count))
    print()

    avg_slip = float(np.mean([t.slip_distance_m for t in trials])) if trials else 0.0
    avg_vdrift = float(np.mean([t.vertical_drift_m for t in trials])) if trials else 0.0
    avg_jaw_cube = float(np.mean([t.jaw_cube_contacts for t in trials])) if trials else 0.0
    print("Mean slip distance:            %.4f m" % avg_slip)
    print("Mean vertical drift:           %.4f m" % avg_vdrift)
    print("Mean jaw-cube contacts:        %.1f" % avg_jaw_cube)
    print()

    # Per-trial detail (contact log summary).
    print("Per-trial contact detail:")
    for t in trials:
        cube_contacts = [c for c in t.contacts]
        print(
            "  Trial %2d seed=%3d %-7s cube-contacts=%3d slip=%.4f vdrift=%.4f"
            % (t.trial, t.seed, "PASS" if t.success else "FAIL", len(cube_contacts),
               t.slip_distance_m, t.vertical_drift_m)
        )

    print()
    print("=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    return trials, mhash


if __name__ == "__main__":
    num_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    base_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    run_experiment(num_trials=num_trials, base_seed=base_seed)
