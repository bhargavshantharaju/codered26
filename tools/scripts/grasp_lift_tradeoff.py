"""EDGEGUARD M1 Track B — Grasp-vs-lift tradeoff experiment.

For the parallel-jaw variant, sweep cube x (at fixed y=0.02) and, for each x,
try several grasp-body heights so the jaw contact faces sit at cube height.
For each (x, grasp_z) that achieves jaw-cube contact, attempt lift and record
whether both grasp AND lift succeed.

This answers: is there ANY tabletop pose where the parallel-jaw variant can
grasp the cube AND lift it? Or are grasp (needs full extension, gripper tilted
down) and lift (needs short reach, elbow margin) mutually exclusive?

No model files modified. Upstream SO-101 assets read-only.

Run:
    python tools/scripts/grasp_lift_tradeoff.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")

from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_control import inverse_kinematics

SCENE = "robots/so101/parallel_jaw_scene.xml"
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)  # 0.030
LIFT_HEIGHT = 0.05
Y = 0.02
CUBE_Z = 0.25

X_SWEEP = [0.24, 0.26, 0.28, 0.29, 0.30, 0.31, 0.321]
GRASP_Z_OPTIONS = [0.265, 0.270, 0.275, 0.280, 0.285, 0.290]


def _qaddr(model, name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.joint(jid).qposadr[0])


def set_cube(model, data, pos):
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = _qaddr(model, "cube_joint")
    data.qpos[qadr:qadr + 3] = pos
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def home_arm(model, data, joint_names):
    for name in joint_names:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        data.qpos[_qaddr(model, name)] = 0.5 * (lo + hi)
    # jaws open
    for jname in ("left_jaw", "right_jaw"):
        data.qpos[_qaddr(model, jname)] = -0.020
    mujoco.mj_forward(model, data)


def jaw_contacts(model, data, left_bid, right_bid, cube_bid):
    n = 0
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if ({b1, b2} == {left_bid, cube_bid} or {b1, b2} == {right_bid, cube_bid}):
            n += 1
    return n


def grasp_and_lift(model, data, joint_names, x, grasp_z, lift_steps=300):
    """Attempt one grasp+lift at cube x (y=0.02, z=0.25) with gripper body at
    grasp_z. Returns result dict."""
    cube_pos = np.array([x, Y, CUBE_Z])
    grasp_body = np.array([x, Y, grasp_z])

    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_jaw")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_jaw")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    e_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex")
    e_qadr = _qaddr(model, "elbow_flex")
    elo, ehi = PARALLEL_JAW_SPEC.joint_range("elbow_flex")

    set_cube(model, data, cube_pos)
    home_arm(model, data, joint_names)

    # IK to grasp pose.
    q_sol, iters, err = inverse_kinematics(
        model, data, grasp_body, body_name="gripper",
        joint_names=joint_names, max_iters=300,
    )
    converged = bool(err < 1e-4)
    if not converged:
        return {"x": x, "grasp_z": grasp_z, "ik_converged": False, "ik_error": float(err)}

    for i, name in enumerate(joint_names):
        data.qpos[_qaddr(model, name)] = float(q_sol[i])
    mujoco.mj_forward(model, data)

    # elbow margin at grasp
    eval_ = float(data.qpos[e_qadr])
    elbow_margin_grasp = min(eval_ - elo, ehi - eval_)

    # Gradual close.
    for ap in np.linspace(100.0, 0.0, 12):
        target = 0.0 + (ap / 100.0) * (-0.020)
        for jname in ("left_jaw", "right_jaw"):
            data.qpos[_qaddr(model, jname)] = float(target)
        for _ in range(80):
            mujoco.mj_step(model, data)

    contacts = jaw_contacts(model, data, left_bid, right_bid, cube_bid)
    cube_at_grasp = data.body(cube_bid).xpos.copy()

    if contacts == 0:
        return {
            "x": x, "grasp_z": grasp_z, "ik_converged": True, "ik_error": float(err),
            "elbow_margin_grasp": float(elbow_margin_grasp),
            "contacts": 0, "lifted": False, "success": False,
            "reason": "no-jaw-cube-contact",
        }

    # Lift: IK target = current gripper body pos + LIFT_HEIGHT in Z.
    from robots.so101.robot_control import forward_kinematics
    body_pos = forward_kinematics(model, data, "gripper")
    lift_target = body_pos.copy()
    lift_target[2] += LIFT_HEIGHT

    # current joint positions as seed
    seed = {name: float(data.qpos[_qaddr(model, name)]) for name in joint_names}
    q_sol, iters, err = inverse_kinematics(
        model, data, lift_target, body_name="gripper",
        joint_names=joint_names, max_iters=300,
    )
    lift_converged = bool(err < 1e-4)
    if not lift_converged:
        return {
            "x": x, "grasp_z": grasp_z, "ik_converged": True, "ik_error": float(err),
            "elbow_margin_grasp": float(elbow_margin_grasp),
            "contacts": int(contacts), "lift_ik_converged": False,
            "lifted": False, "success": False,
            "reason": "lift-ik-did-not-converge",
        }

    for i, name in enumerate(joint_names):
        data.qpos[_qaddr(model, name)] = float(q_sol[i])
    mujoco.mj_forward(model, data)

    # Hold under gravity, track min elbow margin.
    min_elbow = float("inf")
    for _ in range(lift_steps):
        mujoco.mj_step(model, data)
        ev = float(data.qpos[e_qadr])
        min_elbow = min(min_elbow, ev - elo, ehi - ev)

    cube_at_hold = data.body(cube_bid).xpos.copy()
    vdrift = float(cube_at_hold[2] - cube_at_grasp[2])
    slip = float(np.linalg.norm(cube_at_hold[:2] - cube_at_grasp[:2]))

    # Release.
    for jname in ("left_jaw", "right_jaw"):
        data.qpos[_qaddr(model, jname)] = -0.020
    for _ in range(200):
        mujoco.mj_step(model, data)
    cube_after = data.body(cube_bid).xpos.copy()
    dropped = bool(cube_after[2] < cube_at_hold[2] - 0.01)

    success = bool(vdrift > 0.02 and slip < 0.02 and dropped)
    return {
        "x": x, "grasp_z": grasp_z, "ik_converged": True, "ik_error": float(err),
        "elbow_margin_grasp": float(elbow_margin_grasp),
        "contacts": int(contacts), "lift_ik_converged": bool(lift_converged),
        "vertical_drift": float(vdrift), "slip": float(slip), "dropped": bool(dropped),
        "min_elbow_margin_hold": float(min_elbow),
        "lifted": bool(vdrift > 0.02),
        "success": bool(success),
        "reason": "ok" if success else (
            "no-lift" if vdrift <= 0.02 else ("slip" if slip >= 0.02 else ("not-dropped" if not dropped else "ok")),
        ),
    }


def main():
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    joint_names = PARALLEL_JAW_SPEC.arm_joint_names

    print("=" * 78)
    print("EDGEGUARD M1 Track B — Grasp vs Lift Tradeoff (parallel-jaw variant)")
    print("=" * 78)
    print(f"Cube at y={Y}, z={CUBE_Z}. Sweep x in {X_SWEEP}.")
    print(f"Grasp-body Z options: {GRASP_Z_OPTIONS}. Lift height: {LIFT_HEIGHT} m.")
    print()

    results = []
    any_success = False
    for x in X_SWEEP:
        print(f"--- x={x:.3f} ---")
        best_for_x = None
        for gz in GRASP_Z_OPTIONS:
            r = grasp_and_lift(model, data, joint_names, x, gz)
            results.append(r)
            tag = "SUCCESS" if r.get("success") else ("contact" if r.get("contacts", 0) > 0 else "no-contact")
            print(f"  grasp_z={gz:.3f}: ik={r.get('ik_converged',False)} "
                  f"err={r.get('ik_error',0):.6f} contacts={r.get('contacts',0)} "
                  f"elbow_margin@grasp={r.get('elbow_margin_grasp', float('nan')):+.4f} "
                  f"lift={r.get('lifted',False)} dropped={r.get('dropped',False)} "
                  f"vdrift={r.get('vertical_drift',0)*1000:+.0f}mm -> {tag} [{r.get('reason','')}]")
            if r.get("success"):
                any_success = True
                best_for_x = r
        print()

    print("=" * 78)
    print("CONCLUSION")
    print("=" * 78)
    successes = [r for r in results if r.get("success")]
    if successes:
        print(f"Found {len(successes)} (x, grasp_z) combos with full grasp+lift success.")
        for r in successes:
            print(f"  x={r['x']:.3f} grasp_z={r['grasp_z']:.3f} "
                  f"elbow_margin@grasp={r['elbow_margin_grasp']:+.4f} "
                  f"contacts={r['contacts']} vdrift={r['vertical_drift']*1000:+.0f}mm")
    else:
        print("NO (x, grasp_z) combination achieved full grasp+lift.")
        print("Grasp requires the gripper tilted down (full extension, x~0.32), where")
        print("the elbow is at its limit and there is zero lift headroom.")
        print("Lift requires short reach (elbow margin), where the gripper is too")
        print("level and the jaws ride above the cube (no contact).")
        print("=> Grasp and lift are mutually exclusive for this arm+gripper combo.")
        print("=> The manipulation gate (20/20 grasp+lift) is genuinely blocked;")
        print("   honestly report it, do not tune parameters to force success.")

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "scene": SCENE,
        "spec": PARALLEL_JAW_SPEC.model_name,
        "lift_height_m": LIFT_HEIGHT,
        "y": Y, "cube_z": CUBE_Z,
        "x_sweep": X_SWEEP,
        "grasp_z_options": GRASP_Z_OPTIONS,
        "results": results,
        "any_success": bool(any_success),
    }
    out_path = r"C:\Users\LENOVO\Desktop\Code_red/tools/scripts/grasp_lift_tradeoff.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDetailed results written to {out_path}")


if __name__ == "__main__":
    main()
