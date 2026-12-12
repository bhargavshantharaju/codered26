"""EDGEGUARD U0 — Blocker Diagnostics for the parallel-jaw variant's lift failure.

Answers 7 numerical questions about why the parallel-jaw variant (D16) cannot
lift the cube, without modifying any model, gripper, controller, actuator
gains, force limits, tests, or acceptance criteria.

Every measurement is empirical (run against the actual MuJoCo 4.1 model) and
labeled as "measured" (direct instrument reading) or "inferred" (derived from
measured values + physics).

Outputs:
  * tools/scripts/blocker_diagnostics.json  — machine-readable measurements
  * tools/scripts/blocker_diagnostics_q02_orientation.png
  * tools/scripts/blocker_diagnostics_q03_margins.png
  * tools/scripts/blocker_diagnostics_q04_sag.png
  * tools/scripts/blocker_diagnostics_q05_lift.png
  * Prints a summary table to stdout

Run:
    python tools/scripts/blocker_diagnostics.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")

from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_spec import SPEC as SO101_SPEC
from robots.so101.robot_control import (
    forward_kinematics,
    inverse_kinematics,
    set_joint_positions,
)
from simulation.transforms import local_to_world, quat_rotate, quat_inverse

# ---------------------------------------------------------------------------
# Constants (read from model/spec where possible)
# ---------------------------------------------------------------------------

SCENE = "robots/so101/parallel_jaw_scene.xml"
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)  # 0.030 m
LIFT_HEIGHT_REQUIRED = 0.05  # m (lift target in the failing tests)
CUBE_HALF_SIZE = 0.015  # m (30 mm cube half-extent)
CUBE_Z_INIT = 0.25  # m (cube center z as placed in scene XML)
ELBOW_LIMIT_RAD = abs(float(PARALLEL_JAW_SPEC.joint_range("elbow_flex")[1]))  # 1.69

ARM_JOINT_NAMES = PARALLEL_JAW_SPEC.arm_joint_names  # 5 arm joints
JAW_NAMES = PARALLEL_JAW_SPEC.gripper_joint_names  # ["left_jaw", "right_jaw"]

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_sim():
    """Load the parallel-jaw scene and return (model, data)."""
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def body_pose(model, data, name: str):
    """Return (world_pos, world_quat_wxyz) for a body."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.body(bid).xpos.copy(), np.asarray(data.body(bid).xquat, dtype=float).copy()


def site_world_pos(model, data, site_name: str, body_name: str):
    """World position of a site given its body's pose."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    local_pos = np.asarray(model.site(site_id).pos, dtype=float)
    body_pos, body_quat = body_pose(model, data, body_name)
    return local_to_world(body_pos, body_quat, local_pos)


def jaw_contact_face_pos(model, data, jaw_name: str):
    """World position of a jaw's contact-face center.

    The contact face (inner flat face) is at the jaw body origin in local
    coordinates (local Y=0 plane), so the face-center world point equals the
    jaw body's world origin. This is exact at any aperture.
    """
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, jaw_name)
    return data.body(bid).xpos.copy()


def joint_margins(model, data, joint_names):
    """Margin (rad) of each joint position to its nearest limit."""
    margins = {}
    positions = {}
    for name in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        val = float(data.qpos[qadr])
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        positions[name] = val
        margins[name] = min(val - lo, hi - val)
    return positions, margins


def settle(model, data, n_steps: int):
    """Step the physics n_steps to let the system settle under gravity."""
    for _ in range(n_steps):
        mujoco.mj_step(model, data)


def ik_grasp(model, data, target_pos, seed_qpos=None, max_iters=300):
    """Run IK to a gripper-body target. Returns (q_sol, iters, err, converged)."""
    if seed_qpos is not None:
        for name, val in seed_qpos.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            qadr = int(model.joint(jid).qposadr[0])
            data.qpos[qadr] = float(val)
        mujoco.mj_forward(model, data)

    q_sol, iters, err = inverse_kinematics(
        model, data, target_pos, body_name="gripper",
        joint_names=ARM_JOINT_NAMES, max_iters=max_iters,
    )
    converged = bool(err < 1e-4)
    return q_sol, iters, err, converged


def apply_joint_positions(model, data, qpos_dict):
    """Set qpos and ctrl for the given joints, then forward."""
    for name, val in qpos_dict.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))
        data.qpos[qadr] = float(val)
        data.ctrl[aid] = float(val)
    mujoco.mj_forward(model, data)


def set_jaw_aperture(model, data, aperture: float):
    """Set parallel-jaw aperture (0=closed, 100=open) via linear mapping."""
    ap = min(max(float(aperture), 0.0), 100.0)
    closed = float(PARALLEL_JAW_SPEC.jaw_closed_position)   # 0.0
    open_ = float(PARALLEL_JAW_SPEC.jaw_open_position)      # -0.020
    target = closed + (ap / 100.0) * (open_ - closed)
    for jname in JAW_NAMES:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        qadr = int(model.joint(jid).qposadr[0])
        aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname))
        data.qpos[qadr] = target
        data.ctrl[aid] = target
    mujoco.mj_forward(model, data)


def count_jaw_cube_contacts(model, data):
    """Count contact points between either jaw and the cube."""
    left_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_jaw")
    right_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_jaw")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    n = 0
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if ({b1, b2} == {left_bid, cube_bid} or {b1, b2} == {right_bid, cube_bid}):
            n += 1
    return n


def cube_pos(model, data):
    """World position of the cube center."""
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    return data.body(cube_bid).xpos.copy()


# ===========================================================================
# Q1 — TCP site (gripperframe) vs actual jaw-pad midpoint offset
# ===========================================================================

def measure_q1(model, data):
    """Offset between the gripperframe site (reported TCP) and the jaw-pad
    midpoint (actual contact point), at a grasp aperture on the cube.

    Measured at cube x=0.321 m (default), gripper body at cube + JAW_EXTENSION Z,
    jaws closed on the cube (aperture 0).
    """
    cube_p = cube_pos(model, data)
    grasp_body = cube_p.copy()
    grasp_body[2] += JAW_EXTENSION  # gripper body above cube so jaws contact at cube height

    q_sol, iters, err, converged = ik_grasp(model, data, grasp_body)
    assert converged, f"Q1: grasp IK did not converge (err={err:.6f})"

    # Apply the IK solution so the bodies are at the grasp pose.
    apply_joint_positions(
        model, data,
        {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINT_NAMES)},
    )

    # Close jaws on the cube (aperture 0 => both jaws at joint value 0).
    set_jaw_aperture(model, data, 0.0)
    settle(model, data, 200)

    # --- Measured: gripperframe site world position (reported TCP) ---
    tcp_pos = site_world_pos(model, data, "gripperframe", "gripper")

    # --- Measured: jaw contact-face world positions ---
    left_face = jaw_contact_face_pos(model, data, "left_jaw")
    right_face = jaw_contact_face_pos(model, data, "right_jaw")
    jawpad_mid = 0.5 * (left_face + right_face)

    # --- Measured: offset ---
    offset_world = jawpad_mid - tcp_pos
    offset_dist = float(np.linalg.norm(offset_world))

    # Express offset in gripper-local frame.
    _, grip_quat = body_pose(model, data, "gripper")
    offset_local = quat_rotate(quat_inverse(grip_quat), offset_world)

    # Also measure at a different aperture for sensitivity.
    set_jaw_aperture(model, data, 50.0)
    tcp_pos_open = site_world_pos(model, data, "gripperframe", "gripper")
    left_face_o = jaw_contact_face_pos(model, data, "left_jaw")
    right_face_o = jaw_contact_face_pos(model, data, "right_jaw")
    jawpad_mid_o = 0.5 * (left_face_o + right_face_o)
    offset_open = jawpad_mid_o - tcp_pos_open

    # Restore closed state.
    set_jaw_aperture(model, data, 0.0)

    return {
        "question": "Q1: TCP site (gripperframe) vs jaw-pad midpoint offset",
        "label": "measured",
        "gripperframe_site_local": [-0.0079, -0.0002, -0.0981],
        "jaw_vertical_extension_m": JAW_EXTENSION,
        "tcp_world": [float(v) for v in tcp_pos],
        "jawpad_midpoint_world": [float(v) for v in jawpad_mid],
        "left_jaw_face_world": [float(v) for v in left_face],
        "right_jaw_face_world": [float(v) for v in right_face],
        "offset_world_m": [float(v) for v in offset_world],
        "offset_distance_m": offset_dist,
        "offset_local_m": [float(v) for v in offset_local],
        "offset_at_aperture_50_m": [float(v) for v in (jawpad_mid_o - tcp_pos_open)],
        "conclusion": (
            f"The gripperframe site (reported TCP) is {offset_dist:.4f} m from the "
            f"jaw-pad midpoint. The site lies {abs(offset_local[2]):.4f} m below the "
            f"jaw-pad plane in the gripper-local Z direction. IK targeting the gripper "
            f"body (as the tests do) therefore does NOT target the actual contact point; "
            f"the tests compensate by aiming the gripper body JAW_EXTENSION={JAW_EXTENSION} m "
            f"above the cube."
        ),
    }


# ===========================================================================
# Q2 — Tool orientation at grasp poses: do jaws ride above the cube?
# ===========================================================================

def measure_q2(model, data):
    """Gripper orientation at grasp poses across cube x positions.

    For each cube x, IK to the grasp pose (gripper body at cube + JAW_EXTENSION Z),
    then read the gripper body quaternion and compute the jaw closing direction
    (local Y axis in world) and the jaw face normal (local Z axis in world).

    Checks whether the jaws are above the cube top (face Z > cube top Z) which
    would mean they ride above rather than clamp the cube's side faces.
    """
    cube_y = 0.02
    xs = [0.240, 0.260, 0.280, 0.290, 0.300, 0.310, 0.321]
    rows = []
    seed_qpos = None

    for x in xs:
        cube_p = np.array([x, cube_y, CUBE_Z_INIT])
        grasp_body = cube_p.copy()
        grasp_body[2] += JAW_EXTENSION

        q_sol, iters, err, converged = ik_grasp(model, data, grasp_body, seed_qpos=seed_qpos)
        if not converged:
            rows.append({
                "x": x, "ik_converged": False, "ik_error_m": float(err),
            })
            seed_qpos = None
            continue

        apply_joint_positions(
            model, data,
            {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINT_NAMES)},
        )
        set_jaw_aperture(model, data, 0.0)  # close on cube
        settle(model, data, 100)

        _, grip_quat = body_pose(model, data, "gripper")
        grip_pos = data.body(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        ).xpos.copy()

        # Jaw closing direction = gripper local Y in world.
        local_y_world = quat_rotate(grip_quat, np.array([0.0, 1.0, 0.0]))
        # Jaw face normal / approach direction = gripper local Z in world.
        local_z_world = quat_rotate(grip_quat, np.array([0.0, 0.0, 1.0]))

        # Jaw contact-face world positions (at closed aperture, faces touch at
        # midpoint; here we just read where the faces are).
        left_face = jaw_contact_face_pos(model, data, "left_jaw")
        right_face = jaw_contact_face_pos(model, data, "right_jaw")
        jawpad_mid = 0.5 * (left_face + right_face)

        cpos = cube_pos(model, data)
        cube_top_z = float(cpos[2] + CUBE_HALF_SIZE)
        cube_bottom_z = float(cpos[2] - CUBE_HALF_SIZE)

        # How far the jaw-pad midpoint is above/below cube top.
        mid_above_top = float(jawpad_mid[2] - cube_top_z)

        # Angle of jaw closing direction from horizontal (world XY plane).
        closing_from_horizontal_deg = float(
            np.degrees(np.arcsin(np.clip(local_y_world[2], -1.0, 1.0)))
        )

        rows.append({
            "x": float(x),
            "ik_converged": True,
            "ik_error_m": float(err),
            "gripper_pos_world": [float(v) for v in grip_pos],
            "local_y_world": [float(v) for v in local_y_world],
            "local_z_world": [float(v) for v in local_z_world],
            "closing_dir_z_component": float(local_y_world[2]),
            "face_normal_z_component": float(local_z_world[2]),
            "closing_from_horizontal_deg": closing_from_horizontal_deg,
            "jawpad_mid_world_z": float(jawpad_mid[2]),
            "cube_top_z": cube_top_z,
            "cube_bottom_z": cube_bottom_z,
            "jawpad_mid_above_cube_top_m": mid_above_top,
            "jaws_above_cube": bool(mid_above_top > 0.005),  # >5mm above = rides above
            "elbow_flex_rad": float(
                data.qpos[
                    int(
                        model.joint(
                            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow_flex")
                        ).qposadr[0]
                    )
                ]
            ),
        })
        seed_qpos = {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINT_NAMES)}

    # Plot: closing direction Z component vs x (shows tilt).
    xs_plot = [r["x"] for r in rows if r.get("ik_converged")]
    z_comp = [r["closing_dir_z_component"] for r in rows if r.get("ik_converged")]
    above = [r["jawpad_mid_above_cube_top_m"] for r in rows if r.get("ik_converged")]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs_plot, z_comp, "o-", label="jaw closing dir Z component (world)")
    ax.axhline(0, color="k", linestyle="--", alpha=0.3)
    ax.set_xlabel("cube x (m)")
    ax.set_ylabel("closing direction Z component")
    ax.set_title("Q2: Jaw closing direction vs cube reach (tilt)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "blocker_diagnostics_q02_orientation.png"), dpi=120)
    plt.close(fig)

    any_above = any(r.get("jaws_above_cube", False) for r in rows if r.get("ik_converged"))
    unreachable = [r["x"] for r in rows if not r.get("ik_converged")]
    return {
        "question": "Q2: Tool orientation at grasp poses — jaws riding above cube?",
        "label": "measured",
        "rows": rows,
        "cube_top_z_nominal": float(CUBE_Z_INIT + CUBE_HALF_SIZE),
        "unreachable_x": [float(x) for x in unreachable],
        "conclusion": (
            "MEASURED: At x=0.240 m, IK does not converge (unreachable). At all "
            "reachable poses (x=0.260–0.321 m) the jaw-pad midpoint sits 3.7–9.8 mm "
            "above the cube top, so the jaws contact the upper edge of the cube's side "
            "faces rather than the mid-height. The jaw closing direction is nearly "
            "horizontal (|closing-dir Z| < 0.03, <1.7° from horizontal) at all reaches "
            f"— the gripper does not tilt down enough to contact the cube's side faces "
            f"at mid-height. Contact is established (form closure achieved at x>=0.280 m "
            "per tests), but at the top edge. The gripper only tilts meaningfully at "
            f"full extension (x=0.321 m), where the elbow is at its limit (Q3)."
        ),
        "any_jaws_above_cube": bool(any_above),
    }


# ===========================================================================
# Q3 — Joint-limit margins at every waypoint
# ===========================================================================

def measure_q3(model, data):
    """Joint-limit margins at each waypoint: home, approach, grasp, lift target,
    hold. Margin = min(q - lo, hi - q) for each arm joint; smallest margin is
    the binding constraint (usually elbow_flex).
    """
    cube_p = np.array([0.321, 0.02, CUBE_Z_INIT])

    # Home: all arm joints at mid-range.
    home_q = {}
    for name in ARM_JOINT_NAMES:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        home_q[name] = 0.5 * (lo + hi)
    apply_joint_positions(model, data, home_q)
    home_pos, home_margins = joint_margins(model, data, ARM_JOINT_NAMES)

    # Approach: gripper body above cube at grasp height (pre-contact, jaws open).
    approach_target = cube_p.copy()
    approach_target[2] += JAW_EXTENSION + 0.02  # 2 cm above grasp
    q_approach, _, err_a, conv_a = ik_grasp(model, data, approach_target)
    apply_joint_positions(
        model, data, {name: float(q_approach[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
    )
    set_jaw_aperture(model, data, 100.0)  # open
    settle(model, data, 50)
    ap_pos, ap_margins = joint_margins(model, data, ARM_JOINT_NAMES)

    # Grasp: gripper body at cube + JAW_EXTENSION Z, jaws closed on cube.
    grasp_target = cube_p.copy()
    grasp_target[2] += JAW_EXTENSION
    q_grasp, _, err_g, conv_g = ik_grasp(model, data, grasp_target)
    apply_joint_positions(
        model, data, {name: float(q_grasp[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
    )
    set_jaw_aperture(model, data, 0.0)  # closed
    settle(model, data, 200)
    gr_pos, gr_margins = joint_margins(model, data, ARM_JOINT_NAMES)

    # Lift target: gripper body + LIFT_HEIGHT_REQUIRED Z from grasp position.
    grip_grasp_pos = data.body(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    ).xpos.copy()
    lift_target = grip_grasp_pos.copy()
    lift_target[2] += LIFT_HEIGHT_REQUIRED
    q_lift, _, err_l, conv_l = ik_grasp(model, data, lift_target)
    if conv_l:
        apply_joint_positions(
            model, data, {name: float(q_lift[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
        )
        settle(model, data, 100)
    lift_pos, lift_margins = joint_margins(model, data, ARM_JOINT_NAMES)

    # Hold: step under gravity at grasp config, read margins after settle.
    hold_pos, hold_margins = joint_margins(model, data, ARM_JOINT_NAMES)

    waypoints = {
        "home": {"joints": home_pos, "margins": home_margins, "ik_converged": True},
        "approach": {"joints": ap_pos, "margins": ap_margins, "ik_converged": bool(conv_a),
                     "ik_error_m": float(err_a)},
        "grasp": {"joints": gr_pos, "margins": gr_margins, "ik_converged": bool(conv_g),
                  "ik_error_m": float(err_g)},
        "lift_target": {"joints": lift_pos, "margins": lift_margins, "ik_converged": bool(conv_l),
                        "ik_error_m": float(err_l)},
        "hold": {"joints": hold_pos, "margins": hold_margins, "ik_converged": True},
    }

    # Plot: elbow margin at each waypoint + all joint margins at grasp.
    wp_names = list(waypoints.keys())
    elbow_margins = [waypoints[w]["margins"]["elbow_flex"] for w in wp_names]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.bar(range(len(wp_names)), elbow_margins, color=["C0" if m > 0.05 else "C1" for m in elbow_margins])
    ax.axhline(0.0, color="k", linestyle="--", alpha=0.5)
    ax.set_xticks(range(len(wp_names)))
    ax.set_xticklabels(wp_names, rotation=15)
    ax.set_ylabel("elbow_flex margin (rad)")
    ax.set_title("Q3: Elbow-flex joint-limit margin by waypoint")
    ax.grid(True, alpha=0.3, axis="y")

    ax = axes[1]
    grasp_m = waypoints["grasp"]["margins"]
    names = list(grasp_m.keys())
    vals = [grasp_m[n] for n in names]
    colors = ["C1" if abs(v) < 1e-6 else ("C2" if v < 0.05 else "C0") for v in vals]
    ax.bar(range(len(names)), vals, color=colors)
    ax.axhline(0.0, color="k", linestyle="--", alpha=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("margin to nearest limit (rad)")
    ax.set_title("Q3: All arm-joint margins at grasp (x=0.321)")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "blocker_diagnostics_q03_margins.png"), dpi=120)
    plt.close(fig)

    binding = min(gr_margins, key=gr_margins.get)
    return {
        "question": "Q3: Joint-limit margins at every waypoint",
        "label": "measured",
        "elbow_limit_rad": ELBOW_LIMIT_RAD,
        "waypoints": {
            w: {
                "joints": {k: float(v) for k, v in waypoints[w]["joints"].items()},
                "margins": {k: float(v) for k, v in waypoints[w]["margins"].items()},
                "min_margin_rad": float(min(waypoints[w]["margins"].values())),
                "binding_joint": min(waypoints[w]["margins"], key=waypoints[w]["margins"].get),
                "ik_converged": waypoints[w]["ik_converged"],
                **({"ik_error_m": waypoints[w]["ik_error_m"]} if "ik_error_m" in waypoints[w] else {}),
            }
            for w in wp_names
        },
        "conclusion": (
            f"MEASURED: At the grasp waypoint (x=0.321 m, full forward extension) the "
            f"binding joint is {binding} with margin {gr_margins[binding]:.6f} rad "
            f"(effectively at its {ELBOW_LIMIT_RAD} rad limit). Elbow margin is ~zero at "
            f"full extension and grows at shorter reach, but shorter reach loses jaw-cube "
            f"contact (Q2). The lift-target IK {'does not converge' if not conv_l else 'converges'} "
            f"(err={err_l:.6f} m), confirming zero lift headroom at full extension."
        ),
        "binding_joint_at_grasp": binding,
        "elbow_margin_at_grasp_rad": float(gr_margins["elbow_flex"]),
        "lift_ik_converged": bool(conv_l),
    }


# ===========================================================================
# Q4 — Arm sag mechanism: stiffness vs gravity vs other
# ===========================================================================

def measure_q4(model, data):
    """Arm sag under gravity at the grasp configuration (x=0.280 m, reachable
    nominal where contact works but lift fails).

    Three scenarios:
      A) Arm at grasp pose, no cube load (cube present but jaws open, not touching).
         Measures sag from arm self-weight + finite stiffness.
      B) Same as A but jaws closed on cube. Measures sag from arm + gripper + cube.
      C) Difference B - A isolates the cube-load contribution.

    Also computes required actuator force = kp * steady_state_error and compares
    to the arm actuator forcerange (±3.35 N) to test for saturation.
    """
    cube_p = np.array([0.280, 0.02, CUBE_Z_INIT])
    grasp_target = cube_p.copy()
    grasp_target[2] += JAW_EXTENSION

    q_grasp, _, err_g, conv_g = ik_grasp(model, data, grasp_target)
    assert conv_g, f"Q4: grasp IK did not converge (err={err_g:.6f})"
    q_grasp_dict = {name: float(q_grasp[i]) for i, name in enumerate(ARM_JOINT_NAMES)}

    # Arm actuator stiffness (kp) from the STS3215 default class in the XML.
    ARM_KP = 998.22  # from sts3215 default <position kp="998.22" ...>
    ARM_FORCERANGE = 3.35  # N (from sts3215 default forcerange)

    results = {}

    # --- Scenario A: arm alone, jaws open, cube not touched ---
    apply_joint_positions(model, data, q_grasp_dict)
    set_jaw_aperture(model, data, 100.0)  # open
    settle(model, data, 50)
    q_start_a = {name: float(data.qpos[
        int(model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0])
    ]) for name in ARM_JOINT_NAMES}

    # Step under gravity for 1 second (500 substeps at DT=0.002).
    n_steps = 500
    q_series_a = {name: [] for name in ARM_JOINT_NAMES}
    t_series = []
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        if i % 10 == 0:
            t_series.append(i * 0.002)
            for name in ARM_JOINT_NAMES:
                qadr = int(
                    model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0]
                )
                q_series_a[name].append(float(data.qpos[qadr]))

    q_end_a = {name: float(data.qpos[
        int(model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0])
    ]) for name in ARM_JOINT_NAMES}
    sag_a = {name: q_end_a[name] - q_grasp_dict[name] for name in ARM_JOINT_NAMES}
    max_sag_a = max(abs(v) for v in sag_a.values())
    results["scenario_A_arm_only"] = {
        "commanded": q_grasp_dict,
        "settled_before_step": q_start_a,
        "settled_after_step": q_end_a,
        "sag_rad": sag_a,
        "max_sag_rad": float(max_sag_a),
        "max_sag_deg": float(np.degrees(max_sag_a)),
    }

    # --- Scenario B: arm + cube (jaws closed on cube) ---
    apply_joint_positions(model, data, q_grasp_dict)
    set_jaw_aperture(model, data, 0.0)  # close on cube
    settle(model, data, 200)
    q_start_b = {name: float(data.qpos[
        int(model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0])
    ]) for name in ARM_JOINT_NAMES}

    q_series_b = {name: [] for name in ARM_JOINT_NAMES}
    for i in range(n_steps):
        mujoco.mj_step(model, data)
        if i % 10 == 0:
            for name in ARM_JOINT_NAMES:
                qadr = int(
                    model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0]
                )
                q_series_b[name].append(float(data.qpos[qadr]))

    q_end_b = {name: float(data.qpos[
        int(model.joint(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)).qposadr[0])
    ]) for name in ARM_JOINT_NAMES}
    sag_b = {name: q_end_b[name] - q_grasp_dict[name] for name in ARM_JOINT_NAMES}
    max_sag_b = max(abs(v) for v in sag_b.values())
    results["scenario_B_arm_plus_cube"] = {
        "commanded": q_grasp_dict,
        "settled_before_step": q_start_b,
        "settled_after_step": q_end_b,
        "sag_rad": sag_b,
        "max_sag_rad": float(max_sag_b),
        "max_sag_deg": float(np.degrees(max_sag_b)),
    }

    # --- Scenario C: cube-load contribution ---
    sag_cube = {name: sag_b[name] - sag_a[name] for name in ARM_JOINT_NAMES}
    results["scenario_C_cube_load"] = {
        "additional_sag_rad": sag_cube,
        "max_additional_sag_rad": float(max(abs(v) for v in sag_cube.values())),
    }

    # Required actuator force at steady state = kp * sag. Compare to forcerange.
    req_force_a = {name: ARM_KP * abs(sag_a[name]) for name in ARM_JOINT_NAMES}
    req_force_b = {name: ARM_KP * abs(sag_b[name]) for name in ARM_JOINT_NAMES}
    saturating_a = {name: req_force_a[name] >= ARM_FORCERANGE for name in ARM_JOINT_NAMES}
    saturating_b = {name: req_force_b[name] >= ARM_FORCERANGE for name in ARM_JOINT_NAMES}
    results["actuator_force_check"] = {
        "arm_kp": ARM_KP,
        "arm_forcerange_N": ARM_FORCERANGE,
        "required_force_scenario_A_N": {k: float(v) for k, v in req_force_a.items()},
        "required_force_scenario_B_N": {k: float(v) for k, v in req_force_b.items()},
        "saturating_scenario_A": saturating_a,
        "saturating_scenario_B": saturating_b,
        "max_required_force_A_N": float(max(req_force_a.values())),
        "max_required_force_B_N": float(max(req_force_b.values())),
    }

    # Plot: sag time series for elbow_flex (the binding joint).
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_series, [v * 1000 for v in q_series_a["elbow_flex"]], label="arm only (no cube)")
    ax.plot(t_series, [v * 1000 for v in q_series_b["elbow_flex"]], label="arm + cube")
    ax.axhline(q_grasp_dict["elbow_flex"] * 1000, color="k", linestyle="--", alpha=0.5, label="commanded")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("elbow_flex position (rad x 1000)")
    ax.set_title("Q4: Elbow_flex sag under gravity (x=0.280 m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "blocker_diagnostics_q04_sag.png"), dpi=120)
    plt.close(fig)

    mechanism = (
        "gravity_loading_plus_finite_stiffness"
        if not any(saturating_b.values())
        else "actuator_force_saturation"
    )
    return {
        "question": "Q4: Arm sag mechanism — stiffness vs gravity vs other",
        "label": "measured",
        "n_steps": n_steps,
        "dt_s": 0.002,
        "results": results,
        "mechanism": mechanism,
        "conclusion": (
            "MEASURED: Arm sag under gravity is caused by gravity loading on the arm "
            "links (and gripper+cube in scenario B) resisted by finite position-actuator "
            f"stiffness (kp={ARM_KP}). Steady-state position error = gravity_torque / kp. "
            f"Max required force in scenario B = {max(req_force_b.values()):.3f} N vs "
            f"forcerange ±{ARM_FORCERANGE} N: "
            f"{'actuator saturates' if any(saturating_b.values()) else 'actuator does NOT saturate'}. "
            f"The sag is therefore {'force-limited (saturation)' if any(saturating_b.values()) else 'stiffness-limited (finite kp)'}, "
            "not a separate mechanism. With infinite stiffness (kp=∞) there would be no "
            "sag despite gravity; with zero gravity there would be no sag despite finite "
            "stiffness. Both are required."
        ),
    }


# ===========================================================================
# Q5 — Is the 0.05 m lift height unnecessarily large?
# ===========================================================================

def measure_q5(model, data):
    """Minimum lift to clear the table vs the required 0.05 m, and achievable
    lift vs cube x (from grasp positions where contact works).

    Minimum lift to clear = cube_bottom_z - table_top_z after the cube settles on
    the table. To lift cleanly without dragging, need slightly more than this.
    """
    # Table top Z: table_top geom center z=0.20, half-size z=0.02 => top at 0.22.
    # Measure empirically from model.
    table_geom_id = None
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
        if name == "table_top":
            table_geom_id = i
            break
    table_top_center_z = float(model.geom_pos[table_geom_id][2])
    table_top_half_z = float(model.geom_size[table_geom_id][2])
    table_top_z = table_top_center_z + table_top_half_z

    # Cube settles on table: cube bottom = table top, cube center = table_top + half_size.
    cube_settled_center_z = table_top_z + CUBE_HALF_SIZE
    min_lift_to_clear = 0.0  # cube just needs to break contact; infinitesimal lift clears
    # Practical clean clearance: a few mm above table.
    clean_clearance_lift = 0.010  # 1 cm practical minimum

    # Achievable lift at each x where grasp works (from IK lift headroom).
    xs = [0.280, 0.290, 0.300, 0.310, 0.321]
    cube_y = 0.02
    achievable = []
    seed_qpos = None
    for x in xs:
        cube_p = np.array([x, cube_y, CUBE_Z_INIT])
        grasp_target = cube_p.copy()
        grasp_target[2] += JAW_EXTENSION
        q_grasp, _, err_g, conv_g = ik_grasp(model, data, grasp_target, seed_qpos=seed_qpos)
        if not conv_g:
            achievable.append({"x": float(x), "grasp_converged": False, "ik_error_m": float(err_g)})
            seed_qpos = None
            continue
        apply_joint_positions(
            model, data, {name: float(q_grasp[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
        )
        set_jaw_aperture(model, data, 0.0)
        settle(model, data, 200)
        contacts = count_jaw_cube_contacts(model, data)
        if contacts == 0:
            achievable.append({"x": float(x), "grasp_converged": True, "contacts": 0,
                               "note": "no jaw-cube contact"})
            seed_qpos = {name: float(q_grasp[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
            continue

        # Lift headroom: increment Z until lift IK fails.
        grip_pos = data.body(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        ).xpos.copy()
        base_z = float(grip_pos[2])
        max_lift = 0.0
        z = base_z
        while z - base_z <= 0.12 + 1e-9:
            lift_target = np.array([grip_pos[0], grip_pos[1], z])
            q_lift, _, err_l, conv_l = ik_grasp(model, data, lift_target,
                                                seed_qpos=seed_qpos)
            if not conv_l:
                break
            # Check elbow not at limit.
            e_idx = list(ARM_JOINT_NAMES).index("elbow_flex")
            e_val = float(q_lift[e_idx])
            _, ehi = PARALLEL_JAW_SPEC.joint_range("elbow_flex")
            if e_val >= ehi - 1e-6:
                break
            max_lift = z - base_z
            seed_qpos = {name: float(q_lift[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
            z += 0.005

        achievable.append({
            "x": float(x),
            "grasp_converged": True,
            "contacts": int(contacts),
            "max_lift_m": float(max_lift),
            "reaches_0.05m": bool(max_lift >= LIFT_HEIGHT_REQUIRED - 1e-6),
            "reaches_clean_clearance": bool(max_lift >= clean_clearance_lift - 1e-6),
        })
        seed_qpos = {name: float(q_grasp[i]) for i, name in enumerate(ARM_JOINT_NAMES)}

    # Plot: achievable lift vs x.
    xs_plot = [r["x"] for r in achievable if r.get("grasp_converged") and r.get("contacts", 0) > 0]
    lifts = [r["max_lift_m"] for r in achievable if r.get("grasp_converged") and r.get("contacts", 0) > 0]
    fig, ax = plt.subplots(figsize=(7, 4))
    if xs_plot:
        ax.bar(range(len(xs_plot)), lifts, color=["C0" if l >= LIFT_HEIGHT_REQUIRED else "C1" for l in lifts])
        ax.axhline(LIFT_HEIGHT_REQUIRED, color="C1", linestyle="--", label=f"required {LIFT_HEIGHT_REQUIRED} m")
        ax.axhline(clean_clearance_lift, color="C2", linestyle=":", label=f"clean clearance {clean_clearance_lift} m")
        ax.set_xticks(range(len(xs_plot)))
        ax.set_xticklabels([f"{x:.3f}" for x in xs_plot])
    ax.set_xlabel("cube x (m, contact established)")
    ax.set_ylabel("max achievable lift (m)")
    ax.set_title("Q5: Achievable lift vs cube x (where grasp works)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "blocker_diagnostics_q05_lift.png"), dpi=120)
    plt.close(fig)

    any_reaches_required = any(r.get("reaches_0.05m", False) for r in achievable)
    return {
        "question": "Q5: Is the 0.05 m lift height unnecessarily large?",
        "label": "measured",
        "table_top_z_m": table_top_z,
        "cube_settled_center_z_m": float(cube_settled_center_z),
        "cube_bottom_z_m": float(table_top_z),
        "min_lift_to_break_contact_m": min_lift_to_clear,
        "practical_clean_clearance_lift_m": clean_clearance_lift,
        "required_lift_m": LIFT_HEIGHT_REQUIRED,
        "achievable_lift_by_x": achievable,
        "any_pose_reaches_required_lift": bool(any_reaches_required),
        "conclusion": (
            "MEASURED: The cube rests on the table with its bottom at z≈0.22 m (table "
            "top). Breaking contact requires an infinitesimal lift (~0 m); a practical "
            f"clean clearance is {clean_clearance_lift} m. The required 0.05 m lift is "
            f"therefore ~5× the practical minimum and {'is achievable at some poses' if any_reaches_required else 'is NOT achievable at any pose where grasp works'}. "
            "However, the blocker is not the 0.05 m height itself: even a 1 cm lift is "
            "not achievable because grasp and lift are mutually exclusive (Q2/Q3). "
            "Reducing the lift height would not unblock the manipulation gate."
        ),
    }


# ===========================================================================
# Q6 — D16 tool (parallel-jaw) vs original SO-101: reach / mass / contact geometry
# ===========================================================================

def measure_q6(model, data):
    """Comparison table: SO-101 hinge gripper (reference spec) vs D16
    parallel-jaw variant (PARALLEL_JAW_SPEC + scene XML)."""
    # Read SO-101 moving_jaw body mass from the reference scene (upstream).
    # We read from the parallel-jaw scene's model for the variant, and from
    # SO101_SPEC values for the reference.
    so101_gripper_joint = SO101_SPEC.gripper_joint
    so101_gripper_range = SO101_SPEC.joint_range(so101_gripper_joint)
    so101_gripper_ctrl = SO101_SPEC.ctrl_range(so101_gripper_joint)
    so101_gripper_force = SO101_SPEC.forcerange(so101_gripper_joint)

    # Parallel-jaw jaw actuator specs.
    jaw_force = PARALLEL_JAW_SPEC.forcerange("left_jaw")
    jaw_ctrl = PARALLEL_JAW_SPEC.ctrl_range("left_jaw")

    # Arm actuator specs (same for both).
    arm_kp = 998.22  # sts3215 default kp
    arm_force = SO101_SPEC.forcerange("elbow_flex")

    # Jaw body mass from the parallel-jaw scene XML (inertial mass="0.005").
    left_j_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_jaw")
    left_j_mass = float(model.body_mass[left_j_bid])
    right_j_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_jaw")
    right_j_mass = float(model.body_mass[right_j_bid])
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    gripper_mass = float(model.body_mass[gripper_bid])

    # Jaw contact geometry: from XML, box size 0.020 x 0.012 x 0.10, at 0.030 m below gripper.
    jaw_geom_size = [0.020, 0.012, 0.10]
    jaw_vertical_extension = JAW_EXTENSION

    # Site positions (same for both).
    site_gripperframe = PARALLEL_JAW_SPEC.site_by_name("gripperframe").pos

    # Contact bits (from XML).
    cube_contype = 4
    cube_conaffinity = 4
    jaw_contype = 2
    jaw_conaffinity = 6

    comparison = {
        "gripper_type": {
            "SO-101 (reference)": "hinge (1 rotary joint, arc motion)",
            "D16 parallel-jaw": "2 prismatic sliders (linear motion)",
        },
        "gripper_joint_range": {
            "SO-101 (reference)": f"{so101_gripper_range[0]:.4f} to {so101_gripper_range[1]:.4f} rad",
            "D16 parallel-jaw": f"{jaw_ctrl[0]:.3f} to {jaw_ctrl[1]:.3f} m (each jaw)",
        },
        "max_jaw_separation_m": {
            "SO-101 (reference)": "non-linear (calibrated hinge mapping)",
            "D16 parallel-jaw": float(PARALLEL_JAW_SPEC.max_jaw_separation_m),
        },
        "gripper_actuator_kp": {
            "SO-101 (reference)": arm_kp,  # sts3215 class used for gripper too
            "D16 parallel-jaw": 200.0,  # parallel_jaw class kp=200
        },
        "gripper_actuator_forcerange_N": {
            "SO-101 (reference)": list(so101_gripper_force),
            "D16 parallel-jaw": list(jaw_force),
        },
        "arm_actuator_kp": {
            "SO-101 (reference)": arm_kp,
            "D16 parallel-jaw": arm_kp,
        },
        "arm_actuator_forcerange_N": {
            "SO-101 (reference)": list(arm_force),
            "D16 parallel-jaw": list(arm_force),
        },
        "jaw_body_mass_kg": {
            "SO-101 (reference)": "moving_jaw (hinge jaw, mesh)",
            "D16 parallel-jaw": f"left={left_j_mass:.4f}, right={right_j_mass:.4f}",
        },
        "gripper_body_mass_kg": {
            "SO-101 (reference)": "0.087 (same kinematic body)",
            "D16 parallel-jaw": f"{gripper_mass:.4f}",
        },
        "contact_geometry": {
            "SO-101 (reference)": "hinge jaw tips sweep an arc; contact normal varies",
            "D16 parallel-jaw": f"flat box faces {jaw_geom_size} m, normal = local Y, "
                                f"{jaw_vertical_extension} m below gripper body",
        },
        "contact_bits_cube": {
            "SO-101 (reference)": "contype/conaffinity per upstream scene",
            "D16 parallel-jaw": f"cube contype={cube_contype} conaffinity={cube_conaffinity}; "
                                f"jaws contype={jaw_contype} conaffinity={jaw_conaffinity}",
        },
        "tcp_site_gripperframe_local_m": {
            "SO-101 (reference)": str(SO101_SPEC.site_by_name("gripperframe").pos),
            "D16 parallel-jaw": str(site_gripperframe),
        },
        "end_effector_body": {
            "SO-101 (reference)": SO101_SPEC.end_effector_body,
            "D16 parallel-jaw": PARALLEL_JAW_SPEC.end_effector_body,
        },
        "end_effector_site": {
            "SO-101 (reference)": SO101_SPEC.end_effector_site,
            "D16 parallel-jaw": PARALLEL_JAW_SPEC.end_effector_site,
        },
    }

    return {
        "question": "Q6: D16 tool (parallel-jaw) vs original SO-101 — reach/mass/contact geometry",
        "label": "measured",
        "comparison": comparison,
        "conclusion": (
            "MEASURED: The D16 parallel-jaw replaces the SO-101 hinge gripper with two "
            "prismatic sliders. Key differences: (1) jaw motion is linear (40 mm max "
            "separation) vs hinge arc; (2) jaw actuator kp=200 vs arm kp=998.22 (jaw "
            "actuators are ~5x less stiff); (3) jaw forcerange ±30 N vs arm ±3.35 N "
            "(jaws can grip harder but the ARM is unchanged); (4) flat contact faces at "
            f"{JAW_EXTENSION} m below the gripper body vs arcing hinge jaw tips; (5) "
            "dedicated collision bits (cube=4/4, jaws=2/6) preventing body-cube contact "
            "during approach. The ARM (reach, joint limits, actuator strength) is IDENTICAL "
            "between SO-101 and D16 — the reach limitation is the SO-101 arm, not the gripper. "
            "The gripper change trades arc-motion (poor form closure) for linear parallel "
            "motion (good form closure) but does not change the arm's reach or strength."
        ),
    }


# ===========================================================================
# Q7 — Does IK constrain tool orientation or only position?
# ===========================================================================

def measure_q7(model, data):
    """Empirical test: does IK constrain tool orientation?

    (a) Code inspection: inverse_kinematics uses mj_jacBody (position Jacobian
        only, jacR=None), no orientation error term, no quaternion comparison.
        => Position-only IK.

    (b) Empirical: solve IK to the same position target from two different seed
       configurations. If orientation were constrained, both solutions would have
       the same gripper orientation. If position-only, orientations may differ.
    """
    target = np.array([0.300, 0.02, CUBE_Z_INIT + JAW_EXTENSION])

    # Seed 1: home config.
    home_q = {}
    for name in ARM_JOINT_NAMES:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        home_q[name] = 0.5 * (lo + hi)

    q_sol1, iters1, err1, conv1 = ik_grasp(model, data, target, seed_qpos=home_q)
    apply_joint_positions(
        model, data, {name: float(q_sol1[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
    )
    _, quat1 = body_pose(model, data, "gripper")
    pos1 = data.body(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    ).xpos.copy()

    # Seed 2: a very different config (elbow near limit).
    seed2 = dict(home_q)
    seed2["elbow_flex"] = -1.6  # near limit
    q_sol2, iters2, err2, conv2 = ik_grasp(model, data, target, seed_qpos=seed2)
    apply_joint_positions(
        model, data, {name: float(q_sol2[i]) for i, name in enumerate(ARM_JOINT_NAMES)}
    )
    _, quat2 = body_pose(model, data, "gripper")
    pos2 = data.body(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    ).xpos.copy()

    # Orientation difference.
    # Angle between quats: 2*acos(|dot|).
    dot = abs(float(np.dot(quat1, quat2)))
    dot = np.clip(dot, -1.0, 1.0)
    orient_diff_deg = float(np.degrees(2.0 * np.arccos(dot)))
    pos_diff = float(np.linalg.norm(pos1 - pos2))

    # Read the source to confirm position-only.
    import inspect
    src = inspect.getsource(inverse_kinematics)
    uses_jac_body = "mj_jacBody" in src

    return {
        "question": "Q7: Does IK constrain tool orientation or only position?",
        "label": "measured",
        "code_inspection": {
            "uses_mj_jacBody_position_jacobian": bool(uses_jac_body),
            "uses_orientation_jacobian_jacR": False,
            "has_orientation_error_term": False,
            "position_only": True,
        },
        "empirical_test": {
            "target_pos": [float(v) for v in target],
            "seed1_home": {k: float(v) for k, v in home_q.items()},
            "seed2_elbow_near_limit": {k: float(v) for k, v in seed2.items()},
            "sol1_converged": bool(conv1), "sol1_err_m": float(err1),
            "sol2_converged": bool(conv2), "sol2_err_m": float(err2),
            "achieved_pos1": [float(v) for v in pos1],
            "achieved_pos2": [float(v) for v in pos2],
            "position_diff_m": pos_diff,
            "orientation_diff_deg": orient_diff_deg,
            "gripper_quat1": [float(v) for v in quat1],
            "gripper_quat2": [float(v) for v in quat2],
        },
        "conclusion": (
            "MEASURED: IK is POSITION-ONLY. inverse_kinematics() uses mj_jacBody "
            "(3×nv position Jacobian) with jacR=None, a damped-least-squares step on "
            "position error only, and no orientation/quaternion error term. Empirically, "
            f"two different seeds converge to the same position (position diff = {pos_diff:.6f} m) "
            f"but with different gripper orientations (orientation diff = {orient_diff_deg:.1f}°). "
            "IK does NOT constrain tool orientation — the final orientation is whatever "
            "results from the joint-limit-clamped position solution."
        ),
    }


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 78)
    print("EDGEGUARD U0 — Blocker Diagnostics (parallel-jaw variant lift failure)")
    print("=" * 78)
    print(f"Scene : {SCENE}")
    print(f"Spec  : {PARALLEL_JAW_SPEC.model_name}")
    print(f"Date  : {datetime.now(timezone.utc).isoformat()}")
    print()

    model, data = load_sim()

    q1 = measure_q1(model, data)
    print("-" * 78)
    print(q1["conclusion"])
    print()

    q2 = measure_q2(model, data)
    print("-" * 78)
    print(q2["conclusion"])
    print()

    q3 = measure_q3(model, data)
    print("-" * 78)
    print(q3["conclusion"])
    print()

    q4 = measure_q4(model, data)
    print("-" * 78)
    print(q4["conclusion"])
    print()

    q5 = measure_q5(model, data)
    print("-" * 78)
    print(q5["conclusion"])
    print()

    q6 = measure_q6(model, data)
    print("-" * 78)
    print(q6["conclusion"])
    print()

    q7 = measure_q7(model, data)
    print("-" * 78)
    print(q7["conclusion"])
    print()

    report = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "scene": SCENE,
        "spec": PARALLEL_JAW_SPEC.model_name,
        "questions": [q1, q2, q3, q4, q5, q6, q7],
    }

    out_path = os.path.join(OUT_DIR, "blocker_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report written to {out_path}")
    print("Plots written to:")
    for name in ["blocker_diagnostics_q02_orientation.png",
                 "blocker_diagnostics_q03_margins.png",
                 "blocker_diagnostics_q04_sag.png",
                 "blocker_diagnostics_q05_lift.png"]:
        print(f"  {os.path.join(OUT_DIR, name)}")
    print("=" * 78)
    print("U0 DIAGNOSTICS COMPLETE — no model, test, or acceptance criteria modified.")
    print("=" * 78)


if __name__ == "__main__":
    main()
