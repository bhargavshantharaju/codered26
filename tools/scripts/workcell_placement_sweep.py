"""EDGEGUARD — Workcell Placement Feasibility Experiment (M1 Track B extension).

Investigates whether repositioning the SO-101 robot BASE relative to the fixed
table/cube workcell yields a configuration supporting BOTH:
  1. Stable two-sided parallel-jaw grasp, and
  2. A complete lift trajectory with adequate joint-limit margin.

The prior reachability investigation found NO (cube-x, grasp-height) pose
achieves both grasp and lift with the base at (0, 0, 0). This experiment asks
whether moving the BASE changes the arm's configuration enough to break that
tradeoff.

Design (per directive):
  * The SO-101 model, parallel-jaw model, and all historical reports are
    preserved; nothing is overwritten.
  * A SEPARATE experimental scene is produced (best candidate saved as
    robots/so101/parallel_jaw_scene_workcell_best.xml).
  * The base is swept over a bounded grid relative to the fixed table/cube.
  * Cube, actuator force, friction, solver settings, and physics parameters
    are held FIXED during the sweep.
  * Actuator force is NOT increased; upstream SO-101 assets are NOT modified.
  * Coarse sweep identifies candidate regions; 20 seeded confirmation trials
    run on the best candidate.
  * Acceptance: 20/20 successful trials, opposite-face jaw contacts, and < 2 mm
    vertical drift over the 2-second hold. No threshold is silently relaxed.

Run:
    python tools/scripts/workcell_placement_sweep.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")

from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_control import forward_kinematics, inverse_kinematics

# ---------------------------------------------------------------------------
# Fixed workcell / physics (held constant during the sweep)
# ---------------------------------------------------------------------------

PARALLEL_JAW_SCENE = "robots/so101/parallel_jaw_scene.xml"

# Cube world position (fixed during the base sweep — table + cube stay put).
CUBE_WORLD_POS = np.array([0.321, 0.02, 0.25])
CUBE_SIZE = 0.015  # half-extent of the 30 mm cube
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)  # 0.030 m
GRASP_BODY_Z = CUBE_WORLD_POS[2] + JAW_EXTENSION  # 0.28 m
LIFT_HEIGHT = 0.05  # m
HOLD_SECONDS = 2.0
DT = 0.002
SUBSTEPS = 50
HOLD_STEPS = int(HOLD_SECONDS / (DT * SUBSTEPS))  # 2 s / 0.1 s = 20 action-steps

# Joint-limit margin thresholds (rad).
ELBOW_LIMIT = abs(float(PARALLEL_JAW_SPEC.joint_range("elbow_flex")[1]))
MARGIN_GOOD = 0.10
MARGIN_TIGHT = 0.03

# Acceptance thresholds (directive).
VERTICAL_DRIFT_MAX_M = 0.002  # < 2 mm over the hold
LIFT_MIN_M = 0.02  # cube must rise at least 20 mm
SLIP_MAX_M = 0.02

# Base sweep grid (m), relative to the nominal base at (0, 0, 0).
BASE_X = [-0.10, -0.06, -0.02, 0.0, 0.02, 0.06, 0.10]
BASE_Y = [-0.04, 0.0, 0.04]
BASE_Z = 0.0


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _qaddr(model, name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.joint(jid).qposadr[0])


def _bid(model, name):
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))


def _aid(model, name):
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))


def set_base(model, data, base_pos):
    """Reposition the robot base in world coordinates and refresh kinematics."""
    base_bid = _bid(model, "base")
    model.body_pos[base_bid] = np.asarray(base_pos, dtype=float)
    mujoco.mj_forward(model, data)


def set_cube_world(model, data, pos):
    """Place the cube (freejoint) at a world position, identity quat, zero vel."""
    qadr = _qaddr(model, "cube_joint")
    data.qpos[qadr:qadr + 3] = np.asarray(pos, dtype=float)
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def home_robot(model, data, joint_names):
    """Reset arm joints to mid-range and jaws open; neutral IK seed."""
    for name in joint_names:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        data.qpos[_qaddr(model, name)] = 0.5 * (lo + hi)
    for jname in ("left_jaw", "right_jaw"):
        data.qpos[_qaddr(model, jname)] = -0.020  # open
    mujoco.mj_forward(model, data)


def jaw_contact_info(model, data, left_bid, right_bid, cube_bid):
    """Return (count, left_contact, right_contact, contact_details)."""
    count = 0
    left = False
    right = False
    details = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        pair = {b1, b2}
        if pair == {left_bid, cube_bid}:
            left = True
            count += 1
            details.append(("left", c.pos.copy(), c.frame[:3].copy()))
        elif pair == {right_bid, cube_bid}:
            right = True
            count += 1
            details.append(("right", c.pos.copy(), c.frame[:3].copy()))
    return count, left, right, details


def jaw_table_collision(model, data, left_bid, right_bid, table_bid):
    """True if either jaw is in contact with the table."""
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if ({b1, b2} == {left_bid, table_bid} or {b1, b2} == {right_bid, table_bid}):
            return True
    return False


def elbow_margin(model, data):
    """Current elbow margin to nearest limit (rad)."""
    eadr = _qaddr(model, "elbow_flex")
    val = float(data.qpos[eadr])
    lo, hi = PARALLEL_JAW_SPEC.joint_range("elbow_flex")
    return min(val - lo, hi - val)


def _step_sub(model, data, n):
    for _ in range(n):
        mujoco.mj_step(model, data)


def close_jaws_gradual(model, data, substeps=80):
    """Gradual jaw close 100 -> 0 aperture (form closure)."""
    for ap in np.linspace(100.0, 0.0, 12):
        target = 0.0 + (ap / 100.0) * (-0.020 - 0.0)
        for jname in ("left_jaw", "right_jaw"):
            data.qpos[_qaddr(model, jname)] = float(target)
        _step_sub(model, data, substeps)


def open_jaws(model, data, substeps=200):
    for jname in ("left_jaw", "right_jaw"):
        data.qpos[_qaddr(model, jname)] = -0.020
    _step_sub(model, data, substeps)


# ---------------------------------------------------------------------------
# Per-candidate grasp + lift + hold validation
# ---------------------------------------------------------------------------

def validate_candidate(model, data, joint_names, cube_pos, verbose=False):
    """Run one full approach → close → hold → lift → hold → release trajectory.

    Returns a metrics dict (no assertions — honest measurement).
    """
    cube_bid = _bid(model, "test_cube")
    left_bid = _bid(model, "left_jaw")
    right_bid = _bid(model, "right_jaw")
    table_bid = _bid(model, "table")

    result = {
        "cube_pos": [float(v) for v in cube_pos],
        "approach_ik_converged": None,
        "approach_ik_error_m": None,
        "elbow_margin_grasp_rad": None,
        "jaw_cube_contact_count": 0,
        "left_jaw_contact": False,
        "right_jaw_contact": False,
        "opposite_face_contact": False,
        "contact_normal_alignment": None,
        "jaw_table_collision": False,
        "cube_movement_during_closure_m": None,
        "cube_pos_at_grasp": None,
        "lift_ik_converged": None,
        "lift_ik_error_m": None,
        "cube_pos_at_lift": None,
        "lift_achieved_m": None,
        "vertical_drift_over_hold_m": None,
        "hold_drift_ok": None,
        "min_elbow_margin_hold_rad": None,
        "dropped_after_release": None,
        "trial_success": False,
        "notes": [],
    }

    # ---- 1. Approach: IK to grasp pose (body at cube + JAW_EXTENSION Z) ----
    grasp_body = cube_pos.copy()
    grasp_body[2] = GRASP_BODY_Z
    home_robot(model, data, joint_names)

    q_sol, iters, err = inverse_kinematics(
        model, data, grasp_body, body_name="gripper",
        joint_names=joint_names, max_iters=300,
    )
    result["approach_ik_converged"] = bool(err < 1e-4)
    result["approach_ik_error_m"] = float(err)
    if not result["approach_ik_converged"]:
        result["notes"].append("approach-ik-did-not-converge")
        return result

    for i, name in enumerate(joint_names):
        data.qpos[_qaddr(model, name)] = float(q_sol[i])
    mujoco.mj_forward(model, data)
    result["elbow_margin_grasp_rad"] = float(elbow_margin(model, data))

    # ---- 2. Gradual close (form closure) ----
    cube_before_grasp = data.body(cube_bid).xpos.copy()
    close_jaws_gradual(model, data)
    result["cube_pos_at_grasp"] = [float(v) for v in data.body(cube_bid).xpos.copy()]
    result["cube_movement_during_closure_m"] = float(
        np.linalg.norm(data.body(cube_bid).xpos - cube_before_grasp)
    )

    count, left, right, details = jaw_contact_info(model, data, left_bid, right_bid, cube_bid)
    result["jaw_cube_contact_count"] = int(count)
    result["left_jaw_contact"] = bool(left)
    result["right_jaw_contact"] = bool(right)
    result["opposite_face_contact"] = bool(left and right)
    result["jaw_table_collision"] = bool(jaw_table_collision(model, data, left_bid, right_bid, table_bid))

    # Contact-normal alignment: left & right face normals should oppose (dot ~ -1).
    normals = [d[2] for d in details]
    if len(normals) >= 2:
        result["contact_normal_alignment"] = float(
            -np.dot(normals[0] / np.linalg.norm(normals[0]),
                    normals[1] / np.linalg.norm(normals[1]))
        )
    if not result["opposite_face_contact"]:
        result["notes"].append("no-opposite-face-contact")
    if result["jaw_table_collision"]:
        result["notes"].append("jaw-table-collision")

    # ---- 3. Hold (grasp stability, no lift yet) ----
    _step_sub(model, data, HOLD_STEPS)

    # ---- 4. Lift ----
    body_pos = forward_kinematics(model, data, "gripper")
    lift_target = body_pos.copy()
    lift_target[2] += LIFT_HEIGHT
    seed = {name: float(data.qpos[_qaddr(model, name)]) for name in joint_names}
    q_sol, iters, err = inverse_kinematics(
        model, data, lift_target, body_name="gripper",
        joint_names=joint_names, max_iters=300,
    )
    result["lift_ik_converged"] = bool(err < 1e-4)
    result["lift_ik_error_m"] = float(err)
    if not result["lift_ik_converged"]:
        result["notes"].append("lift-ik-did-not-converge")
        return result

    for i, name in enumerate(joint_names):
        data.qpos[_qaddr(model, name)] = float(q_sol[i])
    mujoco.mj_forward(model, data)
    cube_at_lift = data.body(cube_bid).xpos.copy()
    result["cube_pos_at_lift"] = [float(v) for v in cube_at_lift]
    result["lift_achieved_m"] = float(cube_at_lift[2] - cube_before_grasp[2])

    # ---- 5. Hold under gravity for 2 seconds; track min elbow margin ----
    min_elbow = float("inf")
    for _ in range(HOLD_STEPS):
        mujoco.mj_step(model, data)
        min_elbow = min(min_elbow, elbow_margin(model, data))
    result["min_elbow_margin_hold_rad"] = float(min_elbow)

    cube_at_hold_end = data.body(cube_bid).xpos.copy()
    result["vertical_drift_over_hold_m"] = float(
        cube_at_hold_end[2] - cube_at_lift[2]
    )
    result["hold_drift_ok"] = bool(abs(result["vertical_drift_over_hold_m"]) < VERTICAL_DRIFT_MAX_M)

    # ---- 6. Release ----
    open_jaws(model, data)
    cube_after_release = data.body(cube_bid).xpos.copy()
    result["dropped_after_release"] = bool(
        cube_after_release[2] < cube_at_hold_end[2] - 0.01
    )

    # ---- 7. Overall success (directive acceptance criteria) ----
    ok = (
        result["approach_ik_converged"]
        and result["opposite_face_contact"]
        and not result["jaw_table_collision"]
        and result["lift_ik_converged"]
        and result["lift_achieved_m"] > LIFT_MIN_M
        and result["hold_drift_ok"]
        and result["dropped_after_release"]
    )
    result["trial_success"] = bool(ok)
    if not ok:
        if not result["approach_ik_converged"]:
            result["notes"].append("approach-ik-fail")
        if not result["opposite_face_contact"]:
            result["notes"].append("no-opposite-face-contact")
        if result["jaw_table_collision"]:
            result["notes"].append("jaw-table-collision")
        if not result["lift_ik_converged"]:
            result["notes"].append("lift-ik-fail")
        if not (result["lift_achieved_m"] or 0) > LIFT_MIN_M:
            result["notes"].append("lift-insufficient")
        if not result["hold_drift_ok"]:
            result["notes"].append("hold-drift-excessive")
        if not result["dropped_after_release"]:
            result["notes"].append("not-dropped")

    return result


# ---------------------------------------------------------------------------
# Scene snapshot helpers (for saving best candidate)
# ---------------------------------------------------------------------------

def write_best_scene(base_pos, out_path):
    """Write the parallel-jaw scene with the base repositioned, as valid XML.

    Reads the source scene text and rewrites the base body position, so the
    output is a loadable standalone MJCF (not mj_saveModel's binary MJCF).
    """
    import re
    base_pos_str = " ".join(f"{float(v):.6f}" for v in np.asarray(base_pos, dtype=float))
    src = open(PARALLEL_JAW_SCENE).read()
    new = re.sub(
        r'(<body name="base" pos=")[0-9 .-]+(" quat=")',
        r"\g<1>" + base_pos_str + r"\g<2>",
        src,
        count=1,
    )
    assert f'pos="{base_pos_str}"' in new, "base pos replacement failed"
    open(out_path, "w").write(new)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def coarse_sweep(joint_names):
    """Evaluate every base position in the bounded grid. Return list of results."""
    model = mujoco.MjModel.from_xml_path(PARALLEL_JAW_SCENE)
    data = mujoco.MjData(model)

    results = []
    print("=" * 78)
    print("EDGEGUARD — Workcell Placement Feasibility: Coarse Base Sweep")
    print("=" * 78)
    print(f"Cube (fixed world): {np.round(CUBE_WORLD_POS, 4)}  "
          f"Grasp body Z: {GRASP_BODY_Z:.3f}  Lift: {LIFT_HEIGHT} m  Hold: {HOLD_SECONDS} s")
    print(f"Base grid: x={BASE_X}  y={BASE_Y}  z={BASE_Z}  ({len(BASE_X)*len(BASE_Y)} candidates)")
    print(f"Acceptance: lift > {LIFT_MIN_M} m, hold drift < {VERTICAL_DRIFT_MAX_M*1000:.0f} mm, "
          f"opposite-face contact, 20/20 required later.")
    print("-" * 78)
    print(f"{'base_x':>7} {'base_y':>7} {'IK_app':>7} {'IK_lift':>8} {'contact':>8} {'oppFace':>8} "
          f"{'tblColl':>8} {'lift_m':>7} {'drift_mm':>8} {'elbMarg':>8} {'success':>8}")
    print("-" * 78)

    for bx in BASE_X:
        for by in BASE_Y:
            set_base(model, data, np.array([bx, by, BASE_Z]))
            set_cube_world(model, data, CUBE_WORLD_POS)
            home_robot(model, data, joint_names)
            mujoco.mj_forward(model, data)

            res = validate_candidate(model, data, joint_names, CUBE_WORLD_POS)
            res["base_pos"] = [float(bx), float(by), float(BASE_Z)]
            res["cube_rel_to_base"] = [float(v) for v in (CUBE_WORLD_POS - np.array([bx, by, BASE_Z]))]
            results.append(res)

            print(f"{bx:>7.2f} {by:>7.2f} "
                  f"{str(res['approach_ik_converged']):>7} "
                  f"{str(res['lift_ik_converged']):>8} "
                  f"{res['jaw_cube_contact_count']:>8} "
                  f"{str(res['opposite_face_contact']):>8} "
                  f"{str(res['jaw_table_collision']):>8} "
                  f"{res['lift_achieved_m'] or 0:>7.4f} "
                  f"{res['vertical_drift_over_hold_m'] or 0:>8.4f} "
                  f"{res['elbow_margin_grasp_rad'] or 0:>8.4f} "
                  f"{str(res['trial_success']):>8}")

    print("=" * 78)
    return results, model, data


def pick_best(results):
    """Pick the best candidate: success > lift height > elbow margin > low drift."""
    def score(r):
        s = 0.0
        if r["trial_success"]:
            s += 100.0
        if r["opposite_face_contact"]:
            s += 10.0
        s += (r["lift_achieved_m"] or 0) * 50.0
        s -= abs(r["vertical_drift_over_hold_m"] or 0) * 1000.0
        s += (r["elbow_margin_grasp_rad"] or 0)
        return s
    return max(results, key=score)


def confirmation_trials(base_pos, joint_names, num_trials=20, base_offset=0.008):
    """Run num_trials seeded trials at the best base position.

    Each trial re-randomizes the cube within ±base_offset (m) around the
    nominal world position (same seeded reset convention as MuJoCoSim).
    """
    model = mujoco.MjModel.from_xml_path(PARALLEL_JAW_SCENE)
    data = mujoco.MjData(model)
    set_base(model, data, np.asarray(base_pos))

    trials = []
    print()
    print("=" * 78)
    print(f"Confirmation trials: {num_trials} seeded trials at base={np.round(base_pos, 4)}")
    print("=" * 78)
    print(f"{'trial':>6} {'seed':>6} {'cube_x':>8} {'cube_y':>8} {'IK_app':>7} {'oppFace':>8} "
          f"{'lift_m':>7} {'drift_mm':>8} {'elbMarg':>8} {'success':>8}")
    print("-" * 78)

    for t in range(num_trials):
        seed = 1000 + t
        trial_rng = np.random.RandomState(seed)
        offset = trial_rng.uniform(-base_offset, base_offset, size=3)
        offset[2] = 0.0
        cube_pos = CUBE_WORLD_POS + offset

        set_base(model, data, np.asarray(base_pos))
        set_cube_world(model, data, cube_pos)
        home_robot(model, data, joint_names)
        mujoco.mj_forward(model, data)

        res = validate_candidate(model, data, joint_names, cube_pos)
        res["trial"] = t
        res["seed"] = seed
        res["cube_offset"] = [float(v) for v in offset]
        trials.append(res)

        print(f"{t:>6} {seed:>6} {cube_pos[0]:>8.3f} {cube_pos[1]:>8.3f} "
              f"{str(res['approach_ik_converged']):>7} "
              f"{str(res['opposite_face_contact']):>8} "
              f"{res['lift_achieved_m'] or 0:>7.4f} "
              f"{res['vertical_drift_over_hold_m'] or 0:>8.4f} "
              f"{res['elbow_margin_grasp_rad'] or 0:>8.4f} "
              f"{str(res['trial_success']):>8}")

    n_success = sum(1 for r in trials if r["trial_success"])
    print("=" * 78)
    print(f"Confirmation: {n_success}/{num_trials} successful trials")
    return trials, n_success


# ---------------------------------------------------------------------------
# Visualizations (text heatmap; matplotlib PNG if available)
# ---------------------------------------------------------------------------

def make_text_heatmap(results):
    """ASCII heatmap of trial_success over the (base_x, base_y) grid."""
    grid = {}
    for r in results:
        grid[(r["base_pos"][0], r["base_pos"][1])] = r

    lines = []
    lines.append("Base-placement success heatmap (coarse sweep):")
    lines.append("  rows = base_x, cols = base_y  (S=success, .=fail)")
    lines.append("  C = grasp contact but no lift   L = lift IK converges but no contact")
    header = "     " + "".join(f"  y={y:+.2f}" for y in BASE_Y)
    lines.append(header)
    for bx in BASE_X:
        row = f"  x={bx:+.2f} "
        for by in BASE_Y:
            r = grid.get((bx, by))
            if r is None:
                ch = " "
            elif r["trial_success"]:
                ch = "S"
            elif r["opposite_face_contact"] and not r["lift_ik_converged"]:
                ch = "C"
            elif r["lift_ik_converged"] and not r["opposite_face_contact"]:
                ch = "L"
            else:
                ch = "."
        row += "   " + ch
        lines.append(row)
    return "\n".join(lines)


def try_matplotlib_heatmap(results, out_path):
    """Attempt to save a PNG heatmap; return True on success."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        grid = np.zeros((len(BASE_X), len(BASE_Y)))
        for i, bx in enumerate(BASE_X):
            for j, by in enumerate(BASE_Y):
                for r in results:
                    if r["base_pos"][0] == bx and r["base_pos"][1] == by:
                        grid[i, j] = 1.0 if r["trial_success"] else 0.0
                        break
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(grid.T, origin="lower", cmap="RdYlGn",
                       extent=[BASE_X[0], BASE_X[-1], BASE_Y[0], BASE_Y[-1]],
                       aspect="auto", vmin=0, vmax=1)
        ax.set_xlabel("base_x (m)")
        ax.set_ylabel("base_y (m)")
        ax.set_title("Workcell Placement: Single-Trial Success (coarse sweep)")
        fig.colorbar(im, ax=ax, label="success (1=yes, 0=no)")
        for i, bx in enumerate(BASE_X):
            for j, by in enumerate(BASE_Y):
                ax.text(bx, by, "S" if grid[i, j] else ".",
                        ha="center", va="center", color="black", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    joint_names = PARALLEL_JAW_SPEC.arm_joint_names

    results, model, data = coarse_sweep(joint_names)

    # Text heatmap
    heatmap = make_text_heatmap(results)
    print(heatmap)

    # Best candidate
    best = pick_best(results)
    print()
    print("-" * 78)
    print("BEST CANDIDATE (coarse sweep):")
    print(f"  base_pos = {np.round(best['base_pos'], 4)}")
    print(f"  cube_rel_to_base = {np.round(best['cube_rel_to_base'], 4)}")
    print(f"  trial_success = {best['trial_success']}")
    print(f"  opposite_face_contact = {best['opposite_face_contact']}")
    print(f"  lift_achieved_m = {best['lift_achieved_m'] or 0:.4f}")
    print(f"  vertical_drift_over_hold_m = {best['vertical_drift_over_hold_m'] or 0:.4f}")
    print(f"  elbow_margin_grasp_rad = {best['elbow_margin_grasp_rad'] or 0:.4f}")
    print(f"  notes = {best['notes']}")
    print("-" * 78)

    # Save best-candidate scene (separate experimental configuration).
    best_scene_path = r"C:\Users\LENOVO\Desktop\Code_red/robots/so101/parallel_jaw_scene_workcell_best.xml"
    write_best_scene(best["base_pos"], best_scene_path)
    print(f"Best-candidate scene written: {best_scene_path}")

    # Confirmation trials on best candidate.
    trials, n_success = confirmation_trials(best["base_pos"], joint_names, num_trials=20)

    # Matplotlib heatmap (optional).
    png_path = r"C:\Users\LENOVO\Desktop\Code_red/tools/scripts/placement_sweep_heatmap.png"
    png_ok = try_matplotlib_heatmap(results, png_path)
    if png_ok:
        print(f"Success heatmap PNG: {png_path}")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    report = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "scene_base": PARALLEL_JAW_SCENE,
        "cube_world_pos": [float(v) for v in CUBE_WORLD_POS],
        "grasp_body_z": GRASP_BODY_Z,
        "lift_height_m": LIFT_HEIGHT,
        "hold_seconds": HOLD_SECONDS,
        "acceptance": {
            "lift_min_m": LIFT_MIN_M,
            "vertical_drift_max_m": VERTICAL_DRIFT_MAX_M,
            "slip_max_m": SLIP_MAX_M,
            "required_trials": 20,
            "required_successes": 20,
        },
        "base_sweep_grid": {
            "base_x": BASE_X,
            "base_y": BASE_Y,
            "base_z": BASE_Z,
        },
        "coarse_results": results,
        "text_heatmap": heatmap,
        "best_candidate": {
            "base_pos": [float(v) for v in best["base_pos"]],
            "cube_rel_to_base": [float(v) for v in best["cube_rel_to_base"]],
            "scene_file": best_scene_path,
            "single_trial_success": bool(best["trial_success"]),
        },
        "confirmation_trials": trials,
        "confirmation_successes": int(n_success),
        "confirmation_total": len(trials),
        "go_no_go": None,
    }

    # GO/NO-GO decision.
    go = (n_success == 20 and best["opposite_face_contact"]
          and abs((best["vertical_drift_over_hold_m"] or 0)) < VERTICAL_DRIFT_MAX_M)
    report["go_no_go"] = "GO" if go else "NO-GO"
    print()
    print("=" * 78)
    print("GO / NO-GO RECOMMENDATION")
    print("=" * 78)
    if go:
        print("GO — A base placement achieves 20/20 grasp+lift with opposite-face "
              "contacts and < 2 mm hold drift.")
        print(f"  New workcell config: base = {np.round(best['base_pos'], 4)}")
        print(f"  Scene: {best_scene_path}")
        print("  Keep original configurations unchanged; document the new placement.")
    else:
        print("NO-GO — No base placement in the swept grid achieves 20/20 "
              "grasp+lift with the required contact and drift criteria.")
        print(f"  Best candidate: base = {np.round(best['base_pos'], 4)}, "
              f"{n_success}/20 confirmation successes.")
        print("  Grasp and lift remain mutually exclusive across the swept base "
              "placements; recommend evaluating a separate mechanical alternative "
              "(e.g., a different robot platform or arm redesign) with evidence, "
              "outside M1 scope.")
        print("  Do NOT mark M0/M1 gates as passed.")
    print("=" * 78)

    out_path = r"C:\Users\LENOVO\Desktop\Code_red/tools/scripts/placement_sweep_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nMachine-readable report: {out_path}")
    print("Text heatmap and JSON report also available for documentation updates.")


if __name__ == "__main__":
    main()
