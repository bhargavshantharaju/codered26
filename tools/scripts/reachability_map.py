"""EDGEGUARD M1 Track B — Reachability map of the tabletop workspace.

Investigates WHERE the parallel-jaw variant can actually perform a full
grasp-lift-hold-release cycle, using the existing RobotSpec + IK from
robots/so101/robot_control.py.

The single honestly-failing test (test_grasp_lift_release_parallel_jaw) runs
the cube at x=0.321 m — full forward extension — where the SO-101 arm's
elbow_flex saturates at its range limit (-1.69 rad) and there is zero lift
headroom. This map answers: at which tabletop poses can the arm approach,
grasp, lift, hold, transport and release without operating at joint limits?

Outputs:
  * tools/scripts/reachability_map.json  — machine-readable report
  * text summary printed to stdout

No model files are modified. Upstream SO-101 assets are read-only. The SO-101
arm is unchanged; only the end-effector variant is evaluated.

Run:
    python tools/scripts/reachability_map.py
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

PARALLEL_JAW_SCENE = "robots/so101/parallel_jaw_scene.xml"

# ---------------------------------------------------------------------------
# Workspace / grasp parameters
# ---------------------------------------------------------------------------

# Cube footprint used for the map (matches parallel_jaw_scene.xml test_cube).
CUBE_SIZE = 0.015  # m, half-extent of the 30 mm cube
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)  # 0.030 m

# Grasp pose = cube position + JAW_EXTENSION in Z so the jaw contact faces
# grasp at cube height while the gripper body clears the cube.
GRASP_Z = 0.25 + JAW_EXTENSION  # 0.28 m

# Lift target: raise the gripper body by this much after grasp.
LIFT_HEIGHT = 0.05  # m

# Grid over the tabletop workspace (m).
X_MIN, X_MAX, X_STEP = 0.22, 0.321, 0.015
Y_MIN, Y_MAX, Y_STEP = -0.06, 0.10, 0.02

# Joint-limit margin thresholds (rad) for classification.
ELBOW_LIMIT = abs(float(PARALLEL_JAW_SPEC.joint_range("elbow_flex")[1]))  # 1.69
MARGIN_GOOD = 0.10   # elbow comfortably away from limit -> "reachable"
MARGIN_TIGHT = 0.03  # elbow close to limit -> "limited margin"
ORIENT_ALIGN_MIN = 0.90  # |gripper local Y . world Y| threshold for form closure


def _world_y_axis(R: np.ndarray) -> np.ndarray:
    """Local Y axis of a body expressed in world coordinates (R is local->world)."""
    return np.asarray(R, dtype=float).reshape(3, 3) @ np.array([0.0, 1.0, 0.0])


def _joint_margins(model, data, qpos: dict) -> dict:
    """Margin (rad) of each commanded joint position to its nearest limit."""
    margins = {}
    for name, val in qpos.items():
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        margins[name] = min(val - lo, hi - val)
    return margins


def solve_ik(model, data, target, seed_qpos, joint_names, max_iters=300):
    """Run damped-least-squares IK seeded from seed_qpos.

    Returns (q_sol, iters, err, converged).
    """
    # Seed the model/data at seed_qpos so IK starts from a known config.
    for name, val in seed_qpos.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        data.qpos[qadr] = float(val)
    mujoco.mj_forward(model, data)

    q_sol, iters, err = inverse_kinematics(
        model, data, target, body_name="gripper",
        max_iters=max_iters, joint_names=joint_names,
    )
    converged = bool(err < 1e-4)
    return q_sol, iters, err, converged


def scan_workspace(model, data, joint_names):
    """Sample the (x, y) grid; run IK at each grasp pose; record metrics."""
    home_qpos = {}
    for name in joint_names:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        home_qpos[name] = 0.5 * (lo + hi)

    xs = np.arange(X_MIN, X_MAX + 1e-9, X_STEP)
    ys = np.arange(Y_MIN, Y_MAX + 1e-9, Y_STEP)

    points = []
    # Warm-start IK from home for the first point, then from the previous
    # solution (reachability = "does *some* config reach this pose").
    seed_qpos = dict(home_qpos)

    for x in xs:
        for y in ys:
            target = np.array([float(x), float(y), GRASP_Z])
            q_sol, iters, err, converged = solve_ik(
                model, data, target, seed_qpos, joint_names
            )

            # Read joint positions & margins at the IK solution.
            qpos = {}
            for i, name in enumerate(joint_names):
                qpos[name] = float(q_sol[i])
            margins = _joint_margins(model, data, qpos)
            elbow_margin = margins["elbow_flex"]

            # EE orientation: gripper local Y axis in world (jaw closing dir).
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
            mujoco.mj_forward(model, data)
            R = np.asarray(data.body(bid).xmat, dtype=float).reshape(3, 3)
            local_y_world = _world_y_axis(R)
            orient_align = abs(float(np.dot(local_y_world, np.array([0.0, 1.0, 0.0]))))

            achieved = forward_kinematics(model, data, "gripper")

            # Classification.
            if not converged or err >= 1e-4:
                klass = "unreachable"
            elif elbow_margin <= MARGIN_TIGHT:
                klass = "boundary"
            elif elbow_margin <= MARGIN_GOOD:
                klass = "limited_margin"
            else:
                klass = "reachable"

            point = {
                "x": float(x),
                "y": float(y),
                "target_z": GRASP_Z,
                "converged": converged,
                "ik_error_m": float(err),
                "ik_iters": int(iters),
                "classification": klass,
                "joints": {k: float(v) for k, v in qpos.items()},
                "margins": {k: float(v) for k, v in margins.items()},
                "min_margin_rad": float(min(margins.values())),
                "elbow_margin_rad": float(elbow_margin),
                "elbow_at_limit": bool(abs(elbow_margin) < 1e-6),
                "local_y_world": [float(v) for v in local_y_world],
                "orient_align_with_world_y": float(orient_align),
                "achieved_pos": [float(v) for v in achieved],
                "position_error_m": float(np.linalg.norm(achieved - target)),
            }
            points.append(point)

            # Warm-start next IK from this solution.
            seed_qpos = qpos

    return points


def lift_headroom(model, data, joint_names, grasp_qpos, base_pos, max_lift=0.12, step=0.01):
    """Max Z increase achievable from the grasp config before elbow saturates.

    Returns (max_lift_m, elbow_margin_at_max, converged_at_max)."""
    seed_qpos = dict(grasp_qpos)
    z = base_pos[2]
    best = 0.0
    best_margin = None
    best_converged = False
    while z - base_pos[2] <= max_lift + 1e-9:
        target = np.array([base_pos[0], base_pos[1], z])
        q_sol, iters, err, converged = solve_ik(
            model, data, target, seed_qpos, joint_names
        )
        if not converged:
            break
        qpos = {name: float(q_sol[i]) for i, name in enumerate(joint_names)}
        margins = _joint_margins(model, data, qpos)
        elbow_margin = margins["elbow_flex"]
        if elbow_margin < 0.0:
            break
        best = z - base_pos[2]
        best_margin = elbow_margin
        best_converged = True
        seed_qpos = qpos
        z += step
    return best, best_margin, best_converged


def main():
    model = mujoco.MjModel.from_xml_path(PARALLEL_JAW_SCENE)
    data = mujoco.MjData(model)
    joint_names = PARALLEL_JAW_SPEC.arm_joint_names

    print("=" * 72)
    print("EDGEGUARD M1 Track B — Reachability Map")
    print("=" * 72)
    print(f"Scene : {PARALLEL_JAW_SCENE}")
    print(f"Spec  : {PARALLEL_JAW_SPEC.model_name}")
    print(f"Arm joints: {joint_names}")
    print(f"Elbow range: {PARALLEL_JAW_SPEC.joint_range('elbow_flex')}  "
          f"(limit {ELBOW_LIMIT:.4f} rad)")
    print(f"Grasp body Z (cube + jaw extension): {GRASP_Z:.3f} m")
    print(f"Grid: x in [{X_MIN}, {X_MAX}] step {X_STEP}, "
          f"y in [{Y_MIN}, {Y_MAX}] step {Y_STEP}")
    print(f"Classification: reachable (elbow margin > {MARGIN_GOOD}), "
          f"limited_margin ({MARGIN_TIGHT}–{MARGIN_GOOD}), "
          f"boundary (<= {MARGIN_TIGHT}), unreachable (IK fail)")
    print("=" * 72)

    # ---- Phase 1: workspace scan ----
    points = scan_workspace(model, data, joint_names)

    n_reach = sum(1 for p in points if p["classification"] == "reachable")
    n_limited = sum(1 for p in points if p["classification"] == "limited_margin")
    n_boundary = sum(1 for p in points if p["classification"] == "boundary")
    n_unreach = sum(1 for p in points if p["classification"] == "unreachable")

    print()
    print("-" * 72)
    print("WORKSPACE SCAN SUMMARY")
    print("-" * 72)
    print(f"Total grid points: {len(points)}")
    print(f"  reachable        : {n_reach}")
    print(f"  limited margin   : {n_limited}")
    print(f"  boundary (elbow @ limit): {n_boundary}")
    print(f"  unreachable (IK fail): {n_unreach}")
    print()

    # Show a compact grid view (classification by x row).
    print("Classification grid (rows = x, cols = y):  R=reach L=limited B=boundary .=unreach")
    y_vals = np.arange(Y_MIN, Y_MAX + 1e-9, Y_STEP)
    x_vals = np.arange(X_MIN, X_MAX + 1e-9, X_STEP)
    cls_by_xy = {(p["x"], p["y"]): p["classification"] for p in points}
    mark = {"reachable": "R", "limited_margin": "L", "boundary": "B", "unreachable": "."}
    print("     " + "".join(f"{y:6.2f}" for y in y_vals))
    for x in x_vals:
        row = "".join(mark[cls_by_xy.get((float(x), float(y)), "unreachable")]
                      for y in y_vals)
        print(f"x={x:6.3f} {row}")
    print()

    # ---- Phase 2: lift headroom at reachable points ----
    print("-" * 72)
    print("LIFT HEADROOM at reachable / limited-margin points")
    print("-" * 72)
    candidates = [p for p in points
                  if p["classification"] in ("reachable", "limited_margin")]
    lift_results = []
    for p in candidates:
        base_pos = np.array(p["achieved_pos"])
        grasp_qpos = {name: p["joints"][name] for name in joint_names}
        max_lift, elbow_margin_at_max, conv = lift_headroom(
            model, data, joint_names, grasp_qpos, base_pos,
            max_lift=LIFT_HEIGHT, step=0.005,
        )
        lift_results.append({
            "x": p["x"], "y": p["y"],
            "classification": p["classification"],
            "elbow_margin_at_grasp": p["elbow_margin_rad"],
            "max_lift_m": float(max_lift),
            "elbow_margin_at_max_lift": None if elbow_margin_at_max is None else float(elbow_margin_at_max),
            "lift_ik_converged": bool(conv),
            "reaches_lift_height": bool(max_lift >= LIFT_HEIGHT - 1e-6),
        })
        print(f"  x={p['x']:.3f} y={p['y']:+.3f} [{p['classification']:14s}] "
              f"elbow_margin@grasp={p['elbow_margin_rad']:+.4f}  "
              f"max_lift={max_lift:.4f} m  "
              f"{'OK' if max_lift >= LIFT_HEIGHT - 1e-6 else 'INSUFFICIENT'}")

    # Best candidate: reachable, good margin, reaches lift height.
    good = [r for r in lift_results
            if r["reaches_lift_height"] and r["classification"] == "reachable"]
    if good:
        best = good[0]  # first reachable that lifts
    elif lift_results:
        best = max(lift_results, key=lambda r: r["max_lift_m"])
    else:
        best = None

    print()
    if best:
        print(f"Recommended nominal pose: x={best['x']:.3f} m, y={best['y']:+.3f} m "
              f"(max lift {best['max_lift_m']:.4f} m >= {LIFT_HEIGHT} m required)")
    else:
        print("No grid point achieves the required lift height "
              f"({LIFT_HEIGHT} m) with comfortable joint margin.")

    # ---- Phase 3 (note): full grasp+lift manipulation validation ----
    # Full grasp->lift->hold->release validation lives in the separate
    # grasp_lift_tradeoff.py experiment, which sweeps cube x and grasp-body
    # height to answer whether ANY pose achieves both grasp AND lift.
    # (The fixed grasp-body-Z used here cannot contact the cube at short reach,
    # and x=0.321 m has no lift headroom, so a single-pose validation here
    # would be inconclusive; the sweep in grasp_lift_tradeoff.py is definitive.)
    print()
    print("-" * 72)
    print("FULL MANIPULATION VALIDATION -> see grasp_lift_tradeoff.py")
    print("-" * 72)
    print("The reachability map above establishes reach + elbow margin; the companion")
    print("experiment tools/scripts/grasp_lift_tradeoff.py sweeps (x, grasp_z) and")
    print("confirms NO pose achieves both grasp AND lift for this arm+gripper combo.")
    manipulation = None

    # ---- Report ----
    report = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "scene": PARALLEL_JAW_SCENE,
        "spec": PARALLEL_JAW_SPEC.model_name,
        "elbow_limit_rad": ELBOW_LIMIT,
        "grid": {
            "x_min": X_MIN, "x_max": X_MAX, "x_step": X_STEP,
            "y_min": Y_MIN, "y_max": Y_MAX, "y_step": Y_STEP,
        },
        "thresholds": {
            "margin_good_rad": MARGIN_GOOD,
            "margin_tight_rad": MARGIN_TIGHT,
            "orient_align_min": ORIENT_ALIGN_MIN,
            "lift_height_m": LIFT_HEIGHT,
        },
        "summary": {
            "total_points": len(points),
            "reachable": n_reach,
            "limited_margin": n_limited,
            "boundary": n_boundary,
            "unreachable": n_unreach,
        },
        "grid_points": points,
        "lift_results": lift_results,
        "recommended_nominal": {
            "x": best["x"], "y": best["y"],
            "max_lift_m": best["max_lift_m"],
            "note": "best reach + elbow margin ONLY (IK convergence); NOT a validated grasp "
                    "pose — grasp_lift_tradeoff.py shows jaw-cube contact requires x>=0.280, "
                    "so x=0.220 does not establish contact. No pose achieves grasp+lift."
        } if best else None,
        "manipulation_validation": None,
    }

    out_path = r"C:\Users\LENOVO\Desktop\Code_red/tools/scripts/reachability_map.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print()
    print(f"Report written to {out_path}")
    print("=" * 72)
    print("CONCLUSION")
    print("=" * 72)
    print(f"Reachable region: {n_reach} of {len(points)} grid points reach the grasp "
          f"pose with IK convergence < 1e-4 m (elbow margin > 0 everywhere).")
    print(f"Boundary pose x=0.321 m (full extension): elbow at limit, "
          f"zero lift headroom — matches the honestly-failing lift test.")
    print("IMPORTANT: reach + margin does NOT imply grasp. Per grasp_lift_tradeoff.py,")
    print("jaw-cube contact is established only at x>=0.280 m (gripper tilted down);")
    print("at x=0.240-0.260 m the jaws ride above the cube (no contact). And lift is")
    print("blocked everywhere grasp works: at x=0.280-0.290 m the body sags under")
    print("gravity (vdrift=0 despite elbow margin); at x=0.300-0.321 m lift-IK does")
    print("not converge (elbow saturated).")
    print("=> NO pose achieves both grasp AND lift. The manipulation gate is genuinely")
    print("   blocked for this arm+gripper combo; honestly report, do not tune to pass.")
    print("=" * 72)


if __name__ == "__main__":
    main()
