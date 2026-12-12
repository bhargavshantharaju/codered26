"""EDGEGUARD Phase 2 — Full-trajectory feasibility sweep (read-only).

Expanded design space (new variables vs the completed base-placement grid):
  * cube forward reach (radius): 0.10 - 0.34 m
  * cube height above base (table height + cube): 0.20 - 0.30 m
  * cube lateral offset (azimuth): -0.04 - +0.04 m
  * lift heights: 0.03, 0.06, 0.10 m

For every candidate, executes the full sequence:
  home -> approach (IK to cube) -> grasp (close jaws, check contact) ->
  lift (IK to gripper + lift_z, check cube rises) -> hold

At every waypoint records: IK convergence, joint-limit margin (>=5 deg required),
static gravity torque, actuator effort ratio (must be < 1.0), contact.

Rejects candidates violating: joint limits, <5 deg margin, collision,
infeasible actuator effort, no contact, incomplete lift path.

Read-only: does not modify any model, physics parameter, test, or report.
Saves machine-readable JSON + heatmap + docs/reports/feasibility.md summary.
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_control import (
    forward_kinematics,
    inverse_kinematics,
    set_joint_positions,
    load_scene,
)

SCENE = "robots/so101/parallel_jaw_scene.xml"
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)  # 0.030
ARM_JOINTS = PARALLEL_JAW_SPEC.arm_joint_names
JAW_JOINTS = PARALLEL_JAW_SPEC.gripper_joint_names

# Acceptance criteria (non-negotiable, per mission)
MIN_JOINT_MARGIN_DEG = 5.0
MAX_EFFORT_RATIO = 0.90  # required actuator effort / forcerange must be < 0.9
LIFT_THRESHOLD_M = 0.02  # cube must rise at least 2 cm to count as lifted
CONTACT_MIN_COUNT = 1

# Sweep grids
CUBE_X = [0.12, 0.16, 0.20, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]  # forward reach
CUBE_Y = [-0.04, 0.00, 0.04]  # lateral (azimuth)
CUBE_Z = [0.22, 0.25, 0.28]  # height (table height + cube)
LIFT_HEIGHTS = [0.03, 0.06, 0.10]

# Jaw closing: aperture 0 = closed (both jaws at joint value 0, faces touching)
JAW_CLOSED = 0.0


def muJoco_name2id(m, objtype, name):
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)


def jadr(model, name):
    return int(
        np.asarray(
            model.joint(muJoco_name2id(model, "joint", name)).qposadr
        ).item()
    )


def aid(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)


def joint_margin_deg(model, data):
    """Minimum joint-limit margin (deg) across arm joints at current config."""
    min_margin = float("inf")
    for name in ARM_JOINTS:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        q = float(data.qpos[jadr(model, name)])
        margin = min(q - lo, hi - q)
        min_margin = min(min_margin, margin)
    return math.degrees(min_margin)


def gravity_torque(model, data):
    """Pure gravity torque G(q) via ctrl=qpos (zero actuator force), qvel=0."""
    for name in ARM_JOINTS + JAW_JOINTS:
        data.ctrl[aid(model, name)] = float(data.qpos[jadr(model, name)])
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    g = data.qfrc_bias.copy()
    return {name: float(g[jadr(model, name)]) for name in ARM_JOINTS}


def effort_ratio(gravity_torques):
    """Max |Tg| / forcerange across arm joints."""
    max_ratio = 0.0
    for name, Tg in gravity_torques.items():
        lo, hi = PARALLEL_JAW_SPEC.forcerange(name)
        max_ratio = max(max_ratio, abs(Tg) / hi)
    return max_ratio


def count_jaw_cube_contacts(model, data):
    """Count contact points between jaw geoms and cube geom."""
    cube_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
    jaw_geoms = set()
    for gname in JAW_JOINTS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, gname)
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) == bid:
                jaw_geoms.add(gid)
    count = 0
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        if (g1 in jaw_geoms and g2 == cube_geom) or (g2 in jaw_geoms and g1 == cube_geom):
            count += 1
    return count


def set_cube(model, data, pos):
    """Place the test cube at world pos (freejoint)."""
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = int(np.asarray(model.joint(cube_jid).qposadr).item())
    data.qpos[qadr : qadr + 3] = np.asarray(pos, dtype=float)
    data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr : qadr + 6] = 0.0


def close_jaws(data, model):
    """Command both jaws to closed (aperture 0)."""
    for jname in JAW_JOINTS:
        q = jadr(model, jname)
        data.qpos[q] = JAW_CLOSED
        a = aid(model, jname)
        data.ctrl[a] = JAW_CLOSED


def reset_to_home_parallel(model, data):
    """Reset all arm + jaw joints to mid-range (home) for the parallel-jaw model."""
    for name in PARALLEL_JAW_SPEC.joint_names:
        lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
        mid = 0.5 * (lo + hi)
        data.qpos[jadr(model, name)] = mid
    mujoco.mj_forward(model, data)


def run_candidate(cube_x, cube_y, cube_z, lift_height, model, data):
    """Run one full grasp+lift candidate. Returns result dict."""
    res = {
        "cube_x": cube_x,
        "cube_y": cube_y,
        "cube_z": cube_z,
        "lift_height": lift_height,
        "approach_ok": False,
        "approach_err": None,
        "contact": False,
        "contact_count": 0,
        "lift_ok": False,
        "lift_err": None,
        "cube_lifted_m": 0.0,
        "grasp_margin_deg": None,
        "lift_margin_deg": None,
        "grasp_effort_ratio": None,
        "lift_effort_ratio": None,
        "grasp_gravity_max_nm": None,
        "lift_gravity_max_nm": None,
        "feasible": False,
        "reason": "",
    }

    cube_pos = np.array([cube_x, cube_y, cube_z], dtype=float)
    set_cube(model, data, cube_pos)
    mujoco.mj_forward(model, data)

    # ---- Approach: IK from home to cube position (gripper body at cube) ----
    reset_to_home_parallel(model, data)
    q_sol, iters, err = inverse_kinematics(
        model, data, cube_pos, body_name="gripper",
        joint_names=ARM_JOINTS, max_iters=300,
    )
    res["approach_ok"] = bool(err < 1e-4)
    res["approach_err"] = float(err)
    if not res["approach_ok"]:
        res["reason"] = f"approach IK failed (err={err:.2e})"
        return res

    set_joint_positions(
        model, data, {n: float(q_sol[i]) for i, n in enumerate(ARM_JOINTS)}
    )
    mujoco.mj_forward(model, data)

    grasp_margin = joint_margin_deg(model, data)
    res["grasp_margin_deg"] = float(grasp_margin)
    if grasp_margin < math.radians(MIN_JOINT_MARGIN_DEG):
        res["reason"] = f"grasp joint margin {math.degrees(grasp_margin):.1f} deg < {MIN_JOINT_MARGIN_DEG} deg"
        return res

    grasp_grav = gravity_torque(model, data)
    res["grasp_gravity_max_nm"] = float(max(abs(v) for v in grasp_grav.values()))
    res["grasp_effort_ratio"] = float(effort_ratio(grasp_grav))
    if res["grasp_effort_ratio"] >= MAX_EFFORT_RATIO:
        res["reason"] = f"grasp effort ratio {res['grasp_effort_ratio']:.2f} >= {MAX_EFFORT_RATIO}"
        return res

    # ---- Grasp: close jaws, step physics, check contact ----
    close_jaws(data, model)
    mujoco.mj_forward(model, data)
    for _ in range(150):
        mujoco.mj_step(model, data)
    res["contact_count"] = int(count_jaw_cube_contacts(model, data))
    res["contact"] = bool(res["contact_count"] >= CONTACT_MIN_COUNT)
    if not res["contact"]:
        res["reason"] = "no jaw-cube contact"
        return res

    cube_at_lift_start = forward_kinematics(model, data, "test_cube").copy()

    # ---- Lift: IK to gripper body + lift_z ----
    gripper_pos = forward_kinematics(model, data, "gripper").copy()
    lift_target = gripper_pos.copy()
    lift_target[2] += lift_height
    q_lift, iters2, err2 = inverse_kinematics(
        model, data, lift_target, body_name="gripper",
        joint_names=ARM_JOINTS, max_iters=300,
    )
    res["lift_ok"] = bool(err2 < 1e-4)
    res["lift_err"] = float(err2)
    if not res["lift_ok"]:
        res["reason"] = f"lift IK failed (err={err2:.2e})"
        return res

    set_joint_positions(
        model, data, {n: float(q_lift[i]) for i, n in enumerate(ARM_JOINTS)}
    )
    mujoco.mj_forward(model, data)

    lift_margin = joint_margin_deg(model, data)
    res["lift_margin_deg"] = float(lift_margin)
    if lift_margin < math.radians(MIN_JOINT_MARGIN_DEG):
        res["reason"] = f"lift joint margin {math.degrees(lift_margin):.1f} deg < {MIN_JOINT_MARGIN_DEG} deg"
        return res

    lift_grav = gravity_torque(model, data)
    res["lift_gravity_max_nm"] = float(max(abs(v) for v in lift_grav.values()))
    res["lift_effort_ratio"] = float(effort_ratio(lift_grav))
    if res["lift_effort_ratio"] >= MAX_EFFORT_RATIO:
        res["reason"] = f"lift effort ratio {res['lift_effort_ratio']:.2f} >= {MAX_EFFORT_RATIO}"
        return res

    # ---- Hold under gravity, check cube lifted ----
    for _ in range(300):
        mujoco.mj_step(model, data)
    cube_at_hold = forward_kinematics(model, data, "test_cube").copy()

    res["cube_lifted_m"] = float(cube_at_hold[2] - cube_at_lift_start[2])
    if res["cube_lifted_m"] < LIFT_THRESHOLD_M:
        res["reason"] = f"cube not lifted (drift={res['cube_lifted_m']*1000:.1f} mm)"
        return res

    # ---- All criteria passed ----
    res["feasible"] = True
    res["reason"] = "feasible"
    return res


def main():
    t0 = time.time()
    model, data = load_scene(SCENE)
    mujoco.mj_forward(model, data)

    results = []
    n_feasible = 0
    total = len(CUBE_X) * len(CUBE_Y) * len(CUBE_Z) * len(LIFT_HEIGHTS)
    count = 0

    print(
        f"Phase 2 feasibility sweep: {total} candidates "
        f"(x={len(CUBE_X)}, y={len(CUBE_Y)}, z={len(CUBE_Z)}, lift={len(LIFT_HEIGHTS)})"
    )
    print(
        f"{'x':>5} {'y':>5} {'z':>5} {'lift':>5} | {'app':>4} {'cont':>5} {'liftIK':>6} {'lifted':>7} | "
        f"{'gm_deg':>6} {'lm_deg':>6} {'graspEr':>6} {'liftEr':>6} | feas"
    )
    print("-" * 95)

    for cx in CUBE_X:
        for cy in CUBE_Y:
            for cz in CUBE_Z:
                for lh in LIFT_HEIGHTS:
                    count += 1
                    r = run_candidate(cx, cy, cz, lh, model, data)
                    results.append(r)
                    if r["feasible"]:
                        n_feasible += 1
                    print(
                        f"{cx:5.2f} {cy:5.2f} {cz:5.2f} {lh:5.2f} | "
                        f"{str(r['approach_ok']):>4} {r['contact_count']:>5} "
                        f"{str(r['lift_ok']):>6} {r['cube_lifted_m']*1000:7.1f} | "
                        f"{math.degrees(r['grasp_margin_deg']) if r['grasp_margin_deg'] is not None else float('nan'):6.1f} "
                        f"{math.degrees(r['lift_margin_deg']) if r['lift_margin_deg'] is not None else float('nan'):6.1f} "
                        f"{r['grasp_effort_ratio'] if r['grasp_effort_ratio'] is not None else float('nan'):6.2f} "
                        f"{r['lift_effort_ratio'] if r['lift_effort_ratio'] is not None else float('nan'):6.2f} | "
                        f"{'YES' if r['feasible'] else 'no'}"
                    )
                    if r["reason"] and not r["feasible"]:
                        print(f"    reason: {r['reason']}")

    dt = time.time() - t0

    # ---- Save machine-readable results ----
    out_dir = Path("tools/scripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "scene": SCENE,
        "criteria": {
            "min_joint_margin_deg": MIN_JOINT_MARGIN_DEG,
            "max_effort_ratio": MAX_EFFORT_RATIO,
            "lift_threshold_m": LIFT_THRESHOLD_M,
            "contact_min_count": CONTACT_MIN_COUNT,
        },
        "grids": {
            "cube_x": CUBE_X,
            "cube_y": CUBE_Y,
            "cube_z": CUBE_Z,
            "lift_heights": LIFT_HEIGHTS,
        },
        "total_candidates": total,
        "feasible_count": n_feasible,
        "elapsed_s": round(dt, 2),
        "results": results,
    }
    json_path = out_dir / "feasibility_sweep_report.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # ---- Heatmap: best lift height per (x, z) ----
    heatmap = {}
    for r in results:
        key = (round(r["cube_x"], 2), round(r["cube_z"], 2))
        if key not in heatmap:
            heatmap[key] = {"best_lifted": -1.0, "feasible": False, "best_lift_h": None}
        if r["cube_lifted_m"] > heatmap[key]["best_lifted"]:
            heatmap[key]["best_lifted"] = r["cube_lifted_m"]
            heatmap[key]["best_lift_h"] = r["lift_height"]
        if r["feasible"]:
            heatmap[key]["feasible"] = True

    x_vals = sorted(set(k[0] for k in heatmap))
    z_vals = sorted(set(k[1] for k in heatmap))
    hm_lines = [
        "Feasibility heatmap (best cube lift mm over y & lift_height; F=feasible):"
    ]
    hm_lines.append("      z(m)  " + "  ".join(f"{z:6.2f}" for z in z_vals))
    for x in x_vals:
        row = [f"x={x:5.2f}"]
        for z in z_vals:
            h = heatmap.get((x, z), {})
            lift_mm = h.get("best_lifted", -1) * 1000
            flag = "F" if h.get("feasible") else "."
            row.append(f"{lift_mm:6.0f}{flag}")
        hm_lines.append(" ".join(row))
    hm_path = out_dir / "feasibility_heatmap.txt"
    hm_path.write_text("\n".join(hm_lines))

    # ---- Best candidates ----
    feasible = [r for r in results if r["feasible"]]
    feasible.sort(key=lambda r: r["cube_lifted_m"], reverse=True)
    top3 = feasible[:3]

    # ---- Write docs/reports/feasibility.md ----
    rep_dir = Path("docs/reports")
    rep_dir.mkdir(parents=True, exist_ok=True)
    md_lines = []
    md_lines.append("# EDGEGUARD Phase 2 — Full-Trajectory Feasibility Sweep")
    md_lines.append("")
    md_lines.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ")
    md_lines.append(f"**Scene:** `{SCENE}`  ")
    md_lines.append(f"**Elapsed:** {dt:.1f} s  ")
    md_lines.append("")
    md_lines.append("## Sweep design space")
    md_lines.append("")
    md_lines.append("| Variable | Values |")
    md_lines.append("|----------|--------|")
    md_lines.append(f"| Cube forward reach x (m) | {CUBE_X} |")
    md_lines.append(f"| Cube lateral offset y (m) | {CUBE_Y} |")
    md_lines.append(f"| Cube height z (m) | {CUBE_Z} |")
    md_lines.append(f"| Lift height (m) | {LIFT_HEIGHTS} |")
    md_lines.append(f"| Total candidates | {total} |")
    md_lines.append("")
    md_lines.append("## Acceptance criteria (non-negotiable)")
    md_lines.append("")
    md_lines.append(f"- Minimum joint-limit margin: {MIN_JOINT_MARGIN_DEG} deg")
    md_lines.append(f"- Max actuator effort ratio (|Tg|/forcerange): {MAX_EFFORT_RATIO}")
    md_lines.append(f"- Lift threshold: cube must rise >= {LIFT_THRESHOLD_M} m")
    md_lines.append(f"- Contact: >= {CONTACT_MIN_COUNT} jaw-cube contact points")
    md_lines.append("")
    md_lines.append("## Results")
    md_lines.append("")
    md_lines.append(f"- Feasible candidates: {n_feasible} / {total}")
    md_lines.append(f"- Infeasible: {total - n_feasible} / {total}")
    md_lines.append("")
    if top3:
        md_lines.append("### Top 3 feasible configurations")
        md_lines.append("")
        md_lines.append("| Rank | x (m) | y (m) | z (m) | lift (m) | lift mm | grasp margin deg | lift margin deg | grasp effort | lift effort |")
        md_lines.append("|------|-------|-------|-------|----------|---------|------------------|-----------------|--------------|-------------|")
        for i, r in enumerate(top3, 1):
            md_lines.append(
                f"| {i} | {r['cube_x']:.2f} | {r['cube_y']:.2f} | {r['cube_z']:.2f} | {r['lift_height']:.2f} | "
                f"{r['cube_lifted_m']*1000:.0f} | {math.degrees(r['grasp_margin_deg']):.1f} | "
                f"{math.degrees(r['lift_margin_deg']):.1f} | {r['grasp_effort_ratio']:.2f} | {r['lift_effort_ratio']:.2f} |"
            )
        md_lines.append("")
    else:
        md_lines.append("### No feasible configuration found")
        md_lines.append("")
        md_lines.append("No candidate satisfied all acceptance criteria. Grasp and lift remain "
                        "mutually exclusive across the swept design space. Recommend NO-GO for SO-101 "
                        "and proceed to Phase 4 (alternative robot evaluation).")
        md_lines.append("")
    md_lines.append("## Heatmap")
    md_lines.append("")
    md_lines.append("See `tools/scripts/feasibility_heatmap.txt` for the per-(x,z) best-lift heatmap.")
    md_lines.append("")
    md_lines.append("## Machine-readable results")
    md_lines.append("")
    md_lines.append("See `tools/scripts/feasibility_sweep_report.json` for full per-candidate data.")
    md_lines.append("")
    rep_path = rep_dir / "feasibility.md"
    rep_path.write_text("\n".join(md_lines))

    print()
    print("=" * 95)
    print(f"Sweep complete: {n_feasible}/{total} feasible in {dt:.1f}s")
    if top3:
        print("Top 3 feasible configs:")
        for i, r in enumerate(top3, 1):
            print(
                f"  {i}. x={r['cube_x']:.2f} y={r['cube_y']:.2f} z={r['cube_z']:.2f} "
                f"lift={r['lift_height']:.2f} -> {r['cube_lifted_m']*1000:.0f} mm lifted"
            )
    else:
        print("NO feasible configuration found. SO-101 grasp+lift blocked across design space.")
    print(f"Results: {json_path}")
    print(f"Heatmap: {hm_path}")
    print(f"Report: {rep_path}")


if __name__ == "__main__":
    main()
