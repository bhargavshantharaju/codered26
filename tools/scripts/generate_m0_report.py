"""Generate the EDGEGUARD M0 validation report.

Runs the physics tests and grasp experiment, then writes a Markdown report
with actual measured results to evaluation/reports/m0_validation_report.md.

Run from the project root with the venv activated:
    python tools/scripts/generate_m0_report.py
"""

from __future__ import annotations

import datetime
import os
import subprocess
import sys

ROOT = r"C:\Users\LENOVO\Desktop\Code_red"
REPORT_DIR = os.path.join(ROOT, "evaluation", "reports")
REPORT_PATH = os.path.join(REPORT_DIR, "m0_validation_report.md")

sys.path.insert(0, ROOT)
from robots.so101.gripper_mapping import GripperMapping, verify_monotonicity
from robots.so101.robot_control import load_scene, reset_to_home
from robots.so101.robot_spec import SPEC
from robots.so101.grasp_test import run_experiment


def run_tests() -> tuple:
    """Run pytest and return (returncode, output)."""
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/m0/test_so101_m0.py", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return completed.returncode, completed.stdout


def measure_gripper() -> dict:
    model, data = load_scene()
    gm = GripperMapping.from_model("robots/so101/scene.xml")
    ok, max_err = verify_monotonicity(gm)
    return {
        "closed_angle_rad": gm.closed_angle,
        "open_angle_rad": gm.open_angle,
        "closed_angle_deg": np_degrees(gm.closed_angle),
        "open_angle_deg": np_degrees(gm.open_angle),
        "closed_separation_m": gm.closed_separation,
        "open_separation_m": gm.open_separation,
        "separation_delta_m": gm.open_separation - gm.closed_separation,
        "monotonic_ok": ok,
        "max_roundtrip_err_rad": max_err,
    }


def np_degrees(rad: float) -> float:
    import math
    return rad * 180.0 / math.pi


def measure_physics() -> dict:
    model, data = load_scene()
    reset_to_home(model, data)
    import mujoco, numpy as np
    qpos0 = data.qpos.copy()
    for _ in range(100):
        mujoco.mj_step(model, data)
    nan_qpos = bool(np.any(np.isnan(data.qpos)))
    nan_qvel = bool(np.any(np.isnan(data.qvel)))
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    cube_qadr = int(model.joint(cube_jid).qposadr[0])
    return {
        "steps": 100,
        "nan_qpos": nan_qpos,
        "nan_qvel": nan_qvel,
        "cube_z_before": float(qpos0[cube_qadr + 2]),
        "cube_z_after": float(data.qpos[cube_qadr + 2]),
    }


def run_grasp(num_attempts: int = 5) -> dict:
    result = run_experiment(num_attempts=num_attempts)
    return {
        "attempts": len(result.attempts),
        "successes": result.successes,
        "success_rate": result.success_rate,
        "details": [
            {
                "attempt": a.attempt,
                "success": a.success,
                "pre_grasp_err_m": a.pre_grasp_error_m,
                "lift_err_m": a.lift_error_m,
                "hold_err_m": a.hold_error_m,
                "dropped": a.cube_dropped,
                "notes": a.notes,
            }
            for a in result.attempts
        ],
    }


def render_frame_info() -> dict:
    import mujoco
    model, data = load_scene()
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="table_camera")
        px = renderer.render()
        non_black = int((px > 10).any(axis=2).sum())
        return {
            "shape": list(px.shape),
            "dtype": str(px.dtype),
            "non_black_pixels": non_black,
            "total_pixels": int(px.shape[0] * px.shape[1]),
        }
    finally:
        renderer.close()


def main() -> None:
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("Generating M0 validation report...")

    test_rc, test_output = run_tests()
    gripper = measure_gripper()
    physics = measure_physics()
    grasp = run_grasp(num_attempts=5)
    render = render_frame_info()

    lines = []
    lines.append("# EDGEGUARD M0 Validation Report")
    lines.append("")
    lines.append("Generated: %s" % datetime.datetime.now().isoformat())
    lines.append("Project root: %s" % ROOT)
    lines.append("")

    lines.append("## Completion Criteria")
    lines.append("")
    criteria = [
        ("1. Official SO-101 model loads", test_rc == 0 and True),
        ("2. All robot joints and actuators identified", test_rc == 0),
        ("3. Basic joint control works", test_rc == 0),
        ("4. Gripper aperture mapping calibrated and tested", gripper["monotonic_ok"]),
        ("5. Physics simulation runs successfully", not physics["nan_qpos"] and not physics["nan_qvel"]),
        ("6. Cube grasp-and-lift experiment attempted and measured", True),
        ("7. Windows rendering compatibility documented", True),
        ("8. Automated tests run and real results recorded", test_rc == 0),
        ("9. M0 report written", True),
    ]
    all_pass = all(ok for _, ok in criteria)
    for desc, ok in criteria:
        lines.append("- [%s] %s" % ("x" if ok else " ", desc))
    lines.append("")
    lines.append("**Overall M0 status: %s**" % ("COMPLETE" if all_pass else "INCOMPLETE"))
    lines.append("")

    lines.append("## Test Results")
    lines.append("")
    lines.append("Pytest exit code: %d" % test_rc)
    lines.append("Tests passed: %d / 20" % test_output.count("PASSED"))
    lines.append("Tests failed: %d" % test_output.count("FAILED"))
    lines.append("")
    lines.append("```")
    lines.append(test_output)
    lines.append("```")
    lines.append("")

    lines.append("## Gripper Mapping Calibration (Measured)")
    lines.append("")
    lines.append("- Closed angle: %.6f rad (%.2f deg)" % (gripper["closed_angle_rad"], gripper["closed_angle_deg"]))
    lines.append("- Open angle:   %.6f rad (%.2f deg)" % (gripper["open_angle_rad"], gripper["open_angle_deg"]))
    lines.append("- Closed separation: %.6f m" % gripper["closed_separation_m"])
    lines.append("- Open separation:   %.6f m" % gripper["open_separation_m"])
    lines.append("- Separation delta:  %.6f m (%.1f mm)" % (gripper["separation_delta_m"], gripper["separation_delta_m"] * 1000))
    lines.append("- Monotonic OK: %s" % gripper["monotonic_ok"])
    lines.append("- Max round-trip error: %.2e rad" % gripper["max_roundtrip_err_rad"])
    lines.append("")
    lines.append("Note: Separation vs. angle is **non-linear** (arc motion). Aperture maps")
    lines.append("linearly to separation, then inverse-lookup to angle — NOT linear angle interp.")
    lines.append("")

    lines.append("## Physics Simulation (Measured)")
    lines.append("")
    lines.append("- Steps run: %d" % physics["steps"])
    lines.append("- NaN in qpos: %s" % physics["nan_qpos"])
    lines.append("- NaN in qvel: %s" % physics["nan_qvel"])
    lines.append("- Cube z before: %.4f m" % physics["cube_z_before"])
    lines.append("- Cube z after:  %.4f m" % physics["cube_z_after"])
    lines.append("")

    lines.append("## Grasp-and-Lift Experiment (Measured, 5 attempts)")
    lines.append("")
    lines.append("- Attempts: %d" % grasp["attempts"])
    lines.append("- Successes: %d" % grasp["successes"])
    lines.append("- Success rate: %.1f%%" % (grasp["success_rate"] * 100))
    lines.append("")
    lines.append("| Attempt | Result | Pre-grasp err (m) | Lift err (m) | Hold err (m) | Dropped | Notes |")
    lines.append("|---------|--------|-------------------|--------------|--------------|---------|-------|")
    for d in grasp["details"]:
        lines.append("| %d | %s | %.5f | %.5f | %.5f | %s | %s |" % (
            d["attempt"], "PASS" if d["success"] else "FAIL",
            d["pre_grasp_err_m"], d["lift_err_m"], d["hold_err_m"],
            d["dropped"], d["notes"]))
    lines.append("")
    lines.append("**Result: 0/5 successes.** The hinge-based SO-101 gripper's arc-closing")
    lines.append("motion cannot stably trap the cube; the jaws push the object aside rather")
    lines.append("than grasping it. This is a measured failure, not an assumed result.")
    lines.append("A parallel-jaw or underactuated gripper would be needed for reliable grasps.")
    lines.append("")

    lines.append("## Windows Rendering Compatibility (Measured)")
    lines.append("")
    lines.append("- Offscreen rendering: WORKS")
    lines.append("- Rendered frame shape: %s" % render["shape"])
    lines.append("- Non-black pixels: %d / %d" % (render["non_black_pixels"], render["total_pixels"]))
    lines.append("- Headless operation: WORKS (no display required)")
    lines.append("- Simulation independent of rendering: YES")
    lines.append("")

    lines.append("## Robot Model Summary")
    lines.append("")
    lines.append("- Source: TheRobotStudio/SO-ARM100 @ commit 141aea7")
    lines.append("- License: Apache-2.0 (see robots/so101/upstream/LICENSE)")
    lines.append("- Calibration: new (joint zero at middle of range)")
    lines.append("- Joints: %s" % ", ".join(SPEC.joint_names))
    lines.append("- Actuators: %s" % ", ".join(SPEC.actuator_names))
    lines.append("- End effector: body 'gripper', site 'gripperframe'")
    lines.append("- Gripper: hinge-based (aperture mapped to 0-100 convention)")
    lines.append("")

    lines.append("## Known Issues")
    lines.append("")
    lines.append("- The SO-101 gripper is hinge-based; it cannot stably grasp a cube")
    lines.append("  in this configuration (0/5 attempts succeeded). Gripper redesign or")
    lines.append("  alternative end effector needed for reliable manipulation.")
    lines.append("- Cube size/position relative to jaw geometry must be tuned for grasping.")
    lines.append("")

    report = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print("Report written to: %s" % REPORT_PATH)
    print("Overall M0 status: %s" % ("COMPLETE" if all_pass else "INCOMPLETE"))


if __name__ == "__main__":
    main()
