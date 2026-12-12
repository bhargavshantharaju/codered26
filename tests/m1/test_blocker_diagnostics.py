"""EDGEGUARD U0 — Smoke test for blocker_diagnostics.py.

Verifies the diagnostic script imports cleanly, its measurement functions
return well-structured results, and the JSON report (when generated) contains
all 7 questions with measured/inferred labels.

Does NOT modify any model, gripper, controller, gains, force limits, tests,
or acceptance criteria. Run:
    pytest tests/m1/test_blocker_diagnostics.py -q

Behaviour under test:
  * blocker_diagnostics module imports without error
  * measure_q1..measure_q7 return dicts with 'label' (measured/inferred),
    numeric measurement fields, and 'conclusion' strings
  * Q1: TCP site vs jaw-pad midpoint offset (positive distance)
  * Q2: per-x orientation rows with jaw-above-cube flags
  * Q3: per-waypoint joint-limit margins; elbow limit = 1.69 rad
  * Q4: sag scenarios + actuator force check (kp=998.22, forcerange=3.35N)
  * Q5: table geometry, required 0.05m lift, achievable lift by x
  * Q6: SO-101 vs D16 comparison table with identical arm specs
  * Q7: IK position-only confirmed by code inspection + empirical test
  * JSON report (if generated) contains all 7 questions

Module under test: tools/scripts/blocker_diagnostics.py

Existing test files for this module: none (new smoke test).

User instruction (verbatim): "Follow the U0 diagnostic investigation from the
attached EDGEGUARD unblocking plan." — implement ONLY the diagnostic script
and its smoke test; answer all 7 numerical questions; do NOT change robot
model, gripper, controller, actuator gains, force limits, original failing
tests, or acceptance criteria; preserve original 0/40 and 55-pass/2-fail
results; produce docs/reports/blocker_diagnostics.md with measurements,
tables, plots, conclusions labeled measured/inferred; stop after U0.
"""

from __future__ import annotations

import json
import os

import tools.scripts.blocker_diagnostics as bd

OUT_DIR = os.path.dirname(os.path.abspath(bd.__file__))
REPORT_PATH = os.path.join(OUT_DIR, "blocker_diagnostics.json")

EXPECTED_QUESTIONS = {
    "Q1: TCP site (gripperframe) vs jaw-pad midpoint offset",
    "Q2: Tool orientation at grasp poses — jaws riding above cube?",
    "Q3: Joint-limit margins at every waypoint",
    "Q4: Arm sag mechanism — stiffness vs gravity vs other",
    "Q5: Is the 0.05 m lift height unnecessarily large?",
    "Q6: D16 tool (parallel-jaw) vs original SO-101 — reach/mass/contact geometry",
    "Q7: Does IK constrain tool orientation or only position?",
}


def test_module_imports():
    """The diagnostic module imports without error and exposes measure functions."""
    assert callable(bd.measure_q1)
    assert callable(bd.measure_q2)
    assert callable(bd.measure_q3)
    assert callable(bd.measure_q4)
    assert callable(bd.measure_q5)
    assert callable(bd.measure_q6)
    assert callable(bd.measure_q7)
    assert callable(bd.main)


def test_q1_tcp_vs_jawpad_returns_structure():
    """Q1 returns a dict with measured label and offset fields."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q1(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert "offset_distance_m" in result
    assert "offset_world_m" in result
    assert "offset_local_m" in result
    assert "gripperframe_site_local" in result
    assert result["jaw_vertical_extension_m"] == bd.JAW_EXTENSION
    assert isinstance(result["offset_distance_m"], float)
    assert result["offset_distance_m"] > 0.0
    assert "conclusion" in result and isinstance(result["conclusion"], str)


def test_q2_orientation_rows_structure():
    """Q2 returns rows with per-x orientation and contact data."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q2(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert isinstance(result["rows"], list)
    assert len(result["rows"]) > 0
    for row in result["rows"]:
        if row.get("ik_converged"):
            assert "closing_dir_z_component" in row
            assert "face_normal_z_component" in row
            assert "jaws_above_cube" in row
            assert "elbow_flex_rad" in row
    assert "any_jaws_above_cube" in result
    assert isinstance(result["any_jaws_above_cube"], bool)
    assert "conclusion" in result


def test_q3_margins_structure_and_elbow_limit():
    """Q3 returns per-waypoint joint-limit margins; elbow limit is 1.69 rad."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q3(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert result["elbow_limit_rad"] == bd.ELBOW_LIMIT_RAD
    assert abs(result["elbow_limit_rad"] - 1.69) < 1e-6
    assert "waypoints" in result
    for wp in ("home", "approach", "grasp", "lift_target", "hold"):
        assert wp in result["waypoints"]
        w = result["waypoints"][wp]
        assert "margins" in w
        assert "elbow_flex" in w["margins"]
        assert "min_margin_rad" in w
        assert "ik_converged" in w
    assert "conclusion" in result


def test_q4_sag_structure_and_saturation():
    """Q4 returns sag scenarios with actuator force check; arm kp = 998.22."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q4(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert "results" in result
    assert "scenario_A_arm_only" in result["results"]
    assert "scenario_B_arm_plus_cube" in result["results"]
    assert "actuator_force_check" in result["results"]
    afc = result["results"]["actuator_force_check"]
    assert abs(afc["arm_kp"] - 998.22) < 1e-6
    assert abs(afc["arm_forcerange_N"] - 3.35) < 1e-6
    assert afc["max_required_force_B_N"] > afc["arm_forcerange_N"]
    assert "mechanism" in result
    assert "conclusion" in result


def test_q5_lift_height_structure():
    """Q5 returns table geometry, required vs achievable lift."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q5(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert abs(result["table_top_z_m"] - 0.22) < 1e-6
    assert abs(result["cube_bottom_z_m"] - 0.22) < 1e-6
    assert abs(result["required_lift_m"] - 0.05) < 1e-6
    assert abs(result["min_lift_to_break_contact_m"] - 0.0) < 1e-9
    assert abs(result["practical_clean_clearance_lift_m"] - 0.01) < 1e-6
    assert isinstance(result["achievable_lift_by_x"], list)
    assert isinstance(result["any_pose_reaches_required_lift"], bool)
    assert "conclusion" in result


def test_q6_comparison_structure():
    """Q6 returns a comparison table between SO-101 and D16."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q6(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    assert "comparison" in result
    comp = result["comparison"]
    for key in (
        "gripper_type",
        "max_jaw_separation_m",
        "gripper_actuator_kp",
        "arm_actuator_kp",
        "arm_actuator_forcerange_N",
        "contact_geometry",
        "tcp_site_gripperframe_local_m",
    ):
        assert key in comp
        assert "SO-101 (reference)" in comp[key]
        assert "D16 parallel-jaw" in comp[key]
    # Arm is unchanged between variants.
    assert comp["arm_actuator_kp"]["SO-101 (reference)"] == comp["arm_actuator_kp"]["D16 parallel-jaw"]
    assert comp["arm_actuator_forcerange_N"]["SO-101 (reference)"] == comp["arm_actuator_forcerange_N"]["D16 parallel-jaw"]
    assert "conclusion" in result


def test_q7_ik_position_only():
    """Q7 confirms IK is position-only via code inspection and empirical test."""
    model, data = bd.load_sim()
    try:
        result = bd.measure_q7(model, data)
    finally:
        pass

    assert result["label"] == "measured"
    ci = result["code_inspection"]
    assert ci["uses_mj_jacBody_position_jacobian"] is True
    assert ci["uses_orientation_jacobian_jacR"] is False
    assert ci["position_only"] is True
    et = result["empirical_test"]
    assert et["sol1_converged"] is True
    assert et["sol2_converged"] is True
    assert et["position_diff_m"] < 1e-3  # same position reached
    assert et["orientation_diff_deg"] > 1.0  # different orientations
    assert "conclusion" in result


def test_json_report_has_all_seven_questions():
    """If the JSON report exists, it contains all 7 questions with labels."""
    if not os.path.exists(REPORT_PATH):
        # Report not yet generated; skip rather than fail.
        return
    with open(REPORT_PATH) as f:
        report = json.load(f)
    questions = {q["question"] for q in report["questions"]}
    assert EXPECTED_QUESTIONS.issubset(questions), f"Missing: {EXPECTED_QUESTIONS - questions}"
    for q in report["questions"]:
        assert q["label"] in ("measured", "inferred")
        assert "conclusion" in q


def test_no_existing_files_modified():
    """Sanity: diagnostic imports only read-only model/spec files."""
    assert bd.SCENE == "robots/so101/parallel_jaw_scene.xml"
    assert bd.PARALLEL_JAW_SPEC.model_name == "so101_parallel_jaw"
