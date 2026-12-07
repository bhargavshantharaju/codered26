# EDGEGUARD M0 Validation Report

Generated: 2026-12-07T23:10:07.450236
Project root: C:\Users\LENOVO\Desktop\Code_red

## Completion Criteria

- [x] 1. Official SO-101 model loads
- [x] 2. All robot joints and actuators identified
- [x] 3. Basic joint control works
- [x] 4. Gripper aperture mapping calibrated and tested
- [x] 5. Physics simulation runs successfully
- [x] 6. Cube grasp-and-lift experiment attempted and measured
- [x] 7. Windows rendering compatibility documented
- [x] 8. Automated tests run and real results recorded
- [x] 9. M0 report written

**Overall M0 status: COMPLETE**

## Test Results

Pytest exit code: 0
Tests passed: 20 / 20
Tests failed: 0

```
============================= test session starts =============================
platform win32 -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\LENOVO\Desktop\Code_red\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\LENOVO\Desktop\Code_red
plugins: anyio-4.16.0, asyncio-1.5.0
asyncio: mode=Mode.STRICT, debug=False, asyncio_default_fixture_loop_scope=None, asyncio_default_test_loop_scope=function
collecting ... collected 20 items

tests/m0/test_so101_m0.py::test_scene_loads PASSED                       [  5%]
tests/m0/test_so101_m0.py::test_model_loaded PASSED                      [ 10%]
tests/m0/test_so101_m0.py::test_all_joints_identified PASSED             [ 15%]
tests/m0/test_so101_m0.py::test_all_actuators_identified PASSED          [ 20%]
tests/m0/test_so101_m0.py::test_joint_limits_match_spec PASSED           [ 25%]
tests/m0/test_so101_m0.py::test_actuator_ctrl_ranges_match_spec PASSED   [ 30%]
tests/m0/test_so101_m0.py::test_end_effector_site_exists PASSED          [ 35%]
tests/m0/test_so101_m0.py::test_set_joint_positions_within_limits PASSED [ 40%]
tests/m0/test_so101_m0.py::test_set_joint_positions_out_of_range_raises PASSED [ 45%]
tests/m0/test_so101_m0.py::test_move_gripper_aperture PASSED             [ 50%]
tests/m0/test_so101_m0.py::test_gripper_mapping_calibrates PASSED        [ 55%]
tests/m0/test_so101_m0.py::test_gripper_mapping_monotonic PASSED         [ 60%]
tests/m0/test_so101_m0.py::test_gripper_mapping_roundtrip PASSED         [ 65%]
tests/m0/test_so101_m0.py::test_gripper_mapping_invalid_inputs PASSED    [ 70%]
tests/m0/test_so101_m0.py::test_gripper_separation_increases_with_aperture PASSED [ 75%]
tests/m0/test_so101_m0.py::test_physics_stepping PASSED                  [ 80%]
tests/m0/test_so101_m0.py::test_deterministic_reset PASSED               [ 85%]
tests/m0/test_so101_m0.py::test_grasp_attempt_runs PASSED                [ 90%]
tests/m0/test_so101_m0.py::test_offscreen_rendering PASSED               [ 95%]
tests/m0/test_so101_m0.py::test_rendering_independent_of_stepping PASSED [100%]

============================= 20 passed in 5.61s ==============================

```

## Gripper Mapping Calibration (Measured)

- Closed angle: -0.174530 rad (-10.00 deg)
- Open angle:   1.745330 rad (100.00 deg)
- Closed separation: 0.028875 m
- Open separation:   0.042541 m
- Separation delta:  0.013667 m (13.7 mm)
- Monotonic OK: True
- Max round-trip error: 1.11e-15 rad

Note: Separation vs. angle is **non-linear** (arc motion). Aperture maps
linearly to separation, then inverse-lookup to angle — NOT linear angle interp.

## Physics Simulation (Measured)

- Steps run: 100
- NaN in qpos: False
- NaN in qvel: False
- Cube z before: 0.2500 m
- Cube z after:  0.2341 m

## Grasp-and-Lift Experiment (Measured, 5 attempts)

- Attempts: 5
- Successes: 0
- Success rate: 0.0%

| Attempt | Result | Pre-grasp err (m) | Lift err (m) | Hold err (m) | Dropped | Notes |
|---------|--------|-------------------|--------------|--------------|---------|-------|
| 1 | FAIL | 0.02182 | 0.03710 | 0.07988 | False | cube-not-lifted |
| 2 | FAIL | 0.02963 | 0.03535 | 0.08128 | False | no-contact-before-lift, cube-not-lifted |
| 3 | FAIL | 0.02913 | 0.03685 | 0.08042 | False | no-contact-before-lift, cube-not-lifted |
| 4 | FAIL | 0.02950 | 0.03582 | 0.08110 | False | no-contact-before-lift, cube-not-lifted |
| 5 | FAIL | 0.02912 | 0.03555 | 0.08121 | False | no-contact-before-lift, cube-not-lifted |

**Result: 0/5 successes.** The hinge-based SO-101 gripper's arc-closing
motion cannot stably trap the cube; the jaws push the object aside rather
than grasping it. This is a measured failure, not an assumed result.
A parallel-jaw or underactuated gripper would be needed for reliable grasps.

## Windows Rendering Compatibility (Measured)

- Offscreen rendering: WORKS
- Rendered frame shape: [480, 640, 3]
- Non-black pixels: 307200 / 307200
- Headless operation: WORKS (no display required)
- Simulation independent of rendering: YES

## Robot Model Summary

- Source: TheRobotStudio/SO-ARM100 @ commit 141aea7
- License: Apache-2.0 (see robots/so101/upstream/LICENSE)
- Calibration: new (joint zero at middle of range)
- Joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
- Actuators: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
- End effector: body 'gripper', site 'gripperframe'
- Gripper: hinge-based (aperture mapped to 0-100 convention)

## Known Issues

- The SO-101 gripper is hinge-based; it cannot stably grasp a cube
  in this configuration (0/5 attempts succeeded). Gripper redesign or
  alternative end effector needed for reliable manipulation.
- Cube size/position relative to jaw geometry must be tuned for grasping.

---

## Addendum — Extended contact-logged grasp experiment (Part C)

**Date:** 2026-12-07
**Script:** `tools/scripts/run_contact_logged_grasp_experiment.py`
**Scene hash (SHA256, first 16):** `0f59e2fd06fc101d` (scene.xml unchanged; upstream SO-ARM100 files untouched)

| Metric | Value |
|--------|-------|
| Trials | 40 (seeds 1–10 and 101–130) |
| Successes | 0 |
| Success rate | 0.0% |
| Failure classification | 40 × "no-lift" |
| Mean jaw-cube contacts / trial | ~306 |
| Mean slip distance | 1.9 mm |
| Mean vertical drift | -1.0 mm |
| Cube dropped during hold | 0 (never lifted) |

**Root cause (Part A, `tools/scripts/diagnose_grasp.py`):** The hinge gripper's
jaw tips sweep through the cube's vertical position as the gripper closes
(moving tip z: 0.280 m → 0.242 m), pushing the cube sideways (+Y, up to 6.6 mm)
rather than trapping it. Contact geometry permits collision
(contype/conaffinity match) and the solver is standard
(dt=0.002 s, iterations=100, friction=[1, 0.005, 0], pyramidal cone). Jaw-cube
contact is logged in every trial, but no lift force is transmitted — there is
no form closure.

**Correction evaluation (Part B):** Approach/position offset, cube resize,
contact-pad geometry variant, friction/solref/solimp tuning, and grasp
sequencing were all considered. Parameter tuning to force a passing result was
**declined** per the "do not arbitrarily change parameters to obtain a
successful test" constraint. The stock SO-101 hinge gripper is fundamentally
unsuited to this grasp task. A parallel-jaw or underactuated gripper variant is
recommended as a SEPARATE model (decision D16), not as a replacement for SO-101,
which remains the M0 reference model.

**M0 automation gate:** 20/20 tests pass (the grasp criterion requires the
experiment to be attempted and measured, not to succeed). The manipulation
grasp-and-lift gate itself did NOT pass (0/40) and is honestly reported here.
M0 is complete as an engineering validation; reliable manipulation requires a
gripper change evaluated under decision D16.
