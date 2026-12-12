# EDGEGUARD — Test Plan

## Scope

Tests live in `tests/`.

## Test categories

1. **Unit tests** (`tests/`) — pure-Python logic (config, math helpers, data
   validation). Run with `pytest`.
2. **Environment tests** — verify torch imports, CUDA availability, mujoco,
   opencv, fastapi imports in the venv.
3. **Integration tests** — backend orchestration loop, world model train/infer,
   planner output, safety governor validation/recovery.
4. **Simulation tests** (`tests/m0/`) — MuJoCo scene loads, robot model steps
   without error, gripper mapping calibrated, grasp-and-lift attempted.
5. **Benchmark tests** (`evaluation/benchmarking/`) — world-model training time
   on RTX 5060, planner latency, inference FPS.

## M0 test coverage (tests/m0/test_so101_m0.py — 20 tests, all passing)

| Criterion | Test(s) | Result |
|-----------|---------|--------|
| SO-101 model loads | `test_scene_loads`, `test_model_loaded` | PASS |
| Joints & actuators identified | `test_all_joints_identified`, `test_all_actuators_identified`, `test_joint_limits_match_spec`, `test_actuator_ctrl_ranges_match_spec`, `test_end_effector_site_exists` | PASS |
| Basic joint control | `test_set_joint_positions_within_limits`, `test_set_joint_positions_out_of_range_raises`, `test_move_gripper_aperture` | PASS |
| Gripper mapping calibrated/tested | `test_gripper_mapping_calibrates`, `test_gripper_mapping_monotonic`, `test_gripper_mapping_roundtrip`, `test_gripper_mapping_invalid_inputs`, `test_gripper_separation_increases_with_aperture` | PASS |
| Physics simulation | `test_physics_stepping`, `test_deterministic_reset` | PASS |
| Grasp-and-lift attempted/measured | `test_grasp_attempt_runs` | PASS (experiment runs; 0/5 grasp successes measured) |
| Windows rendering | `test_offscreen_rendering`, `test_rendering_independent_of_stepping` | PASS |

## M1 test coverage

### Track A — Core Simulation (tests/m1/test_contracts.py, tests/m1/test_mujoco_sim.py — 28 tests, all passing)

| Criterion | Test file | Result |
|-----------|-----------|--------|
| State/Action/Observation contracts | `tests/m1/test_contracts.py` (8 tests) | PASS 8/8 |
| MuJoCoSim load / reset / step | `tests/m1/test_mujoco_sim.py` (20 tests) | PASS 20/20 |
| Deterministic reset + seeded reproducibility | `tests/m1/test_mujoco_sim.py` | PASS |
| IK moves joint / gripper aperture | `tests/m1/test_mujoco_sim.py` | PASS |
| EE / cube state reporting | `tests/m1/test_mujoco_sim.py` | PASS |
| Action validation (invalid/unknown joint, invalid aperture) | `tests/m1/test_mujoco_sim.py` | PASS |
| Velocity caps / headless / transform conventions | `tests/m1/test_mujoco_sim.py` | PASS |
| Scene hash unchanged (upstream untouched) | `tests/m1/test_mujoco_sim.py` | PASS (`0f59e2fd06fc101d`) |

### Track B — Separate parallel-jaw gripper variant (tests/m1/test_parallel_jaw.py — 9 tests, 7 pass / 2 honestly fail)

| Criterion | Test | Result |
|-----------|------|--------|
| Same RobotInterface drives both variants | `test_same_robot_interface_drives_parallel_jaw` | PASS |
| Jaw opening is linear (prismatic, no arc) | `test_jaw_opening_linear` | PASS |
| Jaw separation matches aperture (0→40 mm) | `test_jaw_separation_matches_aperture` | PASS |
| Jaw-cube contact detected (form closure) | `test_jaw_cube_contact_detected` | PASS |
| Grasp only at reachable nominal x=0.280 m | `test_grasp_only_at_reachable_nominal` | PASS |
| Grasp only at limited elbow margin x=0.310 m | `test_grasp_only_at_limited_joint_margin` | PASS |
| Unreachable boundary pose x=0.400 m (IK fail) | `test_unreachable_boundary_pose` | PASS |
| Grasp+lift+release cycle (boundary x=0.321 m) | `test_grasp_lift_release_parallel_jaw` | FAILS honestly on lift |
| Grasp+lift at validated nominal x=0.280 m | `test_grasp_lift_at_validated_nominal` | FAILS honestly on lift |

**Track B lift failure (root cause re-audited):** At the cube's default position (x=0.321 m, full forward extension) the SO-101 arm's elbow_flex saturates at its range limit, giving zero lift headroom; the gripper assembly sags to z≈0.267 m under gravity and the cube is not lifted. This is a **kinematic joint-limit verified at 50× arm actuator strength**, NOT an actuator torque failure, and not tuned to pass. See evaluation/reports/m1_validation_report.md.

**Reachability investigation (new):** `tools/scripts/reachability_map.py` scans the tabletop workspace (IK convergence + elbow-limit margins + lift headroom) and `tools/scripts/grasp_lift_tradeoff.py` sweeps (cube x, grasp-body height). Findings:
  * IK converges at all sampled poses; the arm can REACH the whole grid.
  * Jaw-cube contact only at x>=0.280 m (gripper tilted down); at x=0.240–0.260 m jaws ride above the cube (no contact).
  * Lift is blocked everywhere grasp works: x=0.280–0.290 m body sags (vdrift=0); x=0.300–0.321 m lift-IK does not converge (elbow saturated).
  * **No pose achieves both grasp AND lift** — grasp and lift are mutually exclusive for this arm+gripper combo.

The x=0.321 m boundary test is preserved unchanged as an explicit reachability stress test (expected to fail on lift). New tests are added as separate cases (reachable nominal grasp, reachable grasp with limited joint margin, unreachable boundary pose, grasp+lift at validated nominal pose), all honestly reported.

## Contact-logged grasp experiment (Part C — M0 grasp-failure investigation)

A repeatable, seeded grasp-and-lift experiment with full contact logging lives at
`tools/scripts/run_contact_logged_grasp_experiment.py`. It is NOT part of the
automated M0 test suite (the M0 gate only requires the experiment to run and be
measured, which `test_grasp_attempt_runs` verifies).

- **Usage:** `python tools/scripts/run_contact_logged_grasp_experiment.py [num_trials] [base_seed]`
- **What it logs per trial:** cube start/end position, pre-grasp & lift IK error, slip distance, vertical drift, contact count, jaw-cube contacts, failure classification (no-contact / push-aside / no-lift / slip-during-hold / dropped / success), per-contact geom/body/normal/force/position.
- **Measured result (40 trials, seeds 1-10 & 101-130):** 0/40 successes; all classified "no-lift". Mean jaw-cube contacts ~306/trial; mean slip 1.9 mm; mean vertical drift -1.0 mm. Scene hash `0f59e2fd06fc101d` (scene.xml unchanged).
- **Conclusion:** The stock SO-101 hinge gripper cannot stably grasp the 30 mm test cube. No model parameters were altered to force success.

## Test execution

```powershell
. .\.venv\Scripts\Activate.ps1
pytest tests/m0/
pytest tests/m1/
```

## Coverage target

80%+ for backend Python code once implementation begins (per project standard).

## Status

M0 tests written and passing (20/20). M1 Track A complete (28/28 pass). M1 Track B implemented (7/9 pass; 2 grasp+lift tests honestly fail on the SO-101 arm kinematic/joint limit at full extension — not tuned to pass).

## Workcell placement feasibility (M1 Track B extension)

`tools/scripts/workcell_placement_sweep.py` — sweeps the robot base over a bounded grid relative to the fixed table/cube workcell to test whether any base placement supports BOTH stable two-sided parallel-jaw grasp AND a complete lift trajectory. Cube, actuator force, friction, and solver settings are held fixed; actuator force is not increased; upstream SO-101 assets are unmodified.

- **Coarse sweep:** 21 base positions (base_x in [-0.10, 0.10], base_y in [-0.04, 0.04]). For each: approach IK, lift IK, opposite-face jaw contact, jaw-table collision, lift height, 2-second hold drift, elbow margin.
- **Result:** NO base placement achieves both grasp and lift. base_x <= 0.02 m: contact works, lift IK does not converge. base_x >= 0.06 m: lift IK converges, no contact. base_x <= -0.02 m: out of reach.
- **Confirmation:** 20 seeded trials at best candidate (base [0.02, 0.04, 0] m): 0/20 successful (all fail on lift).
- **Recommendation:** NO-GO. Grasp and lift remain mutually exclusive across all swept base placements. Recommend evaluating a separate mechanical or robot-platform alternative with evidence, outside M1 scope. M0/M1 gates NOT marked passed.
- **Artifacts:** `tools/scripts/placement_sweep_report.json` (machine-readable + text heatmap), `robots/so101/parallel_jaw_scene_workcell_best.xml` (best-candidate scene).

