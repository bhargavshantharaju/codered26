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
```

## Coverage target

80%+ for backend Python code once implementation begins (per project standard).

## Status

M0 tests written and passing.
