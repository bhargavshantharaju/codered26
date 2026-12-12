## Completed (initialization phase)

- Hardware & OS audit completed and verified
- Software inventory completed
- Project directory structure created under `C:\Users\LENOVO\Desktop\Code_red`
- Virtual environment `.venv` created (Python 3.14.7 via uv)
- Dependencies installed: torch 2.11.0+cu128, numpy, opencv-python, mujoco 4.1.0, fastapi, websockets, pyyaml, tqdm, pytest, pytest-asyncio
- PyTorch CUDA verified on RTX 5060 (compute capability 12.0 / Blackwell)
- Git initialized (branch `main`); `.gitignore` created
- Documentation written: CLAUDE.md, README.md, ARCHITECTURE.md, IMPLEMENTATION_PLAN.md, ENVIRONMENT.md, DECISIONS.md, TEST_PLAN.md, KNOWN_LIMITATIONS.md

## Completed (M0 — SO-101 MuJoCo physics validation)

- SO-101 model vendored from TheRobotStudio/SO-ARM100 @ 141aea7 (Apache-2.0) into `robots/so101/upstream/`, unchanged
- M0 scene built: SO-101 robot + ground plane + table + test cube + camera + lighting (`robots/so101/scene.xml`, generated reproducibly via `make_scene.py`)
- RobotSpec documenting all 6 joints / 6 actuators / 2 sites (`robots/so101/robot_spec.py`)
- Calibrated gripper aperture↔hinge-angle mapping (`robots/so101/gripper_mapping.py`)
- Robot control interface with IK (`robots/so101/robot_control.py`)
- Grasp-and-lift experiment (`robots/so101/grasp_test.py`) — measured 0/5 successes (hinge gripper cannot stably trap cube)
- 20 automated tests in `tests/m0/test_so101_m0.py` — all pass (M0 automation gate met)
- M0 validation report: `evaluation/reports/m0_validation_report.md`
- Utility scripts: `tools/scripts/validate_so101.py`, `view_scene.py`, `run_physics_tests.py`, `run_grasp_experiment.py`, `generate_m0_report.py`

## Completed (M0 grasp-failure investigation — Parts A, B, C)

- Part A — diagnostics (`tools/scripts/diagnose_grasp.py`): root cause identified. Hinge gripper jaw tips sweep in an arc through the cube's position (moving tip z: 0.280 → 0.242 m) pushing the cube +Y (up to 6.6 mm) rather than trapping it. Contact geometry permits collision (contype/conaffinity match); solver params standard (dt=0.002, iters=100, friction [1, 0.005, 0], pyramidal cone). Many jaw-cube contacts logged but zero lift.
- Part B — correction evaluation (documented): approach/orientation offset, cube resize, contact-pad geometry variant, friction/solref/solimp tuning, grasp sequencing all considered. Parameter tuning to force success explicitly declined per user constraint. Stock hinge gripper fundamentally unsuited; parallel-jaw / underactuated variant recommended as a SEPARATE model (not replacing SO-101).
- Part C — contact-logged seeded experiment (`tools/scripts/run_contact_logged_grasp_experiment.py`): 40 trials (seeds 1-10, 101-130), 0/40 successes, all classified "no-lift". Scene hash 0f59e2fd06fc101d (scene.xml unchanged, upstream untouched). Mean jaw-cube contacts 306/trial, mean slip 1.9 mm, mean vertical drift -1.0 mm.

## In progress

- None

## Completed (M1 — Core Simulation + Track B parallel-jaw variant)

- Track A — versioned State/Action/Observation contracts (`simulation/contracts.py`), RobotInterface abstraction (`simulation/robot_interface.py`), MuJoCoSim implementation (`simulation/mujoco_sim.py`), deterministic reset + seeded randomization, damped-least-squares IK, joint velocity/acceleration limits, transform conventions (`simulation/transforms.py`), headless execution, automated tests — 48/48 pass (M0 20 + Track A 28).
- Track B — separate parallel-jaw gripper variant: separate MJCF (`robots/so101/parallel_jaw_scene.xml`) + separate RobotSpec (`robots/so101/parallel_jaw_spec.py`), same MuJoCoSim RobotInterface, do not modify upstream SO-101 assets. Achieves form-closure grasp + contact stability (jaw-cube contact detected, stable hold); lift at full forward extension (x=0.321 m) blocked by SO-101 arm kinematic/joint limit (elbow_flex saturates at -1.69 rad, zero lift headroom — verified at 50x actuator strength, NOT an actuator torque failure), honestly reported, not tuned to pass.
- M1 validation report written: `evaluation/reports/m1_validation_report.md`.
- M0 findings preserved unchanged (0/40 hinge grasp, scene hash `0f59e2fd06fc101d`, upstream untouched).
- **Workcell placement feasibility (M1 Track B extension):** `tools/scripts/workcell_placement_sweep.py` swept the robot base over a bounded 21-position grid relative to the fixed table/cube, keeping cube, actuator force, friction, and solver settings fixed. Result: NO base placement achieves both stable two-sided grasp AND a full lift trajectory. Where contact works (base_x 0.00–0.02 m), lift IK does not converge; where lift IK converges (base_x 0.06–0.10 m), the jaws ride above the cube (no contact); base_x <= -0.02 m is out of reach. Best candidate (base [0.02, 0.04, 0]) confirmed 0/20 seeded trials. Separate scene saved: `robots/so101/parallel_jaw_scene_workcell_best.xml`. Report + heatmap: `tools/scripts/placement_sweep_report.json`. **NO-GO — grasp and lift remain mutually exclusive; recommend a separate mechanical/robot-platform alternative outside M1 scope.** M0/M1 gates NOT marked passed.

## Blocked

- Manipulation grasp-and-lift gate (lift at full forward extension): blocked by SO-101 arm **kinematic/joint-limit** at full extension (elbow_flex saturates at -1.69 rad, zero lift headroom — a kinematic limit verified at 50x actuator strength, NOT an actuator torque failure), not gripper design. Honestly reported; see Track B recommendation in m1_validation_report.md. Do not weaken the 20/20 requirement silently.
- **Reachability investigation complete (M1 Track B):** workspace scan shows IK converges at all sampled tabletop poses, but jaw-cube contact only at x>=0.280 m (gripper tilted down) and lift is blocked everywhere grasp works. NO pose achieves both grasp AND lift — grasp and lift are mutually exclusive for this arm+gripper combo. See tools/scripts/reachability_map.py and tools/scripts/grasp_lift_tradeoff.py (+ JSON reports). The x=0.321 m boundary stress test is preserved unchanged (honestly fails on lift).

## Next step

- Do NOT start world-model training until manipulation task + dataset schema defined.
- Blender MCP integration (Phase 2, deferred pending user review).
