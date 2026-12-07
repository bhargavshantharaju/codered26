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

## Blocked

- None

## Next step

- Part D — M1 readiness assessment + doc updates (DECISIONS D15, KNOWN_LIMITATIONS, TEST_PLAN, M0 report addendum).
- Then: Blender MCP integration (Phase 2, deferred pending user review) and core simulation/backend (Phase 3).
