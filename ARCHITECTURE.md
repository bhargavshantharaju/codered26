# EDGEGUARD — Architecture

## System overview

EDGEGUARD is a software-first robotics manipulation system. The architecture is
layered so each subsystem can be developed, tested, and run independently before
integration.

## Modules (directory → responsibility)

| Module | Responsibility |
|--------|----------------|
| `backend/` | Python backend & system orchestration; process lifecycle, config, logging |
| `simulation/` | MuJoCo physics simulation (scenes, robot models) |
| `blender/` | Blender scenes, 3D assets, Python automation for workcell viz |
| `robots/` | Robot URDF/MJCF models, kinematics descriptions |
| `perception/` | Camera / sensor processing (OpenCV-based) |
| `state_estimation/ | Robot + object state estimation |
| `datasets/` | Dataset generation & curated processed data |
| `world_model/` | PyTorch action-conditioned world model (train + inference) |
| `planner/` | CEM/MPC predictive action planner |
| `safety/` | Independent safety governor: action validation & recovery |
| `frontend/` | Frontend / UI for telemetry & control |
| `evaluation/` | Benchmarking & evaluation harnesses |
| `tests/` | Unit + integration tests |
| `tools/` | Helper scripts & one-off tools |
| `docs/` | Documentation |

## Data flow (planned, not yet implemented)

1. `backend/` receives commands and owns the control loop.
2. `perception/` + `state_estimation/` produce the current state observation.
3. `world_model/` predicts next state given state + candidate action.
4. `planner/` (CEM/MPC) searches action sequences using the world model.
5. `safety/` validates the chosen action; triggers recovery if unsafe.
6. `simulation/` (MuJoCo) and/or `blender/` visualize and/or execute.

## Integration notes

- Python backend orchestrates all modules; no ROS assumption (Windows-first).
- World model and planner run on the RTX 5060 via PyTorch CUDA (cu128).
- Blender 5.2.2 is installed but Blender Python (bundled 3.13) is separate from
  the backend venv (Python 3.14). Cross-tool data exchange via files/sockets,
  not shared interpreter.
- Blender MCP integration is explicitly deferred (not installed in this phase).

## What is NOT yet built

No simulation scenes, robot models, world model, planner, safety governor, or
Blender scene exists yet. This document describes the intended structure only.
