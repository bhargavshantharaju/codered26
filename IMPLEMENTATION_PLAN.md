# EDGEGUARD — Implementation Plan

## Phase 1 — Environment initialization (COMPLETE)

- [x] Hardware & OS audit (CPU, RAM, GPU, disk, driver, CUDA)
- [x] Software inventory (Python 3.14.7, uv 0.13.7, git 2.56.0, Claude Code 2.1.337, Blender 5.2.2)
- [x] Project directory structure created under `C:\Users\LENOVO\Desktop\Code_red`
- [x] Project-local virtual environment `.venv` (Python 3.14.7 via uv)
- [x] Dependencies installed: torch 2.11.0+cu128, numpy, opencv-python, mujoco 4.1.0, fastapi, websockets, pyyaml, tqdm, pytest
- [x] PyTorch CUDA verified on RTX 5060 (compute capability 12.0 / Blackwell)
- [x] Git initialized (branch `main`), `.gitignore` created
- [x] Documentation: CLAUDE.md, README.md, ARCHITECTURE.md, IMPLEMENTATION_PLAN.md, ENVIRONMENT.md, DECISIONS.md, PROGRESS.md, TEST_PLAN.md, KNOWN_LIMITATIONS.md

## Phase 2 — Blender MCP integration (PENDING — requires user review)

- Official Blender MCP server installation & integration
- *Blocker: do not install in this phase per instructions.*

## Phase 3 — Core simulation & backend (PENDING)

- MuJoCo scene + robot model loading
- Python backend skeleton with orchestration loop
- Perception (OpenCV) + state estimation stubs backed by real interfaces

## Phase 4 — World model & planner (PENDING)

- PyTorch action-conditioned world model (training + inference), 8 GB VRAM-conscious sizing
- CEM/MPC predictive planner

## Phase 5 — Safety governor & evaluation (PENDING)

- Independent safety governor: action validation & recovery
- Benchmarking & test harness

## Constraint reminders

- No fake ML modules, dummy world models, or placeholder controllers.
- No code copied from any previous Linux implementation.
- No system-level modifications without approval.
