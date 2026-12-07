# EDGEGUARD

Software-first robotics manipulation system for CodeRed 2026.

## Environment (verified)

- **OS:** Windows 11 Home Single Language, build 10.0.26300 (64-bit)
- **PowerShell:** 7.6.10 (also Windows PowerShell 5.1)
- **CPU:** AMD Ryzen 7 250 w/ Radeon 780M Graphics (8C/16T) — *note: expected Intel Core Ultra 7 255H, actual hardware differs*
- **RAM:** 32 GB (33,615,630,336 bytes)
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB VRAM
- **Driver:** NVIDIA 595.95 (reports CUDA 13.2 API); Blackwell compute capability (12, 0)
- **Disk C:** 952.75 GB total, 605.1 GB free
- **Python:** 3.14.7 (`C:\Users\LENOVO\AppData\Local\Programs\Python\Python314\python.exe`)
- **uv:** 0.13.7 (`C:\Users\LENOVO\.local\bin\uv.exe`)
- **Git:** 2.56.0 (`C:\Program Files\Git\cmd\git.exe`)
- **Claude Code:** 2.1.337 (`C:\Users\LENOVO\.local\bin\claude.exe`)
- **Blender:** 5.2.2 (`C:\Program Files\Blender Foundation\Blender 5.2\`) — bundled Python 3.13, not on PATH
- **CUDA Toolkit / nvcc:** NOT installed (not required; PyTorch bundles its own CUDA runtime)
- **WSL:** available but not used (Windows-first environment)

## Project root

`C:\Users\LENOVO\Desktop\Code_red`

## Activate the environment & launch Claude Code

```powershell
# From the project root:
C:\Users\LENOVO\Desktop\Code_red\.venv\Scripts\Activate.ps1
claude
```

Or in one line:
```powershell
C:\Users\LENOVO\Desktop\Code_red\.venv\Scripts\Activate.ps1; claude
```

## Dependency installation (project-local, not global)

All Python dependencies are installed in the project-local virtual environment at
`.venv`. Never install packages globally.

Key pinned versions (from `uv pip freeze`):
- torch 2.11.0+cu128 (CUDA 12.8, Blackwell-capable)
- numpy 2.5.5, opencv-python 5.1.0, mujoco 4.1.0
- fastapi 0.165.2, websockets 17.4, pyyaml 6.0.4, tqdm 4.70.1
- pytest 9.2.0, pytest-asyncio 1.5.0

Install new deps:
```powershell
. .\.venv\Scripts\Activate.ps1
uv pip install <package>
```

## Directory structure

```
backend/          Python backend & system orchestration
simulation/       MuJoCo simulation (scenes/, models/)
blender/          Blender scenes/, assets/, automation/
robots/           Robot models
perception/       Perception
state_estimation/ State estimation
datasets/         Dataset generation (generation/, processed/)
world_model/      World-model training/ (training/, inference/)
planner/          MPC/CEM planner
safety/           Safety & recovery
frontend/         Frontend
evaluation/       Evaluation & benchmarking (benchmarking/, reports/)
tests/            Tests
tools/            Tools & scripts (scripts/)
docs/             Documentation
```

## Docs

`ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `ENVIRONMENT.md`, `DECISIONS.md`,
`PROGRESS.md`, `TEST_PLAN.md`, `KNOWN_LIMITATIONS.md`

## Constraints (this phase)

- No Blender MCP integration (deferred to next phase).
- No fake ML modules / dummy world models / placeholder controllers.
- No Blender scene created yet.
- No code copied from any previous Linux implementation.
- No destructive cleanup; no global env-var or PowerShell-profile changes.
