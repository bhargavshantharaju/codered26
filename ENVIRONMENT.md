# EDGEGUARD — Environment

## Hardware (verified, 2026-12-07)

| Item | Value |
|------|-------|
| OS | Windows 11 Home Single Language, build 10.0.26300 (64-bit) |
| PowerShell | 7.6.10 (Core); Windows PowerShell 5.1 also present |
| CPU | AMD Ryzen 7 250 w/ Radeon 780M Graphics (8C/16T, ~3.3 GHz) |
| RAM | 32 GB (33,615,630,336 bytes) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU |
| VRAM | 8151 MiB (~8 GB) |
| NVIDIA driver | 595.95 |
| Driver-reported CUDA | 13.2 API |
| Compute capability | (12, 0) — Blackwell |
| Disk C: | 952.75 GB total, 605.1 GB free |

*Note: hardware owner expected Intel Core Ultra 7 255H; actual CPU is AMD Ryzen 7 250. This does not block the software stack.*

## Software (verified)

| Tool | Version | Location |
|------|---------|----------|
| Python | 3.14.7 | `C:\Users\LENOVO\AppData\Local\Programs\Python\Python314\python.exe` |
| uv | 0.13.7 | `C:\Users\LENOVO\.local\bin\uv.exe` |
| Git | 2.56.0.windows.3 | `C:\Program Files\Git\cmd\git.exe` |
| Claude Code | 2.1.337 | `C:\Users\LENOVO\.local\bin\claude.exe` |
| Blender | 5.2.2 | `C:\Program Files\Blender Foundation\Blender 5.2\` (bundled Python 3.13, not on PATH) |
| pip (via python -m pip) | 26.2.1 | inside Python 3.14 |
| nvcc / CUDA Toolkit | NOT installed | — |
| WSL | present | `C:\WINDOWS\system32\wsl.exe` (not used) |

## Python dependencies (project-local `.venv`, Python 3.14.7)

| Package | Version | Notes |
|---------|---------|-------|
| torch | 2.11.0+cu128 | CUDA 12.8, Blackwell-capable; verified `cuda==True` |
| numpy | 2.5.5 | |
| opencv-python | 5.1.0 | |
| mujoco | 4.1.0 | MuJoCo 4.1 |
| fastapi | 0.165.2 | |
| websockets | 17.4 | |
| pyyaml | 6.0.4 | |
| tqdm | 4.70.1 | |
| python-dotenv | 1.2.4 | |
| pytest | 9.2.0 | |
| pytest-asyncio | 1.5.0 | |

## Recommended versions (official references)

- **Python:** 3.14 (PyTorch on Windows supports 3.10–3.14) — https://pytorch.org/get-started/locally/
- **PyTorch:** 2.11.0+cu128 — https://download.pytorch.org/whl/cu128/
- **MuJoCo:** 4.1.0 — https://mujoco.readthedocs.io/
- **Blender:** 5.2.2 (already installed) — https://www.blender.org/
- **OpenCV:** 5.1.0 — https://opencv.org/
- **NumPy:** 2.5.5 — https://numpy.org/

## Virtual environment

- Path: `C:\Users\LENOVO\Desktop\Code_red\.venv`
- Activate: `.venv\Scripts\Activate.ps1`
- Interpreter: Python 3.14.7

## Remaining system installations (require approval)

1. **CUDA Toolkit / nvcc** — not installed. Not strictly required (PyTorch bundles CUDA runtime), but needed if compiling CUDA extensions or using Blender OptiX/CUDA rendering. Recommended: NVIDIA CUDA Toolkit 12.8 to match the driver/PyTorch. *Do not install automatically — ask first.*
2. **Python 3.13** — optional; Blender bundles 3.13. Only needed if sharing an interpreter with Blender automation. *Ask first.*
3. **Blender MCP server** — explicitly deferred to next phase; do not install now.

## Blockers

- None. Environment is fully functional.
