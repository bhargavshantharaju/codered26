# EDGEGUARD — Known Limitations

## Hardware

- Actual CPU is **AMD Ryzen 7 250**, not the expected Intel Core Ultra 7 255H. The software stack is unaffected, but any CPU-affinity or Intel-specific assumptions should be revisited.
- GPU VRAM is **8 GB** (RTX 5060 Laptop). World model and batch sizes must be sized to fit; prefer mixed precision and small batch sizes.

## Software

- **CUDA Toolkit / nvcc is not installed.** PyTorch bundles its own CUDA runtime (cu128), so training works, but compiling custom CUDA extensions or Blender CUDA rendering requires the Toolkit.
- **Blender 5.2.2 bundles Python 3.13**, which is separate from the backend venv (Python 3.14). Blender automation scripts run under Blender's interpreter; cross-tool exchange via files/sockets.
- **Blender MCP is not installed** (deferred to next phase per instructions).
- **WSL is available but not used** (Windows-first environment).

## Implementation status

- No MuJoCo scene, robot model, world model, planner, safety governor, or Blender scene exists yet.
- No code copied from any previous Linux implementation.

## Unresolved issues

- Whether to install CUDA Toolkit 12.8 (pending approval).
- Whether to install Python 3.13 to align with Blender (pending approval).
- Blender MCP integration approach (next phase).
