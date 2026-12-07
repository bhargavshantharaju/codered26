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

- No world model, planner, safety governor, or Blender scene exists yet.
- No code copied from any previous Linux implementation.
- M0 (SO-101 MuJoCo physics validation) complete — see `evaluation/reports/m0_validation_report.md`.

## M0 results & limitations

- **SO-101 gripper is hinge-based.** The upstream model's gripper closes in an arc, so jaw-tip separation is **non-linear** in hinge angle. EDGEGUARD implements a calibrated aperture→separation→angle lookup (see `robots/so101/gripper_mapping.py`) rather than linear angle interpolation.
- **Grasp-and-lift: 0/5 successes (M0), 0/40 successes (extended seeded experiment).** The hinge-based SO-101 gripper cannot stably trap the test cube; the jaws push the object aside rather than grasping it. All 40 seeded trials (Part C, contact-logged) were classified "no-lift" — jaw-cube contact occurs (mean ~306 contacts/trial) but no lift force is transmitted. This is a measured result (recorded in the M0 report and the contact-logged experiment output), not an assumed result. A parallel-jaw or underactuated gripper would be needed for reliable manipulation.
- **Cube size/position relative to jaw geometry must be tuned** for grasping; the current 30 mm cube at the jaw midpoint is not reliably capturable. No model parameters were altered to force a passing result.
- **Scene.xml unchanged; upstream SO-ARM100 files untouched.** Model hash (SHA256, first 16): `0f59e2fd06fc101d`.

## Unresolved issues

- Whether to install CUDA Toolkit 12.8 (pending approval).
- Whether to install Python 3.13 to align with Blender (pending approval).
- Blender MCP integration approach (next phase).
