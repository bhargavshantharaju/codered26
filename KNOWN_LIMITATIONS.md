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

## M1 results & limitations (Track A + Track B)

- **M1 Track A complete.** MuJoCoSim (RobotInterface) backed by MuJoCo 4.1; versioned State/Action/Observation contracts; deterministic reset + seeded randomization; damped-least-squares IK; joint velocity/acceleration caps; transform conventions. Tests: 48/48 pass (M0 20 + Track A 28). Headless execution verified.
- **Track B — parallel-jaw gripper variant (separate model, same RobotInterface).** Separate MJCF (`robots/so101/parallel_jaw_scene.xml`) + separate RobotSpec (`robots/so101/parallel_jaw_spec.py`); SO-101 arm unchanged; upstream untouched. Linear (prismatic) jaw motion along local Y; form-closure grasp + contact stability achieved (both jaws contact cube, ~3.5 N / ~2.0 N, stable hold). **Lift at full forward extension (x=0.321 m) blocked by SO-101 arm kinematic/joint limit:** elbow_flex saturates at range limit (-1.69 rad), gripper assembly sags to z≈0.267 m with zero lift headroom. Honestly reported, not tuned to pass. Verified at 50× arm actuator strength — kinematic limit, not actuator torque failure. See evaluation/reports/m1_validation_report.md.

**Reachability investigation (M1 Track B):** `tools/scripts/reachability_map.py` and `tools/scripts/grasp_lift_tradeoff.py` establish that IK converges at all sampled tabletop poses, but jaw-cube contact only at x>=0.280 m and lift is blocked everywhere grasp works. **No pose achieves both grasp AND lift** — grasp and lift are mutually exclusive for this arm+gripper combo. The manipulation gate remains blocked; honestly reported.

**Workcell placement feasibility (M1 Track B extension):** `tools/scripts/workcell_placement_sweep.py` swept the robot base over a bounded 21-position grid relative to the fixed table/cube (cube, actuator force, friction, solver settings held fixed). Result: **NO base placement achieves both stable two-sided grasp AND a full lift trajectory.** Where contact works (base_x 0.00–0.02 m), lift IK does not converge; where lift IK converges (base_x 0.06–0.10 m), the jaws ride above the cube (no contact); base_x <= -0.02 m is out of reach. Best candidate confirmed 0/20 seeded trials. Separate scene: `robots/so101/parallel_jaw_scene_workcell_best.xml`. Report + heatmap: `tools/scripts/placement_sweep_report.json`. Relocating the base does not break the grasp/lift tradeoff; the manipulation gate remains blocked.
- **Original 0/40 findings preserved.** SO-101 hinge gripper grasp-and-lift remains 0/40 (M0). Scene hash `0f59e2fd06fc101d`.

## Unresolved issues

- Whether to install CUDA Toolkit 12.8 (pending approval).
- Whether to install Python 3.13 to align with Blender (pending approval).
- Blender MCP integration approach (next phase).
