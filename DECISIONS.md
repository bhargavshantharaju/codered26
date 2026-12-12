# EDGEGUARD — Decisions

| # | Decision | Rationale | Status |
|---|----------|-----------|--------|
| D1 | Windows-first (no WSL) | User requirement; machine has all tooling natively | Approved |
| D2 | Python 3.14.7 for backend | Already installed; PyTorch supports 3.10–3.14 on Windows; torch 2.11.0+cu128 cp314 wheel verified working | Approved |
| D3 | Project-local venv via uv | uv 0.13.7 installed; avoids global installs; reproducible | Approved |
| D4 | PyTorch 2.11.0+cu128 | CUDA 12.8 matches Blackwell RTX 5060 + driver 595.95; verified `torch.cuda.is_available()==True`, compute capability (12,0) | Approved |
| D5 | No CUDA Toolkit / nvcc system-wide | Not required (PyTorch bundles CUDA runtime); avoids system-level modification | Approved |
| D6 | No Blender MCP this phase | User instruction: "Do not install Blender MCP in this phase" | Approved |
| D7 | No code from previous Linux implementation | User instruction: clean start | Approved |
| D8 | No fake ML modules / dummy world models / placeholder controllers | User instruction: real implementation only | Approved |
| D9 | MuJoCo 4.1.0 | Latest stable; Python wheel available | Approved |
| D10 | Blender 5.2.2 used as-is (not on PATH) | Already installed; bundled Python 3.13 kept separate from backend venv | Approved |
| D11 | SO-101 model vendored from TheRobotStudio/SO-ARM100 @ 141aea7 | Official upstream model; Apache-2.0; files unchanged in `robots/so101/upstream/` | Approved |
| D12 | SO-101 new calibration used as primary model | Joint zero at middle of range; matches upstream default | Approved |
| D13 | Gripper aperture mapped via calibrated geometric lookup (not linear angle interp) | Hinge-based gripper; jaw-tip separation is non-linear in angle; aperture→separation→angle preserves linear aperture semantics | Approved |
| D14 | Scene XML generated reproducibly via `make_scene.py` | Upstream XML read-only; EDGEGUARD scene elements injected by script | Approved |

## Open decisions

- Whether to install CUDA Toolkit 12.8 (needed only for CUDA extension compilation or Blender CUDA rendering) — pending approval.
- Whether to add Python 3.13 to match Blender's bundled interpreter — pending approval.
- Blender MCP integration approach — next phase.

## Decisions made during M0 grasp-failure investigation

| # | Decision | Rationale | Status |
|---|----------|-----------|--------|
| D15 | Keep stock SO-101 hinge gripper as the M0 model; do not tune friction/solref/solimp to force grasp success | Root cause is the hinge arc-motion (no form closure), not solver params. Parameter tuning to obtain success would violate the "do not arbitrarily change parameters" constraint and would mask the mechanism limitation. | Approved |
| D16 | Evaluate a parallel-jaw or underactuated gripper variant as a SEPARATE model variant (not in `upstream/`, not replacing SO-101) | Stock hinge gripper: 0/40 grasp successes, all "no-lift". A parallel-jaw/underactuated gripper is needed for reliable manipulation, but SO-101 remains the M0 reference model. Alternatives must be evaluated and documented before any replacement. | Implemented — `robots/so101/parallel_jaw_scene.xml` + `robots/so101/parallel_jaw_spec.py` (separate MJCF + RobotSpec, same RobotInterface). Achieves form-closure grasp + contact stability; lift at full forward extension (x=0.321 m) blocked by SO-101 arm torque limit (elbow saturated, zero lift headroom), honestly reported, not tuned to pass. See evaluation/reports/m1_validation_report.md. | Approved |

