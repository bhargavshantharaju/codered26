# EDGEGUARD

Software-first robotics manipulation system for CodeRed 2026.

## Competition Rescue Mission

EDGEGUARD is in a competition rescue mission (branch `competition-rescue`). The
SO-101 arm was determined NO-GO for grasp+lift (0/243 feasibility across the
full design space — grasp and lift are mutually exclusive due to elbow
saturation at full extension and grip/slip at low reach). The Franka Panda
(MuJoCo Menagerie, Apache 2.0) was evaluated as an alternative and is FEASIBLE:
grasp+lift validated at 20/20 seeded trials (100% success rate).

## Objective

A clean, professional, Windows-first development environment for a robotics
manipulation stack combining Blender visualization, MuJoCo physics, a Python
backend, a trainable PyTorch action-conditioned world model, CEM/MPC predictive
planning, and an independent safety governor.

## Intended direction

- Blender — interactive 3D workcell visualization & development
- MuJoCo — robotics physics & manipulation simulation
- Python — independent backend & system orchestration
- PyTorch — genuinely trainable action-conditioned world model
- CEM/MPC — predictive action planning
- Independent safety governor — action validation & recovery
- NVIDIA RTX 5060 Laptop GPU (8 GB VRAM) — accelerated model training

## Repository layout

See `CLAUDE.md` for the full directory tree.

## Status

**Competition Rescue — Phase 6 complete (as of 2026-12-12).**

| Phase | Status | Summary |
|-------|--------|---------|
| Phase 0 — Repo audit | COMPLETE | Branch `competition-rescue` created, baseline tests saved |
| Phase 1 — U0.5 audit | COMPLETE | U0.5 diagnostic consistency audit complete; U1 go/no-go: YES |
| Phase 2 — SO-101 feasibility | COMPLETE | 0/243 feasible; NO-GO for SO-101 grasp+lift |
| Phase 4 — Franka Panda eval | COMPLETE | Franka Panda FEASIBLE (x=0.60 and x=0.65 at z=0.25 pass all criteria) |
| Phase 5 — Implementation | COMPLETE | Franka RobotSpec, DLS IK, grasp planner, MuJoCoSim extensions, feasibility lookup |
| Phase 6 — Manipulation validation | COMPLETE | 20/20 seeded trials pass (100%), avg lift 234.6 mm |
| Phase 14 — Requirements | PENDING | No competition spec in repo; status UNKNOWN |
| Phase 17 — Final report | PENDING | README, quickstart, demo, final technical report |

## Key deliverables

- `robots/franka_panda/robot_spec.py` — Franka Panda RobotSpec (7 arm + 2 finger joints, actuator mapping jointN→actuatorN, KP/forcerange from panda.xml)
- `simulation/ik.py` — Orientation-constrained damped least-squares IK (mj_jacBody)
- `simulation/grasp_planner.py` — GraspPlanner: approach IK, gradual finger close, qfrc-only lift, hold under gravity
- `simulation/mujoco_sim.py` — Extended for Franka actuator naming, tendon actuator, qfrc control
- `simulation/feasibility_lookup.py` — Feasibility lookup table builder (4/16 candidates feasible)
- `tools/scripts/franka_manipulation_validation.py` — 20+ seeded grasp+lift validation trials
- `tests/m1/test_franka_integration.py` — 14 Franka integration tests
- `tests/m1/test_manipulation_validation.py` — 7 manipulation validation tests

## Test results

```
python -m pytest tests/m0/ tests/m1/
86 passed, 2 failed (pre-existing SO-101 grasp+lift honest failures)
```

The 2 failures are intentional — they document that the SO-101 arm cannot lift
the cube (grasp and lift are mutually exclusive), not a regression.

## Environment (verified)

Windows 11 Home, Python 3.14.7, uv 0.13.7, MuJoCo 4.1.0, PyTorch 2.11.0+cu128,
RTX 5060 Laptop GPU (8 GB VRAM), Blender 5.2.2.

See `CLAUDE.md` for full environment details and activation instructions.

## Constraints

- No Blender MCP integration (deferred to next phase).
- No fake ML modules / dummy world models / placeholder controllers.
- No Blender scene created yet.
- No code copied from any previous Linux implementation.
- No destructive cleanup; no global env-var or PowerShell-profile changes.
- Upstream SO-101 assets are read-only and unmodified.
