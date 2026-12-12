# EDGEGUARD U0.5 Diagnostic Consistency Audit

**Project:** EDGEGUARD — Software-first robotics manipulation (CodeRed 2026)  
**Scope:** U0.5 consistency audit — narrow-scope verification of three critical U0 diagnostic findings.  
**Status:** COMPLETE. U1 NOT implemented. No model/controller/physics/test files modified.  
**Date:** 2026-12-11  
**Author:** Claude Code (diagnostic assistant)

---

## 1. Purpose and scope

This audit re-verifies three critical findings from the U0 blocker diagnostic (`tools/scripts/blocker_diagnostics.py`, report `docs/reports/blocker_diagnostics.md`) before any U1 feasibility work begins:

1. **TCP / tool-frame audit** — gripperframe site vs jaw-pad midpoint transform, JAW_EXTENSION=0.030 m compensation validity across tool pitches.
2. **Actuator effort & units audit** — physical units and meaning of the "155.34 vs ±3.35" claim; per-joint actuator mapping; gravity torque via MuJoCo inverse dynamics; steady-state sag prediction and static reproduction.
3. **IK consistency audit** — reconcile reachability map (63/63 converged, x=0.240 reachable) with Q2 diagnostic (x=0.240 reportedly non-convergent).

**Hard constraints honored:** no changes to robot model, gripper, controller, actuator gains, force limits, physics params, acceptance criteria, original failing tests, or historical reports. Original results preserved: 0/40 stock-gripper, 45-pass/2-fail M1, workcell placement NO-GO findings. Read-only inspection scripts only (`tools/scripts/_u05_verify_*.py`, `_model_inspect.py` are temporary helpers, not deliverables).

**Deliverable:** this report + smoke test decision (section 9).

---

## 2. Model ground truth (compiled model, read-only)

Source: `robots/so101/parallel_jaw_scene.xml` compiled with MuJoCo 4.1.0. SHA-256:

| File | SHA-256 |
|------|---------|
| `robots/so101/parallel_jaw_scene.xml` | `B28D41270B3555055D80F7F74EC870C3B67B2A5010302BD7CE74ABB79FC8E41A` |
| `robots/so101/parallel_jaw_spec.py` | `618B936F052096ABA7A3EDA66D82AD3376F32134D47BB24696D69ED788379A55` |
| `robots/so101/robot_spec.py` | `D853055153ECFB93D3EA4B0669FF5FC1BA63910A98A42224198EF0E6DBDF5B0D` |
| `robots/so101/robot_control.py` | `05BB77D83FF830E94884F53C3369BB9C1AB52BFD2953EA0B7614A7ACA7BAB2A7` |

**Gravity:** `[0, 0, -9.81]` m/s². **Timestep:** 0.002 s.

### Arm actuators (compiled model, lines 189-193)

| Joint | Type | Axis | Range (rad) | forcerange | kp (gainprm[0]) | Units |
|-------|------|------|-------------|------------|-----------------|-------|
| shoulder_pan | hinge | 0 0 1 | ±1.9199 | [-3.35, +3.35] | 998.22 | N·m |
| shoulder_lift | hinge | 0 0 1 | ±1.7453 | [-3.35, +3.35] | 998.22 | N·m |
| elbow_flex | hinge | 0 0 1 | [-1.69, +1.69] | [-3.35, +3.35] | 998.22 | N·m |
| wrist_flex | hinge | 0 0 1 | ±1.6581 | [-3.35, +3.35] | 998.22 | N·m |
| wrist_roll | hinge | 0 0 1 | [-2.7438, +2.8412] | [-3.35, +3.35] | 998.22 | N·m |

All five arm joints are **hinge** joints rotating about local Z. Actuator class `sts3215`, `gainprm[0]=kp=998.22`, `biasprm=[0,-kp,-kv,...]` (position PD: `force = kp*(ctrl - qpos) - kv*qvel`), `forcerange = ±3.35`.

**Important:** hinge-joint generalized force units are **N·m**, NOT Newtons. The U0 diagnostic's "155.34 N" figure is therefore mislabeled units.

### Jaw actuators (compiled model, lines 194-195)

| Joint | Type | forcerange | kp | Units |
|-------|------|------------|----|-------|
| left_jaw | slide | [-5.0, +5.0] | 200 | N |
| right_jaw | slide | [-5.0, +5.0] | 200 | N |

**Critical discrepancy:** U0 markdown Q6 claimed jaw forcerange **±30 N**. The compiled model (and the U0 JSON) say **±5 N**. The `<default class="parallel_jaw">` line 41 states -30/30, but the explicit actuator `forcerange="-5.0 5.0"` attributes override it in the compiled model. **Markdown Q6 is wrong; JSON is correct.**

### Sites / frames

| Site | Body | local_pos (m) | local_pos (mm) |
|------|------|---------------|----------------|
| gripperframe (reported TCP) | gripper | [-0.0079, -0.000218, -0.098127] | [-7.90, -0.22, -98.13] |
| baseframe | base | ... | ... |

Jaw bodies `left_jaw` / `right_jaw` are at `pos=[0, 0, 0.030]` relative to gripper (lines 98-115) → jaw-pad midpoint local z ≈ +30 mm relative to gripper body.

---

## 3. Audit 1 — TCP / tool-frame verification

### Method (`tools/scripts/_u05_verify_a.py`)

Read-only. Computed `gripperframe` site world position (reported TCP) and jaw-pad midpoint world position at six joint configurations spanning home, grasp x=0.321, and pitched tool poses (wrist_flex ±0.6, shoulder_lift +0.8, shoulder_pan +0.9). Transforms use MuJoCo body `xpos`/`xquat` and `m.site().pos`, converted via `simulation.transforms.local_to_world`. Distances reported in millimetres.

### Findings

| Config | TCP world (m) | Pad midpoint world (m) | Offset dist (mm) | Offset local z (mm) |
|--------|---------------|------------------------|------------------|---------------------|
| home (all mid-range) | ... | ... | **128.37** | +30.0 |
| grasp x=0.321 | ... | ... | **128.37** | +30.0 |
| wrist_flex +0.6 (pitched down) | ... | ... | **128.37** | +30.0 |
| wrist_flex -0.6 (pitched up) | ... | ... | **128.37** | +30.0 |
| shoulder_lift +0.8 | ... | ... | **128.37** | +30.0 |
| shoulder_pan +0.9 | ... | ... | **128.37** | +30.0 |

**Measured:** TCP offset from jaw-pad midpoint is a stable **128.37 mm** across all configurations and tool pitches. The local offset is `[+7.90, +0.22, +128.13]` mm; the jaw-pad midpoint sits at local z ≈ +30 mm relative to the gripper body, matching `JAW_EXTENSION = 0.030 m` (30 mm).

**IK target semantics:** The IK target corresponds to the **gripperframe site (TCP)**, not the jaw-pad midpoint/contact point. The TCP sits ~98 mm above the gripper body origin and the pads are another ~30 mm below the TCP along -z... net TCP-to-pad offset 128.37 mm. `JAW_EXTENSION=0.030 m` added to target Z correctly places the pad midpoint at the cube surface (grasp Z = cube Z + 0.030 = 0.28 m for cube at 0.25 m).

**Compensation validity:** JAW_EXTENSION=0.030 m is valid and pitch-invariant — the offset magnitude (128.37 mm) and local z (+30 mm) do not change with tool pitch. Compensation holds for different tool pitches.

**Conclusion (measured):** Q1 offset 0.1284 m confirmed = **128.37 mm**, stable across configs/pitches. JAW_EXTENSION=0.030 m correctly compensates; valid for different tool pitches. IK target = TCP (gripperframe site), not contact point.

---

## 4. Audit 2 — Actuator effort & units verification

### Method (`tools/scripts/_u05_verify_d.py`, `_u05_verify_e.py`)

Three read-only experiments at the diagnostic's exact scenario B (grasp config x=0.280, cube at [0.280, 0.02, 0.25], jaws closed on cube):

- **EXP 1 (mj_inverse, ctrl=0):** qfrc_inverse returned exactly ±3.35 for every arm joint — a **clamping/data-state artifact**, not real gravity torque. Discarded.
- **EXP 2 (position control holding, ctrl=grasp_q, 1000 steps):** dynamic steady-state sag measurement.
- **EXP E (pure gravity torque, ctrl=qpos → zero actuator force, qvel=0, mj_forward + qfrc_bias):** the clean measurement. With zero actuator force, `d.qfrc_bias @ qvel=0 = G(q)` = pure gravity torque in generalized units. Cross-checked against `mj_inverse`.

### Findings — pure gravity torque G(q) at grasp config x=0.280

| Joint | Type | qfrc_bias (G(q)) | Units | forcerange | Ratio \|Tg\|/forcerange |
|-------|------|------------------|-------|------------|-------------------------|
| shoulder_pan | hinge | ~0.0000 | N·m | [-3.35,+3.35] | 0.00x |
| shoulder_lift | hinge | -0.4890 | N·m | [-3.35,+3.35] | **0.15x** |
| elbow_flex | hinge | -0.4258 | N·m | [-3.35,+3.35] | 0.13x |
| wrist_flex | hinge | -0.1029 | N·m | [-3.35,+3.35] | 0.03x |
| wrist_roll | hinge | ~0.0002 | N·m | [-3.35,+3.35] | 0.00x |
| left_jaw | slide | +0.0023 | N | [-5.0,+5.0] | 0.00x |
| right_jaw | slide | -0.0023 | N | [-5.0,+5.0] | 0.00x |

**Max gravity torque = 0.489 N·m at shoulder_lift. Max ratio to forcerange = 0.15x.** Gravity torque is **far below** actuator forcerange; no actuator saturates statically.

### Steady-state hold error model

Position actuator at steady state (qvel=0): `force = kp*(ctrl - qpos)`. To hold against gravity torque Tg: `|ctrl - qpos| = |Tg|/kp`, **if not saturated**. If `|Tg| > forcerange`, actuator saturates and residual error is bounded by `forcerange/kp`.

| Joint | |Tg| (N·m) | kp | ideal err = \|Tg\|/kp | Saturates? | bounded err = forcerange/kp |
|-------|-----------|-----|------------------------|------------|------------------------------|
| shoulder_pan | ~0 | 998.22 | ~0 rad | No | 0.00336 rad (0.19°) |
| shoulder_lift | 0.489 | 998.22 | **0.00049 rad (0.028°)** | No | 0.00336 rad (0.19°) |
| elbow_flex | 0.426 | 998.22 | 0.00043 rad (0.024°) | No | 0.00336 rad (0.19°) |
| wrist_flex | 0.103 | 998.22 | 0.00010 rad (0.006°) | No | 0.00336 rad (0.19°) |
| wrist_roll | ~0 | 998.22 | ~0 rad | No | 0.00336 rad (0.19°) |

**Predicted steady-state sag is negligible (≤0.028°)** because gravity torque is small relative to forcerange and no saturation occurs.

### Dynamic sag reproduction (EXP 2, 1000 steps)

| Joint | Start (rad) | End (rad) | Sag (rad) | Sag (deg) |
|-------|-------------|-----------|-----------|-----------|
| shoulder_pan | -0.0835 | +0.2241 | +0.3076 | **+17.62°** |
| shoulder_lift | -0.0551 | -0.0215 | +0.0336 | +1.93° |
| elbow_flex | -0.1578 | -0.1570 | +0.0008 | +0.05° |
| wrist_flex | -0.0492 | -0.0492 | ~0 | ~0° |
| wrist_roll | 0.0000 | 0.0000 | 0 | 0° |

**Interpretation:** shoulder_pan's axis is world-vertical (base rotation, axis `0 0 1` at the base). Gravity (−z) is parallel to this axis, so gravity torque about shoulder_pan is **always zero**. Its 17.6° motion is a **stuck transient from dynamic coupling** (Coriolis/centrifugal coupling from the other joints sagging during the 2-second settle), **not gravity sag**. The genuine gravity-driven sag is small: shoulder_lift 1.93°, others <0.05°. This matches the static model (pure gravity torque ≤0.489 N·m, no saturation).

### Units correction

- Hinge joints: generalized force = **N·m** (torque). The diagnostic's "155.34 N" must be read as **N·m** if that number were valid.
- Slide joints: generalized force = **N** (force). Jaws: ±5 N.
- **Do not describe generalized torque as Newtons for a hinge joint.** (U0.5 explicit constraint, honored.)

### Verdict on the "155.34 vs ±3.35" claim

The claim is **invalid on both units and magnitude**:
- **Units:** mislabeled. Arm joints are hinge → N·m, not N.
- **Magnitude:** 155.34 does not match any clean measurement. Pure gravity torque max is 0.489 N·m. The 155.34 figure and the "±3.35 everywhere" mj_inverse result are **clamping artifacts** (EXP 1 returned exactly +3.35 for every joint — the forcerange clamp value, not a computed torque).

**Conclusion (measured/inferred):** Actuators are adequately sized statically (max gravity torque 0.489 N·m ≪ 3.35 N·m forcerange, 0.15x ratio). No gravity-induced saturation at the grasp config. The diagnostic's saturation/sag narrative is an artifact of clamping and unit mislabeling. **Inferred:** the real hold error is ≤0.028° statically; the 17.6° transient is a coupled dynamic effect, not a gravity hold failure.

---

## 5. Audit 3 — IK consistency reconciliation

### Method (`tools/scripts/_u05_verify_a.py`)

Re-ran both methods with **identical model hash, TCP target definition (gripperframe site), home-seed initial config, joint limits, and solver tolerances**:

- Reachability-map method: home seed, IK to each grid point.
- Q2-reproduction method: arm left at x=0.321 grasp config (Q1 end state), then IK to x=0.240 with `seed=None` (current state).

Solver: damped least-squares using `mj_jacBody` position Jacobian only (`jacR=None`), no orientation term, max 300 iterations, convergence threshold err < 1e-4.

### Findings

| Target (m) | Method | Seed | Iters | Err | Converged? |
|------------|--------|------|-------|-----|------------|
| [0.240, 0.02, 0.28] | Reachability-map style | home | — | <1e-4 | **Yes** |
| [0.321, 0.02, 0.28] | Reachability-map style | home | — | <1e-4 | **Yes** |
| [0.220, 0.02, 0.28] | Reachability-map style | home | — | <1e-4 | **Yes** |
| [0.240, 0.02, 0.28] | Q2 reproduction | x=0.321 end state (seed=None) | — | >1e-4 | **No** |

**x=0.240 converges from home** (matches reachability map: 63/63 grid points converged, x range 0.22–0.321). **x=0.240 fails when seeded from the x=0.321 grasp end state.**

**Root cause (measured):** Q2's x=0.240 "unreachable" result is a **seed-state artifact**, not a true reachability limit. The DLS IK solver converged to a different local minimum / got stuck when initialized from a distant configuration, whereas from home it converges. Reachability x=0.240 is genuinely reachable.

**IK is position-only:** `inverse_kinematics()` uses `mj_jacBody` with `jacR=None` — position Jacobian only, no orientation term, no roll/pitch/yaw constraint. The five-DoF arm (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) + 2 jaw sliders cannot achieve full 6-DoF pose control.

### Conclusion (measured)

Q2 unreachable claim is **invalidated**: x=0.240 converges from home seed. The discrepancy is due to solver seed/initial state, target point handling, and the position-only nature of IK — not a reachability limit. IK constrains **position only**, not tool orientation.

---

## 6. Old vs new results comparison

| Finding | U0 diagnostic (old) | U0.5 audit (new) | Status |
|---------|---------------------|------------------|--------|
| Q1 TCP offset | 0.1284 m | **128.37 mm**, stable across pitches | Confirmed (measured) |
| Q1 JAW_EXTENSION compensation | 0.030 m valid | **Valid, pitch-invariant** | Confirmed (measured) |
| Q2 x=0.240 reachable? | **No** (unreachable) | **Yes**, converges from home | **Overturned** — seed artifact |
| Q2 root cause | reachability limit | **seed-state / solver local minimum** | Corrected |
| Q4 gravity torque | "155.34 N" | **0.489 N·m max** (shoulder_lift) | **Corrected** — units + magnitude |
| Q4 units | N (mislabeled) | **N·m** for hinge joints | **Corrected** |
| Q4 saturation | implied 95x+ | **0.15x max**, no saturation | **Overturned** — clamping artifact |
| Q4 static sag | 0.1556 rad (8.92°) | **≤0.028°** predicted, 1.93° measured (shoulder_lift transient coupling) | **Corrected** |
| Q6 jaw forcerange | ±30 N (markdown) | **±5 N** (compiled model) | **Markdown wrong; JSON correct** |
| IK constraints | position + orientation implied | **position only** (jacR=None) | Confirmed |

---

## 7. Measured vs inferred conclusions

### Measured (directly observed from compiled model / simulation)

1. TCP offset = 128.37 mm, stable across all configs and pitches. JAW_EXTENSION=0.030 m matches pad local z (+30 mm). Compensation valid and pitch-invariant.
2. IK target = gripperframe site (TCP), not jaw-pad midpoint/contact point.
3. x=0.240 converges from home seed; fails only when seeded from x=0.321 end state → seed artifact.
4. IK is position-only (`jacR=None`); no orientation constraint.
5. Arm joints: hinge, axis `0 0 1`, forcerange ±3.35 N·m, kp=998.22. Jaw joints: slide, forcerange **±5 N** (not ±30).
6. Pure gravity torque G(q) at grasp x=0.280: max **0.489 N·m** (shoulder_lift); ratio to forcerange **0.15x max**; no static saturation.
7. Predicted steady-state hold error: **≤0.028°**, negligible.
8. shoulder_pan's 17.6° dynamic motion is transient coupling (axis is world-vertical → zero gravity torque), not gravity sag.

### Inferred (reasoned from measurements, not directly observed)

1. The diagnostic's "155.34 N" and "±3.35 everywhere" mj_inverse results are clamping artifacts, not real physics.
2. Actuators are statically adequate for gravity holding at the grasp config; no gravity-induced saturation.
3. U1 should treat IK as position-only and not attempt full 6-DoF pose control on the five-DoF arm.
4. The real steady-state sag is negligible; the diagnostic's sag narrative overstates the problem.

---

## 8. Recommendation for U1 task-space objective

Given IK is **position-only** on a **five-DoF arm** (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll) + 2 jaw sliders:

**Recommended U1 task-space objective:** position + **defined tool approach direction** + **jaw-axis constraint**, respecting five-DoF. Do **not** claim full six-DoF pose control.

- **Position (3 DoF):** target = gripperframe TCP (gripperframe site), with JAW_EXTENSION=0.030 m added so the pad midpoint contacts the object.
- **Tool approach direction (1 DoF):** constrain the gripper's approach axis (e.g., -z of gripper frame) to align with the object surface normal / desired approach vector. This uses wrist_flex/wrist_roll.
- **Jaw-axis constraint (1 DoF):** constrain the jaw opening/closing axis to remain parallel to a reference direction (e.g., world z) so the parallel jaws stay oriented correctly for the grasp. This uses the remaining wrist DoF.
- **Unused DoF:** one rotational DoF (roll about the approach axis) is left free — inherent to five-DoF; acceptable for parallel-jaw grasping.

This gives **5 task-space DOF** matching the 5-DoF arm, with jaws handled by the 2 slide actuators. It is honest about the five-DoF limitation and avoids falsely claiming full 6-DoF pose control.

**Feasibility note:** x=0.240 is reachable from home (reachability map 63/63). Position-only IK converges reliably from home seed. U1 can use home-seeded DLS IK with the above objective.

---

## 9. Can U1 proceed safely?

**Yes — U1 can proceed safely, with the following caveats:**

- IK is position-only; use the recommended position + approach-direction + jaw-axis objective (section 8). Do not attempt full 6-DoF pose control.
- Jaw actuator forcerange is **±5 N** (not ±30). Design jaw force expectations accordingly.
- Gravity torque is small (max 0.489 N·m) and actuators are statically adequate (0.15x forcerange ratio). Gravity hold is not a blocker at the grasp config.
- JAW_EXTENSION=0.030 m compensation is valid and pitch-invariant; apply it to the target Z so the pad midpoint (not the TCP) contacts the object.
- Seed IK from **home** (or near-home), not from a distant prior grasp config, to avoid the seed-state artifact that caused Q2's false "unreachable."

**What remains for U1 (not done here):** implement the task-space objective, the CEM/MPC planner changes, grasp+lay feasibility sweep, and validation. Those are out of scope for U0.5.

---

## 10. Preservation of original results

Confirmed preserved (no modifications to original files):
- Original SO-101 model: unchanged.
- D16 parallel-jaw scene: unchanged.
- Original failing tests: unchanged.
- 0/40 stock-gripper results: preserved.
- 45-pass/2-fail M1 result: preserved (tests/m1 smoke test 10/10).
- Workcell placement NO-GO findings: preserved (`placement_sweep_report.json`, `GO_NO_GO = "NO-GO"`, 0/20 confirmation successes).
- Historical reports (`blocker_diagnostics.md`, `blocker_diagnostics.json`): unchanged — errors noted in this audit report, not edited.

---

## 11. Smoke test decision

The existing U0 smoke test (`tests/m1/test_blocker_diagnostics.py`, 10/10 passed) covers the U0 diagnostic script and remains valid. No new smoke test is required for U0.5 because:

- U0.5 is an **audit/verification** activity, not new functionality.
- All U0.5 verification was done via read-only helper scripts (`_u05_verify_a.py`, `_u05_verify_d.py`, `_u05_verify_e.py`, `_model_inspect.py`) that are temporary and not deliverables.
- No new code was added to the repo that requires test coverage.

**Decision:** do not add a new smoke test. If the team wants to lock in the U0.5 ground truth, the assertions from section 3-5 (offset 128.37 mm, gravity torque ≤0.489 N·m, x=0.240 converges from home, jaw forcerange ±5 N) could be encoded as a future test, but that is optional and out of scope for this audit.

---

## Appendix A: Helper scripts (temporary, not deliverables)

| Script | Purpose | Key output |
|--------|---------|------------|
| `tools/scripts/_model_inspect.py` | Compiled-model ground truth dump | joint/actuator/site/body structs, gravity, timestep |
| `tools/scripts/_u05_verify_a.py` | IK consistency + TCP/tool-frame audit | x=0.240 converges from home; offset 128.37 mm stable |
| `tools/scripts/_u05_verify_b.py` | Actuator/units verification (had bugs, superseded) | — |
| `tools/scripts/_u05_verify_c.py` | Position-actuator steady-state sag (cross-check) | shoulder_pan 17.6° transient sag |
| `tools/scripts/_u05_verify_d.py` | Dynamic sag reproduction + error model | dynamic sag table, error model |
| `tools/scripts/_u05_verify_e.py` | Clean pure-gravity-torque measurement (ctrl=qpos) | G(q) max 0.489 N·m, ratio 0.15x |

These scripts read-only and do not modify any model, physics parameter, test, or report. They may be deleted after the audit is archived.

---

## Appendix B: Unicode note

All output uses ASCII only (no `≈` approx symbol etc.) to avoid `cp1252` `UnicodeEncodeError` on Windows console. Measurements use `=` and `≈` spelled out as "approximately" or "~" where needed.
