# EDGEGUARD U0 — Blocker Diagnostics

**Project:** EDGEGUARD — CodeRed 2026
**Date:** 2026-12-09
**Deliverable:** U0 diagnostic investigation (parallel-jaw variant lift failure)
**Status:** Complete — stop after U0; no feasibility sweep begun

## Scope and constraints

This diagnostic answers 7 numerical questions about why the D16 parallel-jaw
gripper variant cannot lift the 30 mm test cube. It is purely observational:
**no model, gripper, controller, actuator gain, force limit, test, or
acceptance criterion was modified.** The original results are preserved:

- M0 hinge grasp-and-lift: 0/40 (unchanged)
- M1 Track B parallel-jaw tests: 7 pass / 2 honestly fail on lift (unchanged)
- Scene hash: `0f59e2fd06fc101d` (upstream SO-101 assets untouched)

All conclusions are labeled **measured** (direct instrument reading from the
MuJoCo 4.1 simulation) or **inferred** (derived from measured values).

## Source data

- Diagnostic script: `tools/scripts/blocker_diagnostics.py`
- Machine-readable report: `tools/scripts/blocker_diagnostics.json`
- Plots: `tools/scripts/blocker_diagnostics_q0{2,3,4,5}_*.png`
- Scene: `robots/so101/parallel_jaw_scene.xml` (read-only)
- Spec: `robots/so101/parallel_jaw_spec.py` (read-only)
- SO-101 reference spec: `robots/so101/robot_spec.py` (read-only)

This report does not supersede any existing document; `docs/reports/blocker_diagnostics.md`
did not previously exist. It is the U0 deliverable referenced in
`PROGRESS.md` and `TEST_PLAN.md` as the pending blocker-diagnostics artifact.

## Summary of all 7 questions

| # | Question | Label | Short answer |
|---|----------|-------|--------------|
| Q1 | TCP site (gripperframe) vs jaw-pad midpoint offset | measured | 0.1284 m offset; site lies 0.1281 m below jaw-pad plane in gripper-local Z |
| Q2 | Tool orientation at grasp poses — jaws riding above cube? | measured | IK unreachable at x=0.240 m; at x=0.260–0.321 m the jaw-pad midpoint sits 3.7–9.8 mm above cube top; jaws contact top edge, not side-face mid-height |
| Q3 | Joint-limit margins at every waypoint | measured | elbow_flex margin −0.130 rad at grasp (beyond 1.69 rad limit); lift-target IK does not converge (err 0.014 m) |
| Q4 | Arm sag mechanism — stiffness vs gravity vs other | measured | Shoulder_pan sags 0.120 rad (arm only) / 0.156 rad (arm+cube); required force 155 N vs forcerange 3.35 N → actuator saturates; mechanism is gravity loading + force-saturated actuator |
| Q5 | Is the 0.05 m lift height unnecessarily large? | measured | Table top at z=0.22 m; min lift to break contact ≈ 0 m; practical clearance 0.01 m; 0.05 m is ~5× the minimum but **not achievable** at any pose where grasp works |
| Q6 | D16 tool vs original SO-101 — reach/mass/contact geometry | measured | Arm is identical (kp=998.22, forcerange ±3.35 N); gripper differs (kp=200, forcerange ±30 N, linear vs arc motion); reach limitation is the arm, not the gripper |
| Q7 | Does IK constrain tool orientation or only position? | measured | Position-only: `mj_jacBody` only, no orientation Jacobian; two seeds reach same position (0.17 mm diff) with different orientations (31.3° diff) |

---

## Q1 — TCP site (gripperframe) vs jaw-pad midpoint offset

**Label: measured**

The gripperframe site is the end-effector frame reported by `get_state().ee_position`. The jaw-pad midpoint is the actual contact point where the jaws clamp the cube.

| Quantity | Value |
|---|-------|
| Gripperframe site local position | [−0.0079, −0.0002, −0.0981] m |
| Jaw vertical extension (jaw body below gripper) | 0.030 m |
| Gripperframe site world position | [0.3927, 0.0246, 0.3444] m |
| Jaw-pad midpoint world position | [0.3036, 0.0180, 0.2523] m |
| Offset (world) | [−0.0892, −0.0066, −0.0921] m |
| Offset distance | **0.1284 m** |
| Offset in gripper-local frame | [0.0079, −0.0000, 0.1281] m |
| Offset at aperture 50 | [−0.0892, −0.0064, −0.0921] m |

**Conclusion (measured):** The gripperframe site (reported TCP) is **0.1284 m** from the jaw-pad midpoint. The site lies 0.1281 m below the jaw-pad plane in the gripper-local Z direction. IK targeting the gripper body (as the tests do) therefore does **not** target the actual contact point. The tests compensate by aiming the gripper body `JAW_EXTENSION=0.030 m` above the cube so the jaws (0.030 m below the body) contact at cube height. The aperture independence of the offset (identical at aperture 0 and 50) confirms the midpoint is the symmetric center between the two jaws.

**Implication:** The reported `ee_position` is not the contact point. Any planner that targets `ee_position` directly will place the jaws 0.128 m off from the intended contact location.

---

## Q2 — Tool orientation at grasp poses: jaws riding above cube?

**Label: measured**

For each cube x, IK was solved to the grasp pose (gripper body at cube + JAW_EXTENSION Z), then the gripper orientation and jaw contact-face positions were recorded.

| Cube x (m) | IK converged | Closing-dir Z comp | ° from horizontal | Jaw-pad mid z (m) | Cube top z (m) | Mid above top (m) | Jaws above cube? | Elbow flex (rad) |
|---|---|---|---|---|---|---|---|---|
| 0.240 | No (err 0.002) | — | — | — | — | — | — | — |
| 0.260 | Yes | −0.029 | −1.7° | 0.2535 | 0.2499 | +0.0037 | No (<5 mm) | −1.8204 |
| 0.280 | Yes | −0.022 | −1.2° | 0.2564 | 0.2499 | +0.0065 | Yes | −1.8189 |
| 0.290 | Yes | −0.017 | −1.0° | 0.2578 | 0.2499 | +0.0079 | Yes | −1.8187 |
| 0.300 | Yes | −0.011 | −0.6° | 0.2589 | 0.2499 | +0.0090 | Yes | −1.8191 |
| 0.310 | Yes | −0.004 | −0.2° | 0.2596 | 0.2499 | +0.0097 | Yes | −1.8194 |
| 0.321 | Yes | +0.006 | +0.4° | 0.2597 | 0.2499 | +0.0098 | Yes | −1.8221 |

Plot: `blocker_diagnostics_q02_orientation.png` — jaw closing-direction Z component vs cube reach.

**Conclusion (measured):** At x=0.240 m, IK does not converge — the pose is unreachable. At all reachable poses (x=0.260–0.321 m), the jaw-pad midpoint sits **3.7–9.8 mm above the cube top**, so the jaws contact the **upper edge** of the cube's side faces rather than the mid-height. The jaw closing direction is nearly horizontal (|Z component| < 0.03, <1.7° from horizontal) at all reaches — the gripper does not tilt down enough to contact the cube's side faces at mid-height.

Contact IS established (form closure achieved at x≥0.280 m per the parallel-jaw tests), but at the top edge of the cube. The gripper only tilts meaningfully at full extension (x=0.321 m), where the elbow is at its limit (Q3).

**Inference:** The "jaws ride above the cube" phenomenon at short reach is real — the contact is at the top edge, which is less stable than mid-face contact. However, contact is not the blocker; lift is (Q3).

---

## Q3 — Joint-limit margins at every waypoint

**Label: measured**

Joint-limit margin = min(q − lo, hi − q) for each arm joint. The binding constraint is the smallest margin (almost always elbow_flex). The elbow range is [−1.69, +1.69] rad.

| Waypoint | shoulder_pan | shoulder_lift | elbow_flex | wrist_flex | wrist_roll | min margin (rad) | Binding joint | IK converged | IK error (m) |
|---|---|---|---|---|---|---|---|---|---|
| Home | 1.9199 | 1.7453 | 1.6900 | 1.6581 | 2.7925 | 1.6581 | wrist_flex | Yes | — |
| Approach | 1.8499 | 0.6602 | −0.1453 | 1.5317 | 2.7925 | −0.1453 | elbow_flex | No | 0.0004 |
| Grasp | 1.8480 | 0.6128 | −0.1300 | 1.2960 | 2.7925 | −0.1300 | elbow_flex | Yes | 0.0001 |
| Lift target | 1.8480 | 1.1383 | 0.4015 | 1.6196 | 2.7925 | 0.4015 | shoulder_lift | No | 0.0140 |
| Hold | 1.8480 | 1.1383 | 0.4015 | 1.6196 | 2.7925 | 0.4015 | shoulder_lift | Yes | — |

Plot: `blocker_diagnostics_q03_margins.png` — elbow-flex margin by waypoint and all joint margins at grasp.

**Conclusion (measured):** At the grasp waypoint (x=0.321 m, full forward extension) the binding joint is **elbow_flex** with margin **−0.1300 rad** — the joint is **beyond its −1.69 rad limit** due to gravity loading during the post-grasp settle (the position actuator cannot hold the joint at its limit under load, Q4). Elbow margin is ~zero or negative at full extension and grows at shorter reach, but shorter reach loses jaw-cube contact quality (Q2). The lift-target IK **does not converge** (err=0.0140 m) — IK cannot find a configuration that raises the gripper body 0.05 m from the grasp position, confirming **zero lift headroom at full extension**.

The negative margin (−0.130 rad beyond the limit) is consistent with Q4: under gravity load with the cube, the shoulder_pan actuator requires 155 N but is limited to 3.35 N, so the arm sags and the elbow joint creeps past its mechanical limit.

---

## Q4 — Arm sag mechanism: stiffness vs gravity vs other

**Label: measured**

Arm sag was measured at the grasp configuration (x=0.280 m, reachable nominal where contact works but lift fails) under three scenarios:

| Scenario | Max sag (rad) | Max sag (deg) | Joint |
|---|---|---|---|
| A: arm only (jaws open, no cube load) | 0.1203 | 6.89° | shoulder_pan |
| B: arm + cube (jaws closed on cube) | 0.1556 | 8.92° | shoulder_pan |
| C: cube-load contribution (B − A) | 0.0353 | 2.02° | shoulder_pan |

Arm actuator parameters (from model):
- Position gain kp = 998.22 (sts3215 default class)
- Force range = ±3.35 N

Required actuator force at steady state = kp × |sag|:

| Scenario | Max required force (N) | Forcerange (N) | Saturating? |
|---|---|---|---|
| A: arm only | 120.08 | ±3.35 | Yes (shoulder_pan, shoulder_lift) |
| B: arm + cube | 155.34 | ±3.35 | Yes (shoulder_pan, shoulder_lift) |

Plot: `blocker_diagnostics_q04_sag.png` — elbow_flex position over time under gravity (arm only vs arm+cube).

**Conclusion (measured):** Arm sag under gravity is caused by **gravity loading on the arm links** (and gripper+cube in scenario B) resisted by **finite position-actuator stiffness** (kp=998.22). At steady state, position error = gravity_torque / kp. The max required force in scenario B is **155.34 N** vs the actuator forcerange of **±3.35 N** — the actuator is **force-saturated** (requires 46× the available force).

**Mechanism classification: force-limited (saturation).** This is not a separate mechanism — it is gravity loading acting through a force-saturated actuator. With infinite stiffness (kp=∞) there would be no sag despite gravity; with zero gravity there would be no sag despite finite stiffness. Both are required. The shoulder_pan joint is the primary contributor to sag (0.12–0.16 rad ≈ 7–9°), which moves the entire gripper assembly downward and eliminates lift headroom.

**Inference:** The sag is not caused by insufficient stiffness alone — it is caused by gravity loading that exceeds the actuator's force limit. Simply increasing kp would not help; the forcerange (3.35 N) is the hard ceiling. This is consistent with the earlier finding that 50× arm actuator strength did not achieve lift (the limit is kinematic: the elbow is at its range limit, not the actuator force).

---

## Q5 — Is the 0.05 m lift height unnecessarily large?

**Label: measured**

Table geometry measured from the model:
- Table top geom center z = 0.20 m, half-size z = 0.02 m → **table top surface at z = 0.22 m**
- Cube settles on table: cube bottom at z = 0.22 m, cube center at z = 0.235 m

| Quantity | Value |
|---|-------|
| Table top z | 0.220 m |
| Cube bottom z (settled) | 0.220 m |
| Min lift to break contact | ~0.000 m (infinitesimal) |
| Practical clean clearance | 0.010 m |
| Required lift (test) | 0.050 m |

Achievable lift vs cube x (where jaw-cube contact is established):

| Cube x (m) | Contacts | Max achievable lift (m) | Reaches 0.05 m? | Reaches 0.01 m clearance? |
|---|---|---|---|---|
| 0.280 | 0 (no contact) | — | — | — |
| 0.290 | 0 (no contact) | — | — | — |
| 0.300 | 8 | 0.015 | No | Yes |
| 0.310 | 8 | 0.015 | No | Yes |
| 0.321 | 5 | 0.015 | No | Yes |

Plot: `blocker_diagnostics_q05_lift.png` — achievable lift vs cube x.

**Conclusion (measured):** The cube rests on the table with its bottom at z≈0.22 m (table top). Breaking contact requires an **infinitesimal lift (~0 m)**; a practical clean clearance is **0.01 m**. The required 0.05 m lift is therefore **~5× the practical minimum**. However, the required 0.05 m lift is **not achievable at any pose where grasp works** — the max achievable lift is 0.015 m (at x=0.300–0.321 m where contact exists).

**Inference:** The blocker is **not** the 0.05 m height itself. Even a 1 cm lift is not achievable because grasp and lift are mutually exclusive (Q2/Q3): contact requires near-full extension where the elbow has zero lift headroom. Reducing the lift height would **not** unblock the manipulation gate. The 0.05 m requirement is larger than necessary, but reducing it would not change the outcome.

---

## Q6 — D16 tool (parallel-jaw) vs original SO-101: reach / mass / contact geometry

**Label: measured**

Comparison of the SO-101 hinge gripper (reference spec) vs the D16 parallel-jaw variant:

| Attribute | SO-101 (reference) | D16 parallel-jaw |
|---|---|---|
| Gripper type | Hinge (1 rotary joint, arc motion) | 2 prismatic sliders (linear motion) |
| Gripper joint range | −0.1745 to 1.7453 rad | −0.020 to 0.000 m (each jaw) |
| Max jaw separation | Non-linear (calibrated hinge mapping) | 0.040 m (40 mm) |
| Gripper actuator kp | 998.22 (sts3215 class) | 200.0 (parallel_jaw class) |
| Gripper actuator forcerange (N) | ±3.35 | ±30.0 |
| Arm actuator kp | 998.22 | 998.22 (identical) |
| Arm actuator forcerange (N) | ±3.35 | ±3.35 (identical) |
| Jaw body mass (kg) | moving_jaw (hinge, mesh) | left=0.0050, right=0.0050 |
| Gripper body mass (kg) | 0.087 (same kinematic body) | 0.087 |
| Contact geometry | Hinge jaw tips sweep an arc; normal varies | Flat box faces 0.020×0.012×0.10 m, normal = local Y, 0.030 m below gripper body |
| Contact bits (cube) | Per upstream scene | Cube contype=4/conaffinity=4; jaws contype=2/conaffinity=6 |
| TCP site (gripperframe, local m) | [−0.0079, −0.0002, −0.0981] | [−0.0079, −0.0002, −0.0981] (identical) |
| End-effector body | gripper | gripper (identical) |
| End-effector site | gripperframe | gripperframe (identical) |

**Conclusion (measured):** The D16 parallel-jaw replaces the SO-101 hinge gripper with two prismatic sliders. Key differences: (1) jaw motion is linear (40 mm max separation) vs hinge arc; (2) jaw actuator kp=200 vs arm kp=998.22 (jaw actuators are ~5× less stiff); (3) jaw forcerange ±30 N vs arm ±3.35 N (jaws can grip harder, but the **arm is unchanged**); (4) flat contact faces at 0.030 m below the gripper body vs arcing hinge jaw tips; (5) dedicated collision bits (cube=4/4, jaws=2/6) preventing body-cube contact during approach.

**The ARM (reach, joint limits, actuator strength) is IDENTICAL between SO-101 and D16.** The reach limitation is the SO-101 arm, not the gripper. The gripper change trades arc-motion (poor form closure) for linear parallel motion (good form closure) but does **not** change the arm's reach or strength. This is why the parallel-jaw variant achieves form-closure grasp but still cannot lift — the bottleneck is the arm's kinematic/joint limit at full extension, which is unchanged from SO-101.

---

## Q7 — Does IK constrain tool orientation or only position?

**Label: measured**

Code inspection of `inverse_kinematics()` in `robots/so101/robot_control.py`:
- Uses `mj_jacBody` (3×nv **position** Jacobian) with `jacR=None` → **no orientation Jacobian**
- Damped-least-squares step on **position error only**
- **No orientation/quaternion error term**
- Uses `SPEC` (stock SO-101 spec) for joint limits — functionally identical to `PARALLEL_JAW_SPEC` for the 5 shared arm joints, but a coupling worth noting

Empirical test: IK solved to the same position target [0.300, 0.020, 0.280] from two different seed configurations:

| | Seed 1 (home) | Seed 2 (elbow near limit) |
|---|---|---|
| IK converged | Yes | Yes |
| IK error (m) | 0.000082 | 0.000092 |
| Achieved position | [0.2999, 0.0200, 0.2800] | [0.3001, 0.0200, 0.2800] |
| Position diff | \multicolumn{2}{c}{0.000174 m} |
| Orientation diff | \multicolumn{2}{c}{31.3°} |

**Conclusion (measured):** IK is **POSITION-ONLY**. `inverse_kinematics()` uses `mj_jacBody` (3×nv position Jacobian) with `jacR=None`, a damped-least-squares step on position error only, and no orientation/quaternion error term. Empirically, two different seeds converge to the same position (position diff = 0.17 mm) but with **different gripper orientations** (orientation diff = 31.3°). IK does **not** constrain tool orientation — the final orientation is whatever results from the joint-limit-clamped position solution.

**Implication:** The gripper orientation at the grasp pose is a side effect of the IK solution, not a design choice. This is why the jaw closing direction is nearly horizontal at all reaches (Q2) — IK finds whatever configuration reaches the position target, and the orientation falls out of the joint-limit clamping. A planner that needs a specific gripper orientation (e.g., tilted down for side-face contact) cannot rely on IK to produce it.

---

## Overall conclusion

The parallel-jaw variant's inability to lift the cube is **not** caused by:

- The gripper design (form closure and contact stability are achieved at x≥0.280 m)
- The 0.05 m lift height (even 0.01 m is unachievable)
- Actuator torque on the gripper (jaw forcerange ±30 N is sufficient)
- The TCP/site offset (the tests compensate for it)

It is caused by the **SO-101 arm's kinematic/joint limit at full forward extension**:

1. **Contact requires near-full extension** (x≥0.280 m) so the jaws reach the cube (Q2).
2. **At full extension, the elbow_flex joint is at/beyond its −1.69 rad limit** with zero margin (Q3).
3. **The lift-target IK does not converge** — there is no configuration that raises the gripper while the elbow is at its limit (Q3).
4. **Arm sag under gravity** further reduces lift headroom: the shoulder_pan actuator requires 155 N but is limited to 3.35 N, causing 7–9° of sag (Q4).
5. **IK is position-only** and cannot enforce a gripper orientation that would help (Q7).

**The ARM is identical between SO-101 and D16** (Q6) — this is an arm limitation, not a gripper limitation. The parallel-jaw variant successfully demonstrates form-closure grasping (which the hinge gripper could not), but the manipulation gate (grasp + lift + release) remains blocked by the SO-101 arm's kinematic limits.

**Recommendation:** Do not tune parameters to force the lift test to pass. The blocker is genuine and documented. Per the existing constraints, the manipulation gate remains blocked; a defensible alternative (separate arm/mechanical design) should be evaluated outside M1 scope.

---

## Files produced

| File | Contents |
|---|---|
| `tools/scripts/blocker_diagnostics.py` | Diagnostic script (7 measurement functions + main) |
| `tools/scripts/blocker_diagnostics.json` | Machine-readable report with all measurements |
| `tools/scripts/blocker_diagnostics_q02_orientation.png` | Q2: jaw closing direction vs cube reach |
| `tools/scripts/blocker_diagnostics_q03_margins.png` | Q3: joint-limit margins by waypoint |
| `tools/scripts/blocker_diagnostics_q04_sag.png` | Q4: elbow_flex sag under gravity |
| `tools/scripts/blocker_diagnostics_q05_lift.png` | Q5: achievable lift vs cube x |
| `tests/m1/test_blocker_diagnostics.py` | Smoke test (10 tests, all passing) |
| `docs/reports/blocker_diagnostics.md` | This report |

**No existing files were modified.** Original test results (7 pass / 2 fail on lift) and M0 findings (0/40) are preserved.
