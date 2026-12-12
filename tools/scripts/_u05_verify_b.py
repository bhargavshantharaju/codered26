"""U0.5 actuator effort & units audit — read-only.

Verifies:
  - Joint types (hinge vs slide) and actuator transmission/gear/gain/bias.
  - Gravity compensation requirements via MuJoCo inverse dynamics (qfrc_gravity).
  - Actual actuator effort required at the grasp config; compare to forcerange
    in EQUIVALENT units (N·m for hinge joints, N for prismatic joints).
  - Steady-state sag prediction from the actual position-actuator model.
  - Reproduce sag with a static simulation (arm + cube).
"""
from __future__ import annotations

import mujoco
import numpy as np
import sys

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_control import inverse_kinematics

SCENE = "robots/so101/parallel_jaw_scene.xml"
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)
ARM_JOINTS = PARALLEL_JAW_SPEC.arm_joint_names

m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

# Actuator lookup
def aid(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

def jadr(name):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(m.joint(jid).qposadr[0])

print("===== ACTUATOR / JOINT GROUND TRUTH (compiled model) =====")
for jn in ARM_JOINTS + ["left_jaw", "right_jaw"]:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    j = m.joint(jid)
    jtype = "hinge" if int(np.asarray(j.type).item()) == 3 else "slide"  # type 3=hinge, 2=slide
    a = m.actuator(aid(jn))
    fr = np.asarray(a.forcerange, dtype=float)
    gp = float(np.asarray(a.gainprm)[0])
    gear = float(np.asarray(a.gear)[0])
    lo, hi = PARALLEL_JAW_SPEC.joint_range(jn)
    print(f"{jn:12s} joint={jtype:6s} range=[{lo:+.4f},{hi:+.4f}] "
          f"forcerange=[{fr[0]:+.2f},{fr[1]:+.2f}] kp(gainprm0)={gp:8.2f} gear0={gear}")
print()

# ==== Grasp configuration (x=0.321, like Q1/Q3) ====
cube_p = np.array([0.321, 0.02, 0.25])
grasp_target = cube_p.copy(); grasp_target[2] += JAW_EXTENSION
set_home = {}
for name in ARM_JOINTS:
    lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
    set_home[name] = 0.5 * (lo + hi)

q_sol, iters, err = inverse_kinematics(m, d, grasp_target, body_name="gripper",
                                       joint_names=ARM_JOINTS, max_iters=300)
grasp_q = {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINTS)}
# set the model to grasp config
for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
# close jaws on cube (both at 0)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
mujoco.mj_forward(m, d)

print("===== GRASP CONFIG (x=0.321, jaws closed on cube) =====")
print(f"IK err={err:.2e} converged={err<1e-4}")
print(f"joints: { {k: round(v,4) for k,v in grasp_q.items()} }")
print()

mujoco.mj_forward(m, d)
d.qvel[:] = 0.0  # static BEFORE forward so qfrc_bias is pure gravity+friction
mujoco.mj_forward(m, d)
mujoco.mj_inverse(m, d)
grav = d.qfrc_inverse.copy()
bias = d.qfrc_bias.copy()
print("\n--- Generalized gravity force (mj_inverse / qfrc_inverse) at grasp config, static ---")
for i, jn in enumerate(ARM_JOINTS):
    qadr = jadr(jn)
    print(f"{jn:12s} gravity_generalized={grav[qadr]:+8.4f}  (N·m for hinge / N for slide)")
for jn in ["left_jaw", "right_jaw"]:
    qadr = jadr(jn)
    print(f"{jn:12s} gravity_generalized={grav[qadr]:+8.4f}  (N for slide)")

# Forcerange check (equivalent units)
print("\n--- Actuator effort vs forcerange (equivalent units) ---")
for i, jn in enumerate(ARM_JOINTS):
    qadr = jadr(jn)
    a = m.actuator(aid(jn))
    fr = np.asarray(a.forcerange, dtype=float)
    req = abs(grav[qadr])
    jtype = "hinge (N·m)" if int(np.asarray(m.joint(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)).type).item()) == 3 else "slide (N)"
    saturates = req >= fr[1] - 1e-9
    print(f"{jn:12s} required={req:8.4f}  forcerange=[{fr[0]:+.2f},{fr[1]:+.2f}]  "
          f"saturates={saturates}  margin={fr[1]-req:+.4f}")
for jn in ["left_jaw", "right_jaw"]:
    qadr = jadr(jn)
    a = m.actuator(aid(jn))
    fr = np.asarray(a.forcerange, dtype=float)
    req = abs(grav[qadr])
    saturates = req >= fr[1] - 1e-9
    print(f"{jn:12s} required={req:8.4f}  forcerange=[{fr[0]:+.2f},{fr[1]:+.2f}]  "
          f"saturates={saturates}  margin={fr[1]-req:+.4f}")
print()

# ==== Position-actuator steady-state model ====
# force = kp*(ctrl - qpos) at steady state (qvel=0). To hold against gravity torque Tg:
#   kp*(ctrl - qpos) = Tg  => steady-state error |ctrl - qpos| = |Tg|/kp
# But actuator saturates at |force|<=forcerange. If |Tg| > forcerange, actuator
# saturates and cannot hold position -> residual sag.
print("===== POSITION-ACTUATOR STEADY-STATE MODEL =====")
for jn in ARM_JOINTS:
    qadr = jadr(jn)
    a = m.actuator(aid(jn))
    kp = float(np.asarray(a.gainprm)[0])
    fr = float(np.asarray(a.forcerange)[1])
    Tg = abs(grav[qadr])
    ideal_err = Tg / kp  # rad (hinge) or m (slide) if actuator can supply Tg
    # If actuator can't supply Tg, it saturates; the joint rests where gravity torque
    # is balanced by joint mechanics. Simplified: residual error bounded by forcerange/kp.
    saturates = Tg >= fr - 1e-9
    bounded_err = fr / kp
    print(f"{jn:12s} kp={kp:8.2f} forcerange={fr:5.2f} |Tg|={Tg:8.4f} "
          f"ideal_err={ideal_err*1000:7.2f} mm/rad  saturates={saturates} "
          f"forcerange/kp={bounded_err*1000:7.2f} mm/rad")
print()

# ==== Static sag reproduction (arm + cube) ====
print("===== STATIC SAG REPRODUCTION (500 steps, arm+cube at grasp config) =====")
# Restore grasp config (jaws closed on cube)
for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
mujoco.mj_forward(m, d)
q_start = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}
for _ in range(500):
    mujoco.mj_step(m, d)
q_end = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}
print(f"{'joint':12s} {'start':>10s} {'end':>10s} {'sag(rad)':>10s} {'sag(deg)':>10s}")
for name in ARM_JOINTS:
    s = q_end[name] - q_start[name]
    print(f"{name:12s} {q_start[name]:+10.5f} {q_end[name]:+10.5f} "
          f"{s:+10.5f} {np.degrees(s):+10.3f}")
max_sag = max(abs(q_end[n]-q_start[n]) for n in ARM_JOINTS)
ms = max(ARM_JOINTS, key=lambda n: abs(q_end[n]-q_start[n]))
print(f"\nmax sag = {max_sag*1000:.2f} mrad ({np.degrees(max_sag):.2f} deg) at {ms}")
print("(Compare diagnostic Q4: scenario B shoulder_pan sag 0.1556 rad = 8.92 deg)")
