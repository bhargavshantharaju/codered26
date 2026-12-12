"""U0.5 clean gravity-torque + steady-state sag measurement.

Two experiments, both read-only:

EXP 1 (pure gravity torque via mj_inverse):
  Set qpos=grasp config, qvel=0, ctrl=0. mj_forward -> qacc from gravity alone.
  mj_inverse -> qfrc_inverse. With ctrl=0, qfrc_inverse ≈ gravity torque G(q)
  in generalized units (N·m for hinge, N for slide).

EXP 2 (steady-state sag with position control holding):
  Set qpos=grasp config, qvel=0, ctrl=grasp config (actuator commands holding).
  Step 1000 times under gravity. Measure residual sag. The actuator saturates
  at forcerange; if gravity torque > forcerange, the joint sags.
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

def jadr(name):
    return int(np.asarray(m.joint(mj_name2id(m, "joint", name)).qposadr).item())

def mj_name2id(m, objtype, name):
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)

def aid(name):
    return mj_name2id(m, "actuator", name)

def kp_of(name):
    return float(np.asarray(m.actuator(aid(name)).gainprm)[0])

def forcerange_of(name):
    fr = np.asarray(m.actuator(aid(name)).forcerange, dtype=float)
    return float(fr[0]), float(fr[1])

def joint_type(name):
    t = int(np.asarray(m.joint(mj_name2id(m, "joint", name)).type).item())
    return "hinge" if t == 3 else "slide"

# --- grasp config x=0.280 (diagnostic scenario B) ---
cube_p = np.array([0.280, 0.02, 0.25])
grasp_target = cube_p.copy(); grasp_target[2] += JAW_EXTENSION
home_q = {}
for name in ARM_JOINTS:
    lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
    home_q[name] = 0.5 * (lo + hi)

q_sol, iters, err = inverse_kinematics(m, d, grasp_target, body_name="gripper",
                                       joint_names=ARM_JOINTS, max_iters=300)
print(f"grasp IK x=0.280: err={err:.2e} converged={err<1e-4}")
grasp_q = {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINTS)}

# ================= EXP 1: pure gravity torque via mj_inverse =================
for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
d.qvel[:] = 0.0
d.ctrl[:] = 0.0                      # no actuator command -> gravity only
mujoco.mj_forward(m, d)              # computes qacc from gravity
mujoco.mj_inverse(m, d)              # qfrc_inverse = generalized force for qacc
grav = d.qfrc_inverse.copy()
bias = d.qfrc_bias.copy()

print("\n===== EXP 1: pure gravity torque (mj_inverse, ctrl=0, qvel=0) =====")
print(f"{'joint':12s} {'type':7s} {'qfrc_inverse':>14s} {'units':8s} {'forcerange':>14s} {'ratio':>8s}")
print("-" * 70)
max_ratio = 0.0
max_name = ""
for name in ARM_JOINTS:
    qadr = jadr(name)
    g = float(grav[qadr])
    jt = joint_type(name)
    flo, fhi = forcerange_of(name)
    units = "N·m" if jt == "hinge" else "N"
    ratio = abs(g) / fhi
    if ratio > max_ratio:
        max_ratio = ratio; max_name = name
    print(f"{name:12s} {jt:7s} {g:+14.4f} {units:8s} [{flo:+.2f},{fhi:+.2f}]  {ratio:7.2f}x")
for jn in ["left_jaw", "right_jaw"]:
    qadr = jadr(jn)
    g = float(grav[qadr])
    jt = joint_type(jn)
    flo, fhi = forcerange_of(jn)
    units = "N·m" if jt == "hinge" else "N"
    ratio = abs(g) / fhi
    print(f"{jn:12s} {jt:7s} {g:+14.4f} {units:8s} [{flo:+.2f},{fhi:+.2f}]  {ratio:7.2f}x")
print(f"\nMAX gravity-torque/forcerange ratio = {max_ratio:.1f}x at {max_name}")
print(f"(>1.0 means gravity torque EXCEEDS actuator forcerange -> cannot hold position)")

# ================= EXP 2: steady-state sag with position control holding =================
for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
    d.ctrl[aid(name)] = float(val)     # command = grasp position (hold it)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
d.ctrl[aid("left_jaw")] = 0.0
d.ctrl[aid("right_jaw")] = 0.0
d.qvel[:] = 0.0
mujoco.mj_forward(m, d)
q_start = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}

for _ in range(1000):
    mujoco.mj_step(m, d)

q_end = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}
print("\n===== EXP 2: steady-state sag (ctrl=grasp config, 1000 steps) =====")
print(f"{'joint':12s} {'start':>10s} {'end':>10s} {'sag(rad)':>10s} {'sag(deg)':>10s} {'forcerange':>14s}")
max_sag = 0.0; max_sag_name = ""
for name in ARM_JOINTS:
    s = q_end[name] - q_start[name]
    flo, fhi = forcerange_of(name)
    if abs(s) > max_sag:
        max_sag = abs(s); max_sag_name = name
    print(f"{name:12s} {q_start[name]:+10.5f} {q_end[name]:+10.5f} "
          f"{s:+10.5f} {np.degrees(s):+10.3f} [{flo:+.2f},{fhi:+.2f}]")
print(f"\nmax sag = {max_sag*1000:.2f} mrad ({np.degrees(max_sag):.2f} deg) at {max_sag_name}")

# Steady-state error model: |ctrl - qpos| = |Tg|/kp (if not saturated); bounded by forcerange/kp if saturated
print("\n===== STEADY-STATE ERROR MODEL (Tg = kp * err; bounded by forcerange/kp) =====")
for name in ARM_JOINTS:
    qadr = jadr(name)
    Tg = abs(float(grav[qadr]))
    kp = kp_of(name)
    flo, fhi = forcerange_of(name)
    ideal_err = Tg / kp
    bounded_err = fhi / kp
    saturates = Tg >= fhi
    print(f"{name:12s} |Tg|={Tg:8.4f} kp={kp:8.2f} ideal_err={ideal_err*1000:8.2f} mm/rad "
          f"saturates={saturates} bounded_err(forcerange/kp)={bounded_err*1000:8.2f} mm/rad")
