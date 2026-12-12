"""Clean pure-gravity-torque measurement (zero actuator force).

Method: qpos=grasp config, qvel=0, ctrl=qpos  => position actuator force = kp*(ctrl-qpos) - kv*qvel = 0.
Then mj_forward -> qacc from gravity alone. d.qfrc_bias at qvel=0 = G(q) = pure gravity torque.
Cross-check with mj_inverse (should equal qfrc_bias).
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

def aid(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

def muJoco_name2id(m, objtype, name):
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)

def jadr(name):
    return int(np.asarray(m.joint(muJoco_name2id(m, "joint", name)).qposadr).item())
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)

def kp_of(name):
    return float(np.asarray(m.actuator(aid(name)).gainprm)[0])

def forcerange_of(name):
    fr = np.asarray(m.actuator(aid(name)).forcerange, dtype=float)
    return float(fr[0]), float(fr[1])

# grasp config x=0.280
cube_p = np.array([0.280, 0.02, 0.25])
grasp_target = cube_p.copy(); grasp_target[2] += JAW_EXTENSION
home_q = {}
for name in ARM_JOINTS:
    lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
    home_q[name] = 0.5 * (lo + hi)

q_sol, iters, err = inverse_kinematics(m, d, grasp_target, body_name="gripper",
                                       joint_names=ARM_JOINTS, max_iters=300)
grasp_q = {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINTS)}

# Set config, zero velocity, ctrl=qpos (zero actuator force)
for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
    d.ctrl[aid(name)] = float(val)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
d.ctrl[aid("left_jaw")] = 0.0
d.ctrl[aid("right_jaw")] = 0.0
d.qvel[:] = 0.0
mujoco.mj_forward(m, d)          # qacc from gravity only (actuator force = 0)
mujoco.mj_inverse(m, d)          # qfrc_inverse should == qfrc_bias == G(q)
grav_bias = d.qfrc_bias.copy()
grav_inv = d.qfrc_inverse.copy()

print("===== PURE GRAVITY TORQUE G(q) at grasp config (x=0.280) =====")
print("(ctrl=qpos => zero actuator force; qfrc_bias @ qvel=0 = gravity only)")
print(f"{'joint':12s} {'type':7s} {'qfrc_bias':>12s} {'qfrc_inverse':>14s} {'units':6s} {'forcerange':>14s} {'ratio_to_fr':>10s}")
print("-" * 80)
max_ratio = 0.0; max_name = ""
for name in ARM_JOINTS:
    qadr = jadr(name)
    gb = float(grav_bias[qadr]); gi = float(grav_inv[qadr])
    jt = "hinge" if int(np.asarray(m.joint(muJoco_name2id(m, "joint", name)).type).item()) == 3 else "slide"
    flo, fhi = forcerange_of(name)
    units = "N·m" if jt == "hinge" else "N"
    ratio = abs(gb) / fhi if fhi > 0 else 0.0
    if ratio > max_ratio:
        max_ratio = ratio; max_name = name
    print(f"{name:12s} {jt:7s} {gb:+12.4f} {gi:+14.4f} {units:6s} [{flo:+.2f},{fhi:+.2f}]  {ratio:9.2f}x")
for jn in ["left_jaw", "right_jaw"]:
    qadr = jadr(jn)
    gb = float(grav_bias[qadr]); gi = float(grav_inv[qadr])
    jt = "slide"
    flo, fhi = forcerange_of(jn)
    units = "N"
    ratio = abs(gb) / fhi if fhi > 0 else 0.0
    print(f"{jn:12s} {jt:7s} {gb:+12.4f} {gi:+14.4f} {units:6s} [{flo:+.2f},{fhi:+.2f}]  {ratio:9.2f}x")
print(f"\nMAX gravity-torque/forcerange ratio = {max_ratio:.2f}x at {max_name}")
print(f"=> actuator {'CANNOT' if max_ratio > 1 else 'can'} hold position against gravity at this config")
print()
print("Steady-state hold error model: |ctrl - qpos| = |Tg|/kp (if not saturated);")
print("bounded by forcerange/kp = {:.6f} rad = {:.3f} deg when saturated.".format(
    3.35/998.22, np.degrees(3.35/998.22)))
