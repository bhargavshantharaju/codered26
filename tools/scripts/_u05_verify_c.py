"""U0.5 gravity-torque cross-check at the diagnostic's exact scenario (x=0.280).

Read-only. Reproduces blocker_diagnostics Q4 scenario B (arm + cube, jaws closed
on cube, x=0.280) and computes the gravity torque the arm must hold via the
position-actuator steady-state relation: Tg = kp * steady_state_error.

Reports in N·m (hinge joints) / N (slide joints) — correcting the diagnostic's
mislabeled "N".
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
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(m.joint(jid).qposadr[0])

def aid(name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

def kp_of(name):
    a = m.actuator(aid(name))
    return float(np.asarray(a.gainprm)[0])

def forcerange_of(name):
    a = m.actuator(aid(name))
    fr = np.asarray(a.forcerange, dtype=float)
    return float(fr[0]), float(fr[1])

# --- diagnostic Q4 scenario B: x=0.280, grasp config, jaws closed on cube ---
cube_p = np.array([0.280, 0.02, 0.25])
grasp_target = cube_p.copy(); grasp_target[2] += JAW_EXTENSION
home_q = {}
for name in ARM_JOINTS:
    lo, hi = PARALLEL_JAW_SPEC.joint_range(name)
    home_q[name] = 0.5 * (lo + hi)

q_sol, iters, err = inverse_kinematics(m, d, grasp_target, body_name="gripper",
                                       joint_names=ARM_JOINTS, max_iters=300)
print(f"grasp IK (x=0.280): err={err:.2e} converged={err<1e-4}")
grasp_q = {name: float(q_sol[i]) for i, name in enumerate(ARM_JOINTS)}

for name, val in grasp_q.items():
    d.qpos[jadr(name)] = float(val)
d.qpos[jadr("left_jaw")] = 0.0
d.qpos[jadr("right_jaw")] = 0.0
d.qvel[:] = 0.0
mujoco.mj_forward(m, d)

q_cmd = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}
print(f"commanded grasp joints: {{ {', '.join(f'{k}={v:+.4f}' for k,v in q_cmd.items())} }}")

# Step under gravity until steady state (2 seconds = 1000 steps)
for _ in range(1000):
    mujoco.mj_step(m, d)

q_end = {name: float(d.qpos[jadr(name)]) for name in ARM_JOINTS}
print("\n--- steady-state error (sag) and implied gravity torque Tg = kp * |sag| ---")
print(f"{'joint':12s} {'kp':>8s} {'sag(rad)':>10s} {'sag(deg)':>9s} {'Tg=kp*sag':>10s} {'forcerange':>12s} {'saturates':>10s}")
for name in ARM_JOINTS:
    sag = q_end[name] - q_cmd[name]
    kp = kp_of(name)
    flo, fhi = forcerange_of(name)
    Tg = kp * abs(sag)
    saturates = abs(Tg) >= fhi - 1e-9
    print(f"{name:12s} {kp:8.2f} {sag:+10.5f} {np.degrees(sag):+9.3f} "
          f"{Tg:+10.3f} [{flo:+.2f},{fhi:+.2f}] {str(saturates):>10s}")
max_tg = max(kp_of(n)*abs(q_end[n]-q_cmd[n]) for n in ARM_JOINTS)
mt = max(ARM_JOINTS, key=lambda n: kp_of(n)*abs(q_end[n]-q_cmd[n]))
print(f"\nmax implied gravity torque = {max_tg:.3f} N·m at {mt}")
print(f"arm actuator forcerange = ±3.35 N·m  => saturation factor {max_tg/3.35:.1f}x")
print()
print("NOTE: hinge-joint gravity torque is in N·m, not N. The diagnostic's "
      "155.34 figure should be read as 155.34 N·m (shoulder_pan, scenario B).")
