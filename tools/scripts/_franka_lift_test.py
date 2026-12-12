"""Minimal test: can Franka's arm lift the cube with direct qfrc_applied?

Tests whether applying upward torque to joint2 (shoulder_lift) can raise the
hand and lift the grasped cube. Reports joint positions at grasp to check for
joint-limit saturation.
"""
import sys
import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")

SCENE = "robots/franka_panda/scene.xml"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]


def name2id(m, objtype, name):
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)


def jadr(m, name):
    return int(np.asarray(m.joint(name2id(m, "joint", name)).qposadr).item())


def aid(m, name):
    actuator_name = "actuator" + name[len("joint"):] if name.startswith("joint") else name
    return name2id(m, "actuator", actuator_name)


def joint_ranges(m):
    out = {}
    for name in ARM_JOINTS + FINGER_JOINTS:
        r = np.asarray(m.joint(name2id(m, "joint", name)).range, dtype=float)
        out[name] = (float(r[0]), float(r[1]))
    return out


def reset_to_home(m, d):
    home = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04]
    for i, name in enumerate(ARM_JOINTS + FINGER_JOINTS):
        d.qpos[jadr(m, name)] = home[i]
    mujoco.mj_forward(m, d)


def set_joint_positions(m, d, positions):
    for name, value in positions.items():
        lo, hi = joint_ranges(m)[name]
        value = min(max(float(value), lo), hi)
        d.qpos[jadr(m, name)] = value
        d.ctrl[aid(m, name)] = value
    mujoco.mj_forward(m, d)


def hold_arm(m, d):
    for name in ARM_JOINTS:
        d.ctrl[aid(m, name)] = float(d.qpos[jadr(m, name)])


def open_fingers(m, d):
    d.ctrl[aid(m, "actuator8")] = 255.0
    for fj in FINGER_JOINTS:
        d.qpos[jadr(m, fj)] = 0.04
    mujoco.mj_forward(m, d)


def close_fingers_force(m, d, n_steps=500, force=200.0):
    f1_adr = jadr(m, "finger_joint1")
    f2_adr = jadr(m, "finger_joint2")
    hold_arm(m, d)
    for _ in range(n_steps):
        d.qfrc_applied[f1_adr] = -force
        d.qfrc_applied[f2_adr] = -force
        mujoco.mj_step(m, d)
    d.qfrc_applied[f1_adr] = 0.0
    d.qfrc_applied[f2_adr] = 0.0


def count_jaw_cube_contacts(m, d):
    cube_geom = name2id(m, "geom", "cube")
    finger_bodies = set(name2id(m, "body", b) for b in ["left_finger", "right_finger"])
    count = 0
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = int(c.geom[0]), int(c.geom[1])
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if (b1 in finger_bodies and g2 == cube_geom) or (b2 in finger_bodies and g1 == cube_geom):
            count += 1
    return count


def set_cube(m, d, pos):
    jid = name2id(m, "joint", "cube_joint")
    qadr = int(np.asarray(m.joint(jid).qposadr).item())
    d.qpos[qadr:qadr + 3] = np.asarray(pos, dtype=float)
    d.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    d.qvel[qadr:qadr + 6] = 0.0


def finger_midpoint(m, d):
    fpos = []
    for fj in FINGER_JOINTS:
        fbid = name2id(m, "body", "left_finger" if fj == "finger_joint1" else "right_finger")
        fpos.append(d.body(fbid).xpos.copy())
    return (fpos[0] + fpos[1]) / 2.0


def ik_position(m, d, target, body_name, joint_names, max_iters=300, tol=1e-4, damping=0.1,
                orient_axis=None, orient_target=None):
    bid = name2id(m, "body", body_name)
    jids = [name2id(m, "joint", n) for n in joint_names]
    qaddrs = [int(np.asarray(m.joint(j).qposadr).item()) for j in jids]
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    iterations = 0
    err = float("inf")
    for _ in range(max_iters):
        mujoco.mj_forward(m, d)
        current = d.body(bid).xpos
        error = np.asarray(target, dtype=float) - current
        pos_err = float(np.linalg.norm(error))
        err = pos_err
        if orient_axis is not None:
            w, x, y, z = d.body(bid).xquat
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ], dtype=float)
            cur_axis = R[:, orient_axis]
            ori_error = 0.5 * np.cross(cur_axis, np.asarray(orient_target, dtype=float))
            ori_err = float(np.linalg.norm(ori_error))
            err = pos_err + ori_err
            error = np.concatenate([error, ori_error])
        if err < tol:
            break
        mujoco.mj_jacBody(m, d, jacp, jacr, bid)
        jacp_sel = jacp[:, qaddrs]
        if orient_axis is not None:
            jac = np.vstack([jacp_sel, jacr[:, qaddrs]])
        else:
            jac = jacp_sel
        jj_t = jac @ jac.T
        lam2 = damping * damping
        step = jac.T @ np.linalg.solve(jj_t + lam2 * np.eye(jac.shape[0]), error)
        for i, name in enumerate(joint_names):
            lo, hi = joint_ranges(m)[name]
            new_val = float(d.qpos[qaddrs[i]] + step[i])
            new_val = min(max(new_val, lo), hi)
            d.qpos[qaddrs[i]] = new_val
        iterations += 1
    return np.array([d.qpos[a] for a in qaddrs]), iterations, err


# Main test
m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
ranges = joint_ranges(m)

print("=== Joint positions at home ===")
for name in ARM_JOINTS:
    print(f"  {name}: qpos={d.qpos[jadr(m, name)]:.4f}, range={ranges[name]}")

# Set cube at x=0.60, z=0.25
set_cube(m, d, [0.60, 0.0, 0.25])
mujoco.mj_forward(m, d)
cube_body = d.body(name2id(m, "body", "test_cube")).xpos.copy()
print(f"\nCube at: {np.round(cube_body, 4)}")

# Approach IK (pads at bottom edge, target_mid = cube_z + 0.025)
reset_to_home(m, d)
open_fingers(m, d)
hold_arm(m, d)

cube_pos = np.array([0.60, 0.0, 0.25])
finger_mid = None
hand_target = None
target_mid = cube_pos + np.array([0.0, 0.0, 0.025])
for it in range(4):
    if finger_mid is None:
        hand_target = cube_pos.copy()
        hand_target[2] += 0.0884
    else:
        err_vec = target_mid - finger_mid
        hand_target = hand_target + err_vec
    q_sol, iters, err = ik_position(m, d, hand_target, "hand", ARM_JOINTS,
                                     orient_axis=1, orient_target=[0.0, 1.0, 0.0])
    set_joint_positions(m, d, {n: float(q_sol[i]) for i, n in enumerate(ARM_JOINTS)})
    mujoco.mj_forward(m, d)
    finger_mid = finger_midpoint(m, d)
    print(f"  iter {it}: hand_target={np.round(hand_target, 4)} finger_mid={np.round(finger_mid, 4)} err={np.linalg.norm(target_mid - finger_mid):.5f}")
    if np.linalg.norm(target_mid - finger_mid) < 0.005:
        break

# Print joint positions
print(f"\n=== Joint positions at grasp ===")
for name in ARM_JOINTS:
    print(f"  {name}: qpos={d.qpos[jadr(m, name)]:.4f}, range={ranges[name]}")

# Close fingers
close_fingers_force(m, d, n_steps=500, force=200.0)
cnt = count_jaw_cube_contacts(m, d)
print(f"\nContact count after grasp: {cnt}")

cube_at_grasp = d.body(name2id(m, "body", "test_cube")).xpos.copy()
hand_at_grasp = d.body(name2id(m, "body", "hand")).xpos.copy()
print(f"Cube at grasp: {np.round(cube_at_grasp, 4)}")
print(f"Hand at grasp: {np.round(hand_at_grasp, 4)}")

# Now try to lift: apply upward qfrc to joint2, hold other joints
print("\n=== Attempting lift with qfrc_applied on joint2 ===")
j2_adr = jadr(m, "joint2")

max_cube_z = cube_at_grasp[2]
max_hand_z = hand_at_grasp[2]

for step_i in range(2000):
    hold_arm(m, d)
    # Strong upward on joint2
    d.ctrl[j2_adr] = float(d.qpos[j2_adr]) + 1.0  # 1.0 rad offset
    d.qfrc_applied[j2_adr] = 80.0  # near max torque
    for _ in range(5):
        mujoco.mj_step(m, d)
    cz = d.body(name2id(m, "body", "test_cube")).xpos[2]
    hz = d.body(name2id(m, "body", "hand")).xpos[2]
    max_cube_z = max(max_cube_z, cz)
    max_hand_z = max(max_hand_z, hz)
    if step_i % 200 == 0:
        print(f"  step {step_i}: cube_z={cz:.4f} hand_z={hz:.4f}")
    if cz - cube_at_grasp[2] >= 0.02:
        print(f"  CUBE LIFTED! Rise: {cz - cube_at_grasp[2]:.4f}m")
        break

print(f"\nResult: cube_z {cube_at_grasp[2]:.4f} -> {max_cube_z:.4f} (rise={max_cube_z - cube_at_grasp[2]:.4f}m)")
print(f"Result: hand_z {hand_at_grasp[2]:.4f} -> {max_hand_z:.4f} (move={max_hand_z - hand_at_grasp[2]:.4f}m)")
