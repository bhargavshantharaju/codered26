"""Test: Franka grasp+lift with direct finger qpos control + gravity comp + lift offset."""
import sys
import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")

SCENE = "robots/franka_panda/scene.xml"
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]
KP = {"joint1": 4500, "joint2": 4500, "joint3": 3500, "joint4": 3500,
      "joint5": 2000, "joint6": 2000, "joint7": 2000}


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


def close_fingers_gradual(m, d, n_steps=300):
    """Gradually close fingers by setting qpos, stepping physics between."""
    hold_arm(m, d)
    f1_adr = jadr(m, "finger_joint1")
    f2_adr = jadr(m, "finger_joint2")
    for i in range(n_steps):
        q = 0.04 * (1.0 - i / n_steps)
        d.qpos[f1_adr] = q
        d.qpos[f2_adr] = q
        for _ in range(3):
            mujoco.mj_step(m, d)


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


def compute_gravity_comp(m, d):
    qpos_save = d.qpos.copy()
    ctrl_save = d.ctrl.copy()
    for name in ARM_JOINTS:
        d.ctrl[aid(m, name)] = float(d.qpos[jadr(m, name)])
    d.qvel[:] = 0.0
    mujoco.mj_forward(m, d)
    g = d.qfrc_bias.copy()
    d.qpos[:] = qpos_save
    d.ctrl[:] = ctrl_save
    offsets = {}
    for name in ARM_JOINTS:
        Tg = float(g[jadr(m, name)])
        offsets[name] = Tg / KP[name]
    return offsets


# Main test
m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
ranges = joint_ranges(m)

cube_pos = np.array([0.60, 0.0, 0.25])
set_cube(m, d, cube_pos)
mujoco.mj_forward(m, d)
print(f"Cube at: {np.round(d.body(name2id(m, 'body', 'test_cube')).xpos, 4)}")

# Approach IK — pads at cube side-face center height
reset_to_home(m, d)
open_fingers(m, d)
hold_arm(m, d)

finger_mid = None
hand_target = None
target_mid = cube_pos + np.array([0.0, 0.0, 0.025])  # pads at cube center height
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
    print(f"  iter {it}: finger_mid={np.round(finger_mid, 4)} err={np.linalg.norm(target_mid - finger_mid):.5f}")
    if np.linalg.norm(target_mid - finger_mid) < 0.005:
        break

# Print pad positions
for gi in [69, 70, 77, 78]:
    gpos = d.geom(gi).xpos.copy()
    print(f"  geom[{gi}] pad at {np.round(gpos, 4)}")

cube_body = d.body(name2id(m, "body", "test_cube")).xpos.copy()
print(f"  Cube: {np.round(cube_body, 4)}, bottom_z={cube_body[2] - 0.0075:.4f}")

# Close fingers gradually
close_fingers_gradual(m, d, n_steps=300)
cnt = count_jaw_cube_contacts(m, d)
print(f"Contact count after grasp: {cnt}")

# Print pad positions after close
for gi in [69, 70, 77, 78]:
    gpos = d.geom(gi).xpos.copy()
    print(f"  geom[{gi}] pad after close at {np.round(gpos, 4)}")

cube_at_grasp = d.body(name2id(m, "body", "test_cube")).xpos.copy()
hand_at_grasp = d.body(name2id(m, "body", "hand")).xpos.copy()
print(f"Cube at grasp: {np.round(cube_at_grasp, 4)}")
print(f"Hand at grasp: {np.round(hand_at_grasp, 4)}")

if cnt == 0:
    print("NO CONTACT — trying lower grasp (pads at cube bottom)...")
    # Reset and try pads lower
    set_cube(m, d, cube_pos)
    mujoco.mj_forward(m, d)
    reset_to_home(m, d)
    open_fingers(m, d)
    hold_arm(m, d)

    target_mid = cube_pos + np.array([0.0, 0.0, 0.045])  # pads at cube bottom
    finger_mid = None
    hand_target = None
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
        if np.linalg.norm(target_mid - finger_mid) < 0.005:
            break

    close_fingers_gradual(m, d, n_steps=300)
    cnt = count_jaw_cube_contacts(m, d)
    print(f"Contact count (bottom grasp): {cnt}")
    cube_at_grasp = d.body(name2id(m, "body", "test_cube")).xpos.copy()
    hand_at_grasp = d.body(name2id(m, "body", "hand")).xpos.copy()
    print(f"Cube at grasp: {np.round(cube_at_grasp, 4)}")

# Gravity comp + lift
grav_offsets = compute_gravity_comp(m, d)
print(f"\nGravity comp offsets:")
for name in ARM_JOINTS:
    print(f"  {name}: {grav_offsets[name]:.6f}")

print(f"\n=== Attempting lift (gravity comp + joint2 lift offset) ===")
j2_adr = jadr(m, "joint2")
max_cube_z = cube_at_grasp[2]

for lift_offset in [0.05, 0.1, 0.2]:
    print(f"\n--- lift_offset = {lift_offset} rad ---")
    # Re-grasp each time
    close_fingers_gradual(m, d, n_steps=300)
    cube_at_grasp = d.body(name2id(m, "body", "test_cube")).xpos.copy()

    for step_i in range(1500):
        for name in ARM_JOINTS:
            d.ctrl[aid(m, name)] = float(d.qpos[jadr(m, name)]) + grav_offsets[name]
        d.ctrl[j2_adr] += lift_offset
        for _ in range(5):
            mujoco.mj_step(m, d)
        cz = d.body(name2id(m, "body", "test_cube")).xpos[2]
        max_cube_z = max(max_cube_z, cz)
        if cz - cube_at_grasp[2] >= 0.02:
            print(f"  CUBE LIFTED at offset {lift_offset}! Rise: {cz - cube_at_grasp[2]:.4f}m at step {step_i}")
            break
        if step_i % 500 == 0 and step_i > 0:
            print(f"  step {step_i}: cube_z={cz:.4f}")

    final_cz = d.body(name2id(m, "body", "test_cube")).xpos[2]
    print(f"  Final: cube_z {cube_at_grasp[2]:.4f} -> {final_cz:.4f} (rise={final_cz - cube_at_grasp[2]:.4f}m)")
