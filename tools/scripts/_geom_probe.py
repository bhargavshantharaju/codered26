"""Geometry probe: where are the finger pads relative to hand and cube?"""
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


m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

# List all bodies
print("=== BODIES ===")
for i in range(m.nbody):
    print(f"  body[{i}] {m.body(i).name} pos={np.round(m.body(i).pos,4)}")

print("\n=== GEOMS ===")
for i in range(m.ngeom):
    print(f"  geom[{i}] {m.geom(i).name} type={m.geom(i).type} body={m.geom_bodyid[i]} "
          f"size={np.round(m.geom_size[i],4)} contype={m.geom_contype[i]} conaffinity={m.geom_conaffinity[i]}")

print("\n=== JOINTS ===")
for i in range(m.njnt):
    j = m.joint(i)
    print(f"  joint[{i}] {j.name} type={j.type} qposadr={j.qposadr} range={np.round(j.range,4)}")

print("\n=== ACTUATORS ===")
for i in range(m.nu):
    a = m.actuator(i)
    print(f"  actuator[{i}] {a.name} forcerange={np.round(a.forcerange,2)} gainprm={np.round(a.gainprm,2)}")

# Home position
d.qpos[:] = 0
mujoco.mj_forward(m, d)
print("\n=== HOME: finger pad positions ===")
for bname in ["left_finger", "right_finger", "hand"]:
    bid = name2id(m, "body", bname)
    print(f"  {bname} at {np.round(d.body(bid).xpos, 4)}")

# Print finger joint positions
for fj in FINGER_JOINTS:
    jid = name2id(m, "joint", fj)
    qadr = int(np.asarray(m.joint(jid).qposadr).item())
    print(f"  {fj} qpos={d.qpos[qadr]:.4f}")

# Cube position
cube_bid = name2id(m, "body", "test_cube")
print(f"\n  test_cube at {np.round(d.body(cube_bid).xpos, 4)}")
