"""Ground-truth inspection of the compiled parallel-jaw MuJoCo model.

One-off diagnostic: dumps joint/actuator/site/body/geom structs directly from
the compiled model so the U0.5 audit can verify units, actuator mappings, and
frame transforms against the actual model rather than against RobotSpec values.

Read-only: does not modify any model, physics parameter, or report.
"""
from __future__ import annotations

import mujoco
import numpy as np

SCENE = "robots/so101/parallel_jaw_scene.xml"

m = mujoco.MjModel.from_xml_path(SCENE)
d = mujoco.MjData(m)

print("=== MODEL GROUND TRUTH ===")
print("nv:", m.nv, "nu:", m.nu, "njnt:", m.njnt, "nbody:", m.nbody, "nsite:", m.nsite)
print()

print("--- Joints: name, type, range, qposadr ---")
for jn in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "left_jaw", "right_jaw"]:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    j = m.joint(jid)
    jtype = int(np.asarray(j.type).item())
    jrng = np.asarray(j.range, dtype=float)
    jqadr = int(np.asarray(j.qposadr).item())
    jaxis = np.asarray(j.axis, dtype=float)
    print(f"{jn:14s} type={jtype} range={np.round(jrng, 4)} qposadr={jqadr} axis={np.round(jaxis, 2)}")
print()

print("--- Arm actuators: name, forcerange, gainprm(kp), biasprm(kv), gear, jointid, trnid ---")
for jn in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "left_jaw", "right_jaw"]:
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
    a = m.actuator(aid)
    fr = np.asarray(a.forcerange, dtype=float)
    gp = np.asarray(a.gainprm, dtype=float)
    bp = np.asarray(a.biasprm, dtype=float)
    gear = np.asarray(a.gear, dtype=float)
    print(f"{jn:14s} gaintype={int(np.asarray(a.gaintype).item())} dyntype={int(np.asarray(a.dyntype).item())} forcerange={np.round(fr, 4)}")
    print(f"{'':16s} gainprm={np.round(gp, 4)} biasprm={np.round(bp, 4)} gear={np.round(gear, 4)} trnid={np.asarray(a.trnid)}")
print()

print("--- Sites: name, body, local_pos ---")
for sn in ["gripperframe", "baseframe"]:
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, sn)
    s = m.site(sid)
    bid = int(s.bodyid[0])
    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
    print(f"{sn:14s} body={bname:12s} local_pos={np.round(s.pos, 6)}")
print()

print("--- Jaw/gripper bodies: id, mass, pos, quat ---")
for jn in ["left_jaw", "right_jaw", "gripper", "wrist"]:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, jn)
    print(f"body {jn:10s} id={bid} mass={m.body_mass[bid]:.4f} pos={np.round(m.body_pos[bid], 4)} quat={np.round(m.body_quat[bid], 4)}")
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] == bid:
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom{gid}"
            print(f"   geom {gname:14s} type={int(m.geom_type[gid])} size={np.round(m.geom_size[gid], 4)} pos={np.round(m.geom_pos[gid], 4)} contype={int(m.geom_contype[gid])} conaffinity={int(m.geom_conaffinity[gid])}")
print()

print("--- gravity:", np.round(m.opt.gravity, 3), " timestep:", m.opt.timestep)
print("--- body tree (name: parent, pos, quat) ---")
for bid in range(m.nbody):
    bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
    pid = int(m.body_parentid[bid])
    pname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, pid) if pid >= 0 else "world"
    print(f"  {bname:14s} parent={pname:14s} pos={np.round(m.body_pos[bid], 4)} quat={np.round(m.body_quat[bid], 4)}")
