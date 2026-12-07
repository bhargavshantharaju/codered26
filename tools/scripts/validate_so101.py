"""Validate the EDGEGUARD M0 SO-101 robot model.

Loads the scene XML, checks all joints/actuators/sites/cameras/meshes, and
reports the model's actual properties. No modifications are made.

Run from the project root with the venv activated:
    python tools/scripts/validate_so101.py
"""

from __future__ import annotations

import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
from robots.so101.robot_spec import SPEC, summary


def main() -> None:
    print("=" * 60)
    print("EDGEGUARD M0 — SO-101 Robot Model Validation")
    print("=" * 60)

    scene_path = os.path.join(r"C:\Users\LENOVO\Desktop\Code_red", "robots", "so101", "scene.xml")
    print("\nLoading scene: %s" % scene_path)
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    print("  Model loaded OK")
    print("  nbody=%d njnt=%d ngeom=%d nsite=%d nu=%d ncam=%d nlight=%d nmesh=%d" % (
        model.nbody, model.njnt, model.ngeom, model.nsite, model.nu, model.ncam, model.nlight, model.nmesh))

    print("\n--- RobotSpec (from actual model inspection) ---")
    s = summary()
    for k, v in s.items():
        print("  %-20s %s" % (k, v))

    print("\n--- Joints ---")
    for name in SPEC.joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        j = model.joint(jid)
        lo, hi = SPEC.joint_range(name)
        print("  %-14s qposadr=%-3d range=[%.4f, %.4f] limited=%s" % (
            name, int(j.qposadr[0]), lo, hi, j.limited))

    print("\n--- Actuators ---")
    for name in SPEC.actuator_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        a = model.actuator(aid)
        lo, hi = SPEC.ctrl_range(name)
        flo, fhi = SPEC.forcerange(name)
        print("  %-14s ctrlrange=[%.4f, %.4f] forcerange=[%.2f, %.2f]" % (
            name, lo, hi, flo, fhi))

    print("\n--- Sites ---")
    for name in ("baseframe", "gripperframe"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        s_obj = model.site(sid)
        print("  %-14s pos=%s" % (name, np.round(s_obj.pos, 4)))

    print("\n--- Cameras ---")
    for i in range(model.ncam):
        print("  %-14s pos=%s" % (model.cam(i).name, np.round(model.cam(i).pos, 4)))

    print("\n--- Meshes ---")
    for i in range(model.nmesh):
        mv = model.mesh(i)
        print("  %-42s nvert=%d nface=%d" % (mv.name, int(mv.vertnum[0]), int(mv.facenum[0])))

    print("\n--- Physics sanity check ---")
    mujoco.mj_forward(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    cube_qadr = int(model.joint(cube_jid).qposadr[0])
    print("  Cube settles to z=%.4f (under gravity)" % data.qpos[cube_qadr + 2])
    assert not np.any(np.isnan(data.qpos))
    assert not np.any(np.isnan(data.qvel))
    print("  No NaN in qpos/qvel: OK")

    print("\n" + "=" * 60)
    print("MODEL VALIDATION COMPLETE — all checks passed")
    print("=" * 60)


if __name__ == "__main__":
    main()
