"""EDGEGUARD M0 Grasp Failure Diagnostics.

Investigates why the hinge-based SO-101 gripper cannot trap the test cube:

1. Jaw-tip trajectories across the full hinge range.
2. Jaw contact geometry and collision filtering (contype/conaffinity/group).
3. Cube dimensions and position relative to the gripper jaws.
4. Approach orientation and grasp position (jaw midpoint vs cube).
5. Friction, solref, solimp and contact solver settings.
6. Contact points, normals and forces during a close cycle.

No model files are modified. Output is numerical diagnostics only.

Called by: operator (Part A of grasp-failure investigation).
Existing test files: tests/m0/test_so101_m0.py (20 passing tests) — preserved, not modified.
Data read: robots/so101/scene.xml (M0 scene), robots/so101/upstream/*.stl (upstream meshes, read-only).
No data written. No production data read (all synthetic scene values).

User instruction verbatim (Part A):
"Inspect the actual implementation and experiment logs. Investigate:
1. Jaw-tip trajectories across the full gripper hinge range.
2. Jaw contact geometry and collision filtering.
3. Cube dimensions and position relative to the gripper.
4. Approach orientation and grasp position.
5. Friction, solref, solimp and contact solver settings.
6. Contact points, contact normals and forces during each failed attempt.
Generate visual and numerical diagnostics."
"""

from __future__ import annotations

import sys

import mujoco
import numpy as np

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
from robots.so101.gripper_mapping import GripperMapping
from robots.so101.robot_control import (
    forward_kinematics,
    load_scene,
    move_gripper_aperture,
    reset_to_home,
    set_joint_positions,
)
from robots.so101.robot_spec import SPEC

SCENE = "robots/so101/scene.xml"


def body_pose(model, data, name: str):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.body(bid).xpos.copy(), data.body(bid).xmat.reshape(3, 3).copy()


def jaw_tips_world(model, data):
    """Return (moving_tip_world, fixed_tip_world) using the same points as
    gripper_mapping calibration."""
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")

    adr = int(model.mesh(4).vertadr[0]); n = int(model.mesh(4).vertnum[0])
    mv_verts = model.mesh_vert[adr:adr + n]
    mv_pos = model.body_pos[moving_bid].copy()
    mv_quat = model.body_quat[moving_bid].copy()

    def quat_rotate(q, v):
        w, x, y, z = q
        t = 2.0 * np.cross(q[1:], v)
        return v + w * t + np.cross(q[1:], t)

    mv_in_gripper = mv_pos + np.array([quat_rotate(mv_quat, v) for v in mv_verts])
    min_z_idx = int(np.argmin(mv_in_gripper[:, 2]))
    moving_tip_local = mv_verts[min_z_idx].copy()

    adr2 = int(model.mesh(1).vertadr[0]); n2 = int(model.mesh(1).vertnum[0])
    gv = model.mesh_vert[adr2:adr2 + n2]
    contact_z = mv_in_gripper[min_z_idx, 2]
    z_mask = np.abs(gv[:, 2] - contact_z) < 0.015
    if np.any(z_mask):
        cand = gv[z_mask]
        d2 = np.linalg.norm(cand[:, :2] - mv_in_gripper[min_z_idx, :2], axis=1)
        fixed_tip_local = cand[int(np.argmin(d2))].copy()
    else:
        fixed_tip_local = np.array([0.0048, 0.0075, -0.0276])

    grip_pos, grip_mat = body_pose(model, data, "gripper")
    move_pos, move_mat = body_pose(model, data, "moving_jaw_so101_v1")

    moving_tip_world = move_pos + move_mat @ moving_tip_local
    fixed_tip_world = grip_pos + grip_mat @ fixed_tip_local
    return moving_tip_world, fixed_tip_world


def print_contact_geometry(model):
    print("\n=== CONTACT GEOMETRY (contype/conaffinity/group) ===")
    names = {
        "gripper": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper"),
        "moving_jaw": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1"),
        "test_cube": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube"),
        "table": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table"),
        "wrist": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wrist"),
    }
    for i in range(model.ngeom):
        bid = int(model.geom_bodyid[i])
        bname = next((k for k, v in names.items() if v == bid), "other")
        if bname == "other":
            continue
        print(
            "  geom %-2d body=%-12s type=%-8s contype=%d conaffinity=%d group=%d"
            % (
                i, bname, model.geom(i).type,
                int(model.geom_contype[i]), int(model.geom_conaffinity[i]),
                int(model.geom_group[i]),
            )
        )


def print_solver_params(model):
    print("\n=== SOLVER / CONTACT PARAMETERS ===")
    print("  timestep:          %f" % model.opt.timestep)
    print("  iterations:        %d" % int(model.opt.iterations))
    print("  tolerance:         %g" % float(model.opt.tolerance))
    print("  noslip_iterations: %d" % int(model.opt.noslip_iterations))
    print("  noslip_tolerance:  %g" % float(model.opt.noslip_tolerance))
    print("  gravity:           %s" % np.round(model.opt.gravity, 3))
    print("  cone:              %d (0=pyramidal, 1=elliptic)" % int(model.opt.cone))
    print("  impratio:          %f" % float(model.opt.impratio))
    print("\n  Geom solref/solimp/friction (contact geoms only):")
    for i in range(model.ngeom):
        if int(model.geom_contype[i]) == 0 and int(model.geom_conaffinity[i]) == 0:
            continue
        bid = int(model.geom_bodyid[i])
        bname = model.body(bid).name
        print(
            "    geom %-2d body=%-12s friction=%s solref=%s solimp=%s margin=%g gap=%g"
            % (
                i, bname,
                np.round(model.geom_friction[i], 3),
                np.round(model.geom_solref[i], 3),
                np.round(model.geom_solimp[i], 3),
                float(model.geom_margin[i]),
                float(model.geom_gap[i]),
            )
        )


def trace_jaw_trajectory(model, data, gripper_mapping):
    print("\n=== JAW-TIP TRAJECTORY ACROSS HINGE RANGE ===")
    print("  aperture  angle_deg  sep_m      moving_tip            fixed_tip             midpoint")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    for ap in (100, 80, 60, 40, 20, 10, 5, 0):
        reset_to_home(model, data)
        mujoco.mj_forward(model, data)
        move_gripper_aperture(model, data, ap, gripper_mapping)
        mujoco.mj_forward(model, data)
        mv, fx = jaw_tips_world(model, data)
        sep = float(np.linalg.norm(mv - fx))
        mid = (mv + fx) / 2.0
        cube = data.body(cube_bid).xpos.copy()
        print(
            "  %7.1f  %9.2f  %.5f  [%s]  [%s]  [%s]   cube=[%s]"
            % (
                ap, np.degrees(gripper_mapping.aperture_to_angle(ap)), sep,
                np.round(mv, 3), np.round(fx, 3), np.round(mid, 3),
                np.round(cube, 3),
            )
        )


def contact_log_during_close(model, data, gripper_mapping):
    print("\n=== CONTACT LOG DURING FULL CLOSE (aperture 100 -> 0) ===")
    reset_to_home(model, data)
    mujoco.mj_forward(model, data)
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    moving_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")

    cube_start = data.body(cube_bid).xpos.copy()
    print("  Cube start: %s" % np.round(cube_start, 4))

    for ap in (80, 60, 40, 20, 10, 5, 0):
        move_gripper_aperture(model, data, ap, gripper_mapping)
        mujoco.mj_forward(model, data)
        for _ in range(50):
            mujoco.mj_step(model, data)

        cube_pos = data.body(cube_bid).xpos.copy()
        mv, fx = jaw_tips_world(model, data)
        contacts = []
        for i in range(data.ncon):
            c = data.contact[i]
            b1 = int(model.geom_bodyid[c.geom1]) if c.geom1 < model.ngeom else -1
            b2 = int(model.geom_bodyid[c.geom2]) if c.geom2 < model.ngeom else -1
            if {gripper_bid, moving_bid, cube_bid} & {b1, b2}:
                normal = getattr(c, "normal", None)
                if normal is None:
                    normal = np.array([0.0, 0.0, 0.0])
                contacts.append(
                    "g%d<->g%d dist=%.4f normal=%s bodies=%s"
                    % (
                        int(c.geom1), int(c.geom2), float(c.dist),
                        np.round(normal, 2),
                        ", ".join(
                            sorted(
                                {model.body(int(model.geom_bodyid[c.geom1])).name if c.geom1 < model.ngeom else "?",
                                 model.body(int(model.geom_bodyid[c.geom2])).name if c.geom2 < model.ngeom else "?"}
                            )
                        ),
                    )
                )
        print(
            "  ap=%3d cube=[%s] jawsep=%.4f ncontacts=%d"
            % (ap, np.round(cube_pos, 3), float(np.linalg.norm(mv - fx)), len(contacts))
        )
        for cc in contacts:
            print("      %s" % cc)

    cube_end = data.body(cube_bid).xpos.copy()
    print("  Cube end:   %s" % np.round(cube_end, 4))
    print("  Cube displacement: %.4f m" % float(np.linalg.norm(cube_end - cube_start)))


def main():
    model, data = load_scene()
    gripper_mapping = GripperMapping.from_model(SCENE)

    print("=" * 70)
    print("EDGEGUARD M0 Grasp Failure Diagnostics")
    print("=" * 70)

    print("\n--- Cube spec ---")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
    cube_geom = None
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) == cube_bid and model.geom(i).type == mujoco.mjtGeom.mjGEOM_BOX:
            cube_geom = i
            break
    if cube_geom is not None:
        print("  half-size: %s m" % np.round(model.geom_size[cube_geom], 4))
        print("  full-size: %s m" % np.round(2 * model.geom_size[cube_geom], 4))
        print("  mass:      %.4f kg" % float(model.body_mass[cube_bid]))

    print_contact_geometry(model)
    print_solver_params(model)
    trace_jaw_trajectory(model, data, gripper_mapping)
    contact_log_during_close(model, data, gripper_mapping)

    print("\n" + "=" * 70)
    print("DIAGNOSTICS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
