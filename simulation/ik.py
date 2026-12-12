"""EDGEGUARD Phase 5 — Orientation-constrained damped least-squares IK for MuJoCo.

Damped least-squares IK using mj_jacBody with optional orientation constraint
on a single body axis. Used by the grasp planner to compute arm joint targets
that place the gripper pads below the cube bottom face for a power grasp.

No model files are modified. Pure math + MuJoCo API calls.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import mujoco
import numpy as np


def name2id(m, objtype: str, name: str) -> int:
    """Look up a MuJoCo object id by type and name."""
    return mujoco.mj_name2id(m, getattr(mujoco.mjtObj, "mjOBJ_" + objtype.upper()), name)


def jadr(m, name: str) -> int:
    """Return the qpos address of a joint by name."""
    return int(np.asarray(m.joint(name2id(m, "joint", name)).qposadr).item())


def ik_position(
    m,
    d,
    target: np.ndarray,
    body_name: str,
    joint_names: list[str],
    *,
    max_iters: int = 300,
    tol: float = 1e-4,
    damping: float = 0.1,
    orient_axis: Optional[int] = None,
    orient_target: Optional[np.ndarray] = None,
    joint_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, int, float]:
    """Damped least-squares IK: move body_name to target position.

    If orient_axis and orient_target are given, also orient the body's local
    axis (orient_axis index into the body's rotation matrix columns) to align
    with orient_target in world space. This is used to keep the gripper jaws
    horizontal (e.g. finger axis pointing up) so the pads can slide under the
    cube bottom face.

    Returns (joint_positions, iterations, final_error).
    """
    bid = name2id(m, "body", body_name)
    jids = [name2id(m, "joint", n) for n in joint_names]
    qaddrs = [int(np.asarray(m.joint(jid).qposadr).item()) for jid in jids]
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
            if joint_ranges is not None and name in joint_ranges:
                lo, hi = joint_ranges[name]
            else:
                lo, hi = float("-inf"), float("inf")
            new_val = float(d.qpos[qaddrs[i]] + step[i])
            new_val = min(max(new_val, lo), hi)
            d.qpos[qaddrs[i]] = new_val

        iterations += 1

    return np.array([d.qpos[a] for a in qaddrs]), iterations, err


def rotation_matrix_from_quat(w: float, x: float, y: float, z: float) -> np.ndarray:
    """Rotation matrix (3x3) from quaternion (wxyz), active rotation."""
    n = float(w * w + x * x + y * y + z * z)
    if n == 0.0:
        return np.eye(3)
    s = 2.0 / n
    xs, ys, zs = x * s, y * s, z * s
    wx, wy, wz = w * xs, w * ys, w * zs
    xx, xy, xz = x * xs, x * ys, x * zs
    yy, yz, zz = y * ys, y * zs, z * zs
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ], dtype=float)


def body_axis_in_world(d, body_name: str, axis_index: int, m) -> np.ndarray:
    """Return the world-space direction of a body's local axis (column index)."""
    bid = name2id(m, "body", body_name)
    w, x, y, z = d.body(bid).xquat
    R = rotation_matrix_from_quat(w, x, y, z)
    return R[:, axis_index]
