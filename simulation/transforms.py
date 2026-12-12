"""EDGEGUARD M1 — transform conventions.

Central place for pose/matrix conventions shared across simulation, planner,
and safety. All code should use these functions rather than ad-hoc conversions
so that frames stay consistent between SO-101 (reference) and any gripper
variant.

Conventions:
  * Lengths: metres (m). Angles: radians (rad).
  * Positions are column vectors (3,).
  * Quaternions are wxyz (scalar-first), matching MuJoCo's convention.
  * Rotation matrices are 3x3, column-major (MuJoCo xmat layout).
  * World frame: MuJoCo worldbody origin; +Z up, gravity (0,0,-9.81).
  * Gripper frame: the ``gripper`` body origin; the ``gripperframe`` site is
    the end-effector frame offset from it (see robot_spec.end_effector_site).
  * Body-local points are transformed to world via forward kinematics
    (data.body(bid).xpos/xmat); never assume identity parent transforms.

No model files are modified.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions (wxyz). Returns q1 * q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector v (3,) by quaternion q (wxyz). Returns rotated vector."""
    w, x, y, z = q
    t = 2.0 * np.cross(q[1:], v)
    return v + w * t + np.cross(q[1:], t)


def quat_inverse(q: np.ndarray) -> np.ndarray:
    """Inverse of a unit quaternion (wxyz)."""
    q = np.asarray(q, dtype=float)
    norm_sq = float(np.dot(q, q))
    if norm_sq == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.array([q[0], -q[1], -q[2], -q[3]]) / norm_sq


def mat_from_quat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix (3x3) from quaternion (wxyz), active rotation."""
    w, x, y, z = q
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


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    """Quaternion (wxyz) from rotation matrix (3x3)."""
    m = np.asarray(R, dtype=float)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def pose_from_body(xpos: np.ndarray, xmat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (position, quat_wxyz) from MuJoCo body xpos/xmat."""
    pos = np.asarray(xpos, dtype=float).copy()
    quat = quat_from_mat(np.asarray(xmat, dtype=float).reshape(3, 3))
    return pos, quat


def local_to_world(body_pos: np.ndarray, body_quat: np.ndarray, local_point: np.ndarray) -> np.ndarray:
    """Transform a body-local point to world coordinates."""
    return np.asarray(body_pos, dtype=float) + quat_rotate(np.asarray(body_quat, dtype=float), np.asarray(local_point, dtype=float))


__all__ = [
    "quat_mul",
    "quat_rotate",
    "quat_inverse",
    "mat_from_quat",
    "quat_from_mat",
    "pose_from_body",
    "local_to_world",
]
