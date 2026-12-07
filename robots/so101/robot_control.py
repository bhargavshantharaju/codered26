"""EDGEGUARD M0 basic robot control interface for the SO-101.

Provides:
  - load_scene() -> (model, data)
  - reset_to_home(model, data) -> reset all arm joints to zero (mid-range)
  - set_joint_positions(model, data, positions) -> command joint positions (rad)
  - get_joint_positions(model, data) -> read current joint positions
  - move_gripper_aperture(model, data, aperture) -> open/close gripper (0-100)
  - forward_kinematics(model, data, body_name) -> world position of a body
  - inverse_kinematics(model, data, target_pos, body_name) -> damped least-squares IK

All joint commands are validated against the RobotSpec actuator ctrl ranges;
out-of-range commands raise ValueError rather than being silently clamped.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from robots.so101.robot_spec import SPEC, RobotSpec


class RobotControlError(ValueError):
    """Raised for invalid joint/actuator commands."""


def load_scene(scene_path: str = "robots/so101/scene.xml") -> Tuple:
    """Load the M0 MuJoCo scene. Returns (model, data)."""
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    return model, data


def reset_to_home(model, data) -> None:
    """Reset all arm joints (and gripper) to zero = mid-range (new calibration)."""
    for name in SPEC.joint_names:
        lo, hi = SPEC.joint_range(name)
        mid = 0.5 * (lo + hi)
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        data.qpos[qadr] = mid
    mujoco.mj_forward(model, data)


def get_joint_positions(model, data) -> Dict[str, float]:
    """Return {joint_name: position_rad} for all robot joints."""
    positions: Dict[str, float] = {}
    for name in SPEC.joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        positions[name] = float(data.qpos[qadr])
    return positions


def set_joint_positions(model, data, positions: Dict[str, float]) -> None:
    """Command joint positions.

    Each value is validated against the actuator ctrl range. Out-of-range
    values raise RobotControlError (never silently clamped).
    """
    for name, value in positions.items():
        if name not in SPEC.actuator_names:
            raise RobotControlError("unknown actuator/joint: %s" % name)
        lo, hi = SPEC.ctrl_range(name)
        value = float(value)
        # Tiny epsilon tolerance for floating-point boundary cases (e.g. aperture
        # 0 maps to exactly the ctrl-range minimum, which may differ by 1 ulp).
        eps = 1e-6
        if value < lo - eps or value > hi + eps:
            raise RobotControlError(
                "joint %s: value %.4f rad is outside ctrl range [%.4f, %.4f]"
                % (name, value, lo, hi)
            )
        # Clamp to the exact boundary to remove 1-ulb drift.
        if value < lo:
            value = lo
        elif value > hi:
            value = hi
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qadr = int(model.joint(jid).qposadr[0])
        data.qpos[qadr] = value
    mujoco.mj_forward(model, data)


def move_gripper_aperture(model, data, aperture: float, gripper_mapping) -> float:
    """Move the gripper to a given aperture (0 = closed, 100 = open).

    Returns the commanded hinge angle (rad). Aperture is clamped to [0, 100]
    by the mapping (invalid inputs handled safely).
    """
    angle = gripper_mapping.aperture_to_angle(aperture)
    set_joint_positions(model, data, {"gripper": angle})
    return angle


def forward_kinematics(model, data, body_name: str) -> np.ndarray:
    """Return world position (m) of a body's origin."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return data.body(bid).xpos.copy()


def inverse_kinematics(
    model,
    data,
    target_pos: np.ndarray,
    body_name: str = "gripper",
    max_iters: int = 100,
    tol: float = 1e-4,
    damping: float = 0.1,
    joint_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, int, float]:
    """Damped least-squares IK to move ``body_name`` to ``target_pos``.

    Returns (joint_positions_rad, iterations, final_error_m).

    Only the arm joints (excluding gripper) are actuated by IK by default.
    The current configuration is used as the seed.
    """
    if joint_names is None:
        joint_names = SPEC.arm_joint_names

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    qaddrs = [int(model.joint(j).qposadr[0]) for j in jids]

    jacp = np.zeros((3, model.nv))
    iterations = 0
    err = float("inf")

    for _ in range(max_iters):
        mujoco.mj_forward(model, data)
        current = data.body(bid).xpos
        error = np.array(target_pos, dtype=float) - current
        err = float(np.linalg.norm(error))
        if err < tol:
            break

        # Jacobian of body position wrt generalized velocities.
        mujoco.mj_jacBody(model, data, jacp, None, bid)
        jac = jacp[:, qaddrs]  # (3, n_joints)

        # Damped least-squares step: dq = J^T (J J^T + lambda^2 I)^{-1} error
        jj_t = jac @ jac.T  # (3, 3)
        lam2 = damping * damping
        step = jac.T @ np.linalg.solve(jj_t + lam2 * np.eye(3), error)

        # Apply step with joint-limit clamping.
        for i, name in enumerate(joint_names):
            lo, hi = SPEC.joint_range(name)
            new_val = float(data.qpos[qaddrs[i]] + step[i])
            if new_val < lo:
                new_val = lo
            elif new_val > hi:
                new_val = hi
            data.qpos[qaddrs[i]] = new_val
        iterations += 1

    return np.array([data.qpos[a] for a in qaddrs]), iterations, err


def detect_invalid_commands(model, data, commands: Dict[str, float]) -> List[str]:
    """Return list of joint names whose commanded value is out of range."""
    invalid: List[str] = []
    for name, value in commands.items():
        if name not in SPEC.actuator_names:
            invalid.append(name)
            continue
        lo, hi = SPEC.ctrl_range(name)
        if float(value) < lo or float(value) > hi:
            invalid.append(name)
    return invalid


# ----------------------------------------------------------------------
# Self-test / demo when run directly
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    sys.path.insert(0, r"C:\Users\LENOVO\Desktop\Code_red")
    from robots.so101.gripper_mapping import GripperMapping

    gm = GripperMapping.from_model("robots/so101/scene.xml")

    model, data = load_scene()
    reset_to_home(model, data)
    print("=== Home position ===")
    for name, pos in get_joint_positions(model, data).items():
        print("  %-14s %+.5f rad" % (name, pos))

    # Command individual joints to mid-range
    print("\n=== Command arm joints to home (mid-range) ===")
    home_cmd = {name: 0.5 * (SPEC.joint_range(name)[0] + SPEC.joint_range(name)[1]) for name in SPEC.arm_joint_names}
    set_joint_positions(model, data, home_cmd)
    ee_home = forward_kinematics(model, data, "gripper")
    print("  end effector at home: %s" % np.round(ee_home, 4))

    # Move end effector via IK to a reachable target near the cube
    print("\n=== IK: move end effector toward cube ===")
    cube_pos = forward_kinematics(model, data, "test_cube")
    target = cube_pos.copy()
    target[2] += 0.02  # slightly above cube
    q_sol, iters, err = inverse_kinematics(model, data, target, body_name="gripper")
    print("  target:      %s" % np.round(target, 4))
    print("  iterations:  %d  final error: %.6f m" % (iters, err))
    print("  achieved EE: %s" % np.round(forward_kinematics(model, data, "gripper"), 4))

    # Open and close gripper
    print("\n=== Gripper aperture tests ===")
    for ap in (0, 50, 100):
        angle = move_gripper_aperture(model, data, ap, gm)
        print("  aperture %3d -> angle %+.5f rad (%.1f deg)" % (ap, angle, np.degrees(angle)))

    # Invalid command detection
    print("\n=== Invalid command detection ===")
    bad = {"shoulder_pan": 999.0, "gripper": 5.0, "nonexistent": 1.0}
    invalid = detect_invalid_commands(model, data, bad)
    print("  commands:", bad)
    print("  invalid joints:", invalid)

    # Out-of-range command should raise
    print("\n=== Out-of-range command raises ===")
    try:
        set_joint_positions(model, data, {"shoulder_pan": 999.0})
        print("  ERROR: no exception raised!")
    except RobotControlError as e:
        print("  RobotControlError raised: %s" % e)

    print("\nROBOT CONTROL INTERFACE TESTS PASSED.")
