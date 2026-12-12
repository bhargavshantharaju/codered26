"""EDGEGUARD M1 simulation package.

Modules:
  contracts.py   — versioned State / Action / Observation data contracts
  transforms.py  — pose/quaternion/matrix conventions
  robot_interface.py — RobotInterface abstraction + RobotSpec
  mujoco_sim.py  — MuJoCo 4.1-backed RobotInterface (Track A)
"""

from simulation.contracts import (
    ACTION_VERSION,
    STATE_VERSION,
    Action,
    JointState,
    NOOP_ACTION,
    Observation,
    State,
)
from simulation.robot_interface import CommandResult, RobotInterface, RobotSpec
from simulation.mujoco_sim import DEFAULT_SCENE, DT, MuJoCoSim, SUBSTEPS
from simulation.transforms import (
    local_to_world,
    mat_from_quat,
    pose_from_body,
    quat_from_mat,
    quat_inverse,
    quat_mul,
    quat_rotate,
)

__all__ = [
    "ACTION_VERSION",
    "STATE_VERSION",
    "Action",
    "JointState",
    "NOOP_ACTION",
    "Observation",
    "State",
    "CommandResult",
    "RobotInterface",
    "RobotSpec",
    "DEFAULT_SCENE",
    "DT",
    "MuJoCoSim",
    "SUBSTEPS",
    "local_to_world",
    "mat_from_quat",
    "pose_from_body",
    "quat_from_mat",
    "quat_inverse",
    "quat_mul",
    "quat_rotate",
]
