"""EDGEGUARD M1 — versioned state and action contracts.

Defines the canonical data contracts used between the robot interface,
simulation, planner, and safety layers. Every contract carries an explicit
``version`` field so consumers can detect schema drift without breaking.

Conventions (documented in simulation/transforms.py):
  * Lengths: metres (m). Angles: radians (rad).
  * Joint positions/velocities are keyed by joint name.
  * Gripper aperture is a linear 0-100 convention (0 = closed, 100 = open).
  * Timestamps are seconds since simulation start (monotonic, float).

No model files are modified. These are pure data contracts.

Referenced by:
  * simulation/robot_interface.py — RobotInterface.get_state()/reset()/step()
  * simulation/mujoco_sim.py — MuJoCoSim concrete implementation
  * tests/m1/test_contracts.py — contract schema tests

No existing file defines versioned State/Action/Observation contracts.

Schemas: reads none; writes State (version, timestamp, joints, ee_position,
ee_quat, gripper_aperture, cube_position, cube_velocity), Action (version,
joint_positions, gripper_aperture, max_joint_velocity, max_joint_acceleration),
Observation (state, reward, done, info).

User instruction (verbatim): "Versioned state and action contracts."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Schema versions — bump when a contract field changes.
# ---------------------------------------------------------------------------

STATE_VERSION = 1
ACTION_VERSION = 1


@dataclass
class JointState:
    """Positions and velocities for a set of named joints."""

    positions: Dict[str, float] = field(default_factory=dict)  # joint_name -> rad
    velocities: Dict[str, float] = field(default_factory=dict)  # joint_name -> rad/s


@dataclass
class State:
    """Complete observable state of the robot + manipulated object.

    Carried by RobotInterface.get_state() and returned by reset()/step().
    """

    version: int = STATE_VERSION
    timestamp: float = 0.0  # seconds since simulation start
    joints: JointState = field(default_factory=JointState)
    ee_position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    ee_quat: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))  # wxyz
    gripper_aperture: float = 100.0  # 0 = closed, 100 = open
    cube_position: Optional[np.ndarray] = None  # (3,) m or None if no cube
    cube_velocity: Optional[np.ndarray] = None  # (3,) m/s or None

    def copy(self) -> "State":
        return State(
            version=self.version,
            timestamp=self.timestamp,
            joints=JointState(
                positions=dict(self.joints.positions),
                velocities=dict(self.joints.velocities),
            ),
            ee_position=self.ee_position.copy(),
            ee_quat=self.ee_quat.copy(),
            gripper_aperture=self.gripper_aperture,
            cube_position=None if self.cube_position is None else self.cube_position.copy(),
            cube_velocity=None if self.cube_velocity is None else self.cube_velocity.copy(),
        )


@dataclass
class Action:
    """Command to the robot.

    Either joint position targets or a gripper aperture target may be supplied;
    unset fields are left unchanged by the implementation. Velocity/acceleration
    caps are hints that the simulation may enforce (see MuJoCoSim).
    """

    version: int = ACTION_VERSION
    joint_positions: Dict[str, float] = field(default_factory=dict)  # joint_name -> rad
    gripper_aperture: Optional[float] = None  # 0-100; None = no change
    max_joint_velocity: Optional[float] = None  # rad/s override
    max_joint_acceleration: Optional[float] = None  # rad/s^2 override


@dataclass
class Observation:
    """A single timestep observation: state + reward/done flags (RL-friendly)."""

    state: State
    reward: float = 0.0
    done: bool = False
    info: Dict[str, object] = field(default_factory=dict)


# Convenience: empty action that changes nothing.
NOOP_ACTION = Action()

__all__ = [
    "STATE_VERSION",
    "ACTION_VERSION",
    "JointState",
    "State",
    "Action",
    "Observation",
    "NOOP_ACTION",
]
