"""EDGEGUARD M1 — RobotInterface abstraction.

RobotInterface is the canonical API through which planners, safety governors,
and tests command the robot and observe its state. It is backend-agnostic:
the same interface is implemented by MuJoCoSim (Track A) and, later, a real
robot driver.

Key design points:
  * Single source of truth for joint names and gripper aperture semantics.
  * ``reset()`` is deterministic (home config + optional seeded randomization).
  * ``step(action)`` applies one action and returns an Observation.
  * Velocity/acceleration caps from Action are enforced by the simulation.
  * No model files are modified. SO-101 remains the reference implementation;
    any alternate gripper variant implements the same interface (Track B).

Referenced by:
  * simulation/mujoco_sim.py — MuJoCoSim implementation
  * tests/m1/ — M1 tests

User instruction (verbatim): "RobotInterface abstraction."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from simulation.contracts import Action, NOOP_ACTION, Observation, State


@dataclass
class RobotSpec:
    """Minimal robot description consumed by RobotInterface.

    For SO-101 this mirrors robots/so101/robot_spec.py (the source of truth
    for the upstream model). For a gripper variant (Track B) a separate
    RobotSpec is constructed and passed to the same RobotInterface.
    """

    model_name: str
    joint_names: List[str] = field(default_factory=list)
    arm_joint_names: List[str] = field(default_factory=list)  # excludes gripper
    gripper_joint_name: str = "gripper"
    end_effector_body: str = "gripper"
    end_effector_site: str = "gripperframe"
    # ctrl ranges: joint_name -> (min_rad, max_rad)
    ctrl_ranges: Dict[str, tuple] = field(default_factory=dict)
    # joint ranges: joint_name -> (min_rad, max_rad)
    joint_ranges: Dict[str, tuple] = field(default_factory=dict)
    # velocity caps: joint_name -> rad/s (None = no cap)
    velocity_caps: Dict[str, Optional[float]] = field(default_factory=dict)
    # acceleration caps: joint_name -> rad/s^2 (None = no cap)
    acceleration_caps: Dict[str, Optional[float]] = field(default_factory=dict)


@dataclass
class CommandResult:
    """Result of applying an action."""

    success: bool
    state: State
    applied_action: Action
    error: Optional[str] = None


class RobotInterface:
    """Abstract robot interface.

    Subclasses implement backend-specific loading, reset, and stepping while
    exposing a uniform State/Action/Observation contract.
    """

    # -- subclass must set these -------------------------------------------

    def __init__(self, spec: RobotSpec) -> None:
        self.spec = spec
        self._timestamp = 0.0

    # -- public API (subclasses implement) ---------------------------------

    def load(self) -> None:
        """Load the backend model (e.g. MuJoCo XML). Idempotent."""
        raise NotImplementedError

    def reset(self, seed: Optional[int] = None) -> State:
        """Reset to home configuration deterministically.

        If ``seed`` is provided, a small seeded randomization of object
        positions may be applied (used for exploration trials). With the
        same seed the reset is reproducible.
        """
        raise NotImplementedError

    def step(self, action: Action = NOOP_ACTION) -> Observation:
        """Apply one action and return the resulting Observation."""
        raise NotImplementedError

    def get_state(self) -> State:
        """Return the current observable State without stepping."""
        raise NotImplementedError

    def close(self) -> None:
        """Release backend resources (viewer, processes, etc.)."""
        pass

    # -- convenience helpers (backend-agnostic, implemented here) ----------

    @property
    def joint_names(self) -> List[str]:
        return list(self.spec.joint_names)

    @property
    def arm_joint_names(self) -> List[str]:
        return list(self.spec.arm_joint_names)

    @property
    def gripper_joint_name(self) -> str:
        return self.spec.gripper_joint_name

    @property
    def end_effector_body(self) -> str:
        return self.spec.end_effector_body

    def clamp_joint_position(self, joint_name: str, value: float) -> float:
        """Clamp a commanded joint position to its ctrl range."""
        lo, hi = self.spec.ctrl_ranges.get(joint_name, (-float("inf"), float("inf")))
        return float(min(max(value, lo), hi))

    def clamp_joint_velocity(self, joint_name: str, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        cap = self.spec.velocity_caps.get(joint_name)
        if cap is None:
            return float(value)
        return float(min(max(value, -cap), cap))

    def is_joint_command_valid(self, joint_name: str, value: float) -> bool:
        lo, hi = self.spec.ctrl_ranges.get(joint_name, (-float("inf"), float("inf")))
        return lo <= value <= hi

    def validate_action(self, action: Action) -> Optional[str]:
        """Return an error string if the action is invalid, else None."""
        for name, value in action.joint_positions.items():
            if name not in self.spec.ctrl_ranges:
                return "unknown joint: %s" % name
            if not self.is_joint_command_valid(name, float(value)):
                return "joint %s: %.4f rad out of range %s" % (
                    name, float(value), self.spec.ctrl_ranges[name]
                )
        if action.gripper_aperture is not None:
            ap = float(action.gripper_aperture)
            if ap < 0.0 or ap > 100.0:
                return "gripper_aperture %.1f out of [0, 100]" % ap
        return None

    def context_manager(self):
        """Allow use as a context manager: with RobotInterface(...) as ri: ..."""
        return self

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


__all__ = [
    "RobotSpec",
    "CommandResult",
    "RobotInterface",
]
