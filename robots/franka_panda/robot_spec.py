"""EDGEGUARD Phase 5 — RobotSpec for Franka Panda (MuJoCo Menagerie, Apache 2.0).

Describes the Franka Panda 7-DoF arm + 2-finger parallel-jaw gripper as modeled
in robots/franka_panda/scene.xml. All joint/actuator values are read from the
actual MJCF model — not assumed from any previous implementation.

The Franka Panda uses a different actuator naming convention than SO-101:
actuators are named "actuator1".."actuator8" while joints are "joint1".."joint7"
plus "finger_joint1"/"finger_joint2". The joint_to_actuator() mapping handles
this, and ctrl_ranges are keyed by joint name for MuJoCoSim compatibility.

Finger joint convention (slide joints, range 0..0.04 m):
  - 0.04 = jaws closed (grasping), 0.0 = jaws fully open (40 mm separation).
  - This is INVERTED relative to the aperture convention: aperture 0 (closed)
    maps to joint value 0.04; aperture 100 (open) maps to joint value 0.0.

Upstream Menagerie files are NOT modified.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class JointSpec:
    name: str
    body: str
    joint_type: str  # "hinge" or "slide"
    limited: bool
    range_min: float
    range_max: float
    axis: str = "0 0 1"


@dataclass
class ActuatorSpec:
    name: str
    joint: str  # None for tendon-driven actuators (e.g. actuator8)
    ctrl_min: float
    ctrl_max: float
    force_min: float
    force_max: float
    kp: float = 0.0  # position actuator gain (gainprm[0])


@dataclass
class SiteSpec:
    name: str
    body: str
    pos: List[float]


@dataclass
class RobotSpec:
    """Description of the Franka Panda 7-DoF arm + parallel-jaw gripper."""

    model_name: str = "franka_panda"
    source_note: str = "MuJoCo Menagerie Franka Panda (Apache-2.0), scene robots/franka_panda/scene.xml"
    length_unit: str = "m"
    angle_unit: str = "rad"
    calibration: str = "joint zero at middle of range; home from model keyframe"

    bodies: List[str] = field(
        default_factory=lambda: [
            "link0", "link1", "link2", "link3", "link4", "link5", "link6",
            "link7", "hand", "left_finger", "right_finger",
        ]
    )

    joints: List[JointSpec] = field(
        default_factory=lambda: [
            JointSpec("joint1", "link1", "hinge", True, -2.8973, 2.8973),
            JointSpec("joint2", "link2", "hinge", True, -1.7628, 1.7628),
            JointSpec("joint3", "link3", "hinge", True, -2.8973, 2.8973),
            JointSpec("joint4", "link4", "hinge", True, -3.0718, -0.0698),
            JointSpec("joint5", "link5", "hinge", True, -2.8973, 2.8973),
            JointSpec("joint6", "link6", "hinge", True, -0.0175, 3.7525),
            JointSpec("joint7", "link7", "hinge", True, -2.8973, 2.8973),
            JointSpec("finger_joint1", "left_finger", "slide", True, 0.0, 0.04),
            JointSpec("finger_joint2", "right_finger", "slide", True, 0.0, 0.04),
        ]
    )

    actuators: List[ActuatorSpec] = field(
        default_factory=lambda: [
            # name, joint, ctrl_min, ctrl_max, force_min, force_max, kp
            ActuatorSpec("actuator1", "joint1", -2.8973, 2.8973, -87.0, 87.0, 4500.0),
            ActuatorSpec("actuator2", "joint2", -1.7628, 1.7628, -87.0, 87.0, 4500.0),
            ActuatorSpec("actuator3", "joint3", -2.8973, 2.8973, -87.0, 87.0, 3500.0),
            ActuatorSpec("actuator4", "joint4", -3.0718, -0.0698, -87.0, 87.0, 3500.0),
            ActuatorSpec("actuator5", "joint5", -2.8973, 2.8973, -12.0, 12.0, 2000.0),
            ActuatorSpec("actuator6", "joint6", -0.0175, 3.7525, -12.0, 12.0, 2000.0),
            ActuatorSpec("actuator7", "joint7", -2.8973, 2.8973, -12.0, 12.0, 2000.0),
            # actuator8 drives the finger tendon split; ctrlrange 0-255 maps to
            # 0-0.04 m of jaw separation via gainprm=0.01568627451.
            ActuatorSpec("actuator8", None, 0.0, 255.0, -100.0, 100.0, 0.0),
        ]
    )

    sites: List[SiteSpec] = field(
        default_factory=lambda: [
            SiteSpec("gripper", "hand", [0.0, 0.0, 0.02]),
        ]
    )

    # Gripper semantics for this variant:
    #   Finger joints are prismatic (slide) in metres, range 0..0.04.
    #   Closed (aperture 0): both joints at 0.0 (jaws together, cube grasped).
    #   Open (aperture 100): both joints at 0.04 (jaws fully open, 40 mm sep).
    #   Aperture maps linearly: joint_value = 0.04 * aperture/100.0.
    gripper_joint_names: List[str] = field(
        default_factory=lambda: ["finger_joint1", "finger_joint2"]
    )
    jaw_closed_position: float = 0.0   # m (joint value 0 = jaws touching/grasping)
    jaw_open_position: float = 0.04    # m (joint value 0.04 = jaws fully open)
    max_jaw_separation_m: float = 0.040  # 40 mm

    # Hand target offset: finger base sits this far above cube center so pads
    # reach below the cube bottom face for a power grasp (validated in Phase 4).
    hand_above_cube_z: float = 0.0884

    # Derived dicts (consumed by MuJoCoSim and grasp planner).
    _ctrl_ranges: Dict[str, tuple] = field(init=False, repr=False)
    _joint_ranges: Dict[str, tuple] = field(init=False, repr=False)
    _joint_to_actuator: Dict[str, str] = field(init=False, repr=False)
    _actuator_forceranges: Dict[str, tuple] = field(init=False, repr=False)
    _actuator_kp: Dict[str, float] = field(init=False, repr=False)

    def __post_init__(self):
        # joint_ranges: joint_name -> (min, max) from JointSpec.
        self._joint_ranges = {j.name: (j.range_min, j.range_max) for j in self.joints}
        # ctrl_ranges: joint_name -> (min, max) from the actuator that drives it.
        # Keyed by joint name for MuJoCoSim compatibility. Joints without a
        # dedicated actuator (e.g. finger joints driven by a tendon) use their
        # joint range as the ctrl range.
        self._ctrl_ranges = {}
        self._joint_to_actuator = {}
        self._actuator_forceranges = {}
        self._actuator_kp = {}
        for a in self.actuators:
            self._actuator_forceranges[a.name] = (a.force_min, a.force_max)
            self._actuator_kp[a.name] = a.kp
            if a.joint is not None:
                self._joint_to_actuator[a.joint] = a.name
                self._ctrl_ranges[a.joint] = (a.ctrl_min, a.ctrl_max)
        # Add joints without dedicated actuators using their joint range.
        for j in self.joints:
            if j.name not in self._ctrl_ranges:
                self._ctrl_ranges[j.name] = (j.range_min, j.range_max)

    @property
    def ctrl_ranges(self) -> Dict[str, tuple]:
        """joint_name -> (min, max) valid command positions."""
        return self._ctrl_ranges

    @property
    def joint_ranges(self) -> Dict[str, tuple]:
        return self._joint_ranges

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]

    @property
    def arm_joint_names(self) -> List[str]:
        return [j.name for j in self.joints if j.name not in self.gripper_joint_names]

    @property
    def actuator_names(self) -> List[str]:
        return [a.name for a in self.actuators]

    def joint_to_actuator(self, joint_name: str) -> str:
        """Return the actuator name that drives a given joint."""
        return self._joint_to_actuator[joint_name]

    def actuator_forcerange(self, actuator_name: str) -> tuple:
        return self._actuator_forceranges[actuator_name]

    def actuator_kp(self, actuator_name: str) -> float:
        return self._actuator_kp.get(actuator_name, 0.0)

    def joint_by_name(self, name: str) -> JointSpec:
        for j in self.joints:
            if j.name == name:
                return j
        raise KeyError(name)

    def actuator_by_name(self, name: str) -> ActuatorSpec:
        for a in self.actuators:
            if a.name == name:
                return a
        raise KeyError(name)

    def site_by_name(self, name: str) -> SiteSpec:
        for s in self.sites:
            if s.name == name:
                return s
        raise KeyError(name)

    def joint_range(self, name: str) -> tuple:
        j = self.joint_by_name(name)
        return (j.range_min, j.range_max)

    def ctrl_range(self, name: str) -> tuple:
        """Valid command range for a joint (via its actuator's ctrlrange)."""
        return self._ctrl_ranges[name]

    def forcerange(self, name: str) -> tuple:
        """Force/torque range for a joint's actuator."""
        actuator_name = self._joint_to_actuator[name]
        return self._actuator_forceranges[actuator_name]

    @property
    def end_effector_body(self) -> str:
        return "hand"

    @property
    def end_effector_site(self) -> str:
        return "gripper"


# Default spec instance.
FRANKA_SPEC = RobotSpec()


def summary() -> dict:
    return {
        "model_name": FRANKA_SPEC.model_name,
        "joints": FRANKA_SPEC.joint_names,
        "arm_joints": FRANKA_SPEC.arm_joint_names,
        "gripper_joints": FRANKA_SPEC.gripper_joint_names,
        "actuators": FRANKA_SPEC.actuator_names,
        "end_effector_body": FRANKA_SPEC.end_effector_body,
        "end_effector_site": FRANKA_SPEC.end_effector_site,
        "max_jaw_separation_m": FRANKA_SPEC.max_jaw_separation_m,
        "num_joints": len(FRANKA_SPEC.joints),
        "num_actuators": len(FRANKA_SPEC.actuators),
        "num_sites": len(FRANKA_SPEC.sites),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(summary(), indent=2))
