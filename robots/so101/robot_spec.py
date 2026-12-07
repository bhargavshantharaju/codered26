"""EDGEGUARD M0 RobotSpec for the SO-101 follower arm.

All values are extracted from the actual vendored upstream model
(robots/so101/upstream/so101_new_calib.xml, TheRobotStudio/SO-ARM100 @ 141aea7,
Apache 2.0) by loading it in MuJoCo 4.1 and reading the model structs — not
assumed from any external source or previous implementation.

Conventions:
  - Lengths in meters, angles in radians (compiler angle="radian").
  - Joint zero = middle of each joint range (new calibration).
  - Gripper is hinge-based in the upstream model; aperture is mapped to a
    linear 0-100 convention in gripper_mapping.py.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class JointSpec:
    name: str
    body: str
    joint_type: str  # "hinge"
    limited: bool
    range_min: float
    range_max: float
    axis: str = "0 0 1"


@dataclass
class ActuatorSpec:
    name: str
    joint: str
    ctrl_min: float
    ctrl_max: float
    force_min: float
    force_max: float


@dataclass
class SiteSpec:
    name: str
    body: str
    pos: List[float]


@dataclass
class RobotSpec:
    """Description of the SO-101 follower arm as actually modeled."""

    # Robot identification
    model_name: str = "so101_new_calib"
    source_repo: str = "https://github.com/TheRobotStudio/SO-ARM100"
    source_commit: str = "141aea7bcac2744d92998e30268c413202a56f96"
    source_license: str = "Apache-2.0"

    # Units / calibration
    length_unit: str = "m"
    angle_unit: str = "rad"
    calibration: str = "new (joint zero at middle of range)"

    # Bodies (kinematic chain order)
    bodies: List[str] = field(
        default_factory=lambda: [
            "base",
            "shoulder",
            "upper_arm",
            "lower_arm",
            "wrist",
            "gripper",
            "moving_jaw_so101_v1",
        ]
    )

    # Joints
    joints: List[JointSpec] = field(
        default_factory=lambda: [
            JointSpec("shoulder_pan", "shoulder", "hinge", True, -1.9199, 1.9199),
            JointSpec("shoulder_lift", "upper_arm", "hinge", True, -1.7453, 1.7453),
            JointSpec("elbow_flex", "lower_arm", "hinge", True, -1.6900, 1.6900),
            JointSpec("wrist_flex", "wrist", "hinge", True, -1.6581, 1.6581),
            JointSpec("wrist_roll", "gripper", "hinge", True, -2.7438, 2.8412),
            JointSpec("gripper", "moving_jaw_so101_v1", "hinge", True, -0.1745, 1.7453),
        ]
    )

    # Actuators (one position actuator per arm joint + gripper).
    # ctrl ranges are the exact values from the upstream MJCF actuator
    # ctrlrange attributes (source of truth for valid command values).
    actuators: List[ActuatorSpec] = field(
        default_factory=lambda: [
            ActuatorSpec("shoulder_pan", "shoulder_pan", -1.91986, 1.91986, -3.35, 3.35),
            ActuatorSpec("shoulder_lift", "shoulder_lift", -1.74533, 1.74533, -3.35, 3.35),
            ActuatorSpec("elbow_flex", "elbow_flex", -1.6900, 1.6900, -3.35, 3.35),
            ActuatorSpec("wrist_flex", "wrist_flex", -1.65806, 1.65806, -3.35, 3.35),
            ActuatorSpec("wrist_roll", "wrist_roll", -2.74385, 2.84121, -3.35, 3.35),
            ActuatorSpec("gripper", "gripper", -0.17453, 1.74533, -3.35, 3.35),
        ]
    )

    # Sites (frame markers)
    sites: List[SiteSpec] = field(
        default_factory=lambda: [
            SiteSpec("baseframe", "base", [0.0, 0.0, 0.0]),
            SiteSpec("gripperframe", "gripper", [-0.0079, -0.0002, -0.0981]),
        ]
    )

    # Derived / convenience lookups
    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]

    @property
    def arm_joint_names(self) -> List[str]:
        """The five arm joints (excludes gripper)."""
        return [j.name for j in self.joints if j.name != "gripper"]

    @property
    def actuator_names(self) -> List[str]:
        return [a.name for a in self.actuators]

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
        a = self.actuator_by_name(name)
        return (a.ctrl_min, a.ctrl_max)

    def forcerange(self, name: str) -> tuple:
        a = self.actuator_by_name(name)
        return (a.force_min, a.force_max)

    @property
    def end_effector_body(self) -> str:
        """Body carrying the gripperframe site (end-effector frame)."""
        return "gripper"

    @property
    def end_effector_site(self) -> str:
        return "gripperframe"

    @property
    def gripper_joint(self) -> str:
        return "gripper"

    @property
    def gripper_body(self) -> str:
        return "moving_jaw_so101_v1"


SPEC = RobotSpec()


def summary() -> dict:
    return {
        "model_name": SPEC.model_name,
        "source_repo": SPEC.source_repo,
        "source_commit": SPEC.source_commit,
        "source_license": SPEC.source_license,
        "calibration": SPEC.calibration,
        "joints": SPEC.joint_names,
        "arm_joints": SPEC.arm_joint_names,
        "actuators": SPEC.actuator_names,
        "end_effector_body": SPEC.end_effector_body,
        "end_effector_site": SPEC.end_effector_site,
        "gripper_joint": SPEC.gripper_joint,
        "gripper_body": SPEC.gripper_body,
        "num_joints": len(SPEC.joints),
        "num_actuators": len(SPEC.actuators),
        "num_sites": len(SPEC.sites),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2))
