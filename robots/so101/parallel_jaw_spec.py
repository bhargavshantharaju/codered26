"""EDGEGUARD M1 Track B — RobotSpec for the parallel-jaw gripper variant.

This is a SEPARATE RobotSpec configuration from the stock SO-101 (see
robots/so101/robot_spec.py). The parallel-jaw variant reuses the SO-101 arm
(5 arm joints, same kinematics) but replaces the hinge gripper with two
prismatic jaw sliders (left_jaw, right_jaw) for linear parallel motion.

Key differences from SO-101 hinge gripper:
  * Jaw motion is linear (prismatic/slide), not arc (hinge).
  * Jaw-tip separation is linear in joint value — no calibrated lookup needed.
  * Two jaw joints instead of one gripper joint.
  * Flat opposing contact faces enable form closure.
  * Lives in a separate MJCF (parallel_jaw_scene.xml), not in upstream/.

Upstream SO-ARM100 files are NOT modified.

User instruction (verbatim, Track B step 5):
  "Keep the variant in a separate MJCF and RobotSpec configuration."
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
    """Description of the parallel-jaw gripper variant."""

    model_name: str = "so101_parallel_jaw"
    source_note: str = "EDGEGUARD Track B variant — SO-101 arm + parallel-jaw gripper (separate from upstream SO-101)"
    length_unit: str = "m"
    angle_unit: str = "rad"
    calibration: str = "joint zero at middle of range; jaw closed at joint value 0"

    bodies: List[str] = field(
        default_factory=lambda: [
            "base",
            "shoulder",
            "upper_arm",
            "lower_arm",
            "wrist",
            "gripper",
            "left_jaw",
            "right_jaw",
        ]
    )

    joints: List[JointSpec] = field(
        default_factory=lambda: [
            JointSpec("shoulder_pan", "shoulder", "hinge", True, -1.9199, 1.9199),
            JointSpec("shoulder_lift", "upper_arm", "hinge", True, -1.7453, 1.7453),
            JointSpec("elbow_flex", "lower_arm", "hinge", True, -1.6900, 1.6900),
            JointSpec("wrist_flex", "wrist", "hinge", True, -1.6581, 1.6581),
            JointSpec("wrist_roll", "gripper", "hinge", True, -2.7438, 2.8412),
            JointSpec("left_jaw", "left_jaw", "slide", True, -0.020, 0.0),
            JointSpec("right_jaw", "right_jaw", "slide", True, -0.020, 0.0),
        ]
    )

    actuators: List[ActuatorSpec] = field(
        default_factory=lambda: [
            ActuatorSpec("shoulder_pan", "shoulder_pan", -1.91986, 1.91986, -3.35, 3.35),
            ActuatorSpec("shoulder_lift", "shoulder_lift", -1.74533, 1.74533, -3.35, 3.35),
            ActuatorSpec("elbow_flex", "elbow_flex", -1.69, 1.69, -3.35, 3.35),
            ActuatorSpec("wrist_flex", "wrist_flex", -1.65806, 1.65806, -3.35, 3.35),
            ActuatorSpec("wrist_roll", "wrist_roll", -2.74385, 2.84121, -3.35, 3.35),
            ActuatorSpec("left_jaw", "left_jaw", -0.020, 0.0, -5.0, 5.0),
            ActuatorSpec("right_jaw", "right_jaw", -0.020, 0.0, -5.0, 5.0),
        ]
    )

    sites: List[SiteSpec] = field(
        default_factory=lambda: [
            SiteSpec("baseframe", "base", [0.0, 0.0, 0.0]),
            SiteSpec("gripperframe", "gripper", [-0.0079, -0.0002, -0.0981]),
        ]
    )

    # Gripper semantics for this variant:
    #   jaw joints are prismatic (slide) in metres.
    #   Closed (aperture 0): both jaws at joint value 0, faces touching (0 mm sep).
    #   Open (aperture 100): both jaws at joint value -0.020, faces at +/-20 mm (40 mm sep).
    #   Aperture maps linearly to jaw position: aperture/100 * -0.020 for each jaw.
    gripper_joint_names: List[str] = field(
        default_factory=lambda: ["left_jaw", "right_jaw"]
    )
    jaw_closed_position: float = 0.0  # m (both jaws at 0 = touching)
    jaw_open_position: float = -0.020  # m (each jaw 20 mm outward = 40 mm sep)
    max_jaw_separation_m: float = 0.040  # 40 mm
    # Jaw contact faces sit this far below the gripper body so the body clears
    # the cube/table while the jaws grasp at cube height. Must match the jaw
    # body pos z in parallel_jaw_scene.xml.
    jaw_vertical_extension_m: float = 0.030

    # Derived ctrl_ranges / joint_ranges dicts (consumed by MuJoCoSim).
    _ctrl_ranges: Dict[str, tuple] = field(init=False, repr=False)
    _joint_ranges: Dict[str, tuple] = field(init=False, repr=False)

    def __post_init__(self):
        self._ctrl_ranges = {a.name: (a.ctrl_min, a.ctrl_max) for a in self.actuators}
        self._joint_ranges = {j.name: (j.range_min, j.range_max) for j in self.joints}

    @property
    def ctrl_ranges(self) -> Dict[str, tuple]:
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
        return "gripper"

    @property
    def end_effector_site(self) -> str:
        return "gripperframe"


# Default spec instance.
PARALLEL_JAW_SPEC = RobotSpec()


def summary() -> dict:
    return {
        "model_name": PARALLEL_JAW_SPEC.model_name,
        "joints": PARALLEL_JAW_SPEC.joint_names,
        "arm_joints": PARALLEL_JAW_SPEC.arm_joint_names,
        "gripper_joints": PARALLEL_JAW_SPEC.gripper_joint_names,
        "actuators": PARALLEL_JAW_SPEC.actuator_names,
        "end_effector_body": PARALLEL_JAW_SPEC.end_effector_body,
        "end_effector_site": PARALLEL_JAW_SPEC.end_effector_site,
        "max_jaw_separation_m": PARALLEL_JAW_SPEC.max_jaw_separation_m,
        "num_joints": len(PARALLEL_JAW_SPEC.joints),
        "num_actuators": len(PARALLEL_JAW_SPEC.actuators),
        "num_sites": len(PARALLEL_JAW_SPEC.sites),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(summary(), indent=2))
