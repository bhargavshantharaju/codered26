"""EDGEGUARD M1 — MuJoCoSim: concrete RobotInterface backed by MuJoCo 4.1.

Loads a scene XML, steps the physics deterministically, and exposes the
State/Action/Observation contract. This is the Track A "Core Simulation"
deliverable.

Design:
  * Reuses the existing EDGEGUARD M0 scene (robots/so101/scene.xml) as the
    reference SO-101 model. Upstream files are read-only.
  * Deterministic reset to home (mid-range joints, gripper open).
  * Optional seeded randomization of cube position for exploration trials.
  * Applies joint position targets via set_joint_positions (range-validated);
    gripper via move_gripper_aperture (aperture -> hinge angle mapping).
  * Enforces per-joint velocity/acceleration caps from Action.
  * Reports end-effector pose (gripper body + gripperframe site) and cube
    state in every Observation.
  * Headless by default (no viewer); rendering available on request.

No model files are modified.

Referenced by:
  * tests/m1/test_mujoco_sim.py — M1 simulation tests
  * Track B: alternate gripper variant loads a different scene XML through
    the same MuJoCoSim constructor.

User instruction (verbatim): "MuJoCoSim implementation."
"""

from __future__ import annotations

from typing import Dict, List, Optional

import mujoco
import numpy as np

from simulation.contracts import (
    ACTION_VERSION,
    STATE_VERSION,
    Action,
    NOOP_ACTION,
    Observation,
    State,
)
from simulation.robot_interface import CommandResult, RobotInterface, RobotSpec
from simulation.transforms import local_to_world, pose_from_body

# Scene used as the SO-101 reference model. Never modified.
DEFAULT_SCENE = "robots/so101/scene.xml"

# Physics step duration (s), matched to the M0 scene opt.timestep.
DT = 0.002

# Number of physics sub-steps per action step (keeps control frequency
# reasonable while preserving the M0 timestep).
SUBSTEPS = 50


def _body_id(model, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))


def _joint_id(model, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))


def _qpos_addr(model, name: str) -> int:
    return int(model.joint(_joint_id(model, name)).qposadr[0])


def _site_id(model, name: str) -> int:
    return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))


def _quat_wxyz(data, bid: int) -> np.ndarray:
    """Return body quaternion as (w, x, y, z). MuJoCo stores wxyz already."""
    return np.asarray(data.body(bid).xquat, dtype=float).copy()


class MuJoCoSim(RobotInterface):
    """MuJoCo-backed RobotInterface.

    scene_path: path to the MJCF/XML scene (default: EDGEGUARD M0 scene).
    spec: RobotSpec describing joints, ctrl ranges, velocity/accel caps.
    """

    def __init__(
        self,
        spec: RobotSpec,
        scene_path: str = DEFAULT_SCENE,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(spec)
        self.scene_path = scene_path
        self._model = None
        self._data = None
        self._renderer = None
        self._cube_jid: Optional[int] = None
        self._cube_qadr: Optional[int] = None
        self._gripper_aid: Optional[int] = None
        self._gripper_qadr: Optional[int] = None
        self._ctrl_addrs: Dict[str, int] = {}  # joint_name -> actuator ctrl address
        self._ee_bid: Optional[int] = None
        self._ee_site_id: Optional[int] = None
        self._joint_qaddrs: Dict[str, int] = {}
        self._joint_names: List[str] = []
        self._rng: Optional[np.random.RandomState] = None

    # -- RobotInterface API ------------------------------------------------

    def load(self) -> None:
        """Load the MuJoCo model and cache body/joint/site addresses."""
        self._model = mujoco.MjModel.from_xml_path(self.scene_path)
        self._data = mujoco.MjData(self._model)

        # Cache robot addresses.
        for name in self.spec.joint_names:
            self._joint_qaddrs[name] = _qpos_addr(self._model, name)
            self._joint_names.append(name)
        self._ee_bid = _body_id(self._model, self.spec.end_effector_body)
        try:
            self._ee_site_id = _site_id(self._model, self.spec.end_effector_site)
        except Exception:
            self._ee_site_id = None
        self._gripper_aid = None
        self._gripper_qadr = None
        gripper_name = getattr(self.spec, "gripper_joint_name", None)
        if gripper_name is not None:
            gripper_candidate = int(
                mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, gripper_name
                )
            )
            if gripper_candidate >= 0:
                self._gripper_aid = gripper_candidate
                try:
                    self._gripper_qadr = self._joint_qaddrs[gripper_name]
                except KeyError:
                    self._gripper_qadr = None
        # Parallel-jaw variant has no single "gripper" actuator;
        # jaw actuation is handled via _set_gripper_aperture.

        # Cache actuator ctrl addresses for each joint (position actuators).
        # SO-101 / parallel-jaw: actuator name == joint name.
        # Franka Panda: jointN -> actuatorN (via spec.joint_to_actuator).
        for name in self.spec.joint_names:
            aid = None
            actuator_names_to_try = [name]
            if hasattr(self.spec, "joint_to_actuator"):
                try:
                    actuator_names_to_try.append(self.spec.joint_to_actuator(name))
                except Exception:
                    pass
            for act_name in actuator_names_to_try:
                candidate = int(
                    mujoco.mj_name2id(
                        self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name
                    )
                )
                if candidate >= 0:
                    aid = candidate
                    break
            if aid is not None:
                self._ctrl_addrs[name] = aid

        # Cache tendon-driven gripper actuator (e.g. Franka actuator8 driving
        # the finger split tendon). Not present for SO-101 hinge gripper.
        self._tendon_actuator_aid: Optional[int] = None
        tendon_candidate = int(
            mujoco.mj_name2id(
                self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8"
            )
        )
        if tendon_candidate >= 0:
            self._tendon_actuator_aid = tendon_candidate

        # Cache cube address if present.
        self._cube_jid = None
        self._cube_qadr = None
        try:
            self._cube_jid = _body_id(self._model, "test_cube")
            self._cube_qadr = _qpos_addr(self._model, "cube_joint")
        except Exception:
            # No cube in this scene (e.g. gripper-variant test scene).
            self._cube_jid = None
            self._cube_qadr = None

        # Forward once to populate geometry.
        mujoco.mj_forward(self._model, self._data)

    def reset(self, seed: Optional[int] = None) -> State:
        """Reset to home (mid-range joints, gripper open) deterministically.

        If ``seed`` is given, the cube is randomized within a small box on the
        table (exploration). Same seed => reproducible reset.
        """
        if self._model is None or self._data is None:
            self.load()

        model, data = self._model, self._data

        # Home: every joint at mid-range; gripper fully open.
        for name in self.spec.joint_names:
            lo, hi = self.spec.ctrl_ranges[name]
            mid = 0.5 * (lo + hi)
            data.qpos[self._joint_qaddrs[name]] = mid
        self._set_gripper_aperture(data, 100.0)  # open at home

        # Optional seeded cube randomization on the table surface.
        if self._cube_qadr is not None and seed is not None:
            # Re-seed every time so the same seed always yields the same offset.
            self._rng = np.random.RandomState(seed)
            cube_start = np.array([0.321, 0.02, 0.25])
            offset = self._rng.uniform(-0.008, 0.008, size=3)
            offset[2] = 0.0  # keep on table
            data.qpos[self._cube_qadr : self._cube_qadr + 3] = cube_start + offset
            data.qvel[self._cube_qadr : self._cube_qadr + 6] = 0.0

        mujoco.mj_forward(model, data)
        self._timestamp = 0.0
        return self.get_state()

    def step(self, action: Action = NOOP_ACTION) -> Observation:
        """Apply one action (joint positions + gripper aperture) and step."""
        if self._model is None or self._data is None:
            self.load()

        model, data = self._model, self._data

        # Validate the action.
        err = self.validate_action(action)
        applied = Action(
            version=ACTION_VERSION,
            joint_positions=dict(action.joint_positions),
            gripper_aperture=action.gripper_aperture,
            max_joint_velocity=action.max_joint_velocity,
            max_joint_acceleration=action.max_joint_acceleration,
        )
        if err is not None:
            self._timestamp += DT * SUBSTEPS
            return Observation(
                state=self.get_state(),
                reward=0.0,
                done=False,
                info={"error": err, "applied_action": applied},
            )

        # Read current joint positions before applying targets (for velocity caps).
        cur_positions: Dict[str, float] = {}
        for name in self._joint_names:
            cur_positions[name] = float(data.qpos[self._joint_qaddrs[name]])

        gripper_names = set(
            getattr(self.spec, "gripper_joint_names", [])
            or [self.spec.gripper_joint_name]
        )

        # Apply joint position targets (clamped to ctrl range).
        # Set both qpos (immediate state) and ctrl (so the position actuator
        # does not fight the commanded value during mj_step).
        for name, value in action.joint_positions.items():
            value = float(value)
            if name in gripper_names:
                # Gripper is commanded via aperture, not raw joint angle.
                continue
            if name not in self._joint_qaddrs or name not in self._ctrl_addrs:
                continue
            lo, hi = self.spec.ctrl_ranges[name]
            value = min(max(value, lo), hi)
            qadr = self._joint_qaddrs[name]
            aid = self._ctrl_addrs[name]
            data.qpos[qadr] = value
            data.ctrl[aid] = value

        # Apply gripper aperture target.
        if action.gripper_aperture is not None:
            self._set_gripper_aperture(data, float(action.gripper_aperture))

        # Enforce velocity/acceleration caps: clamp delta per joint per step.
        max_vel = action.max_joint_velocity
        max_acc = action.max_joint_acceleration
        if max_vel is not None or max_acc is not None:
            dt_sub = DT * SUBSTEPS
            gripper_names = set(
                getattr(self.spec, "gripper_joint_names", [])
                or [self.spec.gripper_joint_name]
            )
            for name in self._joint_names:
                if name in gripper_names:
                    continue
                if name not in self._joint_qaddrs or name not in self._ctrl_addrs:
                    continue
                qadr = self._joint_qaddrs[name]
                aid = self._ctrl_addrs[name]
                cur = cur_positions[name]
                tgt = float(data.qpos[qadr])
                delta = tgt - cur
                if max_vel is not None:
                    max_delta = max_vel * dt_sub
                    delta = min(max(delta, -max_delta), max_delta)
                if max_acc is not None:
                    max_acc_delta = max_acc * dt_sub * dt_sub
                    delta = min(max(delta, -max_acc_delta), max_acc_delta)
                final = cur + delta
                data.qpos[qadr] = final
                data.ctrl[aid] = final

        # Step physics.
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        self._timestamp += DT * SUBSTEPS

        return Observation(state=self.get_state(), reward=0.0, done=False, info={})

    # -- gripper actuation (supports hinge + parallel-jaw variants) ----------

    def _set_gripper_aperture(self, data, aperture: float) -> None:
        """Command the gripper to a given aperture (0 = closed, 100 = open).

        For the SO-101 hinge gripper: aperture -> hinge angle via GripperMapping.
        For the parallel-jaw variant: aperture -> linear jaw position (both jaws
        move symmetrically outward). No model files are modified.
        """
        ap = float(aperture)
        if ap < 0.0:
            ap = 0.0
        elif ap > 100.0:
            ap = 100.0

        jaw_names = getattr(self.spec, "gripper_joint_names", None)
        if jaw_names:
            # Parallel-jaw variant: linear mapping to jaw positions.
            closed = float(getattr(self.spec, "jaw_closed_position", 0.0))
            open_ = float(getattr(self.spec, "jaw_open_position", 0.0))
            target = closed + (ap / 100.0) * (open_ - closed)
            for jname in jaw_names:
                qadr = self._joint_qaddrs[jname]
                aid = self._ctrl_addrs.get(jname)
                lo, hi = self.spec.ctrl_ranges[jname]
                target = min(max(target, lo), hi)
                data.qpos[qadr] = target
                if aid is not None:
                    data.ctrl[aid] = target
        else:
            # SO-101 hinge gripper: calibrated aperture -> angle mapping.
            from robots.so101.gripper_mapping import GripperMapping

            gm = GripperMapping.from_model(self.scene_path)
            angle = gm.aperture_to_angle(ap)
            lo, hi = self.spec.ctrl_ranges[self.spec.gripper_joint_name]
            angle = min(max(angle, lo), hi)
            data.qpos[self._gripper_qadr] = angle
            data.ctrl[self._gripper_aid] = angle

    def _gripper_aperture_from_state(self, data) -> float:
        """Read the current gripper aperture (0 = closed, 100 = open) from state."""
        jaw_names = getattr(self.spec, "gripper_joint_names", None)
        if jaw_names:
            # Parallel-jaw variant: inverse linear mapping.
            closed = float(getattr(self.spec, "jaw_closed_position", 0.0))
            open_ = float(getattr(self.spec, "jaw_open_position", 0.0))
            # Both jaws should be at the same position; read the first.
            qadr = self._joint_qaddrs[jaw_names[0]]
            pos = float(data.qpos[qadr])
            if open_ == closed:
                return 0.0
            return (pos - closed) / (open_ - closed) * 100.0
        else:
            # SO-101 hinge gripper: inverse calibrated mapping.
            from robots.so101.gripper_mapping import GripperMapping

            gm = GripperMapping.from_model(self.scene_path)
            grip_angle = float(data.qpos[self._gripper_qadr])
            return gm.angle_to_aperture(grip_angle)

    # -- qfrc / direct control (used by grasp planner for Franka lift phase) --

    def apply_qfrc(self, joint_forces: Dict[str, float]) -> None:
        """Apply direct forces/torques to joints via qfrc_applied.

        ``joint_forces`` maps joint name -> force/torque (N for slide,
        N·m for hinge). Values persist until clear_qfrc() is called or
        overwritten.
        """
        if self._data is None:
            return
        for name, force in joint_forces.items():
            if name in self._joint_qaddrs:
                qadr = self._joint_qaddrs[name]
                self._data.qfrc_applied[qadr] = float(force)

    def clear_qfrc(self) -> None:
        """Clear all applied joint forces."""
        if self._data is not None:
            self._data.qfrc_applied[:] = 0.0

    def set_ctrl(self, joint_name: str, value: float) -> None:
        """Set the ctrl value for a joint's position actuator."""
        if self._data is None or joint_name not in self._ctrl_addrs:
            return
        self._data.ctrl[self._ctrl_addrs[joint_name]] = float(value)

    def get_qpos(self, joint_name: str) -> float:
        """Return the current position of a joint."""
        if self._data is None or joint_name not in self._joint_qaddrs:
            return 0.0
        return float(self._data.qpos[self._joint_qaddrs[joint_name]])

    def set_qpos(self, joint_name: str, value: float) -> None:
        """Set a joint position directly (bypasses actuator)."""
        if self._data is None or joint_name not in self._joint_qaddrs:
            return
        self._data.qpos[self._joint_qaddrs[joint_name]] = float(value)

    def set_gripper_force(self, force: float) -> None:
        """Set the tendon-driven gripper actuator ctrl (e.g. Franka actuator8).

        Positive = squeeze (close fingers), negative = pull open. Range is
        actuator-specific (Franka: ±100 N).
        """
        if self._data is not None and self._tendon_actuator_aid is not None:
            self._data.ctrl[self._tendon_actuator_aid] = float(force)

    def step_qfrc(self, n_substeps: int = 1) -> None:
        """Step physics n_substeps times with current qfrc_applied in effect.

        Does not modify ctrl; intended for the qfrc-only lift phase where the
        arm is held by gravity compensation forces and the cube is lifted by
        direct joint torque.
        """
        if self._model is None or self._data is None:
            return
        for _ in range(n_substeps):
            mujoco.mj_step(self._model, self._data)
        self._timestamp += DT * n_substeps

    def get_state(self) -> State:
        """Return the current observable State without stepping."""
        if self._model is None or self._data is None:
            self.load()
        model, data = self._model, self._data

        joints = _joint_state(data, self._joint_qaddrs, self.spec.joint_names)

        # End-effector pose: gripper body position + optional site offset.
        ee_pos = np.asarray(data.body(self._ee_bid).xpos, dtype=float).copy()
        ee_quat = _quat_wxyz(data, self._ee_bid)
        if self._ee_site_id is not None:
            site_pos = np.asarray(model.site(self._ee_site_id).pos, dtype=float)
            site_quat = np.asarray(model.site(self._ee_site_id).quat, dtype=float)
            ee_pos = local_to_world(ee_pos, ee_quat, site_pos)

        # Gripper aperture: hinge gripper uses calibrated mapping;
        # parallel-jaw variant uses linear jaw position.
        gripper_aperture = self._gripper_aperture_from_state(data)

        cube_pos = None
        cube_vel = None
        if self._cube_qadr is not None:
            cube_pos = np.asarray(data.body(self._cube_jid).xpos, dtype=float).copy()
            # Freejoint: qpos[qadr:qadr+7] = pos(3) + quat(4); qvel[qadr:qadr+6] = vel(6)
            cube_vel = np.asarray(data.qvel[self._cube_qadr : self._cube_qadr + 3], dtype=float).copy()

        return State(
            version=STATE_VERSION,
            timestamp=self._timestamp,
            joints=joints,
            ee_position=ee_pos,
            ee_quat=ee_quat,
            gripper_aperture=gripper_aperture,
            cube_position=cube_pos,
            cube_velocity=cube_vel,
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self._model = None
        self._data = None


def _joint_state(data, qaddrs: Dict[str, int], names: List[str]) -> "JointState":
    from simulation.contracts import JointState

    positions: Dict[str, float] = {}
    velocities: Dict[str, float] = {}
    # qvel addressing: for a freejoint cube the dof addressing differs, but
    # robot joints are all 1-DOF hinges so qveladr == qposadr.
    for name in names:
        qadr = qaddrs[name]
        positions[name] = float(data.qpos[qadr])
        velocities[name] = float(data.qvel[qadr])
    return JointState(positions=positions, velocities=velocities)


__all__ = [
    "MuJoCoSim",
    "DEFAULT_SCENE",
    "DT",
    "SUBSTEPS",
]
