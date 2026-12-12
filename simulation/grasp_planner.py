"""EDGEGUARD Phase 5 — Grasp planner for Franka Panda.

Plans and executes grasp+lift for the Franka Panda in MuJoCoSim:

1. Approach: orientation-constrained DLS IK positions the gripper so the
   finger pads are below the cube bottom face (power grasp).
2. Grasp: gradually close fingers via qpos + tendon force.
3. Lift: qfrc-only control (gravity compensation + upward joint2 torque +
   finger squeeze) — position control alone cannot lift the cube.
4. Hold: maintain lift under gravity compensation.

All values match the validated Phase 4 configuration (KP, forceranges,
gravity comp, finger close force, joint2 lift force).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np

from simulation.contracts import Action
from simulation.ik import ik_position
from simulation.robot_interface import RobotInterface, RobotSpec

# --- Franka Panda constants (validated in Phase 4 feasibility probe) ---

ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]
ALL_JOINTS = ARM_JOINTS + FINGER_JOINTS

# Acceptance criteria (same as Phase 2 sweep)
MIN_JOINT_MARGIN_DEG = 5.0
MAX_EFFORT_RATIO = 0.90
LIFT_THRESHOLD_M = 0.02
CONTACT_MIN_COUNT = 1

# Qfrc-only lift parameters
FINGER_CLOSE_FORCE = 200.0  # N, qfrc_applied on finger joints during lift
JOINT2_LIFT_FORCE = 40.0    # N·m, direct upward force on joint2 during lift

# Hand target offset: finger base above cube center so pads reach cube bottom
HAND_ABOVE_CUBE_Z = 0.0884

# Grasp approach: pads target sits at cube_z + PAD_OFFSET_BELOW_CUBE_Z so pads
# end up below the cube bottom face (cube bottom = cube_z - 0.0075 for 15mm cube)
PAD_OFFSET_BELOW_CUBE_Z = 0.025

# Finger joint values: 0.0 = closed (grasping), 0.04 = open (40 mm separation)
FINGER_CLOSED_QPOS = 0.0
FINGER_OPEN_QPOS = 0.04

# Home configuration (from model keyframe)
HOME_QPOS = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04]

# Substeps per control step
SUBSTEPS = 5


@dataclass
class GraspResult:
    """Outcome of a single grasp+lift attempt."""

    success: bool
    cube_start_z: float
    cube_end_z: float
    lift_m: float
    contact_count: int
    min_contact_during_lift: int
    grasp_margin_deg: Optional[float]
    grasp_effort_ratio: Optional[float]
    lift_effort_ratio: Optional[float]
    reason: str
    approach_err: Optional[float] = None


class GraspPlanner:
    """Plans and executes grasp+lift for Franka Panda in MuJoCoSim."""

    def __init__(self, sim: RobotInterface, spec: RobotSpec) -> None:
        self.sim = sim
        self.spec = spec
        self.model = sim._model  # type: ignore[attr-defined]
        self.data = sim._data  # type: ignore[attr-defined]

        # Cache joint qpos addresses.
        self._jadr = {name: sim._joint_qaddrs[name] for name in ALL_JOINTS
                      if name in sim._joint_qaddrs}  # type: ignore[attr-defined]

        # Cache actuator ctrl addresses.
        self._aid = {name: sim._ctrl_addrs[name] for name in ALL_JOINTS
                     if name in sim._ctrl_addrs}  # type: ignore[attr-defined]

        # Tendon actuator for finger force.
        self._tendon_aid = sim._tendon_actuator_aid  # type: ignore[attr-defined]

        # Body / geom ids.
        self._hand_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._cube_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
        self._cube_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube")
        self._finger_bids = {
            "left_finger": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_finger"),
            "right_finger": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_finger"),
        }

        # Joint ranges dict (from spec).
        self._ranges = spec.joint_ranges

    # ----- low-level helpers -----

    def _reset_to_home(self) -> None:
        """Reset to home config (from model keyframe)."""
        for i, name in enumerate(ALL_JOINTS):
            if name in self._jadr:
                self.data.qpos[self._jadr[name]] = HOME_QPOS[i]
        self.data.qvel[:] = 0.0
        self.sim.clear_qfrc()
        self.sim.set_gripper_force(255.0)  # max tendon force
        mujoco.mj_forward(self.model, self.data)

    def _open_fingers(self) -> None:
        """Open fingers fully (joint value 0.04)."""
        self.data.qpos[self._jadr["finger_joint1"]] = FINGER_OPEN_QPOS
        self.data.qpos[self._jadr["finger_joint2"]] = FINGER_OPEN_QPOS
        self.sim.set_gripper_force(255.0)
        mujoco.mj_forward(self.model, self.data)

    def _hold_arm(self) -> None:
        """Set ctrl = qpos for all arm joints (position hold)."""
        for name in ARM_JOINTS:
            if name in self._aid:
                self.data.ctrl[self._aid[name]] = float(self.data.qpos[self._jadr[name]])

    def _close_fingers_gradual(self, n_steps: int = 300) -> None:
        """Gradually close fingers from open (0.04) to closed (0.0) via qpos.

        Holds arm position via position control (ctrl set once before the loop
        so the restoring force stays constant toward the grasp configuration).
        """
        self._hold_arm()
        f1_adr = self._jadr["finger_joint1"]
        f2_adr = self._jadr["finger_joint2"]
        for i in range(n_steps):
            q = FINGER_OPEN_QPOS * (1.0 - i / n_steps)  # 0.04 -> 0.0
            self.data.qpos[f1_adr] = q
            self.data.qpos[f2_adr] = q
            for _ in range(3):
                mujoco.mj_step(self.model, self.data)
        # Leave fingers at closed position.
        self.data.qpos[f1_adr] = FINGER_CLOSED_QPOS
        self.data.qpos[f2_adr] = FINGER_CLOSED_QPOS

    def _count_jaw_cube_contacts(self) -> int:
        """Count contact points between finger geoms and the cube."""
        count = 0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if (b1 in self._finger_bids.values() and g2 == self._cube_geom) or \
               (b2 in self._finger_bids.values() and g1 == self._cube_geom):
                count += 1
        return count

    def _joint_margin_deg(self) -> float:
        """Minimum joint-limit margin across arm joints (degrees)."""
        min_margin = float("inf")
        for name in ARM_JOINTS:
            lo, hi = self._ranges[name]
            q = float(self.data.qpos[self._jadr[name]])
            margin = min(q - lo, hi - q)
            min_margin = min(min_margin, margin)
        return float(np.degrees(min_margin))

    def _compute_gravity_comp(self) -> dict:
        """Compute gravity compensation offsets (ctrl = qpos + Tg/kp) for arm joints.

        Temporarily sets arm ctrl = qpos, zeroes velocity, runs mj_forward,
        reads qfrc_bias (gravity torque), then restores state.
        Returns {joint_name: offset_rad}.
        """
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        # Set arm ctrl = qpos, zero velocity.
        for name in ARM_JOINTS:
            if name in self._aid:
                self.data.ctrl[self._aid[name]] = float(self.data.qpos[self._jadr[name]])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        g = self.data.qfrc_bias.copy()

        # Restore state.
        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save

        offsets = {}
        for name in ARM_JOINTS:
            if name in self._aid:
                act_name = self.spec.joint_to_actuator(name)
                kp = self.spec.actuator_kp(act_name)
                Tg = float(g[self._jadr[name]])
                offsets[name] = Tg / kp if kp > 0 else 0.0
        return offsets

    def _effort_ratio(self, grav_torques: dict) -> float:
        """Max |Tg| / forcerange across arm joints."""
        max_ratio = 0.0
        for name, Tg in grav_torques.items():
            act_name = self.spec.joint_to_actuator(name)
            fr = self.spec.actuator_forcerange(act_name)
            hi = abs(fr[1])
            if hi > 0:
                max_ratio = max(max_ratio, abs(Tg) / hi)
        return max_ratio

    def _cube_z(self) -> float:
        return float(self.data.body(self._cube_bid).xpos[2])

    # ----- grasp phases -----

    def _approach(self, cube_pos: np.ndarray) -> tuple[bool, float]:
        """Run orientation-constrained IK to position pads below cube bottom.

        Returns (ok, approach_error).
        """
        self._reset_to_home()
        self._open_fingers()
        self._hold_arm()

        # Target: finger pads below cube bottom face.
        # Finger pads hang ~0.05m below finger base; targeting pads at
        # cube_z + PAD_OFFSET_BELOW_CUBE_Z places them under the cube bottom.
        target_mid = cube_pos + np.array([0.0, 0.0, PAD_OFFSET_BELOW_CUBE_Z])

        finger_mid = None
        hand_target = None
        approach_err = float("inf")

        for _ in range(4):
            if finger_mid is None:
                hand_target = cube_pos.copy()
                hand_target[2] += HAND_ABOVE_CUBE_Z
            else:
                err_vec = target_mid - finger_mid
                hand_target = hand_target + err_vec

            q_sol, iters, err = ik_position(
                self.model, self.data, hand_target, "hand", ARM_JOINTS,
                orient_axis=1, orient_target=[0.0, 1.0, 0.0],
                joint_ranges=self._ranges,
            )
            approach_err = float(err)

            # Apply IK solution.
            for i, name in enumerate(ARM_JOINTS):
                if name in self._jadr:
                    self.data.qpos[self._jadr[name]] = float(q_sol[i])
            self._hold_arm()
            mujoco.mj_forward(self.model, self.data)

            # Compute finger midpoint.
            fpos = []
            for fj in FINGER_JOINTS:
                fbid = self._finger_bids["left_finger" if fj == "finger_joint1" else "right_finger"]
                fpos.append(self.data.body(fbid).xpos.copy())
            finger_mid = (fpos[0] + fpos[1]) / 2.0

            if np.linalg.norm(target_mid - finger_mid) < 0.005:
                break

        return approach_err < 1e-4, approach_err

    def _grasp(self) -> tuple[bool, int]:
        """Close fingers and check for jaw-cube contact.

        Returns (contact, contact_count).
        """
        self._close_fingers_gradual(n_steps=300)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        contact_count = self._count_jaw_cube_contacts()
        return contact_count >= CONTACT_MIN_COUNT, contact_count

    def _lift(self, grav_torques: dict, cube_start_z: float) -> tuple[bool, float, int]:
        """Qfrc-only lift: gravity comp + joint2 lift + finger squeeze.

        Returns (lifted, max_lift_m, min_contact_during_lift).
        """
        j2_adr = self._jadr["joint2"]
        f1_adr = self._jadr["finger_joint1"]
        f2_adr = self._jadr["finger_joint2"]

        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        max_cube_z = cube_start_z
        min_contact = float("inf")

        for step_i in range(3000):
            # qfrc-only: ctrl = 0 on arm joints
            for name in ARM_JOINTS:
                if name in self._aid:
                    self.data.ctrl[self._aid[name]] = 0.0
            # Gravity compensation to hold arm in place
            for name in ARM_JOINTS:
                if name in self._aid:
                    self.data.qfrc_applied[self._jadr[name]] = grav_torques[name]
            # Extra upward force on joint2 for lift
            self.data.qfrc_applied[j2_adr] += JOINT2_LIFT_FORCE
            # Maintain finger squeeze
            self.data.qfrc_applied[f1_adr] = -FINGER_CLOSE_FORCE
            self.data.qfrc_applied[f2_adr] = -FINGER_CLOSE_FORCE

            for _ in range(SUBSTEPS):
                mujoco.mj_step(self.model, self.data)

            c = self._count_jaw_cube_contacts()
            min_contact = min(min_contact, c)
            cz = self._cube_z()
            max_cube_z = max(max_cube_z, cz)
            if cz - cube_start_z >= LIFT_THRESHOLD_M:
                break

            # Clear qfrc each step (reapplied next iteration)
            self.sim.clear_qfrc()

        lift_m = max_cube_z - cube_start_z
        return lift_m >= LIFT_THRESHOLD_M, lift_m, int(min_contact)

    def _hold(self, grav_torques: dict, cube_start_z: float) -> float:
        """Hold the lift under gravity compensation.

        Returns final lift_m after hold.
        """
        j2_adr = self._jadr["joint2"]
        f1_adr = self._jadr["finger_joint1"]
        f2_adr = self._jadr["finger_joint2"]

        self.data.qvel[:] = 0.0
        for _ in range(300):
            for name in ARM_JOINTS:
                if name in self._aid:
                    self.data.ctrl[self._aid[name]] = 0.0
                    self.data.qfrc_applied[self._jadr[name]] = grav_torques[name]
            self.data.qfrc_applied[j2_adr] = grav_torques["joint2"] + JOINT2_LIFT_FORCE
            self.data.qfrc_applied[f1_adr] = -FINGER_CLOSE_FORCE
            self.data.qfrc_applied[f2_adr] = -FINGER_CLOSE_FORCE
            mujoco.mj_step(self.model, self.data)

        return self._cube_z() - cube_start_z

    def _set_cube(self, pos: np.ndarray) -> None:
        """Set the cube body position (freejoint) directly."""
        cube_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "test_cube")
        cube_joint = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
        qadr = int(np.asarray(self.model.joint(cube_joint).qposadr).item())
        self.data.qpos[qadr:qadr + 3] = np.asarray(pos, dtype=float)
        self.data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self.data.qvel[qadr:qadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    # ----- public API -----

    def execute(self, cube_pos: np.ndarray) -> GraspResult:
        """Execute a full grasp+lift attempt at cube_pos (x, y, z in m).

        Returns a GraspResult with success/failure and diagnostics.
        """
        cube_pos = np.asarray(cube_pos, dtype=float)

        # --- Set cube to target position ---
        self._set_cube(cube_pos)

        # --- Phase 1: Approach ---
        approach_ok, approach_err = self._approach(cube_pos)
        if not approach_ok:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=cube_pos[2],
                lift_m=0.0, contact_count=0, min_contact_during_lift=0,
                grasp_margin_deg=None, grasp_effort_ratio=None,
                lift_effort_ratio=None,
                reason=f"approach IK failed (err={approach_err:.2e})",
                approach_err=approach_err,
            )

        # --- Phase 2: Grasp ---
        contact, contact_count = self._grasp()
        if not contact:
            cube_z_at_grasp = self._cube_z()
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=cube_z_at_grasp,
                lift_m=0.0, contact_count=contact_count,
                min_contact_during_lift=contact_count,
                grasp_margin_deg=None, grasp_effort_ratio=None,
                lift_effort_ratio=None,
                reason="no jaw-cube contact",
                approach_err=approach_err,
            )

        cube_z_at_grasp = self._cube_z()

        # Joint margin check at grasp.
        gm = self._joint_margin_deg()
        if gm < MIN_JOINT_MARGIN_DEG:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=cube_z_at_grasp,
                lift_m=0.0, contact_count=contact_count,
                min_contact_during_lift=contact_count,
                grasp_margin_deg=gm, grasp_effort_ratio=None,
                lift_effort_ratio=None,
                reason=f"grasp margin {gm:.1f} deg < {MIN_JOINT_MARGIN_DEG} deg",
                approach_err=approach_err,
            )

        # Gravity compensation + effort check at grasp.
        grasp_grav = self._compute_gravity_comp()
        grasp_effort = self._effort_ratio(grasp_grav)
        if grasp_effort >= MAX_EFFORT_RATIO:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=cube_z_at_grasp,
                lift_m=0.0, contact_count=contact_count,
                min_contact_during_lift=contact_count,
                grasp_margin_deg=gm, grasp_effort_ratio=grasp_effort,
                lift_effort_ratio=None,
                reason=f"grasp effort ratio {grasp_effort:.2f} >= {MAX_EFFORT_RATIO}",
                approach_err=approach_err,
            )

        # --- Phase 3: Lift ---
        lifted, lift_m, min_contact = self._lift(grasp_grav, cube_z_at_grasp)
        if not lifted:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=self._cube_z(),
                lift_m=lift_m, contact_count=contact_count,
                min_contact_during_lift=min_contact,
                grasp_margin_deg=gm, grasp_effort_ratio=grasp_effort,
                lift_effort_ratio=None,
                reason=f"cube not lifted (drift={lift_m*1000:.1f} mm)",
                approach_err=approach_err,
            )

        # --- Phase 4: Hold ---
        lift_m_after_hold = self._hold(grasp_grav, cube_z_at_grasp)

        # Effort check at hold.
        hold_grav = self._compute_gravity_comp()
        lift_effort = self._effort_ratio(hold_grav)
        if lift_effort >= MAX_EFFORT_RATIO:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=self._cube_z(),
                lift_m=lift_m_after_hold, contact_count=contact_count,
                min_contact_during_lift=min_contact,
                grasp_margin_deg=gm, grasp_effort_ratio=grasp_effort,
                lift_effort_ratio=lift_effort,
                reason=f"lift effort ratio {lift_effort:.2f} >= {MAX_EFFORT_RATIO}",
                approach_err=approach_err,
            )

        if lift_m_after_hold < LIFT_THRESHOLD_M:
            return GraspResult(
                success=False, cube_start_z=cube_pos[2], cube_end_z=self._cube_z(),
                lift_m=lift_m_after_hold, contact_count=contact_count,
                min_contact_during_lift=min_contact,
                grasp_margin_deg=gm, grasp_effort_ratio=grasp_effort,
                lift_effort_ratio=lift_effort,
                reason=f"cube not lifted after hold (drift={lift_m_after_hold*1000:.1f} mm)",
                approach_err=approach_err,
            )

        return GraspResult(
            success=True, cube_start_z=cube_pos[2], cube_end_z=self._cube_z(),
            lift_m=lift_m_after_hold, contact_count=contact_count,
            min_contact_during_lift=min_contact,
            grasp_margin_deg=gm, grasp_effort_ratio=grasp_effort,
            lift_effort_ratio=lift_effort,
            reason="feasible",
            approach_err=approach_err,
        )
