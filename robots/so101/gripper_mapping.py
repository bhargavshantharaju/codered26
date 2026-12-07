"""Calibrated geometric aperture <-> hinge-angle mapping for the SO-101 gripper.

The upstream SO-101 MuJoCo model uses a **hinge-based** gripper joint
(``gripper`` on body ``moving_jaw_so101_v1``, range approx. [-0.1745, 1.7453] rad).
LeRobot represents gripper aperture as a **linear 0-100 convention** (0 = fully
closed, 100 = fully open). This module implements a calibrated geometric mapping
between the two.

Design
------
The jaw-tip separation is a **non-linear** function of the hinge angle (the
moving jaw rotates around a fixed axis, so the tips describe an arc). We
therefore do NOT linearly interpolate hinge angle from aperture. Instead:

  1. Calibrate: sample the actual joint-angle range, compute jaw-tip separation
     at each sampled angle via MuJoCo forward kinematics, building an
     (angle, separation) lookup table.
  2. aperture -> separation: linear in aperture (0% = closed separation,
     100% = open separation).
  3. separation -> angle: inverse lookup on the calibrated table (monotonic,
     so the inverse is well defined).

This guarantees that equal aperture steps produce equal jaw-tip separation
steps, which is the physically meaningful convention.

Coordinate & sign conventions
-----------------------------
* Lengths: metres (m). Angles: radians (rad).
* Positive hinge angle = jaw opening (separation increases with angle).
* Aperture 0 = fully closed (minimum jaw-tip separation).
* Aperture 100 = fully open (maximum jaw-tip separation).
* The moving-jaw tip point is the min-z vertex of the ``moving_jaw_so101_v1``
  mesh (the bottom edge where contact occurs). The fixed-jaw tip point is the
  nearest vertex on the ``sts3215_03a_v1`` mesh (gripper body) at the same
  contact level. Both are expressed in their respective body-local frames and
  transformed to world via MuJoCo forward kinematics at calibration time.

Invalid inputs
--------------
* ``aperture_to_angle`` clamps aperture to [0, 100].
* ``angle_to_aperture`` clamps angle to the calibrated joint range.
* Out-of-range inputs are never silently extrapolated.

Usage
-----
    from gripper_mapping import GripperMapping
    gm = GripperMapping.from_model("robots/so101/scene.xml")
    angle = gm.aperture_to_angle(50.0)      # mid-aperture -> hinge angle (rad)
    aperture = gm.angle_to_aperture(angle)  # hinge angle -> aperture (0-100)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import mujoco
import numpy as np


@dataclass
class CalibrationPoint:
    angle: float          # hinge angle in radians
    separation: float     # jaw-tip separation in metres


class GripperMapping:
    """Calibrated aperture <-> hinge-angle mapping for the SO-101 gripper."""

    def __init__(
        self,
        calibration_points: List[CalibrationPoint],
        closed_angle: float,
        open_angle: float,
        closed_separation: float,
        open_separation: float,
    ) -> None:
        if len(calibration_points) < 2:
            raise ValueError("need at least 2 calibration points")
        # Verify monotonicity of separation vs angle (required for a valid inverse).
        seps = [p.separation for p in calibration_points]
        angs = [p.angle for p in calibration_points]
        if not all(b > a for a, b in zip(angs, angs[1:])):
            raise ValueError("calibration angles must be strictly increasing")
        if not all(b > a for a, b in zip(seps, seps[1:])):
            raise ValueError(
                "jaw-tip separation must be strictly increasing with angle "
                "(mapping is not monotonic)"
            )
        self._points = calibration_points
        self._angles = np.array([p.angle for p in calibration_points])
        self._separations = np.array([p.separation for p in calibration_points])
        self.closed_angle = float(closed_angle)
        self.open_angle = float(open_angle)
        self.closed_separation = float(closed_separation)
        self.open_separation = float(open_separation)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def aperture_to_angle(self, aperture: float) -> float:
        """Map aperture (0 = closed, 100 = open) to hinge angle (rad)."""
        a = float(aperture)
        if a < 0.0:
            a = 0.0
        elif a > 100.0:
            a = 100.0
        target_sep = self.closed_separation + (a / 100.0) * (
            self.open_separation - self.closed_separation
        )
        return float(np.interp(target_sep, self._separations, self._angles))

    def angle_to_aperture(self, angle: float) -> float:
        """Map hinge angle (rad) to aperture (0 = closed, 100 = open)."""
        ang = float(angle)
        if ang <= self.closed_angle:
            return 0.0
        if ang >= self.open_angle:
            return 100.0
        sep = float(np.interp(ang, self._angles, self._separations))
        if self.open_separation == self.closed_separation:
            return 0.0
        return float((sep - self.closed_separation) / (self.open_separation - self.closed_separation) * 100.0)

    def separation_at_angle(self, angle: float) -> float:
        """Jaw-tip separation (m) at a given hinge angle (rad), via lookup."""
        return float(np.interp(angle, self._angles, self._separations))

    def separation_at_aperture(self, aperture: float) -> float:
        """Jaw-tip separation (m) at a given aperture (0-100)."""
        return self.separation_at_angle(self.aperture_to_angle(aperture))

    # ------------------------------------------------------------------
    # Calibration from a MuJoCo model
    # ------------------------------------------------------------------
    @classmethod
    def from_model(
        cls,
        model_path: str,
        num_samples: int = 41,
        moving_jaw_mesh_name: str = "moving_jaw_so101_v1",
        fixed_jaw_mesh_name: str = "sts3215_03a_v1",
    ) -> "GripperMapping":
        """Calibrate the mapping by loading ``model_path`` and sampling the
        gripper joint across its range, computing jaw-tip separation at each
        sample via MuJoCo forward kinematics.

        The moving-jaw tip is taken as the min-z vertex of the moving-jaw mesh
        (the contact edge). The fixed-jaw tip is the nearest vertex on the
        fixed-jaw mesh at the same contact level. Both are body-local points
        transformed to world at calibration time.

        The closed/open *angle* endpoints are taken from the gripper actuator's
        ctrl range (the valid command range), not the raw joint range. The joint
        range and ctrl range can differ by rounding (e.g. -0.174533 vs -0.17453),
        so using the ctrl range guarantees aperture 0/100 map to commandable
        angles.
        """
        model = mujoco.MjModel.from_xml_path(model_path)
        data = mujoco.MjData(model)

        # Locate bodies, joints, and the gripper actuator.
        gripper_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
        gripper_qadr = int(model.joint(gripper_jid).qposadr[0])
        joint_angle_min = float(model.joint(gripper_jid).range[0])
        joint_angle_max = float(model.joint(gripper_jid).range[1])

        gripper_aid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper"
        )
        ctrl_min = float(model.actuator(gripper_aid).ctrlrange[0])
        ctrl_max = float(model.actuator(gripper_aid).ctrlrange[1])

        gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        moving_bid = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, moving_jaw_mesh_name
        )

        # --- Moving-jaw tip: min-z vertex of the moving-jaw mesh (body-local) ---
        mv_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, moving_jaw_mesh_name)
        mv_adr = int(model.mesh(mv_id).vertadr[0])
        mv_num = int(model.mesh(mv_id).vertnum[0])
        mv_verts = model.mesh_vert[mv_adr : mv_adr + mv_num]  # body-local frame

        # moving_jaw body pose relative to gripper body (constant offset/quat).
        # Read from model: body pos/quat relative to parent.
        moving_body_pos = model.body_pos[moving_bid].copy()
        moving_body_quat = model.body_quat[moving_bid].copy()  # wxyz

        # --- Fixed-jaw tip: nearest vertex on fixed-jaw mesh at contact level ---
        fv_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, fixed_jaw_mesh_name)
        fv_adr = int(model.mesh(fv_id).vertadr[0])
        fv_num = int(model.mesh(fv_id).vertnum[0])
        fv_verts = model.mesh_vert[fv_adr : fv_adr + fv_num]  # gripper-body-local frame

        # Transform moving-jaw vertices into gripper-body frame to find the
        # contact level (min z), then find the nearest fixed-jaw vertex.
        def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
            w, x, y, z = q
            t = 2.0 * np.cross(q[1:], v)
            return v + w * t + np.cross(q[1:], t)

        mv_in_gripper = moving_body_pos + np.array(
            [quat_rotate(moving_body_quat, v) for v in mv_verts]
        )
        min_z_idx = int(np.argmin(mv_in_gripper[:, 2]))
        contact_level_z = float(mv_in_gripper[min_z_idx, 2])
        moving_tip_local = mv_verts[min_z_idx].copy()

        # Nearest fixed-jaw vertex at the same contact level (within a band).
        z_band = 0.015
        z_mask = np.abs(fv_verts[:, 2] - contact_level_z) < z_band
        if np.any(z_mask):
            cand = fv_verts[z_mask]
            d_xy = np.linalg.norm(cand[:, :2] - mv_in_gripper[min_z_idx, :2], axis=1)
            fixed_tip_local = cand[int(np.argmin(d_xy))].copy()
        else:
            # Fallback: nearest fixed-jaw vertex to the moving tip in gripper frame.
            d_all = np.linalg.norm(fv_verts - mv_in_gripper[min_z_idx], axis=1)
            fixed_tip_local = fv_verts[int(np.argmin(d_all))].copy()

        # --- Sample angles, compute separation via forward kinematics ---
        angles = np.linspace(ctrl_min, ctrl_max, num_samples)
        points: List[CalibrationPoint] = []
        for ang in angles:
            data.qpos[gripper_qadr] = float(ang)
            mujoco.mj_forward(model, data)
            grip_mat = data.body(gripper_bid).xmat.reshape(3, 3)
            grip_pos = data.body(gripper_bid).xpos
            move_mat = data.body(moving_bid).xmat.reshape(3, 3)
            move_pos = data.body(moving_bid).xpos
            moving_tip_world = move_pos + move_mat @ moving_tip_local
            fixed_tip_world = grip_pos + grip_mat @ fixed_tip_local
            sep = float(np.linalg.norm(moving_tip_world - fixed_tip_world))
            points.append(CalibrationPoint(angle=float(ang), separation=sep))

        closed_sep = points[0].separation
        open_sep = points[-1].separation

        return cls(
            calibration_points=points,
            closed_angle=ctrl_min,
            open_angle=ctrl_max,
            closed_separation=closed_sep,
            open_separation=open_sep,
        )


def verify_monotonicity(mapping: GripperMapping, num_checks: int = 50) -> Tuple[bool, float]:
    """Verify that aperture -> angle -> aperture is identity (within tolerance)
    and that separation is monotonic in aperture.

    Returns (ok, max_error_deg).
    """
    angles = np.linspace(mapping.closed_angle, mapping.open_angle, num_checks)
    max_err = 0.0
    prev_sep = -1.0
    for ang in angles:
        ap = mapping.angle_to_aperture(ang)
        ang_back = mapping.aperture_to_angle(ap)
        err = abs(ang_back - ang)
        if err > max_err:
            max_err = err
        sep = mapping.separation_at_angle(ang)
        if sep <= prev_sep:
            return False, max_err
        prev_sep = sep
    ok = max_err < 1e-6
    return ok, max_err


if __name__ == "__main__":
    import json

    gm = GripperMapping.from_model("robots/so101/scene.xml")
    ok, err = verify_monotonicity(gm)
    print("closed angle: %.6f rad (%.2f deg)" % (gm.closed_angle, np.degrees(gm.closed_angle)))
    print("open angle:   %.6f rad (%.2f deg)" % (gm.open_angle, np.degrees(gm.open_angle)))
    print("closed sep:   %.6f m" % gm.closed_separation)
    print("open sep:     %.6f m" % gm.open_separation)
    print("monotonic OK: %s  max round-trip err: %.2e rad" % (ok, err))
    print()
    print("%10s %12s %12s %12s" % ("aperture", "angle_deg", "sep_m", "roundtrip_ap"))
    for ap in (0, 10, 25, 50, 75, 90, 100):
        ang = gm.aperture_to_angle(ap)
        sep = gm.separation_at_aperture(ap)
        ap_back = gm.angle_to_aperture(ang)
        print("%10.1f %12.3f %12.5f %12.2f" % (ap, np.degrees(ang), sep, ap_back))
    print()
    # Invalid input handling
    print("aperture -10  -> angle %.6f (clamped to 0)" % gm.aperture_to_angle(-10.0))
    print("aperture 150  -> angle %.6f (clamped to 100)" % gm.aperture_to_angle(150.0))
    print("angle -999    -> aperture %.2f (clamped to 0)" % gm.angle_to_aperture(-999.0))
    print("angle 999     -> aperture %.2f (clamped to 100)" % gm.angle_to_aperture(999.0))
