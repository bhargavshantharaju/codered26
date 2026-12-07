# SO-101 Robot Model — Upstream Attribution

## Source

The SO-101 robot MuJoCo/URDF model files in `robots/so101/upstream/` are vendored
from the official upstream repository:

- **Repository:** https://github.com/TheRobotStudio/SO-ARM100
- **Pinned commit:** `141aea7bcac2744d92998e30268c413202a56f96`
- **Short SHA:** `141aea7`
- **Directory vendored:** `Simulation/SO101/` (the SO101 follower-arm MuJoCo description)

## License

The upstream model is distributed under the **Apache License, Version 2.0**.
A copy of the license is included at `robots/so101/upstream/LICENSE`.

## EDGEGUARD usage

- The files under `robots/so101/upstream/` are **unchanged copies** of the upstream
  model. They are **not modified in place**.
- EDGEGUARD's own scene, robot spec, and gripper-mapping code live outside
  `upstream/` (in `robots/so101/` root and `simulation/`), so upstream files remain
  separable and can be refreshed from the pinned commit.

## Notes from upstream README

- The MuJoCo description supports two calibrations: **new** (default, joint zero at
  middle of range) and **old** (joint zero at fully extended horizontal). EDGEGUARD
  uses the **new calibration** (`so101_new_calib.xml`) as the primary model.
- The upstream gripper is **hinge-based**. LeRobot represents gripper aperture as a
  linear 0–100 convention. EDGEGUARD implements a calibrated geometric aperture↔angle
  mapping (see `robots/so101/gripper_mapping.py`) rather than assuming linear
  interpolation in hinge angle.
- Base collision meshes were removed upstream due to problematic collision behavior
  during simulation and planning.
