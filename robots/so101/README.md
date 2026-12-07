# SO-101 — EDGEGUARD Vendored Robot Model

This directory holds the SO-101 follower-arm robot model used by EDGEGUARD, plus
EDGEGUARD-specific scene and robot-spec files.

## Layout

| Path | Purpose |
|------|---------|
| `upstream/` | Unchanged vendored copy of TheRobotStudio/SO-ARM100 `Simulation/SO101/` at commit `141aea7`. See `ATTRIBUTION.md` and `upstream/LICENSE` (Apache 2.0). |
| `scene.xml` | EDGEGUARD's initial MuJoCo scene: SO-101 robot + ground plane + table + test cube + camera + lighting. |
| `gripper_mapping.py` | Calibrated geometric aperture↔hinge-angle mapping module (M0 Step 6). |
| `robot_spec.py` | RobotSpec describing the SO-101's actual joints, actuators, limits, sites (M0 Step 5). |

## Conventions

- MuJoCo uses meters and radians.
- The SO-101 uses the **new calibration**: each arm joint's zero is at the middle of its range.
- Gripper: hinge-based in the upstream model; mapped to a linear 0–100 aperture convention in EDGEGUARD.

## Loading the model

From the project root, with the venv activated:

```python
import mujoco
m = mujoco.MjModel.from_xml_file("robots/so101/scene.xml")
```

The scene XML's `meshdir` resolves STL assets relative to the XML file location, so
the scene must be loaded with `from_xml_file` using this path (not `from_xml_string`).
