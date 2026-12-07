"""Launch the MuJoCo interactive viewer for the EDGEGUARD M0 scene.

Opens a GLFW window showing the SO-101 robot, table, cube, and camera.
Use this for visual inspection only — simulation stepping is independent
of rendering.

Run from the project root with the venv activated:
    python tools/scripts/view_scene.py

Controls (standard MuJoCo viewer):
  - Left drag: rotate camera
  - Right drag: zoom / pan
  - Scroll: zoom
  - Double-click: center on object
"""

from __future__ import annotations

import sys
import time

import mujoco

SCENE_PATH = "robots/so101/scene.xml"


def main() -> None:
    print("Loading scene:", SCENE_PATH)
    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)

    try:
        from mujoco import viewer
    except ImportError as e:
        print("ERROR: mujoco.viewer not available:", e)
        print("Interactive viewer requires GLFW. Offscreen rendering still works.")
        return

    print("Launching interactive viewer... (close the window to exit)")
    with viewer.launch_passive(model, data) as v:
        # Run simulation while viewer is open
        while v.is_running():
            mujoco.mj_step(model, data)
            v.sync()
            time.sleep(0.002)  # ~500 Hz cap

    print("Viewer closed.")


if __name__ == "__main__":
    main()
