"""Generate EDGEGUARD M0 scene.xml by composing the pristine upstream SO-101
robot model with EDGEGUARD scene elements (ground, table, cube, camera, light).

The upstream model in robots/so101/upstream/ is read-only and never modified.
This script produces robots/so101/scene.xml, a single loadable MJCF file whose
compiler meshdir resolves STL assets relative to scene.xml (robots/so101/ ->
robots/so101/upstream/assets/).

Run from the project root with the venv activated:
    python robots/so101/make_scene.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent  # robots/so101/
UPSTREAM = ROOT / "upstream"
ROBOT_XML = UPSTREAM / "so101_new_calib.xml"
OUT = ROOT / "scene.xml"

# EDGEGUARD scene elements inserted into the robot worldbody.
SCENE_WORLDBODY = """
        <!-- EDGEGUARD M0 scene: ground plane -->
        <geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane"
              material="ground" contype="1" conaffinity="1" />

        <!-- EDGEGUARD M0 scene: simple table (within robot reachable workspace) -->
        <body name="table" pos="0.20 0 0">
            <geom name="table_top" type="box" size="0.45 0.3 0.02" pos="0 0 0.20"
                  material="table" contype="1" conaffinity="1" />
            <geom name="table_leg_fl" type="box" size="0.02 0.02 0.10"
                  pos="0.42 0.27 0.10" material="table" contype="1" conaffinity="1" />
            <geom name="table_leg_fr" type="box" size="0.02 0.02 0.10"
                  pos="0.42 -0.27 0.10" material="table" contype="1" conaffinity="1" />
            <geom name="table_leg_bl" type="box" size="0.02 0.02 0.10"
                  pos="-0.42 0.27 0.10" material="table" contype="1" conaffinity="1" />
            <geom name="table_leg_br" type="box" size="0.02 0.02 0.10"
                  pos="-0.42 -0.27 0.10" material="table" contype="1" conaffinity="1" />
        </body>

        <!-- EDGEGUARD M0 scene: test cube (freejoint, graspable, within reach) -->
        <!-- Cube half-size 0.015 m (30 mm wide) to fit between gripper jaws.
             Center at z=0.25 so it sits on the table top (z=0.22). -->
        <body name="test_cube" pos="0.321 0.02 0.25">
            <joint name="cube_joint" type="free" />
            <geom name="cube" type="box" size="0.015 0.015 0.015" mass="0.5"
                  material="cube" contype="1" conaffinity="1" />
        </body>

        <!-- EDGEGUARD M0 scene: camera overlooking the table and cube -->
        <camera name="table_camera" pos="0.55 0 0.85"
                quat="0.6533 0.6533 -0.2706 0.2706" />

        <!-- EDGEGUARD M0 scene: overhead directional light -->
        <light pos="0 0 3.5" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"
               specular="0.2 0.2 0.2" />
"""

# EDGEGUARD scene asset elements appended to the asset block.
SCENE_ASSET = """
        <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0"
                 width="512" height="3072" />
        <material name="ground" rgba="0.2 0.3 0.4 1" />
        <material name="table" rgba="0.6 0.4 0.2 1" />
        <material name="cube" rgba="0.9 0.1 0.1 1" />
"""


def main() -> None:
    robot_xml = ROBOT_XML.read_text(encoding="utf-8")

    # Rename the model so it is clearly EDGEGUARD's scene.
    robot_xml = robot_xml.replace('model="so101_new_calib"', 'model="edgeguard_m0_scene"', 1)

    # Point meshdir at the assets dir relative to scene.xml (robots/so101/ ->
    # robots/so101/upstream/assets/). Upstream uses meshdir="assets" relative to
    # upstream/; since scene.xml lives one level up, we use "upstream/assets".
    robot_xml = robot_xml.replace(
        '<compiler angle="radian" meshdir="assets" autolimits="true"/>',
        '<compiler angle="radian" meshdir="upstream/assets" autolimits="true"/>',
        1,
    )

    # Insert scene elements before the closing worldbody tag.
    assert "</worldbody>" in robot_xml
    robot_xml = robot_xml.replace("</worldbody>", SCENE_WORLDBODY + "    </worldbody>", 1)

    # Insert scene assets before the closing asset tag.
    assert "</asset>" in robot_xml
    robot_xml = robot_xml.replace("</asset>", SCENE_ASSET + "  </asset>", 1)

    OUT.write_text(robot_xml, encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
