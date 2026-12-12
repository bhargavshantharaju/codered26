"""Create Franka Panda scene.xml from panda.xml + table + cube + gripper site."""
import re

with open('robots/franka_panda/panda.xml') as f:
    content = f.read()

# 1. Add a gripper site to the hand body
hand_open = '<body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">'
site_add = hand_open + '\n                      <site name="gripper" pos="0 0 0.02" quat="1 0 0 0"/>'
assert hand_open in content, "hand body not found"
content = content.replace(hand_open, site_add, 1)

# 2. Add table + cube bodies before </worldbody>
table_cube = '''
    <body name="table" pos="0.6 0 0">
        <geom name="table_top" type="box" size="0.45 0.3 0.02" pos="0 0 0.20"
              material="table" contype="1" conaffinity="5" />
    </body>

    <body name="test_cube" pos="0.9 0.02 0.25">
        <joint name="cube_joint" type="free" />
        <geom name="cube" type="box" size="0.015 0.015 0.015" mass="0.1"
              material="cube" contype="1" conaffinity="1" friction="5 0.5 0.5"/>
    </body>
'''
assert '</worldbody>' in content
content = content.replace('</worldbody>', table_cube + '\n    </worldbody>', 1)

# 3. Add table/cube materials to asset section
asset_add = '''
    <material name="table" rgba="0.6 0.4 0.2 1"/>
    <material name="cube" rgba="0.9 0.1 0.1 1"/>'''
anchor = '    <material class="panda" name="green" rgba="0 1 0 1"/>'
assert anchor in content
content = content.replace(anchor, anchor + asset_add, 1)

with open('robots/franka_panda/scene.xml', 'w') as f:
    f.write(content)

print("scene.xml written successfully")
