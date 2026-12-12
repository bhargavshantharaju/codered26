"""EDGEGUARD M1 — versioned state/action contract tests.

Behaviour under test: construction/versioning of State/Action/Observation
dataclasses, deep-copy semantics of State.copy(), gripper aperture semantics
(0=closed, 100=open), and NOOP_ACTION.

Module under test: simulation/contracts.py

Existing test files: tests/m0/test_so101_m0.py (M0, separate). No M1 tests
exist yet; this is the first M1 test file.

User instruction (verbatim): "Versioned state and action contracts" and
"automated tests" (M1 Core Simulation track).
"""

from __future__ import annotations

import numpy as np

from simulation.contracts import (
    ACTION_VERSION,
    STATE_VERSION,
    Action,
    JointState,
    NOOP_ACTION,
    Observation,
    State,
)


def test_state_defaults():
    s = State()
    assert s.version == STATE_VERSION
    assert s.timestamp == 0.0
    assert s.joints.positions == {}
    assert s.joints.velocities == {}
    assert np.array_equal(s.ee_position, np.zeros(3))
    assert np.array_equal(s.ee_quat, np.array([1.0, 0.0, 0.0, 0.0]))
    assert s.gripper_aperture == 100.0
    assert s.cube_position is None
    assert s.cube_velocity is None


def test_state_copy_is_deep():
    s = State(
        timestamp=1.5,
        joints=JointState(
            positions={"shoulder_pan": 0.5},
            velocities={"shoulder_pan": 0.1},
        ),
        ee_position=np.array([1.0, 2.0, 3.0]),
        ee_quat=np.array([0.0, 1.0, 0.0, 0.0]),
        gripper_aperture=0.0,
        cube_position=np.array([0.321, 0.02, 0.25]),
        cube_velocity=np.array([0.01, 0.0, 0.0]),
    )
    c = s.copy()
    assert c is not s
    assert c.version == STATE_VERSION
    assert c.timestamp == 1.5
    assert c.joints.positions["shoulder_pan"] == 0.5
    assert c.joints.velocities["shoulder_pan"] == 0.1
    assert c.joints.positions is not s.joints.positions
    assert np.array_equal(c.ee_position, s.ee_position)
    assert c.ee_position is not s.ee_position
    assert np.array_equal(c.ee_quat, s.ee_quat)
    assert c.gripper_aperture == 0.0
    assert np.array_equal(c.cube_position, [0.321, 0.02, 0.25])
    assert np.array_equal(c.cube_velocity, [0.01, 0.0, 0.0])
    # Mutating the copy must not affect the original.
    c.ee_position[0] = 999.0
    assert s.ee_position[0] == 1.0


def test_action_defaults():
    a = Action()
    assert a.version == ACTION_VERSION
    assert a.joint_positions == {}
    assert a.gripper_aperture is None
    assert a.max_joint_velocity is None
    assert a.max_joint_acceleration is None


def test_action_with_targets():
    a = Action(
        joint_positions={"shoulder_pan": 0.3, "elbow_flex": -0.2},
        gripper_aperture=50.0,
        max_joint_velocity=1.0,
        max_joint_acceleration=2.0,
    )
    assert a.joint_positions["shoulder_pan"] == 0.3
    assert a.joint_positions["elbow_flex"] == -0.2
    assert a.gripper_aperture == 50.0
    assert a.max_joint_velocity == 1.0
    assert a.max_joint_acceleration == 2.0


def test_gripper_aperture_semantics():
    # 0 = closed, 100 = open, per contract.
    closed = Action(gripper_aperture=0.0)
    open_ = Action(gripper_aperture=100.0)
    mid = Action(gripper_aperture=50.0)
    assert closed.gripper_aperture == 0.0
    assert open_.gripper_aperture == 100.0
    assert mid.gripper_aperture == 50.0


def test_noop_changes_nothing():
    assert NOOP_ACTION.joint_positions == {}
    assert NOOP_ACTION.gripper_aperture is None
    assert NOOP_ACTION.max_joint_velocity is None
    assert NOOP_ACTION.max_joint_acceleration is None


def test_observation_defaults():
    s = State()
    obs = Observation(state=s)
    assert obs.state is s
    assert obs.reward == 0.0
    assert obs.done is False
    assert obs.info == {}
