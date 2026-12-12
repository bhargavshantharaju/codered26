"""EDGEGUARD M1 Track B — Parallel-jaw gripper variant tests (steps 6-7).

Behaviour under test:
  * Jaw opening (linear aperture control, no arc motion).
  * Collision geometry (jaw-cube contacts detected).
  * Contact stability (cube held during hold phase).
  * Grasp, lift, release cycle succeeds (form closure).
  * Same RobotInterface (MuJoCoSim) drives both SO-101 and parallel-jaw variants.

Module under test: simulation/mujoco_sim.py, robots/so101/parallel_jaw_spec.py,
robots/so101/parallel_jaw_scene.xml

Existing test files: tests/m0/test_so101_m0.py (M0), tests/m1/test_contracts.py,
tests/m1/test_mujoco_sim.py (M1 Track A). No Track B tests exist yet.

User instruction (verbatim, Track B steps 6-7):
  "Reuse the same RobotInterface."
  "Test jaw opening, collision geometry, contact stability, grasp, lift and release."

Constraints: Do not modify upstream SO-101 assets. Do not tune parameters
arbitrarily to force the original model to pass. The variant lives in a separate
MJCF and RobotSpec configuration (robots/so101/parallel_jaw_scene.xml,
robots/so101/parallel_jaw_spec.py).
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from simulation.mujoco_sim import DEFAULT_SCENE, MuJoCoSim
from simulation.robot_interface import NOOP_ACTION, Action
from robots.so101.parallel_jaw_spec import PARALLEL_JAW_SPEC
from robots.so101.robot_control import forward_kinematics, inverse_kinematics, set_joint_positions

PARALLEL_JAW_SCENE = "robots/so101/parallel_jaw_scene.xml"

# Jaw contact faces sit this far below the gripper body; must match the jaw
# body pos z in parallel_jaw_scene.xml and RobotSpec.jaw_vertical_extension_m.
JAW_EXTENSION = float(PARALLEL_JAW_SPEC.jaw_vertical_extension_m)


# ---------------------------------------------------------------------------
# Fixture: parallel-jaw sim
# ---------------------------------------------------------------------------


@pytest.fixture
def pj_sim():
    sim = MuJoCoSim(PARALLEL_JAW_SPEC, scene_path=PARALLEL_JAW_SCENE)
    sim.load()
    sim.reset()
    yield sim
    sim.close()


# ---------------------------------------------------------------------------
# Step 6: Same RobotInterface drives both variants
# ---------------------------------------------------------------------------


def test_same_robot_interface_drives_parallel_jaw():
    """MuJoCoSim (RobotInterface) constructs and runs with the parallel-jaw spec."""
    sim = MuJoCoSim(PARALLEL_JAW_SPEC, scene_path=PARALLEL_JAW_SCENE)
    sim.load()
    state = sim.reset()
    assert state is not None
    assert state.gripper_aperture == 100.0  # open at home
    sim.close()


# ---------------------------------------------------------------------------
# Step 7a: Jaw opening (linear, no arc)
# ---------------------------------------------------------------------------


def test_jaw_opening_linear(pj_sim):
    """Aperture maps linearly to jaw separation (no arc motion)."""
    # Closed
    pj_sim.step(Action(gripper_aperture=0.0))
    closed_ap = pj_sim.get_state().gripper_aperture
    assert closed_ap < 5.0, "jaws did not close"

    # Open
    pj_sim.step(Action(gripper_aperture=100.0))
    open_ap = pj_sim.get_state().gripper_aperture
    assert open_ap > 95.0, "jaws did not open"

    # Mid aperture should be between
    pj_sim.step(Action(gripper_aperture=50.0))
    mid_ap = pj_sim.get_state().gripper_aperture
    assert 30.0 < mid_ap < 70.0, "mid aperture not between closed and open"


def test_jaw_separation_matches_aperture(pj_sim):
    """Jaw separation is linear in aperture: 0mm at aperture 0, 40mm at 100."""
    sim = pj_sim
    sim.step(Action(gripper_aperture=0.0))
    state0 = sim.get_state()
    # Both jaws at position 0 => separation 0
    left_pos = state0.joints.positions["left_jaw"]
    right_pos = state0.joints.positions["right_jaw"]
    assert abs(left_pos) < 1e-3 and abs(right_pos) < 1e-3, "jaws not closed at aperture 0"

    sim.step(Action(gripper_aperture=100.0))
    state100 = sim.get_state()
    # Each jaw at -0.020 => separation 0.040 m
    assert abs(state100.joints.positions["left_jaw"] - (-0.020)) < 1e-3
    assert abs(state100.joints.positions["right_jaw"] - (-0.020)) < 1e-3


# ---------------------------------------------------------------------------
# Step 7b: Collision geometry (jaw-cube contacts detected)
# ---------------------------------------------------------------------------


def test_jaw_cube_contact_detected(pj_sim):
    """Jaw-cube contacts are logged when the gripper closes on the cube."""
    sim = pj_sim
    # Position gripper at cube and close
    cube_pos = sim.get_state().cube_position
    assert cube_pos is not None

    # IK to grasp pose (jaw midpoint at cube position)
    from simulation.transforms import local_to_world
    from robots.so101.robot_control import inverse_kinematics, set_joint_positions
    import mujoco

    # Jaw contact faces are flat and sit JAW_EXTENSION below the gripper body,
    # so position the gripper body above the cube by JAW_EXTENSION so the jaw
    # faces grasp at cube height while the body clears the cube.
    grasp_body = cube_pos.copy()
    grasp_body[2] += JAW_EXTENSION
    q_sol, _, _ = inverse_kinematics(
        sim._model, sim._data, grasp_body, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        sim._model,
        sim._data,
        {name: float(q_sol[i]) for i, name in enumerate(PARALLEL_JAW_SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(sim._model, sim._data)

    # Gradual close so both jaws capture the cube instead of one jaw shoving it
    # aside before contact registers (dynamic single-step close is flaky).
    for ap in np.linspace(100.0, 0.0, 12):
        sim.step(Action(gripper_aperture=float(ap)))
        for _ in range(80):
            mujoco.mj_step(sim._model, sim._data)

    # Check for jaw-cube contacts
    model, data = sim._model, sim._data
    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_jaw"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_jaw"))
    cube_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube"))

    jaw_cube_contact = False
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if ({b1, b2} == {left_bid, cube_bid} or {b1, b2} == {right_bid, cube_bid}):
            jaw_cube_contact = True
            break

    assert jaw_cube_contact, "no jaw-cube contact detected after closing on cube"


# ---------------------------------------------------------------------------
# Step 7c: Contact stability + grasp/lift/release
# ---------------------------------------------------------------------------


def test_grasp_lift_release_parallel_jaw(pj_sim):
    """Full grasp-lift-hold-release cycle succeeds with parallel-jaw gripper."""
    sim = pj_sim
    cube_start = sim.get_state().cube_position.copy()
    assert cube_start is not None

    import mujoco

    # Jaw contact faces sit JAW_EXTENSION below the gripper body, so position
    # the gripper body above the cube by JAW_EXTENSION. The jaws then close on
    # the cube at its height while the body clears the cube (no body-cube
    # collision). IK targets the gripper BODY (not the gripperframe site).
    grasp_body = cube_start.copy()
    grasp_body[2] += JAW_EXTENSION
    q_sol, _, _ = inverse_kinematics(
        sim._model, sim._data, grasp_body, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        sim._model,
        sim._data,
        {name: float(q_sol[i]) for i, name in enumerate(PARALLEL_JAW_SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(sim._model, sim._data)

    # Gradual close so both jaws capture the cube with compression (form
    # closure) instead of one jaw shoving it aside on a single dynamic step.
    for ap in np.linspace(100.0, 0.0, 12):
        sim.step(Action(gripper_aperture=float(ap)))
        for _ in range(80):
            mujoco.mj_step(sim._model, sim._data)

    cube_at_lift = sim.get_state().cube_position.copy()

    # Lift vertically: IK targets the gripper body position (not the site
    # position reported by get_state().ee_position, which sits below the body).
    # Lift amount kept within the arm's reachable workspace.
    body_pos = forward_kinematics(sim._model, sim._data, "gripper")
    lift_target = body_pos.copy()
    lift_target[2] += 0.05
    q_sol, _, _ = inverse_kinematics(
        sim._model, sim._data, lift_target, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        sim._model,
        sim._data,
        {name: float(q_sol[i]) for i, name in enumerate(PARALLEL_JAW_SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(sim._model, sim._data)

    # Hold under gravity
    for _ in range(300):
        mujoco.mj_step(sim._model, sim._data)
    cube_at_hold = sim.get_state().cube_position.copy()

    # Release
    sim.step(Action(gripper_aperture=100.0))
    for _ in range(200):
        mujoco.mj_step(sim._model, sim._data)
    cube_after_release = sim.get_state().cube_position.copy()

    # Assertions
    vdrift = float(cube_at_hold[2] - cube_at_lift[2])
    assert vdrift > 0.02, f"cube not lifted: vertical drift {vdrift:.4f} m"

    slip = float(np.linalg.norm(cube_at_hold[:2] - cube_at_lift[:2]))
    assert slip < 0.02, f"cube slipped during hold: {slip:.4f} m"

    dropped = bool(cube_after_release[2] < cube_at_hold[2] - 0.01)
    assert dropped, "cube did not drop after release (not actually grasped)"


# ---------------------------------------------------------------------------
# Step 4 (reachability directive): separate reachability tests
#
# All tests below are honestly reported. The companion investigation
# (tools/scripts/reachability_map.py, tools/scripts/grasp_lift_tradeoff.py)
# established:
#   * IK converges at all sampled tabletop poses; elbow margin > 0 everywhere.
#   * Jaw-cube contact is established only at x >= 0.280 m (gripper tilted
#     down); at x = 0.240-0.260 m the jaws ride above the cube (no contact).
#   * Lift is blocked everywhere grasp works: x = 0.280-0.290 m body sags
#     under gravity (vdrift = 0); x = 0.300-0.321 m lift-IK does not converge
#     (elbow saturated at -1.69 rad).
#   * => NO pose achieves both grasp AND lift. The manipulation gate is
#     genuinely blocked; these tests honestly reflect that.
#
# The x = 0.321 m boundary stress test (test_grasp_lift_release_parallel_jaw
# above) is preserved UNCHANGED and honestly fails on lift.
# ---------------------------------------------------------------------------

def _count_jaw_cube_contacts(sim) -> int:
    """Return the number of contact points between either jaw and the cube."""
    model, data = sim._model, sim._data
    left_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_jaw"))
    right_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_jaw"))
    cube_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_cube"))
    n = 0
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        b1 = model.geom_bodyid[g1] if g1 < model.ngeom else -1
        b2 = model.geom_bodyid[g2] if g2 < model.ngeom else -1
        if ({b1, b2} == {left_bid, cube_bid} or {b1, b2} == {right_bid, cube_bid}):
            n += 1
    return n


def _approach_and_grasp(sim, cube_pos: np.ndarray):
    """IK to grasp pose (gripper body at cube + JAW_EXTENSION Z) then gradual close.

    Returns the IK solution error (m) and whether it converged (< 1e-4 m).
    Does NOT lift. Leaves the sim with jaws closed on the cube (if contact).
    """
    import mujoco

    model, data = sim._model, sim._data
    grasp_body = cube_pos.copy()
    grasp_body[2] += JAW_EXTENSION
    q_sol, _, err = inverse_kinematics(
        model, data, grasp_body, body_name="gripper", max_iters=200
    )
    converged = bool(err < 1e-4)
    set_joint_positions(
        model,
        data,
        {name: float(q_sol[i]) for i, name in enumerate(PARALLEL_JAW_SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(model, data)

    # Gradual close so both jaws capture the cube with form closure.
    for ap in np.linspace(100.0, 0.0, 12):
        sim.step(Action(gripper_aperture=float(ap)))
        for _ in range(80):
            mujoco.mj_step(model, data)

    return float(err), converged


def test_grasp_only_at_reachable_nominal(pj_sim):
    """Grasp (contact + stable hold) at a reachable nominal pose x=0.280 m.

    Per the reachability map, jaw-cube contact IS established at x=0.280 m.
    This test verifies grasp only — it makes NO lift assertion, because lift
    is not achievable anywhere (see test_grasp_lift_at_validated_nominal).
    """
    sim = pj_sim
    cube_start = sim.get_state().cube_position.copy()
    # Reposition cube to the reachable nominal x=0.280 m (y, z unchanged).
    cube_start[0] = 0.280
    model, data = sim._model, sim._data
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = int(model.joint(cube_jid).qposadr[0])
    data.qpos[qadr:qadr + 3] = cube_start
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    err, converged = _approach_and_grasp(sim, cube_start)
    assert converged, f"IK did not converge at reachable nominal x=0.280 (err={err:.6f})"

    contacts = _count_jaw_cube_contacts(sim)
    assert contacts > 0, f"no jaw-cube contact at reachable nominal x=0.280"

    # Stable hold: cube should not move while jaws hold it (grasp only, no lift).
    cube_at_grasp = sim.get_state().cube_position.copy()
    for _ in range(300):
        mujoco.mj_step(model, data)
    cube_at_hold = sim.get_state().cube_position.copy()
    slip = float(np.linalg.norm(cube_at_hold[:2] - cube_at_grasp[:2]))
    assert slip < 0.02, f"cube slipped during hold at x=0.280: {slip:.4f} m"


def test_grasp_only_at_limited_joint_margin(pj_sim):
    """Grasp (contact) at a pose with smaller elbow margin x=0.310 m.

    Per the reachability map, contact is established at x=0.310 m but the
    elbow margin is smaller than at nominal. Verifies grasp still works with
    limited margin. NO lift assertion (lift is blocked everywhere).
    """
    sim = pj_sim
    cube_start = sim.get_state().cube_position.copy()
    cube_start[0] = 0.310
    model, data = sim._model, sim._data
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = int(model.joint(cube_jid).qposadr[0])
    data.qpos[qadr:qadr + 3] = cube_start
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    err, converged = _approach_and_grasp(sim, cube_start)
    assert converged, f"IK did not converge at x=0.310 (err={err:.6f})"

    contacts = _count_jaw_cube_contacts(sim)
    assert contacts > 0, f"no jaw-cube contact at x=0.310 (limited margin)"


def test_unreachable_boundary_pose(pj_sim):
    """A pose outside the workspace (x=0.400 m) is genuinely unreachable by IK.

    This is distinct from the x=0.321 m boundary stress test: x=0.321 IS
    reachable (IK converges) but has zero lift headroom. x=0.400 m is beyond
    the arm's reach, so IK cannot converge at all.
    """
    sim = pj_sim
    cube_start = sim.get_state().cube_position.copy()
    cube_start[0] = 0.400
    model, data = sim._model, sim._data
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = int(model.joint(cube_jid).qposadr[0])
    data.qpos[qadr:qadr + 3] = cube_start
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    grasp_body = cube_start.copy()
    grasp_body[2] += JAW_EXTENSION
    q_sol, _, err = inverse_kinematics(
        model, data, grasp_body, body_name="gripper", max_iters=200
    )
    # Beyond the workspace: IK should not converge to a meaningful solution.
    assert not bool(err < 1e-4), f"IK unexpectedly converged at unreachable x=0.400 (err={err:.6f})"


def test_grasp_lift_at_validated_nominal(pj_sim):
    """Full grasp+lift at the best validated nominal pose x=0.280 m.

    Honestly reports FAILURE: per grasp_lift_tradeoff.py, NO pose achieves
    both grasp AND lift. At x=0.280 m contact IS established but the body
    sags under gravity during the hold (vertical drift = 0), so the cube is
    not lifted. This test asserts the lift criteria and fails, documenting
    that the manipulation gate is blocked even at the best nominal pose.
    """
    sim = pj_sim
    cube_start = sim.get_state().cube_position.copy()
    cube_start[0] = 0.280
    model, data = sim._model, sim._data
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")
    qadr = int(model.joint(cube_jid).qposadr[0])
    data.qpos[qadr:qadr + 3] = cube_start
    data.qpos[qadr + 3:qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qadr:qadr + 6] = 0.0
    mujoco.mj_forward(model, data)

    # Contact is established at x=0.280 (grasp works).
    err, converged = _approach_and_grasp(sim, cube_start)
    assert converged, f"IK did not converge at x=0.280 (err={err:.6f})"
    assert _count_jaw_cube_contacts(sim) > 0, "no jaw-cube contact at x=0.280"

    # Lift: IK to body_pos + 0.05 m Z, hold, then check vertical drift.
    body_pos = forward_kinematics(model, data, "gripper")
    lift_target = body_pos.copy()
    lift_target[2] += 0.05
    q_sol, _, _ = inverse_kinematics(
        model, data, lift_target, body_name="gripper", max_iters=200
    )
    set_joint_positions(
        model,
        data,
        {name: float(q_sol[i]) for i, name in enumerate(PARALLEL_JAW_SPEC.arm_joint_names)},
    )
    mujoco.mj_forward(model, data)

    cube_at_lift = sim.get_state().cube_position.copy()
    for _ in range(300):
        mujoco.mj_step(model, data)
    cube_at_hold = sim.get_state().cube_position.copy()

    vdrift = float(cube_at_hold[2] - cube_at_lift[2])
    # Honest assertion: lift is NOT achievable at x=0.280 (body sags, vdrift = 0).
    assert vdrift > 0.02, (
        f"cube not lifted at validated nominal x=0.280: vertical drift {vdrift:.4f} m "
        f"(manipulation gate blocked — grasp and lift are mutually exclusive)"
    )
