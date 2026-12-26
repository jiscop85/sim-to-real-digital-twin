"""Robot, controller and simulation."""

import json

import mujoco
import numpy as np
import pytest

from twin import core, robot, transfer

XML = core.ROOT / "models/quadruped.xml"
POLICIES = json.loads((core.ROOT / "results/policies.json").read_text())
POLICY = np.array(POLICIES["twin, varied/0"]["policy"])


@pytest.fixture(scope="module")
def machine():
    return core.Robot(servos=transfer.servos())


def test_model_file_is_up_to_date():
    assert XML.read_text() == robot.xml()


def test_kinematics_agree_with_mujoco():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(50):
        data.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]
        q = np.stack([rng.uniform(-0.5, 0.5, 4), rng.uniform(0, 1.2, 4), rng.uniform(-2, -0.5, 4)], 1)
        data.qpos[7:] = q.ravel()
        mujoco.mj_forward(model, data)
        for leg, name in enumerate(robot.LEGS):
            foot = data.geom(f"{name}_foot").xpos - data.body(f"{name}_abduction").xpos
            np.testing.assert_allclose(core.fk(leg % 2 == 0, q[leg]), foot, atol=1e-9)


def test_same_seed_gives_the_same_walk(machine):
    world = transfer.unseen(np.random.default_rng(1))
    a = machine.walk(POLICY, np.stack([world] * 4), [0.3, 0], 3, threads=1)
    b = machine.walk(POLICY, np.stack([world] * 4), [0.3, 0], 3, threads=2)
    for k in a:
        assert np.ptp(a[k]) == 0
        np.testing.assert_array_equal(a[k], b[k])


def test_robot_stands_still_without_a_command(machine):
    still = np.zeros(core.POLICY)
    still[[4, 5, 3, 17]] = -1, 0, -1, -1  # no stride, small steps
    r = machine.walk(still, transfer.nominal("classical"), [0, 0], 5)
    assert r["fell"][0] == 0 and abs(r["speed"][0]) < 0.05


def test_trained_controller_follows_the_command(machine):
    r = machine.walk(POLICY, transfer.nominal("classical"), [[s, 0] for s in transfer.SPEEDS], 8)
    assert not r["fell"].any()
    assert np.all(np.diff(r["speed"]) > 0.05)


def test_hot_motors_stop_the_robot(machine):
    """The safety filter is part of the loop: at 70 degrees it must refuse to walk."""
    r = machine.walk(POLICY, core.world(model=[3, 4, 5] * 4, celsius=70), [0.3, 0], 5)
    assert r["fell"][0] == 1 and r["time"][0] < 0.1


def test_unknown_setting_is_refused():
    with pytest.raises(TypeError):
        core.world(frictoin=1)


def test_test_worlds_use_servos_that_training_never_sees():
    rng = np.random.default_rng(0)
    trained = {int(m) for _ in range(20) for k in transfer.FIRST for m in transfer.varied(k, rng)[:12]}
    tested = {int(m) for _ in range(20) for m in transfer.unseen(rng)[:12]}
    assert trained == set(range(6)) and tested == set(range(6, 15))
    for m in [transfer.unseen(rng)[:12] for _ in range(20)]:
        assert np.array_equal(m % 3, np.tile([0, 1, 2], 4))  # every joint gets the servo of its own kind
