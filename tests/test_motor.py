"""The motor twin, checked on real recordings."""

import json

import numpy as np
import pytest

from twin import bench, core, data

LOGS = data.samples()


@pytest.mark.parametrize("log", LOGS, ids=lambda log: f"{core.OUTPUTS[log['output']]}-{log['kind']}")
def test_twin_follows_the_real_servo(log):
    assert log["kp"] == data.HELD_OUT_GAIN
    limit = 0.025 if log["load"][0] < 0.4 else 0.1  # known weakness: loads that the servo can hardly lift
    for kind in ("classical", "network"):
        assert data.error(core.servo(log["output"], kind).replay(log), log) < limit


def test_twin_beats_a_servo_without_friction():
    def mean(kind):
        return np.mean([data.error(core.servo(log["output"], kind).replay(log), log) for log in LOGS])

    assert mean("classical") < 0.7 * mean("plain")


@pytest.mark.parametrize("kind", ["classical", "network"])
def test_payload_is_found_without_a_force_sensor(kind):
    for log in LOGS:
        e = core.servo(log["output"], kind).estimate(log)
        assert abs(e["mass"][-1] - log["mass"]) < 0.030
        assert e["sigma"][-1] < e["sigma"][0] / 4


def test_estimator_uses_only_commands_and_angles():
    """Nothing that depends on the real payload may reach the estimator."""
    log = LOGS[0]
    changed = log | {"mass": 9.0, "load": [9.0, 9.0], "duty": log["duty"] * 0}
    a, b = (core.servo(log["output"], "network").estimate(x)["mass"] for x in (log, changed))
    assert np.array_equal(a, b)


def test_core_agrees_with_the_model_it_was_taken_from():
    """Numbers published by ai-for-physics for the same recordings, computed there with JAX."""
    stored = json.loads((core.ROOT / "results/bench.json").read_text())["accuracy_mrad"]
    for joint, classical, network in (("abduction", 11.30, 11.41), ("hip", 11.97, 10.58), ("knee", 13.62, 10.84)):
        assert stored[joint]["classical"] == pytest.approx(classical, abs=0.01)
        assert stored[joint]["network"] == pytest.approx(network, abs=0.01)


def test_least_squares_baseline_is_exact_without_friction():
    motor = dict(zip(core._motors()["parameters"], core.servo(2, "classical").motor))
    motor.update({k: 0.0 for k in motor if "friction" in k}, q_offset=0.0, command_delay=0.0)
    servo = core.Servo(list(motor.values()))
    t = np.arange(1200) * 0.005
    log = {"goal": 0.7 * np.sin(3 * t), "on": np.ones(1200), "firmware": [6.9, 0.0115, 0.99, 12.0], "celsius": 40.0, "speed0": 0.0,
           "arm_mass": 0.01, "length": 0.15, "mass": 0.2, "load": [(0.2 + 0.005) * data.GRAVITY * 0.15, (0.2 + 0.01 / 3) * 0.15**2]}
    log["q"] = np.zeros(1)
    log["q"] = servo.replay(log)
    p = motor
    speed = np.gradient(log["q"], 0.005)
    error = log["goal"] - log["q"]
    error -= np.clip(error, -np.deg2rad(0.1), np.deg2rad(0.1))
    log["duty"] = np.clip(error * 6.9 * p["error_gain_ratio"] - 0.0115 * p["kd_ratio"] * speed, -0.99, 0.99)
    assert bench.without_model(log, servo) == pytest.approx(0.2, abs=0.01)


def test_wrong_number_of_parameters_is_refused():
    with pytest.raises(ValueError):
        core.Servo([1, 2, 3])
