"""Safety filter and the real-time loop."""

import subprocess

import numpy as np
import pytest

from twin import core

STAND = np.tile([0.0, 0.62, -1.24], 4)


def test_filter_never_leaves_the_limits_whatever_it_is_given():
    rng = np.random.default_rng(0)
    n = 5000
    wanted = rng.normal(0, 5, (n, 12))
    q = np.tile(STAND, (n, 1))
    out, faults = core.safety(wanted, q, np.zeros(n), np.full(n, 30.0), np.zeros(n))
    low, high = np.tile([-0.7, -0.4, -2.6], 4), np.tile([0.7, 1.9, -0.25], 4)
    assert not faults.any()
    assert np.all(out >= low - 1e-12) and np.all(out <= high + 1e-12)
    assert np.abs(np.diff(out, axis=0)).max() <= 12 * 0.02 + 1e-12


def test_fault_is_kept_after_the_reason_has_gone():
    n = 10
    celsius = np.full(n, 30.0)
    celsius[4] = 90
    _, faults = core.safety(np.tile(STAND, (n, 1)), np.tile(STAND, (n, 1)), np.zeros(n), celsius, np.zeros(n))
    assert not faults[:4].any() and (faults[4:] == 2).all()


@pytest.mark.parametrize("speed", [0.15, 0.3])
def test_dry_run_in_real_time(speed, capfd):
    from twin.__main__ import dry_run

    assert dry_run(4, speed) == 0
    assert "walked 4.00 s" in capfd.readouterr().out


def test_dry_run_refuses_wrong_input(tmp_path):
    (tmp_path / "bad.txt").write_text("1 2 3")
    run = subprocess.run([core.ROOT / "twin/_lib/dry_run", core.ROOT / "models/quadruped.xml", tmp_path / "bad.txt", tmp_path / "bad.txt"],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 1 and "wrong number" in run.stderr
