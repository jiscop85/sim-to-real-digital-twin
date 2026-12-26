"""Plays a walk of the trained controller in the MuJoCo window."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from . import core, transfer


def main(speed=0.3, seconds=20.0):
    robot = core.Robot(servos=transfer.servos())
    world = transfer.unseen(np.random.default_rng(3))
    result, poses = robot.walk(transfer.chosen(), world, [speed, 0], seconds, film=True)
    print(f"commanded {speed} m/s, walked {result['speed'][0]:.2f} m/s in a world that training did not contain")
    model = mujoco.MjModel.from_xml_path(str(core.ROOT / "models/quadruped.xml"))
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as window:
        while window.is_running():
            for q in poses[0]:
                if not window.is_running():
                    break
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                window.cam.lookat[:] = q[:3]
                window.sync()
                time.sleep(0.02)
