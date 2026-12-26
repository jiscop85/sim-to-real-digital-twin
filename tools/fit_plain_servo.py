"""Fits the servo model that most simulators offer: spring, damper and torque limit, without friction or temperature.

It is the baseline of this project, so it gets the same training recordings and its own free parameters.
    python tools/fit_plain_servo.py
"""

import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from twin import core, data

NAMES = core._motors()["parameters"]
FREE = ("kt_emf", "R", "armature", "error_gain_ratio")


def parameters(x):
    p = dict.fromkeys(NAMES, 0.0) | {"kt": 0.7, "kd_ratio": 1.0, "dtheta_stribeck": 0.5, "alpha": 5.0}
    return [float(f"{v:.6g}") for v in (p | dict(zip(FREE, np.exp(x)))).values()]


def cost(x, logs):
    servo = core.Servo(parameters(x))
    return 1e3 * np.mean([min(1.0, data.error(servo.replay(log), log)) for log in logs])


def fit(output):
    logs = [log for log in data.recordings(output) if log["kp"] != data.HELD_OUT_GAIN]
    starts = [(0.7, 13, 4e-4, 1), (2.1, 13, 2e-3, 1), (0.35, 13, 1e-3, 1)]
    options = {"maxiter": 300, "xatol": 1e-3, "fatol": 1e-2}
    best = min((minimize(cost, np.log(s), (logs,), method="Nelder-Mead", options=options) for s in starts), key=lambda r: r.fun)
    return parameters(best.x), best.fun


if __name__ == "__main__":
    with Pool() as pool:
        fits = pool.map(fit, core.OUTPUTS)
    path = core.ROOT / "models/motors.json"
    motors = json.loads(path.read_text())
    for output, (motor, error) in zip(core.OUTPUTS, fits):
        print(f"motor output {output}: {error:.1f} mrad on its training recordings")
        motors["outputs"][str(output)]["plain"] = [{"motor": motor}]
    path.write_text(json.dumps(motors, separators=(",", ":")).replace('{"motor"', '\n{"motor"') + "\n")
