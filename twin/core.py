"""Python side of the C++ core."""

from __future__ import annotations

import ctypes as C
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOINTS, POLICY, QPOS = 12, 20, 19
OUTPUTS = {1: "abduction", 2: "hip", 3: "knee"}
RESULT = ("fell", "time", "speed", "lateral", "yaw", "power", "tracking", "tilt", "saturated")
WORLD = ("gain", "volts", "action_delay", "sensor_delay",
         "friction", "payload", "payload_x", "slope_x", "slope_y", "gyro_noise", "angle_noise", "yaw_drift", "push",
         "push_time", "joint_offset", "seed")
_double = C.POINTER(C.c_double)


def _p(a):
    return a.ctypes.data_as(_double)


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


@lru_cache(None)
def library():
    name = "libtwin_core.dylib" if sys.platform == "darwin" else "libtwin_core.so"
    path = Path(__file__).parent / "_lib" / name
    if not path.exists():
        raise RuntimeError("The C++ core is not built yet. Run: python -m twin build")
    lib = C.CDLL(str(path))
    d, v, i = C.c_double, C.c_void_p, C.c_int
    signatures = {
        "twin_model_new": (v, [_double, _double]), "twin_model_free": (None, [v]),
        "twin_network_size": (i, []), "twin_motor_params": (i, []),
        "twin_policy_size": (i, []), "twin_policy_name": (C.c_char_p, [i]), "twin_policy_value": (d, [i, d]),
        "twin_replay": (None, [v, _double, _double, d, i, _double, _double, d, d, _double]),
        "twin_estimate": (None, [v, _double, d, d, d, i, _double, _double, _double, d, _double, _double]),
        "twin_ik": (i, [i, _double, _double]), "twin_fk": (None, [i, _double, _double]),
        "twin_safety": (None, [i, _double, _double, _double, _double, _double, _double, C.POINTER(i)]),
        "twin_has_robot": (i, []),
    }
    if lib.twin_has_robot():
        signatures |= {
            "twin_robot_load": (v, [C.c_char_p, C.c_char_p, i]), "twin_robot_free": (None, [v]),
            "twin_world_numbers": (i, []),
            "twin_walk": (None, [v, C.POINTER(v), i, i, _double, _double, _double, d, i, _double, _double]),
        }
    for f, (result, arguments) in signatures.items():
        getattr(lib, f).restype, getattr(lib, f).argtypes = result, arguments
    return lib


class Servo:
    """An identified servo model."""

    def __init__(self, motor, weights=None):
        motor, self._weights = _f(motor), None if weights is None else _f(weights)
        if len(motor) != library().twin_motor_params() or (weights is not None and len(self._weights) != library().twin_network_size()):
            raise ValueError("wrong number of parameters")
        self.motor, self._free = motor, library().twin_model_free
        self.handle = library().twin_model_new(_p(motor), None if weights is None else _p(self._weights))

    def __del__(self):
        if getattr(self, "handle", None):
            self._free(self.handle)

    def replay(self, log):
        """Angles (rad) that the model predicts from the commands of a recording alone."""
        goal, on = _f(log["goal"]), _f(log["on"])
        out = np.empty(len(goal))
        library().twin_replay(self.handle, _p(_f(log["firmware"])), _p(_f(log["load"])), log["celsius"], len(goal), _p(goal),
                              _p(on), log["q"][0], log["speed0"], _p(out))
        return out

    def estimate(self, log, settings=None, celsius=None):
        """Live estimate: arrays angle, mass, sigma, surprise for every step of a recording."""
        s = _f(list({**ESTIMATOR, **(settings or {})}.values()))
        goal, on, q = _f(log["goal"]), _f(log["on"]), _f(log["q"])
        out = np.empty((len(goal), 4))
        library().twin_estimate(self.handle, _p(_f(log["firmware"])), log["celsius"] if celsius is None else celsius,
                                log["arm_mass"], log["length"], len(goal), _p(goal), _p(on), _p(q), log["speed0"], _p(s), _p(out))
        return dict(zip(("angle", "mass", "sigma", "surprise"), out.T))


# Chosen on the recordings that also served to fit the motor, never on the held-out ones.
ESTIMATOR = {"mass0": 0.12, "mass_sigma0": 0.10, "angle_noise": 0.03, "speed_process": 1.5, "mass_process": 0.003,
             "angle_process": 0.1}


@lru_cache(None)
def servo(output: int, kind: str = "classical", seed: int = 0) -> Servo:
    motors = _motors()["outputs"][str(output)][kind]
    return Servo(motors[seed]["motor"], motors[seed].get("weights"))


@lru_cache(None)
def _motors():
    return json.loads((ROOT / "models/motors.json").read_text())


def policy_names():
    return [library().twin_policy_name(i).decode() for i in range(POLICY)]


def physical(policy):
    return np.array([library().twin_policy_value(i, float(x)) for i, x in enumerate(policy)])


def ik(left, xyz):
    q = np.empty(3)
    ok = library().twin_ik(int(left), _p(_f(xyz)), _p(q))
    return q, bool(ok)


def fk(left, q):
    xyz = np.empty(3)
    library().twin_fk(int(left), _p(_f(q)), _p(xyz))
    return xyz


def safety(wanted, q, tilt, celsius, silence):
    n, out = len(wanted), np.empty((len(wanted), JOINTS))
    faults = np.empty(n, np.int32)
    library().twin_safety(n, _p(_f(wanted)), _p(_f(q)), _p(_f(tilt)), _p(_f(celsius)), _p(_f(silence)), _p(out),
                          faults.ctypes.data_as(C.POINTER(C.c_int)))
    return out, faults


DEFAULTS = {"gain": 6.875, "volts": 12.0, "action_delay": 0.0, "sensor_delay": 0.0, "friction": 0.8, "payload": 0.0, "payload_x": 0.0, "slope_x": 0.0,
            "slope_y": 0.0, "gyro_noise": 0.0, "angle_noise": 0.0, "yaw_drift": 0.0, "push": 0.0, "push_time": 0.0,
            "joint_offset": 0.0, "seed": 0}


def world(model=(0, 1, 2) * 4, celsius=40.0, strength=1.0, **settings):
    """Numbers that describe one world. ``model`` says which entry of the servo list drives each joint."""
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown settings: {sorted(unknown)}")
    s = {**DEFAULTS, **settings}
    return np.concatenate([np.broadcast_to(model, JOINTS), np.broadcast_to(celsius, JOINTS),
                           np.broadcast_to(strength, JOINTS), [s[k] for k in WORLD]]).astype(float)


class Robot:
    def __init__(self, path=ROOT / "models/quadruped.xml", servos=None):
        if not library().twin_has_robot():
            raise RuntimeError("The core was built without MuJoCo. Run: python -m twin build")
        self.servos = list(servos or [servo(o) for o in OUTPUTS])
        error, self._free = C.create_string_buffer(500), library().twin_robot_free
        self.handle = library().twin_robot_load(os.fsencode(path), error, 500)
        if not self.handle:
            raise RuntimeError(error.value.decode())

    def __del__(self):
        if getattr(self, "handle", None):
            self._free(self.handle)

    def walk(self, policies, worlds, commands, seconds=6.0, film=False, threads=None):
        """Simulates many walks at once. Returns a dict of arrays and, if asked for, the poses at 50 Hz."""
        worlds, policies, commands = np.atleast_2d(worlds), np.atleast_2d(policies), np.atleast_2d(commands)
        n = max(len(worlds), len(policies), len(commands))
        worlds, policies, commands = (_f(np.broadcast_to(a, (n, a.shape[1]))) for a in (worlds, policies, commands))
        if worlds.shape[1] != library().twin_world_numbers() or policies.shape[1] != POLICY or commands.shape[1] != 2:
            raise ValueError("wrong shape")
        if worlds[:, :12].max() >= len(self.servos):
            raise ValueError("a joint asks for a servo model that is not in the list")
        out, poses = np.empty((n, len(RESULT))), np.empty((n, round(seconds * 50), QPOS)) if film else None
        handles = (C.c_void_p * len(self.servos))(*[s.handle for s in self.servos])
        library().twin_walk(self.handle, handles, len(self.servos), n, _p(worlds), _p(policies), _p(commands), seconds,
                            threads or os.cpu_count(), _p(out), _p(poses) if film else None)
        result = dict(zip(RESULT, out.T))
        return (result, poses) if film else result
