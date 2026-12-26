"""Recordings of a real servo: MangDang MD300 test bench, 489 runs, Apache 2.0.

https://github.com/mangdangroboticsclub/bam
"""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .core import ROOT

URL = "https://github.com/mangdangroboticsclub/bam/releases/download/md300-data-v1/md300_logs.zip"
GRAVITY = 9.80665
HELD_OUT_GAIN = 120  # never used to fit any model here; also the hold-out of the publishers


def archive() -> Path:
    path = Path(os.environ.get("TWIN_DATA", ROOT / "data")) / "md300_logs.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading the recordings (58 MB)", flush=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(path)
    return path


def convert(g: dict) -> dict:
    """One recording of the archive in the form that the core expects."""
    rows, scale = g["entries"], g["at32_pwm_scale"]
    column = {k: np.array([e[k] for e in rows], float) for k in ("position", "goal_position", "torque_enable", "duty_cycle", "temp")}
    weight = (g["mass"] + g["arm_mass"] / 2) * GRAVITY * g["length"]
    inertia = (g["mass"] + g["arm_mass"] / 3) * g["length"] ** 2
    return {"goal": column["goal_position"], "on": column["torque_enable"], "q": column["position"], "duty": column["duty_cycle"],
            "speed0": float(rows[0]["speed"]), "celsius": float(column["temp"][0]), "mass": g["mass"], "arm_mass": g["arm_mass"],
            "length": g["length"], "load": [weight, inertia], "kp": g["kp"], "kind": g["trajectory"],
            "firmware": [g["kp"] * scale / np.deg2rad(1), g["at32_kd_position"] * 2.87e-5 * scale / 1e-3,
                         min(g["at32_max_pwm_duty_cycle"], g["cur_cap_ma"] * scale), g["supply_v"]]}


def recordings(output: int, gains=None) -> list[dict]:
    logs = []
    with zipfile.ZipFile(archive()) as z:
        for name in sorted(n for n in z.namelist() if f"id_{output}/processed/" in n and n.endswith(".json")):
            log = convert(json.loads(z.read(name)))
            if gains is None or log["kp"] in gains:
                logs.append(log | {"name": Path(name).stem})
    return logs


def error(predicted, log) -> float:
    return float(np.mean(np.abs(predicted - log["q"])))


def samples() -> list[dict]:
    """Six held-out recordings that are part of this repository, two for each joint."""
    with np.load(ROOT / "samples/recordings.npz") as f:
        about = json.loads(str(f["about"]))
        return [a | {k: f[f"{i}/{k}"].astype(float) for k in ("goal", "on", "q", "duty")} for i, a in enumerate(about)]
