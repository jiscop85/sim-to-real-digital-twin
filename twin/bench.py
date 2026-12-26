"""Checks of the motor twin against recordings of the real servo. Every number here comes from held-out recordings.

    python -m twin bench      into results/bench.json
"""

from __future__ import annotations

import json

import numpy as np

from . import core, data

SHORT_ARM = 0.05  # m; with a shorter arm the payload makes no torque that could be noticed


def accuracy():
    """How far the models are off when they get the commands alone, for 5 to 7 seconds without any correction."""
    out = {}
    for output, joint in core.OUTPUTS.items():
        logs = data.recordings(output, [data.HELD_OUT_GAIN])
        row = {"recordings": len(logs)}
        for kind, seeds in (("plain", 1), ("classical", 1), ("network", 3)):
            errors = [[data.error(core.servo(output, kind, s).replay(log), log) for log in logs] for s in range(seeds)]
            row[kind] = 1e3 * float(np.mean(errors))
        out[joint] = row
    return out


def without_model(log, servo):
    """Payload from the measured duty cycle and movement, with the motor constants but without friction: the balance
    of torques, solved by least squares over the whole recording."""
    p = dict(zip(core._motors()["parameters"], servo.motor))
    dt, use = 0.005, log["on"] > 0.5
    speed = np.gradient(log["q"], dt)
    kernel = np.ones(9) / 9
    speed = np.convolve(speed, kernel, "same")
    push = np.convolve(np.gradient(speed, dt), kernel, "same")
    torque = p["kt"] * (log["firmware"][3] * log["duty"] - p["kt_emf"] * speed) / p["R"]
    arm, length = log["arm_mass"], log["length"]
    lever = data.GRAVITY * length * np.sin(log["q"] + p["q_offset"]) + length**2 * push
    known = arm / 2 * data.GRAVITY * length * np.sin(log["q"] + p["q_offset"]) + (arm / 3 * length**2 + p["armature"]) * push
    use &= np.arange(len(use)) > 8
    use &= np.arange(len(use)) < len(use) - 8
    return float(max(0, (lever[use] @ (torque - known)[use]) / (lever[use] @ lever[use])))


def payload():
    """Mass on the arm, estimated while the servo moves, against the mass that was really mounted."""
    rows = []
    for output, joint in core.OUTPUTS.items():
        for log in data.recordings(output, [data.HELD_OUT_GAIN]):
            if log["length"] < SHORT_ARM:
                continue
            row = {"joint": joint, "kind": log["kind"], "true": log["mass"], "celsius": log["celsius"],
                   "no model": without_model(log, core.servo(output, "classical"))}
            for kind in ("plain", "classical", "network"):
                e = core.servo(output, kind).estimate(log)
                row[kind] = float(e["mass"][-1])
                row[kind + " sigma"] = float(e["sigma"][-1])
                if kind == "network":
                    row["after"] = {str(s): float(e["mass"][int(s * 200)]) for s in (0.5, 1, 2, 4) if s * 200 < len(e["mass"])}
            row["network, temperature unknown"] = float(core.servo(output, "network").estimate(log, celsius=40)["mass"][-1])
            rows.append(row)
    true = np.array([r["true"] for r in rows])
    summary = {}
    for kind in ("no model", "plain", "classical", "network", "network, temperature unknown"):
        miss = 1e3 * np.abs(np.array([r[kind] for r in rows]) - true)
        summary[kind] = {"mean": float(miss.mean()), "median": float(np.median(miss)), "p90": float(np.quantile(miss, 0.9))}
        if kind + " sigma" in rows[0]:
            sigma = 1e3 * np.array([r[kind + " sigma"] for r in rows])
            summary[kind] |= {"within 1 sigma": float((miss < sigma).mean()), "within 2 sigma": float((miss < 2 * sigma).mean())}
    summary["always the middle"] = {"mean": float(1e3 * np.abs(true - np.median(true)).mean())}
    summary["network over time"] = {s: float(1e3 * np.mean([abs(r["after"][s] - r["true"]) for r in rows if s in r["after"]]))
                                    for s in ("0.5", "1", "2", "4")}
    return {"recordings": len(rows), "summary": summary, "rows": rows}


def main():
    result = {"accuracy_mrad": accuracy(), "payload_g": payload()}
    path = core.ROOT / "results/bench.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")
    print("mean angle error on held-out recordings, from the commands alone (mrad)")
    for joint, row in result["accuracy_mrad"].items():
        print(f"  {joint:10s} plain servo {row['plain']:5.1f}   twin {row['classical']:5.1f}   network {row['network']:5.1f}")
    p = result["payload_g"]
    print(f"payload estimate on {p['recordings']} held-out recordings (g)")
    for kind, s in p["summary"].items():
        print(f"  {kind:30s}", "  ".join(f"{k} {v:.2f}" if "sigma" in k else f"{k} {v:.1f}" for k, v in s.items()))
    return result
