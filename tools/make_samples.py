"""Writes samples/recordings.npz: two held-out recordings per joint, for the tests and for a first look."""

import json

import numpy as np

from twin import core, data

# joint: (kind of movement, place in the group sorted by load: 0 lightest, 1 heaviest)
WANTED = {1: (("sin_sin", 0.6), ("abd_sweep", 0.3)), 2: (("gait_hip", 0.6), ("sin_time_square", 0.3)),
          3: (("gait_knee", 0.8), ("lift_and_drop", 0.6))}


def main():
    about, arrays = [], {}
    for output, kinds in WANTED.items():
        logs = [log for log in data.recordings(output, [data.HELD_OUT_GAIN]) if log["length"] > 0.05]
        for kind, place in kinds:
            group = sorted((log for log in logs if log["kind"] == kind), key=lambda log: log["load"][0])
            log = group[round((len(group) - 1) * place)]
            for k in ("goal", "on", "q", "duty"):
                arrays[f"{len(about)}/{k}"] = log.pop(k).astype(np.float32)
            about.append(log | {"output": output})
    path = core.ROOT / "samples/recordings.npz"
    np.savez_compressed(path, about=json.dumps(about), **arrays)
    for a in about:
        print(core.OUTPUTS[a["output"]], a["kind"], f"{1e3 * a['mass']:.0f} g", a["celsius"], a["name"])
    print(path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
