"""Copies the identified motor models from the ai-for-physics repository into models/motors.json.

    python tools/import_motor_models.py path/to/ai-for-physics
"""

import json
import sys
from pathlib import Path

import numpy as np

ORDER = ("kt", "kt_emf", "R", "armature", "error_gain_ratio", "kd_ratio", "q_offset", "command_delay",
         "friction_base", "friction_viscous", "friction_stribeck", "load_friction_motor", "load_friction_external",
         "load_friction_motor_stribeck", "load_friction_external_stribeck", "load_friction_motor_quad",
         "load_friction_external_quad", "dtheta_stribeck", "alpha", "warm_kt", "warm_R", "warm_friction")
DEFAULT = {"dtheta_stribeck": 0.5, "alpha": 5.0}
OUT = Path(__file__).resolve().parent.parent / "models/motors.json"


def main(source):
    f = np.load(Path(source) / "results/friction_models.npz")
    out = {"parameters": list(ORDER), "outputs": {}}
    for output in "123":
        entry = {}
        for kind in ("classical", "network"):
            entry[kind] = []
            for seed in range(9):
                p = f"{output}/{kind}/{seed}/"
                if p + "motor/kt" not in f.files:
                    break
                motor = [float(f[p + "motor/" + k]) if p + "motor/" + k in f.files else DEFAULT.get(k, 0.0) for k in ORDER]
                model = {"motor": motor}
                if kind == "network":
                    weights = [f[f"{p}{net}/{n}/{a}"].ravel() for net in ("friction", "torque") for n in range(3) for a in "wb"]
                    model["weights"] = [float(f"{v:.7g}") for v in np.concatenate(weights)]
                entry[kind].append(model)
        out["outputs"][output] = entry
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")).replace('{"motor"', '\n{"motor"') + "\n")
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1])
