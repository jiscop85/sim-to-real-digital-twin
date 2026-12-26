"""python -m twin <command>"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(tests=False):
    """Compiles the C++ core against the MuJoCo that pip has installed."""
    import mujoco

    folder = ROOT / "build"
    options = [f"-DMUJOCO_DIR={Path(mujoco.__file__).parent}", f"-DTWIN_TESTS={'ON' if tests else 'OFF'}"]
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(folder), *options], check=True)
    subprocess.run(["cmake", "--build", str(folder), "--parallel"], check=True)


def dry_run(seconds, speed):
    """The control loop in real time, with the simulator in place of the robot. No hardware is involved."""
    from . import core, transfer

    folder = ROOT / "build/dry_run"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "policy.txt").write_text(" ".join(repr(float(v)) for v in transfer.chosen()) + "\n")
    (folder / "servos.txt").write_text("\n".join(" ".join(map(repr, core.servo(o).motor.tolist())) for o in core.OUTPUTS) + "\n")
    program = ROOT / "twin/_lib/dry_run"
    command = [program, ROOT / "models/quadruped.xml", folder / "policy.txt", folder / "servos.txt", str(seconds), str(speed)]
    return subprocess.run(command, check=False).returncode


def main():
    p = argparse.ArgumentParser(prog="python -m twin", description="Digital twin of a servo and transfer of a walking controller.")
    c = p.add_subparsers(dest="command", required=True)
    c.add_parser("build", help="compile the C++ core").add_argument("--tests", action="store_true", help="also build the C++ tests")
    c.add_parser("bench", help="check the motor twin on recordings of the real servo")
    c.add_parser("train", help="train the walking controllers (hours)")
    c.add_parser("transfer", help="test the trained controllers in worlds they have never seen")
    d = c.add_parser("dry-run", help="run the control loop in real time against the simulator")
    d.add_argument("--seconds", type=float, default=10)
    d.add_argument("--speed", type=float, default=0.3)
    c.add_parser("view", help="watch the robot walk in the MuJoCo window")
    a = p.parse_args()
    if a.command == "build":
        build(a.tests)
    elif a.command == "bench":
        from . import bench

        bench.main()
    elif a.command == "train":
        from . import transfer

        transfer.train_all()
    elif a.command == "transfer":
        from . import transfer

        transfer.transfer()
    elif a.command == "dry-run":
        sys.exit(dry_run(a.seconds, a.speed))
    elif a.command == "view":
        from . import view

        view.main()


if __name__ == "__main__":
    main()
