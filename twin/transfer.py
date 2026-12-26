"""Training of the walking controller in different simulators, and the test in a world that none of them has seen.

    python -m twin train              all controllers (about two hours on two cores), into results/policies.json
    python -m twin transfer           the test (about 25 minutes), into results/transfer.json
"""

from __future__ import annotations

import json
import time

import numpy as np

from . import core

RESULTS = core.ROOT / "results"
SEEDS = 5
SPEEDS = (0.15, 0.3, 0.45)
GENERATIONS, POPULATION, WORLDS, SECONDS = 140, 16, 3, 6.0

# name: (servo model during training, random variation of the world)
VARIANTS = {"plain": ("plain", False), "plain, varied": ("plain", True), "twin": ("classical", False), "twin, varied": ("classical", True)}


def servos():
    """Entries 0-2 plain, 3-5 twin, 6-14 the network models that only the test uses (three per joint)."""
    return ([core.servo(o, "plain") for o in core.OUTPUTS] + [core.servo(o, "classical") for o in core.OUTPUTS] +
            [core.servo(o, "network", s) for s in range(3) for o in core.OUTPUTS])


FIRST = {"plain": 0, "classical": 3}


def nominal(kind):
    return core.world(model=(np.arange(3) + FIRST[kind]).tolist() * 4, seed=1)


def varied(kind, rng):
    """One random world for training. Both servo models get exactly the same variation."""
    return core.world(
        model=(np.arange(3) + FIRST[kind]).tolist() * 4, celsius=rng.uniform(30, 55, 12), strength=rng.uniform(0.8, 1.1, 12),
        volts=rng.uniform(11, 12.6), action_delay=rng.uniform(0, 0.015), sensor_delay=rng.uniform(0, 0.02),
        friction=rng.uniform(0.5, 1.1), payload=rng.uniform(0, 0.25), payload_x=rng.uniform(-0.03, 0.03),
        slope_x=rng.normal(0, 0.03), slope_y=rng.normal(0, 0.03), gyro_noise=0.1, angle_noise=0.01,
        yaw_drift=rng.normal(0, 0.005), push=rng.normal(0, 0.15), push_time=rng.uniform(2, 5), joint_offset=0.01,
        seed=rng.integers(2**31))


def unseen(rng):
    """One world of the test: other servo models, harder conditions than in training."""
    s = rng.integers(0, 3, 12)
    return core.world(
        model=6 + 3 * s + np.tile(np.arange(3), 4), celsius=rng.uniform(28, 60, 12), strength=rng.uniform(0.85, 1.05, 12),
        volts=rng.uniform(10.8, 12.6), action_delay=rng.uniform(0.002, 0.012), sensor_delay=rng.uniform(0.002, 0.015),
        friction=rng.uniform(0.45, 1.1), payload=rng.uniform(0, 0.35), payload_x=rng.uniform(-0.04, 0.04),
        slope_x=rng.normal(0, 0.035), slope_y=rng.normal(0, 0.035), gyro_noise=0.12, angle_noise=0.012,
        yaw_drift=rng.normal(0, 0.006), push=rng.normal(0, 0.2), push_time=rng.uniform(2, 5), joint_offset=0.015,
        seed=rng.integers(2**31))


def other_motor(rng):
    """The world of the plain training, except for the servos: shows what the servo model alone costs."""
    return core.world(model=6 + 3 * rng.integers(0, 3, 12) + np.tile(np.arange(3), 4), seed=1)


def cost(r, speed, seconds):
    """What training minimises, per walk. About 0.3 is a good walk; every fall costs at least 3."""
    fell = r["fell"] * (3 + 3 * (1 - r["time"] / seconds))
    miss = np.abs(r["speed"] - speed) / 0.1 + 0.4 * np.abs(r["lateral"]) / 0.1 + 0.4 * np.abs(r["yaw"]) / 0.3
    return fell + np.minimum(miss, 4) + 0.6 * r["tilt"] / 0.1 + 0.01 * r["power"]


def train(robot, name, seed, generations=GENERATIONS, watch=None):
    """CMA-ES. All candidates of a generation walk in the same worlds, which change from one generation to the next."""
    import cma

    kind, vary = VARIANTS[name]
    rng = np.random.default_rng(1000 + seed)
    options = {"popsize": POPULATION, "seed": seed + 1, "bounds": [-1, 1], "verbose": -9, "tolflatfitness": 1000}
    search = cma.CMAEvolutionStrategy(np.zeros(core.POLICY), 0.4, options)
    n_worlds = WORLDS if vary else 1
    history = []
    for g in range(generations):
        candidates = np.array(search.ask())
        worlds = np.array([varied(kind, rng) if vary else nominal(kind) for _ in range(n_worlds)])
        jobs = [(p, w, s) for p in candidates for w in worlds for s in SPEEDS]
        speed = np.array([j[2] for j in jobs])
        r = robot.walk(np.array([j[0] for j in jobs]), np.array([j[1] for j in jobs]),
                       np.stack([speed, np.zeros_like(speed)], 1), SECONDS)
        values = cost(r, speed, SECONDS).reshape(len(candidates), -1).mean(1)
        search.tell(list(candidates), values.tolist())
        history.append(float(values.min()))
        if watch and g % 20 == 19:
            watch(g + 1, float(np.median(values)), float(r["fell"].mean()))
    return np.clip(search.result.xfavorite, -1, 1), history


def progress(generation, value, falls):
    print(f"  generation {generation:4d}  cost {value:.2f}  falls {falls:.0%}", flush=True)


def train_all(only=None):
    path = RESULTS / "policies.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    robot = core.Robot(servos=servos())
    for seed in range(SEEDS):
        for name in VARIANTS:
            if f"{name}/{seed}" in done or (only and name != only):
                continue
            begin = time.time()
            policy, history = train(robot, name, seed, watch=progress)
            done[f"{name}/{seed}"] = {"policy": [round(float(v), 5) for v in policy], "history": [round(h, 4) for h in history]}
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(done).replace('"policy"', '\n"policy"') + "\n")
            print(f"{name}/{seed}: {time.time() - begin:.0f} s", flush=True)


def measure(robot, policy, worlds, seconds=10.0):
    """Mean results of a controller over worlds and commanded speeds."""
    jobs = [(w, s) for w in worlds for s in SPEEDS]
    speed = np.array([j[1] for j in jobs])
    r = robot.walk(policy, np.array([j[0] for j in jobs]), np.stack([speed, np.zeros_like(speed)], 1), seconds)
    up = r["fell"] == 0
    miss = np.abs(r["speed"] - speed)
    return {"falls": float(1 - up.mean()), "speed_error": float(miss[up].mean()) if up.any() else None,
            "good": float((up & (miss < 0.05)).mean()), "power": float(r["power"][up].mean()) if up.any() else None,
            "tracking": float(r["tracking"][up].mean()) if up.any() else None,
            "speeds": [float(r["speed"][up & (speed == s)].mean()) if (up & (speed == s)).any() else None for s in SPEEDS]}


def choose(name="twin, varied"):
    """Picks the controller for the dry run and the film: the best of its five trainings in fresh worlds of the training
    kind. The worlds of the test have no say in this."""
    policies = json.loads((RESULTS / "policies.json").read_text())
    robot, rng = core.Robot(servos=servos()), np.random.default_rng(7)
    worlds = np.array([varied(VARIANTS[name][0], rng) for _ in range(100)])
    score = {k: measure(robot, np.array(v["policy"]), worlds)["good"] for k, v in policies.items() if k.rsplit("/", 1)[0] == name}
    best = max(score, key=score.get)
    (RESULTS / "chosen.json").write_text(json.dumps({"name": best, "scores": score, "policy": policies[best]["policy"]}, indent=1) + "\n")


def chosen():
    return np.array(json.loads((RESULTS / "chosen.json").read_text())["policy"])


def gap(robot, test, name="twin, varied"):
    """Splits the loss of the best variant into its two parts: other servos, and harder conditions."""
    policies = json.loads((RESULTS / "policies.json").read_text())
    runs = [np.array(v["policy"]) for k, v in policies.items() if k.rsplit("/", 1)[0] == name]
    rng = np.random.default_rng(7)
    familiar = np.array([varied("classical", rng) for _ in range(100)])
    other, harder = familiar.copy(), test.copy()
    other[:, :12] = [other_motor(rng)[:12] for _ in familiar]
    harder[:, :12] = np.tile([3, 4, 5], 4)
    out = {k: [measure(robot, p, w) for p in runs]
           for k, w in (("training kind", familiar), ("other servos", other), ("harder conditions", harder))}
    print("where the loss comes from:", {k: f"{np.mean([r['good'] for r in v]):.0%}" for k, v in out.items()}, flush=True)
    return out


def transfer(count=200):
    """Every trained controller at home (its own simulator) and in the unseen worlds. All get the same worlds."""
    policies = json.loads((RESULTS / "policies.json").read_text())
    robot = core.Robot(servos=servos())
    rng = np.random.default_rng(2026)
    test = np.array([unseen(rng) for _ in range(count)])
    servos_only = np.array([other_motor(rng) for _ in range(20)])
    out = {"walks_per_controller": count * len(SPEEDS), "speeds": SPEEDS, "variants": {}}
    for name, (kind, _) in VARIANTS.items():
        runs = [np.array(v["policy"]) for k, v in policies.items() if k.rsplit("/", 1)[0] == name]
        home = [measure(robot, p, nominal(kind)[None]) for p in runs]
        motor = [measure(robot, p, servos_only) for p in runs]
        away = [measure(robot, p, test) for p in runs]
        out["variants"][name] = {"home": home, "other motor": motor, "unseen": away}
        (RESULTS / "transfer.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"{name:15s}", "   ".join(
            f"{k}: right speed {np.mean([r['good'] for r in v]):4.0%} falls {np.mean([r['falls'] for r in v]):5.1%}"
            for k, v in out["variants"][name].items()), flush=True)
    out["gap"] = gap(robot, test)
    (RESULTS / "transfer.json").write_text(json.dumps(out, indent=1) + "\n")
    choose()
    return out
