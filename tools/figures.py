"""Draws docs/motor.png and docs/transfer.png from the files in results/."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from twin import core

SURFACE, INK, SOFT, GRID = "#0d1b2e", "#eef4fb", "#a3b4c8", "#24364f"
BLUE, AQUA, YELLOW = "#3987e5", "#199e70", "#c98500"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": GRID, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlesize": 14,
    "legend.frameon": False})


def load(name):
    return json.loads((core.ROOT / "results" / name).read_text())


def motor():
    result = load("bench.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"wspace": 0.24, "width_ratios": [1, 1.1]})
    joints = list(result["accuracy_mrad"])
    kinds = {"plain": ("Spring and damper", BLUE), "classical": ("Twin", AQUA), "network": ("Twin with network", YELLOW)}
    for i, (kind, (label, color)) in enumerate(kinds.items()):
        values = [result["accuracy_mrad"][j][kind] for j in joints]
        x = np.arange(3) + (i - 1) * 0.27
        left.bar(x, values, 0.25, color=color, label=label)
        for a, b in zip(x, values):
            left.text(a, b + 0.5, f"{b:.0f}", ha="center", fontsize=11)
    left.set_xticks(range(3), [f"{j} joint" for j in joints])
    left.set_ylabel("mean angle error (mrad)")
    left.set_title("Prediction from the commands alone")
    left.grid(axis="y", lw=0.8)
    left.set_axisbelow(True)
    left.tick_params(length=0)
    left.set_ylim(0, 38)
    left.legend(ncols=3, loc="upper left", fontsize=11, columnspacing=1.2, handlelength=1, borderaxespad=0.2)

    rows = result["payload_g"]["rows"]
    rng = np.random.default_rng(0)
    true = np.array([r["true"] for r in rows]) * 1e3
    right.plot([0, 280], [0, 280], color=SOFT, lw=1, ls=(0, (4, 4)))
    shift = rng.uniform(-3, 3, len(true))
    for kind, label, color, dx in (("no model", "Torque balance without friction", BLUE, -3), ("network", "Twin with network", YELLOW, 3)):
        right.scatter(true + shift + dx, [1e3 * r[kind] for r in rows], s=34, color=color, label=label, edgecolor=SURFACE, lw=0.8)
    right.set_xlabel("payload that was mounted (g)")
    right.set_ylabel("estimate after the run (g)")
    right.set_title("Payload without a force sensor")
    right.grid(lw=0.8)
    right.set_axisbelow(True)
    right.tick_params(length=0)
    right.legend(loc="upper left", fontsize=11, handletextpad=0.2)
    fig.savefig(core.ROOT / "docs/motor.png", dpi=130, bbox_inches="tight", pad_inches=0.25)


def transfer():
    result = load("transfer.json")
    names = {"plain": "Spring and damper", "plain, varied": "Spring and damper,\nvaried worlds", "twin": "Twin",
             "twin, varied": "Twin,\nvaried worlds"}
    places = (("home", "Own simulator"), ("other motor", "Other servos only"), ("unseen", "Unseen worlds"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (place, title) in zip(axes, places):
        for i, name in enumerate(names):
            values = [100 * r["good"] for r in result["variants"][name][place]]
            color = AQUA if name.startswith("twin") else BLUE
            ax.barh(i, np.mean(values), 0.6, color=color, alpha=0.45)
            ax.scatter(values, np.full(len(values), i) + np.linspace(-0.16, 0.16, len(values)), s=30, color=color, edgecolor=INK, lw=0.7, zorder=3)
            ax.text(104, i, f"{np.mean(values):.0f} %", va="center", fontsize=12.5, fontweight="semibold")
        ax.set_title(title, fontsize=13)
        ax.set_xlim(0, 122)
        ax.set_xticks([0, 50, 100], ["0", "50", "100 %"])
        ax.tick_params(length=0)
        ax.grid(axis="x", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(4), names.values())
    axes[0].tick_params(axis="y", labelcolor=INK)
    axes[0].invert_yaxis()
    fig.supxlabel("walks without a fall and within 0.05 m/s of the commanded speed; every dot is one training", fontsize=12, color=SOFT, y=-0.04)
    fig.savefig(core.ROOT / "docs/transfer.png", dpi=130, bbox_inches="tight", pad_inches=0.25)


if __name__ == "__main__":
    motor()
    if (core.ROOT / "results/transfer.json").exists():
        transfer()
