"""Draw the README figures from results/metrics.json and the saved cells (run after analyze.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rarebeats.beats import LENGTH
from rarebeats.data import MADE_RARE, RARE, load

ROOT = Path(__file__).parent
OUT = ROOT / "results/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200, "figure.constrained_layout.use": True})
GROUPS = ["10 recordings", "30 recordings", "100 recordings", "truly rare"]
NAMES = {"repeat": "No synthetic data", "classic": "Simple distortions", "smote": "SMOTE", "gan": "GAN", "diffusion": "Diffusion"}


def beats(d):
    """Real and synthetic beats side by side, in the lead that shows each condition best."""
    show = [("WPW", "rare_0_0", 6, "V5"), ("RVH", "rare_0_0", 2, "V1"), ("LPFB", "rare_0_0", 0, "I"), ("LVH", "made_100_0", 6, "V5")]
    fig, axes = plt.subplots(len(show), 3, figsize=(9.6, 9.2), sharex=True, sharey="row")
    t = np.arange(LENGTH) * 800 / LENGTH - 360
    rng = np.random.default_rng(0)
    for i, (row, (code, cell, lead, lead_name)) in enumerate(zip(axes, show)):
        z = np.load(ROOT / f"data/processed/cells/{cell}.npz")
        test = z[f"{code}/test"]
        sets = [("Real, unseen patients", d.x[test[d.positive(code)[test]]], MUTED), ("Diffusion", z[f"{code}/x_diffusion"], BLUE),
                ("GAN", z[f"{code}/x_gan"], ORANGE)]
        for ax, (name, x, colour) in zip(row, sets):
            for k in rng.choice(len(x), min(12, len(x)), replace=False):
                ax.plot(t, x[k, lead] * d.scale[lead], color=colour, lw=1, alpha=0.6)
            if i == 0:
                ax.set_title(name)
        row[0].set_ylabel(f"{code}, lead {lead_name} (mV)", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("ms from R peak")
    fig.savefig(OUT / "beats.png")


def gains(res):
    """AUPRC gained over the same detector with no synthetic data."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    styles = [("classic", MUTED, "s"), ("gan", ORANGE, "D"), ("diffusion", BLUE, "o")]
    for ax, start, title in zip(axes, ("scratch", "pretrained"), ("Detector trained from scratch", "Detector pretrained on common ECGs")):
        ax.axhline(0, color="#9a9a9a", lw=1.2)
        for j, (m, colour, mark) in enumerate(styles):
            x = np.arange(len(GROUPS)) + (j - 1) * 0.2
            e = [res["gains"][g][f"{start}/{m}"] for g in GROUPS]
            ax.vlines(x, [v["ci"][0] for v in e], [v["ci"][1] for v in e], color=colour, lw=2)
            ax.plot(x, [v["auprc"] for v in e], mark, color=colour, ms=8, mec="white", mew=1.2, label=NAMES[m])
        ax.set_xticks(range(len(GROUPS)), ["10", "30", "100", "Truly rare\n(41-143)"], color=INK)
        ax.set_xlabel("Positive recordings available for training")
        ax.set_title(title)
    axes[0].set_ylabel("Change in AUPRC against no synthetic data")
    axes[1].legend(frameon=False, labelcolor=INK, loc="best")
    fig.savefig(OUT / "gains.png")


def levels(res):
    """Every method on one scale, so pretraining and synthetic data can be compared directly."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for key, colour, ls, label in [("scratch/repeat", MUTED, "-", "From scratch, no synthetic data"), ("scratch/diffusion", BLUE, "-", "From scratch + diffusion"),
                                   ("pretrained/repeat", ORANGE, "-", "Pretrained, no synthetic data"), ("pretrained/diffusion", AQUA, "-", "Pretrained + diffusion")]:
        v = [res["groups"][g]["methods"][key]["auprc"] for g in GROUPS[:3]]
        ax.plot([10, 30, 100], v, ls, marker="o", color=colour, lw=2, ms=8, mec="white", mew=1.2, label=label)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100], ["10", "30", "100"])
    ax.minorticks_off()
    ax.set(xlabel="Positive recordings available for training", ylabel="AUPRC on unseen patients")
    ax.legend(frameon=False, labelcolor=INK, loc="lower right")
    fig.savefig(OUT / "levels.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "results/metrics.json").read_text())
    d = load(ROOT / "data/processed")
    beats(d)
    gains(res)
    levels(res)
