"""How should the generators be fine-tuned?  python tune.py

Settings are compared only on how closely generated beats match the clinical measurements of the *training* patients
they were made from. No test patient and no detector score is looked at.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rarebeats.augment import Generators
from rarebeats.data import MADE_RARE, load
from rarebeats.measure import circular_median, measurements

WORK = Path(__file__).parent / "data/processed"
SETTINGS = {"gentle": dict(steps=250, new_share=0.5, cond_boost=1.0), "more new data": dict(steps=250, new_share=0.75, cond_boost=1.0),
            "+ fast condition input": dict(steps=250, new_share=0.75, cond_boost=10.0),
            "+ longer": dict(steps=600, new_share=0.75, cond_boost=10.0)}


def gap(name, a, b):
    """Difference in medians, in units of the training patients' spread."""
    if "axis" in name:
        return abs((circular_median(a) - circular_median(b) + 180) % 360 - 180) / 45
    return abs(np.median(a) - np.median(b)) / (np.subtract(*np.percentile(b, [75, 25])) / 1.35 + 1e-6)


def one(name):
    torch.set_num_threads(1)
    d, rng = load(WORK), np.random.default_rng(0)
    few = {c: rng.choice(np.flatnonzero((d.fold > 0) & d.positive(c)), 30, replace=False) for c in MADE_RARE}
    g = Generators(d, torch.load(WORK / "diffusion.pt"), torch.load(WORK / "gan.pt"), **SETTINGS[name]).fit(few)
    out = []
    for kind, make in (("diffusion", g.diffusion), ("gan", g.gan)):
        gaps, shown = [], []
        for c, idx in few.items():
            f, r = (measurements(x * d.scale[:, None]) for x in (make(c, 200, rng), d.x[idx]))
            gaps += [gap(k, f[k], r[k]) for k in r]
            key = {"LAFB": "QRS axis (degrees)", "LVH": "Sokolow-Lyon voltage (mV)", "IRBBB": "R wave in V1 (mV)"}[c]
            mid = circular_median if "axis" in key else np.median
            shown.append(f"{c} {key.split(' (')[0]} {mid(f[key]):.2f} (training {mid(r[key]):.2f})")
        out.append(f"{name:24s} {kind:10s} mean gap {np.mean(gaps):.2f}  " + "; ".join(shown))
    return "\n".join(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for line in pool.map(one, SETTINGS):
            print(line, flush=True)
