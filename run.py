"""The experiment:  python run.py   (resumable; about two and a half hours on two cores)

One "cell" is a set of training patients and a fold of unseen test patients.
  made rare   LAFB, IRBBB, LVH: only 10, 30 or 100 positive recordings may be used; the test fold keeps them all
  truly rare  WPW, RVH, ILBBB, LPFB: every positive outside the test fold is used
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rarebeats.augment import Generators, classic, smote
from rarebeats.data import ATTRIBUTES, MADE_RARE, RARE, load
from rarebeats.detector import fit_predict, pretrain

ROOT = Path(__file__).parent
WORK = ROOT / "data/processed"
N_SYNTHETIC = 400
CELLS = [("made", n, fold) for n in (10, 30) for fold in range(4)] + [("rare", 0, fold) for fold in range(5)] + [("made", 100, fold) for fold in range(4)]


def run_cell(cell):
    kind, n, fold = cell
    out = WORK / "cells" / f"{kind}_{n}_{fold}.npz"
    if out.exists():
        return f"{out.stem} already done"
    torch.set_num_threads(1)
    d = load(WORK)
    rng = np.random.default_rng(1000 * fold + n)
    train = (d.fold >= 0) & (d.fold != fold)
    few = {}
    for code in (RARE if kind == "rare" else MADE_RARE):
        have = np.flatnonzero(train & d.positive(code))
        few[code] = np.sort(rng.choice(have, n, replace=False)) if n else have
    made = Generators(d, torch.load(WORK / "diffusion.pt"), torch.load(WORK / "gan.pt"), seed=fold).fit(few)
    start = torch.load(WORK / "detector.pt", weights_only=False)
    save = {}
    for code, idx in few.items():
        neg = np.flatnonzero(train & d.absent(code))
        test = np.flatnonzero((d.fold == fold) & (d.positive(code) | d.absent(code)))
        x = d.x[idx]
        extra = {"repeat": None, "classic": classic(x, N_SYNTHETIC, rng), "smote": smote(x, N_SYNTHETIC, rng),
                 "gan": made.gan(code, N_SYNTHETIC, rng), "diffusion": made.diffusion(code, N_SYNTHETIC, rng)}
        for name, s in extra.items():
            for start_name, st in (("scratch", None), ("pretrained", start)):
                if name == "smote" and st is not None:
                    continue
                save[f"{code}/{start_name}/{name}"] = fit_predict(d.x[neg], x, d.x[test], s, st, seed=fold).astype(np.float32)
        save |= {f"{code}/test": test, f"{code}/few": idx, f"{code}/x_gan": extra["gan"].astype(np.float16),
                 f"{code}/x_diffusion": extra["diffusion"].astype(np.float16)}
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, **save)
    return f"{out.stem} done"


if __name__ == "__main__":
    if not (WORK / "detector.pt").exists():
        d = load(WORK)
        i = np.flatnonzero(d.generator_pool)
        torch.save(pretrain(d.x[i], d.attributes[i][:, : len(ATTRIBUTES)]), WORK / "detector.pt")
    with ProcessPoolExecutor(2) as pool:
        for message in pool.map(run_cell, CELLS):
            print(message, flush=True)
