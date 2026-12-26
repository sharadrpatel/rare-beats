"""Score every cell and write results/metrics.json  (run after run.py)"""
import json
from pathlib import Path

import numpy as np

from rarebeats.data import MADE_RARE, RARE, load
from rarebeats.detector import fit_predict
from rarebeats.measure import circular_median, measurements

ROOT = Path(__file__).parent
METHODS = ["scratch/repeat", "scratch/classic", "scratch/smote", "scratch/gan", "scratch/diffusion",
           "pretrained/repeat", "pretrained/classic", "pretrained/gan", "pretrained/diffusion"]
PAIRS = [("scratch/diffusion", "scratch/repeat"), ("scratch/diffusion", "scratch/classic"), ("scratch/diffusion", "scratch/smote"),
         ("scratch/diffusion", "scratch/gan"), ("pretrained/repeat", "scratch/diffusion"),
         ("pretrained/diffusion", "pretrained/repeat"), ("pretrained/diffusion", "pretrained/classic"),
         ("pretrained/diffusion", "pretrained/gan"), ("pretrained/classic", "pretrained/repeat")]
BOOT = 1000


def scores(y, s, w):
    """Average precision and AUROC for each row of patient weights `w` (rows x tests)."""
    o = np.argsort(-s, kind="stable")
    y, w = y[o], w[:, o]
    tp, fp = np.cumsum(w * y, 1), np.cumsum(w * ~y, 1)
    pos, neg = np.where(tp[:, -1:] > 0, tp[:, -1:], np.nan), fp[:, -1:]
    ap = (w * y * tp / np.maximum(tp + fp, 1e-9)).sum(1) / pos[:, 0]
    auc = (w * ~y * tp).sum(1) / (pos * neg)[:, 0]
    return np.stack([ap, auc])


def ci(a):
    # With 8 to 15 positives in a fold, a rare resample has none and no score; those draws are left out.
    return [round(float(v), 3) for v in np.nanpercentile(a, [2.5, 97.5])]


def group_summary(cells):
    """`cells`: list of {method: 2 x (1 + BOOT)}; column 0 is the real sample, the rest are resampled patients."""
    m = {k: np.mean([c[k] for c in cells], 0) for k in METHODS}
    out = {"cells": len(cells), "methods": {k: {"auprc": round(float(v[0, 0]), 3), "auprc_ci": ci(v[0, 1:]),
                                                "auroc": round(float(v[1, 0]), 3)} for k, v in m.items()}, "pairs": {}}
    for a, b in PAIRS:
        d = m[a] - m[b]
        out["pairs"][f"{a} - {b}"] = {
            "auprc": round(float(d[0, 0]), 3), "ci": ci(d[0, 1:]), "auroc": round(float(d[1, 0]), 3), "auroc_ci": ci(d[1, 1:]),
            "cells_better": int(sum(c[a][0, 0] > c[b][0, 0] for c in cells))}
    return out


def gains_over_nothing(cells):
    """Each method against the same detector with no synthetic data."""
    m = {k: np.mean([c[k][0] for c in cells], 0) for k in METHODS}
    out = {}
    for k in METHODS:
        d = m[k] - m[k.split("/")[0] + "/repeat"]
        if not k.endswith("repeat"):
            out[k] = {"auprc": round(float(d[0]), 3), "ci": ci(d[1:])}
    return out


def nearest(a, b):
    """Distance from each beat in `a` to its closest beat in `b`."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return np.sqrt(np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T, 0)).min(1)


def distance(name, a, b):
    if "axis" in name:
        return abs((circular_median(a) - circular_median(b) + 180) % 360 - 180)
    return abs(np.median(a) - np.median(b))


if __name__ == "__main__":
    d = load(ROOT / "data/processed")
    by_group, by_code, real, realism, copies, told_apart = {}, {}, {}, {}, {}, {}
    for path in sorted((ROOT / "data/processed/cells").glob("*.npz")):
        z = np.load(path)
        kind, n, fold = path.stem.split("_")
        rng = np.random.default_rng(int(fold))  # the same resampled patients for every method and condition in a fold
        ids, inverse = np.unique(d.patient, return_inverse=True)
        in_fold = np.unique(inverse[d.fold == int(fold)])
        weight = np.zeros((BOOT + 1, len(ids)))
        weight[0] = 1
        weight[1:, in_fold] = rng.multinomial(len(in_fold), np.ones(len(in_fold)) / len(in_fold), BOOT)
        for code in (RARE if kind == "rare" else MADE_RARE):
            test, few = z[f"{code}/test"], z[f"{code}/few"]
            y, w = d.positive(code)[test], weight[:, inverse[test]]
            cell = {m: scores(y, z[f"{code}/{m}"], w) for m in METHODS}
            by_group.setdefault("truly rare" if kind == "rare" else f"{n} recordings", []).append(cell)
            by_code.setdefault(code if kind == "rare" else f"{code} {n}", []).append(cell)
            if kind == "made" and n != "100":
                continue
            held = d.x[test[y]]
            for g in ("diffusion", "gan"):
                fake = z[f"{code}/x_{g}"].astype(np.float32)
                a, b = nearest(fake, d.x[few]), nearest(held, d.x[few])
                copies.setdefault((code, g), []).append((np.median(a) / np.median(b), (a < np.percentile(b, 1)).mean()))
                mv = lambda v: v * d.scale[:, None]
                for name, v in measurements(mv(fake)).items():
                    realism.setdefault((code, name, g), []).append(v)
                if kind == "made":  # can a fresh network tell held-out real beats from synthetic ones?
                    k = min(len(held), len(fake)) // 2
                    s = fit_predict(held[:k], fake[:k], np.concatenate([held[k:2 * k], fake[k:2 * k]]), seed=0)
                    yy = np.r_[np.zeros(k, bool), np.ones(k, bool)]
                    told_apart.setdefault((code, g), []).append(scores(yy, s, np.ones((1, 2 * k)))[1, 0])
            for name, v in measurements(held * d.scale[:, None]).items():
                real.setdefault((code, name), []).append(v)
    res = {"recordings": len(d.x), "patients": int(len(np.unique(d.patient))), "generator_pool": int(d.generator_pool.sum()),
           "detector_pool": int((d.fold >= 0).sum()), "positives": {c: int(d.positive(c).sum()) for c in (*RARE, *MADE_RARE)},
           "groups": {k: group_summary(v) for k, v in by_group.items()},
           "conditions": {k: group_summary(v) for k, v in by_code.items()},
           "gains": {k: gains_over_nothing(v) for k, v in by_group.items()},
           "copying": {f"{c} {g}": {"distance_ratio": round(float(np.mean([a for a, _ in v])), 2),
                                    "closer_than_1pct_of_real": round(float(np.mean([b for _, b in v])), 3)} for (c, g), v in copies.items()},
           "told_apart_auc": {f"{c} {g}": round(float(np.mean(v)), 3) for (c, g), v in told_apart.items()}, "measurements": {}}
    normal = measurements(d.x[(d.fold >= 0) & d.positive("NORM")] * d.scale[:, None])
    mid = lambda name, v: round(circular_median(v) if "axis" in name else float(np.median(v)), 2)
    for (code, name), v in real.items():
        v = np.concatenate(v)
        row = {"normal": mid(name, normal[name]), "real": mid(name, v)}
        for g in ("diffusion", "gan"):
            f = np.concatenate(realism[code, name, g])
            row[g], row[g + "_gap"] = mid(name, f), round(float(distance(name, f, v)), 2)
        res["measurements"].setdefault(code, {})[name] = row
    (ROOT / "results/metrics.json").write_text(json.dumps(res, indent=2))
    for k, v in (*res["groups"].items(), *res["conditions"].items()):
        print(f"\n{k} ({v['cells']} cells)", {m: (e["auprc"], e["auroc"]) for m, e in v["methods"].items()})
        for p, e in v["pairs"].items():
            print("   ", p, e)
    print(json.dumps({k: res[k] for k in ("copying", "told_apart_auc", "measurements")}, indent=1))
