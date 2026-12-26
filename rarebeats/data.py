"""Labels, attributes and patient splits.

Three groups of patients never mix:
  generator pool  half of the patients without any target condition; pretrains the generators
  detector pool   everyone else, including all patients with a target condition; split again by
                  patient into training and test folds
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RARE = {"WPW": "Wolff-Parkinson-White", "RVH": "Right ventricular hypertrophy",
        "ILBBB": "Incomplete left bundle branch block", "LPFB": "Left posterior fascicular block"}
MADE_RARE = {"LAFB": "Left anterior fascicular block", "IRBBB": "Incomplete right bundle branch block",
             "LVH": "Left ventricular hypertrophy"}
TARGETS = [*RARE, *MADE_RARE]
# Common findings the generators are pretrained on.
ATTRIBUTES = ["NORM", "IMI", "ASMI", "AMI", "CLBBB", "CRBBB", "IVCD", "1AVB", "ISC_", "ISCAL", "NDT", "NST_", "STD_",
              "LVOLT", "QWAVE", "AFIB", "STACH", "SBRAD", "PACE", "PVC"]
SURE = 80  # annotators' stated likelihood, in percent


@dataclass
class Data:
    x: np.ndarray           # N x 8 x 128, each lead divided by its standard deviation in the generator pool
    scale: np.ndarray       # those standard deviations, in mV
    attributes: np.ndarray  # N x (len(ATTRIBUTES) + 3)
    codes: list[dict]
    patient: np.ndarray
    generator_pool: np.ndarray
    fold: np.ndarray        # 0..4 for the detector pool, -1 elsewhere

    def positive(self, code):
        return np.array([c.get(code, -1) >= SURE for c in self.codes])

    def absent(self, code):
        """True only when the code is not mentioned at all; doubtful cases are neither positive nor negative."""
        return np.array([code not in c for c in self.codes])

    def condition(self, idx, target=None):
        """Attribute rows for the generators, with one extra column per target condition."""
        extra = np.zeros((len(idx), len(TARGETS)), np.float32)
        if target is not None:
            extra[:, TARGETS.index(target)] = 1
        return torch.from_numpy(np.hstack([self.attributes[idx], extra]))


def load(folder: Path, seed: int = 0) -> Data:
    x = np.load(folder / "beats.npy")
    meta = pd.read_csv(folder / "meta.csv")
    codes = [ast.literal_eval(c) for c in meta.codes]
    age = meta.age.where(meta.age <= 90, 90).fillna(meta.age.median()).to_numpy()  # over-89s are stored as 300
    flags = np.array([[a in c for a in ATTRIBUTES] for c in codes], np.float32)
    attributes = np.column_stack([flags, (age - 60) / 17, meta.sex.to_numpy() - 0.5, meta.age.isna()]).astype(np.float32)

    patient = meta.patient_id.astype(int).to_numpy()
    has_target = np.array([any(t in c for t in TARGETS) for c in codes])
    affected = np.unique(patient[has_target])
    others = np.setdiff1d(patient, affected)
    rng = np.random.default_rng(seed)
    pool = rng.choice(others, len(others) // 2, replace=False)
    generator_pool = np.isin(patient, pool)
    detector = np.setdiff1d(patient, pool)
    # Deal patients into folds one condition at a time, rarest first, so every fold gets its share.
    fold_of, count = {}, 0
    for code in [*TARGETS, None]:
        members = detector if code is None else np.unique(patient[[code in c for c in codes]])
        for p in rng.permutation(members):
            if p not in fold_of:
                fold_of[p] = count % 5
                count += 1
    fold = np.array([fold_of.get(p, -1) for p in patient])
    scale = x[generator_pool].std((0, 2))
    return Data(x / scale[:, None], scale, attributes, codes, patient, generator_pool, fold)


def batches(sources, seed=0):
    """Endless (x, cond) batches. `sources` is a list of (x, cond, rows per batch)."""
    g = torch.Generator().manual_seed(seed)

    def draw():
        xs, cs = [], []
        for x, c, n in sources:
            i = torch.randint(len(x), (n,), generator=g)
            xs.append(x[i])
            cs.append(c[i])
        return torch.cat(xs), torch.cat(cs)
    return draw
