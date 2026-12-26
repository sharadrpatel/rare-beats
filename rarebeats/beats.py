"""PTB-XL recordings -> one representative 12-lead heartbeat per recording.

Eight leads are kept (I, II, V1-V6). The other four are fixed linear combinations of I and II, so a
generator that produces eight leads can never produce a physically impossible set of twelve.
"""
from __future__ import annotations

import ast
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

FS = 500
LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
KEEP = [0, 1, 6, 7, 8, 9, 10, 11]          # their positions in PTB-XL's 12-lead order
BEFORE, AFTER = 180, 220                    # samples around the R peak: 360 ms and 440 ms
LENGTH = 128                                # stored samples per beat (160 Hz)
SOS = butter(3, [0.5, 40], "bandpass", fs=FS, output="sos")
QRS_BAND = butter(2, [8, 25], "bandpass", fs=FS, output="sos")


def all_twelve(x: np.ndarray) -> np.ndarray:
    """(..., 8, T) -> (..., 12, T) in the usual order, by Einthoven's and Goldberger's equations."""
    i, ii = x[..., 0, :], x[..., 1, :]
    limb = np.stack([i, ii, ii - i, -(i + ii) / 2, i - ii / 2, ii - i / 2], axis=-2)
    return np.concatenate([limb, x[..., 2:, :]], axis=-2)


def r_peaks(x: np.ndarray) -> np.ndarray:
    """R-peak samples from the energy of steep deflections summed over leads."""
    energy = np.convolve((np.gradient(sosfiltfilt(QRS_BAND, x, axis=-1), axis=-1) ** 2).sum(0), np.ones(50) / 50, "same")
    height = 0.25 * np.median([energy[k:k + FS * 2].max() for k in range(0, len(energy) - FS, FS)])
    return find_peaks(energy, height=height, distance=int(0.25 * FS))[0]


def representative_beat(x: np.ndarray) -> np.ndarray | None:
    """Median of the dominant beat shape. `x`: 8 x samples in mV at 500 Hz. None if too few clean beats."""
    x = sosfiltfilt(SOS, x, axis=-1)
    peaks = [p for p in r_peaks(x) if p - BEFORE - 40 >= 0 and p + AFTER + 40 <= x.shape[1]]
    if len(peaks) < 4:
        return None
    cut = np.stack([x[:, p - BEFORE - 40:p + AFTER + 40] for p in peaks])
    template = np.median(cut, 0)
    core = slice(40, -40)
    aligned = []
    for c in cut:  # shift each beat by up to 40 ms to match the template
        score = [np.sum(c[:, 40 + s:c.shape[1] - 40 + s] * template[:, core]) for s in range(-20, 21)]
        s = int(np.argmax(score)) - 20
        aligned.append(c[:, 40 + s:c.shape[1] - 40 + s])
    aligned = np.stack(aligned)
    m = np.median(aligned, 0)
    corr = np.array([np.corrcoef(a.ravel(), m.ravel())[0, 1] for a in aligned])
    good = corr > 0.8  # drops ectopic beats and artefacts
    if good.sum() < 4:
        return None
    beat = np.median(aligned[good], 0)
    beat = resample_poly(beat, LENGTH, BEFORE + AFTER, axis=-1, padtype="line")[:, :LENGTH]
    # The first samples can belong to the previous T wave when the heart is fast; the overall median cannot.
    return (beat - np.median(beat, axis=-1, keepdims=True)).astype(np.float32)


def read_record(raw: bytes) -> np.ndarray:
    """WFDB format 16, 12 leads, 1000 units per mV."""
    return np.frombuffer(raw, "<i2").reshape(-1, 12).T[KEEP] / 1000.0


def _batch(job):
    archive, names = job
    with zipfile.ZipFile(archive) as z:
        return [representative_beat(read_record(z.read(n))) for n in names]


def build(archive: Path, workers: int = 2) -> tuple[np.ndarray, pd.DataFrame]:
    with zipfile.ZipFile(archive) as z:
        root = next(n for n in z.namelist() if n.endswith("ptbxl_database.csv")).rsplit("/", 1)[0]
        meta = pd.read_csv(io.BytesIO(z.read(f"{root}/ptbxl_database.csv")))
        header = z.read(f"{root}/{meta.filename_hr[0]}.hea").decode().split("\n")
    if "1000" not in header[1] or header[1].split()[1] != "16":
        raise ValueError("unexpected signal format: " + header[1])
    names = [f"{root}/{f}.dat" for f in meta.filename_hr]
    jobs = [(archive, names[k:k + 200]) for k in range(0, len(names), 200)]
    with ProcessPoolExecutor(workers) as pool:
        beats = [b for part in pool.map(_batch, jobs) for b in part]
    ok = np.array([b is not None and np.isfinite(b).all() and 0.2 < np.ptp(b, axis=1).max() < 12 for b in beats])
    meta["codes"] = meta.scp_codes.map(ast.literal_eval)
    keep = meta[ok][["ecg_id", "patient_id", "age", "sex", "codes"]].reset_index(drop=True)
    return np.stack([b for b, k in zip(beats, ok) if k]), keep
