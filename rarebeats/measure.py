"""Clinical measurements taken from a beat, to check synthetic beats against what cardiologists look for."""
from __future__ import annotations

import numpy as np

from .beats import LENGTH

MS = 800 / LENGTH           # milliseconds per sample
R_AT = int(360 / MS)        # sample holding the R peak
QRS = slice(R_AT - int(70 / MS), R_AT + int(90 / MS))


def measurements(x: np.ndarray) -> dict[str, np.ndarray]:
    """`x`: N x 8 x 128 in mV (I, II, V1-V6)."""
    before = np.median(x[..., R_AT - int(130 / MS): R_AT - int(90 / MS)], -1, keepdims=True)
    q = (x - before)[..., QRS]
    net = lambda v: v.max(-1) + v.min(-1)  # R height less S depth, as read off paper; areas drift with the baseline
    lead_i, avf = net(q[:, 0]), net(q[:, 1] - q[:, 0] / 2)
    axis = np.degrees(np.arctan2(avf * 2 / np.sqrt(3), lead_i))
    speed = np.abs(np.gradient(x, axis=-1)).max(1)[:, R_AT - int(120 / MS): R_AT + int(140 / MS)]
    fast = speed > 0.12 * speed.max(1, keepdims=True)
    first, last = fast.argmax(1), fast.shape[1] - 1 - fast[:, ::-1].argmax(1)
    return {"QRS axis (degrees)": axis, "QRS duration (ms)": (last - first) * MS,
            "R wave in V1 (mV)": q[:, 2].max(-1),
            "Sokolow-Lyon voltage (mV)": -q[:, 2].min(-1) + q[:, 6:8].max((1, 2)),
            # Rise in the 50 ms before the main upstroke, relative to the R wave: large in pre-excitation.
            "Early QRS slope (share of R)": np.abs((x - before)[..., R_AT - int(50 / MS)]).max(1) / np.abs(q).max((1, 2))}


def circular_median(deg):
    """Median angle, taken around the circular mean so that 179 and -179 count as neighbours."""
    m = np.degrees(np.angle(np.exp(1j * np.radians(deg)).mean()))
    return float((m + np.median((deg - m + 180) % 360 - 180) + 180) % 360 - 180)
