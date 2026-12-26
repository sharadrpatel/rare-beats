"""Five ways to stretch a handful of positive examples. Each returns `n` new beats made only from `x`."""
from __future__ import annotations

import numpy as np
import torch

from . import diffusion, gan
from .data import TARGETS, batches


def repeat(x, n, rng):
    return x[rng.integers(0, len(x), n)]


def classic(x, n, rng):
    """Random gain, small time shift and stretch, baseline tilt and noise."""
    y = repeat(x, n, rng)
    t = np.arange(y.shape[-1])
    out = np.empty_like(y)
    for k in range(n):
        warped = (t - 58) * rng.uniform(0.93, 1.07) + 58 + rng.uniform(-3, 3)  # sample 58 is the R peak
        out[k] = np.stack([np.interp(warped, t, lead) for lead in y[k]])
    gain = np.exp(rng.normal(0, 0.12, (n, 1, 1))) * np.exp(rng.normal(0, 0.05, (n, y.shape[1], 1)))
    tilt = rng.normal(0, 0.1, (n, y.shape[1], 1)) * np.linspace(-1, 1, y.shape[-1])
    return (out * gain + tilt + rng.normal(0, 0.03, y.shape)).astype(np.float32)


def smote(x, n, rng, k=5):
    """Points on the line between a beat and one of its nearest neighbours (Chawla et al., 2002)."""
    flat = x.reshape(len(x), -1)
    d = ((flat[:, None] - flat[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    near = np.argsort(d, 1)[:, : min(k, len(x) - 1)]
    a = rng.integers(0, len(x), n)
    b = near[a, rng.integers(0, near.shape[1], n)]
    w = rng.random((n, 1, 1)).astype(np.float32)
    return x[a] * (1 - w) + x[b] * w


# Chosen on bundle branch block in the generators' own patients, before any target condition was tried.
GUIDANCE = 1.5
# Chosen by tune.py for the closest match to the training patients on each condition's defining sign
# (axis for LAFB, voltage for LVH, V1 R wave for IRBBB). Each model gets its own best setting.
STEPS = {"diffusion": 600, "gan": 250}


class Generators:
    """Fine-tune the pretrained networks on a few positives of each target condition at once."""

    def __init__(self, data, diffusion_state, gan_state, steps=None, new_share=0.75, cond_boost=10.0, seed=0):
        self.d, self.seed, self.new_share, self.cond_boost = data, seed, new_share, cond_boost
        self.steps = STEPS if steps is None else {"diffusion": steps, "gan": steps}
        base = data.attributes.shape[1]
        net = diffusion.UNet(base)
        net.load_state_dict(diffusion_state)
        self.net = diffusion.add_attributes(net, len(TARGETS))
        gen, critic = gan.Generator(base), gan.Critic(base)
        gen.load_state_dict(gan_state["ema"])
        critic.load_state_dict(gan_state["critic"])
        self.gen, self.critic = (diffusion.add_attributes(m, len(TARGETS)) for m in (gen, critic))
        self.pool = np.flatnonzero(data.generator_pool)

    def _sources(self, few, rows):
        """Part of each batch is old data, so the network keeps what it knows about hearts in general."""
        d = self.d
        each = round(rows * self.new_share / len(few))
        out = [(torch.from_numpy(d.x[self.pool]), d.condition(self.pool), rows - each * len(few))]
        for code, idx in few.items():
            out.append((torch.from_numpy(d.x[idx]), d.condition(idx, code), each))
        return out

    def fit(self, few: dict[str, np.ndarray]):
        """`few` maps a condition to the training rows of its positive examples."""
        torch.manual_seed(self.seed)
        self.few = few
        self.net_ft = diffusion.train(self.net, batches(self._sources(few, 96), self.seed), self.steps["diffusion"], lr=5e-4,
                                       ema_half_life=60, cond_boost=self.cond_boost)
        self.gen_ft = gan.train(self.gen, self.critic, batches(self._sources(few, 64), self.seed), self.steps["gan"], lr=1e-4,
                                cond_boost=self.cond_boost)
        return self

    def _conditions(self, code, n, rng):
        # Age, sex and other findings are borrowed from real positives, with some jitter in age.
        c = self.d.condition(rng.choice(self.few[code], n), code)
        c[:, len(self.d.attributes[0]) - 3] += torch.from_numpy(rng.normal(0, 0.3, n).astype(np.float32))
        return c

    def diffusion(self, code, n, rng, guidance=GUIDANCE):
        c = self._conditions(code, n, rng)
        return diffusion.sample(self.net_ft, c, guidance=guidance, seed=int(rng.integers(1 << 31))).numpy()

    def gan(self, code, n, rng):
        return gan.sample(self.gen_ft, self._conditions(code, n, rng), seed=int(rng.integers(1 << 31))).numpy()
