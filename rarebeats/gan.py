"""Class-conditional GAN with the relativistic loss and R1 + R2 penalties of Huang et al. (2024, "R3GAN")."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .diffusion import groups

Z = 64


class Block(nn.Module):
    def __init__(self, a, b, e):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(a, b, 5, padding=2), nn.Conv1d(b, b, 5, padding=2)
        self.film = nn.Linear(e, 2 * b)
        self.skip = nn.Conv1d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, e):
        scale, shift = self.film(e)[..., None].chunk(2, 1)
        h = F.leaky_relu(self.c1(x), 0.2) * (1 + scale) + shift
        return (self.skip(x) + F.leaky_relu(self.c2(h), 0.2)) / math.sqrt(2)


class Generator(nn.Module):
    def __init__(self, n_cond, widths=(96, 64, 48, 32), e=96):
        super().__init__()
        self.cond = nn.Linear(n_cond, e)
        self.map = nn.Sequential(nn.Linear(Z + e, e), nn.LeakyReLU(0.2), nn.Linear(e, e), nn.LeakyReLU(0.2))
        self.start = nn.Linear(e, widths[0] * 16)
        self.blocks = nn.ModuleList(Block(a, b, e) for a, b in zip((widths[0], *widths[:-1]), widths))
        self.out = nn.Conv1d(widths[-1], 8, 5, padding=2)

    def forward(self, z, cond):
        w = self.map(torch.cat([z, self.cond(cond)], 1))
        h = self.start(w).view(len(z), -1, 16)
        for k, b in enumerate(self.blocks):
            h = b(F.interpolate(h, scale_factor=2, mode="linear", align_corners=False) if k else h, w)
        return self.out(h)


class Critic(nn.Module):
    def __init__(self, n_cond, widths=(32, 48, 64, 96), e=96):
        super().__init__()
        self.cond = nn.Linear(n_cond, e)
        self.inp = nn.Conv1d(8, widths[0], 5, padding=2)
        self.blocks = nn.ModuleList(Block(a, b, e) for a, b in zip((widths[0], *widths[:-1]), widths))
        self.out = nn.Linear(widths[-1] * 16, e)

    def forward(self, x, cond):
        c = self.cond(cond)
        h = self.inp(x)
        for k, b in enumerate(self.blocks):
            h = b(F.avg_pool1d(h, 2) if k else h, c)
        return (self.out(h.flatten(1)) * c).sum(1) / math.sqrt(c.shape[1])


def penalty(critic, x, cond):
    x = x.detach().requires_grad_(True)
    out = critic(x, cond)
    g, = torch.autograd.grad(out.sum(), x, create_graph=True)
    return out, g.square().sum((1, 2)).mean()


def train(gen, critic, batches, steps, lr=2e-4, gamma=2.0, cond_boost=1.0, log=None):
    ema = copy.deepcopy(gen).eval()
    og = torch.optim.Adam(groups(gen, lr, cond_boost), betas=(0.0, 0.9))
    oc = torch.optim.Adam(groups(critic, lr, cond_boost), betas=(0.0, 0.9))
    for k in range(steps):
        scale = 0.1 + 0.9 * (1 + math.cos(math.pi * k / steps)) / 2
        for g in (*og.param_groups, *oc.param_groups):
            g["lr"] = g["base"] * scale
        x, c = batches()
        with torch.no_grad():
            fake = gen(torch.randn(len(x), Z), c)
        (r, r1), (f, r2) = penalty(critic, x, c), penalty(critic, fake, c)
        lc = F.softplus(f - r).mean() + gamma / 2 * (r1 + r2)
        oc.zero_grad(set_to_none=True)
        lc.backward()
        oc.step()
        x, c = batches()
        lg = F.softplus(critic(x, c).detach() - critic(gen(torch.randn(len(x), Z), c), c)).mean()
        og.zero_grad(set_to_none=True)
        lg.backward()
        og.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(gen.parameters()), 1 - 0.5 ** (1 / min(300, (k + 1) / 4 + 1)))
        if log and (k + 1) % log == 0:
            print(f"  step {k + 1:5d}  critic {lc.item():.3f}  generator {lg.item():.3f}", flush=True)
    return ema


@torch.no_grad()
def sample(gen, cond, seed=0):
    return gen(torch.randn(len(cond), Z, generator=torch.Generator().manual_seed(seed)), cond)
