"""Class-conditional diffusion for 8 x 128 heartbeats, in the EDM formulation of Karras et al. (2022)."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

# Log-normal distribution of training noise levels. Much higher than is usual for images: a beat's energy sits in a
# few correlated samples, so its overall shape, and with it the diagnosis, is still visible under heavy noise.
P_MEAN, P_STD = 0.4, 1.5
SIGMA_MIN, SIGMA_MAX, RHO = 0.01, 40.0, 7.0


class Res(nn.Module):
    def __init__(self, a, b, e):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, a), nn.Conv1d(a, b, 5, padding=2)
        self.n2, self.c2 = nn.GroupNorm(8, b), nn.Conv1d(b, b, 5, padding=2)
        self.film = nn.Linear(e, 2 * b)
        self.skip = nn.Conv1d(a, b, 1) if a != b else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(e)[..., None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + scale) + shift))


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.h, self.n, self.qkv, self.out = heads, nn.GroupNorm(8, c), nn.Conv1d(c, 3 * c, 1), nn.Conv1d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, T = x.shape
        q, k, v = self.qkv(self.n(x)).view(B, 3, self.h, C // self.h, T).transpose(-1, -2).unbind(1)
        return x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, T))


class UNet(nn.Module):
    """`cond` is a vector of attributes (diagnoses, age, sex). A row of NaN means "unconditional"."""

    def __init__(self, n_cond, leads=8, widths=(32, 48, 64, 96), e=96):
        super().__init__()
        self.cond, self.null = nn.Linear(n_cond, e), nn.Parameter(torch.zeros(e))
        self.time = nn.Sequential(nn.Linear(64, e), nn.SiLU(), nn.Linear(e, e))
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(200), 32)))
        self.inp = nn.Conv1d(leads, widths[0], 5, padding=2)
        self.down, self.up, a = nn.ModuleList(), nn.ModuleList(), widths[0]
        for w in widths:
            self.down.append(nn.ModuleList([Res(a, w, e), Res(w, w, e)]))
            a = w
        self.mid = nn.ModuleList([Res(a, a, e), Attention(a), Res(a, a, e)])
        for w in reversed(widths):
            self.up.append(nn.ModuleList([Res(a + w, w, e), Res(w, w, e)]))
            a = w
        self.out = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv1d(a, leads, 5, padding=2))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, noise, cond):
        blank = cond.isnan().any(1, keepdim=True)
        c = torch.where(blank, self.null, self.cond(cond.nan_to_num()))
        w = noise[:, None] * self.freq
        e = F.silu(self.time(torch.cat([w.sin(), w.cos()], 1)) + c)
        h, skips = self.inp(x), []
        for k, (a, b) in enumerate(self.down):
            h = b(a(F.avg_pool1d(h, 2) if k else h, e), e)
            skips.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        for k, (a, b) in enumerate(self.up):
            h = F.interpolate(h, scale_factor=2, mode="linear", align_corners=False) if k else h
            h = b(a(torch.cat([h, skips.pop()], 1), e), e)
        return self.out(h)


def denoise(net, x, sigma, cond):
    """EDM preconditioning with unit data variance."""
    s = sigma[:, None, None]
    d = s**2 + 1
    return x / d + s / d.sqrt() * net(x / d.sqrt(), sigma.log() / 4, cond)


def loss_fn(net, x, cond, drop=0.1):
    sigma = (torch.randn(len(x)) * P_STD + P_MEAN).exp()
    s = sigma[:, None, None]
    cond = torch.where(torch.rand(len(x), 1) < drop, float("nan"), cond)
    out = denoise(net, x + s * torch.randn_like(x), sigma, cond)
    return ((s**2 + 1) / s**2 * (out - x) ** 2).mean()


def groups(net, lr, cond_boost):
    """The condition input gets its own learning rate: when fine-tuning, new diagnoses start from nothing."""
    cond = {id(p) for p in net.cond.parameters()}
    return [{"params": [p for p in net.parameters() if id(p) not in cond], "lr": lr, "base": lr},
            {"params": list(net.cond.parameters()), "lr": lr * cond_boost, "base": lr * cond_boost}]


def train(net, batches, steps, lr=2e-3, ema_half_life=300, cond_boost=1.0, log=None):
    """`batches()` yields (x, cond). Returns the exponential moving average of the weights."""
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(groups(net, lr, cond_boost), weight_decay=0.01, betas=(0.9, 0.99))
    run = 0.0
    for k in range(steps):
        for g in opt.param_groups:  # short warm-up, then cosine decay
            g["lr"] = g["base"] * min(1, (k + 1) / 100) * (0.05 + 0.95 * (1 + math.cos(math.pi * k / steps)) / 2)
        loss = loss_fn(net, *batches())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        beta = 0.5 ** (1 / min(ema_half_life, (k + 1) / 4 + 1))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - beta)
        run += loss.item()
        if log and (k + 1) % log == 0:
            print(f"  step {k + 1:5d}  loss {run / log:.4f}", flush=True)
            run = 0.0
    return ema


@torch.no_grad()
def sample(net, cond, steps=12, guidance=1.0, seed=0):
    """Deterministic second-order (Heun) sampler with classifier-free guidance (1 = none)."""
    g = torch.Generator().manual_seed(seed)
    i = torch.arange(steps) / (steps - 1)
    sig = (SIGMA_MAX ** (1 / RHO) + i * (SIGMA_MIN ** (1 / RHO) - SIGMA_MAX ** (1 / RHO))) ** RHO
    sig = torch.cat([sig, torch.zeros(1)])
    x = torch.randn(len(cond), 8, 128, generator=g) * sig[0]

    def slope(x, s):
        sv = s.expand(len(x))
        d = denoise(net, x, sv, cond)
        if guidance != 1.0:
            free = denoise(net, x, sv, torch.full_like(cond, float("nan")))
            d = free + guidance * (d - free)
        return (x - d) / s

    for a, b in zip(sig[:-1], sig[1:]):
        d = slope(x, a)
        y = x + (b - a) * d
        x = x + (b - a) * (d + slope(y, b)) / 2 if b > 0 else y
    return x


def add_attributes(net: UNet, n: int) -> UNet:
    """Copy of the network with `n` extra condition inputs. They start at zero, so nothing changes until training."""
    net = copy.deepcopy(net)
    old = net.cond
    net.cond = nn.Linear(old.in_features + n, old.out_features)
    with torch.no_grad():
        net.cond.weight.zero_()
        net.cond.weight[:, : old.in_features] = old.weight
        net.cond.bias.copy_(old.bias)
    return net
