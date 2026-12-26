"""A small convolutional network that decides whether one beat shows one condition."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Detector(nn.Module):
    def __init__(self, outputs=1, w=32):
        super().__init__()
        layers, a = [], 8
        for b in (w, w, 2 * w, 2 * w):
            layers += [nn.Conv1d(a, b, 7, padding=3), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2)]
            a = b
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(a * 8, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, outputs))

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


def pretrain(x, y, epochs=6, seed=0):
    """Learn ordinary findings on the generators' own patients (multi-label)."""
    torch.manual_seed(seed)
    net = Detector(y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.01)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(x) // 128))
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(128)[: len(x) // 128]:
            loss = F.binary_cross_entropy_with_logits(net(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net


def fit_predict(negatives, positives, test, synthetic=None, start=None, steps=300, batch=128, seed=0):
    """Scores for `test`. Every batch is half negative and half positive, whichever method is used, so the
    methods differ only in where the positives come from: with `synthetic`, half of them are made up."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Detector()
    if start is not None:
        net.body = copy.deepcopy(start.body)
        net.head[2] = copy.deepcopy(start.head[2])
    slow = 0.2 if start is not None else 1.0
    opt = torch.optim.AdamW([{"params": net.body.parameters(), "lr": 1e-3 * slow}, {"params": net.head.parameters(), "lr": 1e-3}],
                            weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-3 * slow, 1e-3], total_steps=steps)
    pools = [(torch.from_numpy(negatives), batch // 2)]
    if synthetic is None:
        pools.append((torch.from_numpy(positives), batch // 2))
    else:
        pools += [(torch.from_numpy(positives), batch // 4), (torch.from_numpy(synthetic), batch // 4)]
    y = torch.cat([torch.zeros(batch // 2), torch.ones(batch // 2)])
    net.train()
    for _ in range(steps):
        x = torch.cat([p[torch.randint(len(p), (n,), generator=g)] for p, n in pools])
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(t) for t in torch.from_numpy(test).split(2048)]).numpy()
