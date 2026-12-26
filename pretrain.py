"""Pretrain one generator on patients without any target condition:  python pretrain.py diffusion|gan"""
import os
import sys
from pathlib import Path

import torch

from rarebeats import diffusion, gan
from rarebeats.data import ATTRIBUTES, batches, load

ROOT = Path(__file__).parent

if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    torch.manual_seed(0)
    d = load(ROOT / "data/processed")
    i = d.generator_pool.nonzero()[0]
    n = len(ATTRIBUTES) + 3
    x, c = torch.from_numpy(d.x[i]), torch.from_numpy(d.attributes[i])
    print(len(i), "beats", flush=True)
    if sys.argv[1] == "diffusion":
        net = diffusion.train(diffusion.UNet(n), batches([(x, c, 128)]), 4000, log=250)
        torch.save(net.state_dict(), ROOT / "data/processed/diffusion.pt")
    else:
        g, k = gan.Generator(n), gan.Critic(n)
        ema = gan.train(g, k, batches([(x, c, 64)]), 6000, log=300)
        torch.save({"ema": ema.state_dict(), "critic": k.state_dict()}, ROOT / "data/processed/gan.pt")
