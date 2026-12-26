import numpy as np
import pytest
import torch

from rarebeats import diffusion, gan
from rarebeats.augment import classic, smote
from rarebeats.beats import FS, all_twelve, r_peaks, representative_beat
from rarebeats.data import batches
from rarebeats.measure import R_AT, circular_median, measurements


def ecg(rate=70, seconds=10, noise=0.02, seed=0):
    t = np.arange(seconds * FS) / FS
    x = np.zeros((8, len(t)))
    beats = np.arange(0.5, seconds - 0.5, 60 / rate)
    for b in beats:
        x += np.outer(np.linspace(0.5, 1.5, 8), np.exp(-((t - b) / 0.012) ** 2) + 0.2 * np.exp(-((t - b - 0.25) / 0.05) ** 2))
    return x + np.random.default_rng(seed).normal(0, noise, x.shape), beats


def test_limb_leads_obey_einthoven():
    y = all_twelve(np.random.default_rng(0).normal(size=(3, 8, 128)))
    assert y.shape == (3, 12, 128)
    assert np.allclose(y[:, 0] + y[:, 2], y[:, 1])          # I + III = II
    assert np.allclose(y[:, 3] + y[:, 4] + y[:, 5], 0)       # aVR + aVL + aVF = 0


def test_every_beat_is_found():
    x, beats = ecg()
    found = r_peaks(x) / FS
    assert len(found) == len(beats) and np.abs(found - beats).max() < 0.03


def test_representative_beat_is_clean_and_ignores_an_ectopic():
    x, beats = ecg(noise=0.05)
    clean = representative_beat(x)
    k = int(beats[4] * FS)
    x[:, k - 60:k + 60] = -2 * np.hanning(120)
    assert np.abs(representative_beat(x) - clean).max() < 0.15
    assert abs(int(np.abs(clean[7]).argmax()) - R_AT) <= 3


def test_too_few_beats_returns_none():
    assert representative_beat(ecg(seconds=3)[0]) is None


def test_new_attributes_change_nothing_before_training():
    torch.manual_seed(0)
    net = diffusion.UNet(5)
    torch.nn.init.normal_(net.out[-1].weight)
    x, s, c = torch.randn(4, 8, 128), torch.rand(4), torch.randn(4, 5)
    wide = diffusion.add_attributes(net, 3)
    assert torch.allclose(net(x, s, c), wide(x, s, torch.cat([c, torch.randn(4, 3)], 1)), atol=1e-5)


def test_blank_condition_ignores_attributes():
    net = diffusion.UNet(3)
    torch.nn.init.normal_(net.out[-1].weight)
    x, s = torch.randn(2, 8, 128), torch.rand(2)
    a, b = torch.tensor([[1.0, 2, float("nan")]] * 2), torch.full((2, 3), float("nan"))
    assert torch.allclose(net(x, s, a), net(x, s, b))


def test_sampler_recovers_a_known_gaussian(monkeypatch):
    """With the exact denoiser for N(2, 0.5^2), the sampler must return that distribution."""
    exact = lambda net, x, sigma, cond: (0.25 * x + sigma[:, None, None] ** 2 * 2) / (0.25 + sigma[:, None, None] ** 2)
    monkeypatch.setattr(diffusion, "denoise", exact)
    y = diffusion.sample(None, torch.zeros(64, 1), steps=18)
    # Starting from noise of size 40 rather than infinity pulls the mean in by 2 * 0.5 / 40 = 0.025.
    assert y.mean().item() == pytest.approx(1.975, abs=0.01) and y.std().item() == pytest.approx(0.5, abs=0.03)


def test_one_diffusion_and_one_gan_step_run():
    x, c = torch.randn(32, 8, 128), torch.randn(32, 4)
    draw = batches([(x, c, 8)])
    assert diffusion.sample(diffusion.train(diffusion.UNet(4), draw, 1), c[:2], steps=3).shape == (2, 8, 128)
    assert gan.sample(gan.train(gan.Generator(4), gan.Critic(4), draw, 1), c[:2]).shape == (2, 8, 128)


def test_smote_stays_between_real_beats():
    x = np.random.default_rng(0).normal(size=(10, 8, 128)).astype(np.float32)
    y = smote(x, 50, np.random.default_rng(1))
    assert (y <= x.max(0) + 1e-5).all() and (y >= x.min(0) - 1e-5).all()


def test_classic_augmentation_keeps_the_r_peak_in_place():
    x = np.repeat(np.exp(-((np.arange(128) - 58) / 2.0) ** 2)[None, None], 8, 1).astype(np.float32)
    y = classic(x, 40, np.random.default_rng(0))
    assert np.abs(y[:, 0].argmax(-1) - 58).max() <= 4


def test_axis_measurement():
    bump = np.exp(-((np.arange(128) - R_AT) / 2.0) ** 2)
    x = np.zeros((2, 8, 128))
    x[0, 0], x[0, 1] = bump, bump / 2              # only lead I: axis 0
    x[1, 0], x[1, 1] = bump * 0, bump              # only aVF: axis +90
    assert measurements(x)["QRS axis (degrees)"] == pytest.approx([0, 90], abs=1)
    assert abs(circular_median(np.array([170.0, -170, 180]))) == pytest.approx(180, abs=1)
