#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import numpy as np
import torch
import torch.nn as nn

from diffusion_model.trainer_constrained import GaussianDiffusion
from med_ddpm.sampling.sample_shell_deface import paste_brain_normalized


def test_ring_disjoint_brain_numpy():
    head = np.random.rand(16, 16, 16) > 0.3
    brain = np.random.rand(16, 16, 16) > 0.7
    brain = brain & head
    ring = head & ~brain
    assert (ring & brain).sum() == 0
    assert ring.sum() >= 0


def test_weighted_p_losses_degenerates_to_mean():
    class DummyDenoise(nn.Module):
        def forward(self, x, t):
            return torch.zeros(x.shape[0], 2, *x.shape[2:], device=x.device, dtype=x.dtype)

    dev = torch.device("cpu")
    diff = GaussianDiffusion(
        DummyDenoise(),
        channels=2,
        input_size=8,
        depth_size=8,
        timesteps=20,
        loss_type="l1",
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(dev)

    b, d, h, w = 2, 8, 8, 8
    x = torch.randn(b, 2, d, h, w, device=dev)
    # [-1,1] -> 0 in [0,1] mapping disables tumor-driven physics branch
    cond = torch.full((b, 3, d, h, w), -1.0, device=dev)
    t = torch.randint(0, 20, (b,), device=dev)
    noise = torch.randn_like(x)

    _, unweighted, _ = diff.p_losses(x, t, condition_tensors=cond, noise=noise, loss_weight=None)
    w = torch.ones(b, 2, d, h, w, device=dev)
    _, weighted, _ = diff.p_losses(x, t, condition_tensors=cond, noise=noise, loss_weight=w)
    assert torch.allclose(unweighted, weighted, rtol=1e-5, atol=1e-5)


def test_paste_brain_zero_error_inside_mask():
    b, c, d, h, w = 1, 2, 9, 9, 9
    pred = torch.randn(b, c, d, h, w)
    orig = torch.randn(b, c, d, h, w)
    brain = torch.zeros(b, 1, d, h, w)
    brain[:, :, 2:6, 2:6, 2:6] = 1.0
    out = paste_brain_normalized(pred, orig, brain)
    m = brain.expand_as(pred) > 0.5
    assert torch.allclose(out[m], orig[m])
    assert torch.allclose(out[~m], pred[~m])


def test_weighted_l2_matches_manual():
    class DummyDenoise(nn.Module):
        def forward(self, x, t):
            return x[:, :2] * 0.0

    dev = torch.device("cpu")
    diff = GaussianDiffusion(
        DummyDenoise(),
        channels=2,
        input_size=4,
        depth_size=4,
        timesteps=10,
        loss_type="l2",
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(dev)

    b, d = 1, 4
    x = torch.randn(b, 2, d, d, d, device=dev)
    cond = torch.full((b, 3, d, d, d), -1.0, device=dev)
    t = torch.zeros(b, dtype=torch.long, device=dev)
    noise = torch.randn_like(x)
    w = torch.zeros(b, 2, d, d, d, device=dev)
    w[:, :, :2] = 1.0
    _, loss_w, _ = diff.p_losses(x, t, condition_tensors=cond, noise=noise, loss_weight=w)
    x_noisy = diff.q_sample(x, t, noise=noise)
    x_recon = diff.denoise_fn(torch.cat([x_noisy, cond], dim=1), t)
    diff_t = noise - x_recon
    manual = ((diff_t ** 2) * w).sum() / w.sum().clamp(min=1e-6)
    assert torch.allclose(loss_w, manual, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    test_ring_disjoint_brain_numpy()
    test_weighted_p_losses_degenerates_to_mean()
    test_paste_brain_zero_error_inside_mask()
    test_weighted_l2_matches_manual()
    print("test_shell_deface_sanity: OK")
