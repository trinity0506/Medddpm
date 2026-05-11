#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Debug sampler for normalized baseline/hybrid checkpoints.

This script is self-contained because the previous training/sampling entrypoints
may not be present in the current workspace snapshot. It uses the same UNet
architecture and the corrected DDPM posterior sampler.
"""


import argparse
import glob
import math
import os
from collections import OrderedDict

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadDualModality
from diffusion_model.unet_brats import create_model

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.9999)


def extract(a, t, x_shape):
    b = t.shape[0]
    out = a.to(t.device).gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


class DDPMDebugSampler(torch.nn.Module):
    def __init__(
        self,
        model,
        channels=2,
        input_size=128,
        depth_size=128,
        timesteps=250,
        enable_freq_reg=False,
        fr_low_lambda=0.10,
        fr_high_lambda=0.20,
        enable_detail_enhancer=False,
        de_base=0.05,
        de_gain=0.25,
        sampler_type='ddpm',
        ddim_eta=0.0,
        deterministic_last_k=0,
    ):
        super().__init__()
        self.model = model
        self.channels = channels
        self.input_size = input_size
        self.depth_size = depth_size
        self.num_timesteps = timesteps
        self.enable_freq_reg = enable_freq_reg
        self.fr_low_lambda = fr_low_lambda
        self.fr_high_lambda = fr_high_lambda
        self.enable_detail_enhancer = enable_detail_enhancer
        self.de_base = de_base
        self.de_gain = de_gain
        self.sampler_type = sampler_type
        self.ddim_eta = float(ddim_eta)
        self.deterministic_last_k = int(deterministic_last_k)

        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod).clamp(min=1e-20)
        self.register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod).clamp(min=1e-20))
        self.register_buffer('posterior_mean_coef2', (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod).clamp(min=1e-20))

    def compute_x0_from_noise(self, x_t, t, pred_noise):
        alpha = extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sigma = extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sigma * pred_noise) / alpha.clamp(min=1e-8)

    def q_posterior(self, x_start, x_t, t):
        mean = extract(self.posterior_mean_coef1, t, x_t.shape) * x_start + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        log_var = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, log_var

    @staticmethod
    def _lowpass3d(x):
        # Keep this lightweight and training-free; kernel=3 is enough to separate texture noise.
        return F.avg_pool3d(x, kernel_size=3, stride=1, padding=1)

    def _split_freq(self, x):
        low = self._lowpass3d(x)
        high = x - low
        return low, high

    def _apply_frequency_regulation(self, x_next, x0, t):
        # Dynamic schedule: stronger high-frequency correction in late denoising.
        t_scalar = float(t[0].item())
        progress = 1.0 - (t_scalar / max(self.num_timesteps - 1, 1))
        low_scale = self.fr_low_lambda * (0.5 + 0.5 * progress)
        high_scale = self.fr_high_lambda * (0.2 + 0.8 * progress)

        low_next, high_next = self._split_freq(x_next)
        low_x0, high_x0 = self._split_freq(x0)

        std_low_next = low_next.flatten(1).std(dim=1, unbiased=False).view(-1, 1, 1, 1, 1).clamp(min=1e-6)
        std_low_x0 = low_x0.flatten(1).std(dim=1, unbiased=False).view(-1, 1, 1, 1, 1)
        std_high_next = high_next.flatten(1).std(dim=1, unbiased=False).view(-1, 1, 1, 1, 1).clamp(min=1e-6)
        std_high_x0 = high_x0.flatten(1).std(dim=1, unbiased=False).view(-1, 1, 1, 1, 1)

        ratio_low = (std_low_x0 / std_low_next).clamp(0.8, 1.25)
        ratio_high = (std_high_x0 / std_high_next).clamp(0.7, 1.5)
        low_adj = low_next * (1.0 + low_scale * (ratio_low - 1.0))
        high_adj = high_next * (1.0 + high_scale * (ratio_high - 1.0))
        return (low_adj + high_adj).clamp(-1.0, 1.0)

    def _apply_detail_enhancer(self, x_next, x0, t):
        # Keep low-frequency structure from x_next, but guide high-frequency toward x0_pred.
        t_scalar = float(t[0].item())
        progress = 1.0 - (t_scalar / max(self.num_timesteps - 1, 1))
        blend = min(max(self.de_base + self.de_gain * progress, 0.0), 0.6)
        low_next, high_next = self._split_freq(x_next)
        _, high_x0 = self._split_freq(x0)
        enhanced = low_next + (1.0 - blend) * high_next + blend * high_x0
        return enhanced.clamp(-1.0, 1.0)

    @torch.no_grad()
    def p_sample(self, x, t, condition):
        model_in = torch.cat([x, condition], dim=1)
        pred_noise = self.model(model_in, t)
        x0 = self.compute_x0_from_noise(x, t, pred_noise).clamp(-1.0, 1.0)
        model_mean, model_log_var = self.q_posterior(x0, x, t)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (x.ndim - 1)))
        b = x.shape[0]
        det_mask = (t.view(b, *([1] * (x.ndim - 1))) < self.deterministic_last_k).float()
        use_stochastic = nonzero_mask * (1.0 - det_mask)
        x_next = model_mean + use_stochastic * torch.exp(0.5 * model_log_var) * noise
        if self.enable_freq_reg:
            x_next = self._apply_frequency_regulation(x_next, x0, t)
        if self.enable_detail_enhancer:
            x_next = self._apply_detail_enhancer(x_next, x0, t)
        return x_next

    @torch.no_grad()
    def p_sample_ddim(self, x, t, condition):
        model_in = torch.cat([x, condition], dim=1)
        pred_noise = self.model(model_in, t)
        alpha_bar_t = extract(self.alphas_cumprod, t, x.shape)
        sqrt_alpha = alpha_bar_t.sqrt().clamp(min=1e-8)
        pred_x0 = (
            x - extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape) * pred_noise
        ) / sqrt_alpha
        pred_x0 = pred_x0.clamp(-1.0, 1.0)
        b = t.shape[0]
        mask_tpos = (t > 0).float().view(b, *([1] * (x.ndim - 1)))
        alpha_prev_sel = extract(self.alphas_cumprod, (t - 1).clamp(min=0), x.shape)
        alpha_prev = mask_tpos * alpha_prev_sel + (1.0 - mask_tpos) * torch.ones_like(alpha_bar_t)
        denom = (1.0 - alpha_bar_t).clamp(min=1e-8)
        ratio = (1.0 - alpha_prev) / denom * (1.0 - alpha_bar_t / alpha_prev.clamp(min=1e-8))
        ratio = ratio.clamp(min=0.0)
        sigma = self.ddim_eta * torch.sqrt(ratio)
        c = (1.0 - alpha_prev - sigma * sigma).clamp(min=0.0)
        dir_xt = torch.sqrt(c) * pred_noise
        noise = torch.randn_like(x)
        nonzero = (t != 0).float().reshape(b, *((1,) * (x.ndim - 1)))
        x_prev = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + nonzero * sigma * noise
        return x_prev

    @torch.no_grad()
    def sample(self, batch_size, condition):
        device = next(self.parameters()).device
        shape = (batch_size, self.channels, self.depth_size, self.input_size, self.input_size)
        img = torch.randn(shape, device=device)
        desc = f"sampling ({self.sampler_type})"
        for i in tqdm(reversed(range(self.num_timesteps)), total=self.num_timesteps, desc=desc):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            if self.sampler_type == 'ddim':
                if self.enable_freq_reg or self.enable_detail_enhancer:
                    raise RuntimeError('freq_reg / detail_enhancer are only wired for DDPM p_sample; disable them for DDIM.')
                img = self.p_sample_ddim(img, t, condition)
            else:
                img = self.p_sample(img, t, condition)
        return img.clamp(-1.0, 1.0)


def resize_3d(data, size):
    if tuple(data.shape) == tuple(size):
        return data.astype(np.float32)
    x = torch.from_numpy(data.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    y = F.interpolate(x, size=size, mode='trilinear', align_corners=False)
    return y.squeeze().numpy().astype(np.float32)


def normalize_mri(data):
    data = data.astype(np.float32)
    finite = np.isfinite(data)
    if not finite.any():
        return np.zeros_like(data, dtype=np.float32)
    vals = data[finite]
    fg = vals[vals > 0]
    ref = fg if fg.size > 16 else vals
    lo, hi = np.percentile(ref, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(ref.min()), float(ref.max())
    data = np.clip(data, lo, hi)
    data = (data - lo) / (hi - lo + 1e-8)
    data = data * 2.0 - 1.0
    data[~finite] = -1.0
    return data.astype(np.float32)


def brain_mask_from_mri(raw):
    norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    pos = norm[norm > 0]
    threshold = np.percentile(pos, 25) if pos.size > 0 else 0.1
    mask = (norm > threshold).astype(np.float32)
    try:
        from scipy import ndimage
        mask = ndimage.binary_closing(mask, structure=np.ones((5, 5, 5))).astype(np.float32)
        mask = ndimage.binary_opening(mask, structure=np.ones((3, 3, 3))).astype(np.float32)
        labeled, num = ndimage.label(mask)
        if num > 0:
            sizes = ndimage.sum(mask, labeled, range(1, num + 1))
            mask = (labeled == (int(np.argmax(sizes)) + 1)).astype(np.float32)
    except Exception:
        pass
    bg = 1.0 - mask
    return np.stack([bg, mask], axis=0).astype(np.float32)


def load_ixi_sample(folder, mask_folder, input_size, depth_size, index=0):
    ds = NiftiWholeHeadDualModality(
        t1_folder=folder,
        t2_folder=folder,
        input_size=input_size,
        depth_size=depth_size,
        transform=None,
        target_transform=None,
        num_classes=2,
        mask_folder=mask_folder,
    )
    data = ds[index % len(ds)]
    path = ds.pairs[index % len(ds)][0]
    return path, data["input"], data["target"]


def load_atlas_condition(mask_path, input_size, depth_size):
    mask = nib.load(mask_path).get_fdata().astype(np.float32)
    mask = resize_3d(mask, (depth_size, input_size, input_size))
    brain = (mask >= 0.5).astype(np.float32)
    bg = 1.0 - brain
    return torch.from_numpy(np.stack([bg, brain], axis=0).astype(np.float32))


def load_model_state(model, checkpoint_path):
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model' in ckpt:
        ckpt = ckpt['model']
    keys = list(ckpt.keys())
    if any(k.startswith('denoise_fn.') for k in keys):
        state = OrderedDict((k.replace('denoise_fn.', '', 1), v) for k, v in ckpt.items() if k.startswith('denoise_fn.'))
    else:
        state = ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'[LOAD] checkpoint={checkpoint_path}')
    print(f'[LOAD] missing={len(missing)}, unexpected={len(unexpected)}')
    if len(unexpected) > 0:
        print('[LOAD] first unexpected:', unexpected[:5])
    if len(missing) > 0:
        print('[LOAD] first missing:', missing[:5])


def save_nifti(data, path):
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), path)


def _spatial_weights_3x3x3(sigma_s: float, device, dtype):
    w = torch.zeros(3, 3, 3, device=device, dtype=dtype)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                d2 = float(dz * dz + dy * dy + dx * dx)
                w[dz + 1, dy + 1, dx + 1] = math.exp(-0.5 * d2 / (sigma_s * sigma_s + 1e-8))
    return w / w.sum().clamp(min=1e-12)


def bilateral_3x3x3_reflect(x: torch.Tensor, sigma_s: float = 0.8, sigma_r: float = 0.12) -> torch.Tensor:
    """Single-pass 3x3x3 bilateral filter; range term uses L2 distance across channels. x in [-1, 1]."""
    device, dtype = x.device, x.dtype
    w_kern = _spatial_weights_3x3x3(sigma_s, device, dtype)
    xp = F.pad(x, (1, 1, 1, 1, 1, 1), mode='reflect')
    b, c, dep, hei, wid = x.shape
    center = xp[:, :, 1 : dep + 1, 1 : hei + 1, 1 : wid + 1]
    numer = torch.zeros_like(x)
    denom = torch.zeros((b, 1, dep, hei, wid), device=device, dtype=dtype)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                zs, ze = 1 + dz, 1 + dz + dep
                ys, ye = 1 + dy, 1 + dy + hei
                xs, xe = 1 + dx, 1 + dx + wid
                neigh = xp[:, :, zs:ze, ys:ye, xs:xe]
                ws = w_kern[dz + 1, dy + 1, dx + 1]
                wr = torch.exp(-((neigh - center).pow(2).sum(dim=1, keepdim=True)) / (2.0 * sigma_r * sigma_r + 1e-12))
                wt = ws * wr
                numer += wt * neigh
                denom += wt
    return numer / denom.clamp(min=1e-6)


def apply_weak_eps_smooth(
    x: torch.Tensor,
    sigma_s: float,
    sigma_r: float,
    blend: float,
    blend_region_mask: torch.Tensor | None,
) -> torch.Tensor:
    """One edge-preserving pass; blend in [0,1].

    blend_region_mask [B,1,D,H,W]: 1 = apply ``blend`` toward bilateral output there; 0 = keep ``x``.
    Use (condition brain > 0.5) for interior-only, (brain < 0.5) for exterior-only, or None for global blend.
    """
    smoothed = bilateral_3x3x3_reflect(x, sigma_s=sigma_s, sigma_r=sigma_r)
    if blend_region_mask is None:
        return (1.0 - blend) * x + blend * smoothed
    m = (blend * blend_region_mask.clamp(0.0, 1.0)).to(dtype=x.dtype)
    return (1.0 - m) * x + m * smoothed


def masked_mse_np(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    v = (pred - gt) ** 2
    denom = float(np.maximum(mask.sum(), 1.0))
    return float((v * mask).sum() / denom)


def masked_mae_np(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    v = np.abs(pred - gt)
    denom = float(np.maximum(mask.sum(), 1.0))
    return float((v * mask).sum() / denom)


def masked_psnr_np(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, data_range: float = 2.0) -> float:
    mse = masked_mse_np(pred, gt, mask)
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def metrics_vs_gt_numpy(pred_chw: np.ndarray, gt_chw: np.ndarray, mask_dhw: np.ndarray, prefix: str = '') -> dict:
    """pred/gt shape [C,D,H,W], mask [D,H,W] (values >0.5 count as ROI)."""
    m = (mask_dhw > 0.5).astype(np.float32)
    pfx = f'{prefix}_' if prefix else ''
    out = {}
    for i, name in enumerate(('T1', 'T2')):
        out[f'{pfx}mse_{name}'] = masked_mse_np(pred_chw[i], gt_chw[i], m)
        out[f'{pfx}mae_{name}'] = masked_mae_np(pred_chw[i], gt_chw[i], m)
        out[f'{pfx}psnr_{name}'] = masked_psnr_np(pred_chw[i], gt_chw[i], m)
    return out


def append_metrics_line(path: str, line: str) -> None:
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def stats(name, tensor):
    print(f'{name}: shape={tuple(tensor.shape)} min={tensor.min().item():.4f} max={tensor.max().item():.4f} mean={tensor.mean().item():.4f} std={tensor.std().item():.4f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['baseline', 'hybrid'], required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--ixi_folder', default='/data06/xiwenyu/med-ddpm/dataset/ixi/')
    parser.add_argument('--ixi_mask_folder', default=DEFAULT_IXI_MASK_FOLDER)
    parser.add_argument('--atlas_mask', default='/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_mask.nii')
    parser.add_argument('--input_size', type=int, default=128)
    parser.add_argument('--depth_size', type=int, default=128)
    parser.add_argument('--num_channels', type=int, default=32)
    parser.add_argument('--num_res_blocks', type=int, default=1)
    parser.add_argument('--channel_mult', default='1,1,2,3,4')
    parser.add_argument('--timesteps', type=int, required=True)
    parser.add_argument('--num_samples', type=int, default=1)
    parser.add_argument('--sample_index', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--enable_freq_reg', action='store_true')
    parser.add_argument('--fr_low_lambda', type=float, default=0.10)
    parser.add_argument('--fr_high_lambda', type=float, default=0.20)
    parser.add_argument('--enable_detail_enhancer', action='store_true')
    parser.add_argument('--de_base', type=float, default=0.05)
    parser.add_argument('--de_gain', type=float, default=0.25)
    parser.add_argument('--sampler', choices=['ddpm', 'ddim'], default='ddpm')
    parser.add_argument('--ddim_eta', type=float, default=0.0, help='DDIM stochasticity; 0 = deterministic.')
    parser.add_argument(
        '--deterministic_last_k',
        type=int,
        default=0,
        help='DDPM only: for timestep index t < K, disable posterior noise (late denoising). Ignored for DDIM.',
    )
    parser.add_argument('--enable_eps_smooth', action='store_true')
    parser.add_argument('--eps_sigma_s', type=float, default=0.7, help='Spatial extent (voxels) for 3x3x3 bilateral.')
    parser.add_argument('--eps_sigma_r', type=float, default=0.12, help='Range sigma in [-1,1] intensity units.')
    parser.add_argument('--eps_blend', type=float, default=0.12, help='Max blend weight toward bilateral output.')
    parser.add_argument(
        '--eps_outside_brain_only',
        action='store_true',
        help='Apply blend only where condition brain mask == 0 (exterior); interior unchanged.',
    )
    parser.add_argument(
        '--eps_inside_brain_only',
        action='store_true',
        help='Apply blend only where condition brain mask > 0.5 (interior); exterior unchanged.',
    )
    args = parser.parse_args()
    if args.mode == 'baseline':
        if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
            raise FileNotFoundError(
                f"IXI mask folder is required for baseline debug sampling: {args.ixi_mask_folder}\n"
                f"Expected default: {DEFAULT_IXI_MASK_FOLDER}"
            )

    if args.sampler == 'ddim' and args.deterministic_last_k > 0:
        print('[WARN] deterministic_last_k applies to DDPM only; ignored for DDIM.')
    if args.sampler == 'ddim' and (args.enable_freq_reg or args.enable_detail_enhancer):
        raise ValueError('DDIM path does not support --enable_freq_reg / --enable_detail_enhancer.')
    if args.eps_outside_brain_only and args.eps_inside_brain_only:
        raise ValueError('Choose at most one of --eps_outside_brain_only / --eps_inside_brain_only.')

    os.makedirs(args.output_folder, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('[INFO] device', device, 'cuda_available', torch.cuda.is_available())
    print(
        '[INFO] sampler modules: '
        f'freq_reg={args.enable_freq_reg} (low={args.fr_low_lambda}, high={args.fr_high_lambda}) '
        f'detail_enhancer={args.enable_detail_enhancer} (base={args.de_base}, gain={args.de_gain})'
    )
    print(
        '[INFO] inference: '
        f'sampler={args.sampler} ddim_eta={args.ddim_eta} deterministic_last_k={args.deterministic_last_k} '
        f'eps_smooth={args.enable_eps_smooth} (sigma_s={args.eps_sigma_s}, sigma_r={args.eps_sigma_r}, '
        f'blend={args.eps_blend}, outside_only={args.eps_outside_brain_only}, inside_only={args.eps_inside_brain_only})'
    )

    model = create_model(
        input_size=args.input_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        in_channels=4,
        out_channels=2,
        channel_mult=args.channel_mult,
    ).to(device)
    load_model_state(model, args.checkpoint)
    model.eval()
    sampler = DDPMDebugSampler(
        model,
        channels=2,
        input_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        enable_freq_reg=args.enable_freq_reg,
        fr_low_lambda=args.fr_low_lambda,
        fr_high_lambda=args.fr_high_lambda,
        enable_detail_enhancer=args.enable_detail_enhancer,
        de_base=args.de_base,
        de_gain=args.de_gain,
        sampler_type=args.sampler,
        ddim_eta=args.ddim_eta,
        deterministic_last_k=args.deterministic_last_k,
    ).to(device)

    if args.mode == 'baseline':
        sample_path, condition, target = load_ixi_sample(
            args.ixi_folder, args.ixi_mask_folder, args.input_size, args.depth_size, args.sample_index
        )
        print('[INFO] IXI sample', sample_path)
        print('[INFO] IXI mask folder', args.ixi_mask_folder)
        condition = condition.unsqueeze(0).to(device)
        target = target.unsqueeze(0).to(device)
    else:
        condition = load_atlas_condition(args.atlas_mask, args.input_size, args.depth_size).unsqueeze(0).to(device)
        target = None

    stats('condition', condition)
    if target is not None:
        stats('target', target)

    metrics_path = os.path.join(args.output_folder, 'sampling_metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as mf:
        mf.write(
            f'# sampler={args.sampler} ddim_eta={args.ddim_eta} deterministic_last_k={args.deterministic_last_k} '
            f'timesteps={args.timesteps} seed={args.seed}\n'
        )
        mf.write(
            f'# eps_smooth={args.enable_eps_smooth} sigma_s={args.eps_sigma_s} sigma_r={args.eps_sigma_r} '
            f'blend={args.eps_blend} outside_only={args.eps_outside_brain_only} inside_only={args.eps_inside_brain_only}\n'
        )

    for i in range(args.num_samples):
        torch.manual_seed(args.seed + i)
        np.random.seed(args.seed + i)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + i)
        sample = sampler.sample(batch_size=1, condition=condition)
        stats(f'sample_{i+1}', sample)
        arr = sample[0].detach().cpu().numpy()
        save_nifti(arr[0], os.path.join(args.output_folder, f'sample_{i+1}_pred_T1.nii.gz'))
        save_nifti(arr[1], os.path.join(args.output_folder, f'sample_{i+1}_pred_T2.nii.gz'))
        mask = condition[0, 1].detach().cpu().numpy()
        save_nifti(mask, os.path.join(args.output_folder, f'sample_{i+1}_mask.nii.gz'))
        if target is not None:
            tgt = target[0].detach().cpu().numpy()
            save_nifti(tgt[0], os.path.join(args.output_folder, f'sample_{i+1}_gt_T1.nii.gz'))
            save_nifti(tgt[1], os.path.join(args.output_folder, f'sample_{i+1}_gt_T2.nii.gz'))

        brain_mask_np = mask
        extra_mask_np = (1.0 - mask).astype(np.float32)
        if target is not None:
            mraw_brain = metrics_vs_gt_numpy(arr, tgt, brain_mask_np, prefix='brain')
            mraw_extra = metrics_vs_gt_numpy(arr, tgt, extra_mask_np, prefix='extra')
            line_b = f'sample_{i + 1} raw_brain ' + ' '.join(f'{k}={v:.6f}' for k, v in sorted(mraw_brain.items()))
            line_e = f'sample_{i + 1} raw_extra ' + ' '.join(f'{k}={v:.6f}' for k, v in sorted(mraw_extra.items()))
            print('[METRICS]', line_b)
            print('[METRICS]', line_e)
            append_metrics_line(metrics_path, line_b)
            append_metrics_line(metrics_path, line_e)

        if args.enable_eps_smooth:
            x = sample
            region = None
            if args.eps_outside_brain_only:
                region = (condition[:, 1:2] < 0.5).float()
            elif args.eps_inside_brain_only:
                region = (condition[:, 1:2] > 0.5).float()
            x_s = apply_weak_eps_smooth(
                x,
                sigma_s=args.eps_sigma_s,
                sigma_r=args.eps_sigma_r,
                blend=args.eps_blend,
                blend_region_mask=region,
            )
            arr_s = x_s[0].detach().cpu().numpy()
            save_nifti(arr_s[0], os.path.join(args.output_folder, f'sample_{i+1}_pred_T1_smooth.nii.gz'))
            save_nifti(arr_s[1], os.path.join(args.output_folder, f'sample_{i+1}_pred_T2_smooth.nii.gz'))
            if target is not None:
                msm_brain = metrics_vs_gt_numpy(arr_s, tgt, brain_mask_np, prefix='brain')
                msm_extra = metrics_vs_gt_numpy(arr_s, tgt, extra_mask_np, prefix='extra')
                line_sb = f'sample_{i + 1} smooth_brain ' + ' '.join(f'{k}={v:.6f}' for k, v in sorted(msm_brain.items()))
                line_se = f'sample_{i + 1} smooth_extra ' + ' '.join(f'{k}={v:.6f}' for k, v in sorted(msm_extra.items()))
                print('[METRICS]', line_sb)
                print('[METRICS]', line_se)
                append_metrics_line(metrics_path, line_sb)
                append_metrics_line(metrics_path, line_se)
                db1 = msm_brain['brain_psnr_T1'] - mraw_brain['brain_psnr_T1']
                db2 = msm_brain['brain_psnr_T2'] - mraw_brain['brain_psnr_T2']
                de1 = msm_extra['extra_psnr_T1'] - mraw_extra['extra_psnr_T1']
                de2 = msm_extra['extra_psnr_T2'] - mraw_extra['extra_psnr_T2']
                summ = (
                    f'sample_{i + 1} delta_psnr smooth-raw '
                    f'brain_T1={db1:.6f} brain_T2={db2:.6f} extra_T1={de1:.6f} extra_T2={de2:.6f} '
                    f'(brain: where interior smoothing matters; extra: should be ~0 if inside-only smooth)'
                )
                print('[METRICS]', summ)
                append_metrics_line(metrics_path, summ)

        print('[SAVE]', args.output_folder)


if __name__ == '__main__':
    main()
