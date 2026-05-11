#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IXI-conditioned sampling for hybrid U-Net (5-channel input).

Checkpoint layout from train_hybrid.py: { "step", "model", "optimizer" }.
There is no separate EMA tensor today. Options:
  --weight_source raw   : load a single checkpoint's "model" weights (training net).
  --weight_source ema   : load "ema" key if present (future train_hybrid saves).
  --weight_source swa   : average float tensors in "model" across the last K step-*.pt
                          in the same folder (Polyak-style smoothing; common EMA substitute).

Sampling matches train_hybrid IXI branch: cond = [shell, head, zero_tumor] in [-1,1].
"""

from __future__ import annotations


import argparse
import glob
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadAutoMaskDataset
from diffusion_model.trainer_constrained import GaussianDiffusion
from diffusion_model.unet_brats import create_model

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"


def _to01(x: torch.Tensor) -> torch.Tensor:
    if float(x.min().item()) < 0.0:
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def _to11(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def _surrogate_shell_from_public_mask(public_head: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    eroded = -torch.nn.functional.max_pool3d(-public_head, kernel_size=k, stride=1, padding=k // 2)
    shell = (public_head - eroded).clamp(0.0, 1.0)
    return shell


def _parse_step(path: str) -> int:
    m = re.search(r"step-(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1


def _list_sorted_checkpoints(model_dir: Path) -> list[tuple[int, Path]]:
    paths = list(model_dir.glob("step-*.pt"))
    out: list[tuple[int, Path]] = []
    for p in paths:
        s = _parse_step(p.name)
        if s >= 0:
            out.append((s, p))
    out.sort(key=lambda x: x[0])
    return out


def _average_state_dicts(dicts: list[dict]) -> dict:
    if not dicts:
        raise ValueError("empty state dict list")
    keys = dicts[0].keys()
    for d in dicts[1:]:
        if d.keys() != keys:
            raise RuntimeError("state_dict keys mismatch across checkpoints")
    out: dict = {}
    for k in keys:
        tensors = [d[k] for d in dicts]
        t0 = tensors[0]
        if isinstance(t0, torch.Tensor) and t0.is_floating_point():
            out[k] = torch.stack(tensors, dim=0).mean(dim=0).clone()
        else:
            out[k] = t0.clone()
    return out


def _load_weights_into_diffusion(diffusion: torch.nn.Module, ckpt_path: Path, device: torch.device, weight_source: str):
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unexpected checkpoint format: {ckpt_path}")
    if weight_source == "ema":
        if "ema" not in ckpt:
            raise KeyError(
                f"{ckpt_path} has no 'ema' key. Use --weight_source swa or train_hybrid with EMA saving enabled."
            )
        diffusion.load_state_dict(ckpt["ema"], strict=False)
        return
    if weight_source != "raw":
        raise ValueError(weight_source)
    if "model" not in ckpt:
        raise KeyError(f"{ckpt_path} has no 'model' key")
    diffusion.load_state_dict(ckpt["model"], strict=False)


def _load_swa(diffusion: torch.nn.Module, paths: list[Path], device: torch.device):
    dicts = []
    for p in paths:
        ckpt = torch.load(str(p), map_location="cpu")
        if "model" not in ckpt:
            raise KeyError(f"{p} missing 'model'")
        dicts.append(ckpt["model"])
    merged = _average_state_dicts(dicts)
    diffusion.load_state_dict(merged, strict=False)
    print(f"[OK] SWA merged {len(paths)} checkpoints: {[p.name for p in paths]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="", help="Single step-*.pt path (used when --weight_source raw or ema)")
    p.add_argument(
        "--model_dir",
        type=str,
        default="/data06/xiwenyu/med-ddpm/results_hybrid_v8_avghead/model",
        help="Directory of step-*.pt (for SWA auto-pick latest K)",
    )
    p.add_argument("--weight_source", type=str, choices=["raw", "ema", "swa"], default="swa")
    p.add_argument("--swa_last_k", type=int, default=8, help="With weight_source=swa, average last K checkpoints by step id")
    p.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_t2_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_mask_folder", type=str, default=DEFAULT_IXI_MASK_FOLDER)
    p.add_argument("--input_size", type=int, default=128)
    p.add_argument("--depth_size", type=int, default=128)
    p.add_argument("--num_channels", type=int, default=32)
    p.add_argument("--num_res_blocks", type=int, default=1)
    p.add_argument("--channel_mult", type=str, default="1,1,2,3,4")
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--shell_kernel", type=int, default=9)
    p.add_argument("--num_samples", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="./results_hybrid_v8_avghead/sample_ixi_swa_latest")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
        raise FileNotFoundError(args.ixi_mask_folder)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ixi_ds = NiftiWholeHeadAutoMaskDataset(
        t1_folder=args.ixi_t1_folder,
        t2_folder=args.ixi_t2_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        mask_folder=args.ixi_mask_folder,
    )

    model = create_model(
        input_size=args.input_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        in_channels=5,
        out_channels=2,
        channel_mult=args.channel_mult,
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        channels=2,
        input_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        loss_type="l1",
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(device)

    model_dir = Path(args.model_dir)
    if args.weight_source == "swa":
        ordered = _list_sorted_checkpoints(model_dir)
        if not ordered:
            raise FileNotFoundError(f"No step-*.pt under {model_dir}")
        take = ordered[-args.swa_last_k :]
        paths = [p for _, p in take]
        print(f"[INFO] SWA using steps: {[s for s, _ in take]} from {model_dir}")
        _load_swa(diffusion, paths, device)
    else:
        ck = Path(args.checkpoint) if args.checkpoint else None
        if ck is None or not ck.is_file():
            raise ValueError("--checkpoint must point to an existing .pt when weight_source is raw or ema")
        _load_weights_into_diffusion(diffusion, ck, device, args.weight_source)
        print(f"[OK] Loaded {args.weight_source} weights from {ck}")

    diffusion.eval()
    n = min(args.num_samples, len(ixi_ds))
    idxs = np.random.choice(len(ixi_ds), size=n, replace=False)

    for j, idx in enumerate(idxs):
        batch = ixi_ds[int(idx)]
        public_cond2 = batch["input"].unsqueeze(0).to(device)
        public_cond2_01 = _to01(public_cond2)
        public_shell = _surrogate_shell_from_public_mask(public_cond2_01[:, 1:2], kernel_size=args.shell_kernel)
        ixi_head_prior = public_cond2_01[:, 1:2].clamp(0.0, 1.0)
        zero_tumor = torch.zeros_like(ixi_head_prior)
        cond = _to11(torch.cat([public_shell, ixi_head_prior, zero_tumor], dim=1))

        with torch.no_grad():
            sample = diffusion.sample(batch_size=1, condition_tensors=cond)

        sample_np = sample[0].detach().cpu().numpy().astype(np.float32)
        cond_np = cond[0].detach().cpu().numpy().astype(np.float32)
        tag = f"{j:02d}_ixiidx{int(idx)}"
        nib.save(nib.Nifti1Image(sample_np[0], np.eye(4)), str(out_dir / f"{tag}_pred_T1.nii.gz"))
        nib.save(nib.Nifti1Image(sample_np[1], np.eye(4)), str(out_dir / f"{tag}_pred_T2.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[0], np.eye(4)), str(out_dir / f"{tag}_cond_shell.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[1], np.eye(4)), str(out_dir / f"{tag}_cond_head.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[2], np.eye(4)), str(out_dir / f"{tag}_cond_tumor.nii.gz"))
        print(
            f"[{j+1}/{n}] {tag} | cond[{cond.min().item():.2f},{cond.max().item():.2f}] "
            f"pred[{sample.min().item():.2f},{sample.max().item():.2f}]"
        )

    print(f"[DONE] Saved under {out_dir.resolve()}")


if __name__ == "__main__":
    main()
