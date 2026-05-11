#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Sample shell-deface model (``train_shell_deface.py`` stack) and paste original brain voxels back.

``final = pred * (1 - brain) + original_target * brain`` in normalized [-1, 1] space (per channel).
NIfTI output uses the reference volume affine/header (same convention as ``sample_baseline.save_dhw_like_reference``).
"""

import argparse
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from med_ddpm.datasets.dataset_shell_deface import NiftiBratsShellRingDataset, NiftiIxiShellRingDataset
from diffusion_model.trainer_constrained import GaussianDiffusion
from diffusion_model.unet_brats import create_model
from med_ddpm.sampling.sample_baseline import save_dhw_like_reference


def _to01(x: torch.Tensor) -> torch.Tensor:
    if float(x.min().item()) < 0.0:
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def _to11(x: torch.Tensor) -> torch.Tensor:
    return x * 2.0 - 1.0


def _surrogate_shell_from_public_mask(public_head_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    eroded = -torch.nn.functional.max_pool3d(-public_head_mask, kernel_size=k, stride=1, padding=k // 2)
    return (public_head_mask - eroded).clamp(0.0, 1.0)


def _build_ixi_cond(batch: dict, shell_kernel: int, device: torch.device) -> torch.Tensor:
    public_cond2 = batch["input"].to(device)
    p01 = _to01(public_cond2)
    public_shell = _surrogate_shell_from_public_mask(p01[:, 1:2], kernel_size=shell_kernel)
    head_prior = p01[:, 1:2].clamp(0.0, 1.0)
    zt = torch.zeros_like(head_prior)
    return _to11(torch.cat([public_shell, head_prior, zt], dim=1))


def _build_brats_cond(batch: dict, public_head01: torch.Tensor, shell_kernel: int, device: torch.device) -> torch.Tensor:
    cond4 = batch["input"].to(device)
    cond4_01 = _to01(cond4)
    public_head = public_head01.to(device).clamp(0.0, 1.0)
    surrogate_shell = _surrogate_shell_from_public_mask(public_head, kernel_size=shell_kernel)
    brats_brain = (1.0 - cond4_01[:, 0:1]).clamp(0.0, 1.0)
    brats_tumor = (cond4_01[:, 1:2] + cond4_01[:, 2:3] + cond4_01[:, 3:4]).clamp(0.0, 1.0)
    return _to11(torch.cat([surrogate_shell, brats_brain, brats_tumor], dim=1))


def _load_public_headmask(path: str, input_size: int, depth_size: int, device: torch.device) -> torch.Tensor:
    import torch.nn.functional as F

    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))
    m = (m > 0.5).astype(np.float32)
    x = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)
    x = F.interpolate(x, size=(depth_size, input_size, input_size), mode="nearest")
    return x.clamp(0.0, 1.0)


def paste_brain_normalized(pred: torch.Tensor, original: torch.Tensor, brain01: torch.Tensor) -> torch.Tensor:
    """pred, original: [B,C,D,H,W] in [-1,1]; brain01: [B,1,D,H,W] in [0,1]."""
    b = brain01.expand_as(pred).clamp(0.0, 1.0)
    return pred * (1.0 - b) + original * b


def _latest_step_ckpt(results_folder: str) -> tuple:
    model_dir = Path(results_folder) / "model"
    best_m = -1
    for p in model_dir.glob("step-*.pt"):
        m = re.match(r"^step-(\d+)\.pt$", p.name)
        if m:
            best_m = max(best_m, int(m.group(1)))
    if best_m < 0:
        raise FileNotFoundError(f"No step-*.pt in {model_dir}")
    return best_m, str(model_dir / f"step-{best_m}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, choices=("ixi", "brats"), default="ixi")
    p.add_argument("--checkpoint", type=str, default="", help="Path to step-*.pt or empty + --results_folder latest")
    p.add_argument("--results_folder", type=str, default="./results_shell_deface")
    p.add_argument("--weights", type=str, default="ema", choices=("ema", "model"))
    p.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_t2_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_mask_folder", type=str, default="/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16")
    p.add_argument("--brats_seg_folder", type=str, default="./dataset/brats_by_modality/seg/")
    p.add_argument("--brats_t1_folder", type=str, default="./dataset/brats_by_modality/t1/")
    p.add_argument("--brats_t1ce_folder", type=str, default="./dataset/brats_by_modality/t1ce/")
    p.add_argument("--brats_t2_folder", type=str, default="./dataset/brats_by_modality/t2/")
    p.add_argument("--brats_flair_folder", type=str, default="./dataset/brats_by_modality/flair/")
    p.add_argument("--brats_brain_mask_folder", type=str, default="")
    p.add_argument("--public_headmask", type=str, default="/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii")
    p.add_argument("--sample_index", type=int, default=0)
    p.add_argument("--input_size", type=int, default=128)
    p.add_argument("--depth_size", type=int, default=128)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--loss_type", type=str, default="l1", choices=("l1", "l2"))
    p.add_argument("--shell_kernel", type=int, default=9)
    p.add_argument(
        "--ixi_brain_fallback_from_t1",
        action="store_true",
        help="IXI mode: use T1-derived brain mask when no brain mask file exists.",
    )
    p.add_argument("--output_folder", type=str, default="./exports_shell_deface/")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint
    if not ckpt_path:
        _, ckpt_path = _latest_step_ckpt(args.results_folder)
        print(f"[INFO] Using latest checkpoint: {ckpt_path}")

    brain_folder = args.brats_brain_mask_folder.strip() or None
    if brain_folder and not os.path.isdir(brain_folder):
        brain_folder = None

    if args.mode == "ixi":
        ds = NiftiIxiShellRingDataset(
            t1_folder=args.ixi_t1_folder,
            t2_folder=args.ixi_t2_folder,
            input_size=args.input_size,
            depth_size=args.depth_size,
            mask_folder=args.ixi_mask_folder,
            brain_fallback_from_t1=bool(args.ixi_brain_fallback_from_t1),
        )
    else:
        ds = NiftiBratsShellRingDataset(
            brats_seg_folder=args.brats_seg_folder,
            t1_folder=args.brats_t1_folder,
            t1ce_folder=args.brats_t1ce_folder,
            t2_folder=args.brats_t2_folder,
            flair_folder=args.brats_flair_folder,
            input_size=args.input_size,
            depth_size=args.depth_size,
            brain_mask_folder=brain_folder,
        )

    idx = min(args.sample_index, len(ds) - 1)
    batch = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in ds[idx].items()}
    target = batch["target"].to(device)
    brain01 = batch["brain_mask_01"].to(device)

    if args.mode == "ixi":
        cond = _build_ixi_cond(batch, args.shell_kernel, device)
        ref_path = ds.valid_pairs[idx][0]
    else:
        ph = _load_public_headmask(args.public_headmask, args.input_size, args.depth_size, device)
        cond = _build_brats_cond(batch, ph, args.shell_kernel, device)
        ref_path = ds.inner.modality_files[0][idx]

    ref_img = nib.load(ref_path)

    model = create_model(
        input_size=args.input_size,
        num_channels=32,
        num_res_blocks=1,
        in_channels=5,
        out_channels=2,
        channel_mult="1,1,2,3,4",
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        channels=2,
        input_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        loss_type=args.loss_type,
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["ema"] if args.weights == "ema" and "ema" in ckpt else ckpt["model"]
    diffusion.load_state_dict(state, strict=False)
    diffusion.eval()

    with torch.no_grad():
        pred = diffusion.sample(batch_size=1, condition_tensors=cond)
        pasted = paste_brain_normalized(pred, target, brain01)

    os.makedirs(args.output_folder, exist_ok=True)
    pred_np = pred[0].detach().cpu().numpy().astype(np.float32)
    pst_np = pasted[0].detach().cpu().numpy().astype(np.float32)

    save_dhw_like_reference(pred_np[0], os.path.join(args.output_folder, "pred_T1_paste_ready.nii.gz"), ref_img)
    save_dhw_like_reference(pred_np[1], os.path.join(args.output_folder, "pred_T2_paste_ready.nii.gz"), ref_img)
    save_dhw_like_reference(pst_np[0], os.path.join(args.output_folder, "final_T1_brain_restored.nii.gz"), ref_img)
    save_dhw_like_reference(pst_np[1], os.path.join(args.output_folder, "final_T2_brain_restored.nii.gz"), ref_img)

    err = (pst_np - target[0].detach().cpu().numpy()).astype(np.float64)
    brain_np = brain01[0, 0].detach().cpu().numpy() > 0.5
    max_in_brain = np.abs(err[:, brain_np]).max() if brain_np.any() else 0.0
    print(f"[OK] max abs error inside brain mask: {max_in_brain:.6e} (expect 0)")


if __name__ == "__main__":
    main()
