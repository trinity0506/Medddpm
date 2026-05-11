#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
Whole-head hybrid sampling script.

Condition (strict splice):
  c0: public surrogate skull/face shell (from IXI whole-head mask)
  c1: BraTS brain mask (from seg non-background)
  c2: BraTS tumor mask (from seg tumor labels)

Model:
  input  = [x_t(2), cond(3)] -> in_channels=5
  output = [T1, T2] -> out_channels=2
"""

import argparse
import glob
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadAutoMaskDataset
from diffusion_model.trainer_constrained import GaussianDiffusion
from diffusion_model.unet_brats import create_model

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"
DEFAULT_PUBLIC_HEADMASK = "/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii"


def _to01(x: torch.Tensor) -> torch.Tensor:
    if float(x.min().item()) < 0.0:
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)
    return x.clamp(0.0, 1.0)


def _to11(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2.0 - 1.0


def _resize_dhw(volume_dhw: np.ndarray, out_dhw):
    if tuple(volume_dhw.shape) == tuple(out_dhw):
        return volume_dhw.astype(np.float32)
    x = torch.from_numpy(volume_dhw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    y = F.interpolate(x, size=out_dhw, mode="nearest")
    return y.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _load_brats_seg_as_cond(seg_path: str, depth_size: int, input_size: int):
    """
    seg labels usually in {0,1,2,4}.
    Returns two masks in [0,1], shape [1,D,H,W]:
      - brain = non-background
      - tumor = any tumor label (1/2/4/3)
    """
    seg = nib.load(seg_path).get_fdata().astype(np.float32)  # [H,W,D]
    seg = np.transpose(seg, (2, 0, 1))  # [D,H,W]
    seg = _resize_dhw(seg, (depth_size, input_size, input_size))
    seg = np.rint(seg).astype(np.int16)

    brain = (seg > 0).astype(np.float32)
    tumor = ((seg == 1) | (seg == 2) | (seg == 3) | (seg == 4)).astype(np.float32)
    return torch.from_numpy(brain).unsqueeze(0), torch.from_numpy(tumor).unsqueeze(0)




def _load_public_headmask(path: str, depth_size: int, input_size: int, device: torch.device) -> torch.Tensor:
    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))
    m = _resize_dhw(m, (depth_size, input_size, input_size))
    m = (m > 0.5).astype(np.float32)
    return torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)

def _surrogate_shell_from_public_mask(public_head: torch.Tensor, kernel_size: int):
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    eroded = -F.max_pool3d(-public_head, kernel_size=k, stride=1, padding=k // 2)
    shell = (public_head - eroded).clamp(0.0, 1.0)
    return shell


def _load_checkpoint(diffusion: torch.nn.Module, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            diffusion.load_state_dict(ckpt["model"], strict=False)
            return
        if "ema" in ckpt:
            diffusion.load_state_dict(ckpt["ema"], strict=False)
            return
    diffusion.load_state_dict(ckpt, strict=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_folder", type=str, default="./results_hybrid_sample")
    parser.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    parser.add_argument("--ixi_t2_folder", type=str, default="./dataset/ixi/")
    parser.add_argument("--ixi_mask_folder", type=str, default=DEFAULT_IXI_MASK_FOLDER)
    parser.add_argument("--public_shell_source", type=str, default="ixi_v8", choices=["ixi_v8", "atlas"])
    parser.add_argument("--public_headmask", type=str, default=DEFAULT_PUBLIC_HEADMASK)
    parser.add_argument("--brats_seg_folder", type=str, default="./dataset/brats_by_modality/seg/")
    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--depth_size", type=int, default=128)
    parser.add_argument("--num_channels", type=int, default=32)
    parser.add_argument("--num_res_blocks", type=int, default=1)
    parser.add_argument("--channel_mult", type=str, default="1,1,2,3,4")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--shell_kernel", type=int, default=9)
    parser.add_argument("--num_samples", type=int, default=4)
    args = parser.parse_args()
    if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
        raise FileNotFoundError(
            f"IXI mask folder is required and must exist: {args.ixi_mask_folder}\n"
            f"Expected default: {DEFAULT_IXI_MASK_FOLDER}"
        )

    if args.public_shell_source == "atlas" and not os.path.isfile(args.public_headmask):
        raise FileNotFoundError(f"public_headmask not found: {args.public_headmask}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading IXI public dataset...")
    ixi_ds = NiftiWholeHeadAutoMaskDataset(
        t1_folder=args.ixi_t1_folder,
        t2_folder=args.ixi_t2_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        mask_folder=args.ixi_mask_folder,
    )
    print(f"[OK] IXI samples: {len(ixi_ds)}")
    print(f"[OK] IXI mask folder: {args.ixi_mask_folder}")
    print(f"[OK] Public shell source: {args.public_shell_source}")
    if args.public_shell_source == "atlas":
        print(f"[OK] Public average headmask: {args.public_headmask}")

    seg_files = sorted(glob.glob(os.path.join(args.brats_seg_folder, "*.nii")) + glob.glob(os.path.join(args.brats_seg_folder, "*.nii.gz")))
    if len(seg_files) == 0:
        raise RuntimeError(f"No BraTS seg files found in {args.brats_seg_folder}")
    print(f"[OK] BraTS seg files: {len(seg_files)}")

    model = create_model(
        input_size=args.input_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        in_channels=5,   # x_t(2) + cond(3)
        out_channels=2,  # T1/T2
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

    _load_checkpoint(diffusion, args.checkpoint, device)
    diffusion.eval()
    print(f"[OK] Loaded checkpoint: {args.checkpoint}")

    public_head = None
    if args.public_shell_source == "atlas":
        public_head = _load_public_headmask(args.public_headmask, args.depth_size, args.input_size, device=device)
    n = min(args.num_samples, len(seg_files))
    seg_indices = np.linspace(0, len(seg_files) - 1, n, dtype=int)

    for i, seg_idx in enumerate(seg_indices, start=1):
        seg_path = seg_files[seg_idx]
        if args.public_shell_source == "atlas":
            public_head_01 = public_head.expand(1, -1, -1, -1, -1).clamp(0.0, 1.0)
        else:
            pub_idx = np.random.randint(0, len(ixi_ds))
            public_cond = ixi_ds[pub_idx]["input"].unsqueeze(0).to(device)
            public_head_01 = _to01(public_cond[:, 1:2]).clamp(0.0, 1.0)

        brats_brain, brats_tumor = _load_brats_seg_as_cond(seg_path, args.depth_size, args.input_size)
        brats_brain = brats_brain.unsqueeze(0).to(device) if brats_brain.ndim == 4 else brats_brain.to(device)
        brats_tumor = brats_tumor.unsqueeze(0).to(device) if brats_tumor.ndim == 4 else brats_tumor.to(device)

        shell = _surrogate_shell_from_public_mask(public_head_01, args.shell_kernel)
        cond01 = torch.cat([shell, brats_brain, brats_tumor], dim=1).clamp(0.0, 1.0)   # [1,3,D,H,W]
        cond = _to11(cond01)

        with torch.no_grad():
            sample = diffusion.sample(batch_size=1, condition_tensors=cond)  # [1,2,D,H,W]

        sample_np = sample[0].detach().cpu().numpy().astype(np.float32)
        cond_np = cond[0].detach().cpu().numpy().astype(np.float32)

        stem = Path(seg_path).stem.replace(".nii", "")
        nib.save(nib.Nifti1Image(sample_np[0], np.eye(4)), str(out_dir / f"{i:03d}_{stem}_pred_T1.nii.gz"))
        nib.save(nib.Nifti1Image(sample_np[1], np.eye(4)), str(out_dir / f"{i:03d}_{stem}_pred_T2.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[0], np.eye(4)), str(out_dir / f"{i:03d}_{stem}_cond_shell.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[1], np.eye(4)), str(out_dir / f"{i:03d}_{stem}_cond_brain.nii.gz"))
        nib.save(nib.Nifti1Image(cond_np[2], np.eye(4)), str(out_dir / f"{i:03d}_{stem}_cond_tumor.nii.gz"))

        print(
            f"[{i}/{n}] sampled {stem} | cond range [{cond.min().item():.2f}, {cond.max().item():.2f}] "
            f"| pred range [{sample.min().item():.2f}, {sample.max().item():.2f}]"
        )

    print(f"[DONE] Saved samples to {out_dir}")


if __name__ == "__main__":
    main()
