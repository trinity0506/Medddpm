# -*- coding: utf-8 -*-
"""Baseline sampling aligned with train_wholehead.py + Trainer milestone path.

Uses the same ``NiftiWholeHeadDualModality``, ``GaussianDiffusion``, and ``diffusion.sample``
as training (not ``debug_sample_norm.py``). Checkpoints from ``Trainer.save`` contain
``model`` and ``ema``; training milestones sample with **EMA** weights — default here is ``--weights ema``.

Condition modes:
  * ``trainer_random`` — same as ``Trainer.train`` milestone: ``dataset.sample_conditions(1)``
    (random subject mask); GT saved from the **same** random index for convenience.
  * ``fixed_index`` — deterministic ``dataset[idx]`` (default idx 0 or ``--sample_index`` / linspace for many).
"""

import argparse
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from diffusion_model.trainer import GaussianDiffusion
from diffusion_model.unet_brats import create_model
from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadDualModality, _resize_3d

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"
# ICBM 152 non-linear symmetric T1 average — standard whole-head mask (same as train_hybrid / scripts).
DEFAULT_MNI152_HEADMASK = "/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii"


def load_fixed_headmask_nii(path: str, depth_size: int, input_size: int, device: torch.device) -> torch.Tensor:
    """[1,2,D,H,W] bg/head in [-1,1], matching dataset mask convention."""
    vol = nib.load(path).get_fdata().astype(np.float32)
    vol = np.transpose(vol, (2, 0, 1))
    vol = _resize_3d(vol, (depth_size, input_size, input_size))
    head = (vol > 0.5).astype(np.float32)
    bg = 1.0 - head
    stacked = np.stack([bg, head], axis=0).astype(np.float32)
    t = torch.from_numpy(stacked).float().unsqueeze(0)
    return (t * 2.0 - 1.0).to(device)


def save_dhw_like_reference(volume_dhw: np.ndarray, out_path: str, ref_img: nib.Nifti1Image) -> None:
    """Save [D,H,W] tensor to NIfTI aligned with a reference image's affine/header."""
    vol_hwd = np.transpose(volume_dhw, (1, 2, 0)).astype(np.float32)
    header = ref_img.header.copy()
    nib.save(nib.Nifti1Image(vol_hwd, ref_img.affine, header), out_path)


def _parse_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _latest_checkpoint(results_folder: str) -> str:
    folder = Path(results_folder)
    best_m = -1
    best_path = None
    for p in folder.glob("model-*.pt"):
        m = re.match(r"^model-(\d+)\.pt$", p.name)
        if m:
            mi = int(m.group(1))
            if mi > best_m:
                best_m = mi
                best_path = str(p)
    if best_path is None:
        raise FileNotFoundError(f"No model-*.pt under {results_folder}")
    return best_path


def main():
    parser = argparse.ArgumentParser(description="Baseline whole-head sampling (training stack).")
    parser.add_argument("--ixi_folder", type=str, default="./dataset/ixi/")
    parser.add_argument("--ixi_mask_folder", type=str, default=DEFAULT_IXI_MASK_FOLDER)
    parser.add_argument("--output_folder", type=str, default="./exports_baseline/")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to model-*.pt, or 'latest' to pick newest under --results_folder.",
    )
    parser.add_argument(
        "--results_folder",
        type=str,
        default="./results_wholehead",
        help="Used when --checkpoint latest",
    )
    parser.add_argument("--input_size", type=int, default=128)
    parser.add_argument("--depth_size", type=int, default=128)
    parser.add_argument("--num_channels", type=int, default=32)
    parser.add_argument("--num_res_blocks", type=int, default=1)
    parser.add_argument("--channel_mult", type=str, default="1,1,2,3,4")
    parser.add_argument("--timesteps", type=int, default=250)
    parser.add_argument("--num_samples", type=int, default=2)
    parser.add_argument(
        "--loss_type",
        type=str,
        default="l1",
        choices=("l1", "l2"),
        help="Must match the checkpoint's training setting.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="ema",
        choices=("ema", "model"),
        help="Trainer milestones use EMA; use 'model' for raw weights.",
    )
    parser.add_argument(
        "--condition_mode",
        type=str,
        default="trainer_random",
        choices=("trainer_random", "fixed_index"),
        help="trainer_random: same as Trainer milestone (random mask). fixed_index: linspace indices + GT.",
    )
    parser.add_argument(
        "--sample_index",
        type=int,
        default=0,
        help="With fixed_index and num_samples=1, use this dataset index.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (trainer_random only).")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda | cuda:0 ...")
    parser.add_argument(
        "--atlas_headmask",
        type=str,
        default="",
        help="If set, use this fixed head mask NIfTI (resampled) as UNet condition; MRI target still from IXI index.",
    )
    parser.add_argument(
        "--use_mni152_headmask",
        action="store_true",
        help=f"Shortcut: same as --atlas_headmask {DEFAULT_MNI152_HEADMASK}",
    )
    args = parser.parse_args()

    if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
        raise FileNotFoundError(
            f"IXI mask folder is required and must exist: {args.ixi_mask_folder}\n"
            f"Expected default: {DEFAULT_IXI_MASK_FOLDER}"
        )

    atlas_mask_path = (args.atlas_headmask or "").strip()
    if args.use_mni152_headmask and not atlas_mask_path:
        atlas_mask_path = DEFAULT_MNI152_HEADMASK
    if atlas_mask_path and not os.path.isfile(atlas_mask_path):
        raise FileNotFoundError(f"atlas head mask not found: {atlas_mask_path}")

    ckpt_arg = (args.checkpoint or "").strip()
    if not ckpt_arg or ckpt_arg.lower() == "latest":
        checkpoint_path = _latest_checkpoint(args.results_folder)
    else:
        checkpoint_path = ckpt_arg
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    device = _parse_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    input_size = args.input_size
    depth_size = args.depth_size
    in_channels = 4
    out_channels = 2

    print("[INFO] Baseline sampling (training stack, not debug_sample_norm)")
    print(f"  checkpoint={checkpoint_path}")
    print(f"  device={device} weights={args.weights} loss_type={args.loss_type}")
    print(f"  condition_mode={args.condition_mode}")
    print(f"  IXI mask folder: {args.ixi_mask_folder}")
    if atlas_mask_path:
        print(f"  condition mask: fixed atlas head -> {atlas_mask_path}")
    else:
        print("  condition mask: per-IXI from mask_folder (training default)")

    dataset = NiftiWholeHeadDualModality(
        t1_folder=args.ixi_folder,
        t2_folder=args.ixi_folder,
        input_size=input_size,
        depth_size=depth_size,
        transform=None,
        target_transform=None,
        num_classes=2,
        mask_folder=args.ixi_mask_folder,
    )
    print(f"[OK] Dataset: {len(dataset)} volumes")

    model = create_model(
        input_size=input_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        in_channels=in_channels,
        out_channels=out_channels,
        channel_mult=args.channel_mult,
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        channels=out_channels,
        input_size=input_size,
        depth_size=depth_size,
        timesteps=args.timesteps,
        loss_type=args.loss_type,
        lambda_mass=0.0,
        with_condition=True,
        conditional=True,
    ).to(device)

    data = torch.load(checkpoint_path, map_location=device)
    key = args.weights
    if isinstance(data, dict) and key in data:
        diffusion.load_state_dict(data[key], strict=False)
    elif isinstance(data, dict) and "model" in data:
        diffusion.load_state_dict(data["model"], strict=False)
    else:
        diffusion.load_state_dict(data, strict=False)
    print(f"[OK] Loaded state_dict[{key}] from checkpoint")

    diffusion.eval()
    os.makedirs(args.output_folder, exist_ok=True)

    fixed_cond = None
    if atlas_mask_path:
        fixed_cond = load_fixed_headmask_nii(atlas_mask_path, args.depth_size, args.input_size, device)

    print(f"\n[INFO] Generating {args.num_samples} sample(s) -> {args.output_folder}")

    if args.condition_mode == "fixed_index":
        if args.num_samples == 1:
            indices = [int(args.sample_index) % len(dataset)]
        else:
            indices = np.linspace(0, len(dataset) - 1, args.num_samples, dtype=int)

    for i in range(args.num_samples):
        if args.condition_mode == "fixed_index":
            idx = int(indices[i])
            data = dataset[idx]
            target_mri = data["target"].unsqueeze(0).to(device)
            subject_cond = data["input"].unsqueeze(0).to(device)
            condition = fixed_cond if fixed_cond is not None else subject_cond
            print(f"\n--- sample {i + 1}/{args.num_samples} (fixed_index IXI idx {idx}) ---")
        else:
            # Same distribution as ``dataset.sample_conditions(1)`` (Trainer milestone); one random IXI index.
            idx = int(np.random.randint(0, len(dataset)))
            data = dataset[idx]
            target_mri = data["target"].unsqueeze(0).to(device)
            subject_cond = data["input"].unsqueeze(0).to(device)
            condition = fixed_cond if fixed_cond is not None else subject_cond
            print(f"\n--- sample {i + 1}/{args.num_samples} (trainer_random IXI idx {idx}) ---")

        t1_p, t2_p = dataset.pairs[idx]
        print(f"  T1={os.path.basename(t1_p)} T2={os.path.basename(t2_p)}")
        print(f"  condition {tuple(condition.shape)} (network input)")

        with torch.no_grad():
            samples = diffusion.sample(batch_size=1, condition_tensors=condition)

        ref_img = nib.load(t1_p)
        sample_np = samples[0].cpu().numpy()
        save_dhw_like_reference(sample_np[0], f"{args.output_folder}/sample_{i + 1}_pred_T1.nii.gz", ref_img)
        save_dhw_like_reference(sample_np[1], f"{args.output_folder}/sample_{i + 1}_pred_T2.nii.gz", ref_img)

        target_np = target_mri[0].cpu().numpy()
        save_dhw_like_reference(target_np[0], f"{args.output_folder}/sample_{i + 1}_gt_T1.nii.gz", ref_img)
        save_dhw_like_reference(target_np[1], f"{args.output_folder}/sample_{i + 1}_gt_T2.nii.gz", ref_img)

        # ``mask.nii.gz`` = exact head channel fed to the UNet (matches pred conditioning).
        mask_net = condition[0, 1].detach().cpu().numpy()
        save_dhw_like_reference(mask_net, f"{args.output_folder}/sample_{i + 1}_mask.nii.gz", ref_img)
        # Same-subject mask from dataset (aligns with GT); differs from ``mask.nii`` only when using a fixed atlas override.
        mask_sub = subject_cond[0, 1].detach().cpu().numpy()
        if fixed_cond is not None:
            save_dhw_like_reference(mask_sub, f"{args.output_folder}/sample_{i + 1}_mask_ixi_subject.nii.gz", ref_img)

        with open(os.path.join(args.output_folder, f"sample_{i + 1}_meta.txt"), "w", encoding="utf-8") as f:
            f.write(f"checkpoint={checkpoint_path}\nweights={args.weights}\ncondition_mode={args.condition_mode}\nixi_index={idx}\n")
            f.write(f"t1_path={t1_p}\nt2_path={t2_p}\n")
            f.write(
                "mask.nii.gz = UNet condition (head channel). "
                "When using --use_mni152_headmask / --atlas_headmask, pred used atlas geometry; "
                "mask_ixi_subject.nii.gz matches GT subject; compare pred to GT with that in mind.\n"
            )
            if atlas_mask_path:
                f.write(f"atlas_headmask={atlas_mask_path}\n")
            else:
                f.write("atlas_headmask=\n")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
