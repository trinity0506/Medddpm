#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid training entrypoint (IXI + BRaTS).

Design:
- IXI branch: standard diffusion loss for whole-head prior.
- BRaTS branch: diffusion loss on proxy 2-channel target built from 4 modalities.
- Alternating optimization: even step -> IXI, odd step -> BRaTS.
"""

import argparse
import copy
import os
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from med_ddpm.datasets.dataset_brats import NiftiPairImageGenerator as BratsDataset
from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadAutoMaskDataset as IxiDataset
from diffusion_model.trainer_constrained import GaussianDiffusion
from diffusion_model.unet_brats import create_model

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"
DEFAULT_PUBLIC_HEADMASK = "/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii"


class WeightEMA:
    """Shadow weights for smoother sampling (same idea as diffusion_model.trainer.EMA)."""

    def __init__(self, beta: float):
        self.beta = float(beta)

    @staticmethod
    def _blend(old: torch.Tensor, new: torch.Tensor, beta: float) -> torch.Tensor:
        return old * beta + new * (1.0 - beta)

    def update_model_average(self, ma_model: torch.nn.Module, current_model: torch.nn.Module) -> None:
        for ma_p, cur_p in zip(ma_model.parameters(), current_model.parameters()):
            ma_p.data.copy_(self._blend(ma_p.data, cur_p.data, self.beta))


def _to01(mask_like: torch.Tensor) -> torch.Tensor:
    """Convert mask tensor from [-1,1] or [0,1] to [0,1]."""
    if mask_like.numel() == 0:
        return mask_like
    mmin = float(mask_like.min().item())
    mmax = float(mask_like.max().item())
    if mmin < 0.0:
        return ((mask_like + 1.0) * 0.5).clamp(0.0, 1.0)
    return mask_like.clamp(0.0, 1.0)


def _to11(mask01: torch.Tensor) -> torch.Tensor:
    """Convert mask tensor from [0,1] to [-1,1]."""
    return mask01 * 2.0 - 1.0


def _build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_t2_folder", type=str, default="./dataset/ixi/")
    p.add_argument(
        "--ixi_mask_folder",
        type=str,
        default=DEFAULT_IXI_MASK_FOLDER,
        help="Precomputed whole-head mask folder for IXI (v8 recommended)",
    )
    p.add_argument("--brats_seg_folder", type=str, default="./dataset/brats_by_modality/seg/")
    p.add_argument("--brats_t1_folder", type=str, default="./dataset/brats_by_modality/t1/")
    p.add_argument("--brats_t1ce_folder", type=str, default="./dataset/brats_by_modality/t1ce/")
    p.add_argument("--brats_t2_folder", type=str, default="./dataset/brats_by_modality/t2/")
    p.add_argument("--brats_flair_folder", type=str, default="./dataset/brats_by_modality/flair/")
    p.add_argument("--input_size", type=int, default=128)
    p.add_argument("--depth_size", type=int, default=128)
    p.add_argument("--num_channels", type=int, default=32)
    p.add_argument("--num_res_blocks", type=int, default=1)
    p.add_argument("--channel_mult", type=str, default="1,1,2,3,4")
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--batchsize", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100000)
    p.add_argument("--train_lr", type=float, default=1e-5)
    p.add_argument("--save_and_sample_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=10, help="Print training logs every N steps")
    p.add_argument(
        "--lambda_brats_diff",
        type=float,
        default=0.0,
        help="BraTS diffusion supervision weight. Keep 0.0 to avoid brain-only bias from skull-stripped targets.",
    )
    p.add_argument("--lambda_phys_weight", type=float, default=1.0)
    p.add_argument("--shell_kernel", type=int, default=9, help="Kernel size to build surrogate skull/face shell from public brain mask")
    p.add_argument("--results_folder", type=str, default="./results_hybrid")
    p.add_argument("--public_shell_source", type=str, default="ixi_v8", choices=["ixi_v8", "atlas"])
    p.add_argument("--public_headmask", type=str, default=DEFAULT_PUBLIC_HEADMASK,
                   help="Population-average head mask path (only used when --public_shell_source atlas)")
    p.add_argument(
        "--enhanced_log_start",
        type=int,
        default=6000,
        help="Switch to enhanced branch-wise logs from this global step",
    )
    p.add_argument("--resume", type=int, default=0, help="Resume from training step")
    p.add_argument(
        "--resume_auto",
        action="store_true",
        help="Ignore --resume: load latest results_folder/model/step-*.pt and set step from its milestone",
    )
    p.add_argument(
        "--reset_optimizer_on_resume",
        action="store_true",
        help="When resuming, do not load optimizer state (fresh Adam at --train_lr; matches baseline finetune).",
    )
    p.add_argument(
        "--loss_type",
        type=str,
        default="l1",
        choices=("l1", "l2"),
        help="Diffusion noise / reconstruction loss (GaussianDiffusion in trainer_constrained)",
    )
    p.add_argument(
        "--finetune_realism_preset",
        action="store_true",
        help="Apply baseline-style finetune: train_lr=5e-6, loss_type=l2, weight_ema_decay=0.9995, weight_ema_update_every=5",
    )
    p.add_argument("--weight_ema_decay", type=float, default=0.995, help="EMA decay for shadow diffusion weights")
    p.add_argument(
        "--weight_ema_update_every",
        type=int,
        default=10,
        help="Update shadow weights every N global steps",
    )
    p.add_argument(
        "--weight_ema_start_step",
        type=int,
        default=2000,
        help="Before this step, shadow weights are reset from the training net each tick (lucidrains-style).",
    )
    return p


def _latest_resume_step(results_folder: str, save_every: int) -> int:
    model_dir = Path(results_folder) / "model"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Hybrid model dir not found: {model_dir}")
    best_m = -1
    for p in model_dir.glob("step-*.pt"):
        m = re.match(r"^step-(\d+)\.pt$", p.name)
        if m:
            best_m = max(best_m, int(m.group(1)))
    if best_m < 0:
        raise FileNotFoundError(f"No step-*.pt checkpoints in {model_dir}")
    return best_m * save_every


def _surrogate_shell_from_public_mask(public_head_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """
    public_head_mask: [B,1,D,H,W], values in [0,1]
    return surrogate shell: [B,1,D,H,W]
    """
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    eroded = -torch.nn.functional.max_pool3d(-public_head_mask, kernel_size=k, stride=1, padding=k // 2)
    shell = (public_head_mask - eroded).clamp(min=0.0, max=1.0)
    return shell


def _build_hybrid_condition(public_head01: torch.Tensor, brats_cond4: torch.Tensor, shell_kernel: int) -> torch.Tensor:
    """
    Strict hybrid condition:
      c0: public surrogate skull/face shell (from IXI whole-head mask)
      c1: BraTS brain mask (non-background)
      c2: BraTS tumor mask (sum of tumor classes)
    Shapes:
      public_head01 [B,1,D,H,W] in [0,1]
      brats_cond4  [B,4,D,H,W] -> [bg,t1,t2,t3]
      out          [B,3,D,H,W]
    """
    brats_cond4 = _to01(brats_cond4)
    public_head = public_head01.clamp(0.0, 1.0)
    surrogate_shell = _surrogate_shell_from_public_mask(public_head, kernel_size=shell_kernel)
    brats_brain = (1.0 - brats_cond4[:, 0:1]).clamp(0.0, 1.0)
    brats_tumor = (brats_cond4[:, 1:2] + brats_cond4[:, 2:3] + brats_cond4[:, 3:4]).clamp(0.0, 1.0)
    cond01 = torch.cat([surrogate_shell, brats_brain, brats_tumor], dim=1)
    return _to11(cond01)


def _brats_to_two_channel_target(target4: torch.Tensor):
    """
    target4: [B,4,D,H,W] = [T1,T1ce,T2,FLAIR]
    Return:
      target2 [B,2,D,H,W] = [T1,T2]
    """
    target2 = torch.cat([target4[:, 0:1], target4[:, 2:3]], dim=1)
    return target2


def _load_public_headmask(path: str, input_size: int, depth_size: int, device: torch.device) -> torch.Tensor:
    import nibabel as nib
    import torch.nn.functional as F

    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))  # [D,H,W]
    m = (m > 0.5).astype(np.float32)
    x = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,D,H,W]
    x = F.interpolate(x, size=(depth_size, input_size, input_size), mode="nearest")
    return x.clamp(0.0, 1.0)


def _sample_public_head_batch(ixi_ds, batch_size: int, device: torch.device) -> torch.Tensor:
    ids = np.random.randint(0, len(ixi_ds), batch_size)
    conds = [ixi_ds[i]["input"].unsqueeze(0) for i in ids]  # [B,2,D,H,W] in [-1,1]
    cond = torch.cat(conds, dim=0).to(device, non_blocking=True)
    return _to01(cond[:, 1:2]).clamp(0.0, 1.0)


def main():
    args = _build_argparser().parse_args()
    if args.finetune_realism_preset:
        args.train_lr = 5e-6
        args.loss_type = "l2"
        args.weight_ema_decay = 0.9995
        args.weight_ema_update_every = 5
        print(
            "[INFO] --finetune_realism_preset: train_lr=5e-6 loss_type=l2 "
            "weight_ema_decay=0.9995 weight_ema_update_every=5"
        )
    if args.resume_auto:
        args.resume = _latest_resume_step(args.results_folder, args.save_and_sample_every)
        print(f"[INFO] --resume_auto: resume global step = {args.resume}")
    if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
        raise FileNotFoundError(
            f"IXI mask folder is required and must exist: {args.ixi_mask_folder}\n"
            f"Expected default: {DEFAULT_IXI_MASK_FOLDER}"
        )

    if args.public_shell_source == "atlas" and not os.path.isfile(args.public_headmask):
        raise FileNotFoundError(f"public_headmask not found: {args.public_headmask}")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Asymmetric Hybrid Training (DDP=False)")
    print(f"  - Input size: {args.input_size}x{args.input_size}x{args.depth_size}")
    print(f"  - Lambda mass: 0.0 (placeholder in constrained diffusion)")
    print(
        f"  - train_lr={args.train_lr} loss_type={args.loss_type} "
        f"weight_ema_decay={args.weight_ema_decay} weight_ema_update_every={args.weight_ema_update_every} "
        f"weight_ema_start_step={args.weight_ema_start_step}"
    )
    print(f"  - results_folder={args.results_folder}")
    print("")

    print("[INFO] Loading IXI dataset...")
    print(f"[INFO] IXI mask folder: {args.ixi_mask_folder}")
    print(f"[INFO] Public shell source: {args.public_shell_source}")
    if args.public_shell_source == "atlas":
        print(f"[INFO] Public average headmask: {args.public_headmask}")
    ixi_ds = IxiDataset(
        t1_folder=args.ixi_t1_folder,
        t2_folder=args.ixi_t2_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        mask_folder=args.ixi_mask_folder,
    )
    print(f"[OK] IXI: {len(ixi_ds)} samples")

    print("\n[INFO] Loading BraTS dataset...")
    brats_ds = BratsDataset(
        input_folder=args.brats_seg_folder,
        target_folder1=args.brats_t1_folder,
        target_folder2=args.brats_t1ce_folder,
        target_folder3=args.brats_t2_folder,
        target_folder4=args.brats_flair_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        full_channel_mask=True,
    )
    print(f"[OK] BraTS: {len(brats_ds)} samples")
    print(f"[OK] Hybrid: {len(ixi_ds) + len(brats_ds)} samples")

    public_head01 = None
    if args.public_shell_source == "atlas":
        public_head01 = _load_public_headmask(args.public_headmask, args.input_size, args.depth_size, device=device)

    ixi_loader = torch.utils.data.DataLoader(ixi_ds, batch_size=args.batchsize, shuffle=True, num_workers=2, pin_memory=True)
    brats_loader = torch.utils.data.DataLoader(brats_ds, batch_size=args.batchsize, shuffle=True, num_workers=2, pin_memory=True)
    ixi_iter, brats_iter = iter(ixi_loader), iter(brats_loader)

    in_channels = 5  # target2 (2) + strict hybrid cond (3)
    out_channels = 2
    print(f"\n[INFO] Model config: in={in_channels}, out={out_channels}")
    model = create_model(
        input_size=args.input_size,
        num_channels=args.num_channels,
        num_res_blocks=args.num_res_blocks,
        in_channels=in_channels,
        out_channels=out_channels,
        channel_mult=args.channel_mult,
    ).to(device)

    diffusion = GaussianDiffusion(
        model,
        channels=out_channels,
        input_size=args.input_size,
        depth_size=args.depth_size,
        timesteps=args.timesteps,
        loss_type=args.loss_type,
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(device)

    opt = torch.optim.Adam(diffusion.parameters(), lr=args.train_lr)
    results = Path(args.results_folder)
    (results / "model").mkdir(parents=True, exist_ok=True)

    ema_diffusion = copy.deepcopy(diffusion).to(device)
    weight_ema = WeightEMA(args.weight_ema_decay)

    start_step = 0
    if args.resume > 0:
        milestone = args.resume // args.save_and_sample_every
        ckpt = torch.load(str(results / "model" / f"step-{milestone}.pt"), map_location=device)
        diffusion.load_state_dict(ckpt["model"], strict=False)
        if args.reset_optimizer_on_resume:
            print("[INFO] reset_optimizer_on_resume: skipping optimizer state from checkpoint")
        else:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        if "ema" in ckpt:
            ema_diffusion.load_state_dict(ckpt["ema"], strict=False)
            print(f"[OK] Resumed from step {start_step} (loaded weight EMA from checkpoint)")
        else:
            ema_diffusion.load_state_dict(diffusion.state_dict(), strict=False)
            print(f"[OK] Resumed from step {start_step} (initialized weight EMA from training weights)")
    else:
        ema_diffusion.load_state_dict(diffusion.state_dict(), strict=False)

    print(
        f"[INFO] Weight EMA: decay={args.weight_ema_decay} update_every={args.weight_ema_update_every} "
        f"start_step={args.weight_ema_start_step} | milestone sampling uses EMA shadow"
    )

    print("\n" + "=" * 50)
    print("ASYMMETRIC HYBRID TRAINING")
    print("=" * 50)
    print("IXI: public shell + IXI head prior -> L_diff (whole-head supervision)")
    print("BraTS: brain/tumor condition for physics branch only (no BraTS L_diff by default)")
    print("=" * 50 + "\n")

    diffusion.train()
    ema_diffusion.train()
    # Branch-wise exponential moving averages for clearer hybrid diagnostics.
    ema_stats = {
        "IXI_L_diff": {"total": None, "diff": None, "phys": None},
        "BRATS_physics_only": {"total": None, "diff": None, "phys": None},
    }
    ema_beta = 0.9
    for step in range(start_step, args.epochs):
        use_ixi = (step % 2 == 0)
        try:
            batch = next(ixi_iter if use_ixi else brats_iter)
        except StopIteration:
            if use_ixi:
                ixi_iter = iter(ixi_loader)
                batch = next(ixi_iter)
            else:
                brats_iter = iter(brats_loader)
                batch = next(brats_iter)

        if use_ixi:
            public_cond2 = batch["input"].to(device, non_blocking=True)  # [B,2,D,H,W], expected [-1,1]
            public_cond2_01 = _to01(public_cond2)
            # IXI branch has no tumor annotation: set tumor channel to zero.
            public_shell = _surrogate_shell_from_public_mask(public_cond2_01[:, 1:2], kernel_size=args.shell_kernel)
            ixi_head_prior = public_cond2_01[:, 1:2].clamp(0.0, 1.0)
            zero_tumor = torch.zeros_like(ixi_head_prior)
            cond = _to11(torch.cat([public_shell, ixi_head_prior, zero_tumor], dim=1))  # [B,3,D,H,W], [-1,1]
            target = batch["target"].to(device, non_blocking=True)  # [B,2,D,H,W]
            total_loss, loss_diff, loss_mass = diffusion(target, condition_tensors=cond)
            branch = "IXI_L_diff"
        else:
            cond4 = batch["input"].to(device, non_blocking=True)    # [B,4,D,H,W] BRaTS masks
            target4 = batch["target"].to(device, non_blocking=True)  # [B,4,D,H,W]
            if args.public_shell_source == "atlas":
                public_head_batch = public_head01.expand(target4.shape[0], -1, -1, -1, -1)
            else:
                public_head_batch = _sample_public_head_batch(ixi_ds, target4.shape[0], device=device)
            cond = _build_hybrid_condition(public_head_batch, cond4, shell_kernel=args.shell_kernel)  # [B,3,D,H,W]
            target = _brats_to_two_channel_target(target4)  # [B,2,D,H,W]
            total_loss, loss_diff, loss_mass = diffusion(target, condition_tensors=cond)
            total_loss = args.lambda_brats_diff * total_loss + args.lambda_phys_weight * loss_mass
            branch = "BRATS_physics_only"

            # IMPORTANT: BraTS targets are skull-stripped; using L_diff here can collapse training
            # toward brain-only generation. Keep lambda_brats_diff=0 unless explicit ablation.
            if args.lambda_brats_diff <= 0.0 and args.lambda_phys_weight <= 0.0:
                if step < 20 or step % 50 == 0:
                    print(
                        f"Step {step}: BRATS branch skipped "
                        f"(lambda_brats_diff={args.lambda_brats_diff}, lambda_phys_weight={args.lambda_phys_weight})"
                    )
                continue

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(diffusion.parameters(), 1.0)
        opt.step()

        if step % max(1, args.weight_ema_update_every) == 0:
            if step < args.weight_ema_start_step:
                ema_diffusion.load_state_dict(diffusion.state_dict(), strict=False)
            else:
                weight_ema.update_model_average(ema_diffusion, diffusion)

        # Update branch-wise EMA stats after optimizer step.
        cur = {
            "total": float(total_loss.detach().item()),
            "diff": float(loss_diff.detach().item()),
            "phys": float(loss_mass.detach().item()),
        }
        bstats = ema_stats[branch]
        for k, v in cur.items():
            if bstats[k] is None:
                bstats[k] = v
            else:
                bstats[k] = ema_beta * bstats[k] + (1.0 - ema_beta) * v

        if step < 20 or step % max(1, args.log_every) == 0:
            phys_extra = ""
            if branch == "BRATS_physics_only":
                phys_info = getattr(diffusion, "_last_physics_info", {}) or {}
                if phys_info:
                    j_mean = phys_info.get("J_mean", float("nan"))
                    j_min = phys_info.get("J_min", float("nan"))
                    fold_ratio = phys_info.get("fold_ratio", float("nan"))
                    phys_extra = f" | Jmean={j_mean:.4f} Jmin={j_min:.4f} fold={fold_ratio:.6f}"
            if step < args.enhanced_log_start:
                print(
                    f"Step {step}: {branch} total={total_loss.item():.4f} "
                    f"diff={loss_diff.item():.4f} phys={loss_mass.item():.4f} "
                    f"| cond[{cond.min().item():.2f},{cond.max().item():.2f}] "
                    f"target[{target.min().item():.2f},{target.max().item():.2f}]"
                    f"{phys_extra}"
                )
            else:
                ixi = ema_stats["IXI_L_diff"]
                br = ema_stats["BRATS_physics_only"]
                print(
                    f"[ENHANCED] Step {step}: current[{branch}] "
                    f"total={cur['total']:.4f} diff={cur['diff']:.4f} phys={cur['phys']:.4f} "
                    f"| ema_ixi(total/diff/phys)="
                    f"{ixi['total'] if ixi['total'] is not None else float('nan'):.4f}/"
                    f"{ixi['diff'] if ixi['diff'] is not None else float('nan'):.4f}/"
                    f"{ixi['phys'] if ixi['phys'] is not None else float('nan'):.4f} "
                    f"| ema_brats(total/diff/phys)="
                    f"{br['total'] if br['total'] is not None else float('nan'):.4f}/"
                    f"{br['diff'] if br['diff'] is not None else float('nan'):.4f}/"
                    f"{br['phys'] if br['phys'] is not None else float('nan'):.4f} "
                    f"| cond[{cond.min().item():.2f},{cond.max().item():.2f}] "
                    f"target[{target.min().item():.2f},{target.max().item():.2f}]"
                    f"{phys_extra}"
                )

        if step != 0 and step % args.save_and_sample_every == 0:
            milestone = step // args.save_and_sample_every
            torch.save(
                {
                    "step": step,
                    "milestone": milestone,
                    "save_and_sample_every": args.save_and_sample_every,
                    "model": diffusion.state_dict(),
                    "optimizer": opt.state_dict(),
                    "ema": ema_diffusion.state_dict(),
                },
                str(results / "model" / f"step-{milestone}.pt"),
            )
            # Milestone sampling uses shadow EMA weights (stable QA, matches whole-head trainer).
            ema_diffusion.eval()
            with torch.no_grad():
                cond_sample = cond[:1]
                pred = (
                    ema_diffusion.sample(batch_size=1, condition_tensors=cond_sample)[0]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            ema_diffusion.train()
            diffusion.train()

            nib.save(
                nib.Nifti1Image(pred[0], np.eye(4)),
                str(results / f"sample-step-{step}-pred_T1.nii.gz"),
            )
            nib.save(
                nib.Nifti1Image(pred[1], np.eye(4)),
                str(results / f"sample-step-{step}-pred_T2.nii.gz"),
            )

    print("training completed")


if __name__ == "__main__":
    main()
