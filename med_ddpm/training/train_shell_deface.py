#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
Third pipeline: ring-weighted shell deface training (IXI + BraTS) + deterministic paste-back at inference.

Safe stop of prior ``train_wholehead`` / ``train_hybrid`` runs:
  - Prefer ``kill -INT <main_python_pid>`` (SIGINT) so the process exits cleanly and checkpoints flush.
  - Do **not** blindly ``pkill -f DataLoader`` / worker-only PIDs; workers exit when the parent trainer stops.

Ring supervision: L_diff uses weights ``ring = head & ~brain`` plus a default small ``ring_diff_floor``
inside the head mask so brain/air voxels still receive weak DDPM gradients (override with ``--ring_diff_floor 0``).
"""

import argparse
import copy
import json
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from med_ddpm.datasets.dataset_shell_deface import NiftiBratsShellRingDataset, NiftiIxiShellRingDataset
from diffusion_model.trainer_constrained import GaussianDiffusion
from diffusion_model.unet_brats import create_model
from med_ddpm.sampling.sample_baseline import save_dhw_like_reference

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"
DEFAULT_PUBLIC_HEADMASK = "/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii"
DEFAULT_BRATS_BRAIN_MASK = "/data06/xiwenyu/med-ddpm/dataset/brats_by_modality/brain_mask"

_DEBUG_LOG_PATH = "/data06/xiwenyu/med-ddpm/.cursor/debug-275b77.log"
_DEBUG_SESSION = "275b77"


def _agent_debug_log(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    # #region agent log
    try:
        Path(_DEBUG_LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "sessionId": _DEBUG_SESSION,
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()
    except OSError:
        pass
    # #endregion


class WeightEMA:
    def __init__(self, beta: float):
        self.beta = float(beta)

    @staticmethod
    def _blend(old: torch.Tensor, new: torch.Tensor, beta: float) -> torch.Tensor:
        return old * beta + new * (1.0 - beta)

    def update_model_average(self, ma_model: torch.nn.Module, current_model: torch.nn.Module) -> None:
        for ma_p, cur_p in zip(ma_model.parameters(), current_model.parameters()):
            ma_p.data.copy_(self._blend(ma_p.data, cur_p.data, self.beta))


def _to01(mask_like: torch.Tensor) -> torch.Tensor:
    if mask_like.numel() == 0:
        return mask_like
    if float(mask_like.min().item()) < 0.0:
        return ((mask_like + 1.0) * 0.5).clamp(0.0, 1.0)
    return mask_like.clamp(0.0, 1.0)


def _to11(mask01: torch.Tensor) -> torch.Tensor:
    return mask01 * 2.0 - 1.0


def _surrogate_shell_from_public_mask(public_head_mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    eroded = -torch.nn.functional.max_pool3d(-public_head_mask, kernel_size=k, stride=1, padding=k // 2)
    return (public_head_mask - eroded).clamp(min=0.0, max=1.0)


def _build_hybrid_condition(public_head01: torch.Tensor, brats_cond4: torch.Tensor, shell_kernel: int) -> torch.Tensor:
    brats_cond4 = _to01(brats_cond4)
    public_head = public_head01.clamp(0.0, 1.0)
    surrogate_shell = _surrogate_shell_from_public_mask(public_head, kernel_size=shell_kernel)
    brats_brain = (1.0 - brats_cond4[:, 0:1]).clamp(0.0, 1.0)
    brats_tumor = (brats_cond4[:, 1:2] + brats_cond4[:, 2:3] + brats_cond4[:, 3:4]).clamp(0.0, 1.0)
    cond01 = torch.cat([surrogate_shell, brats_brain, brats_tumor], dim=1)
    return _to11(cond01)


def _brats_to_two_channel_target(target4: torch.Tensor) -> torch.Tensor:
    return torch.cat([target4[:, 0:1], target4[:, 2:3]], dim=1)


def _expand_ring_weight(ring01: torch.Tensor, channels: int) -> torch.Tensor:
    """ring01: [B,1,D,H,W] in [0,1] -> [B,C,D,H,W] for per-channel weighted noise loss."""
    return ring01.clamp(0.0, 1.0).expand(-1, int(channels), -1, -1, -1).contiguous()


def _fmt_branch_ema(d: dict) -> str:
    """Format IXI/BraTS EMA stats; values may be None right after resume before a branch has run."""
    parts = []
    for k in ("total", "diff", "phys"):
        x = d.get(k)
        parts.append(f"{x:.4f}" if x is not None else "n/a")
    return "/".join(parts)


def _apply_ring_diff_floor(
    loss_w: torch.Tensor, floor: float, head01_bchwd: torch.Tensor | None
) -> torch.Tensor:
    """Optional uniform (or head-masked) floor so w>0 outside the anatomical ring (restores global DDPM gradients)."""
    if floor <= 0.0:
        return loss_w
    extra = torch.full_like(loss_w, float(floor))
    if head01_bchwd is not None:
        extra = extra * head01_bchwd.expand_as(loss_w).clamp(0.0, 1.0)
    return loss_w + extra


def _load_public_headmask(path: str, input_size: int, depth_size: int, device: torch.device) -> torch.Tensor:
    import torch.nn.functional as F

    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))
    m = (m > 0.5).astype(np.float32)
    x = torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)
    x = F.interpolate(x, size=(depth_size, input_size, input_size), mode="nearest")
    return x.clamp(0.0, 1.0)


def _sample_public_head_batch(ixi_ds, batch_size: int, device: torch.device) -> torch.Tensor:
    ids = np.random.randint(0, len(ixi_ds), batch_size)
    conds = [ixi_ds[i]["input"].unsqueeze(0) for i in ids]
    cond = torch.cat(conds, dim=0).to(device, non_blocking=True)
    return _to01(cond[:, 1:2]).clamp(0.0, 1.0)


def _build_argparser():
    p = argparse.ArgumentParser(description="Shell-deface ring-weighted hybrid training")
    p.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_t2_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_mask_folder", type=str, default=DEFAULT_IXI_MASK_FOLDER)
    p.add_argument("--brats_seg_folder", type=str, default="./dataset/brats_by_modality/seg/")
    p.add_argument("--brats_t1_folder", type=str, default="./dataset/brats_by_modality/t1/")
    p.add_argument("--brats_t1ce_folder", type=str, default="./dataset/brats_by_modality/t1ce/")
    p.add_argument("--brats_t2_folder", type=str, default="./dataset/brats_by_modality/t2/")
    p.add_argument("--brats_flair_folder", type=str, default="./dataset/brats_by_modality/flair/")
    p.add_argument(
        "--brats_brain_mask_folder",
        type=str,
        default=DEFAULT_BRATS_BRAIN_MASK,
        help="Optional; if missing or empty, brain mask is derived from seg one-hot.",
    )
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
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--lambda_brats_diff", type=float, default=1.0, help="Scale full BraTS branch loss (diff + mass coupling).")
    p.add_argument("--lambda_phys_weight", type=float, default=1.0)
    p.add_argument("--shell_kernel", type=int, default=9)
    p.add_argument("--results_folder", type=str, default="./results_shell_deface")
    p.add_argument("--public_shell_source", type=str, default="ixi_v8", choices=["ixi_v8", "atlas"])
    p.add_argument("--public_headmask", type=str, default=DEFAULT_PUBLIC_HEADMASK)
    p.add_argument("--ring_erode_iters", type=int, default=0, help="Optional morphological erode on IXI ring (voxels).")
    p.add_argument(
        "--ring_diff_floor",
        type=float,
        default=0.01,
        help="Epsilon added to loss_weight so L_diff has gradients outside the ring (default 0.01). Set 0 for legacy "
        "ring-only weights. When resuming an older checkpoint trained before this default, pass --ring_diff_floor 0 "
        "if you need strictly comparable diff/EMA scale to that run.",
    )
    p.add_argument(
        "--ring_diff_floor_full_volume",
        action="store_true",
        help="If set with --ring_diff_floor>0, add floor on the entire grid (incl. air). Default: floor only inside "
        "subject/public head mask.",
    )
    p.add_argument("--ixi_fail_fast", action="store_true", help="Raise if any IXI subject lacks head+brain masks (default: skip).")
    p.add_argument(
        "--ixi_brain_fallback_from_t1",
        action="store_true",
        help="If no brain mask file (incl. synthstrip), estimate brain from resized T1 via _brain_mask_from_mri.",
    )
    p.add_argument("--enhanced_log_start", type=int, default=6000)
    p.add_argument(
        "--resume",
        type=int,
        default=0,
        help="Global step to resume from (multiple of --save_and_sample_every). See ring_diff_floor help if loss scale must match an old run.",
    )
    p.add_argument("--resume_auto", action="store_true")
    p.add_argument("--reset_optimizer_on_resume", action="store_true")
    p.add_argument("--loss_type", type=str, default="l1", choices=("l1", "l2"))
    p.add_argument("--finetune_realism_preset", action="store_true")
    p.add_argument("--weight_ema_decay", type=float, default=0.995)
    p.add_argument("--weight_ema_update_every", type=int, default=10)
    p.add_argument("--weight_ema_start_step", type=int, default=2000)
    return p


def _latest_resume_step(results_folder: str, save_every: int) -> int:
    model_dir = Path(results_folder) / "model"
    best_m = -1
    for p in model_dir.glob("step-*.pt"):
        m = re.match(r"^step-(\d+)\.pt$", p.name)
        if m:
            best_m = max(best_m, int(m.group(1)))
    if best_m < 0:
        raise FileNotFoundError(f"No step-*.pt in {model_dir}")
    return best_m * save_every


def main():
    args = _build_argparser().parse_args()
    if args.finetune_realism_preset:
        args.train_lr = 5e-6
        args.loss_type = "l2"
        args.weight_ema_decay = 0.9995
        args.weight_ema_update_every = 5
        print("[INFO] finetune_realism_preset: lr=5e-6 l2 ema_decay=0.9995 update_every=5")
    if args.resume_auto:
        args.resume = _latest_resume_step(args.results_folder, args.save_and_sample_every)
        print(f"[INFO] resume_auto -> step {args.resume}")

    if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
        raise FileNotFoundError(f"IXI mask folder required: {args.ixi_mask_folder}")
    if args.public_shell_source == "atlas" and not os.path.isfile(args.public_headmask):
        raise FileNotFoundError(args.public_headmask)

    brain_folder = args.brats_brain_mask_folder.strip() if args.brats_brain_mask_folder else ""
    if brain_folder and not os.path.isdir(brain_folder):
        print(f"[WARN] brain_mask_folder not found ({brain_folder}); using seg-derived brain masks.")
        brain_folder = ""

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device} results_folder={args.results_folder}")
    if args.ring_diff_floor > 0.0:
        _m = "full_volume" if args.ring_diff_floor_full_volume else "head_mask"
        print(f"[INFO] ring_diff_floor={args.ring_diff_floor} apply={_m}")
    else:
        print("[INFO] ring_diff_floor=0 (ring-only L_diff weights; milestones may look noisy off-ring)")
    print(f"[DEBUG] agent NDJSON -> {_DEBUG_LOG_PATH} (session={_DEBUG_SESSION})")

    ixi_ds = NiftiIxiShellRingDataset(
        t1_folder=args.ixi_t1_folder,
        t2_folder=args.ixi_t2_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        mask_folder=args.ixi_mask_folder,
        ring_erode_iters=args.ring_erode_iters,
        fail_fast=bool(args.ixi_fail_fast),
        brain_fallback_from_t1=bool(args.ixi_brain_fallback_from_t1),
    )
    brats_ds = NiftiBratsShellRingDataset(
        brats_seg_folder=args.brats_seg_folder,
        t1_folder=args.brats_t1_folder,
        t1ce_folder=args.brats_t1ce_folder,
        t2_folder=args.brats_t2_folder,
        flair_folder=args.brats_flair_folder,
        input_size=args.input_size,
        depth_size=args.depth_size,
        brain_mask_folder=brain_folder or None,
    )
    print(f"[OK] IXI shell-ring: {len(ixi_ds)} | BraTS: {len(brats_ds)}")

    public_head01 = None
    if args.public_shell_source == "atlas":
        public_head01 = _load_public_headmask(args.public_headmask, args.input_size, args.depth_size, device=device)

    ixi_loader = torch.utils.data.DataLoader(
        ixi_ds, batch_size=args.batchsize, shuffle=True, num_workers=2, pin_memory=True
    )
    brats_loader = torch.utils.data.DataLoader(
        brats_ds, batch_size=args.batchsize, shuffle=True, num_workers=2, pin_memory=True
    )
    ixi_iter, brats_iter = iter(ixi_loader), iter(brats_loader)

    in_channels = 5
    out_channels = 2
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
        if not args.reset_optimizer_on_resume:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        if "ema" in ckpt:
            ema_diffusion.load_state_dict(ckpt["ema"], strict=False)
        else:
            ema_diffusion.load_state_dict(diffusion.state_dict(), strict=False)
        print(f"[OK] Resumed step {start_step}")
        hp = ckpt.get("train_hparams")
        if isinstance(hp, dict):
            cf = float(hp.get("ring_diff_floor", args.ring_diff_floor))
            cv = bool(hp.get("ring_diff_floor_full_volume", args.ring_diff_floor_full_volume))
            if cf != float(args.ring_diff_floor) or cv != bool(args.ring_diff_floor_full_volume):
                sug = f"--ring_diff_floor {cf}"
                if cv:
                    sug += " --ring_diff_floor_full_volume"
                print(
                    f"[WARN] resume: checkpoint was saved with ring_diff_floor={cf} full_volume={cv}; "
                    f"current args {args.ring_diff_floor} full_volume={args.ring_diff_floor_full_volume}. "
                    f"For the same L_diff weighting as when this ckpt was written, add: {sug}"
                )
                print(
                    "[WARN] Otherwise expect shifted diff/EMA curves; you may lower --train_lr or tweak EMA if optimization destabilizes."
                )
        else:
            print(
                "[WARN] resume: checkpoint has no train_hparams (older save). If that run used ring-only weights "
                "(floor=0), pass --ring_diff_floor 0 for strictly comparable loss scale to the first ~70k steps."
            )
    else:
        ema_diffusion.load_state_dict(diffusion.state_dict(), strict=False)

    ema_stats = {
        "IXI_ring": {"total": None, "diff": None, "phys": None},
        "BRATS_ring": {"total": None, "diff": None, "phys": None},
    }
    ema_beta = 0.9

    diffusion.train()
    ema_diffusion.train()

    print("=" * 50)
    print("SHELL-DEFACE RING HYBRID")
    print("IXI: weighted L_diff on ring=head\\brain | BraTS: public head ring + optional physics")
    print("=" * 50)

    for step in range(start_step, args.epochs):
        # First N steps after start/resume always log (resume from e.g. 70k made `step < 24` never true).
        dbg_ok = (step - start_step) < 32 or (step % 2000 == 0)
        use_ixi = step % 2 == 0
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
            public_cond2 = batch["input"].to(device, non_blocking=True)
            public_cond2_01 = _to01(public_cond2)
            public_shell = _surrogate_shell_from_public_mask(public_cond2_01[:, 1:2], kernel_size=args.shell_kernel)
            ixi_head_prior = public_cond2_01[:, 1:2].clamp(0.0, 1.0)
            zero_tumor = torch.zeros_like(ixi_head_prior)
            cond = _to11(torch.cat([public_shell, ixi_head_prior, zero_tumor], dim=1))
            target = batch["target"].to(device, non_blocking=True)
            ring_w = batch["ring_weight"].to(device, non_blocking=True)
            loss_w = _expand_ring_weight(ring_w, channels=target.shape[1])
            head_for_floor = (
                None
                if args.ring_diff_floor <= 0 or args.ring_diff_floor_full_volume
                else ixi_head_prior.expand_as(loss_w)
            )
            loss_w = _apply_ring_diff_floor(loss_w, args.ring_diff_floor, head_for_floor)
            if dbg_ok:
                rs = ring_w.detach()
                _agent_debug_log(
                    "H_ring",
                    "train_shell_deface.py:ixi_loop",
                    "IXI ring loss_weight",
                    {
                        "step": int(step),
                        "start_step": int(start_step),
                        "branch": "IXI_ring",
                        "ring_pos_frac": float((rs > 0.5).float().mean().item()),
                        "loss_w_mean": float(loss_w.detach().mean().item()),
                        "loss_w_sum": float(loss_w.detach().sum().item()),
                        "floor": float(args.ring_diff_floor),
                        "floor_full_volume": bool(args.ring_diff_floor_full_volume),
                    },
                )
            total_loss, loss_diff, loss_mass = diffusion(target, condition_tensors=cond, loss_weight=loss_w)
            branch = "IXI_ring"
        else:
            cond4 = batch["input"].to(device, non_blocking=True)
            target4 = batch["target"].to(device, non_blocking=True)
            if args.public_shell_source == "atlas":
                public_head_batch = public_head01.expand(target4.shape[0], -1, -1, -1, -1)
            else:
                public_head_batch = _sample_public_head_batch(ixi_ds, target4.shape[0], device=device)
            cond = _build_hybrid_condition(public_head_batch, cond4, shell_kernel=args.shell_kernel)
            target = _brats_to_two_channel_target(target4)
            brain01 = batch["brain_mask_01"].to(device, non_blocking=True)
            ring01 = (public_head_batch * (1.0 - brain01)).clamp(0.0, 1.0)
            loss_w = _expand_ring_weight(ring01, channels=target.shape[1])
            head_for_floor = (
                None
                if args.ring_diff_floor <= 0 or args.ring_diff_floor_full_volume
                else public_head_batch.expand_as(loss_w)
            )
            loss_w = _apply_ring_diff_floor(loss_w, args.ring_diff_floor, head_for_floor)
            if dbg_ok:
                rs = ring01.detach()
                tum = cond[:, 2:3].detach()
                _agent_debug_log(
                    "H_ring",
                    "train_shell_deface.py:brats_loop",
                    "BraTS ring loss_weight",
                    {
                        "step": int(step),
                        "start_step": int(start_step),
                        "branch": "BRATS_ring",
                        "ring_pos_frac": float((rs > 0.5).float().mean().item()),
                        "loss_w_mean": float(loss_w.detach().mean().item()),
                        "loss_w_sum": float(loss_w.detach().sum().item()),
                        "floor": float(args.ring_diff_floor),
                        "floor_full_volume": bool(args.ring_diff_floor_full_volume),
                    },
                )
                _agent_debug_log(
                    "H_phys",
                    "train_shell_deface.py:brats_loop",
                    "BraTS tumor channel (physics gate)",
                    {
                        "step": int(step),
                        "start_step": int(start_step),
                        "tumor_pos_frac": float((tum > 0.0).float().mean().item()),
                        "tumor_sum_pos": float((tum > 0.0).float().sum().item()),
                    },
                )
            total_loss, loss_diff, loss_mass = diffusion(target, condition_tensors=cond, loss_weight=loss_w)
            total_loss = args.lambda_brats_diff * total_loss + args.lambda_phys_weight * loss_mass
            branch = "BRATS_ring"

            if args.lambda_brats_diff <= 0.0 and args.lambda_phys_weight <= 0.0:
                if step < 20 or step % 50 == 0:
                    print(f"Step {step}: BRATS skipped (lambdas zero)")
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
            if step < args.enhanced_log_start:
                print(
                    f"Step {step}: {branch} total={cur['total']:.4f} diff={cur['diff']:.4f} phys={cur['phys']:.4f} "
                    f"| cond[{cond.min().item():.2f},{cond.max().item():.2f}] target[{target.min().item():.2f},{target.max().item():.2f}]"
                )
            else:
                ix = ema_stats["IXI_ring"]
                br = ema_stats["BRATS_ring"]
                print(
                    f"[ENHANCED] Step {step}: {branch} | cur total/diff/phys={cur['total']:.4f}/{cur['diff']:.4f}/{cur['phys']:.4f} "
                    f"| ema_ixi {_fmt_branch_ema(ix)} | ema_brats {_fmt_branch_ema(br)}"
                )

        if step != 0 and step % args.save_and_sample_every == 0:
            milestone = step // args.save_and_sample_every
            torch.save(
                {
                    "step": step,
                    "model": diffusion.state_dict(),
                    "optimizer": opt.state_dict(),
                    "ema": ema_diffusion.state_dict(),
                    "train_hparams": {
                        "ring_diff_floor": float(args.ring_diff_floor),
                        "ring_diff_floor_full_volume": bool(args.ring_diff_floor_full_volume),
                        "train_lr": float(args.train_lr),
                        "loss_type": str(args.loss_type),
                        "weight_ema_decay": float(args.weight_ema_decay),
                        "weight_ema_update_every": int(args.weight_ema_update_every),
                        "weight_ema_start_step": int(args.weight_ema_start_step),
                    },
                },
                str(results / "model" / f"step-{milestone}.pt"),
            )
            ema_diffusion.eval()
            with torch.no_grad():
                cond_sample = cond[:1]
                pred = ema_diffusion.sample(batch_size=1, condition_tensors=cond_sample)[0].detach().cpu().numpy().astype(
                    np.float32
                )
            ema_diffusion.train()
            diffusion.train()

            ref_path = ixi_ds.reference_file if use_ixi else brats_ds.reference_file
            ref_img = nib.load(ref_path)

            save_dhw_like_reference(pred[0], str(results / f"sample-step-{step}-pred_T1.nii.gz"), ref_img)
            save_dhw_like_reference(pred[1], str(results / f"sample-step-{step}-pred_T2.nii.gz"), ref_img)

    print("training completed")


if __name__ == "__main__":
    main()
