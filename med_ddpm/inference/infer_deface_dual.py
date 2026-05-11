#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
任意 T1 NIfTI 双路去隐私推理：wholehead（baseline）与 hybrid 各采样一次，不融合。

两条 pipeline 完全分离（不同 GaussianDiffusion / UNet in_channels / 默认 timesteps），
仅共享：读入、128³ 预处理、贴回原脑、插值回原始体素网格与 affine。

若 ``--ckpt_wholehead`` / ``--ckpt_hybrid`` 为空，优先使用 ``checkpoints/pipeline/*.pt``；
否则 wholehead 从 ``--results_wholehead`` 选最新 ``model-*.pt``，hybrid 从 ``--results_hybrid/model`` 按 ``--hybrid_ckpt_pick`` 选 ``step-*.pt``。

仓库内统一权重（复制自训练产物，勿手改文件名）：
  ``checkpoints/pipeline/wholehead_deface_pipeline.pt`` ← ``results_wholehead/model-249.pt``
  ``checkpoints/pipeline/hybrid_deface_pipeline.pt`` ← ``results_hybrid_v8_avghead/model/step-149.pt``

Hybrid 条件默认 ``--hybrid_cond_mode ixi``，与 ``train_hybrid.py`` **IXI 分支**一致：
``[shell, public 全头 prior, 0 tumor]``；勿用患者脑掩膜作第二通道（那是 BraTS 物理分支条件，会导致颅壳区域噪声）。

模型 I/O 为 ``[-1,1]`` 归一化强度：``--outside_air_value`` 默认 ``-1``（归一化「最暗」），勿用 ``0``（对应归一化中灰，查看器里会像不透明灰块）。
可选 ``--save_approximate_t1_intensity``：按 128³ T1 与训练相同的分位数反线性变换到近似原始强度再写 NIfTI。

FreeSurfer（如 ``/data06/software/freesurfer``）可辅助 **几何/颅骨掩膜**（如 ``recon-all``、``SynthStrip``、``mri_mask``），
不能替代 NIfTI 的 alpha；头外「透明」仍依赖体素值 + 查看器传递函数；可用 ``mri_mask -mask`` 将 FOV 外强制为常数背景。
``--head_mask`` 默认按 T1 参考 NIfTI 的 **affine+形状** 做 nearest 重采样（``--no_head_mask_align_affine`` 可退回仅按体素尺寸 resize）。
推荐 ``--head_air_combine base_dilate``（仅对可信 base 做少量膨胀）；``envelope_gen`` 仅在
``--head_air_gen_near_surface_vox`` 定义的**表面窄环**内接纳生成体上的 auto 头，避免旧版
region-growing 把立方 FOV 内噪声整块并入掩膜。

头外仍见**薄灰晕/幽灵壳**时，多半是掩膜比真实头皮略大或三线性上采样在边界泄漏；在填空气前对合并头掩膜做
``--head_air_shrink_vox`` 次 3D 腐蚀（默认 4），把最外一圈强制划为头外；若头皮被裁多可改为 3、2、1 或 0。

默认每次运行会先**删除并重建** ``--out_dir``（可用 ``--no_clean_out_dir`` 保留已有文件）。

T1-only：第二通道用归一化后的 T1 复制作为伪 T2，供 2 通道 UNet 使用。
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to
import torch.nn.functional as F

from med_ddpm.datasets.dataset_ixi import (
    NiftiWholeHeadAutoMaskDataset,
    _brain_mask_from_mri,
    _normalize_to_minus1_1,
    _resize_3d,
    wholehead_mask_channels_from_mri,
)
from diffusion_model.trainer import GaussianDiffusion as BaselineGaussianDiffusion
from diffusion_model.trainer_constrained import GaussianDiffusion as HybridGaussianDiffusion
from diffusion_model.unet_brats import create_model
from med_ddpm.sampling.sample_baseline import DEFAULT_IXI_MASK_FOLDER, load_fixed_headmask_nii, save_dhw_like_reference
from med_ddpm.sampling.sample_hybrid import DEFAULT_PUBLIC_HEADMASK
from med_ddpm.sampling.sample_shell_deface import _surrogate_shell_from_public_mask, _to01, _to11, paste_brain_normalized

# 与仓库根目录 ``checkpoints/pipeline/*.pt`` 约定一致（本文件在 med_ddpm/inference/ 下）
_REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_CKPT_DIR = _REPO_ROOT / "checkpoints" / "pipeline"
DEFAULT_CKPT_WHOLEHEAD_PIPELINE = PIPELINE_CKPT_DIR / "wholehead_deface_pipeline.pt"
DEFAULT_CKPT_HYBRID_PIPELINE = PIPELINE_CKPT_DIR / "hybrid_deface_pipeline.pt"

# ---------------------------------------------------------------------------
# 共享：几何与 I/O
# ---------------------------------------------------------------------------


def _parse_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def load_nifti_dhw(path: str) -> Tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(path)
    vol = img.get_fdata().astype(np.float32)
    vol = np.transpose(vol, (2, 0, 1))
    return vol, img


def load_binary_mask_dhw_on_t1_reference(mask_path: str, ref_img: nib.Nifti1Image) -> np.ndarray:
    """将头掩膜重采样到与 ref_img（患者 T1）一致的几何网格，[D,H,W] float32 {0,1}。"""
    m_src = nib.load(mask_path)
    m_on_ref = resample_from_to(m_src, ref_img, order=0)
    vol = m_on_ref.get_fdata().astype(np.float32)
    return np.transpose(vol, (2, 0, 1))


def resize_mask_nearest(mask_dhw: np.ndarray, out_dhw: Tuple[int, int, int]) -> np.ndarray:
    if tuple(mask_dhw.shape) == tuple(out_dhw):
        return mask_dhw.astype(np.float32)
    x = torch.from_numpy(mask_dhw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    y = F.interpolate(x, size=out_dhw, mode="nearest")
    return y.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def upsample_trilinear_dhw(vol_dhw: np.ndarray, out_dhw: Tuple[int, int, int]) -> np.ndarray:
    if tuple(vol_dhw.shape) == tuple(out_dhw):
        return vol_dhw.astype(np.float32)
    t = torch.from_numpy(vol_dhw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=out_dhw, mode="trilinear", align_corners=False)
    return t.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _latest_wholehead_ckpt(results_folder: str) -> str:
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


def _iter_hybrid_step_ckpt_paths(results_folder: str) -> list[Path]:
    """训练保存为 model/step-{milestone}.pt，milestone = 训练步 // save_and_sample_every（见 train_hybrid.py）。"""
    model_dir = Path(results_folder) / "model"
    if not model_dir.is_dir():
        raise FileNotFoundError(f"hybrid model dir not found: {model_dir}")
    paths: list[Path] = []
    for p in model_dir.glob("step-*.pt"):
        if re.match(r"^step-(\d+)\.pt$", p.name):
            paths.append(p)
    return paths


def resolve_hybrid_checkpoint(results_folder: str, pick: str) -> str:
    """
    pick:
      max_milestone — 文件名中 milestone 最大（与 train 时间顺序一致，当 save_every 固定时即为最新存档点）
      newest_mtime — 磁盘上最近修改的 step-*.pt（多实验混目录时可避免误选旧大编号文件）
    """
    paths = _iter_hybrid_step_ckpt_paths(results_folder)
    if not paths:
        raise FileNotFoundError(f"No step-*.pt in {Path(results_folder) / 'model'}")
    if pick == "newest_mtime":
        best = max(paths, key=lambda p: p.stat().st_mtime)
    elif pick == "max_milestone":
        best = max(paths, key=lambda p: int(re.match(r"^step-(\d+)\.pt$", p.name).group(1)))  # type: ignore[union-attr]
    else:
        raise ValueError(pick)
    return str(best)


def log_hybrid_ckpt_pool(results_folder: str, chosen: str, pick: str) -> None:
    paths = _iter_hybrid_step_ckpt_paths(results_folder)
    by_m = sorted(paths, key=lambda p: int(re.match(r"^step-(\d+)\.pt$", p.name).group(1)), reverse=True)  # type: ignore[union-attr]
    by_t = sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
    top_m = ", ".join(f"{p.name}" for p in by_m[:5])
    top_t = ", ".join(f"{p.name}(mtime)" for p in by_t[:5])
    print(
        f"[INFO] hybrid ckpt pool in {Path(results_folder) / 'model'}: "
        f"pick={pick} -> {Path(chosen).name} | top_milestone=[{top_m}] | top_mtime=[{top_t}]"
    )
    print(
        "[INFO] 注意: 文件名内数字为 milestone=训练步//save_and_sample_every；"
        "若与当前训练 save_every 不一致请显式传入 --ckpt_hybrid 指向目标 step-*.pt。"
    )


def load_baseline_checkpoint(diffusion: torch.nn.Module, path: str, device: torch.device, weights: str) -> None:
    data = torch.load(path, map_location=device)
    key = weights
    if isinstance(data, dict) and key in data:
        diffusion.load_state_dict(data[key], strict=False)
    elif isinstance(data, dict) and "model" in data:
        diffusion.load_state_dict(data["model"], strict=False)
    else:
        diffusion.load_state_dict(data, strict=False)


def load_hybrid_checkpoint(diffusion: torch.nn.Module, path: str, device: torch.device, weights: str) -> None:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict):
        st = ckpt.get("step")
        mi = ckpt.get("milestone")
        se = ckpt.get("save_and_sample_every")
        if st is not None or mi is not None or se is not None:
            print(f"[INFO] hybrid checkpoint file meta: step={st} milestone={mi} save_and_sample_every={se}")
        if weights == "ema":
            if "ema" in ckpt:
                diffusion.load_state_dict(ckpt["ema"], strict=False)
                return
            if "model" in ckpt:
                diffusion.load_state_dict(ckpt["model"], strict=False)
                return
        else:
            if "model" in ckpt:
                diffusion.load_state_dict(ckpt["model"], strict=False)
                return
            if "ema" in ckpt:
                diffusion.load_state_dict(ckpt["ema"], strict=False)
                return
    diffusion.load_state_dict(ckpt, strict=False)


def build_target_t1_dup(t1_128_dhw: np.ndarray, device: torch.device) -> torch.Tensor:
    """[1,2,D,H,W] in [-1,1], second channel = T1 copy."""
    t1n = _normalize_to_minus1_1(t1_128_dhw)
    stacked = np.stack([t1n, t1n], axis=0).astype(np.float32)
    return torch.from_numpy(stacked).float().unsqueeze(0).to(device)


def prepare_brain_mask_128(
    t1_128_dhw: np.ndarray,
    brain_mask_path: Optional[str],
    depth_size: int,
    input_size: int,
) -> np.ndarray:
    """Returns brain binary [D,H,W] in {0,1} on the 128 grid."""
    if brain_mask_path and os.path.isfile(brain_mask_path):
        bm, _ = load_nifti_dhw(brain_mask_path)
        bm = resize_mask_nearest(bm, (depth_size, input_size, input_size))
        return (bm > 0.5).astype(np.float32)
    ch = _brain_mask_from_mri(t1_128_dhw)
    return ch[1]


def assert_paste_sanity(pasted: torch.Tensor, target: torch.Tensor, brain01: torch.Tensor, atol: float) -> None:
    b = (brain01.expand_as(target) > 0.5).float()
    if b.sum() == 0:
        return
    diff = ((pasted - target).abs() * b).max().item()
    if diff > atol:
        raise RuntimeError(f"paste sanity failed: max|pred-target| inside brain mask = {diff} > atol={atol}")


def dilate_binary_mask_3d(mask01: np.ndarray, iterations: int) -> np.ndarray:
    """3D 二值膨胀（iterations 次 3³ max-filter），mask01 形状 [D,H,W]。"""
    if iterations <= 0:
        return (mask01 > 0.5).astype(np.float32)
    x = torch.from_numpy((mask01 > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    for _ in range(int(iterations)):
        x = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
    return (x.squeeze(0).squeeze(0).cpu().numpy() > 0.5).astype(np.float32)


def erode_binary_mask_3d(mask01: np.ndarray, iterations: int) -> np.ndarray:
    """3D 二值腐蚀（iterations 次 3³ min-filter），用于把头掩膜整体收一圈，消除头外薄灰晕/插值壳。"""
    if iterations <= 0:
        return (mask01 > 0.5).astype(np.float32)
    x = torch.from_numpy((mask01 > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    for _ in range(int(iterations)):
        x = -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
    return (x.squeeze(0).squeeze(0).cpu().numpy() > 0.5).astype(np.float32)


def _auto_head01_from_volume(vol_dhw: np.ndarray, norm_thr: float = 0.02) -> np.ndarray:
    ch = wholehead_mask_channels_from_mri(vol_dhw, norm_threshold=norm_thr)
    return (ch[1] > 0.5).astype(np.float32)


def build_base_head_mask_from_orig(
    orig_t1_dhw: np.ndarray,
    head_mask_nii_path: str,
    base_mode: str,
    *,
    ref_img: Optional[nib.Nifti1Image] = None,
    align_mask_affine: bool = True,
) -> np.ndarray:
    """
    仅从原始输入估计「可信」全头二值掩膜。
    base_mode: head_nii | auto_intensity | union_auto_nii
    """
    auto_h = _auto_head01_from_volume(orig_t1_dhw)
    if base_mode == "auto_intensity":
        return auto_h

    def _nii_head() -> np.ndarray:
        if ref_img is not None and align_mask_affine:
            hm = load_binary_mask_dhw_on_t1_reference(head_mask_nii_path, ref_img)
        else:
            hm = load_nifti_dhw(head_mask_nii_path)[0]
            if tuple(hm.shape) != tuple(orig_t1_dhw.shape):
                hm = resize_mask_nearest(hm, tuple(orig_t1_dhw.shape))
        if tuple(hm.shape) != tuple(orig_t1_dhw.shape):
            hm = resize_mask_nearest(hm, tuple(orig_t1_dhw.shape))
        return (hm > 0.5).astype(np.float32)

    if base_mode == "head_nii":
        nii_h = _nii_head()
        if float(nii_h.sum()) < 1e-3:
            print("[WARN] head_nii empty; fallback to auto_intensity on original T1.")
            return auto_h
        return nii_h
    if base_mode == "union_auto_nii":
        nii_h = _nii_head()
        return np.maximum(auto_h, nii_h).astype(np.float32)
    raise ValueError(base_mode)


def build_head_air_mask_combined(
    orig_t1_dhw: np.ndarray,
    gen_t1_dhw: np.ndarray,
    head_mask_nii_path: str,
    *,
    base_mode: str,
    combine_mode: str,
    envelope_dilate_vox: int,
    gen_refine: bool,
    gen_norm_thr: float,
    gen_near_surface_vox: int,
    ref_img: Optional[nib.Nifti1Image] = None,
    align_mask_affine: bool = True,
) -> np.ndarray:
    """
    先基于原始 T1（及/或 head_mask NIfTI）得 base_mask，再按 combine_mode 与生成体融合。
    combine_mode:
      envelope_gen — 在 dilate(base, envelope) 内，仅在距 base 表面 ≤ gen_near_surface_vox 的窄环上
                     并入生成体的 auto 头（不含 scipy region-growing，避免 FOV 噪声整块连入掩膜）
      base_only     — 仅用 base
      base_dilate   — dilate(base, envelope_dilate_vox)
    """
    base = build_base_head_mask_from_orig(
        orig_t1_dhw,
        head_mask_nii_path,
        base_mode,
        ref_img=ref_img,
        align_mask_affine=align_mask_affine,
    )
    if float(base.sum()) < 1e-3:
        print("[WARN] base head mask empty; fallback auto_intensity on original.")
        base = _auto_head01_from_volume(orig_t1_dhw)

    if combine_mode == "base_only":
        return base.astype(np.float32)
    if combine_mode == "base_dilate":
        return dilate_binary_mask_3d(base, envelope_dilate_vox).astype(np.float32)
    if combine_mode == "envelope_gen":
        env = dilate_binary_mask_3d(base, envelope_dilate_vox)
        if not gen_refine:
            return env.astype(np.float32)
        gen_h = _auto_head01_from_volume(gen_t1_dhw, norm_thr=gen_norm_thr)
        bb = base > 0.5
        eb = env > 0.5
        gb = gen_h > 0.5
        # 仅解剖头外一薄环：不把包络内远处噪声与 base 做连通域填充
        near_band = dilate_binary_mask_3d(base, max(1, int(gen_near_surface_vox))) > 0.5
        extra = gb & eb & near_band & (~bb)
        refined = bb | extra
        return refined.astype(np.float32)
    raise ValueError(combine_mode)


def apply_air_outside_head(vol_dhw: np.ndarray, head01: np.ndarray, air_value: float) -> np.ndarray:
    h = (head01 > 0.5).astype(np.float32)
    if float(h.sum()) < 1e-3:
        print("[WARN] head air mask empty; skip air replacement.")
        return vol_dhw.astype(np.float32)
    v = vol_dhw.astype(np.float32)
    if math.isnan(float(air_value)):
        return np.where(h > 0.5, v, np.nan).astype(np.float32)
    return (v * h + float(air_value) * (1.0 - h)).astype(np.float32)


def percentile_lo_hi_match_dataset_normalize(vol_dhw: np.ndarray) -> Tuple[float, float]:
    """与 ``dataset_ixi._normalize_to_minus1_1`` 相同的分位数窗口，用于反变换写盘。"""
    vol = vol_dhw.astype(np.float32)
    finite = np.isfinite(vol)
    if not finite.any():
        return 0.0, 1.0
    vals = vol[finite]
    fg = vals[vals > 0]
    ref = fg if fg.size > 16 else vals
    lo, hi = np.percentile(ref, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(ref.min()), float(ref.max())
    return float(lo), float(hi)


def invert_minus1_1_with_lo_hi(vol_dhw: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """[-1,1] -> 线性还原到 [lo, hi]（与 _normalize_to_minus1_1 互逆）；非有限值保持不变。"""
    out = vol_dhw.astype(np.float32).copy()
    ok = np.isfinite(out)
    vv = np.clip(out[ok], -1.0, 1.0)
    v01 = (vv + 1.0) * 0.5
    out[ok] = v01 * (hi - lo) + lo
    return out


# ---------------------------------------------------------------------------
# Pipeline A：wholehead（baseline, in_channels=4, trainer.GaussianDiffusion）
# ---------------------------------------------------------------------------


def run_wholehead_pipeline(
    *,
    device: torch.device,
    cond_head_nii: str,
    target_128: torch.Tensor,
    brain01_128: torch.Tensor,
    ckpt_path: str,
    weights: str,
    input_size: int,
    depth_size: int,
    timesteps: int,
    loss_type: str,
    num_channels: int,
    num_res_blocks: int,
    channel_mult: str,
    ref_img: nib.Nifti1Image,
    orig_dhw: Tuple[int, int, int],
    out_path: str,
    check_paste_atol: Optional[float],
    v8_air_outside_head: bool,
    outside_air_value: float,
    save_v8_headmask_path: Optional[str],
    orig_t1_dhw: np.ndarray,
    head_mask_nii_path: str,
    head_air_base: str,
    head_air_combine: str,
    head_air_envelope_dilate_vox: int,
    head_air_gen_refine: bool,
    head_air_gen_norm_thr: float,
    head_air_gen_near_surface_vox: int,
    head_mask_align_affine: bool,
    head_air_shrink_vox: int,
    t1_norm_lo_hi: Optional[Tuple[float, float]],
    save_approximate_t1_intensity: bool,
) -> None:
    condition = load_fixed_headmask_nii(cond_head_nii, depth_size, input_size, device)

    model = create_model(
        input_size=input_size,
        num_channels=num_channels,
        num_res_blocks=num_res_blocks,
        in_channels=4,
        out_channels=2,
        channel_mult=channel_mult,
    ).to(device)

    diffusion = BaselineGaussianDiffusion(
        model,
        channels=2,
        input_size=input_size,
        depth_size=depth_size,
        timesteps=timesteps,
        loss_type=loss_type,
        lambda_mass=0.0,
        with_condition=True,
        conditional=True,
    ).to(device)

    load_baseline_checkpoint(diffusion, ckpt_path, device, weights)
    diffusion.eval()

    with torch.no_grad():
        pred = diffusion.sample(batch_size=1, condition_tensors=condition)

    pasted = paste_brain_normalized(pred, target_128, brain01_128.unsqueeze(0))
    if check_paste_atol is not None:
        assert_paste_sanity(pasted, target_128, brain01_128.unsqueeze(0), check_paste_atol)

    t1_dhw = pasted[0, 0].detach().cpu().numpy().astype(np.float32)
    t1_full = upsample_trilinear_dhw(t1_dhw, orig_dhw)
    if v8_air_outside_head:
        head01_full = build_head_air_mask_combined(
            orig_t1_dhw,
            t1_full,
            head_mask_nii_path,
            base_mode=head_air_base,
            combine_mode=head_air_combine,
            envelope_dilate_vox=head_air_envelope_dilate_vox,
            gen_refine=head_air_gen_refine,
            gen_norm_thr=head_air_gen_norm_thr,
            gen_near_surface_vox=head_air_gen_near_surface_vox,
            ref_img=ref_img,
            align_mask_affine=head_mask_align_affine,
        )
        fr0 = float((head01_full > 0.5).mean())
        if head_air_shrink_vox > 0:
            head01_full = erode_binary_mask_3d(head01_full, head_air_shrink_vox)
        fr = float((head01_full > 0.5).mean())
        print(
            f"[INFO] head air mask inside fraction={fr:.4f} (shrink_vox={head_air_shrink_vox}, before_shrink={fr0:.4f}) "
            f"(正常约 0.05–0.45；≈1.0 表示掩膜几乎铺满 FOV)"
        )
        t1_full = apply_air_outside_head(t1_full, head01_full, outside_air_value)
        if save_v8_headmask_path:
            save_dhw_like_reference(head01_full.astype(np.float32), save_v8_headmask_path, ref_img)
    if save_approximate_t1_intensity and t1_norm_lo_hi is not None:
        lo, hi = t1_norm_lo_hi
        t1_full = invert_minus1_1_with_lo_hi(t1_full, lo, hi)
    save_dhw_like_reference(t1_full, out_path, ref_img)

    del diffusion, model
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Pipeline B：hybrid（in_channels=5, trainer_constrained.GaussianDiffusion）
# ---------------------------------------------------------------------------


def _load_public_head_01_atlas(path: str, depth_size: int, input_size: int, device: torch.device) -> torch.Tensor:
    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))
    m = resize_mask_nearest(m, (depth_size, input_size, input_size))
    m = (m > 0.5).astype(np.float32)
    return torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(device)


def build_hybrid_condition(
    *,
    device: torch.device,
    public_shell_source: str,
    public_headmask: str,
    ixi_ds: Optional[NiftiWholeHeadAutoMaskDataset],
    ixi_public_index: int,
    brain01_np: np.ndarray,
    depth_size: int,
    input_size: int,
    shell_kernel: int,
    cond_mode: str,
) -> torch.Tensor:
    """
    cond_mode:
      ixi   — 与 train_hybrid IXI 分支一致: [shell, public 全头 prior, 0 tumor]（sample_hybrid_ixi_ema 同款）
      brats — BraTS 物理分支: [shell, 患者 brain, tumor]
    """
    brain_t = torch.from_numpy(brain01_np.astype(np.float32)).view(1, 1, depth_size, input_size, input_size).to(device)
    tumor_t = torch.zeros_like(brain_t)

    if public_shell_source == "atlas":
        public_head_01 = _load_public_head_01_atlas(public_headmask, depth_size, input_size, device)
    elif public_shell_source == "ixi_v8":
        if ixi_ds is None or len(ixi_ds) == 0:
            raise RuntimeError("ixi_v8 requires non-empty IXI dataset (--ixi_t1_folder / --ixi_mask_folder).")
        idx = int(ixi_public_index) % len(ixi_ds)
        public_cond = ixi_ds[idx]["input"].unsqueeze(0).to(device)
        public_head_01 = _to01(public_cond[:, 1:2]).clamp(0.0, 1.0)
    else:
        raise ValueError(public_shell_source)

    shell = _surrogate_shell_from_public_mask(public_head_01, shell_kernel)
    if cond_mode == "ixi":
        cond01 = torch.cat([shell, public_head_01, tumor_t], dim=1).clamp(0.0, 1.0)
    elif cond_mode == "brats":
        cond01 = torch.cat([shell, brain_t, tumor_t], dim=1).clamp(0.0, 1.0)
    else:
        raise ValueError(cond_mode)
    return _to11(cond01)


def run_hybrid_pipeline(
    *,
    device: torch.device,
    cond: torch.Tensor,
    target_128: torch.Tensor,
    brain01_128: torch.Tensor,
    ckpt_path: str,
    hybrid_weights: str,
    input_size: int,
    depth_size: int,
    timesteps: int,
    num_channels: int,
    num_res_blocks: int,
    channel_mult: str,
    ref_img: nib.Nifti1Image,
    orig_dhw: Tuple[int, int, int],
    out_path: str,
    check_paste_atol: Optional[float],
    v8_air_outside_head: bool,
    outside_air_value: float,
    save_v8_headmask_path: Optional[str],
    orig_t1_dhw: np.ndarray,
    head_mask_nii_path: str,
    head_air_base: str,
    head_air_combine: str,
    head_air_envelope_dilate_vox: int,
    head_air_gen_refine: bool,
    head_air_gen_norm_thr: float,
    head_air_gen_near_surface_vox: int,
    head_mask_align_affine: bool,
    head_air_shrink_vox: int,
    t1_norm_lo_hi: Optional[Tuple[float, float]],
    save_approximate_t1_intensity: bool,
) -> None:
    model = create_model(
        input_size=input_size,
        num_channels=num_channels,
        num_res_blocks=num_res_blocks,
        in_channels=5,
        out_channels=2,
        channel_mult=channel_mult,
    ).to(device)

    diffusion = HybridGaussianDiffusion(
        model,
        channels=2,
        input_size=input_size,
        depth_size=depth_size,
        timesteps=timesteps,
        loss_type="l1",
        with_condition=True,
        conditional=True,
        lambda_mass=0.0,
    ).to(device)

    load_hybrid_checkpoint(diffusion, ckpt_path, device, hybrid_weights)

    diffusion.eval()

    with torch.no_grad():
        pred = diffusion.sample(batch_size=1, condition_tensors=cond)

    pasted = paste_brain_normalized(pred, target_128, brain01_128.unsqueeze(0))
    if check_paste_atol is not None:
        assert_paste_sanity(pasted, target_128, brain01_128.unsqueeze(0), check_paste_atol)

    t1_dhw = pasted[0, 0].detach().cpu().numpy().astype(np.float32)
    t1_full = upsample_trilinear_dhw(t1_dhw, orig_dhw)
    if v8_air_outside_head:
        head01_full = build_head_air_mask_combined(
            orig_t1_dhw,
            t1_full,
            head_mask_nii_path,
            base_mode=head_air_base,
            combine_mode=head_air_combine,
            envelope_dilate_vox=head_air_envelope_dilate_vox,
            gen_refine=head_air_gen_refine,
            gen_norm_thr=head_air_gen_norm_thr,
            gen_near_surface_vox=head_air_gen_near_surface_vox,
            ref_img=ref_img,
            align_mask_affine=head_mask_align_affine,
        )
        fr0 = float((head01_full > 0.5).mean())
        if head_air_shrink_vox > 0:
            head01_full = erode_binary_mask_3d(head01_full, head_air_shrink_vox)
        fr = float((head01_full > 0.5).mean())
        print(
            f"[INFO] head air mask inside fraction={fr:.4f} (shrink_vox={head_air_shrink_vox}, before_shrink={fr0:.4f}) "
            f"(正常约 0.05–0.45；≈1.0 表示掩膜几乎铺满 FOV)"
        )
        t1_full = apply_air_outside_head(t1_full, head01_full, outside_air_value)
        if save_v8_headmask_path:
            save_dhw_like_reference(head01_full.astype(np.float32), save_v8_headmask_path, ref_img)
    if save_approximate_t1_intensity and t1_norm_lo_hi is not None:
        lo, hi = t1_norm_lo_hi
        t1_full = invert_minus1_1_with_lo_hi(t1_full, lo, hi)
    save_dhw_like_reference(t1_full, out_path, ref_img)

    del diffusion, model
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def sidecar_v8_headmask_path(out_path: str) -> str:
    p = Path(out_path)
    s = p.name
    if s.endswith(".nii.gz"):
        return str(p.with_name(s.replace(".nii.gz", "_v8_headmask.nii.gz")))
    if s.endswith(".nii"):
        return str(p.with_name(s.replace(".nii", "_v8_headmask.nii")))
    return str(p.with_name(s + "_v8_headmask.nii.gz"))


def main() -> None:
    p = argparse.ArgumentParser(description="Dual-pipeline T1 defacing: wholehead + hybrid (separate UNet/diffusion).")
    p.add_argument("--t1", type=str, required=True, help="Input T1 NIfTI path.")
    p.add_argument("--head_mask", type=str, required=True, help="Whole-head (or head surrogate) mask NIfTI, same patient space as T1.")
    p.add_argument("--brain_mask", type=str, default="", help="Optional brain mask NIfTI; if empty, T1-threshold fallback on 128 grid.")
    p.add_argument("--out_dir", type=str, default="./exports_infer_dual")
    p.add_argument(
        "--no_clean_out_dir",
        action="store_true",
        help="Do not delete --out_dir before run (default: remove entire out_dir then recreate).",
    )
    p.add_argument("--out_wholehead", type=str, default="defaced_wholehead_T1.nii.gz")
    p.add_argument("--out_hybrid", type=str, default="defaced_hybrid_T1.nii.gz")

    p.add_argument(
        "--run",
        type=str,
        default="both",
        choices=("both", "wholehead", "hybrid"),
        help="Which branch(es) to run.",
    )
    p.add_argument("--device", type=str, default="auto")

    p.add_argument(
        "--ckpt_wholehead",
        type=str,
        default="",
        help="model-*.pt；为空则优先 checkpoints/pipeline/wholehead_deface_pipeline.pt，否则 --results_wholehead 下最新 model-*.pt。",
    )
    p.add_argument("--results_wholehead", type=str, default="./results_wholehead")
    p.add_argument("--wholehead_weights", type=str, default="ema", choices=("ema", "model"))
    p.add_argument("--timesteps_wholehead", type=int, default=250)

    p.add_argument(
        "--ckpt_hybrid",
        type=str,
        default="",
        help="step-*.pt；为空则优先 checkpoints/pipeline/hybrid_deface_pipeline.pt，否则在 --results_hybrid/model 下按 --hybrid_ckpt_pick 选取。",
    )
    p.add_argument("--results_hybrid", type=str, default="./results_hybrid")
    p.add_argument(
        "--hybrid_ckpt_pick",
        type=str,
        default="newest_mtime",
        choices=("max_milestone", "newest_mtime"),
        help="自动选 hybrid 权重：max_milestone=文件名中 milestone 最大；newest_mtime=磁盘最近修改（推荐「最新一次保存」）。",
    )
    p.add_argument("--hybrid_weights", type=str, default="ema", choices=("ema", "model"))
    p.add_argument("--timesteps_hybrid", type=int, default=1000)

    p.add_argument("--input_size", type=int, default=128)
    p.add_argument("--depth_size", type=int, default=128)
    p.add_argument("--num_channels", type=int, default=32)
    p.add_argument("--num_res_blocks", type=int, default=1)
    p.add_argument("--channel_mult", type=str, default="1,1,2,3,4")
    p.add_argument("--loss_type_wholehead", type=str, default="l1", choices=("l1", "l2"))

    p.add_argument("--public_shell_source", type=str, default="atlas", choices=("atlas", "ixi_v8"))
    p.add_argument("--public_headmask", type=str, default=DEFAULT_PUBLIC_HEADMASK)
    p.add_argument("--ixi_t1_folder", type=str, default="./dataset/ixi/")
    p.add_argument("--ixi_mask_folder", type=str, default=DEFAULT_IXI_MASK_FOLDER)
    p.add_argument("--ixi_public_index", type=int, default=0, help="Deterministic IXI index for public head when source=ixi_v8.")
    p.add_argument("--shell_kernel", type=int, default=9)
    p.add_argument(
        "--hybrid_cond_mode",
        type=str,
        default="ixi",
        choices=("ixi", "brats"),
        help="ixi: 与 train_hybrid IXI 分支一致 [shell, public 全头, 0 tumor]；brats: [shell, 患者脑, tumor]（物理分支分布）。",
    )

    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--check_paste_atol", type=float, default=-1.0, help="If >=0, assert max brain-region error vs target below this.")

    p.add_argument(
        "--skip_v8_air_outside_head",
        action="store_true",
        help="Do not mask head exterior (keeps sampler noise in FOV).",
    )
    p.add_argument(
        "--outside_air_value",
        type=float,
        default=-1.0,
        help="头掩膜外体素强度（模型归一化空间，-1 为最暗；0 为中灰易在查看器里显成不透明灰块）。与 --outside_air_nan 互斥。",
    )
    p.add_argument(
        "--save_approximate_t1_intensity",
        action="store_true",
        help="写盘前将 [-1,1] 按 128³ T1 与 dataset 相同的分位数窗口线性反变换到近似原始 T1 强度（便于 ITK-SNAP 等按解剖窗显示）。",
    )
    p.add_argument(
        "--outside_air_nan",
        action="store_true",
        help="将头外体素设为 NaN，便于部分查看器体绘制时表现为「透明」背景（分析管线可能不接受 NaN）。",
    )
    p.add_argument(
        "--save_v8_headmask",
        action="store_true",
        help="Save final head-air mask next to each output (*_v8_headmask.nii.gz).",
    )
    p.add_argument(
        "--head_air_base",
        type=str,
        default="head_nii",
        choices=("head_nii", "auto_intensity", "union_auto_nii"),
        help="Base mask from original: prefer --head_mask NIfTI (head_nii), or auto on T1, or union.",
    )
    p.add_argument(
        "--head_air_combine",
        type=str,
        default="base_dilate",
        choices=("envelope_gen", "base_only", "base_dilate"),
        help="base_dilate: dilate(base) only (safest). envelope_gen: add gen auto only in thin shell near base.",
    )
    p.add_argument(
        "--head_air_envelope_dilate_vox",
        type=int,
        default=6,
        help="3D binary dilation iterations on base (base_dilate / envelope outer bound).",
    )
    p.add_argument(
        "--head_air_shrink_vox",
        type=int,
        default=4,
        help="合并头掩膜后、填头外空气前：3D 二值腐蚀迭代次数，去掉头皮外薄灰晕/上采样壳；头皮被裁多可改为 3、2、1 或 0。",
    )
    p.add_argument(
        "--no_head_air_gen_refine",
        action="store_true",
        help="With envelope_gen: final mask = dilate(base) only (ignore auto mask on generated volume).",
    )
    p.add_argument(
        "--head_air_gen_norm_thr",
        type=float,
        default=0.10,
        help="For envelope_gen: normalized-intensity threshold for auto head on generated volume.",
    )
    p.add_argument(
        "--head_air_gen_near_surface_vox",
        type=int,
        default=6,
        help="For envelope_gen: max distance (voxels) from original base surface to accept gen_auto.",
    )
    p.add_argument(
        "--no_head_mask_align_affine",
        action="store_true",
        help="头掩膜仅按数组形状做 nearest resize，不随 T1 参考 affine 重采样（不推荐，易导致掩膜错位、头外去噪失效）。",
    )

    args = p.parse_args()

    device = _parse_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    out_abs = Path(args.out_dir).resolve()
    if out_abs == Path("/"):
        raise ValueError("refuse to use --out_dir /")
    if not args.no_clean_out_dir:
        if out_abs.exists():
            shutil.rmtree(out_abs)
        out_abs.mkdir(parents=True, exist_ok=True)
    else:
        out_abs.mkdir(parents=True, exist_ok=True)

    if not args.no_clean_out_dir:
        print(f"[INFO] cleaned --out_dir -> {out_abs}")

    t1_dhw, ref_img = load_nifti_dhw(args.t1)
    orig_dhw = tuple(t1_dhw.shape)
    d_s, h_s, w_s = args.depth_size, args.input_size, args.input_size

    t1_128 = _resize_3d(t1_dhw, (d_s, h_s, w_s))

    brain_128 = prepare_brain_mask_128(t1_128, args.brain_mask or None, d_s, h_s)
    brain01 = torch.from_numpy(brain_128).float().to(device)

    target_128 = build_target_t1_dup(t1_128, device)

    t1_norm_lo_hi: Optional[Tuple[float, float]] = percentile_lo_hi_match_dataset_normalize(t1_128)

    ckpt_wh = (args.ckpt_wholehead or "").strip()
    if not ckpt_wh:
        if DEFAULT_CKPT_WHOLEHEAD_PIPELINE.is_file():
            ckpt_wh = str(DEFAULT_CKPT_WHOLEHEAD_PIPELINE)
            print(f"[INFO] wholehead ckpt (pipeline default): {ckpt_wh}")
        else:
            ckpt_wh = _latest_wholehead_ckpt(args.results_wholehead)
    ckpt_hy = (args.ckpt_hybrid or "").strip()
    if not ckpt_hy:
        if DEFAULT_CKPT_HYBRID_PIPELINE.is_file():
            ckpt_hy = str(DEFAULT_CKPT_HYBRID_PIPELINE)
            print(f"[INFO] hybrid ckpt (pipeline default): {ckpt_hy}")
        else:
            ckpt_hy = resolve_hybrid_checkpoint(args.results_hybrid, args.hybrid_ckpt_pick)
            log_hybrid_ckpt_pool(args.results_hybrid, ckpt_hy, args.hybrid_ckpt_pick)
    else:
        print(f"[INFO] hybrid ckpt (explicit): {ckpt_hy}")

    atol = args.check_paste_atol if args.check_paste_atol >= 0 else None
    v8_air = not args.skip_v8_air_outside_head
    outside_air = float("nan") if args.outside_air_nan else float(args.outside_air_value)
    head_mask_align = not args.no_head_mask_align_affine

    print(f"[INFO] T1={args.t1} orig_dhw={orig_dhw} -> working grid=({d_s},{h_s},{w_s})")
    print(
        f"[INFO] device={device} run={args.run} v8_air_outside_head={v8_air} "
        f"head_air_base={args.head_air_base} combine={args.head_air_combine} "
        f"envelope_dilate={args.head_air_envelope_dilate_vox} gen_refine={not args.no_head_air_gen_refine} "
        f"gen_thr={args.head_air_gen_norm_thr} gen_near_surf={args.head_air_gen_near_surface_vox} "
        f"head_mask_align_affine={head_mask_align} outside_air_nan={args.outside_air_nan} "
        f"head_air_shrink_vox={args.head_air_shrink_vox} "
        f"hybrid_cond_mode={args.hybrid_cond_mode} save_approx_t1={args.save_approximate_t1_intensity} "
        f"t1_norm_lo_hi={t1_norm_lo_hi}"
    )

    ixi_ds = None
    if args.run in ("both", "hybrid") and args.public_shell_source == "ixi_v8":
        if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
            raise FileNotFoundError(f"--ixi_mask_folder must exist for ixi_v8: {args.ixi_mask_folder}")
        ixi_ds = NiftiWholeHeadAutoMaskDataset(
            t1_folder=args.ixi_t1_folder,
            t2_folder=args.ixi_t1_folder,
            input_size=args.input_size,
            depth_size=args.depth_size,
            mask_folder=args.ixi_mask_folder,
        )
        print(f"[INFO] IXI public pool: {len(ixi_ds)} (index {args.ixi_public_index})")

    # 临时头掩膜 NIfTI：将 128³ 头掩膜写回患者网格再供 wholehead load_fixed_headmask_nii 使用会复杂；
    # 这里直接用磁盘上的患者头掩膜路径（已在患者空间），与 sample_baseline 一致。
    cond_head_nii = args.head_mask

    if args.run in ("both", "wholehead"):
        if not os.path.isfile(ckpt_wh):
            raise FileNotFoundError(f"wholehead checkpoint: {ckpt_wh}")
        out_wh = os.path.join(args.out_dir, args.out_wholehead)
        mask_wh = sidecar_v8_headmask_path(out_wh) if args.save_v8_headmask else None
        print(f"[wholehead] ckpt={ckpt_wh} timesteps={args.timesteps_wholehead} -> {out_wh}")
        run_wholehead_pipeline(
            device=device,
            cond_head_nii=cond_head_nii,
            target_128=target_128,
            brain01_128=brain01,
            ckpt_path=ckpt_wh,
            weights=args.wholehead_weights,
            input_size=args.input_size,
            depth_size=args.depth_size,
            timesteps=args.timesteps_wholehead,
            loss_type=args.loss_type_wholehead,
            num_channels=args.num_channels,
            num_res_blocks=args.num_res_blocks,
            channel_mult=args.channel_mult,
            ref_img=ref_img,
            orig_dhw=orig_dhw,
            out_path=out_wh,
            check_paste_atol=atol,
            v8_air_outside_head=v8_air,
            outside_air_value=outside_air,
            save_v8_headmask_path=mask_wh,
            orig_t1_dhw=t1_dhw,
            head_mask_nii_path=args.head_mask,
            head_air_base=args.head_air_base,
            head_air_combine=args.head_air_combine,
            head_air_envelope_dilate_vox=args.head_air_envelope_dilate_vox,
            head_air_gen_refine=not args.no_head_air_gen_refine,
            head_air_gen_norm_thr=args.head_air_gen_norm_thr,
            head_air_gen_near_surface_vox=args.head_air_gen_near_surface_vox,
            head_mask_align_affine=head_mask_align,
            head_air_shrink_vox=args.head_air_shrink_vox,
            t1_norm_lo_hi=t1_norm_lo_hi,
            save_approximate_t1_intensity=args.save_approximate_t1_intensity,
        )
        print("[wholehead] done.")

    if args.run in ("both", "hybrid"):
        if args.public_shell_source == "atlas" and not os.path.isfile(args.public_headmask):
            raise FileNotFoundError(f"atlas public headmask not found: {args.public_headmask}")
        if not os.path.isfile(ckpt_hy):
            raise FileNotFoundError(f"hybrid checkpoint: {ckpt_hy}")
        out_hy = os.path.join(args.out_dir, args.out_hybrid)
        mask_hy = sidecar_v8_headmask_path(out_hy) if args.save_v8_headmask else None
        print(
            f"[hybrid] ckpt={ckpt_hy} timesteps={args.timesteps_hybrid} "
            f"cond_mode={args.hybrid_cond_mode} -> {out_hy}"
        )
        cond_h = build_hybrid_condition(
            device=device,
            public_shell_source=args.public_shell_source,
            public_headmask=args.public_headmask,
            ixi_ds=ixi_ds,
            ixi_public_index=args.ixi_public_index,
            brain01_np=brain_128,
            depth_size=args.depth_size,
            input_size=args.input_size,
            shell_kernel=args.shell_kernel,
            cond_mode=args.hybrid_cond_mode,
        )
        run_hybrid_pipeline(
            device=device,
            cond=cond_h,
            target_128=target_128,
            brain01_128=brain01,
            ckpt_path=ckpt_hy,
            hybrid_weights=args.hybrid_weights,
            input_size=args.input_size,
            depth_size=args.depth_size,
            timesteps=args.timesteps_hybrid,
            num_channels=args.num_channels,
            num_res_blocks=args.num_res_blocks,
            channel_mult=args.channel_mult,
            ref_img=ref_img,
            orig_dhw=orig_dhw,
            out_path=out_hy,
            check_paste_atol=atol,
            v8_air_outside_head=v8_air,
            outside_air_value=outside_air,
            save_v8_headmask_path=mask_hy,
            orig_t1_dhw=t1_dhw,
            head_mask_nii_path=args.head_mask,
            head_air_base=args.head_air_base,
            head_air_combine=args.head_air_combine,
            head_air_envelope_dilate_vox=args.head_air_envelope_dilate_vox,
            head_air_gen_refine=not args.no_head_air_gen_refine,
            head_air_gen_norm_thr=args.head_air_gen_norm_thr,
            head_air_gen_near_surface_vox=args.head_air_gen_near_surface_vox,
            head_mask_align_affine=head_mask_align,
            head_air_shrink_vox=args.head_air_shrink_vox,
            t1_norm_lo_hi=t1_norm_lo_hi,
            save_approximate_t1_intensity=args.save_approximate_t1_intensity,
        )
        print("[hybrid] done.")

    print(f"[DONE] outputs in {args.out_dir}")


if __name__ == "__main__":
    main()
