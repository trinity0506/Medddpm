#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from glob import glob
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _resize_3d(volume: np.ndarray, out_dhw: Tuple[int, int, int]) -> np.ndarray:
    """Resize a 3D numpy volume to (D, H, W) using trilinear interpolation."""
    in_d, in_h, in_w = volume.shape
    out_d, out_h, out_w = out_dhw
    if (in_d, in_h, in_w) == (out_d, out_h, out_w):
        return volume.astype(np.float32)
    tensor = torch.from_numpy(volume.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # [1,1,D,H,W]
    tensor = F.interpolate(tensor, size=(out_d, out_h, out_w), mode="trilinear", align_corners=False)
    return tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _normalize_to_minus1_1(volume: np.ndarray) -> np.ndarray:
    vol = volume.astype(np.float32)
    finite = np.isfinite(vol)
    if not finite.any():
        return np.zeros_like(vol, dtype=np.float32)
    vals = vol[finite]
    fg = vals[vals > 0]
    ref = fg if fg.size > 16 else vals
    lo, hi = np.percentile(ref, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(ref.min()), float(ref.max())
    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo + 1e-8)
    vol = vol * 2.0 - 1.0
    vol[~finite] = -1.0
    return vol.astype(np.float32)


def _brain_mask_from_mri(volume: np.ndarray) -> np.ndarray:
    """Return two-channel mask [background, brain] in {0,1}, shape [2,D,H,W]."""
    vol = volume.astype(np.float32)
    finite = np.isfinite(vol)
    if not finite.any():
        brain = np.zeros_like(vol, dtype=np.float32)
    else:
        data = vol[finite]
        pos = data[data > 0]
        thr = np.percentile(pos, 20) if pos.size > 16 else np.percentile(data, 60)
        brain = (vol > thr).astype(np.float32)
    bg = 1.0 - brain
    return np.stack([bg, brain], axis=0).astype(np.float32)


def wholehead_mask_channels_from_mri(volume_dhw: np.ndarray, *, norm_threshold: float = 0.02) -> np.ndarray:
    """
    IXI / v8-fallback style whole-head mask from intensity (no external FreeSurfer file).
    Same logic as ``NiftiWholeHeadAutoMaskDataset._head_mask_from_mri``:
    robust min-max norm, threshold on normalized intensity, light 3D morphology.

    norm_threshold: lower -> larger mask; on noisy volumes use e.g. 0.08–0.15.

    Returns [2, D, H, W] with channels [background, head] in {0,1}.
    """
    vol = volume_dhw.astype(np.float32)
    finite = np.isfinite(vol)
    if not finite.any():
        head = np.zeros_like(vol, dtype=np.float32)
    else:
        vals = vol[finite]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        if hi <= lo:
            lo, hi = float(vals.min()), float(vals.max())
        norm = np.clip((vol - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        thr = float(norm_threshold)
        head = (norm > thr).astype(np.float32)

        x = torch.from_numpy(head).unsqueeze(0).unsqueeze(0)
        x = F.max_pool3d(x, kernel_size=5, stride=1, padding=2)
        x = -F.max_pool3d(-x, kernel_size=5, stride=1, padding=2)
        x = -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
        x = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
        head = (x.squeeze(0).squeeze(0).cpu().numpy() > 0.5).astype(np.float32)

    bg = 1.0 - head
    return np.stack([bg, head], axis=0).astype(np.float32)


def _ixi_stem_without_extension(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".nii.gz", ".nii"):
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def _ixi_subject_key_and_modality(path: str) -> Optional[Tuple[str, str]]:
    """Parse ``.../<SubjectKey>-T1`` / ``-T2`` IXI-style names -> (subject_key, 'T1'|'T2')."""
    stem = _ixi_stem_without_extension(path)
    parts = stem.rsplit("-", 1)
    if len(parts) != 2:
        return None
    mod = parts[1].upper()
    if mod not in ("T1", "T2"):
        return None
    return parts[0], mod


def _pair_ixi_t1_t2_paths(paths: List[str]) -> List[Tuple[str, str]]:
    """Pair T1/T2 volumes by shared subject key (IXI ``<id>-T1`` / ``<id>-T2`` naming)."""
    from collections import defaultdict

    by_key: Dict[str, Dict[str, str]] = defaultdict(dict)
    for p in paths:
        parsed = _ixi_subject_key_and_modality(p)
        if parsed is None:
            continue
        key, mod = parsed
        by_key[key][mod] = p
    out: List[Tuple[str, str]] = []
    for key in sorted(by_key.keys()):
        d = by_key[key]
        if "T1" in d and "T2" in d:
            out.append((d["T1"], d["T2"]))
    return out


def _ensure_mask_minus1_1(t: torch.Tensor) -> torch.Tensor:
    """
    Ensure mask tensor range is [-1, 1].
    If tensor is in [0, 1], convert by t = t*2-1.
    """
    if t.numel() == 0:
        return t
    t_min = float(t.min().item())
    t_max = float(t.max().item())
    if t_min >= 0.0 and t_max <= 1.0:
        return t * 2.0 - 1.0
    return t


class NiftiWholeHeadAutoMaskDataset(Dataset):
    """
    IXI whole-head dual-modality dataset with auto mask condition.

    Output:
      - input:  [2, D, H, W] (bg, brain)
      - target: [2, D, H, W] (T1, T2) scaled to [-1, 1]
    """

    def __init__(
        self,
        t1_folder: str,
        t2_folder: Optional[str],
        input_size: int,
        depth_size: int,
        transform=None,
        target_transform=None,
        num_classes: int = 2,
        output_modality: str = "both",
        mask_folder: Optional[str] = None,
    ):
        self.t1_folder = t1_folder
        self.t2_folder = t2_folder
        self.input_size = input_size
        self.depth_size = depth_size
        self.transform = transform
        self.target_transform = target_transform
        self.num_classes = num_classes
        self.output_modality = output_modality
        self.mask_folder = mask_folder
        self.reference_file: Optional[str] = None

        self.pairs = self._build_pairs()
        if not self.pairs:
            raise RuntimeError(f"No IXI pairs found in {t1_folder} / {t2_folder}")
        self.reference_file = self.pairs[0][0]
        print(f"[NiftiWholeHeadAutoMask] Loaded {len(self.pairs)} paired samples")
        print(f"  T1 folder: {t1_folder}")
        print(f"  T2 folder: {t2_folder if t2_folder else 'None (single modality)'}")

    def _list_nifti(self, folder: str) -> List[str]:
        return sorted(glob(os.path.join(folder, "*.nii")) + glob(os.path.join(folder, "*.nii.gz")))

    def _build_pairs(self) -> List[Tuple[str, Optional[str]]]:
        t1_files = self._list_nifti(self.t1_folder)
        if self.t2_folder is None:
            return [(f, None) for f in t1_files]
        t2_files = self._list_nifti(self.t2_folder)

        same_folder = os.path.normpath(os.path.abspath(self.t1_folder)) == os.path.normpath(
            os.path.abspath(self.t2_folder)
        )
        if same_folder:
            merged = sorted(set(t1_files) | set(t2_files))
            paired = _pair_ixi_t1_t2_paths(merged)
            if paired:
                print(f"[NiftiWholeHeadAutoMask] T1/T2 paired by subject key: {len(paired)} subjects (same folder)")
                return paired
            print(
                "[WARN] Could not pair T1/T2 by -T1/-T2 suffix; falling back to legacy sorted index pairing "
                "(modalities may misalign)."
            )
        else:
            t1_map: Dict[str, str] = {}
            t2_map: Dict[str, str] = {}
            for p in t1_files:
                pr = _ixi_subject_key_and_modality(p)
                if pr and pr[1] == "T1":
                    t1_map[pr[0]] = p
            for p in t2_files:
                pr = _ixi_subject_key_and_modality(p)
                if pr and pr[1] == "T2":
                    t2_map[pr[0]] = p
            keys = sorted(set(t1_map.keys()) & set(t2_map.keys()))
            if keys:
                print(f"[NiftiWholeHeadAutoMask] T1/T2 paired by subject key across folders: {len(keys)} subjects")
                return [(t1_map[k], t2_map[k]) for k in keys]
            print(
                "[WARN] Could not pair T1/T2 across folders by subject key; falling back to legacy sorted index pairing."
            )

        n = min(len(t1_files), len(t2_files))
        return [(t1_files[i], t2_files[i]) for i in range(n)]

    def _read_resized(self, path: str) -> np.ndarray:
        vol = nib.load(path).get_fdata().astype(np.float32)  # [H,W,D] typically
        vol = np.transpose(vol, (2, 0, 1))  # -> [D,H,W]
        vol = _resize_3d(vol, (self.depth_size, self.input_size, self.input_size))
        return vol

    def __len__(self) -> int:
        return len(self.pairs)

    def _head_mask_from_mri(self, volume_dhw: np.ndarray) -> np.ndarray:
        """
        Build whole-head mask (not brain-only) from intensity.
        Returns [2,D,H,W] = [bg, head].
        """
        return wholehead_mask_channels_from_mri(volume_dhw)

    def _try_load_external_mask(self, t1_path: str) -> Optional[np.ndarray]:
        if not self.mask_folder:
            return None
        base = os.path.basename(t1_path)
        stem = base.replace(".nii.gz", "").replace(".nii", "")
        candidates = [
            os.path.join(self.mask_folder, f"{stem}.nii.gz"),
            os.path.join(self.mask_folder, f"{stem}.nii"),
            os.path.join(self.mask_folder, f"{stem}_mask.nii.gz"),
            os.path.join(self.mask_folder, f"{stem}_headmask.nii.gz"),
            os.path.join(self.mask_folder, f"{stem}_brainmask.nii.gz"),
        ]
        for p in candidates:
            if os.path.exists(p):
                m = nib.load(p).get_fdata().astype(np.float32)  # [H,W,D]
                m = np.transpose(m, (2, 0, 1))                  # [D,H,W]
                m = _resize_3d(m, (self.depth_size, self.input_size, self.input_size))
                m = (m > 0.5).astype(np.float32)
                bg = 1.0 - m
                return np.stack([bg, m], axis=0).astype(np.float32)
        return None

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        t1_path, t2_path = self.pairs[index]
        t1 = self._read_resized(t1_path)
        if t2_path is None:
            t2 = t1.copy()
        else:
            t2 = self._read_resized(t2_path)

        t1_norm = _normalize_to_minus1_1(t1)
        t2_norm = _normalize_to_minus1_1(t2)
        target = np.stack([t1_norm, t2_norm], axis=0).astype(np.float32)  # [2,D,H,W]

        cond = self._try_load_external_mask(t1_path)
        if cond is None:
            cond = self._head_mask_from_mri(t1)  # [2,D,H,W], whole-head

        if self.transform is not None:
            # Legacy transform pipeline expects [H,W,D,C].
            cond_hwdc = np.transpose(cond, (2, 3, 1, 0))
            input_tensor = self.transform(cond_hwdc)
        else:
            input_tensor = torch.from_numpy(cond)

        if self.target_transform is not None:
            target_hwdc = np.transpose(target, (2, 3, 1, 0))
            target_tensor = self.target_transform(target_hwdc)
        else:
            target_tensor = torch.from_numpy(target)

        input_tensor = _ensure_mask_minus1_1(input_tensor.float())
        target_tensor = target_tensor.float()
        return {"input": input_tensor, "target": target_tensor}

    def sample_conditions(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        idx = np.random.randint(0, len(self), batch_size)
        conds = [self[i]["input"].unsqueeze(0) for i in idx]
        out = torch.cat(conds, dim=0)
        if device is not None:
            return out.to(device)
        return out.cuda()


class NiftiWholeHeadDualModality(NiftiWholeHeadAutoMaskDataset):
    """Compatibility wrapper used by existing train scripts."""

    def __init__(
        self,
        t1_folder: str,
        t2_folder: str,
        input_size: int,
        depth_size: int,
        transform=None,
        target_transform=None,
        num_classes: int = 2,
        mask_folder: Optional[str] = None,
    ):
        super().__init__(
            t1_folder=t1_folder,
            t2_folder=t2_folder,
            input_size=input_size,
            depth_size=depth_size,
            transform=transform,
            target_transform=target_transform,
            num_classes=num_classes,
            output_modality="both",
            mask_folder=mask_folder,
        )
