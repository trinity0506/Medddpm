#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shell-deface (ring supervision) datasets.

IXI: load headmask + brain mask from ``mask_folder`` (incl. SynthStrip naming), build
``ring = head & ~brain``. Masks are resized with **nearest-neighbor** (MRI modalities still use trilinear
via ``_resize_3d``) so binary boundaries stay aligned with ``_normalize_to_minus1_1`` on the same grid.
Optional ``brain_fallback_from_t1`` uses ``_brain_mask_from_mri`` on resized T1 when no brain mask file exists.

BraTS: reuse paired seg + modalities; brain mask from ``brain_mask_folder``
(same basename as seg) when present, else ``1 - seg_onehot[bg]``.
"""

import os
from glob import glob
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from med_ddpm.datasets.dataset_brats import NiftiPairImageGenerator as BratsDataset
from med_ddpm.datasets.dataset_ixi import (
    _brain_mask_from_mri,
    _ensure_mask_minus1_1,
    _ixi_subject_key_and_modality,
    _normalize_to_minus1_1,
    _pair_ixi_t1_t2_paths,
    _resize_3d,
    _ixi_stem_without_extension,
)


def _list_nifti(folder: str) -> List[str]:
    return sorted(glob(os.path.join(folder, "*.nii")) + glob(os.path.join(folder, "*.nii.gz")))


def _resize_3d_nearest(volume: np.ndarray, out_dhw: Tuple[int, int, int]) -> np.ndarray:
    """Nearest-neighbor resize for binary masks (avoids trilinear boundary softening)."""
    in_d, in_h, in_w = volume.shape
    out_d, out_h, out_w = out_dhw
    if (in_d, in_h, in_w) == (out_d, out_h, out_w):
        return volume.astype(np.float32)
    x = torch.from_numpy(volume.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    x = F.interpolate(x, size=(out_d, out_h, out_w), mode="nearest")
    return x.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _read_resized_mask(path: str, depth_size: int, input_size: int) -> np.ndarray:
    m = nib.load(path).get_fdata().astype(np.float32)
    m = np.transpose(m, (2, 0, 1))
    m = _resize_3d_nearest(m, (depth_size, input_size, input_size))
    return (m > 0.5).astype(np.float32)


def _optional_morph_ring(ring: np.ndarray, erode_iters: int) -> np.ndarray:
    if erode_iters <= 0:
        return ring
    x = torch.from_numpy(ring).float().unsqueeze(0).unsqueeze(0)
    for _ in range(erode_iters):
        x = -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
    return (x.squeeze().numpy() > 0.5).astype(np.float32)


def _find_ixi_head_mask_path(mask_folder: str, stem: str) -> Optional[str]:
    for suf in ("_headmask", "_mask"):
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(mask_folder, f"{stem}{suf}{ext}")
            if os.path.isfile(p):
                return p
    return None


def _find_ixi_brain_mask_path(mask_folder: str, stem: str) -> Optional[str]:
    """
    Resolve IXI brain mask on disk. Tries fixed suffixes first (incl. SynthStrip-style names),
    then any ``{stem}_brainmask*.nii(.gz)`` in lexicographic order for reproducibility.
    """
    suffixes = (
        "_brainmask_synthstrip",
        "_brainmask",
        "_brain_mask",
    )
    for suf in suffixes:
        for ext in (".nii.gz", ".nii"):
            p = os.path.join(mask_folder, f"{stem}{suf}{ext}")
            if os.path.isfile(p):
                return p
    globs = sorted(
        glob(os.path.join(mask_folder, f"{stem}_brainmask*.nii.gz"))
        + glob(os.path.join(mask_folder, f"{stem}_brainmask*.nii"))
    )
    return globs[0] if globs else None


class NiftiIxiShellRingDataset(Dataset):
    """
    IXI paired T1/T2 with headmask + brain mask and a ring loss weight.

    Brain mask files: ``{stem}_brainmask_synthstrip`` (e.g. SynthStrip), ``{stem}_brainmask``,
    ``{stem}_brain_mask``, or any ``{stem}_brainmask*.nii(.gz)`` under ``mask_folder``.

    If ``brain_fallback_from_t1`` is True and no brain file is found, brain is estimated from resized T1
    via ``_brain_mask_from_mri`` (weaker than SynthStrip; prefer on-disk masks when available).

    If ``fail_fast`` is True: missing head raises; missing brain raises unless fallback is enabled.

    Returns:
      - ``input``: [2,D,H,W] bg/head in [-1,1] (head channel from headmask), same convention as ``NiftiWholeHeadAutoMaskDataset``.
      - ``target``: [2,D,H,W] T1/T2 normalized [-1,1].
      - ``ring_weight``: [1,D,H,W] float {0,1}, voxels for shell-only diffusion loss.
      - ``brain_mask_01``: [1,D,H,W] in [0,1] for paste-back.
      - ``head_mask_01``: [1,D,H,W] in [0,1].
    """

    def __init__(
        self,
        t1_folder: str,
        t2_folder: Optional[str],
        input_size: int,
        depth_size: int,
        mask_folder: str,
        transform=None,
        target_transform=None,
        ring_erode_iters: int = 0,
        fail_fast: bool = False,
        brain_fallback_from_t1: bool = False,
    ):
        self.t1_folder = t1_folder
        self.t2_folder = t2_folder
        self.input_size = input_size
        self.depth_size = depth_size
        self.mask_folder = mask_folder
        self.transform = transform
        self.target_transform = target_transform
        self.ring_erode_iters = int(ring_erode_iters)
        self.fail_fast = bool(fail_fast)
        self.brain_fallback_from_t1 = bool(brain_fallback_from_t1)
        self.reference_file: Optional[str] = None

        self.pairs = self._build_pairs()
        self.valid_pairs: List[Tuple[str, Optional[str]]] = []
        self.valid_brain_paths: List[Optional[str]] = []
        n_fb = 0
        for pair in self.pairs:
            t1_path = pair[0]
            stem = _ixi_stem_without_extension(t1_path)
            hp = _find_ixi_head_mask_path(mask_folder, stem)
            bp = _find_ixi_brain_mask_path(mask_folder, stem)
            if hp is None:
                msg = f"[NiftiIxiShellRing] Missing head mask for stem={stem}: head={hp}"
                if self.fail_fast:
                    raise FileNotFoundError(msg)
                print(f"[WARN] {msg} — skipping subject")
                continue
            if bp is None:
                if not self.brain_fallback_from_t1:
                    msg = f"[NiftiIxiShellRing] Missing brain mask for stem={stem} (no T1 fallback)"
                    if self.fail_fast:
                        raise FileNotFoundError(msg)
                    print(f"[WARN] {msg} — skipping subject")
                    continue
                bp_store: Optional[str] = None
                n_fb += 1
            else:
                bp_store = bp
            self.valid_pairs.append(pair)
            self.valid_brain_paths.append(bp_store)

        if not self.valid_pairs:
            raise RuntimeError(
                f"No valid IXI subjects under head masks in {mask_folder} "
                f"(brain_fallback_from_t1={self.brain_fallback_from_t1})"
            )
        self.reference_file = self.valid_pairs[0][0]
        n_disk = len(self.valid_pairs) - n_fb
        print(
            f"[NiftiIxiShellRing] {len(self.valid_pairs)} subjects "
            f"(brain on disk={n_disk}, T1-derived brain={n_fb})"
        )

    def _build_pairs(self) -> List[Tuple[str, Optional[str]]]:
        t1_files = _list_nifti(self.t1_folder)
        if self.t2_folder is None:
            return [(f, None) for f in t1_files]
        t2_files = _list_nifti(self.t2_folder)
        same_folder = os.path.normpath(os.path.abspath(self.t1_folder)) == os.path.normpath(
            os.path.abspath(self.t2_folder)
        )
        if same_folder:
            merged = sorted(set(t1_files) | set(t2_files))
            paired = _pair_ixi_t1_t2_paths(merged)
            if paired:
                return paired
        t1_map, t2_map = {}, {}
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
            return [(t1_map[k], t2_map[k]) for k in keys]
        n = min(len(t1_files), len(t2_files))
        return [(t1_files[i], t2_files[i]) for i in range(n)]

    def _read_resized_vol(self, path: str) -> np.ndarray:
        vol = nib.load(path).get_fdata().astype(np.float32)
        vol = np.transpose(vol, (2, 0, 1))
        return _resize_3d(vol, (self.depth_size, self.input_size, self.input_size))

    def __len__(self) -> int:
        return len(self.valid_pairs)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        t1_path, t2_path = self.valid_pairs[index]
        stem = _ixi_stem_without_extension(t1_path)
        hp = _find_ixi_head_mask_path(self.mask_folder, stem)
        assert hp is not None
        bp = self.valid_brain_paths[index]

        head = _read_resized_mask(hp, self.depth_size, self.input_size)
        t1 = self._read_resized_vol(t1_path)
        if bp is not None:
            brain = _read_resized_mask(bp, self.depth_size, self.input_size)
        else:
            bm2 = _brain_mask_from_mri(t1)
            brain = (bm2[1] > 0.5).astype(np.float32)
        ring = (head > 0.5) & (brain < 0.5)
        ring = ring.astype(np.float32)
        ring = _optional_morph_ring(ring, self.ring_erode_iters)

        bg = 1.0 - head
        cond = np.stack([bg, head], axis=0).astype(np.float32)

        t2 = self._read_resized_vol(t2_path) if t2_path else t1.copy()
        t1n = _normalize_to_minus1_1(t1)
        t2n = _normalize_to_minus1_1(t2)
        target = np.stack([t1n, t2n], axis=0).astype(np.float32)

        if self.transform is not None:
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

        ring_t = torch.from_numpy(ring).float().unsqueeze(0)
        brain_t = torch.from_numpy(brain).float().unsqueeze(0)
        head_t = torch.from_numpy(head).float().unsqueeze(0)

        return {
            "input": input_tensor,
            "target": target_tensor,
            "ring_weight": ring_t,
            "brain_mask_01": brain_t,
            "head_mask_01": head_t,
        }


class NiftiBratsShellRingDataset(Dataset):
    """
    BraTS paired modalities + seg, with ``brain_mask_01`` and ``ring_weight`` filled at training time
    (ring needs public head — set ``ring_weight`` in the training loop) OR here when ``public_head_dhw`` passed.

    By default ``__getitem__`` returns ``ring_weight`` as zeros placeholder; ``train_shell_deface`` overwrites
    ring using batch public head. We still expose ``brain_mask_01`` from disk or seg.
    """

    def __init__(
        self,
        brats_seg_folder: str,
        t1_folder: str,
        t1ce_folder: str,
        t2_folder: str,
        flair_folder: str,
        input_size: int,
        depth_size: int,
        brain_mask_folder: Optional[str] = None,
        transform=None,
        target_transform=None,
    ):
        self.inner = BratsDataset(
            input_folder=brats_seg_folder,
            target_folder1=t1_folder,
            target_folder2=t1ce_folder,
            target_folder3=t2_folder,
            target_folder4=flair_folder,
            input_size=input_size,
            depth_size=depth_size,
            transform=transform,
            target_transform=target_transform,
            full_channel_mask=True,
        )
        self.brain_mask_folder = brain_mask_folder
        if self.brain_mask_folder and not os.path.isdir(self.brain_mask_folder):
            raise FileNotFoundError(f"brain_mask_folder not found: {self.brain_mask_folder}")

    def __len__(self) -> int:
        return len(self.inner)

    def _brain_from_seg_onehot(self, cond: torch.Tensor) -> torch.Tensor:
        c01 = cond.float()
        if float(c01.min().item()) < 0.0:
            c01 = ((c01 + 1.0) * 0.5).clamp(0.0, 1.0)
        return (1.0 - c01[0:1]).clamp(0.0, 1.0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        d = self.inner[idx]
        cond = d["input"]
        target = d["target"]

        if self.brain_mask_folder:
            name = os.path.basename(self.inner.seg_files[idx])
            bmp = os.path.join(self.brain_mask_folder, name)
            if not os.path.isfile(bmp):
                raise FileNotFoundError(f"Brain mask missing for {name}: {bmp}")
            brain_np = _read_resized_mask(bmp, self.inner.depth_size, self.inner.input_size)
            brain01 = torch.from_numpy(brain_np).float().unsqueeze(0)
        else:
            brain01 = self._brain_from_seg_onehot(cond)

        z = torch.zeros(1, self.inner.depth_size, self.inner.input_size, self.inner.input_size, dtype=torch.float32)

        return {
            "input": cond,
            "target": target,
            "brain_mask_01": brain01,
            "ring_weight": z,
        }

    @property
    def seg_files(self):
        return self.inner.seg_files

    @property
    def reference_file(self):
        return self.inner.reference_file
