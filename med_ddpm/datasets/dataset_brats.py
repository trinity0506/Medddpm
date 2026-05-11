#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from glob import glob
from typing import Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _list_nifti(folder: str) -> List[str]:
    return sorted(glob(os.path.join(folder, "*.nii")) + glob(os.path.join(folder, "*.nii.gz")))


def _resize_3d(volume_dhw: np.ndarray, out_dhw: Tuple[int, int, int], mode: str = "trilinear") -> np.ndarray:
    in_d, in_h, in_w = volume_dhw.shape
    out_d, out_h, out_w = out_dhw
    if (in_d, in_h, in_w) == (out_d, out_h, out_w):
        return volume_dhw.astype(np.float32)
    x = torch.from_numpy(volume_dhw.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    x = F.interpolate(x, size=(out_d, out_h, out_w), mode=mode, align_corners=False if mode != "nearest" else None)
    return x.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def _read_dhw(path: str) -> np.ndarray:
    vol = nib.load(path).get_fdata().astype(np.float32)  # [H,W,D]
    return np.transpose(vol, (2, 0, 1))  # [D,H,W]


def _norm_minus1_1(vol: np.ndarray) -> np.ndarray:
    x = vol.astype(np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x, dtype=np.float32)
    vals = x[finite]
    fg = vals[vals > 0]
    ref = fg if fg.size > 16 else vals
    lo, hi = np.percentile(ref, (0.5, 99.5))
    if hi <= lo:
        lo, hi = float(ref.min()), float(ref.max())
    x = np.clip(x, lo, hi)
    x = (x - lo) / (hi - lo + 1e-8)
    x = x * 2.0 - 1.0
    x[~finite] = -1.0
    return x.astype(np.float32)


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


class NiftiImageGenerator(Dataset):
    """Simple single-folder BRaTS image loader."""

    def __init__(self, imagefolder: str, input_size: int, depth_size: int, transform=None):
        self.imagefolder = imagefolder
        self.input_size = input_size
        self.depth_size = depth_size
        self.transform = transform
        self.files = _list_nifti(imagefolder)
        if not self.files:
            raise RuntimeError(f"No NIfTI files found in {imagefolder}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        vol = _read_dhw(self.files[idx])
        vol = _resize_3d(vol, (self.depth_size, self.input_size, self.input_size))
        vol = _norm_minus1_1(vol)
        x = torch.from_numpy(vol).unsqueeze(0)  # [1,D,H,W]
        if self.transform is not None:
            x = self.transform(x)
        return x


class NiftiPairImageGenerator(Dataset):
    """
    BRaTS paired dataset.

    Returns:
      - input:  [4,D,H,W] segmentation one-hot (bg, tumor1, tumor2, tumor3)
      - target: [4,D,H,W] MRI modalities (T1,T1ce,T2,FLAIR) in [-1,1]
    """

    def __init__(
        self,
        input_folder: str,
        target_folder1: Optional[str] = None,
        target_folder2: Optional[str] = None,
        target_folder3: Optional[str] = None,
        target_folder4: Optional[str] = None,
        input_size: int = 128,
        depth_size: int = 128,
        transform=None,
        target_transform=None,
        full_channel_mask: bool = True,
        combine_output: bool = False,
        **kwargs,
    ):
        # Backward-compatible aliases used in some scripts.
        if target_folder1 is None and "t1_folder" in kwargs:
            target_folder1 = kwargs["t1_folder"]
        if target_folder2 is None and "t1ce_folder" in kwargs:
            target_folder2 = kwargs["t1ce_folder"]
        if target_folder3 is None and "t2_folder" in kwargs:
            target_folder3 = kwargs["t2_folder"]
        if target_folder4 is None and "flair_folder" in kwargs:
            target_folder4 = kwargs["flair_folder"]

        self.input_folder = input_folder
        self.target_folders = [target_folder1, target_folder2, target_folder3, target_folder4]
        self.input_size = input_size
        self.depth_size = depth_size
        self.transform = transform
        self.target_transform = target_transform
        self.full_channel_mask = full_channel_mask
        self.combine_output = combine_output
        self.reference_file: Optional[str] = None

        if any(f is None for f in self.target_folders):
            raise ValueError("target_folder1..4 must all be provided for BRaTS paired training")

        self.seg_files = _list_nifti(self.input_folder)
        self.modality_files = [_list_nifti(folder) for folder in self.target_folders]

        n = min([len(self.seg_files)] + [len(m) for m in self.modality_files])
        self.seg_files = self.seg_files[:n]
        self.modality_files = [m[:n] for m in self.modality_files]
        if n == 0:
            raise RuntimeError("No valid BRaTS paired files found")
        self.reference_file = self.modality_files[0][0]

    def __len__(self) -> int:
        return len(self.seg_files)

    def _read_resize_label(self, path: str) -> np.ndarray:
        seg = _read_dhw(path)
        seg = _resize_3d(seg, (self.depth_size, self.input_size, self.input_size), mode="nearest")
        return np.rint(seg).astype(np.int16)

    def _label_to_onehot4(self, seg: np.ndarray) -> np.ndarray:
        # BraTS labels usually {0,1,2,4}; map 4 -> channel 3.
        onehot = np.zeros((4,) + seg.shape, dtype=np.float32)  # [4,D,H,W]
        onehot[0] = (seg == 0).astype(np.float32)
        onehot[1] = (seg == 1).astype(np.float32)
        onehot[2] = (seg == 2).astype(np.float32)
        onehot[3] = ((seg == 3) | (seg == 4)).astype(np.float32)
        return onehot

    def _read_resize_norm_modality(self, path: str) -> np.ndarray:
        vol = _read_dhw(path)
        vol = _resize_3d(vol, (self.depth_size, self.input_size, self.input_size))
        return _norm_minus1_1(vol)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seg = self._read_resize_label(self.seg_files[idx])
        cond = self._label_to_onehot4(seg) if self.full_channel_mask else seg[np.newaxis, ...].astype(np.float32)

        modal = [self._read_resize_norm_modality(self.modality_files[i][idx]) for i in range(4)]
        target = np.stack(modal, axis=0).astype(np.float32)  # [4,D,H,W]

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

        if self.combine_output:
            return torch.cat([target_tensor, input_tensor], dim=0)
        input_tensor = _ensure_mask_minus1_1(input_tensor.float())
        target_tensor = target_tensor.float()
        return {"input": input_tensor, "target": target_tensor}

    def sample_conditions(self, batch_size: int) -> torch.Tensor:
        idxs = np.random.randint(0, len(self), batch_size)
        conds = [self[i]["input"].unsqueeze(0) for i in idxs]
        return torch.cat(conds, dim=0).cuda()
