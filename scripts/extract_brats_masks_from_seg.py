#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create whole-brain and tumor masks from BraTS seg labels.

Input seg labels are typically in {0,1,2,4}.
- brain mask: seg > 0
- tumor mask: seg in {1,2,4} (or 3 if present)
"""

import argparse
import glob
import os

import nibabel as nib
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seg_dir", type=str, default="/data06/xiwenyu/med-ddpm/dataset/brats_by_modality/seg")
    parser.add_argument("--out_brain_dir", type=str, default="/data06/xiwenyu/med-ddpm/dataset/brats_by_modality/brain_mask")
    parser.add_argument("--out_tumor_dir", type=str, default="/data06/xiwenyu/med-ddpm/dataset/brats_by_modality/tumor_mask")
    args = parser.parse_args()

    os.makedirs(args.out_brain_dir, exist_ok=True)
    os.makedirs(args.out_tumor_dir, exist_ok=True)

    seg_files = sorted(glob.glob(os.path.join(args.seg_dir, "*.nii")) + glob.glob(os.path.join(args.seg_dir, "*.nii.gz")))
    if not seg_files:
        raise RuntimeError(f"No seg files found in {args.seg_dir}")

    for i, seg_path in enumerate(seg_files, start=1):
        seg_nii = nib.load(seg_path)
        seg = seg_nii.get_fdata().astype(np.int16)
        brain = (seg > 0).astype(np.uint8)
        tumor = ((seg == 1) | (seg == 2) | (seg == 3) | (seg == 4)).astype(np.uint8)

        name = os.path.basename(seg_path)
        brain_path = os.path.join(args.out_brain_dir, name)
        tumor_path = os.path.join(args.out_tumor_dir, name)

        nib.save(nib.Nifti1Image(brain, seg_nii.affine, seg_nii.header), brain_path)
        nib.save(nib.Nifti1Image(tumor, seg_nii.affine, seg_nii.header), tumor_path)

        if i <= 3 or i % 100 == 0:
            print(f"[{i}/{len(seg_files)}] {name}")

    print(f"[DONE] brain masks -> {args.out_brain_dir}")
    print(f"[DONE] tumor masks -> {args.out_tumor_dir}")


if __name__ == "__main__":
    main()
