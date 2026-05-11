#!/usr/bin/env python3
"""可视化对比baseline和constrained模型的采样结果"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import os

def visualize_comparison(baseline_dir, constrained_dir, output_path="comparison.png"):
    """对比两个模型的采样切片"""
    baseline_samples = sorted([f for f in os.listdir(baseline_dir) if f.endswith('.nii.gz')])
    constrained_samples = sorted([f for f in os.listdir(constrained_dir) if f.endswith('.nii.gz')])

    if not baseline_samples:
        print(f"No baseline samples found in {baseline_dir}")
        return
    if not constrained_samples:
        print(f"No constrained samples found in {constrained_dir}")
        return

    # 使用第一个样本进行对比
    baseline_file = os.path.join(baseline_dir, baseline_samples[0])
    constrained_file = os.path.join(constrained_dir, constrained_samples[0])

    baseline_img = nib.load(baseline_file)
    constrained_img = nib.load(constrained_file)

    baseline_data = baseline_img.get_fdata()
    constrained_data = constrained_img.get_fdata()

    print(f"Baseline shape: {baseline_data.shape}, range: [{baseline_data.min():.3f}, {baseline_data.max():.3f}]")
    print(f"Constrained shape: {constrained_data.shape}, range: [{constrained_data.min():.3f}, {constrained_data.max():.3f}]")

    # 选择中间层切片
    slice_idx = 32  # 64 / 2

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Baseline
    axes[0, 0].imshow(baseline_data[:, :, slice_idx], cmap='gray')
    axes[0, 0].set_title(f'Baseline - Axial (z={slice_idx})', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(baseline_data[:, slice_idx, :], cmap='gray')
    axes[0, 1].set_title(f'Baseline - Coronal', fontsize=12)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(baseline_data[slice_idx, :, :], cmap='gray')
    axes[0, 2].set_title(f'Baseline - Sagittal', fontsize=12)
    axes[0, 2].axis('off')

    # Constrained
    axes[1, 0].imshow(constrained_data[:, :, slice_idx], cmap='gray')
    axes[1, 0].set_title(f'Constrained - Axial (z={slice_idx})', fontsize=12)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(constrained_data[:, slice_idx, :], cmap='gray')
    axes[1, 1].set_title(f'Constrained - Coronal', fontsize=12)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(constrained_data[slice_idx, :, :], cmap='gray')
    axes[1, 2].set_title(f'Constrained - Sagittal', fontsize=12)
    axes[1, 2].axis('off')

    plt.suptitle('Baseline vs Constrained Model Sampling Comparison', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved comparison to {output_path}")
    plt.close()


if __name__ == "__main__":
    baseline_dir = "results_brats_baseline/t1"
    constrained_dir = "results_brats_constrained/t1"
    print("Comparing baseline and constrained models...")
    visualize_comparison(baseline_dir, constrained_dir)