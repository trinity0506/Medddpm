#!/usr/bin/env python3
"""可视化训练采样结果"""

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import os

def visualize_samples(sample_dir, output_path="visualization.png"):
    """可视化所有采样切片"""
    samples = sorted([f for f in os.listdir(sample_dir) if f.endswith('.nii.gz')])

    if not samples:
        print(f"No samples found in {sample_dir}")
        return

    n_samples = len(samples)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.flatten()

    # 选择中间层切片
    slice_idx = 32  # 64 / 2

    for i, sample_file in enumerate(samples):
        if i >= 12:
            break
        sample_path = os.path.join(sample_dir, sample_file)

        # 加载nii文件
        img = nib.load(sample_path)
        data = img.get_fdata()

        print(f"{sample_file}: shape={data.shape}, range=[{data.min():.3f}, {data.max():.3f}]")

        # 显示中间层
        axes[i].imshow(data[:, :, slice_idx], cmap='gray')
        axes[i].set_title(sample_file.replace('.nii.gz', ''), fontsize=10)
        axes[i].axis('off')

    # 隐藏多余的subplot
    for j in range(n_samples, 12):
        axes[j].axis('off')

    plt.suptitle(f'MRI Samples - Middle Slice (z={slice_idx})', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    plt.close()


def compare_samples(sample_dir, reference_dir=None):
    """比较不同步数的采样变化"""
    samples = sorted([f for f in os.listdir(sample_dir) if f.endswith('.nii.gz')])

    if len(samples) < 2:
        print("Not enough samples to compare")
        return

    # 选择几个关键步数
    indices = [0, len(samples)//2, len(samples)-1]
    steps = [samples[i] for i in indices]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    slice_idx = 32

    for i, (ax, sample_file) in enumerate(zip(axes, steps)):
        sample_path = os.path.join(sample_dir, sample_file)
        data = nib.load(sample_path).get_fdata()

        im = ax.imshow(data[:, :, slice_idx], cmap='gray', vmin=-1, vmax=1)
        ax.set_title(f'{sample_file.replace(".nii.gz", "")}', fontsize=12)
        ax.axis('off')

    plt.suptitle('Sample Evolution Across Training Steps', fontsize=14)
    plt.tight_layout()
    plt.savefig('sample_evolution.png', dpi=150, bbox_inches='tight')
    print("Saved sample evolution to sample_evolution.png")
    plt.close()


if __name__ == "__main__":
    sample_dir = "results_brats_constrained/t1"
    print(f"Visualizing samples from {sample_dir}")
    visualize_samples(sample_dir)
    compare_samples(sample_dir)