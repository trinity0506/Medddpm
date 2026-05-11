# preset.py
from med_ddpm.datasets.dataset_brats import NiftiPairImageGenerator

dataset = NiftiPairImageGenerator(
    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/seg/",
    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1/",
    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1ce/",
    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t2/",
    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/flair/",
    input_size=128,
    depth_size=128,
)

print(f"数据集大小: {len(dataset)}")

print("正在验证数据集，过滤损坏样本...")
valid_indices = []
for i in range(len(dataset)):
    try:
        _ = dataset[i]
        valid_indices.append(i)
        if (i + 1) % 50 == 0:
            print(f"  已检查 {i + 1}/{len(dataset)} 个样本...")
    except Exception as e:
        print(f"  跳过损坏样本 {i}: {e}")

print(f"\n验证完成!")
print(f"有效样本数: {len(valid_indices)}/{len(dataset)}")
print(f"损坏样本数: {len(dataset) - len(valid_indices)}")
