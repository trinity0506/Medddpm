#!/usr/bin/env python3

"""Quick test baseline training - 200 steps"""
from torchvision.transforms import Compose, Lambda
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.unet_brats import create_model
from med_ddpm.datasets.dataset_brats import NiftiPairImageGenerator
import torch
import os

os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"]="0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if not torch.cuda.is_available():
    print("CUDA not available!")
    exit(1)

print(f"GPU: {torch.cuda.get_device_name(0)}")

# 参数 - 较小尺寸快速测试
input_size = 64
depth_size = 64
num_channels = 32
num_res_blocks = 1
batchsize = 1
epochs = 200
save_and_sample_every = 100

transform = Compose([
    Lambda(lambda t: torch.tensor(t).float()),
    Lambda(lambda t: t.permute(3, 0, 1, 2)),
    Lambda(lambda t: t.transpose(3, 1)),
])

dataset = NiftiPairImageGenerator(
    input_folder="dataset/brats_by_modality/seg/",
    target_folder1="dataset/brats_by_modality/t1/",
    target_folder2="dataset/brats_by_modality/t1ce/",
    target_folder3="dataset/brats_by_modality/t2/",
    target_folder4="dataset/brats_by_modality/flair/",
    input_size=input_size,
    depth_size=depth_size,
    transform=transform,
    target_transform=transform,
    full_channel_mask=True
)

print(f"Dataset size: {len(dataset)}")

# in_channels = 4+4 = 8 when with_condition
in_channels = 4 + 4
out_channels = 4

model = create_model(
    input_size=input_size,
    num_channels=num_channels,
    num_res_blocks=num_res_blocks,
    in_channels=in_channels,
    out_channels=out_channels
).cuda()

diffusion = GaussianDiffusion(
    model,
    input_size=input_size,
    depth_size=depth_size,
    timesteps=250,
    loss_type='l1',
    with_condition=True,
    channels=out_channels
).cuda()

trainer = Trainer(
    diffusion,
    dataset,
    input_size=input_size,
    depth_size=depth_size,
    train_batch_size=batchsize,
    train_lr=1e-5,
    train_num_steps=epochs,
    gradient_accumulate_every=2,
    ema_decay=0.995,
    fp16=False,
    save_and_sample_every=save_and_sample_every,
    results_folder='./results_brats_baseline',
    with_condition=True
)

print("Starting training (200 steps)...")
trainer.train()
print("Training completed!")