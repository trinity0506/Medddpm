
#-*- coding:utf-8 -*-
# + Baseline training with DDP support for multi-GPU training
import os
import sys
import argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# DDP 初始化 - 在 argparse 之前处理 --local-rank 参数
def setup_ddp():
    """通过环境变量检测是否使用分布式启动"""
    local_rank = None

    # 检查命令行参数中的 --local-rank
    filtered_args = []
    for arg in sys.argv:
        if arg.startswith("--local-rank="):
            local_rank = arg.split("=")[1]
        elif arg.startswith("--local-rank"):
            # 处理 --local-rank X 格式
            continue
        else:
            filtered_args.append(arg)

    if local_rank is None:
        local_rank = os.environ.get("LOCAL_RANK", None)

    if local_rank is not None:
        local_rank = int(local_rank)
        world_size = int(os.environ.get("WORLD_SIZE", 3))
        # 恢复过滤后的参数
        sys.argv = filtered_args
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=local_rank, world_size=world_size)
        return local_rank, world_size
    return None, None

def cleanup_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

# 在 import 其他模块之前设置 DDP
rank, world_size = setup_ddp()
is_ddp = rank is not None

if is_ddp:
    print(f"[DDP] Rank {rank}/{world_size} initialized")
    # 使用 GPU 5,6,7: rank 0->5, rank 1->6, rank 2->7
    gpu_ids = [5, 6, 7]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[rank])
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = "5,6,7"  # 567

from torchvision.transforms import Compose, Lambda
from diffusion_model.trainer_brats import GaussianDiffusion, Trainer
from diffusion_model.unet_brats import create_model
from med_ddpm.datasets.dataset_brats import NiftiPairImageGenerator
import torch

parser = argparse.ArgumentParser()
parser.add_argument('-i', '--seg_folder', type=str, default="./dataset/brats_by_modality/seg/")
parser.add_argument('-t1', '--t1_folder', type=str, default="./dataset/brats_by_modality/t1/")
parser.add_argument('-t2', '--t1ce_folder', type=str, default="./dataset/brats_by_modality/t1ce/")
parser.add_argument('-t3', '--t2_folder', type=str, default="./dataset/brats_by_modality/t2/")
parser.add_argument('-t4', '--flair_folder', type=str, default="./dataset/brats_by_modality/flair/")
parser.add_argument('--input_size', type=int, default=128)
parser.add_argument('--depth_size', type=int, default=96)
parser.add_argument('--num_channels', type=int, default=32)
parser.add_argument('--num_res_blocks', type=int, default=1)
parser.add_argument('--channel_mult', type=str, default="1,1,2,3,4")
parser.add_argument('--batchsize', type=int, default=1)
parser.add_argument('--epochs', type=int, default=150000)
parser.add_argument('--timesteps', type=int, default=250)
parser.add_argument('--save_and_sample_every', type=int, default=1000)
parser.add_argument('--with_condition', action='store_true', default=True)
parser.add_argument('-r', '--resume_weight', type=str, default="")
parser.add_argument('--resume', type=int, default=0,
    help='Resume from step (e.g., 5000 for model-5.pt)')
args = parser.parse_args()

seg_folder = args.seg_folder
t1_folder = args.t1_folder
t1ce_folder = args.t1ce_folder
t2_folder = args.t2_folder
flair_folder = args.flair_folder
input_size = args.input_size
depth_size = args.depth_size
num_channels = args.num_channels
num_res_blocks = args.num_res_blocks
save_and_sample_every = args.save_and_sample_every
with_condition = args.with_condition

# transform
transform = Compose([
    Lambda(lambda t: torch.tensor(t).float()),
    Lambda(lambda t: t.permute(3, 0, 1, 2)),
    Lambda(lambda t: t.transpose(3, 1)),
])

input_transform = transform

# Dataset
dataset = NiftiPairImageGenerator(
    seg_folder,
    t1_folder,
    t1ce_folder,
    t2_folder,
    flair_folder,
    input_size=input_size,
    depth_size=depth_size,
    transform=input_transform if with_condition else transform,
    target_transform=transform,
    full_channel_mask=True
)

in_channels = 4 + 4  # seg (4) + target (4)
out_channels = 4

# Model - 先创建模型，不包装 DDP
model = create_model(
    input_size, num_channels, num_res_blocks,
    in_channels=in_channels, out_channels=out_channels,
    channel_mult=args.channel_mult
).cuda()

# Diffusion - 创建 diffusion（内部会保存 denoise_fn）
diffusion = GaussianDiffusion(
    model,  # 不在这里使用 DDP
    input_size=input_size,
    depth_size=depth_size,
    timesteps=args.timesteps,
    loss_type='l1',
    with_condition=with_condition,
    channels=out_channels
).cuda()

# DDP 包装应该在 Trainer 中处理，或者在 diffusion 创建后包装 denoise_fn
if is_ddp:
    diffusion.denoise_fn = DDP(diffusion.denoise_fn, device_ids=[rank])

print(f"[INFO] Training config: timesteps={args.timesteps}, epochs={args.epochs}")

# Trainer
trainer = Trainer(
    diffusion,
    dataset,
    input_size=input_size,
    depth_size=depth_size,
    train_batch_size=1,  # 每张卡 batch size = 1, 总 effective batch = 3
    train_lr=1e-5,
    train_num_steps=args.epochs,
    gradient_accumulate_every=2,
    ema_decay=0.995,
    fp16=False,
    save_and_sample_every=save_and_sample_every,
    results_folder='./results_brats',
    with_condition=with_condition,
    is_ddp=is_ddp,
    rank=rank
)

# 续训
if args.resume > 0:
    milestone = args.resume // save_and_sample_every
    trainer.load(milestone)
    print(f"[OK] Resumed from step {trainer.step}")

# 只在 rank 0 打印信息
if not is_ddp or rank == 0:
    print(f"Starting training with DDP={is_ddp}, world_size={world_size if is_ddp else 1}")

trainer.train()

if is_ddp:
    cleanup_ddp()