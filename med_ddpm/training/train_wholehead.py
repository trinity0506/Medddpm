#-*- coding:utf-8 -*-
# train_wholehead.py - Whole-head MRI训练 (T1+T2双模态)
# 使用DDP多卡训练，支持物理先验损失

import os
import sys
import argparse
import re
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

# DDP 初始化
def setup_ddp():
    local_rank = None
    filtered_args = []
    for arg in sys.argv:
        if arg.startswith("--local-rank="):
            local_rank = arg.split("=")[1]
        elif arg.startswith("--local_rank="):
            local_rank = arg.split("=")[1]
        elif arg.startswith("--local-rank") and len(arg.split()) > 1:
            local_rank = arg.split()[1]
        else:
            filtered_args.append(arg)

    sys.argv = filtered_args

    if local_rank is None:
        local_rank = os.environ.get("LOCAL_RANK", None)

    if local_rank is not None:
        local_rank = int(local_rank)
        world_size = int(os.environ.get("WORLD_SIZE", 3))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=local_rank, world_size=world_size)
        return local_rank, world_size
    return None, None

def cleanup_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

rank, world_size = setup_ddp()
is_ddp = rank is not None

if is_ddp:
    print(f"[DDP] Rank {rank}/{world_size} initialized")
    gpu_ids = [5, 6, 7]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[rank])
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = "6"  # 使用GPU 6单卡

import torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"  # 限制CPU线程，避免CPU满载

# 限制PyTorch线程数
torch.set_num_threads(2)

from torchvision.transforms import Compose, Lambda
from diffusion_model.trainer import GaussianDiffusion, Trainer
from diffusion_model.unet_brats import create_model
from med_ddpm.datasets.dataset_ixi import NiftiWholeHeadDualModality, NiftiWholeHeadAutoMaskDataset

DEFAULT_IXI_MASK_FOLDER = "/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer_mni_test_v8_smooth16"

# ========== 参数解析 ==========
parser = argparse.ArgumentParser()

# 数据路径
parser.add_argument('--t1_folder', type=str,
    default="./dataset/ixi/", help="T1模态目录")
parser.add_argument('--t2_folder', type=str,
    default="./dataset/ixi/", help="T2模态目录")
parser.add_argument(
    '--ixi_mask_folder',
    type=str,
    default=DEFAULT_IXI_MASK_FOLDER,
    help="Precomputed whole-head mask folder for IXI (v8 recommended)",
)

# 训练模式
parser.add_argument('--mode', type=str, default='dual',
    choices=['single', 'dual'],
    help="single=T1单模态, dual=T1+T2双模态")

# 模型参数
parser.add_argument('--input_size', type=int, default=128)
parser.add_argument('--depth_size', type=int, default=128)
parser.add_argument('--num_channels', type=int, default=32)
parser.add_argument('--num_res_blocks', type=int, default=1)
parser.add_argument('--channel_mult', type=str, default="1,1,2,3,4")

# 训练参数
parser.add_argument('--batchsize', type=int, default=1)
parser.add_argument('--num_workers', type=int, default=0, help="DataLoader workers (0 to avoid CPU overflow)")
parser.add_argument('--epochs', type=int, default=150000)
parser.add_argument('--timesteps', type=int, default=250)
parser.add_argument('--save_and_sample_every', type=int, default=1000)
parser.add_argument('--train_lr', type=float, default=1e-5)
parser.add_argument(
    '--loss_type',
    type=str,
    default='l1',
    choices=('l1', 'l2'),
    help="Diffusion reconstruction loss on noise / x0 branch (GaussianDiffusion)",
)
parser.add_argument('--ema_decay', type=float, default=0.995, help="EMA beta (higher = smoother shadow weights)")
parser.add_argument('--ema_update_every', type=int, default=10, help="Run EMA update every N optimizer steps")
parser.add_argument('--ema_start_step', type=int, default=2000, help="Before this global step, EMA tracks raw weights")
parser.add_argument(
    '--results_folder',
    type=str,
    default='./results_wholehead',
    help="Checkpoints and milestone samples directory",
)

# 物理损失
parser.add_argument('--lambda_mass', type=float, default=0.01)

# 分割类别
parser.add_argument('--num_classes', type=int, default=2,
    help="分割类别数: 背景/脑部")

# 续训
parser.add_argument('-r', '--resume', type=int, default=0, help="Global step to resume from (e.g. 137000)")
parser.add_argument(
    '--resume_auto',
    action='store_true',
    help="Ignore --resume: load latest model-*.pt in --results_folder (milestone * save_and_sample_every)",
)

args = parser.parse_args()


def _latest_resume_step(results_folder: str, save_every: int) -> int:
    folder = Path(results_folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"results_folder not found: {results_folder}")
    best_m = -1
    for p in folder.glob("model-*.pt"):
        m = re.match(r"^model-(\d+)\.pt$", p.name)
        if m:
            best_m = max(best_m, int(m.group(1)))
    if best_m < 0:
        raise FileNotFoundError(f"No model-*.pt in {folder}")
    return best_m * save_every


if args.resume_auto:
    args.resume = _latest_resume_step(args.results_folder, args.save_and_sample_every)
    if not is_ddp or rank == 0:
        print(f"[INFO] --resume_auto: resume global step = {args.resume}")
if not args.ixi_mask_folder or not os.path.isdir(args.ixi_mask_folder):
    raise FileNotFoundError(
        f"IXI mask folder is required and must exist: {args.ixi_mask_folder}\n"
        f"Expected default: {DEFAULT_IXI_MASK_FOLDER}"
    )

# ========== 配置 ==========
input_size = args.input_size
depth_size = args.depth_size
num_classes = args.num_classes

print(f"[INFO] Whole-head training config:")
print(f"  - Mode: {args.mode}")
print(f"  - Input size: {input_size}x{input_size}x{depth_size}")
print(f"  - Num classes: {num_classes}")
print(f"  - Lambda mass: {args.lambda_mass}")
print(f"  - IXI mask folder: {args.ixi_mask_folder}")
print(
    f"  - train_lr={args.train_lr} loss_type={args.loss_type} "
    f"ema_decay={args.ema_decay} ema_update_every={args.ema_update_every} ema_start_step={args.ema_start_step}"
)
print(f"  - results_folder={args.results_folder}")

# ========== Transform ==========
# 移除transform，让dataset内部处理
transform = None
target_transform = None

# ========== 数据集 ==========
# 使用transform=None，让dataset内部处理转换
if args.mode == 'single':
    # 单模态训练 (T1 only)
    dataset = NiftiWholeHeadAutoMaskDataset(
        t1_folder=args.t1_folder,
        t2_folder=None,
        input_size=input_size,
        depth_size=depth_size,
        transform=None,
        target_transform=None,
        num_classes=num_classes,
        output_modality='t1',
        mask_folder=args.ixi_mask_folder
    )
    in_channels = num_classes + 1  # mask + MRI
    out_channels = 1  # 单通道输出 (T1)
else:
    # 双模态训练 (T1 + T2)
    dataset = NiftiWholeHeadDualModality(
        t1_folder=args.t1_folder,
        t2_folder=args.t2_folder,
        input_size=input_size,
        depth_size=depth_size,
        transform=None,
        target_transform=None,
        num_classes=num_classes,
        mask_folder=args.ixi_mask_folder
    )
    out_channels = 2  # 双通道输出 (T1+T2)
    # in_channels = num_classes (mask one-hot) + out_channels (noisy target channels)
    in_channels = num_classes + out_channels  # 2 + 2 = 4 channels

print(f"[INFO] Dataset size: {len(dataset)}")
print(f"[INFO] in_channels={in_channels}, out_channels={out_channels}")
try:
    _sample = dataset[0]
    _cond = _sample["input"]
    _target = _sample["target"]
    print(
        f"[DATA CHECK] cond shape={tuple(_cond.shape)} range=[{_cond.min().item():.3f}, {_cond.max().item():.3f}] "
        f"target shape={tuple(_target.shape)} range=[{_target.min().item():.3f}, {_target.max().item():.3f}]"
    )
except Exception as _e:
    print(f"[DATA CHECK] skipped due to: {_e}")

# ========== 模型 ==========
model = create_model(
    input_size=input_size,
    num_channels=args.num_channels,
    num_res_blocks=args.num_res_blocks,
    in_channels=in_channels,
    out_channels=out_channels,
    channel_mult=args.channel_mult
).cuda()

# ========== Diffusion ==========
diffusion = GaussianDiffusion(
    model,
    channels=out_channels,
    input_size=input_size,
    depth_size=depth_size,
    timesteps=args.timesteps,
    loss_type=args.loss_type,
    lambda_mass=args.lambda_mass,
    with_condition=True,  # 改为True
    conditional=True,      # 添加这个
).cuda()

if is_ddp:
    diffusion.denoise_fn = DDP(diffusion.denoise_fn, device_ids=[rank])

# ========== Trainer ==========
trainer = Trainer(
    diffusion_model=diffusion,
    dataset=dataset,
    train_batch_size=args.batchsize,
    train_lr=args.train_lr,
    train_num_steps=args.epochs,
    save_and_sample_every=args.save_and_sample_every,
    results_folder=args.results_folder,
    with_condition=True,
    fp16=False,
    input_size=input_size,
    depth_size=depth_size,
    is_ddp=is_ddp,
    rank=rank,
    ema_decay=args.ema_decay,
    update_ema_every=args.ema_update_every,
    step_start_ema=args.ema_start_step,
)

# ========== 续训 ==========
if args.resume > 0:
    milestone = args.resume // args.save_and_sample_every
    trainer.load(milestone)
    print(f"[OK] Resumed from step {trainer.step}")

if not is_ddp or rank == 0:
    print(f"Starting whole-head training: mode={args.mode}, DDP={is_ddp}")

trainer.train()

if is_ddp:
    cleanup_ddp()

# ========== 使用示例 ==========
# 双模态训练 (T1+T2):
# python train_wholehead.py --mode dual --t1_folder ./dataset/ixi/ --t2_folder ./dataset/ixi/

# 单模态训练 (T1):
# python train_wholehead.py --mode single --t1_folder ./dataset/ixi/

# DDP启动:
# CUDA_VISIBLE_DEVICES=5,6,7 python -m torch.distributed.launch --nproc_per_node=3 train_wholehead.py --mode dual ...