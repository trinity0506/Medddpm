
# -*- coding:utf-8 -*-
# train_brats_constrained.py
import inspect
from diffusion_model.trainer_brats_constrained import GaussianDiffusion        # ✅ 正确来源
from diffusion_model.trainer_brats_constrained import Trainer      # ✅ 约束版Trainer
print(inspect.getfile(Trainer))
print(inspect.signature(Trainer.__init__))
from diffusion_model.unet_brats import create_model
from med_ddpm.datasets.dataset_brats import NiftiImageGenerator, NiftiPairImageGenerator
import argparse
import torch
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "6"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    device = torch.device('cuda')
    print(f"[OK] Using GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device('cpu')
    print("[WARNING] CUDA not available, using CPU")

# ── 参数解析 ────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('-i',   '--seg_folder',   type=str, default='./dataset/brats_by_modality/seg/')
parser.add_argument('-t1',  '--t1_folder',    type=str, default='./dataset/brats_by_modality/t1/')
parser.add_argument('-t2',  '--t1ce_folder',  type=str, default='./dataset/brats_by_modality/t1ce/')
parser.add_argument('-t3',  '--t2_folder',    type=str, default='./dataset/brats_by_modality/t2/')
parser.add_argument('-t4',  '--flair_folder', type=str, default='./dataset/brats_by_modality/flair/')
parser.add_argument('--input_size',           type=int, default=128,
    help='MRI 切片尺寸，与baseline一致')
parser.add_argument('--depth_size',           type=int, default=96,
    help='MRI 深度尺寸，与baseline一致')
parser.add_argument('--num_channels',         type=int, default=32)
parser.add_argument('--num_res_blocks',       type=int, default=1)
parser.add_argument('--channel_mult',         type=str, default="1,1,2,3,4")
parser.add_argument('--batchsize',            type=int, default=1)
parser.add_argument('--epochs',               type=int, default=100000)
parser.add_argument('--timesteps',            type=int, default=250)
parser.add_argument('--save_and_sample_every',type=int, default=1000,
    help='采样保存间隔，默认1000（设为很大可跳过采样）')
parser.add_argument('--fp16',                 action='store_true', default=False,
    help='启用混合精度训练，减少显存占用')
parser.add_argument('--with_condition',       action='store_true', default=True)
parser.add_argument('-r', '--resume',  type=str, default='')
parser.add_argument('--resume_step',  type=int, default=0,
    help='续训从第几步开始')
parser.add_argument('--train_lr',             type=float, default=1e-5)
# 物理损失权重（建议使用0.01以避免压制扩散损失）
parser.add_argument('--lambda_mass',          type=float, default=0.01)
args = parser.parse_args()

# ── 模型构建 ────────────────────────────────────────────────────
input_size   = args.input_size
depth_size   = args.depth_size
with_condition = args.with_condition

# 确保 with_condition 为 True（因为是四模态）

# in_channels: 4模态输入(seg) + 4模态输出(t1/t1ce/t2/flair) = 8
in_channels  = 8 if with_condition else 1
out_channels = 4

model = create_model(
    input_size      = input_size,
    num_channels    = args.num_channels,
    num_res_blocks  = args.num_res_blocks,
    in_channels     = in_channels,
    out_channels    = out_channels,
    channel_mult   = args.channel_mult,
).to(device)

# ── GaussianDiffusion 构建 ──────────────────────────────────────
# ✅ 使用 trainer_brats.py 中 GaussianDiffusion 的真实参数名
diffusion = GaussianDiffusion(
    model,
    channels       = out_channels,
    input_size    = input_size,
    depth_size    = depth_size,
    timesteps     = args.timesteps,
    loss_type     = 'l1',
    lambda_mass   = args.lambda_mass,
    with_condition = with_condition,
).to(device)

# ── 断点续训 ────────────────────────────────────────────────────
# (resume 逻辑在 Trainer 创建后执行，见下文)

# ── 数据集 ──────────────────────────────────────────────────────
from torchvision.transforms import Compose, Lambda

# 与baseline一致的数据变换: (H,W,D,C) -> (C,D,H,W)
transform = Compose([
    Lambda(lambda t: torch.tensor(t).float() if not isinstance(t, torch.Tensor) else t),
    Lambda(lambda t: t.permute(3, 0, 1, 2)),  # (H,W,D,C) -> (C,H,W,D)
    Lambda(lambda t: t.transpose(3, 1)),        # (C,H,W,D) -> (C,D,H,W)
    Lambda(lambda t: (t * 2) - 1),             # scale to [-1, 1]
])

if with_condition:
    dataset = NiftiPairImageGenerator(
        input_folder=args.seg_folder,
        target_folder1=args.t1_folder,
        target_folder2=args.t1ce_folder,
        target_folder3=args.t2_folder,
        target_folder4=args.flair_folder,
        input_size=input_size,
        depth_size=depth_size,
        transform=transform,
        target_transform=transform,
        full_channel_mask=True
    )
else:
    dataset = NiftiImageGenerator(
        args.seg_folder,
        input_size = input_size,
        depth_size = depth_size,
        transform  = transform,
    )

# ── Trainer 构建并训练 ───────────────────────────────────────────
trainer = Trainer(
    diffusion_model       = diffusion,
    dataset               = dataset,
    train_batch_size      = args.batchsize,
    train_lr              = args.train_lr,
    train_num_steps       = args.epochs,
    save_and_sample_every = args.save_and_sample_every,
    results_folder        = './results_brats_constrained',
    with_condition        = True,
    lambda_mass           = args.lambda_mass,
    fp16                  = args.fp16,
    input_size            = input_size,
    depth_size            = depth_size,
)

# ── 断点续训（从 checkpoint 恢复）─────────────────────────────────
if args.resume_step > 0:
    milestone = args.resume_step // args.save_and_sample_every
    trainer.load(milestone)
    print(f"[OK] Resumed from step {trainer.step}")
else:
    print(f"[START] Starting new training, {args.epochs} steps")

trainer.train()

### 新训练:
### python train_brats_constrained.py   --seg_folder   "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/seg"   --t1_folder    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1"   --t1ce_folder  "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1ce"   --t2_folder    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t2"   --flair_folder "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/flair"   --input_size 192   --depth_size 144   --batchsize 1   --epochs 100000   --save_and_sample_every 1000   --lambda_mass 0.05   --with_condition

### 断点续训（从 checkpoint 恢复）:
### python train_brats_constrained.py   --seg_folder   "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/seg"   --t1_folder    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1"   --t1ce_folder  "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t1ce"   --t2_folder    "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/t2"   --flair_folder "D:/study/Projects/Projects/med-ddpm/dataset/brats_by_modality/flair"   --input_size 192   --depth_size 144   --batchsize 1   --epochs 100000   --save_and_sample_every 1000   --lambda_mass 0.05   --with_condition   --resume   "./results_brats_constrained/model/model-10.pt"