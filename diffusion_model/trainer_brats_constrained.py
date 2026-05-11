#-*- coding:utf-8 -*-
#
# Original code is here: https://github.com/lucidrains/denoising-diffusion-pytorch
#

import math
import copy
import torch
from torch import nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
from torch.utils import data
from pathlib import Path
from torch.optim import Adam
from torchvision import transforms, utils
import torch.nn.functional as F
import nibabel as nib
from utils.physics_loss import PhysicsAnatomyLoss
from voxelmorph_reg.registration_net import VoxelMorphCVPR2018
from PIL import Image
import numpy as np
from tqdm import tqdm
from einops import rearrange
from torch.utils.tensorboard import SummaryWriter

from diffusion_model.repo_paths import REFERENCE_BRATS_NII
import datetime
import time
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
from torch.cuda import amp
from torch.utils.data import DataLoader, DistributedSampler
warnings.filterwarnings("ignore", category=UserWarning)




def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def cycle(dl):
    while True:
        for data in dl:
            yield data

def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr

def loss_backwards(fp16, loss, optimizer, **kwargs):
    if fp16:
        with amp.scale_loss(loss, optimizer) as scaled_loss:
            scaled_loss.backward(**kwargs)
    else:
        loss.backward(**kwargs)

# small helper modules

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1. - self.beta) * new

# gaussian diffusion trainer class

def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))

def noise_like(shape, device, repeat=False):
    repeat_noise = lambda: torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    noise = lambda: torch.randn(shape, device=device)
    return repeat_noise() if repeat else noise()

def cosine_beta_schedule(timesteps, s = 0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min = 0, a_max = 0.999)


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,
        *,
        input_size,
        depth_size,
        channels = 1,
        timesteps = 250,
        loss_type = 'l1',
        betas = None,
        with_condition = False,
        apply_bce = False,
        lambda_bce = 0.0,
        lambda_mass = 0.05,
    ):
        super().__init__()
        self.channels = channels
        self.input_size = input_size
        self.depth_size = depth_size
        self.denoise_fn = denoise_fn
        self.with_condition = with_condition
        self.apply_bce = apply_bce
        self.lambda_bce = lambda_bce

        # 物理损失参数
        self.lambda_mass = lambda_mass

        if exists(betas):
            betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas
        else:
            betas = cosine_beta_schedule(timesteps)

        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.loss_type = loss_type

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))
        self.register_buffer('log_one_minus_alphas_cumprod', to_torch(np.log(1. - alphas_cumprod)))
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        # above: equal to 1. / (1. / (1 - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef3', to_torch(
            1. - (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

        # 物理损失模块（仅保留 Neo-Hookean Mass Effect）
        self.physics_loss = PhysicsAnatomyLoss(
            mu            = 0.72,
            nu            = 0.45,
            fold_penalty  = 100.0,
            lambda_mass   = lambda_mass,
        ).cuda()

    def q_mean_variance(self, x_start, t, c=None):
        x_hat = 0
        mean = extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + x_hat
        variance = extract(1. - self.alphas_cumprod, t, x_start.shape)
        log_variance = extract(self.log_one_minus_alphas_cumprod, t, x_start.shape)
        return mean, variance, log_variance

    def predict_start_from_noise(self, x_t, t, noise, c=None):
        x_hat = 0.
        return (
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise -
            extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_hat
        )

    def q_posterior(self, x_start, x_t, t, c=None):
        x_hat = 0.
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            extract(self.posterior_mean_coef2, t, x_t.shape) * x_t +
            extract(self.posterior_mean_coef3, t, x_t.shape) * x_hat
        )
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(self, x, t, clip_denoised: bool, c = None):
        if self.with_condition:
            x_recon = self.predict_start_from_noise(x, t=t, noise=self.denoise_fn(torch.cat([x, c], 1), t))
        else:
            x_recon = self.predict_start_from_noise(x, t=t, noise=self.denoise_fn(x, t))

        if clip_denoised:
            x_recon.clamp_(-1., 1.)

        model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_start=x_recon, x_t=x, t=t, c=c)
        return model_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, x, t, condition_tensors=None, clip_denoised=True, repeat_noise=False):
        b, *_, device = *x.shape, x.device
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, c=condition_tensors, clip_denoised=clip_denoised)
        noise = noise_like(x.shape, device, repeat_noise)
        # no noise when t == 0
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, condition_tensors = None):
        device = self.betas.device

        b = shape[0]
        img = torch.randn(shape, device=device)

        for i in tqdm(reversed(range(0, self.num_timesteps)), desc='sampling loop time step', total=self.num_timesteps):
            if self.with_condition:
                t = torch.full((b,), i, device=device, dtype=torch.long)
                img = self.p_sample(img, t, condition_tensors=condition_tensors)
            else:
                img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long))

        return img

    @torch.no_grad()
    def sample(self, batch_size = 2, condition_tensors = None):
        input_size = self.input_size
        depth_size = self.depth_size
        channels = self.channels

        return self.p_sample_loop((batch_size, channels, depth_size, input_size, input_size), condition_tensors = condition_tensors)

    @torch.no_grad()
    def interpolate(self, x1, x2, t = None, lam = 0.5):
        b, *_, device = *x1.shape, x1.device
        t = default(t, self.num_timesteps - 1)

        assert x1.shape == x2.shape

        t_batched = torch.stack([torch.tensor(t, device=device)] * b)
        xt1, xt2 = map(lambda x: self.q_sample(x, t=t_batched), (x1, x2))

        img = (1 - lam) * xt1 + lam * xt2
        for i in tqdm(reversed(range(0, t)), desc='interpolation sample time step', total=t):
            img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long))
        return img

    def q_sample(self, x_start, t, noise=None, c=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_hat = 0.
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise + x_hat
        )

    def p_losses(self, x_start, t, condition_tensors=None, noise=None):
        b, c, h, w, d = x_start.shape          # ← 保持原始维度顺序不变
        noise = default(noise, lambda: torch.randn_like(x_start))

        if self.with_condition:
            x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
            x_recon = self.denoise_fn(torch.cat([x_noisy, condition_tensors], 1), t)
        else:
            x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
            x_recon = self.denoise_fn(x_noisy, t)

        if self.loss_type == 'l1':
            loss_diff = (noise - x_recon).abs().mean()
        elif self.loss_type == 'l2':
            loss_diff = F.mse_loss(x_recon, noise)
        else:
            raise NotImplementedError()

        # Mass Effect 损失（占位为0，由 Trainer 在后续步骤中计算）
        loss_mass = torch.tensor(0.0, device=x_start.device)

        total_loss = loss_diff + self.lambda_mass * loss_mass

        return total_loss, loss_diff, loss_mass

    def forward(self, x, condition_tensors=None, *args, **kwargs):
        b, c, h, w, d = x.shape                # ← 同样保持原始维度顺序
        device = x.device
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, t, condition_tensors=condition_tensors, *args, **kwargs)


# trainer class

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        ema_decay=0.995,
        input_size=128,
        depth_size=128,
        train_batch_size=1,
        train_lr=2e-6,
        train_num_steps=100000,
        gradient_accumulate_every=2,
        fp16=False,
        step_start_ema=2000,
        update_ema_every=10,
        save_and_sample_every=1000,
        results_folder='./results',
        with_condition=False,
        lambda_mass=0.05,
        device=None,
        is_ddp=False,
        rank=0,
    ):
        super().__init__()

        # ── DDP 支持 ───────────────────────────────────────
        self.is_ddp = is_ddp
        self.rank = rank

        # ── 设备 ──────────────────────────────────────────
        self.device = device if device is not None else (
            torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        )

        # ── 物理损失权重 ───────────────────────────────────
        self.lambda_mass = lambda_mass

        # ── 主模型 ────────────────────────────────────────
        self.model = diffusion_model
        self.model.lambda_mass = self.lambda_mass

        # ── EMA 模型 ──────────────────────────────────────
        self.ema_model = copy.deepcopy(self.model)
        self.ema_model.lambda_mass = self.lambda_mass

        # ── 其他参数 ──────────────────────────────────────
        self.ema_decay             = ema_decay
        self.step_start_ema        = step_start_ema
        self.update_ema_every     = update_ema_every
        self.input_size           = input_size
        self.depth_size           = depth_size
        self.batch_size           = train_batch_size
        self.train_lr              = train_lr
        self.train_num_steps      = train_num_steps
        self.gradient_accumulate_every = gradient_accumulate_every
        self.save_and_sample_every = save_and_sample_every
        self.with_condition       = with_condition
        self.step                 = 0

        # ── 数据集 ───────────────────────────────────────
        self.ds = dataset
        # DDP 模式使用 DistributedSampler
        if is_ddp:
            self.sampler = DistributedSampler(self.ds, num_replicas=torch.distributed.get_world_size(), rank=rank, shuffle=True)
            self.dl = cycle(DataLoader(
                self.ds,
                batch_size  = train_batch_size,
                shuffle     = False,  # Sampler 控制 shuffle
                pin_memory  = True,
                num_workers = 0,
                sampler     = self.sampler,
            ))
        else:
            self.sampler = None
            self.dl = cycle(DataLoader(
                self.ds,
                batch_size  = train_batch_size,
                shuffle     = True,
                pin_memory  = True,
                num_workers = 0,
            ))

        # ── 优化器 ────────────────────────────────────────
        self.opt = Adam(self.model.parameters(), lr=train_lr)

        # ── 结果目录 ──────────────────────────────────────
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)

        # ── VoxelMorph 配准网络（用于 Mass Effect 损失）──────────
        self.reg_net = VoxelMorphCVPR2018(
            vol_size=(depth_size, input_size, input_size)
        ).to(self.device)
        self.reg_optimizer = torch.optim.Adam(
            self.reg_net.parameters(), lr=train_lr
        )

        # ── MNI Atlas（配准模板）────────────────────────────
        try:
            atlas_nii = nib.load('atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI.nii')
            atlas_np  = atlas_nii.get_fdata()
            atlas_tensor = torch.tensor(atlas_np, dtype=torch.float32)
            atlas_tensor = atlas_tensor.unsqueeze(0).unsqueeze(0)  # [1,1,D,H,W]
            # 调整 Atlas 大小以匹配模型输入尺寸
            print(f"[Atlas Debug] Before resize: {atlas_tensor.shape}, target size: ({depth_size}, {input_size}, {input_size})")
            atlas_tensor = torch.nn.functional.interpolate(
                atlas_tensor,
                size=(depth_size, input_size, input_size),
                mode='trilinear',
                align_corners=False
            )
            print(f"[Atlas Debug] After resize: {atlas_tensor.shape}")
            self.brain_atlas = atlas_tensor.to(self.device)
            print(f"[OK] Atlas loaded, resized shape: ({depth_size}, {input_size}, {input_size})")
        except Exception as e:
            print(f"[WARNING] Atlas load failed: {e}, using random init")
            self.brain_atlas = None

        # ── 物理损失模块（仅保留 Neo-Hookean Mass Effect）─────────
        self.physics_loss_fn = PhysicsAnatomyLoss(
            lambda_mass=self.lambda_mass,
        ).to(self.device)

        # ── EMA ───────────────────────────────────────────
        self.ema = EMA(ema_decay)

        self.fp16 = fp16
        self.scaler = torch.amp.GradScaler('cuda') if fp16 else None

        os.makedirs(f"{results_folder}/t1", exist_ok=True)
        os.makedirs(f"{results_folder}/t1ce", exist_ok=True)
        os.makedirs(f"{results_folder}/t2", exist_ok=True)
        os.makedirs(f"{results_folder}/flair", exist_ok=True)
        os.makedirs(f"{results_folder}/model", exist_ok=True)

        self.log_dir = self.create_log_dir()
        self.writer = SummaryWriter(log_dir=self.log_dir)

        self.reset_parameters()

    def create_log_dir(self):
        now = datetime.datetime.now().strftime("%y-%m-%dT%H%M%S")
        log_dir = os.path.join(".logs", now)
        os.makedirs(log_dir, exist_ok=True)
        return log_dir

    def reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def step_ema(self):
        if self.step < self.step_start_ema:
            self.reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def save(self, milestone):
        data = {
            'step': self.step,
            'model': self.model.state_dict(),
            'ema': self.ema_model.state_dict(),
            'reg_net': self.reg_net.state_dict(),
            'reg_optimizer': self.reg_optimizer.state_dict(),
            'optimizer': self.opt.state_dict(),
        }
        torch.save(data, str(self.results_folder/ f'model/model-{milestone}.pt'))

    def load(self, milestone):
        data = torch.load(str(self.results_folder/ f'model/model-{milestone}.pt'))
        self.step = data['step']
        self.model.load_state_dict(data['model'])
        self.ema_model.load_state_dict(data['ema'])
        self.reg_net.load_state_dict(data['reg_net'])
        self.reg_optimizer.load_state_dict(data['reg_optimizer'])
        self.opt.load_state_dict(data['optimizer'])

    def train(self):
        backwards = partial(loss_backwards, self.fp16)
        start_time = time.time()

        while self.step < self.train_num_steps:
            # DDP: 每个 epoch 更新 sampler 的 epoch
            if self.is_ddp and self.sampler is not None:
                self.sampler.set_epoch(self.step // self.gradient_accumulate_every)

            accumulated_loss      = []
            accumulated_loss_diff = []
            accumulated_loss_mass = []

            # ✅ zero_grad 放在梯度累积循环之前
            self.opt.zero_grad()
            self.reg_optimizer.zero_grad()

            for i in range(self.gradient_accumulate_every):
                if self.with_condition:
                    data = next(self.dl)
                    input_tensors  = data['input'].to(self.device)
                    target_tensors  = data['target'].to(self.device)

                    # 1. 标准扩散损失 (使用 autocast 进行混合精度)
                    with torch.amp.autocast('cuda', enabled=self.fp16):
                        total_loss, loss_diff, loss_mass = self.model(
                            target_tensors,
                            condition_tensors=input_tensors
                        )

                    # 2. Mass Effect 物理损失（使用 VoxelMorph + Atlas）
                    # 取 T1 通道（通道0）进行配准
                    pred_t1 = target_tensors[:, 1:2, :, :, :]  # [B, 1, D, H, W]，T1 通道

                    if self.brain_atlas is not None and self.reg_net is not None:
                        try:
                            # VoxelMorph 估计形变场：pred_t1 (moving) → brain_atlas (fixed)
                            with torch.amp.autocast('cuda', enabled=self.fp16):
                                flow, _ = self.reg_net(pred_t1, self.brain_atlas)
                                # 计算 Neo-Hookean Mass Effect 损失
                                loss_mass_effect, physics_info = self.physics_loss_fn(
                                    flow=flow,
                                    pred_x0=target_tensors,
                                    tumor_mask=input_tensors[:, :1, :, :, :],  # 分割掩膜
                                )
                            total_loss = total_loss + loss_mass_effect
                            physics_info_str = f" | Phys={loss_mass_effect.item():.4f}"
                        except Exception as e:
                            import traceback
                            physics_info_str = f" | Phys Err: {str(e)[:60]}"
                            traceback.print_exc()
                            loss_mass_effect = torch.tensor(0.0, device=self.device)
                    else:
                        physics_info_str = ""

                else:
                    data = next(self.dl).to(self.device)
                    with torch.amp.autocast('cuda', enabled=self.fp16):
                        loss = self.model(data)
                    total_loss  = loss
                    loss_diff   = loss
                    loss_mass   = torch.zeros(1)
                    physics_info_str = ""

                # ✅ 打印 (只在 rank 0)
                if not self.is_ddp or self.rank == 0:
                    print(f'Step {self.step}: '
                        f'Total={total_loss.item():.4f} | '
                        f'Diff={loss_diff.item():.4f} | '
                        f'Mass={loss_mass.item():.4f}'
                        f'{physics_info_str}')

                # 使用 GradScaler 进行混合精度反向传播
                if self.fp16 and self.scaler is not None:
                    self.scaler.scale(total_loss / self.gradient_accumulate_every).backward()
                else:
                    (total_loss / self.gradient_accumulate_every).backward()
                accumulated_loss.append(total_loss.item())
                accumulated_loss_diff.append(loss_diff.item())
                accumulated_loss_mass.append(loss_mass.item())

            # 梯度裁剪 + step (使用 GradScaler 处理 fp16)
            params = list(self.model.parameters()) + list(self.reg_net.parameters())
            if self.fp16 and self.scaler is not None:
                self.scaler.unscale_(self.opt)
                self.scaler.unscale_(self.reg_optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            if self.fp16 and self.scaler is not None:
                self.scaler.step(self.opt)
                self.scaler.step(self.reg_optimizer)
                self.scaler.update()
            else:
                self.opt.step()
                self.reg_optimizer.step()

            # Record
            average_loss = np.mean(accumulated_loss)
            self.writer.add_scalar("training_loss", average_loss, self.step)
            self.writer.add_scalar("loss_diff", np.mean(accumulated_loss_diff), self.step)
            self.writer.add_scalar("loss_mass", np.mean(accumulated_loss_mass), self.step)

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            # 只在 rank 0 保存
            if (not self.is_ddp or self.rank == 0) and self.step != 0 and self.step % self.save_and_sample_every == 0:
                milestone = self.step // self.save_and_sample_every
                batches   = num_to_groups(1, self.batch_size)

                if self.with_condition:
                    all_images_list = list(map(
                        lambda n: self.ema_model.sample(
                            batch_size=n,
                            condition_tensors=self.ds.sample_conditions(batch_size=n)
                        ), batches))
                else:
                    all_images_list = list(map(
                        lambda n: self.ema_model.sample(batch_size=n), batches))

                all_images = torch.cat(all_images_list, dim=0)

                # 保存采样结果
                # 检查是否有数据集自带的参考文件
                ref_file = getattr(self.ds, "reference_file", None) or str(REFERENCE_BRATS_NII)
                try:
                    ref = nib.load(ref_file)
                except:
                    # 如果没有，使用默认affine
                    ref = nib.Nifti1Image(np.zeros((128,128,128)), np.eye(4))

                if self.with_condition:
                    # 条件模式：输出是单通道重建图像，保存到t1目录
                    sample_img = torch.squeeze(all_images[:, 0, ...]).transpose(2, 0)
                    arr = sample_img.cpu().numpy().reshape(
                        [self.input_size, self.input_size, self.depth_size]
                    )
                    nib.save(
                        nib.Nifti1Image(arr, affine=ref.affine),
                        str(self.results_folder / f't1/sample-{milestone}.nii.gz')
                    )
                else:
                    # 非条件模式：输出4通道分别是t1, t1ce, t2, flair
                    t1_images    = torch.squeeze(all_images[:, 0, ...]).transpose(2, 0)
                    t1ce_images  = torch.squeeze(all_images[:, 1, ...]).transpose(2, 0)
                    t2_images    = torch.squeeze(all_images[:, 2, ...]).transpose(2, 0)
                    flair_images = torch.squeeze(all_images[:, 3, ...]).transpose(2, 0)

                    for img, name in zip(
                        [t1_images, t1ce_images, t2_images, flair_images],
                        ['t1', 't1ce', 't2', 'flair']
                    ):
                        arr = img.cpu().numpy().reshape(
                            [self.input_size, self.input_size, self.depth_size]
                        )
                        nib.save(
                            nib.Nifti1Image(arr, affine=ref.affine),
                            str(self.results_folder / f'{name}/sample-{milestone}.nii.gz')
                        )

                self.save(milestone)

            self.step += 1

        print('training completed')
        end_time     = time.time()
        execution_time = (end_time - start_time) / 3600
        self.writer.add_hparams(
            {
                "lr":                    self.train_lr,
                "batchsize":             self.batch_size,
                "input_size":            self.input_size,
                "depth_size":            self.depth_size,
                "execution_time (hour)": execution_time
            },
            {"last_loss": average_loss}
        )
        self.writer.close()
