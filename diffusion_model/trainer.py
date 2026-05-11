#-*- coding:utf-8 -*-
#
# *Main part of the code is adopted from the following repository: https://github.com/lucidrains/denoising-diffusion-pytorch


import math
import copy
import torch
from torch import nn, einsum
import torch.nn.functional as F
from inspect import isfunction
from functools import partial
from torch.utils import data
from torch.utils.data import DataLoader, DistributedSampler
from pathlib import Path
from torch.optim import Adam
from torchvision import transforms, utils
from PIL import Image
import nibabel as nib
import numpy as np
from tqdm import tqdm
from einops import rearrange
from torch.utils.tensorboard import SummaryWriter
import datetime
import time
import os
import warnings
# baseline不涉及物理损失
# from utils.physics_loss import compute_mass_effect_loss, compute_vessel_tv_loss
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
        return old * self.beta + (1 - self.beta) * new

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
        timesteps = 1000,
        loss_type = 'l1',
        betas = None,
        with_condition = False,
        conditional = False,
        with_pairwised = False,
        apply_bce = False,
        lambda_bce = 0.0,
        objective = 'pred_noise',
        lambda_mass = 0.0,
        lambda_vessel = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.channels = channels
        self.input_size = input_size
        self.depth_size = depth_size
        self.denoise_fn = denoise_fn
        self.with_condition = with_condition or conditional
        self.with_pairwised = with_pairwised
        self.apply_bce = apply_bce
        self.lambda_bce = lambda_bce
        self.objective = objective
        self.lambda_mass = lambda_mass
        self.lambda_vessel = lambda_vessel
        # Keep backward compatibility with older code paths using self.model(...)
        self.model = denoise_fn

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
        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)
        self.register_buffer('posterior_variance', to_torch(posterior_variance))
        
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer('posterior_mean_coef1', to_torch(
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))
        self.register_buffer('posterior_mean_coef3', to_torch(
            1. - (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))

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
    def p_sample_loop(self, shape, condition_tensors = None, start_step=None, init_img=None, checkpoint_prefix=None, checkpoint_every=None):
        """
        p_sample_loop with optional resume and checkpoint support.

        Parameters:
        - start_step (int, optional): start timestep (inclusive). If provided, loop runs from start_step down to 0.
        - init_img (torch.Tensor, optional): initial image tensor to start from (shape must match `shape`). If provided, used instead of random noise.
        - checkpoint_prefix (str, optional): if provided, tensors will be saved to `{prefix}_step{t}.pt` every `checkpoint_every` steps.
        - checkpoint_every (int, optional): interval (in timesteps) to save checkpoints.
        """
        device = self.betas.device
        b = shape[0]

        # Prepare initial image
        if init_img is not None:
            img = init_img.to(device)
        else:
            img = torch.randn(shape, device=device)

        # Determine iteration range
        if start_step is None:
            iter_range = reversed(range(0, self.num_timesteps))
            total_iters = self.num_timesteps
        else:
            iter_range = reversed(range(0, int(start_step) + 1))
            total_iters = int(start_step) + 1

        for i in tqdm(iter_range, desc='sampling loop time step', total=total_iters):
            if self.with_condition:
                t = torch.full((b,), i, device=device, dtype=torch.long)
                img = self.p_sample(img, t, condition_tensors=condition_tensors)
            else:
                img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long))

            # checkpointing
            if checkpoint_prefix and checkpoint_every and (i % checkpoint_every == 0):
                try:
                    torch.save(img.detach().cpu(), f"{checkpoint_prefix}_step{i}.pt")
                except Exception:
                    pass

        return img

    @torch.no_grad()
    def sample(self, batch_size = 2, condition_tensors = None, start_step=None, init_img=None, checkpoint_prefix=None, checkpoint_every=None):
        input_size = self.input_size
        depth_size = self.depth_size
        channels = self.channels
        return self.p_sample_loop((batch_size, channels, depth_size, input_size, input_size), condition_tensors = condition_tensors, start_step=start_step, init_img=init_img, checkpoint_prefix=checkpoint_prefix, checkpoint_every=checkpoint_every)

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

    def p_losses(self, x_start, t, condition_tensors=None, label=None, noise=None):
        b, c, d, h, w = x_start.shape
        noise = default(noise, lambda: torch.randn_like(x_start))

        # forward diffusion
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)

        # predict noise or x0
        if self.with_condition:
            model_in = torch.cat([x_noisy, condition_tensors], 1)
            model_out = self.denoise_fn(model_in, t)
        else:
            model_out = self.denoise_fn(x_noisy, t)

        # ———————————————————————— 【关键：重建 x0_pred】 ————————————————————————
        if self.objective == 'pred_noise':
            target = noise
            if self.loss_type == 'l1':
                loss_diff = (model_out - target).abs().mean()
            elif self.loss_type == 'l2':
                loss_diff = F.mse_loss(model_out, target)
            else:
                raise NotImplementedError(f'Unknown loss_type: {self.loss_type}')
            # 从预测噪声反推 x0_pred (公式：x0 = (x_t - sqrt(alpha_bar)*ε)/sqrt(1-alpha_bar))
            alpha_cumprod_t = extract(self.alphas_cumprod, t, x_start.shape)
            sqrt_one_minus_alpha_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            x0_pred = (x_noisy - sqrt_one_minus_alpha_cumprod_t * model_out) / (alpha_cumprod_t.sqrt() + 1e-8)
        elif self.objective == 'pred_x0':
            target = x_start
            if self.loss_type == 'l1':
                loss_diff = (model_out - target).abs().mean()
            elif self.loss_type == 'l2':
                loss_diff = F.mse_loss(model_out, target)
            else:
                raise NotImplementedError(f'Unknown loss_type: {self.loss_type}')
            x0_pred = model_out
        else:
            raise ValueError(f'unknown objective {self.objective}')

        # ———————————————————————— 【新增：物理解剖先验损失】 ————————————————————————
        if label is None:
            loss_mass = torch.zeros((), device=x_start.device)
            loss_vessel = torch.zeros((), device=x_start.device)
        else:
            # 1. 占位效应损失 (Mass Effect Loss) —— 基于肿瘤 mask 的体积与预测图像质心偏移关系
            loss_mass = self._mass_effect_loss(x0_pred, label, device=x_start.device)
            # 2. 血管连续性损失 (Vessel Continuity Loss) —— 3D TV 正则化，抑制断裂
            loss_vessel = self._vessel_continuity_loss(x0_pred, label)

        # ———————————————————————— 【总损失】 ————————————————————————
        # 可调超参数（建议初始值）
        total_loss = loss_diff + self.lambda_mass * loss_mass + self.lambda_vessel * loss_vessel

        # 返回四项以便监控（train.py 中可接收）
        return total_loss, loss_diff, loss_mass, loss_vessel

    # ====== 新增：可微分解剖学损失函数 ======
    def _mass_effect_loss(self, x0_pred, label, device):
        """
        可微占位效应损失：
        假设 label 中:1=WT, 2=TC, 4=ET;我们用 (label > 0) 作为肿瘤总体积代理。
        在预测图像 x0_pred 上，计算“脑室/中线区域”的强度质心偏移，并约束其与肿瘤体积正相关。
        """
        B, C, D, H, W = x0_pred.shape
        
        # 1. 计算肿瘤体积（简化版，用 label 总和）
        tumor_vol = (label > 0).float().sum(dim=[2, 3, 4])  # [B, 1]
        
        # 2. 构建归一化坐标网格 [-1,1] （可微分）
        z = torch.linspace(-1, 1, D, device=device).view(1, 1, D, 1, 1)
        y = torch.linspace(-1, 1, H, device=device).view(1, 1, 1, H, 1)
        x = torch.linspace(-1, 1, W, device=device).view(1, 1, 1, 1, W)
        
        # 3. 将 x0_pred 强度归一化为概率分布（Softmax over spatial dims）
        prob = F.softmax(x0_pred.view(B, -1), dim=1).view(B, C, D, H, W)
        
        # 4. 计算加权质心（可微）
        cx = (prob * x).sum(dim=[2, 3, 4])
        cy = (prob * y).sum(dim=[2, 3, 4])
        
        # 5. 物理假设：偏移量 ∝ 肿瘤体积^(1/3) （体积增大 → 线性尺寸增大）
        expected_shift = (tumor_vol.squeeze() ** (1/3)) * 0.001  # 经验系数 k=0.001
        actual_shift = torch.sqrt(cx**2 + cy**2).squeeze()
        
        return F.l1_loss(actual_shift, expected_shift)

    def _vessel_continuity_loss(self, x0_pred, label):
        """
        3D 血管连续性损失（Total Variation 正则化）
        在 Circle of Willis 解剖区域（z=80~100, y=60~100, x=60~100）内强化平滑性。
        为简化，我们全图施加，或可通过 label 提取 ROI。
        """
        # 可选：用 label 掩模聚焦特定区域（如脑干/基底节附近）
        # roi_mask = (label == 1) | (label == 2) | (label == 4)  # 或者自定义 ROI
        # x0_roi = x0_pred * roi_mask.float()
        
        x = x0_pred
        
        # 计算 3D 梯度模（TV Loss）
        dx = torch.abs(x[:, :, :, :, 1:] - x[:, :, :, :, :-1])
        dy = torch.abs(x[:, :, :, 1:, :] - x[:, :, :, :-1, :])
        dz = torch.abs(x[:, :, 1:, :, :] - x[:, :, :-1, :, :])
        
        tv = dx.mean() + dy.mean() + dz.mean()
        return tv

    def forward(self, x, condition_tensors=None, *args, **kwargs):
        b, c, d, h, w, device, img_size, depth_size = *x.shape, x.device, self.input_size, self.depth_size
        assert h == img_size and w == img_size and d == depth_size, f'Expected dimensions: height={img_size}, width={img_size}, depth={depth_size}. Actual: height={h}, width={w}, depth={d}.'
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        return self.p_losses(x, t, condition_tensors=condition_tensors, *args, **kwargs)


# trainer class

class Trainer(object):
    def __init__(
        self,
        diffusion_model,
        dataset,
        ema_decay = 0.995,
        input_size = 128,
        depth_size = 128,
        train_batch_size = 2,
        train_lr = 2e-6,
        train_num_steps = 100000,
        gradient_accumulate_every = 2,
        fp16 = False,
        step_start_ema = 2000,
        update_ema_every = 10,
        save_and_sample_every = 1000,
        results_folder = './results',
        with_condition = False,
        with_pairwised = False,
        is_ddp = False,
        rank = 0):
        super().__init__()

        # ── DDP 支持 ───────────────────────────────────────
        self.is_ddp = is_ddp
        self.rank = rank

        self.model = diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.update_ema_every = update_ema_every

        self.step_start_ema = step_start_ema
        self.save_and_sample_every = save_and_sample_every

        self.batch_size = train_batch_size
        self.input_size = diffusion_model.input_size
        self.depth_size = depth_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps

        self.ds = dataset
        # DDP 模式使用 DistributedSampler
        if is_ddp:
            self.sampler = DistributedSampler(self.ds, num_replicas=torch.distributed.get_world_size(), rank=rank, shuffle=True)
            self.dl = cycle(DataLoader(self.ds, batch_size=train_batch_size, shuffle=False, num_workers=4, pin_memory=True, sampler=self.sampler))
        else:
            self.sampler = None
            self.dl = cycle(DataLoader(self.ds, batch_size=train_batch_size, shuffle=True, num_workers=4, pin_memory=True))
        self.opt = Adam(diffusion_model.parameters(), lr=train_lr)
        self.train_lr = train_lr
        self.train_batch_size = train_batch_size
        self.with_condition = with_condition

        self.step = 0

        # assert not fp16 or fp16 and APEX_AVAILABLE, 'Apex must be installed in order for mixed precision training to be turned on'
        self.fp16 = fp16
        if fp16:
            (self.model, self.ema_model), self.opt = amp.initialize([self.model, self.ema_model], self.opt, opt_level='O1')
        
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok = True)
        self.log_dir = self.create_log_dir()
        self.writer = SummaryWriter(log_dir=self.log_dir)#"./logs")
        self.reset_parameters()

    def create_log_dir(self):
        now = datetime.datetime.now().strftime("%y-%m-%dT%H%M%S")
        log_dir = os.path.join("./logs", now)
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
            'ema': self.ema_model.state_dict()
        }
        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        data = torch.load(str(self.results_folder / f'model-{milestone}.pt'))

        self.step = data['step']
        self.model.load_state_dict(data['model'])
        self.ema_model.load_state_dict(data['ema'])

    def train(self):
        backwards = partial(loss_backwards, self.fp16)
        start_time = time.time()

        while self.step < self.train_num_steps:
            # DDP: 每个 epoch 更新 sampler 的 epoch
            if self.is_ddp and self.sampler is not None:
                self.sampler.set_epoch(self.step // self.gradient_accumulate_every)

            accumulated_loss = []
            for i in range(self.gradient_accumulate_every):
                if self.with_condition:
                    data = next(self.dl)
                    input_tensors = data['input'].cuda()
                    target_tensors = data['target'].cuda()
                    # 【修改点1】接收4个返回值，条件张量相当于代码里的 cond/label
                    total_loss, loss_diff, loss_mass, loss_vessel = self.model(target_tensors, condition_tensors=input_tensors)
                else:
                    data = next(self.dl).cuda()
                    # 【修改点1】接收4个返回值
                    total_loss, loss_diff, loss_mass, loss_vessel = self.model(data)

                # 【修改点2】对总损失进行批次平均
                total_loss = total_loss.sum() / self.batch_size

                # 【修改点3】详细打印各项损失，方便你监控物理解剖先验是否收敛 (只在 rank 0)
                if not self.is_ddp or self.rank == 0:
                    print(f'Step {self.step}: Total={total_loss.item():.4f} | '
                        f'Diff={loss_diff.sum().item():.4f} | '
                        f'Mass={loss_mass.sum().item():.4f} | '
                        f'Vessel={loss_vessel.sum().item():.4f}')
                
                # 【修改点4】使用 total_loss 进行反向传播
                backwards(total_loss / self.gradient_accumulate_every, self.opt)
                accumulated_loss.append(total_loss.item())
            # Record here
            average_loss = np.mean(accumulated_loss)
            end_time = time.time()
            self.writer.add_scalar("training_loss", average_loss, self.step)

            self.opt.step()
            self.opt.zero_grad()

            if self.step % self.update_ema_every == 0:
                self.step_ema()

            # 只在 rank 0 保存
            if (not self.is_ddp or self.rank == 0) and self.step != 0 and self.step % self.save_and_sample_every == 0:
                milestone = self.step // self.save_and_sample_every
                batches = num_to_groups(1, self.batch_size)

                if self.with_condition:
                    all_images_list = list(map(lambda n: self.ema_model.sample(batch_size=n, condition_tensors=self.ds.sample_conditions(batch_size=n)), batches))
                    all_images = torch.cat(all_images_list, dim=0)
                else:
                    all_images_list = list(map(lambda n: self.ema_model.sample(batch_size=n), batches))
                    all_images = torch.cat(all_images_list, dim=0)

  
                # all_images: [B, C, D, H, W]
                sample = all_images[0].detach().cpu().numpy()
                if sample.ndim == 4 and sample.shape[0] > 1:
                    for c in range(sample.shape[0]):
                        vol_hwd = np.transpose(sample[c], (1, 2, 0))  # [D,H,W] -> [H,W,D]
                        nifti_img = nib.Nifti1Image(vol_hwd.astype(np.float32), affine=np.eye(4))
                        nib.save(nifti_img, str(self.results_folder / f'sample-{milestone}-c{c}.nii.gz'))
                else:
                    vol_hwd = np.transpose(sample[0], (1, 2, 0)) if sample.ndim == 4 else sample
                    nifti_img = nib.Nifti1Image(vol_hwd.astype(np.float32), affine=np.eye(4))
                    nib.save(nifti_img, str(self.results_folder / f'sample-{milestone}.nii.gz'))
               
                self.save(milestone)

            self.step += 1

        print('training completed')
        end_time = time.time()
        execution_time = (end_time - start_time)/3600
        self.writer.add_hparams(
            {
                "lr": self.train_lr,
                "batchsize": self.train_batch_size,
                "input_size":self.input_size,
                "depth_size":self.depth_size,
                "execution_time (hour)":execution_time
            },
            {"last_loss":average_loss}
        )
        self.writer.close()
