#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import copy
import datetime
import os
import time
from functools import partial
from inspect import isfunction
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam
from torch.utils import data
from torch.utils.data import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from utils.physics_loss import PhysicsAnatomyLoss
from voxelmorph_reg.registration_net import VoxelMorphCVPR2018


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def cycle(dl):
    while True:
        for batch in dl:
            yield batch


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def extract(a, t, x_shape):
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def noise_like(shape, device, repeat=False):
    if repeat:
        return torch.randn((1, *shape[1:]), device=device).repeat(shape[0], *((1,) * (len(shape) - 1)))
    return torch.randn(shape, device=device)


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, a_min=0, a_max=0.999)


class EMA:
    def __init__(self, beta):
        self.beta = beta

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            ma_params.data = self.update_average(ma_params.data, current_params.data)


class GaussianDiffusion(nn.Module):
    def __init__(
        self,
        denoise_fn,
        *,
        input_size,
        depth_size,
        channels=1,
        timesteps=250,
        loss_type="l1",
        betas=None,
        with_condition=False,
        conditional=False,
        lambda_mass=0.0,
        **kwargs,
    ):
        super().__init__()
        self.channels = channels
        self.input_size = input_size
        self.depth_size = depth_size
        self.denoise_fn = denoise_fn
        self.with_condition = with_condition or conditional
        self.loss_type = loss_type
        self.lambda_mass = lambda_mass
        self._last_physics_info = {}

        if exists(betas):
            betas = betas.detach().cpu().numpy() if isinstance(betas, torch.Tensor) else betas
        else:
            betas = cosine_beta_schedule(timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        self.num_timesteps = int(betas.shape[0])

        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer("betas", to_torch(betas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer("alphas_cumprod_prev", to_torch(alphas_cumprod_prev))
        self.register_buffer("sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", to_torch(np.sqrt(1.0 - alphas_cumprod)))
        self.register_buffer("sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod)))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod - 1)))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", to_torch(posterior_variance))
        self.register_buffer("posterior_log_variance_clipped", to_torch(np.log(np.maximum(posterior_variance, 1e-20))))
        self.register_buffer("posterior_mean_coef1", to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)))
        self.register_buffer(
            "posterior_mean_coef2", to_torch((1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod))
        )
        self._init_physics_modules()

    def _init_physics_modules(self):
        atlas_path = "atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI.nii"
        self.reg_net = VoxelMorphCVPR2018(
            vol_size=(self.depth_size, self.input_size, self.input_size)
        )
        self.physics_loss_fn = PhysicsAnatomyLoss(
            mu=0.72,
            nu=0.45,
            fold_penalty=100.0,
            lambda_mass=1.0,
        )
        try:
            atlas_np = nib.load(atlas_path).get_fdata().astype(np.float32)  # [H,W,D]
            atlas_np = np.transpose(atlas_np, (2, 0, 1))  # [D,H,W]
            atlas_tensor = torch.from_numpy(atlas_np).unsqueeze(0).unsqueeze(0)
            atlas_tensor = F.interpolate(
                atlas_tensor,
                size=(self.depth_size, self.input_size, self.input_size),
                mode="trilinear",
                align_corners=False,
            )
            atlas_min = float(atlas_tensor.min())
            atlas_max = float(atlas_tensor.max())
            atlas_tensor = (atlas_tensor - atlas_min) / max(atlas_max - atlas_min, 1e-8)
            atlas_tensor = atlas_tensor * 2.0 - 1.0
            self.register_buffer("brain_atlas", atlas_tensor)
            print(f"[OK] Physics atlas loaded: {tuple(atlas_tensor.shape)}")
        except Exception as e:
            self.register_buffer("brain_atlas", torch.empty(0))
            print(f"[WARN] Physics atlas unavailable, disabling mass loss: {e}")

    def predict_start_from_noise(self, x_t, t, noise):
        return extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        ) * noise

    def q_posterior(self, x_start, x_t, t):
        posterior_mean = extract(self.posterior_mean_coef1, t, x_t.shape) * x_start + extract(
            self.posterior_mean_coef2, t, x_t.shape
        ) * x_t
        posterior_variance = extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance

    def q_sample(self, x_start, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        ) * noise

    def p_mean_variance(self, x, t, c=None):
        if self.with_condition:
            pred_noise = self.denoise_fn(torch.cat([x, c], dim=1), t)
        else:
            pred_noise = self.denoise_fn(x, t)
        x_recon = self.predict_start_from_noise(x, t, pred_noise).clamp_(-1.0, 1.0)
        return self.q_posterior(x_recon, x, t)

    @torch.no_grad()
    def p_sample(self, x, t, condition_tensors=None):
        b = x.shape[0]
        model_mean, _, model_log_variance = self.p_mean_variance(x=x, t=t, c=condition_tensors)
        noise = noise_like(x.shape, x.device)
        nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    @torch.no_grad()
    def p_sample_loop(self, shape, condition_tensors=None):
        img = torch.randn(shape, device=self.betas.device)
        for i in tqdm(reversed(range(0, self.num_timesteps)), total=self.num_timesteps, desc="sampling loop"):
            t = torch.full((shape[0],), i, device=self.betas.device, dtype=torch.long)
            img = self.p_sample(img, t, condition_tensors=condition_tensors)
        return img

    @torch.no_grad()
    def sample(self, batch_size=2, condition_tensors=None):
        return self.p_sample_loop(
            (batch_size, self.channels, self.depth_size, self.input_size, self.input_size), condition_tensors=condition_tensors
        )

    def p_losses(self, x_start, t, condition_tensors=None, noise=None, loss_weight=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        if self.with_condition:
            x_recon = self.denoise_fn(torch.cat([x_noisy, condition_tensors], dim=1), t)
        else:
            x_recon = self.denoise_fn(x_noisy, t)

        diff = noise - x_recon
        if loss_weight is None:
            if self.loss_type.lower() == "l1":
                loss_diff = diff.abs().mean()
            elif self.loss_type.lower() == "l2":
                loss_diff = F.mse_loss(x_recon, noise)
            else:
                raise NotImplementedError(f"Unsupported loss_type: {self.loss_type}")
        else:
            w = loss_weight.to(dtype=diff.dtype, device=diff.device)
            if w.dim() != diff.dim():
                raise ValueError(f"loss_weight dim {w.dim()} != diff dim {diff.dim()}")
            if w.shape[1] == 1 and diff.shape[1] > 1:
                w = w.expand(-1, diff.shape[1], -1, -1, -1)
            if w.shape != diff.shape:
                raise ValueError(f"loss_weight shape {tuple(w.shape)} != diff shape {tuple(diff.shape)}")
            denom = w.sum().clamp(min=1e-6)
            if self.loss_type.lower() == "l1":
                loss_diff = (diff.abs() * w).sum() / denom
            elif self.loss_type.lower() == "l2":
                loss_diff = ((diff ** 2) * w).sum() / denom
            else:
                raise NotImplementedError(f"Unsupported loss_type: {self.loss_type}")

        loss_mass = torch.zeros((), device=x_start.device)
        if (
            condition_tensors is not None
            and condition_tensors.shape[1] >= 3
            and self.brain_atlas.numel() > 0
        ):
            cond01 = condition_tensors
            if float(cond01.min().item()) < 0.0:
                cond01 = ((cond01 + 1.0) * 0.5).clamp(0.0, 1.0)
            tumor_mask = cond01[:, 2:3]
            tumor_present = (tumor_mask.sum(dim=(1, 2, 3, 4)) > 0).float()
            if float(tumor_present.sum().item()) > 0:
                x0_pred = self.predict_start_from_noise(x_noisy, t, x_recon).clamp(-1.0, 1.0)
                pred_t1 = x0_pred[:, 0:1]
                atlas = self.brain_atlas.expand(pred_t1.shape[0], -1, -1, -1, -1)
                # Direction convention: atlas (moving) -> predicted pathological head (fixed).
                flow, _ = self.reg_net(atlas, pred_t1)
                raw_phys, phys_info = self.physics_loss_fn(
                    flow=flow,
                    pred_x0=x0_pred,
                    tumor_mask=tumor_mask,
                )
                loss_mass = raw_phys * tumor_present.mean()
                self._last_physics_info = dict(phys_info)
            else:
                self._last_physics_info = {}
        else:
            self._last_physics_info = {}

        total_loss = loss_diff + self.lambda_mass * loss_mass
        return total_loss, loss_diff, loss_mass

    def forward(self, x, condition_tensors=None, loss_weight=None, *args, **kwargs):
        b = x.shape[0]
        t = torch.randint(0, self.num_timesteps, (b,), device=x.device).long()
        return self.p_losses(x, t, condition_tensors=condition_tensors, loss_weight=loss_weight)


class Trainer:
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
        results_folder="./results",
        with_condition=False,
        lambda_mass=0.0,
        is_ddp=False,
        rank=0,
        **kwargs,
    ):
        self.model = diffusion_model
        self.ema = EMA(ema_decay)
        self.ema_model = copy.deepcopy(self.model)
        self.step_start_ema = step_start_ema
        self.update_ema_every = update_ema_every
        self.save_and_sample_every = save_and_sample_every
        self.batch_size = train_batch_size
        self.input_size = input_size
        self.depth_size = depth_size
        self.gradient_accumulate_every = gradient_accumulate_every
        self.train_num_steps = train_num_steps
        self.with_condition = with_condition
        self.is_ddp = is_ddp
        self.rank = rank
        self.step = 0
        self.fp16 = fp16
        self.lambda_mass = lambda_mass

        self.ds = dataset
        if is_ddp:
            self.sampler = DistributedSampler(
                self.ds, num_replicas=torch.distributed.get_world_size(), rank=rank, shuffle=True
            )
            dl = data.DataLoader(self.ds, batch_size=train_batch_size, shuffle=False, sampler=self.sampler, num_workers=2, pin_memory=True)
        else:
            self.sampler = None
            dl = data.DataLoader(self.ds, batch_size=train_batch_size, shuffle=True, num_workers=2, pin_memory=True)
        self.dl = cycle(dl)

        self.opt = Adam(self.model.parameters(), lr=train_lr)
        self.results_folder = Path(results_folder)
        self.results_folder.mkdir(exist_ok=True)
        self.log_dir = self._create_log_dir()
        self.writer = SummaryWriter(log_dir=self.log_dir) if (not is_ddp or rank == 0) else None

        self._reset_parameters()

    def _create_log_dir(self):
        now = datetime.datetime.now().strftime("%y-%m-%dT%H%M%S")
        log_dir = os.path.join("./logs", now)
        os.makedirs(log_dir, exist_ok=True)
        return log_dir

    def _reset_parameters(self):
        self.ema_model.load_state_dict(self.model.state_dict())

    def _step_ema(self):
        if self.step < self.step_start_ema:
            self._reset_parameters()
            return
        self.ema.update_model_average(self.ema_model, self.model)

    def save(self, milestone):
        torch.save(
            {"step": self.step, "model": self.model.state_dict(), "ema": self.ema_model.state_dict()},
            str(self.results_folder / f"model-{milestone}.pt"),
        )

    def load(self, milestone):
        data_dict = torch.load(str(self.results_folder / f"model-{milestone}.pt"))
        self.step = data_dict["step"]
        self.model.load_state_dict(data_dict["model"], strict=False)
        self.ema_model.load_state_dict(data_dict["ema"], strict=False)

    def train(self):
        start = time.time()
        while self.step < self.train_num_steps:
            if self.is_ddp and self.sampler is not None:
                self.sampler.set_epoch(self.step // max(self.gradient_accumulate_every, 1))

            accum = []
            self.opt.zero_grad()
            for _ in range(self.gradient_accumulate_every):
                if self.with_condition:
                    batch = next(self.dl)
                    cond = batch["input"].cuda(non_blocking=True)
                    target = batch["target"].cuda(non_blocking=True)
                    out = self.model(target, condition_tensors=cond)
                else:
                    target = next(self.dl).cuda(non_blocking=True)
                    out = self.model(target)

                if isinstance(out, (tuple, list)):
                    total_loss = out[0]
                    loss_diff = out[1] if len(out) > 1 else total_loss
                    loss_mass = out[2] if len(out) > 2 else torch.zeros((), device=total_loss.device)
                else:
                    total_loss = out
                    loss_diff = out
                    loss_mass = torch.zeros((), device=total_loss.device)

                total_loss = total_loss / self.gradient_accumulate_every
                total_loss.backward()
                accum.append(total_loss.item() * self.gradient_accumulate_every)

            self.opt.step()

            if self.step % self.update_ema_every == 0:
                self._step_ema()

            if (not self.is_ddp or self.rank == 0) and self.step % 10 == 0:
                print(
                    f"Step {self.step}: total={float(torch.tensor(accum).mean()):.4f} "
                    f"diff={loss_diff.detach().item():.4f} mass={loss_mass.detach().item():.4f}"
                )

            if self.writer is not None:
                self.writer.add_scalar("training_loss", float(np.mean(accum)), self.step)

            if (not self.is_ddp or self.rank == 0) and self.step != 0 and self.step % self.save_and_sample_every == 0:
                milestone = self.step // self.save_and_sample_every
                batches = num_to_groups(1, self.batch_size)
                if self.with_condition:
                    all_images = torch.cat(
                        [self.ema_model.sample(batch_size=b, condition_tensors=self.ds.sample_conditions(batch_size=b)) for b in batches],
                        dim=0,
                    )
                else:
                    all_images = torch.cat([self.ema_model.sample(batch_size=b) for b in batches], dim=0)

                sample = all_images[0].detach().cpu().numpy()
                if sample.shape[0] >= 1:
                    vol = np.transpose(sample[0], (1, 2, 0))  # [H,W,D]
                    nib.save(nib.Nifti1Image(vol.astype(np.float32), np.eye(4)), str(self.results_folder / f"sample-{milestone}.nii.gz"))
                self.save(milestone)

            self.step += 1

        if self.writer is not None:
            self.writer.add_scalar("execution_hours", (time.time() - start) / 3600.0, self.step)
            self.writer.close()
        print("training completed")
