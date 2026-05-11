# -*- coding: utf-8 -*-
# voxelmorph_reg/registration_net.py
# 纯 PyTorch 实现，无需安装 voxelmorph / neurite / tensorflow

import torch
import torch.nn as nn
import torch.nn.functional as F

# ══════════════════════════════════════════════════════════
#  基础模块
# ══════════════════════════════════════════════════════════

class ConvBlock3d(nn.Module):
    """3D 双卷积块 + LeakyReLU"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.net(x)

class SpatialTransformer3d(nn.Module):
    """
    3D 空间变换器（可微形变场应用）
    将 flow field 作用于输入图像，输出配准图像
    """
    def __init__(self):
        super().__init__()

    def forward(self, img, flow):
        """
        Args:
            img  : [B, C, D, H, W]
            flow : [B, 3, D, H, W]  (dx, dy, dz)
        Returns:
            warped: [B, C, D, H, W]
        """
        B, C, D, H, W = img.shape
        device = img.device

        # 生成标准网格 [-1, 1]
        vectors = [torch.linspace(-1, 1, s, device=device) for s in [D, H, W]]
        grids   = torch.meshgrid(vectors, indexing='ij')          # 各 [D,H,W]
        grid    = torch.stack(grids, dim=-1)                       # [D,H,W,3]
        grid    = grid.unsqueeze(0).expand(B, -1, -1, -1, -1)     # [B,D,H,W,3]

        # flow: [B,3,D,H,W] → [B,D,H,W,3]
        flow_dhw = flow.permute(0, 2, 3, 4, 1)

        # 归一化 flow（像素坐标 → [-1,1]）
        norm = torch.tensor(
            [2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1)],
            device=device
        )
        flow_dhw = flow_dhw * norm

        new_grid = grid + flow_dhw          # [B,D,H,W,3]  顺序: d,h,w
        # grid_sample 需要 x,y,z → 即 w,h,d 顺序
        new_grid = new_grid[..., [2, 1, 0]]  # [B,D,H,W,3]  顺序: w,h,d

        warped = F.grid_sample(
            img, new_grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        return warped

# ══════════════════════════════════════════════════════════
#  VoxelMorph CVPR2018（纯 PyTorch）
# ══════════════════════════════════════════════════════════

class VoxelMorphCVPR2018(nn.Module):
    """
    VoxelMorph CVPR2018 的纯 PyTorch 实现
    论文: https://arxiv.org/abs/1802.02604

    输入: moving image + fixed image (各 1 通道，拼接为 2 通道)
    输出: flow field [B, 3, D, H, W]
    """
    def __init__(
        self,
        vol_size=(160, 192, 128),
        enc_nf=(16, 32, 32, 32),
        dec_nf=(32, 32, 32, 32, 16, 16),
        in_channels=2,
    ):
        super().__init__()
        self.transformer = SpatialTransformer3d()

        # ── Encoder（每层步长2下采样）──────────────────────
        self.enc_layers = nn.ModuleList()
        ch = in_channels
        for nf in enc_nf:
            self.enc_layers.append(ConvBlock3d(ch, nf, stride=2))
            ch = nf

        # ── Decoder（上采样 + 跳跃连接）────────────────────
        self.dec_layers = nn.ModuleList()
        enc_nf_rev = list(reversed(enc_nf))   # 跳跃连接通道数

        for i, nf in enumerate(dec_nf):
            # 前 len(enc_nf) 层有跳跃连接
            skip_ch = enc_nf_rev[i] if i < len(enc_nf_rev) else 0
            self.dec_layers.append(ConvBlock3d(ch + skip_ch, nf))
            ch = nf

        # ── 输出层：预测 3 通道形变场 ──────────────────────
        self.flow_conv = nn.Conv3d(ch, 3, kernel_size=3, padding=1)
        nn.init.normal_(self.flow_conv.weight, mean=0.0, std=1.0)  # 增大初始化以产生更大形变
        nn.init.zeros_(self.flow_conv.bias)

    def forward(self, moving, fixed):
        """
        Args:
            moving: [B, 1, D, H, W]  移动图像
            fixed:  [B, 1, D, H, W]  固定图像（参考）
        Returns:
            flow:   [B, 3, D, H, W]  预测形变场
            warped: [B, 1, D, H, W]  配准后的移动图像
        """
        x = torch.cat([moving, fixed], dim=1)   # [B,2,D,H,W]

        # Encoder：保存各层特征供跳跃连接使用
        enc_feats = []
        for layer in self.enc_layers:
            x = layer(x)
            enc_feats.append(x)

        # Decoder：逐步上采样并融合跳跃连接
        enc_feats_rev = list(reversed(enc_feats))
        for i, layer in enumerate(self.dec_layers):
            x = F.interpolate(
                x, scale_factor=2,
                mode='trilinear', align_corners=True
            )
            if i < len(enc_feats_rev):
                # 裁剪以匹配尺寸（防止奇数尺寸导致的尺寸不一致）
                skip = enc_feats_rev[i]
                d = min(x.shape[2], skip.shape[2])
                h = min(x.shape[3], skip.shape[3])
                w = min(x.shape[4], skip.shape[4])
                x    = x[..., :d, :h, :w]
                skip = skip[..., :d, :h, :w]
                x = torch.cat([x, skip], dim=1)
            x = layer(x)

        # 预测形变场
        flow = self.flow_conv(x)

        # 上采样至输入分辨率
        flow = F.interpolate(
            flow,
            size=moving.shape[2:],
            mode='trilinear',
            align_corners=True
        )

        # 应用形变场
        warped = self.transformer(moving, flow)
        return flow, warped

# ══════════════════════════════════════════════════════════
#  BrainRegistrationNet（trainer_brats_constrained.py 需要）
# ══════════════════════════════════════════════════════════

class BrainRegistrationNet(nn.Module):
    """
    脑图像配准网络封装
    兼容 trainer_brats_constrained.py 中的调用方式
    """
    def __init__(self, vol_size=(160, 192, 128)):
        super().__init__()
        self.voxelmorph = VoxelMorphCVPR2018(vol_size=vol_size)

    def forward(self, moving, fixed):
        """
        Returns:
            flow:   [B, 3, D, H, W]
            warped: [B, 1, D, H, W]
        """
        return self.voxelmorph(moving, fixed)