# utils/physics_loss.py
"""
物理解剖先验损失函数（简化版 - 仅保留 Neo-Hookean Mass Effect）
================================================================

损失: Neo-Hookean 占位效应损失
    - 使用 VoxelMorph 估计形变场 φ
    - 计算形变梯度 F = ∇φ
    - 代入 Neo-Hookean 本构方程得到弹性势能
    - 物理意义：肿瘤引起的形变必须符合软组织力学规律
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


# ================================================================
# 工具函数
# ================================================================

def compute_deformation_gradient(
    flow: torch.Tensor
) -> torch.Tensor:
    """
    从 VoxelMorph 输出的形变场计算形变梯度张量 F

    形变场 φ(X) = X + u(X)，其中 u 是位移场
    形变梯度 F = ∂φ/∂X = I + ∂u/∂X

    Args:
        flow: VoxelMorph 输出的位移场 [B, 3, D, H, W]
              flow[:,0] = u_x, flow[:,1] = u_y, flow[:,2] = u_z

    Returns:
        F: 形变梯度张量 [B, 3, 3, D, H, W]
    """
    B, _, D, H, W = flow.shape

    # 使用 torch.gradient 计算 3D 梯度
    # flow[:, 0] = ux has shape [B, D, H, W] - 4 dims indexed 0,1,2,3
    # gradient along D(dim=1), H(dim=2), W(dim=3)
    grad_ux_D, grad_ux_H, grad_ux_W = torch.gradient(flow[:, 0], dim=(1, 2, 3))
    grad_uy_D, grad_uy_H, grad_uy_W = torch.gradient(flow[:, 1], dim=(1, 2, 3))
    grad_uz_D, grad_uz_H, grad_uz_W = torch.gradient(flow[:, 2], dim=(1, 2, 3))

    # 构建 F = I + ∇u，形状 [B, 3, 3, D, H, W]
    # F[b, i, j, d, h, w] = ∂u_i/∂x_j，其中 i,j∈{0,1,2} 对应 {D,H,W}
    # 对角线元素加 1（F = I + ∇u）
    F_tensor = torch.stack([
        torch.stack([1 + grad_ux_D, grad_ux_H, grad_ux_W], dim=1),  # ∂u_x/∂(D,H,W)
        torch.stack([grad_uy_D, 1 + grad_uy_H, grad_uy_W], dim=1),  # ∂u_y/∂(D,H,W)
        torch.stack([grad_uz_D, grad_uz_H, 1 + grad_uz_W], dim=1),  # ∂u_z/∂(D,H,W)
    ], dim=1)  # → [B, 3, 3, D, H, W]

    return F_tensor


def compute_jacobian_determinant(F: torch.Tensor) -> torch.Tensor:
    """
    计算形变梯度张量的行列式 J = det(F)

    Args:
        F: [B, 3, 3, D, H, W]
    Returns:
        J: [B, D, H, W]
    """
    # 按 Sarrus 展开式计算 3×3 行列式
    a11, a12, a13 = F[:,0,0], F[:,0,1], F[:,0,2]
    a21, a22, a23 = F[:,1,0], F[:,1,1], F[:,1,2]
    a31, a32, a33 = F[:,2,0], F[:,2,1], F[:,2,2]

    J = (a11 * (a22*a33 - a23*a32)
       - a12 * (a21*a33 - a23*a31)
       + a13 * (a21*a32 - a22*a31))

    return J  # [B, D, H, W]


# ================================================================
# 损失函数：Neo-Hookean 占位效应损失
# ================================================================

class NeoHookeanMassEffectLoss(nn.Module):
    """
    基于 Neo-Hookean 本构方程的占位效应损失

    物理背景：
        脑组织是近似不可压缩的超弹性体（Neo-Hookean 模型）
        肿瘤引起的形变必须满足软组织力学约束

    应变能密度函数：
        W(F) = μ/2 * (I₁ - 3) - μ*ln(J) + λ/2 * (ln(J))²

        其中：
            I₁ = tr(FᵀF) = ||F||²_F（第一不变量，抵抗形状改变）
            J  = det(F)   （体积变化比，=1为不可压缩）
            μ  = 剪切模量（脑白质 ≈ 0.72 kPa）
            λ  = 体积相关 Lamé 常数

    工作流程：
        合成MRI(fixed) + 健康模板(moving)
            → VoxelMorph 估计形变场 φ
            → 计算 F = ∇φ，J = det(F)
            → 代入 Neo-Hookean 公式得 W
            → L_neo = mean(W) + 折叠惩罚
    """

    def __init__(
        self,
        mu: float = 15.0,           # 调整使物理损失约为扩散损失的5-10%
        nu: float = 0.45,           # 泊松比（近似不可压缩）
        fold_penalty: float = 1000.0 # 增大折叠惩罚系数
    ):
        super().__init__()
        self.mu = mu
        # 由 μ 和 ν 计算 λ（Lamé常数）
        # λ = 2με/(1-2ν)，这里简化为大值（近似不可压缩）
        self.lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
        self.fold_penalty = fold_penalty

        print(f"[NeoHookean] mu={self.mu:.3f}, lambda={self.lam:.3f}, "
              f"nu={nu:.3f} (brain tissue approx incompressible)")

    def forward(
        self,
        flow: torch.Tensor,
        tumor_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            flow:       VoxelMorph 输出的形变场 [B, 3, D, H, W]
            tumor_mask: 肿瘤分割掩码 [B, 1, D, H, W]，用于加权（可选）
                        肿瘤周边区域应受到更强约束

        Returns:
            loss:  标量损失值
            info:  字典，包含各项监控指标
        """
        # Step 1: 计算形变梯度张量 F
        F_tensor = compute_deformation_gradient(flow)       # [B, 3, 3, D, H, W]
        _, _, _, Dp, Hp, Wp = F_tensor.shape

        # Step 2: 计算 I₁ = tr(FᵀF) = ||F||²_F
        I1 = (F_tensor * F_tensor).sum(dim=[1, 2])                # [B, D', H', W']

        # Step 3: 计算 J = det(F)
        J = compute_jacobian_determinant(F_tensor)          # [B, D', H', W']

        # Step 4: 数值安全处理（防止 ln(0) 爆炸）
        J_safe = torch.clamp(J, min=1e-6)
        ln_J   = torch.log(J_safe)

        # Step 5: Neo-Hookean 应变能密度
        # W = μ/2*(I₁-3) - μ*ln(J) + λ/2*(ln(J))²
        W_shear  = (self.mu / 2.0) * (I1 - 3.0)    # 形状变化能量
        W_vol1   = -self.mu * ln_J                   # 体积变化（惩罚项1）
        W_vol2   = (self.lam / 2.0) * ln_J.pow(2)   # 体积变化（惩罚项2）
        W        = W_shear + W_vol1 + W_vol2         # [B, D', H', W']

        # Step 6: 可选 —— 用肿瘤掩码加权（肿瘤周边给更高权重）
        if tumor_mask is not None:
            # 将掩码尺寸对齐到 F 的空间尺寸
            mask_resized = F.interpolate(
                tumor_mask.float(),
                size=(Dp, Hp, Wp),
                mode='trilinear',
                align_corners=False
            ).squeeze(1)  # [B, D', H', W']

            # 肿瘤内部权重=2，周边（膨胀）权重=1.5，其余=1
            weight_map = 1.0 + mask_resized * 1.0
            W = W * weight_map

        # Step 7: 折叠惩罚（J≤0 物理不合理 → 强惩罚）
        fold_mask    = (J <= 0).float()
        fold_loss    = fold_mask.mean() * self.fold_penalty

        # Step 8: 汇总
        neo_loss = W.mean() + fold_loss

        # 监控信息
        info = {
            'J_mean':      J.mean().item(),
            'J_min':       J.min().item(),
            'fold_ratio':  fold_mask.mean().item(),  # 折叠体素比例
            'W_shear':     W_shear.mean().item(),
            'W_vol':       (W_vol1 + W_vol2).mean().item(),
        }

        return neo_loss, info


# ================================================================
# 统一接口：仅包含 Neo-Hookean Mass Effect 损失
# ================================================================

class PhysicsAnatomyLoss(nn.Module):
    """
    物理解剖先验损失（简化版 - 仅保留 Neo-Hookean Mass Effect）

    整合：
        Neo-Hookean 占位效应损失（NeoHookeanMassEffectLoss）

    数据流：
        atlas + pred_x0_t1
            → VoxelMorph（外部，在 trainer 中调用）
            → flow（患者→MNI 速度场）
                → NeoHookeanMassEffectLoss   # 计算软组织力学损失

    在 trainer.py 中的调用方式：
        physics_loss = PhysicsAnatomyLoss(
            lambda_mass = 0.05,
        ).to(device)

        # 训练循环中（flow 由外部 VoxelMorph 提供）：
        flow, _ = reg_net(atlas, pred_x0_t1)
        total_loss, info = physics_loss(
            flow       = flow,
            pred_x0    = pred_x0,
            tumor_mask = seg_mask,
        )

    Args:
        mu:            Neo-Hookean 剪切模量（脑白质 ≈ 0.72 kPa）
        nu:            泊松比（近不可压缩脑组织 ≈ 0.45）
        fold_penalty:  雅可比行列式折叠惩罚系数
        lambda_mass:   Neo-Hookean 损失总体权重
    """

    def __init__(
        self,
        mu: float = 15.0,           # 调整使物理损失约为扩散损失的5-10%
        nu: float = 0.45,
        fold_penalty: float = 100.0,
        lambda_mass: float = 0.05,
    ):
        super().__init__()

        self.neo_hookean = NeoHookeanMassEffectLoss(
            mu=mu,
            nu=nu,
            fold_penalty=fold_penalty,
        )

        self.lambda_mass = lambda_mass

    def _compute_flow_from_prediction(self, pred_x0: torch.Tensor) -> torch.Tensor:
        """从预测图像计算简化的flow（使用梯度）"""
        # 取第一个通道计算梯度
        x = pred_x0[:, 0:1, :, :, :]

        # 计算梯度 (dX/dx, dX/dy, dX/dz)
        grad_x = torch.gradient(x, dim=2)[0]
        grad_y = torch.gradient(x, dim=3)[0]
        grad_z = torch.gradient(x, dim=4)[0]

        # 堆叠成 flow 形状 [B, 3, D, H, W]
        flow = torch.cat([grad_x, grad_y, grad_z], dim=1)
        return flow

    def forward(
        self,
        flow: torch.Tensor,
        pred_x0: Optional[torch.Tensor] = None,
        tumor_mask: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            flow:       [B, 3, D, H, W]，VoxelMorph 输出速度场（患者→MNI）
                        用于计算形变梯度 F = ∇φ 和雅可比行列式 J = det(F)
            pred_x0:   [B, C, D, H, W]，扩散模型预测的多模态图像 x0（用于计算flow）
            tumor_mask:[B, 1, D, H, W]，肿瘤分割掩码（可选，用于加权）
            device:    计算设备（可选，默认从 flow 或 pred_x0 推断）

        Returns:
            total_loss: scalar tensor，总物理解剖先验损失
            info:       dict，完整的子损失及监控指标
        """
        # 如果没有传入flow，尝试从pred_x0计算
        if flow is None and pred_x0 is not None:
            device = pred_x0.device
            # 使用简单的梯度作为flow近似（计算pred_x0的梯度）
            flow = self._compute_flow_from_prediction(pred_x0)
        elif flow is None:
            # 没有flow也没有pred_x0，返回0
            return torch.tensor(0.0, requires_grad=True), {'loss/total_physics': 0.0}

        if device is None:
            device = flow.device

        # 计算 Neo-Hookean 占位效应损失
        loss_mass, info = self.neo_hookean(
            flow=flow,
            tumor_mask=tumor_mask,
        )

        # 加权汇总
        total_loss = self.lambda_mass * loss_mass

        # 整合监控信息
        info['loss/total_physics'] = total_loss.item()
        info['loss/mass_effect'] = total_loss.item()

        return total_loss, info
