# Med-DDPM 扩展：病理脑 MRI 物理引导去隐私（双路 Pipeline）

本仓库在 **[Med-DDPM](https://arxiv.org/pdf/2305.18453.pdf)**（条件扩散、全头 / BraTS 多模态 MRI 合成，[IEEE JBHI 论文](https://ieeexplore.ieee.org/document/10493074)）的 PyTorch 实现之上，面向 **病理脑影像去隐私（defacing）** 场景做工程化与方法论扩展，核心关注：

- **占位效应（mass effect）**：真实肿瘤可导致颅内容积与解剖边界变化，与健康全头先验冲突，易出现「脑–颅」穿透式伪影。
- **配对数据缺失**：健康全头数据（如 IXI）与去颅骨病理数据（如 BraTS）形态不一致，难以用单一配对监督覆盖。
- **物理 + 混合训练**：在 hybrid 路径中结合 **VoxelMorph 风格形变** 与 **Neo-Hookean / 防折叠** 等可微物理项；wholehead 路径学习全头解剖先验。
- **临床可重组**：诊断相关脑实质 / 肿瘤体素由 **确定性贴回** 保留，颅面由生成壳替换，以降低身份泄露风险。

> 说明：本 README 描述的是 **本仓库当前目标与用法**；底层 U-Net / DDPM 训练框架仍继承自上游 Med-DDPM 与 [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) 等开源实现。

---

## 目录结构（摘要）

| 路径 | 含义 |
|------|------|
| `med_ddpm/` | 主代码包：`datasets/`、`training/`、`sampling/`、`inference/`、`tools/`、`tests/` |
| `med_ddpm/inference/infer_deface_dual.py` | **双路推理入口**：同一 T1 分别跑 wholehead（baseline）与 hybrid，再贴回原脑、头外填空气等 |
| `diffusion_model/` | 扩散与 U-Net（含 `trainer` / `trainer_constrained`） |
| `utils/` | 含 `physics_loss.py` 等 |
| `voxelmorph_reg/` | 轻量可微配准网络（供 hybrid 物理分支） |
| `atlas/`、`assets/reference/` | 公共头壳掩膜、BraTS 参考 NIfTI 等（小体积资源） |
| `checkpoints/pipeline/` | **放置** `wholehead_deface_pipeline.pt` 与 `hybrid_deface_pipeline.pt`（大文件不入 Git，见该目录下 `README.md`） |
| `dataset/` | 本地 IXI/BraTS 等数据（默认 **`.gitignore` 忽略**） |
| `notebooks/`、`scripts/`、`docs/`、`legacy/` | 笔记本、脚本、文档与归档 |

安装可编辑包（推荐）：

```bash
pip install -e .
```

依赖见 `requirements.txt`。**PyTorch** 请按 [pytorch.org](https://pytorch.org/) 选择与你 CUDA 版本匹配的轮子单独安装，再执行 `pip install -r requirements.txt`。

---

## 快速开始：双路去隐私推理

在仓库根目录执行（需已 `pip install -e .`，且将两个 pipeline 权重放入 `checkpoints/pipeline/`）：

```bash
python -m med_ddpm.inference.infer_deface_dual \
  --t1 /path/to/input_T1.nii.gz \
  --head_mask /path/to/head_mask.nii.gz \
  --out_dir ./exports_run1 \
  --run both
```

常用选项（详见 `--help`）：

- **`--hybrid_cond_mode ixi`**（默认）：与 `train_hybrid` 的 IXI 分支条件一致，避免颅壳整片噪声。
- **`--save_approximate_t1_intensity`**：写盘前将 `[-1,1]` 反变换到近似原始 T1 强度，便于 ITK-SNAP 等查看。
- **`--head_air_shrink_vox`**（默认 4）：合并头掩膜后做 3D 腐蚀，减轻头外薄灰晕。
- **`--outside_air_value -1`**：头外为归一化低端；可用 **`--outside_air_nan`** 尝试在部分软件中更「透明」的背景。

未指定 `--ckpt_wholehead` / `--ckpt_hybrid` 时，会优先使用 `checkpoints/pipeline/` 下约定文件名。

---

## 训练与采样（进阶）

- **Hybrid（IXI + BraTS 交替）**：`python -m med_ddpm.training.train_hybrid --help`
- **Whole-head**：`python -m med_ddpm.training.train_wholehead`（含 DDP 等本机配置，使用前请阅读脚本内说明）
- **采样 / 调试**：`med_ddpm/sampling/`、`med_ddpm/tools/debug_sample_norm.py`

具体数据路径、掩膜目录与 `results_*` 输出布局因实验而异，请结合脚本参数与本地数据布局调整。

---

## 模型权重与数据

- **Pipeline 权重**：不随 Git 提交（体积与 GitHub 单文件限制）；请将两个 `.pt` 放到 `checkpoints/pipeline/`，或自行用 Git LFS / Release 分发。
- **训练数据**：`dataset/` 默认被忽略；克隆后需自行准备 IXI、BraTS 及头掩膜等，并与各脚本中的路径参数一致。

---

## 致谢与引用

- 代码与网络结构大量继承 **Med-DDPM** 及 **lucidrains / denoising-diffusion-pytorch** 生态；若发表工作仍使用原论文中的合成设定或对比基线，请继续引用原 JBHI 论文：

```bibtex
@ARTICLE{10493074,
  author={Dorjsembe, Zolnamar and Pao, Hsing-Kuo and Odonchimed, Sodtavilan and Xiao, Furen},
  journal={IEEE Journal of Biomedical and Health Informatics},
  title={Conditional Diffusion Models for Semantic 3D Brain MRI Synthesis},
  year={2024},
  volume={28},
  number={7},
  pages={4084-4093},
  doi={10.1109/JBHI.2024.3385504}
}
```

- 若本仓库的 **去隐私 / 物理约束 / 双路推理** 对你的工作有帮助，建议在文中单独说明所用模块与提交版本（commit / tag），并在正式发表时补充你们自己的方法学引用（待贵组论文信息确定后可在本 README 增补 BibTeX）。

---

## 开源许可

见仓库根目录 `LICENSE`（与上游分发保持一致；若你修改再分发请自行核对条款）。
