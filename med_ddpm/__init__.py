"""Med-DDPM：数据集、训练、采样与推理入口（子包）。"""

from __future__ import annotations

import sys
from pathlib import Path

# 使仓库根目录在 sys.path 中，以便 ``diffusion_model``、``utils``、``voxelmorph_reg`` 可被解析。
_repo = Path(__file__).resolve().parent.parent
_rs = str(_repo)
if _rs not in sys.path:
    sys.path.insert(0, _rs)
