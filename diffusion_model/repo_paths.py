# -*- coding: utf-8 -*-
"""Repository-root paths (``diffusion_model`` lives one level below repo root)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
REFERENCE_BRATS_NII: Path = REPO_ROOT / "assets" / "reference" / "reference_brats.nii.gz"
