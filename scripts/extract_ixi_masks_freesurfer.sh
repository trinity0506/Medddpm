#!/usr/bin/env bash
set -euo pipefail

# Batch-extract IXI whole-head masks with a robust FreeSurfer-assisted pipeline.
#
# Usage:
#   bash scripts/extract_ixi_masks_freesurfer.sh \
#     --ixi_dir /data06/xiwenyu/med-ddpm/dataset/ixi \
#     --out_dir /data06/xiwenyu/med-ddpm/dataset/ixi_masks_freesurfer

IXI_DIR="/data06/xiwenyu/med-ddpm/dataset/ixi"
OUT_DIR="/data06/xiwenyu/med-ddpm/dataset/ixi_headmask_freesurfer"
FREESURFER_HOME="/data06/software/freesurfer"
NUM_JOBS=1
MIN_INTENSITY=5
T1_ONLY=0
OVERWRITE=0
POST_PY="/data06/xiwenyu/miniconda3/envs/medddpm/bin/python"
MAX_CASES=0
RUN_SYNTHSTRIP=1
SLICE_SMOOTH=1
SLICE_KERNEL=5
PRUNE_APPENDAGES=1
USE_ATLAS_PRIOR=1
ATLAS_IMG="/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI.nii"
ATLAS_MASK="/data06/xiwenyu/med-ddpm/atlas/icbm_avg_152_t1_tal_nlin_symmetric_VI_headmask.nii"
ATLAS_DILATE=5
SURFACE_SMOOTH=1
SURFACE_SIGMA=1.0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ixi_dir) IXI_DIR="$2"; shift 2 ;;
    --out_dir) OUT_DIR="$2"; shift 2 ;;
    --freesurfer_home) FREESURFER_HOME="$2"; shift 2 ;;
    --num_jobs) NUM_JOBS="$2"; shift 2 ;;
    --min_intensity) MIN_INTENSITY="$2"; shift 2 ;;
    --t1_only) T1_ONLY=1; shift 1 ;;
    --overwrite) OVERWRITE=1; shift 1 ;;
    --post_py) POST_PY="$2"; shift 2 ;;
    --max_cases) MAX_CASES="$2"; shift 2 ;;
    --no_synthstrip) RUN_SYNTHSTRIP=0; shift 1 ;;
    --no_slice_smooth) SLICE_SMOOTH=0; shift 1 ;;
    --slice_kernel) SLICE_KERNEL="$2"; shift 2 ;;
    --no_prune_appendages) PRUNE_APPENDAGES=0; shift 1 ;;
    --no_atlas_prior) USE_ATLAS_PRIOR=0; shift 1 ;;
    --atlas_img) ATLAS_IMG="$2"; shift 2 ;;
    --atlas_mask) ATLAS_MASK="$2"; shift 2 ;;
    --atlas_dilate) ATLAS_DILATE="$2"; shift 2 ;;
    --no_surface_smooth) SURFACE_SMOOTH=0; shift 1 ;;
    --surface_sigma) SURFACE_SIGMA="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ ! -d "$IXI_DIR" ]]; then
  echo "[ERROR] IXI dir not found: $IXI_DIR"
  exit 1
fi
if [[ ! -f "$FREESURFER_HOME/FreeSurferEnv.sh" ]]; then
  echo "[ERROR] FreeSurfer env script not found: $FREESURFER_HOME/FreeSurferEnv.sh"
  exit 1
fi

mkdir -p "$OUT_DIR"

# shellcheck disable=SC1090
# FreeSurfer env script is not nounset/pipefail-safe.
set +u
set +o pipefail
export FS_FREESURFERENV_NO_OUTPUT="${FS_FREESURFERENV_NO_OUTPUT:-1}"
source "$FREESURFER_HOME/FreeSurferEnv.sh"
set -o pipefail
set -u

if ! command -v mri_binarize >/dev/null 2>&1; then
  echo "[ERROR] mri_binarize not found after sourcing FreeSurfer env."
  exit 1
fi
if [[ "$RUN_SYNTHSTRIP" -eq 1 ]] && ! command -v mri_synthstrip >/dev/null 2>&1; then
  echo "[WARN] mri_synthstrip not found. Falling back to non-brain-prior mode."
  RUN_SYNTHSTRIP=0
fi

echo "[INFO] IXI_DIR=$IXI_DIR"
echo "[INFO] OUT_DIR=$OUT_DIR"
echo "[INFO] NUM_JOBS=$NUM_JOBS"
echo "[INFO] MIN_INTENSITY=$MIN_INTENSITY"
echo "[INFO] OVERWRITE=$OVERWRITE"
echo "[INFO] POST_PY=$POST_PY"
echo "[INFO] MAX_CASES=$MAX_CASES (0 means all)"
echo "[INFO] RUN_SYNTHSTRIP=$RUN_SYNTHSTRIP"
echo "[INFO] SLICE_SMOOTH=$SLICE_SMOOTH"
echo "[INFO] SLICE_KERNEL=$SLICE_KERNEL"
echo "[INFO] PRUNE_APPENDAGES=$PRUNE_APPENDAGES"
echo "[INFO] USE_ATLAS_PRIOR=$USE_ATLAS_PRIOR"
echo "[INFO] ATLAS_IMG=$ATLAS_IMG"
echo "[INFO] ATLAS_MASK=$ATLAS_MASK"
echo "[INFO] ATLAS_DILATE=$ATLAS_DILATE"
echo "[INFO] SURFACE_SMOOTH=$SURFACE_SMOOTH"
echo "[INFO] SURFACE_SIGMA=$SURFACE_SIGMA"

if [[ "$USE_ATLAS_PRIOR" -eq 1 ]]; then
  if [[ ! -f "$ATLAS_IMG" ]]; then
    echo "[ERROR] Atlas image not found: $ATLAS_IMG"
    exit 1
  fi
  if [[ ! -f "$ATLAS_MASK" ]]; then
    echo "[ERROR] Atlas mask not found: $ATLAS_MASK"
    exit 1
  fi
  if ! command -v mri_robust_register >/dev/null 2>&1; then
    echo "[WARN] mri_robust_register not found. Disabling atlas prior."
    USE_ATLAS_PRIOR=0
  fi
  if ! command -v mri_vol2vol >/dev/null 2>&1; then
    echo "[WARN] mri_vol2vol not found. Disabling atlas prior."
    USE_ATLAS_PRIOR=0
  fi
fi

mapfile -t FILES < <(ls "$IXI_DIR"/*.nii.gz 2>/dev/null || true)
if [[ "$T1_ONLY" -eq 1 ]]; then
  mapfile -t FILES < <(printf "%s\n" "${FILES[@]}" | awk '/-T1\.nii\.gz$/')
fi
if [[ ${#FILES[@]} -eq 0 ]]; then
  echo "[ERROR] No .nii.gz files found in $IXI_DIR"
  exit 1
fi

if [[ "$MAX_CASES" -gt 0 && "$MAX_CASES" -lt "${#FILES[@]}" ]]; then
  FILES=("${FILES[@]:0:$MAX_CASES}")
fi

TMP_DIR="$OUT_DIR/.tmp"
mkdir -p "$TMP_DIR"
QC_CSV="$OUT_DIR/qc_metrics.csv"
if [[ "$OVERWRITE" -eq 1 || ! -f "$QC_CSV" ]]; then
  echo "case,mask_path,brainmask_path,head_voxels,brain_voxels,head_ratio,brain_head_ratio,synthstrip_used" > "$QC_CSV"
fi

run_one() {
  local in_file="$1"
  local base out_mask brain_mask tmp_bias atlas_mask_subj lta_file
  base="$(basename "$in_file" .nii.gz)"
  out_mask="$OUT_DIR/${base}_headmask.nii.gz"
  brain_mask="$OUT_DIR/${base}_brainmask_synthstrip.nii.gz"
  tmp_bias="$TMP_DIR/${base}_nucorr.nii.gz"
  atlas_mask_subj="$OUT_DIR/${base}_atlas_headmask_in_subj.nii.gz"
  lta_file="$TMP_DIR/${base}_atlas2subj.lta"

  if [[ "$OVERWRITE" -ne 1 && -f "$out_mask" ]]; then
    echo "[SKIP] $base"
    return 0
  fi
  echo "[RUN] $base"

  if command -v mri_nu_correct.mni >/dev/null 2>&1; then
    mri_nu_correct.mni --i "$in_file" --o "$tmp_bias" >/dev/null 2>&1 || cp "$in_file" "$tmp_bias"
  else
    cp "$in_file" "$tmp_bias"
  fi

  if [[ "$RUN_SYNTHSTRIP" -eq 1 ]]; then
    local tmp_brain_img
    tmp_brain_img="$TMP_DIR/${base}_brain_synthstrip.nii.gz"
    mri_synthstrip -i "$tmp_bias" -m "$brain_mask" -o "$tmp_brain_img" >/dev/null 2>&1 || true
  fi
  if [[ ! -f "$brain_mask" ]]; then
    brain_mask=""
  fi

  if [[ "$USE_ATLAS_PRIOR" -eq 1 ]]; then
    mri_robust_register \
      --mov "$ATLAS_IMG" \
      --dst "$tmp_bias" \
      --lta "$lta_file" \
      --satit >/dev/null 2>&1 || true
    if [[ -f "$lta_file" ]]; then
      mri_vol2vol \
        --mov "$ATLAS_MASK" \
        --targ "$tmp_bias" \
        --o "$atlas_mask_subj" \
        --lta "$lta_file" \
        --nearest >/dev/null 2>&1 || true
    fi
  fi
  if [[ ! -f "$atlas_mask_subj" ]]; then
    atlas_mask_subj=""
  fi

  # Whole-head mask via adaptive border flood fill + optional brain-prior fusion.
  "$POST_PY" - "$tmp_bias" "$out_mask" "$MIN_INTENSITY" "$brain_mask" "$base" "$QC_CSV" "$SLICE_SMOOTH" "$SLICE_KERNEL" "$PRUNE_APPENDAGES" "$atlas_mask_subj" "$ATLAS_DILATE" "$SURFACE_SMOOTH" "$SURFACE_SIGMA" <<'PY'
import sys
import nibabel as nib
import numpy as np
try:
    from scipy import ndimage
except Exception:
    ndimage = None

in_path, out_path, min_intensity, brain_path, case_name, qc_csv, slice_smooth, slice_kernel, prune_appendages, atlas_path, atlas_dilate, surface_smooth, surface_sigma = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), sys.argv[10], int(sys.argv[11]), int(sys.argv[12]), float(sys.argv[13])
)
nii = nib.load(in_path)
arr = nii.get_fdata()
finite = np.isfinite(arr)
total_vox = float(arr.size)

def keep_largest_cc(vol_bool):
    if ndimage is None:
        return vol_bool
    lbl, n = ndimage.label(vol_bool)
    if n <= 0:
        return vol_bool
    sizes = ndimage.sum(vol_bool, lbl, index=np.arange(1, n + 1))
    keep = int(np.argmax(sizes)) + 1
    return (lbl == keep)

def smooth_slices_2d(vol_bool, k2d):
    if ndimage is None:
        return vol_bool
    k2d = int(max(3, k2d))
    if k2d % 2 == 0:
        k2d += 1
    st = np.ones((k2d, k2d), dtype=bool)
    out = vol_bool.copy()
    # Multi-view 2D smoothing reduces orbit/face surface burrs better than pure 3D ops.
    for axis in (0, 1, 2):
        moved = np.moveaxis(out, axis, 0)
        for i in range(moved.shape[0]):
            sl = moved[i]
            sl = ndimage.binary_closing(sl, structure=st)
            sl = ndimage.binary_fill_holes(sl)
            moved[i] = sl
        out = np.moveaxis(moved, 0, axis)
    return out

def keep_component_overlapping_brain(vol_bool, brain_bool):
    if ndimage is None:
        return vol_bool
    lbl, n = ndimage.label(vol_bool)
    if n <= 0:
        return vol_bool
    if brain_bool is None or not np.any(brain_bool):
        return keep_largest_cc(vol_bool)
    overlaps = ndimage.sum(brain_bool.astype(np.uint8), lbl, index=np.arange(1, n + 1))
    best = int(np.argmax(overlaps)) + 1
    if overlaps[best - 1] <= 0:
        return keep_largest_cc(vol_bool)
    return (lbl == best)

def prune_side_appendages(vol_bool, brain_bool):
    """
    Remove thin, side-connected cylindrical appendages while preserving
    the main head component that overlaps SynthStrip brain prior.
    """
    if ndimage is None or brain_bool is None or not np.any(brain_bool):
        return vol_bool
    # First pass: break narrow bridges and keep component touching brain.
    eroded = ndimage.binary_erosion(vol_bool, structure=np.ones((3, 3, 3)), iterations=1)
    eroded = keep_component_overlapping_brain(eroded, brain_bool)
    restored = ndimage.binary_dilation(eroded, structure=np.ones((3, 3, 3)), iterations=1)
    # Keep only region connected to brain seed inside restored support.
    seed = ndimage.binary_dilation(brain_bool, structure=np.ones((5, 5, 5)))
    connected = ndimage.binary_propagation(seed, mask=restored)
    out = np.logical_and(vol_bool, connected)
    out = ndimage.binary_fill_holes(out)
    out = keep_component_overlapping_brain(out, brain_bool)
    return out

def apply_atlas_prior(vol_bool, brain_bool, atlas_bool, dilate_vox):
    if ndimage is None or atlas_bool is None or not np.any(atlas_bool):
        return vol_bool
    d = max(0, int(dilate_vox))
    if d > 0:
        atlas_support = ndimage.binary_dilation(atlas_bool, structure=np.ones((3, 3, 3)), iterations=d)
    else:
        atlas_support = atlas_bool
    # Hard clip to atlas support to suppress lateral/out-of-template protrusions.
    out = np.logical_and(vol_bool, atlas_support)
    if brain_bool is not None and np.any(brain_bool):
        # Guarantee brain containment after clipping.
        out = np.logical_or(out, ndimage.binary_dilation(brain_bool, structure=np.ones((7, 7, 7))))
    out = ndimage.binary_fill_holes(out)
    out = keep_largest_cc(out)
    return out

def smooth_surface_signed_distance(vol_bool, sigma):
    """
    Surface denoising with signed-distance Gaussian smoothing.
    Preserves global shape better than direct mask Gaussian blur.
    """
    if ndimage is None:
        return vol_bool
    sigma = max(0.0, float(sigma))
    if sigma <= 1e-6:
        return vol_bool
    inside = ndimage.distance_transform_edt(vol_bool)
    outside = ndimage.distance_transform_edt(~vol_bool)
    sdf = inside - outside
    sdf_s = ndimage.gaussian_filter(sdf.astype(np.float32), sigma=sigma)
    out = sdf_s >= 0.0
    out = ndimage.binary_fill_holes(out)
    out = keep_largest_cc(out)
    return out

if ndimage is None:
    mask = (arr > min_intensity)
else:
    vals = arr[finite]
    if vals.size == 0:
        mask = np.zeros(arr.shape, dtype=bool)
    else:
        p05 = float(np.percentile(vals, 0.5))
        p20 = float(np.percentile(vals, 2.0))
        air_thr = max(min_intensity, min(p20, p05 + 0.02 * (np.percentile(vals, 99.5) - p05)))
        # Air/background candidate
        air = np.logical_or(~finite, arr <= air_thr)

        # Flood-fill air connected to image borders.
        border_seed = np.zeros(arr.shape, dtype=bool)
        border_seed[0, :, :] = True
        border_seed[-1, :, :] = True
        border_seed[:, 0, :] = True
        border_seed[:, -1, :] = True
        border_seed[:, :, 0] = True
        border_seed[:, :, -1] = True
        bg_seed = np.logical_and(border_seed, air)
        bg_conn = ndimage.binary_propagation(bg_seed, mask=air)

        # Loose whole-head from non-border-connected non-air.
        mask = np.logical_and(~bg_conn, finite)
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3, 3)))
        mask = ndimage.binary_fill_holes(mask)

        mask = keep_largest_cc(mask)

brain = None
if brain_path and brain_path.strip():
    bnii = nib.load(brain_path)
    brain = bnii.get_fdata() > 0.5
    if brain.shape != mask.shape:
        if ndimage is not None:
            zoom = np.array(mask.shape, dtype=np.float32) / np.array(brain.shape, dtype=np.float32)
            brain = ndimage.zoom(brain.astype(np.float32), zoom=zoom, order=0) > 0.5
        else:
            brain = np.zeros_like(mask, dtype=bool)

atlas_prior = None
if atlas_path and atlas_path.strip():
    anii = nib.load(atlas_path)
    atlas_prior = anii.get_fdata() > 0.5
    if atlas_prior.shape != mask.shape:
        if ndimage is not None:
            zoom = np.array(mask.shape, dtype=np.float32) / np.array(atlas_prior.shape, dtype=np.float32)
            atlas_prior = ndimage.zoom(atlas_prior.astype(np.float32), zoom=zoom, order=0) > 0.5
        else:
            atlas_prior = None

if brain is not None and ndimage is not None:
    # Constrain growth from brain prior within a permissive support.
    support = np.logical_or(mask, ndimage.binary_dilation(brain, structure=np.ones((11, 11, 11))))
    grown = ndimage.binary_dilation(brain, structure=np.ones((9, 9, 9)))
    mask = np.logical_and(np.logical_or(mask, grown), support)
    mask = ndimage.binary_fill_holes(mask)
    mask = keep_largest_cc(mask)

if prune_appendages == 1 and ndimage is not None:
    mask = prune_side_appendages(mask, brain)

if atlas_prior is not None and ndimage is not None:
    mask = apply_atlas_prior(mask, brain, atlas_prior, atlas_dilate)

if slice_smooth == 1 and ndimage is not None:
    mask = smooth_slices_2d(mask, slice_kernel)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3, 3)))
    mask = ndimage.binary_closing(mask, structure=np.ones((5, 5, 5)))
    mask = ndimage.binary_fill_holes(mask)
    mask = keep_largest_cc(mask)

if surface_smooth == 1 and ndimage is not None:
    mask = smooth_surface_signed_distance(mask, surface_sigma)

mask_u8 = mask.astype(np.uint8)
nib.save(nib.Nifti1Image(mask_u8, nii.affine, nii.header), out_path)

head_vox = int(mask.sum())
brain_vox = int(brain.sum()) if brain is not None else 0
head_ratio = head_vox / max(total_vox, 1.0)
brain_head_ratio = (brain_vox / max(head_vox, 1.0)) if brain is not None else 0.0
synthstrip_used = 1 if brain is not None else 0
with open(qc_csv, "a", encoding="utf-8") as f:
    f.write(f"{case_name},{out_path},{brain_path if brain is not None else ''},{head_vox},{brain_vox},{head_ratio:.6f},{brain_head_ratio:.6f},{synthstrip_used}\n")
PY
}

export OUT_DIR
export MIN_INTENSITY
export OVERWRITE
export POST_PY
export RUN_SYNTHSTRIP
export QC_CSV
export TMP_DIR
export SLICE_SMOOTH
export SLICE_KERNEL
export PRUNE_APPENDAGES
export USE_ATLAS_PRIOR
export ATLAS_IMG
export ATLAS_MASK
export ATLAS_DILATE
export SURFACE_SMOOTH
export SURFACE_SIGMA
export -f run_one

if [[ "$NUM_JOBS" -le 1 ]]; then
  for f in "${FILES[@]}"; do
    run_one "$f"
  done
else
  printf "%s\n" "${FILES[@]}" | xargs -I{} -P "$NUM_JOBS" bash -c 'run_one "$@"' _ {}
fi

echo "[DONE] IXI masks written to: $OUT_DIR"
echo "[DONE] QC CSV: $QC_CSV"
