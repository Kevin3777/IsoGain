#!/bin/bash
#SBATCH --job-name=t32-r6-longrun
#SBATCH --partition=acd_u
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r6/logs/t32_r6_longrun_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r6/logs/t32_r6_longrun_%j.err
set -euo pipefail

# Template only — DO NOT submit until Fresh evaluation & R6 smoke are audited.
METHOD="${1:?method: standard|iso_gain_norm|iso_gain_m2}"
INIT_CKPT="${2:?path to Fresh/Parent complete checkpoint e.g. step_000300}"
TARGET_STEP="${3:?target step e.g. 900}"
OUT_DIR="${4:?output dir}"
EVAL_STEPS="${5:-300,320,340,360,380,400,500,600,700,800,900}"
PERM_STEPS="${6:-300,400,600,900}"
RESUME_FLAG="${7:-}"

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T32="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain"
R6="$T32/aligned_r6"
PYTHON="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
RUNNER="$R6/train_task32_aligned_r6.py"

mkdir -p "$OUT_DIR" "$R6/logs"
export TMPDIR="/tmp/t32_r6_${METHOD}_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export PATH="$(dirname "$(readlink -f "$PYTHON")"):$(dirname "$PYTHON"):$PATH"

"$PYTHON" -u "$RUNNER" \
  --method "$METHOD" \
  --initial-checkpoint "$INIT_CKPT" \
  --target-step "$TARGET_STEP" \
  --output-dir "$OUT_DIR" \
  --gain-constraint halfspace \
  --total-radius 0.5 \
  --alpha 0.5 \
  --intervention-interval 1 \
  --anchor-capacity 16 \
  --anchor-buffer-capacity 80 \
  --anchor-refresh-period 1 \
  --checkpoint-save-every 50 \
  --eval-steps "$EVAL_STEPS" \
  --permanent-steps "$PERM_STEPS" \
  --soft-seconds 0 \
  --no-zero-perturbation-check-first-step \
  ${RESUME_FLAG}
