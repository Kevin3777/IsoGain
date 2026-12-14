#!/bin/bash
#SBATCH --job-name=t32-r6-m2-smoke
#SBATCH --partition=acd_ue
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r6/logs/t32_r6_m2_smoke_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r6/logs/t32_r6_m2_smoke_%j.err
set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T31="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
T32="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain"
R6="$T32/aligned_r6"
PYTHON="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
RUNNER="$R6/train_task32_aligned_r6.py"
INIT="$T31/aligned_r1/runs/T31-N-ALIGNED-S300-S380/recovery/rolling_1"
OUT="$R6/runs/iso_gain_m2_r6_smoke"

mkdir -p "$OUT" "$R6/logs"
export TMPDIR="/tmp/t32_r6_m2_smoke_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export PATH="$(dirname "$(readlink -f "$PYTHON")"):$(dirname "$PYTHON"):$PATH"

"$PYTHON" -u "$RUNNER" \
  --method iso_gain_m2 \
  --initial-checkpoint "$INIT" \
  --target-step 383 \
  --output-dir "$OUT" \
  --gain-constraint halfspace \
  --total-radius 0.5 \
  --alpha 0.5 \
  --intervention-interval 1 \
  --anchor-capacity 16 \
  --anchor-buffer-capacity 80 \
  --anchor-refresh-period 1 \
  --checkpoint-save-every 10 \
  --eval-steps 381,382,383 \
  --permanent-steps 383 \
  --soft-seconds 0 \
  --zero-perturbation-check-first-step \
  --resume
