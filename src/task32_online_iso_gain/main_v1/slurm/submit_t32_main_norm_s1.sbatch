#!/bin/bash
#SBATCH --job-name=t32-norm-s1
#SBATCH --partition=acd_ue
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/logs/t32_main_norm_s1_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/logs/t32_main_norm_s1_%j.err
set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T31="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
T32="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain"
M1="$T32/main_v1"
PYTHON="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
RUNNER="$M1/train_task32_main.py"
INIT="$T31/aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S1/checkpoints/step_000400"
OUT="$M1/runs/T32-MAIN-NORM-S1-S400-S900"

mkdir -p "$OUT" "$M1/logs"
export TMPDIR="/tmp/t32_main_norm_s1_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export PATH="$(dirname "$(readlink -f "$PYTHON")"):$(dirname "$PYTHON"):$PATH"

"$PYTHON" -u "$RUNNER" \
  --method iso_gain_norm \
  --run-id T32-MAIN-NORM-S1-S400-S900 \
  --initial-checkpoint "$INIT" \
  --target-step 900 \
  --output-dir "$OUT" \
  --gain-constraint halfspace \
  --total-radius 0.5 \
  --alpha 0.5 \
  --intervention-interval 1 \
  --anchor-capacity 16 \
  --anchor-buffer-capacity 80 \
  --anchor-refresh-period 1 \
  --detailed-diagnostic-interval 20 \
  --checkpoint-save-every 10000 \
  --eval-steps 500,600,700,800,900 \
  --permanent-steps 500,600,700,800,900 \
  --soft-seconds 0 \
  --no-zero-perturbation-check-first-step
