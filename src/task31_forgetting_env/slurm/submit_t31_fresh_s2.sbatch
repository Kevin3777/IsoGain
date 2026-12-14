#!/bin/bash
#SBATCH --job-name=t31-fresh-s2
#SBATCH --partition=acd_u
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/aligned_fresh_v1/logs/t31_fresh_s2_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/aligned_fresh_v1/logs/t31_fresh_s2_%j.err
set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T31="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
AF="$T31/aligned_fresh_v1"
PYTHON="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
RUNNER="$AF/src/train_task31_dr_grpo_aligned_r1.py"
OUT="$AF/runs/T31-N-ALIGNED-FRESH-S2"

mkdir -p "$OUT" "$AF/logs"
export TMPDIR="/tmp/t31_fresh_s2_${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export PATH="$(dirname "$(readlink -f "$PYTHON")"):$(dirname "$PYTHON"):$PATH"

"$PYTHON" -u "$RUNNER" \
  --run_id T31-N-ALIGNED-FRESH-S2 \
  --model_path "$ROOT/models/Qwen3-0.6B-Base" \
  --questions_path "$T31/data/processed/train.jsonl" \
  --output_dir "$OUT" \
  --seed 2 \
  --lr 1e-6 \
  --target_steps 900 \
  --objective_mode official_aligned \
  --old_logprob_mode actor_recomputed \
  --clip_ratio_c 3.0 \
  --length_protection_mode strict \
  --eval_steps 0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,340,360,380,400,500,600,700,800,900 \
  --output_run_identity T31-N-ALIGNED-FRESH-S2
