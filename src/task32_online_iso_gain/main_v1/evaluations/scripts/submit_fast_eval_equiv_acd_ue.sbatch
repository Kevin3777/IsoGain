#!/usr/bin/env bash
#SBATCH --job-name=t32e-fast-equiv
#SBATCH --partition=acd_ue
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/evaluations/diagnostics/fast_eval_equiv_norm_s0_step500/equiv_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/evaluations/diagnostics/fast_eval_equiv_norm_s0_step500/equiv_%j.err
set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T31="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
M1="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain/main_v1"
PY="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
DIAG_DIR="$M1/evaluations/diagnostics/fast_eval_equiv_norm_s0_step500"
ARM_ID="T32-MAIN-NORM-S0-S400-S900_step500"
PROTOCOL="$M1/evaluations/manifests/task32_main_evaluation_protocol.json"

mkdir -p "$DIAG_DIR"
export TMPDIR="/data/user/ywang404/.t/${SLURM_JOB_ID:-$$}"
mkdir -p "$TMPDIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
unset VLLM_ATTENTION_BACKEND || true
export VLLM_CACHE_ROOT="$M1/evaluations/cache/equiv_${SLURM_JOB_ID:-$$}/vllm"
export TRITON_CACHE_DIR="$M1/evaluations/cache/equiv_${SLURM_JOB_ID:-$$}/triton"
export TORCHINDUCTOR_CACHE_DIR="$M1/evaluations/cache/equiv_${SLURM_JOB_ID:-$$}/inductor"
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

"$PY" -u "$M1/evaluations/scripts/evaluate_task32_main_fast.py" \
  --task-dir "$M1" \
  --protocol-path "$PROTOCOL" \
  --arm-id "$ARM_ID" \
  --output-dir "$DIAG_DIR" \
  --request-batch-size 4000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 1024 \
  --enable-prefix-caching

# Score into isolated DIAG_DIR only (using original score_task31_predictions.py which only writes to --arm-dir)
PYTHONPATH="$M1/evaluations/scripts:$T31/src" "$PY" -u "$T31/src/score_task31_predictions.py" \
  --task-dir "$M1" \
  --protocol-path "$PROTOCOL" \
  --arm-id "$ARM_ID" \
  --prediction-parts "$DIAG_DIR/prediction_parts" \
  --arm-dir "$DIAG_DIR" \
  --gold-path "$T31/data/processed/validation.jsonl"

"$PY" -u "$DIAG_DIR/compare_fast_vs_orig_eval.py"
