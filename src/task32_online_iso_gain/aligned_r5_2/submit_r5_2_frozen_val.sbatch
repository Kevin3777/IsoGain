#!/bin/bash
#SBATCH --job-name=t32-r52-val
#SBATCH --partition=acd_ue
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r5_2/logs/t32_r52_val_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/aligned_r5_2/logs/t32_r52_val_%j.err
set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T32="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain"
PYTHON="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PATH="$(dirname "$(readlink -f "$PYTHON")"):$(dirname "$PYTHON"):$PATH"

"$PYTHON" -u "$T32/aligned_r5_2/reports/run_r5_2_frozen_val.py"
