#!/usr/bin/env bash
#SBATCH --job-name=t31-fresh-eval
#SBATCH --partition=debug
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/slurm/task31_fresh_eval_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/slurm/task31_fresh_eval_%j.err

set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
TASK="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
PY="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
EVAL="$TASK/src/evaluate_task31.py"
SCORER="$TASK/src/score_task31_predictions.py"
FRESH_PROTOCOL="$TASK/aligned_fresh_v1/evaluations/fresh_evaluation_protocol.json"
LEDGER="$TASK/evaluations/refill_submissions.csv"
LOCK="$TASK/evaluations/.refill_task31_debug.lock"
SLOT_LIMIT=4
MAX_SEQS="${TASK31_EVAL_MAX_SEQS:-512}"
GPU_UTIL="${TASK31_EVAL_GPU_MEMORY_UTILIZATION:-0.85}"
STOP_SECONDS="${TASK31_EVAL_STOP_AFTER_SECONDS:-1260}"

case "$MAX_SEQS" in
  256|512) ;;
  *) echo "TASK31_EVAL_MAX_SEQS must be 256 or 512 (got $MAX_SEQS)" >&2; exit 64 ;;
esac

if [[ "${TASK31_REFILL_WORKER:-0}" == "1" ]]; then
  JOB="${SLURM_JOB_ID:?worker must run under sbatch}"
  ARM_ID="${ARM_ID:?ARM_ID is required}"
  PROTOCOL_PATH="${PROTOCOL_PATH:?PROTOCOL_PATH is required}"
  OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
  WORK_MODE="${TASK31_EVAL_MODE:-GENERATE_OR_RESUME}"
  RUN_TMP_BASE="${SLURM_TMPDIR:-/tmp}"
  RUN_TMP="$RUN_TMP_BASE/t31e${JOB}"
  mkdir -p "$TASK/slurm" "$TASK/cache/$JOB"/{vllm,triton,inductor} "$RUN_TMP" \
    "$(dirname "$OUTPUT_DIR")" "$TASK/evaluations/refill_blocked"
  export TMPDIR="$RUN_TMP"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_ALLOW_INSECURE_SERIALIZATION=1
  unset VLLM_ATTENTION_BACKEND
  export VLLM_CACHE_ROOT="$TASK/cache/$JOB/vllm"
  export TRITON_CACHE_DIR="$TASK/cache/$JOB/triton"
  export TORCHINDUCTOR_CACHE_DIR="$TASK/cache/$JOB/inductor"

  echo "TASK31_EVAL_WORKER job=$JOB arm=$ARM_ID mode=$WORK_MODE protocol=$PROTOCOL_PATH output=$OUTPUT_DIR"
  echo "Python=$PY max_num_seqs=$MAX_SEQS request_batch=$MAX_SEQS gpu_memory_utilization=$GPU_UTIL stop_after_seconds=$STOP_SECONDS"
  "$PY" --version
  nvidia-smi
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 1 \
    > "$TASK/slurm/task31_eval_${JOB}.gpu.csv" 2>&1 &
  GPU_MONITOR=$!
  cleanup() { kill "$GPU_MONITOR" 2>/dev/null || true; wait "$GPU_MONITOR" 2>/dev/null || true; }
  trap cleanup EXIT

  set +e
  "$PY" -u "$EVAL" \
    --task-dir "$TASK" \
    --protocol-path "$PROTOCOL_PATH" \
    --arm-id "$ARM_ID" \
    --output-dir "$OUTPUT_DIR" \
    --request-batch-size "$MAX_SEQS" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 4096 \
    --max-num-seqs "$MAX_SEQS" \
    --stop-after-seconds "$STOP_SECONDS"
  RC=$?
  set -e

  if [[ "$RC" -eq 0 ]]; then
    echo "TASK31_EVAL_WORKER_COMPLETE job=$JOB arm=$ARM_ID"
    if [[ ! -s "$OUTPUT_DIR/summary.json" ]] || ! grep -q '"status": "SCORED"' "$OUTPUT_DIR/summary.json"; then
      set +e
      "$PY" -u "$SCORER" \
        --task-dir "$TASK" \
        --protocol-path "$PROTOCOL_PATH" \
        --arm-id "$ARM_ID" \
        --prediction-parts "$OUTPUT_DIR/prediction_parts" \
        --arm-dir "$OUTPUT_DIR"
      SCORE_RC=$?
      set -e
      if [[ "$SCORE_RC" -eq 0 ]]; then
        echo "TASK31_EVAL_SCORED job=$JOB arm=$ARM_ID"
      else
        SCORE_BLOCK="$TASK/evaluations/refill_scoring_blocked/${ARM_ID}.json"
        mkdir -p "$(dirname "$SCORE_BLOCK")"
        printf '{"status":"SCORING_ERROR","arm_id":"%s","job_id":"%s","exit_code":%s}\n' \
          "$ARM_ID" "$JOB" "$SCORE_RC" > "$SCORE_BLOCK.tmp.$JOB"
        mv -f "$SCORE_BLOCK.tmp.$JOB" "$SCORE_BLOCK"
        echo "TASK31_EVAL_SCORING_ERROR job=$JOB arm=$ARM_ID exit=$SCORE_RC" >&2
      fi
    else
      echo "TASK31_EVAL_SCORE_ALREADY_PRESENT arm=$ARM_ID"
    fi
  elif [[ "$RC" -eq 75 ]]; then
    echo "TASK31_EVAL_WORKER_SAFE_PARTIAL job=$JOB arm=$ARM_ID; existing gzip chunks are resumable"
  else
    BLOCK="$TASK/evaluations/refill_blocked/${ARM_ID}.json"
    BLOCK_TMP="$BLOCK.tmp.$JOB"
    printf '{"status":"BLOCKED_AFTER_WORKER_ERROR","arm_id":"%s","job_id":"%s","exit_code":%s,"log":"%s"}\n' \
      "$ARM_ID" "$JOB" "$RC" "$TASK/slurm/task31_eval_${JOB}.err" > "$BLOCK_TMP"
    mv -f "$BLOCK_TMP" "$BLOCK"
    echo "TASK31_EVAL_WORKER_ERROR job=$JOB arm=$ARM_ID exit=$RC; refill blocked pending review" >&2
  fi
  exit "$RC"
fi

# Controller mode is a short, idempotent invocation on the login node.
# No sleep loop runs on HPC; call this script once per Windows timer tick.
mkdir -p "$TASK/evaluations" "$TASK/slurm"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "another refill invocation owns the lock; exiting without submission"
  exit 0
fi

if [[ ! -x "$PY" || ! -s "$EVAL" || ! -s "$FRESH_PROTOCOL" ]]; then
  echo "required Python, evaluator, or frozen protocol file is missing" >&2
  exit 2
fi

QUEUE_FILE=$(mktemp "$TASK/evaluations/.debug_queue.XXXXXX")
PLAN_FILE=$(mktemp "$TASK/evaluations/.debug_plan.XXXXXX")
trap 'rm -f "$QUEUE_FILE" "$PLAN_FILE"' EXIT
squeue -h -r -u "$USER" -p debug \
  --states=PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED \
  -o '%i|%j' > "$QUEUE_FILE"
CUR=$(awk 'NF { n++ } END { print n+0 }' "$QUEUE_FILE")
AVAILABLE=$((SLOT_LIMIT - CUR))
if (( AVAILABLE < 0 )); then AVAILABLE=0; fi

"$PY" - "$TASK" "$FRESH_PROTOCOL" > "$PLAN_FILE" <<'PY' 
import json, re, sys
from pathlib import Path

task = Path(sys.argv[1])
protocol_paths = [Path(sys.argv[2])]
priority = {
    "BASE_step000": 0,
    "T31-N_step100": 10,
    "T31-N_step200": 20,
    "T31-H_step100": 30,
    "T31-N_step300": 22,
    "T31-N_step340_terminal_instability_diagnostic": 23,
    "T31-N_step350_terminal_instability_diagnostic": 24,
    "T31-H_step120": 40,
    "T31-H_step135_terminal_instability_diagnostic": 45,
    "T31-H_step100_noop": 50,
}
rows = []
seen = set()
for protocol_path in protocol_paths:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_GPU_EVALUATION":
        raise SystemExit(f"not a frozen evaluation protocol: {protocol_path}")
    if protocol.get("dataset_id") != "RECONSTRUCTED_VALIDATION_SET":
        raise SystemExit(f"unexpected dataset in {protocol_path}")
    if protocol.get("question_count") != 500 or protocol.get("samples_per_question") != 32:
        raise SystemExit(f"unexpected request grid in {protocol_path}")
    if protocol.get("request_count_per_arm") != 16000 or protocol.get("arm_count") != len(protocol.get("arms", [])):
        raise SystemExit(f"inconsistent arm/request count in {protocol_path}")
    for arm in protocol["arms"]:
        arm_id = arm["arm_id"]
        if arm_id in seen:
            raise SystemExit(f"duplicate arm ID across protocols: {arm_id}")
        seen.add(arm_id)
        model_path = Path(arm["model_path"])
        if not model_path.is_absolute():
            model_path = task / model_path
        if not model_path.is_dir():
            continue
        step = int(arm["checkpoint_step"])
        if step > 0:
            marker_path = model_path / "complete.json"
            if marker_path.is_file():
                try:
                    marker = json.loads(marker_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if marker.get("complete") is not True or int(marker.get("step", -1)) != step:
                    continue
            else:
                ready_path = model_path / "EVAL_READY.json"
                if not ready_path.is_file():
                    continue
                try:
                    ready = json.loads(ready_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if int(ready.get("step", -1)) != step or ready.get("kind") != "lightweight_eval_checkpoint":
                    continue
        if not (model_path / "config.json").is_file():
            continue
        if not ((model_path / "model.safetensors").is_file() or (model_path / "model.safetensors.index.json").is_file()):
            continue

        out_dir = task / "evaluations" / "predictions" / arm_id
        complete_path = out_dir / "complete.json"
        mode = "GENERATE_OR_RESUME"
        if complete_path.is_file():
            try:
                complete = json.loads(complete_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (complete.get("status") == "COMPLETE"
                    and complete.get("request_count") == 16000
                    and complete.get("unique_request_count") == 16000):
                summary_path = out_dir / "summary.json"
                if summary_path.is_file():
                    try:
                        summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    except Exception:
                        summary = {}
                    if summary.get("status") == "SCORED":
                        continue
                if (task / "evaluations" / "refill_scoring_blocked" / f"{arm_id}.json").exists():
                    continue
                mode = "FINALIZE_AND_SCORE"
            # A contradictory completion marker is never auto-overwritten.
            continue
        if (task / "evaluations" / "refill_blocked" / f"{arm_id}.json").exists():
            continue

        rank = priority.get(arm_id)
        if rank is None:
            run_id = str(arm.get("run_id", ""))
            if run_id.startswith("T31-N-ALIGNED-FRESH-S"):
                rank = 500 + step
            else:
                rank = 1000 + step if run_id == "T31-N" else 2000 + step
        run_id = str(arm.get("run_id", ""))
        rows.append((rank, run_id, step, arm_id, str(protocol_path), str(out_dir), mode))

for row in sorted(rows):
    print("\t".join(map(str, row)))
PY

echo "debug_qos_slot_count=$CUR slot_limit=$SLOT_LIMIT refill_capacity=$AVAILABLE"
echo "array_note=MaxArraySize=1001; --array syntax is supported, but debug_qos MaxTRESPU limits this user to gpu=1, so %4 cannot provide four concurrent GPUs"

declare -A ACTIVE_NAMES=()
while IFS='|' read -r jid jname; do
  [[ -n "${jid:-}" ]] || continue
  ACTIVE_NAMES["$jname"]=1
done < "$QUEUE_FILE"

if (( AVAILABLE == 0 )); then
  echo "no refill: four or more Debug jobs are already pending/running"
  exit 0
fi

SUBMITTED=0
while IFS=$'\t' read -r rank run_id step arm_id protocol_path out_dir mode; do
  [[ -n "${arm_id:-}" ]] || continue
  job_name="t31e-${arm_id//_/-}"
  if [[ -n "${ACTIVE_NAMES[$job_name]+x}" ]]; then
    continue
  fi
  if [[ "${1:-}" == "--dry-run" ]]; then
    echo "DRY_RUN priority=$rank mode=$mode job=$job_name arm=$arm_id output=$out_dir"
    ((SUBMITTED+=1))
    ((SUBMITTED >= AVAILABLE)) && break
    continue
  fi
  export_spec="ALL,TASK31_REFILL_WORKER=1,ARM_ID=$arm_id,PROTOCOL_PATH=$protocol_path,OUTPUT_DIR=$out_dir,TASK31_EVAL_MODE=$mode,TASK31_EVAL_MAX_SEQS=$MAX_SEQS,TASK31_EVAL_GPU_MEMORY_UTILIZATION=$GPU_UTIL,TASK31_EVAL_STOP_AFTER_SECONDS=$STOP_SECONDS"
  if ! submit_out=$(sbatch --parsable --job-name="$job_name" --export="$export_spec" "$(readlink -f "$0")" 2>&1); then
    echo "SUBMIT_FAILED arm=$arm_id message=$submit_out" >&2
    break
  fi
  job_id=${submit_out%%;*}
  if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
    echo "SUBMIT_FAILED arm=$arm_id unexpected_sbatch_output=$submit_out" >&2
    break
  fi
  if [[ ! -f "$LEDGER" ]]; then
    printf 'job_id,submitted_at,arm_id,protocol_path,output_dir,max_num_seqs,gpu_memory_utilization,stop_after_seconds\n' > "$LEDGER"
  fi
  printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$job_id" "$(date -Is)" "$arm_id" "$protocol_path" "$out_dir" "$MAX_SEQS" "$GPU_UTIL" "$STOP_SECONDS" >> "$LEDGER"
  echo "SUBMITTED job_id=$job_id priority=$rank mode=$mode arm=$arm_id output=$out_dir"
  ACTIVE_NAMES["$job_name"]=1
  ((SUBMITTED+=1))
  ((SUBMITTED >= AVAILABLE)) && break
done < "$PLAN_FILE"

if (( SUBMITTED == 0 )); then
  echo "no eligible missing checkpoint evaluation found"
fi
