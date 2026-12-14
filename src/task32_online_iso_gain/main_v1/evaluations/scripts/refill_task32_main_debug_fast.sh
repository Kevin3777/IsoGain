#!/usr/bin/env bash
#SBATCH --job-name=t32-main-eval
#SBATCH --partition=debug
#SBATCH --account=ywang404
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/evaluations/logs/t32_main_eval_%j.out
#SBATCH --error=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/evaluations/logs/t32_main_eval_%j.err

set -euo pipefail

ROOT=/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR
T31="$ROOT/artifacts/p1b1_v2/task31_forgetting_environment"
M1="$ROOT/artifacts/p1b1_v2/task32_online_iso_gain/main_v1"
PY="$ROOT/artifacts/p1b1_v2/task16_p1_direct_grpo/env/bin/python"
EVAL="$M1/evaluations/scripts/evaluate_task32_main_fast.py"
SCORER="$M1/evaluations/scripts/score_task32_main.py"
STATS="$M1/evaluations/scripts/compute_task32_main_eval_stats.py"
PROTOCOL="$M1/evaluations/manifests/task32_main_evaluation_protocol.json"
LEDGER="$M1/evaluations/refill_submissions.csv"
STATUS_JSON="$M1/evaluations/eval_progress_ledger.json"
LOCK="$M1/evaluations/.refill_t32_main_debug.lock"

SLOT_LIMIT=5
MAX_SEQS="${TASK32_EVAL_MAX_SEQS:-1024}"
REQ_BATCH="${TASK32_EVAL_REQ_BATCH:-4000}"
GPU_UTIL="${TASK32_EVAL_GPU_MEMORY_UTILIZATION:-0.90}"
STOP_SECONDS="${TASK32_EVAL_STOP_AFTER_SECONDS:-1260}"

if [[ "${TASK32_EVAL_WORKER:-0}" == "1" ]]; then
  JOB="${SLURM_JOB_ID:?worker must run under sbatch}"
  ARM_ID="${ARM_ID:?ARM_ID is required}"
  PROTOCOL_PATH="${PROTOCOL_PATH:?PROTOCOL_PATH is required}"
  OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
  RUN_TMP="/data/user/ywang404/.t/t32e${JOB}"
  mkdir -p "$M1/evaluations/logs" "$M1/evaluations/cache/$JOB"/{vllm,triton,inductor} "$RUN_TMP" \
    "$(dirname "$OUTPUT_DIR")" "$M1/evaluations/refill_blocked"
  export TMPDIR="$RUN_TMP"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_ALLOW_INSECURE_SERIALIZATION=1
  unset VLLM_ATTENTION_BACKEND || true
  export VLLM_CACHE_ROOT="$M1/evaluations/cache/$JOB/vllm"
  export TRITON_CACHE_DIR="$M1/evaluations/cache/$JOB/triton"
  export TORCHINDUCTOR_CACHE_DIR="$M1/evaluations/cache/$JOB/inductor"

  echo "TASK32_MAIN_EVAL_WORKER job=$JOB arm=$ARM_ID output=$OUTPUT_DIR"
  nvidia-smi

  set +e
  "$PY" -u "$EVAL" \
    --task-dir "$M1" \
    --protocol-path "$PROTOCOL_PATH" \
    --arm-id "$ARM_ID" \
    --output-dir "$OUTPUT_DIR" \
    --request-batch-size "$REQ_BATCH" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 4096 \
    --max-num-seqs "$MAX_SEQS" \
    --enable-prefix-caching \
    --stop-after-seconds "$STOP_SECONDS"
  RC=$?
  set -e

  if [[ "$RC" -eq 0 ]]; then
    echo "TASK32_MAIN_EVAL_WORKER_COMPLETE job=$JOB arm=$ARM_ID"
    if [[ ! -s "$OUTPUT_DIR/summary.json" ]] || ! grep -q '"status": "SCORED"' "$OUTPUT_DIR/summary.json"; then
      set +e
      "$PY" -u "$SCORER" \
        --task-dir "$M1" \
        --protocol-path "$PROTOCOL_PATH" \
        --arm-id "$ARM_ID" \
        --prediction-parts "$OUTPUT_DIR/prediction_parts" \
        --arm-dir "$OUTPUT_DIR" \
        --gold-path "$T31/data/processed/validation.jsonl"
      SCORE_RC=$?
      set -e
      if [[ "$SCORE_RC" -eq 0 ]]; then
        echo "TASK32_MAIN_EVAL_SCORED job=$JOB arm=$ARM_ID"
        "$PY" -u "$STATS" || true
      else
        mkdir -p "$M1/evaluations/refill_scoring_blocked"
        printf '{"status":"SCORING_ERROR","arm_id":"%s","job_id":"%s","exit_code":%s}\n' \
          "$ARM_ID" "$JOB" "$SCORE_RC" > "$M1/evaluations/refill_scoring_blocked/${ARM_ID}.json"
      fi
    fi
  elif [[ "$RC" -eq 75 ]]; then
    echo "TASK32_MAIN_EVAL_WORKER_SAFE_PARTIAL job=$JOB arm=$ARM_ID"
  else
    printf '{"status":"BLOCKED_AFTER_WORKER_ERROR","arm_id":"%s","job_id":"%s","exit_code":%s}\n' \
      "$ARM_ID" "$JOB" "$RC" > "$M1/evaluations/refill_blocked/${ARM_ID}.json"
  fi
  exit "$RC"
fi

# Controller mode (idempotent)
mkdir -p "$M1/evaluations/logs" "$M1/evaluations/predictions" "$M1/evaluations/scored"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "LOCKED_BY_ANOTHER_CONTROLLER"
  exit 0
fi

QUEUE_FILE=$(mktemp "$M1/evaluations/.debug_queue.XXXXXX")
PLAN_FILE=$(mktemp "$M1/evaluations/.debug_plan.XXXXXX")
trap 'rm -f "$QUEUE_FILE" "$PLAN_FILE"' EXIT
squeue -h -r -u "$USER" -p debug \
  --states=PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED \
  -o '%i|%j|%T' > "$QUEUE_FILE"
CUR=$(awk 'NF { n++ } END { print n+0 }' "$QUEUE_FILE")
AVAILABLE=$((SLOT_LIMIT - CUR))
if (( AVAILABLE < 0 )); then AVAILABLE=0; fi

"$PY" - "$M1" "$PROTOCOL" "$QUEUE_FILE" "$STATUS_JSON" > "$PLAN_FILE" <<'PY'
import gzip, json, sys
from pathlib import Path

m1 = Path(sys.argv[1])
proto = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
queue_lines = [l.strip() for l in Path(sys.argv[3]).read_text(encoding="utf-8").splitlines() if l.strip()]
status_out = Path(sys.argv[4])

active_by_name = {}
for l in queue_lines:
    parts = l.split("|")
    if len(parts) >= 2:
        active_by_name[parts[1]] = parts[0]

# Scan 9 runs progress
runs_progress = {}
for run_id in sorted({a["run_id"] for a in proto["arms"]}):
    rdir = m1 / "runs" / run_id
    step = 400
    mfile = rdir / "metrics.jsonl"
    if mfile.is_file():
        lines = [x for x in mfile.read_text(encoding="utf-8").splitlines() if x.strip()]
        if lines:
            step = json.loads(lines[-1]).get("global_step", 400)
    ev_ckpts = sorted([p.name for p in (rdir / "eval_checkpoints").glob("step_*") if (p / "EVAL_READY.json").is_file()]) if (rdir / "eval_checkpoints").is_dir() else []
    runs_progress[run_id] = {"current_step": step, "published_eval_checkpoints": ev_ckpts}

ledger_rows = []
eligible_plan = []
for arm in proto["arms"]:
    arm_id = arm["arm_id"]
    jname = arm["short_job_tag"]
    step = int(arm["checkpoint_step"])
    model_path = Path(arm["model_path"])
    out_dir = m1 / "evaluations/predictions" / arm_id
    complete_p = out_dir / "complete.json"
    summary_p = out_dir / "summary.json"
    parts_dir = out_dir / "prediction_parts"

    published = (
        model_path.is_dir()
        and (model_path / "EVAL_READY.json").is_file()
        and (model_path / "config.json").is_file()
        and (model_path / "model.safetensors").is_file()
    )

    state = "NOT_PUBLISHED"
    completed_reqs = 0
    if parts_dir.is_dir():
        for pp in parts_dir.glob("part_*.jsonl.gz"):
            try:
                with gzip.open(pp, "rt", encoding="utf-8") as gf:
                    completed_reqs += sum(1 for ln in gf if ln.strip())
            except Exception:
                pass

    if summary_p.is_file() and complete_p.is_file():
        try:
            c = json.loads(complete_p.read_text())
            s = json.loads(summary_p.read_text())
            if c.get("status") == "COMPLETE" and c.get("unique_request_count") == 16000 and s.get("status") == "SCORED":
                state = "COMPLETED_SCORED"
                completed_reqs = 16000
        except Exception:
            state = "ERROR_METADATA"
    elif complete_p.is_file():
        state = "COMPLETE_UNSCORED"
        completed_reqs = 16000
    elif jname in active_by_name:
        state = f"ACTIVE_JOB:{active_by_name[jname]}"
    elif published:
        if (m1 / "evaluations/refill_blocked" / f"{arm_id}.json").exists():
            state = "BLOCKED"
        elif completed_reqs > 0:
            state = "PARTIAL_READY"
        else:
            state = "NEW_READY"

    ledger_rows.append({
        "arm_id": arm_id, "run_id": arm["run_id"], "method": arm["method"],
        "seed": arm["training_seed"], "step": step, "short_job_tag": jname,
        "published": published, "state": state, "completed_requests": completed_reqs,
        "remaining_requests": max(0, 16000 - completed_reqs),
    })

    if state in ("COMPLETE_UNSCORED", "PARTIAL_READY", "NEW_READY"):
        mode = "FINALIZE_AND_SCORE" if state == "COMPLETE_UNSCORED" else "GENERATE_OR_RESUME"
        eligible_plan.append((int(arm["priority_rank"]), arm_id, jname, str(out_dir), mode, completed_reqs))

status_out.write_text(json.dumps({
    "runs_progress": runs_progress,
    "summary_counts": {
        "total_arms": len(ledger_rows),
        "completed_scored": sum(1 for r in ledger_rows if r["state"] == "COMPLETED_SCORED"),
        "active": sum(1 for r in ledger_rows if r["state"].startswith("ACTIVE_JOB:")),
        "partial_ready": sum(1 for r in ledger_rows if r["state"] == "PARTIAL_READY"),
        "new_ready": sum(1 for r in ledger_rows if r["state"] == "NEW_READY"),
        "not_published": sum(1 for r in ledger_rows if r["state"] == "NOT_PUBLISHED"),
    },
    "arms": ledger_rows,
}, indent=2), encoding="utf-8")

for row in sorted(eligible_plan):
    print("\t".join(map(str, row)))
PY

echo "debug_queue_used=$CUR slot_limit=$SLOT_LIMIT available_slots=$AVAILABLE"
if (( AVAILABLE == 0 )); then
  echo "DEBUG_QUEUE_FULL_NO_SUBMIT"
  exit 0
fi

SUBMITTED=0
while IFS=$'\t' read -r rank arm_id jname out_dir mode completed_reqs; do
  [[ -n "${arm_id:-}" ]] || continue
  if [[ "${1:-}" == "--dry-run" ]]; then
    echo "DRY_RUN rank=$rank arm=$arm_id job=$jname mode=$mode completed=$completed_reqs"
    ((SUBMITTED+=1))
    ((SUBMITTED >= AVAILABLE)) && break
    continue
  fi
  export_spec="ALL,TASK32_EVAL_WORKER=1,ARM_ID=$arm_id,PROTOCOL_PATH=$PROTOCOL,OUTPUT_DIR=$out_dir,TASK32_EVAL_MAX_SEQS=$MAX_SEQS,TASK32_EVAL_REQ_BATCH=$REQ_BATCH,TASK32_EVAL_GPU_MEMORY_UTILIZATION=$GPU_UTIL,TASK32_EVAL_STOP_AFTER_SECONDS=$STOP_SECONDS"
  if ! submit_out=$(sbatch --parsable --job-name="$jname" --export="$export_spec" "$(readlink -f "$0")" 2>&1); then
    echo "SUBMIT_FAILED arm=$arm_id message=$submit_out" >&2
    break
  fi
  job_id=${submit_out%%;*}
  if [[ ! -f "$LEDGER" ]]; then
    printf 'job_id,submitted_at,arm_id,short_job_tag,mode,completed_before,output_dir\n' > "$LEDGER"
  fi
  printf '%s,%s,%s,%s,%s,%s,%s\n' \
    "$job_id" "$(date -Is)" "$arm_id" "$jname" "$mode" "$completed_reqs" "$out_dir" >> "$LEDGER"
  echo "SUBMITTED job_id=$job_id arm=$arm_id job_name=$jname mode=$mode remaining=$((16000 - completed_reqs))"
  ((SUBMITTED+=1))
  ((SUBMITTED >= AVAILABLE)) && break
done < "$PLAN_FILE"

if (( SUBMITTED == 0 )); then
  echo "NO_ELIGIBLE_NEW_EVAL"
fi
