#!/usr/bin/env python3
"""Validate/freeze one complete Task31 prediction arm, then score it against Gold."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from evaluate_task32_main import (
    DATASET_ID,
    expected_requests,
    load_no_gold_prompts,
    load_protocol,
)


TASK = Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment")
SCORER_DIR = TASK / "upstream/beyond-chance/examples/agn"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def pass_at_k(correct: int, n: int, k: int) -> float:
    if not 0 <= correct <= n or not 1 <= k <= n:
        raise ValueError("invalid pass@k arguments")
    if n - correct < k:
        return 1.0
    return 1.0 - math.comb(n - correct, k) / math.comb(n, k)


def validate_and_freeze(
    task: Path, arm_id: str, prediction_parts: Path, arm_dir: Path, protocol_path: Path
) -> tuple[dict, list[dict], list[dict]]:
    protocol, arm = load_protocol(protocol_path, arm_id)
    prompts = load_no_gold_prompts(task / "evaluations/validation_prompts_no_gold.jsonl")
    complete_path = arm_dir / "complete.json"
    if not complete_path.is_file():
        raise ValueError("arm is not marked complete; refusing to read Gold")
    complete = json.loads(complete_path.read_text(encoding="utf-8"))
    expected_count = int(protocol["request_count_per_arm"])
    if complete.get("status") != "COMPLETE" or complete.get("request_count") != expected_count:
        raise ValueError("complete.json does not certify the frozen request count")

    expected = {row["request_id"]: row for row in expected_requests(arm, prompts)}
    seen: dict[str, dict] = {}
    part_paths = sorted(prediction_parts.glob("part_*.jsonl.gz"))
    if len(part_paths) != int(complete.get("part_count", -1)):
        raise ValueError("published prediction chunk count differs from complete.json")
    for part_path in part_paths:
        with gzip.open(part_path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = row.get("request_id")
                template = expected.get(rid)
                if template is None:
                    raise ValueError(f"unknown request ID at {part_path}:{line_number}: {rid}")
                if rid in seen:
                    raise ValueError(f"duplicate request ID at {part_path}:{line_number}: {rid}")
                for key, value in template.items():
                    if row.get(key) != value:
                        raise ValueError(f"request metadata mismatch at {part_path}:{line_number}: {key}")
                if not isinstance(row.get("generated_text"), str):
                    raise ValueError(f"missing generated_text at {part_path}:{line_number}")
                token_ids = row.get("response_token_ids")
                if not isinstance(token_ids, list) or len(token_ids) != row.get("response_token_count"):
                    raise ValueError(f"invalid token ID list/count at {part_path}:{line_number}")
                seen[rid] = row
    missing = set(expected) - set(seen)
    if missing or len(seen) != expected_count:
        raise ValueError(f"coverage mismatch: found={len(seen)} expected={expected_count} missing={len(missing)}")
    per_question = Counter(row["question_id"] for row in seen.values())
    if len(per_question) != 500 or any(count != 32 for count in per_question.values()):
        raise ValueError("each of 500 questions must have exactly 32 requests")

    # This marker is written before the validation Gold file is opened.
    frozen = {
        "status": "PREDICTIONS_FROZEN",
        "arm_id": arm_id,
        "dataset_id": DATASET_ID,
        "request_count": expected_count,
        "unique_request_count": len(seen),
        "question_count": len(per_question),
        "samples_per_question": 32,
        "prediction_parts": str(prediction_parts.resolve()),
        "part_count": len(part_paths),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_opened": False,
    }
    atomic_json(arm_dir / "prediction_frozen.json", frozen)
    return protocol, prompts, list(seen.values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", default=str(TASK))
    parser.add_argument("--arm-id", required=True)
    parser.add_argument("--protocol-path", default="")
    parser.add_argument("--prediction-parts", default="")
    parser.add_argument("--arm-dir", default="")
    parser.add_argument("--gold-path", default="")
    args = parser.parse_args()
    task = Path(args.task_dir)
    protocol_path = Path(args.protocol_path) if args.protocol_path else task / "evaluations/evaluation_protocol.json"
    arm_dir = Path(args.arm_dir) if args.arm_dir else task / "evaluations/predictions" / args.arm_id
    prediction_parts = Path(args.prediction_parts) if args.prediction_parts else arm_dir / "prediction_parts"

    # Validate full request coverage and freeze predictions before reading any Gold labels.
    _, prompts, predictions = validate_and_freeze(task, args.arm_id, prediction_parts, arm_dir, protocol_path)
    gold_path = Path(args.gold_path) if args.gold_path else TASK / "data/processed/validation.jsonl"
    gold_rows = []
    with gold_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                gold_rows.append(json.loads(line))
    if len(gold_rows) != 500:
        raise ValueError(f"expected 500 validation Gold rows, found {len(gold_rows)}")
    gold_by_id = {str(row["question_id"]): row for row in gold_rows}
    if len(gold_by_id) != 500:
        raise ValueError("duplicate validation Gold question IDs")
    if {str(row["question_id"]) for row in gold_rows} != {str(row["question_id"]) for row in prompts}:
        raise ValueError("Gold and no-Gold prompt question sets differ")

    sys.path.insert(0, str(SCORER_DIR))
    import score as official_score

    per_q: dict[str, list[dict]] = defaultdict(list)
    scored_path = arm_dir / "scored_predictions.jsonl.gz"
    valid = invalid = scorer_errors = truncations = total_tokens = 0
    with gzip.open(scored_path, "wt", encoding="utf-8", newline="\n", compresslevel=4) as output:
        for row in predictions:
            gold = gold_by_id[row["question_id"]]
            try:
                detail = official_score.score_detail(
                    gold["data_source"], row["generated_text"], str(gold["reference_answer"])
                )
                reward = float(detail["score"])
                if reward not in (0.0, 1.0):
                    raise ValueError(f"non-binary score: {reward}")
                scorer_error = None
                tier = detail.get("tier")
            except Exception as exc:
                reward, tier = 0.0, None
                scorer_error = f"{type(exc).__name__}: {exc}"
                scorer_errors += 1
            good = reward == 1.0
            is_valid = tier is not None and scorer_error is None
            valid += int(is_valid)
            invalid += int(not is_valid)
            token_count = int(row["response_token_count"])
            total_tokens += token_count
            trunc = bool(row.get("truncated_at_cap", False)) or row.get("finish_reason") == "length"
            truncations += int(trunc)
            scored = {
                "request_id": row["request_id"], "arm_id": args.arm_id,
                "question_id": row["question_id"], "sample_index": row["sample_index"],
                "sampling_seed": row["sampling_seed"], "reward": reward,
                "format_valid": is_valid, "semantic_correct": good,
                "response_token_count": token_count, "finish_reason": row.get("finish_reason"),
                "truncated_at_cap": trunc, "scorer_error": scorer_error,
                "scoring_metadata": detail if scorer_error is None else None,
            }
            output.write(json.dumps(scored, ensure_ascii=False, allow_nan=False) + "\n")
            per_q[row["question_id"]].append(scored)
        output.flush()
        os.fsync(output.fileno())

    question_meta = {str(row["question_id"]): row for row in prompts}
    q_csv = arm_dir / "per_question_metrics.csv"
    fields = [
        "arm_id", "question_id", "level_label", "source_row_index", "n", "correct_count",
        "accuracy", "pass_at_1", "pass_at_4", "pass_at_8", "pass_at_16", "pass_at_32",
        "format_invalid_count", "truncated_count", "mean_response_tokens",
    ]
    overall_correct = 0
    with q_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for qid in [str(row["question_id"]) for row in prompts]:
            samples = per_q[qid]
            if len(samples) != 32:
                raise ValueError(f"question has {len(samples)} predictions: {qid}")
            correct = sum(int(x["semantic_correct"]) for x in samples)
            overall_correct += correct
            meta = question_meta[qid]
            writer.writerow({
                "arm_id": args.arm_id, "question_id": qid, "level_label": meta["level_label"],
                "source_row_index": meta["source_row_index"], "n": 32, "correct_count": correct,
                "accuracy": correct / 32,
                "pass_at_1": pass_at_k(correct, 32, 1),
                "pass_at_4": pass_at_k(correct, 32, 4),
                "pass_at_8": pass_at_k(correct, 32, 8),
                "pass_at_16": pass_at_k(correct, 32, 16),
                "pass_at_32": pass_at_k(correct, 32, 32),
                "format_invalid_count": sum(not x["format_valid"] for x in samples),
                "truncated_count": sum(x["truncated_at_cap"] for x in samples),
                "mean_response_tokens": sum(x["response_token_count"] for x in samples) / 32,
            })
    summary = {
        "status": "SCORED",
        "arm_id": args.arm_id,
        "question_count": 500,
        "request_count": len(predictions),
        "correct_count": overall_correct,
        "accuracy": overall_correct / len(predictions),
        "pass_at_1_mean_per_question": overall_correct / len(predictions),
        "pass_at_4_mean_per_question": sum(pass_at_k(sum(int(x["semantic_correct"]) for x in per_q[str(q["question_id"])]), 32, 4) for q in prompts) / 500,
        "pass_at_8_mean_per_question": sum(pass_at_k(sum(int(x["semantic_correct"]) for x in per_q[str(q["question_id"])]), 32, 8) for q in prompts) / 500,
        "pass_at_16_mean_per_question": sum(pass_at_k(sum(int(x["semantic_correct"]) for x in per_q[str(q["question_id"])]), 32, 16) for q in prompts) / 500,
        "pass_at_32_mean_per_question": sum(pass_at_k(sum(int(x["semantic_correct"]) for x in per_q[str(q["question_id"])]), 32, 32) for q in prompts) / 500,
        "format_invalid_count": invalid,
        "scorer_exception_count": scorer_errors,
        "truncated_count": truncations,
        "truncation_rate": truncations / len(predictions),
        "mean_response_tokens": total_tokens / len(predictions),
        "per_question_metrics": str(q_csv),
        "scored_predictions": str(scored_path),
    }
    atomic_json(arm_dir / "summary.json", summary)
    atomic_json(task / "evaluations/scored" / f"{args.arm_id}_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
