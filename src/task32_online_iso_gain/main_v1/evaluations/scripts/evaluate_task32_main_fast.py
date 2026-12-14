#!/usr/bin/env python3
"""Generate one frozen Task31 evaluation arm without opening validation Gold."""
from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterable


TASK = Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment")
DATASET_ID = "RECONSTRUCTED_VALIDATION_SET"
PROMPT_KEYS = {
    "question_id", "rendered_prompt", "normalized_stem", "level_label", "source_row_index"
}
REQUESTS_PER_QUESTION = 32


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def load_no_gold_prompts(path: Path) -> list[dict]:
    rows = load_jsonl(path)
    if len(rows) != 500:
        raise ValueError(f"expected 500 frozen evaluation prompts, found {len(rows)}")
    seen: set[str] = set()
    for row in rows:
        if set(row) != PROMPT_KEYS:
            raise ValueError(f"unexpected fields in no-Gold prompt: {sorted(set(row) - PROMPT_KEYS)}")
        qid = str(row["question_id"])
        if qid in seen:
            raise ValueError(f"duplicate evaluation question ID: {qid}")
        seen.add(qid)
        if not row["rendered_prompt"] or not row["normalized_stem"]:
            raise ValueError(f"empty prompt/stem for {qid}")
    return rows


def seed_for(arm: dict, q_idx: int, sample_idx: int) -> int:
    if not 0 <= q_idx < 500 or not 0 <= sample_idx < REQUESTS_PER_QUESTION:
        raise ValueError("evaluation index outside the frozen grid")
    return int(arm["seed_base"]) + int(arm["checkpoint_step"]) * 20_000 + q_idx * 32 + sample_idx


def request_id_for(arm: dict, question_id: str, sample_idx: int) -> str:
    # run/checkpoint/no-op identity is encoded in arm_id and also stored as separate fields.
    return (
        f'{arm["arm_id"]}|{DATASET_ID}|{arm["run_id"]}|'
        f'{int(arm["checkpoint_step"])}|{question_id}|{sample_idx}'
    )


def expected_requests(arm: dict, prompts: list[dict]) -> Iterable[dict]:
    for q_idx, question in enumerate(prompts):
        for sample_idx in range(REQUESTS_PER_QUESTION):
            yield {
                "request_id": request_id_for(arm, str(question["question_id"]), sample_idx),
                "arm_id": arm["arm_id"],
                "run_id": arm["run_id"],
                "dataset_id": DATASET_ID,
                "checkpoint_step": int(arm["checkpoint_step"]),
                "question_id": str(question["question_id"]),
                "question_index": q_idx,
                "sample_index": sample_idx,
                "sampling_seed": seed_for(arm, q_idx, sample_idx),
            }


def load_protocol(path: Path, arm_id: str) -> tuple[dict, dict]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_GPU_EVALUATION":
        raise ValueError("evaluation protocol is not frozen")
    if protocol.get("dataset_id") != DATASET_ID or protocol.get("question_count") != 500:
        raise ValueError("unexpected evaluation dataset or question count")
    protocol_arms = protocol.get("arms")
    if (
        protocol.get("samples_per_question") != REQUESTS_PER_QUESTION
        or not isinstance(protocol_arms, list)
        or int(protocol.get("arm_count", -1)) != len(protocol_arms)
        or int(protocol.get("request_count_per_arm", -1)) != 500 * REQUESTS_PER_QUESTION
    ):
        raise ValueError("unexpected sampling grid")
    arms = [arm for arm in protocol_arms if arm["arm_id"] == arm_id]
    if len(arms) != 1:
        raise ValueError(f"arm_id must identify exactly one frozen arm: {arm_id}")
    return protocol, arms[0]


def resolve_model_path(task: Path, arm: dict, override: str = "") -> Path:
    raw = override or str(arm.get("model_path", ""))
    if not raw:
        raise ValueError(f"no frozen model path for arm {arm['arm_id']}")
    path = Path(raw)
    if not path.is_absolute():
        path = task / path
    if not path.is_dir():
        raise FileNotFoundError(f"model/checkpoint directory does not exist: {path}")
    if int(arm["checkpoint_step"]) > 0 and not bool(arm.get("no_op", False)):
        marker = path / "complete.json"
        if marker.is_file():
            complete = json.loads(marker.read_text(encoding="utf-8"))
            if not complete.get("complete") or int(complete.get("step", -1)) != int(arm["checkpoint_step"]):
                raise ValueError(f"checkpoint completion marker does not match arm {arm['arm_id']}")
        else:
            ready_path = path / "EVAL_READY.json"
            if not ready_path.is_file():
                raise ValueError(f"refusing to evaluate an unpublished checkpoint: {path}")
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            step = int(arm["checkpoint_step"])
            run_id = str(arm.get("run_id", ""))
            resolved = path.resolve()
            fresh_root = (task / "runs").resolve()
            if (
                not resolved.is_relative_to(fresh_root)
                or resolved.parent.name != "eval_checkpoints"
                or resolved.name != f"step_{step:06d}"
                or int(ready.get("step", -1)) != step
                or ready.get("run_id") != run_id
                or ready.get("kind") != "lightweight_eval_checkpoint"
            ):
                raise ValueError(f"lightweight checkpoint publication marker does not match arm {arm['arm_id']}")
            for required in ("config.json", "tokenizer.json", "model.safetensors"):
                required_path = resolved / required
                if not required_path.is_file() or required_path.stat().st_size <= 0:
                    raise ValueError(f"published lightweight checkpoint is missing {required}: {resolved}")
    elif bool(arm.get("no_op", False)):
        marker = path / "complete.json"
        if not marker.is_file():
            raise ValueError(f"no-op reference checkpoint is incomplete: {path}")
        complete = json.loads(marker.read_text(encoding="utf-8"))
        if not complete.get("complete") or int(complete.get("step", -1)) != int(arm["checkpoint_step"]):
            raise ValueError(f"no-op checkpoint marker does not match arm {arm['arm_id']}")
    return path.resolve()


def recover_existing(parts_dir: Path, arm: dict, prompts: list[dict]) -> set[str]:
    """Read atomically published compressed chunks; incomplete temp files are ignored."""
    valid_ids: set[str] = set()
    expected = {
        row["request_id"]: row for row in expected_requests(arm, prompts)
    }
    for part_path in sorted(parts_dir.glob("part_*.jsonl.gz")):
        with gzip.open(part_path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = row.get("request_id")
                template = expected.get(rid)
                if template is None or rid in valid_ids:
                    raise ValueError(f"unknown or duplicate request_id in {part_path}:{line_number}: {rid}")
                for key, value in template.items():
                    if row.get(key) != value:
                        raise ValueError(f"existing request metadata mismatch for {rid}: {key}")
                if not isinstance(row.get("generated_text"), str):
                    raise ValueError(f"existing result has no generated_text: {rid}")
                token_ids = row.get("response_token_ids")
                if not isinstance(token_ids, list) or len(token_ids) != row.get("response_token_count"):
                    raise ValueError(f"existing result token IDs/count invalid: {rid}")
                valid_ids.add(rid)
    return valid_ids


def generate(args: argparse.Namespace) -> int:
    task = Path(args.task_dir)
    protocol_path = (
        Path(args.protocol_path)
        if args.protocol_path
        else task / "evaluations/evaluation_protocol.json"
    )
    prompt_path = task / "evaluations/validation_prompts_no_gold.jsonl"
    protocol, arm = load_protocol(protocol_path, args.arm_id)
    model_path = resolve_model_path(task, arm, args.model_path)
    prompts = load_no_gold_prompts(prompt_path)

    # The generation process deliberately reads only the sanitized prompt file.
    output_dir = Path(args.output_dir) if args.output_dir else task / "evaluations/predictions" / args.arm_id
    output_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = output_dir / "prediction_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    complete_path = output_dir / "complete.json"
    lock_path = output_dir / ".writer.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another writer owns {output_dir}") from exc

        existing = recover_existing(parts_dir, arm, prompts)
        expected_count = int(protocol["request_count_per_arm"])
        if complete_path.exists():
            complete = json.loads(complete_path.read_text(encoding="utf-8"))
            if complete.get("request_count") == expected_count and len(existing) == expected_count:
                print(json.dumps({"event": "ARM_ALREADY_COMPLETE", "arm_id": args.arm_id, "requests": expected_count}), flush=True)
                return 0
            raise RuntimeError("complete.json exists but prediction coverage is incomplete")

        all_requests = list(expected_requests(arm, prompts))
        todo = [row for row in all_requests if row["request_id"] not in existing]
        print(json.dumps({
            "event": "ARM_START", "arm_id": args.arm_id, "run_id": arm["run_id"],
            "checkpoint_step": arm["checkpoint_step"], "completed": len(existing),
            "remaining": len(todo), "batch_size": args.request_batch_size,
            "model_path": str(model_path), "gold_access": False,
        }), flush=True)
        if not todo:
            atomic_json(complete_path, {
                "status": "COMPLETE", "arm_id": args.arm_id, "request_count": expected_count,
                "unique_request_count": len(existing), "part_count": len(list(parts_dir.glob("part_*.jsonl.gz"))),
                "prediction_parts": str(parts_dir),
                "model_path": str(model_path),
            })
            return 0

        import torch
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        )
        llm = LLM(
            model=str(model_path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_prefix_caching=bool(args.enable_prefix_caching),
            enforce_eager=True,
            trust_remote_code=False,
            seed=0,
        )
        tokenized: dict[str, list[int]] = {}
        for prompt in prompts:
            qid = str(prompt["question_id"])
            ids = tokenizer.encode(prompt["rendered_prompt"], add_special_tokens=False)
            if not ids or len(ids) + 2048 > args.max_model_len:
                raise ValueError(f"prompt/context exceeds frozen generation limit: {qid}/{len(ids)}")
            tokenized[qid] = ids

        start_time = time.monotonic()
        part_paths = sorted(parts_dir.glob("part_*.jsonl.gz"))
        next_part = max(
            [int(path.stem.split("_")[1].split(".")[0]) for path in part_paths] + [-1]
        ) + 1
        for offset in range(0, len(todo), args.request_batch_size):
            batch = todo[offset:offset + args.request_batch_size]
            inputs = [{"prompt_token_ids": tokenized[row["question_id"]]} for row in batch]
            params = [
                SamplingParams(
                    n=1,
                    temperature=float(protocol["sampling"]["temperature"]),
                    top_p=float(protocol["sampling"]["top_p"]),
                    top_k=int(protocol["sampling"]["top_k"]),
                    max_tokens=int(protocol["sampling"]["max_tokens"]),
                    seed=int(row["sampling_seed"]),
                )
                for row in batch
            ]
            outputs = llm.generate(inputs, params, use_tqdm=False)
            if len(outputs) != len(batch):
                raise RuntimeError("vLLM output count differs from request batch")
            rows = []
            for request, generated in zip(batch, outputs):
                prompt_ids = tokenized[request["question_id"]]
                if list(generated.prompt_token_ids) != prompt_ids or len(generated.outputs) != 1:
                    raise RuntimeError(f"vLLM prompt/output mismatch: {request['request_id']}")
                candidate = generated.outputs[0]
                token_ids = list(candidate.token_ids)
                rows.append({
                    **request,
                    "prompt_token_count": len(prompt_ids),
                    "response_token_ids": token_ids,
                    "response_token_count": len(token_ids),
                    "generated_text": candidate.text,
                    "finish_reason": candidate.finish_reason,
                    "truncated_at_cap": candidate.finish_reason == "length",
                })
            part_path = parts_dir / f"part_{next_part:06d}.jsonl.gz"
            temp_path = part_path.with_name(part_path.name + f".tmp.{os.getpid()}")
            with temp_path.open("wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=4, mtime=0) as gz:
                    for row in rows:
                        gz.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
                raw.flush()
                os.fsync(raw.fileno())
            os.replace(temp_path, part_path)
            dir_fd = os.open(parts_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
            for row in rows:
                existing.add(row["request_id"])
            next_part += 1
            print(json.dumps({
                "event": "PROGRESS", "arm_id": args.arm_id,
                "completed": len(existing), "expected": expected_count,
                "elapsed_seconds": round(time.monotonic() - start_time, 2),
            }), flush=True)
            if args.stop_after_seconds > 0 and time.monotonic() - start_time >= args.stop_after_seconds:
                print(json.dumps({
                    "event": "SAFE_PARTIAL_STOP", "arm_id": args.arm_id,
                    "completed": len(existing), "expected": expected_count,
                }), flush=True)
                return 75

        if len(existing) != expected_count:
            raise RuntimeError(f"prediction count mismatch: {len(existing)} != {expected_count}")
        atomic_json(complete_path, {
            "status": "COMPLETE", "arm_id": args.arm_id, "request_count": expected_count,
            "unique_request_count": len(existing), "part_count": len(list(parts_dir.glob("part_*.jsonl.gz"))),
            "prediction_parts": str(parts_dir),
            "model_path": str(model_path),
            "wall_seconds": round(time.monotonic() - start_time, 3),
            "evaluator_version": "task32_main_eval_fast_v1",
            "inference_config": {
                "max_num_seqs": args.max_num_seqs,
                "request_batch_size": args.request_batch_size,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "max_model_len": args.max_model_len,
                "enable_prefix_caching": bool(args.enable_prefix_caching),
                "enforce_eager": True,
            },
        })
        print(json.dumps({"event": "ARM_COMPLETE", "arm_id": args.arm_id, "requests": expected_count}), flush=True)
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", default=str(TASK))
    parser.add_argument("--protocol-path", default="")
    parser.add_argument("--arm-id", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--request-batch-size", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=1024)
    parser.add_argument("--enable-prefix-caching", action="store_true", default=False)
    parser.add_argument("--stop-after-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.request_batch_size < 1:
        parser.error("request-batch-size must be >= 1")
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
