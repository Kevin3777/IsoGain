#!/usr/bin/env python3
"""Task29-B C2 vLLM evaluation for a single checkpoint."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
TASK = ROOT / "artifacts/p1b1_v2/task29_b_forgetting"
R14 = ROOT / "artifacts/p1b1_v2/task17/attempt_r1_4_20261203"
CAL = ROOT / "artifacts/p1b1_v2/task17/attempt_protocol_calibration_20261204"
sys.path.insert(0, str(R14 / "scripts"))
sys.path.insert(0, str(CAL / "scripts"))

from vllm import LLM, SamplingParams
import run_protocol_calibration as rpc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True, choices=[0, 20, 50])
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--batch-requests", type=int, default=128)
    args = ap.parse_args()

    manifest = json.loads((TASK / "task29b_questions_manifest.json").read_text(encoding="utf-8"))
    model_path = manifest["checkpoints"][f"step{args.step}"]
    req_path = TASK / "requests" / f"step{args.step}" / f"{args.arm}.jsonl"
    out_dir = TASK / "results" / f"step{args.step}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.arm}_raw.jsonl"

    done_ids = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["request_id"])

    requests = []
    with req_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["request_id"] not in done_ids:
                    requests.append(rec)

    print(f"TASK29B_START step={args.step} arm={args.arm} pending={len(requests)} done={len(done_ids)}")
    if not requests:
        return

    llm = LLM(
        model=model_path,
        revision="906bfd4b4dc7f14ee4320094d8b41684abff8539",
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=True,
    )

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(requests), args.batch_requests):
            batch = requests[i : i + args.batch_requests]
            prompts = [r["prompt"] for r in batch]
            params_list = [
                SamplingParams(
                    temperature=0.6,
                    top_p=0.95,
                    top_k=0,
                    max_tokens=2048,
                    seed=r["seed"],
                )
                for r in batch
            ]
            outputs = llm.generate(prompts, params_list, use_tqdm=False)
            for r, out in zip(batch, outputs):
                text = out.outputs[0].text
                finish_reason = out.outputs[0].finish_reason
                fmt, sem, reward, extracted = rpc.score("C2", text, r["ground_truth"])
                scored = {"format_valid": fmt, "semantic_correct": sem, "reward": reward, "extracted": extracted}
                res = {
                    "request_id": r["request_id"],
                    "arm": r["arm"],
                    "checkpoint_step": r["checkpoint_step"],
                    "group": r["group"],
                    "question_id": r["question_id"],
                    "rollout_index": r["rollout_index"],
                    "seed": r["seed"],
                    "finish_reason": finish_reason,
                    "response_text": text,
                    "score": scored,
                }
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            fout.flush()
    print(f"TASK29B_DONE step={args.step} arm={args.arm} elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()