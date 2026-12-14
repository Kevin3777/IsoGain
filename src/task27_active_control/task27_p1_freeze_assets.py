#!/usr/bin/env python3
"""Freeze Task27 P1 identifiers and the independently executed A0 plan.

This CPU-only preparation reads only the Task26 identifier split and Task25
P1 Train assets. It never loads Target labels or Target measurements.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from task27_formal_solver import Pair, validate_pairs

HERE = Path(__file__).resolve().parent
ASSET = HERE.parent / "_task27_phase0_inspect" / "hpc_assets"
T25 = ASSET / "task25"
SPLIT_FILE = ASSET / "task26" / "TASK26_TIER2_SPLITS.json"
OUT = HERE / "phase0" / "P1"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split_data = read_json(SPLIT_FILE)
    split = next((x for x in split_data["splits"] if int(x["seed"]) == 2026122900), None)
    if split is None:
        raise RuntimeError("frozen Task26 split seed 2026122900 is absent")
    s_ids = list(map(str, split["S"]))
    t_ids = list(map(str, split["T"]))
    if len(s_ids) != 19 or len(t_ids) != 19 or len(set(s_ids)) != 19 or len(set(t_ids)) != 19:
        raise RuntimeError("frozen S/T split must contain 19 unique IDs each")
    if set(s_ids) & set(t_ids):
        raise RuntimeError("frozen S and T question IDs overlap")

    batches = read_json(T25 / "TASK25_INDEPENDENT_BATCH_MANIFEST.json")["batches"]
    p1_batch = next(x for x in batches if x["batch_id"] == "P1")
    b_ids = list(map(str, p1_batch["question_ids"]))
    focal_ids = list(map(str, p1_batch["focal_question_ids"]))
    if len(b_ids) != 32 or len(set(b_ids)) != 32 or len(focal_ids) != 16 or not set(focal_ids) <= set(b_ids):
        raise RuntimeError("Task25 frozen P1 Batch/focal manifest mismatch")
    if set(b_ids) & (set(s_ids) | set(t_ids)):
        raise RuntimeError("Task27 P1 Train Batch overlaps frozen S/T")

    rollouts = read_jsonl(T25 / "TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl")
    rollouts = [r for r in rollouts if r.get("role") == "onpolicy_batch" and str(r.get("batch_id")) == "P1"]
    if len(rollouts) != 256 or len({str(r["request_id"]) for r in rollouts}) != 256:
        raise RuntimeError("P1 must have 256 unique frozen Train rollouts")
    by_q = {}
    for r in rollouts:
        by_q.setdefault(str(r["question_id"]), []).append(r)
    if set(by_q) != set(b_ids) or any(len(v) != 8 for v in by_q.values()):
        raise RuntimeError("frozen P1 must contain 32 questions x 8 rollouts")
    if any(sorted(int(x["rollout_slot"]) for x in v) != list(range(8)) for v in by_q.values()):
        raise RuntimeError("frozen P1 rollout slots are incomplete")

    pairs_raw = read_jsonl(T25 / "TASK25_P1_CANDIDATE_PAIRS.jsonl")
    if len(pairs_raw) != 22:
        raise RuntimeError(f"expected 22 frozen candidate pairs, got {len(pairs_raw)}")
    pairs = [Pair(str(x["pair_id"]), str(x["request_a"]), str(x["request_b"]),
                  str(x["question_id"]), int(x["reward_class"]), float(x["advantage_a"]))
             for x in pairs_raw]
    check = validate_pairs(pairs, {str(r["request_id"]): r for r in rollouts}, focal_ids)
    if check["positive_pairs"] != 4 or check["negative_pairs"] != 18 or check["unique_rollouts"] != 44:
        raise RuntimeError(f"candidate-pair counts/overlap do not match frozen P1: {check}")

    branch_rows = read_jsonl(T25 / "TASK25_BRANCH_PLAN.jsonl")
    baseline = next(x for x in branch_rows if x["branch_id"] == "P1-baseline01")
    if set(map(str, baseline["weight_map"])) != {str(r["request_id"]) for r in rollouts}:
        raise RuntimeError("Task25 P1-baseline01 weights do not cover the frozen rollouts")
    if any(not math.isclose(float(v), 1.0, rel_tol=0.0, abs_tol=1e-14) for v in baseline["weight_map"].values()):
        raise RuntimeError("Task25 P1-baseline01 is not the standard unweighted branch")
    a0 = {**baseline, "branch_id": "P1-A0", "arm": "A0", "branch_type": "task27_active_control"}
    (OUT / "P1_A0_BRANCH_PLAN.jsonl").write_text(json.dumps(a0, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")

    radii = {}
    for bid in ("P1-positive_A", "P1-positive_B", "P1-negative_A", "P1-negative_B"):
        row = next(x for x in branch_rows if x["branch_id"] == bid)
        radii[bid] = math.sqrt(sum((float(v) - 1.0) ** 2 for v in row["weight_map"].values()))
    r_ref = min(radii.values())
    freeze = {
        "status": "FROZEN_BEFORE_P1_TARGET_EVALUATION",
        "protocol": "Task27-R1.0",
        "batch_id": "P1",
        "batch_index": 1,
        "source_model": "Qwen3-4B-Base",
        "source_checkpoint_step": 20,
        "next_optimizer_step": 21,
        "source_checkpoint_path": "/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20",
        "train_question_ids": b_ids,
        "train_rollout_count": 256,
        "rollouts_per_question": 8,
        "focal_question_ids": focal_ids,
        "split_seed": 2026122900,
        "S_question_ids": s_ids,
        "T_question_ids": t_ids,
        "S_count": 19,
        "T_count": 19,
        "B_intersects_S": False,
        "B_intersects_T": False,
        "S_intersects_T": False,
        "candidate_pair_count": 22,
        "positive_pair_count": 4,
        "negative_pair_count": 18,
        "candidate_pairs_nonoverlap": True,
        "candidate_pair_request_ids": sorted({p.request_a for p in pairs} | {p.request_b for p in pairs}),
        "task25_historical_rollout_weight_l2_radii": radii,
        "conservative_reference_rollout_weight_l2_radius": r_ref,
        "alpha": 0.5,
        "relative_gain_margin_primary": 0.01,
        "relative_gain_margin_sensitivities": [0.005, 0.02],
        "common_radius_backoff_multipliers": [1.0, 0.5, 0.25],
        "task26_M2_conflict": "Task27 prose writes eta in M2; deployed frozen Task26 source task26_a1a2_matrix_v1.py uses lr*((1-beta1)/bias_correction1)/(sqrt(vhat)+eps). Task27 follows deployed Task26 implementation per instruction; M2 is not full J_U.",
        "focal_definition": "Task25 frozen P1 focal set of 16 questions; same q_focal objective reused for joint positive/negative pair space.",
        "learning_probe": "NOT_AVAILABLE_PENDING_LEGAL_MANIFEST_CHECK",
        "target_measurements_read_by_solver": False,
        "task30_job_preserved": 1068919,
    }
    atomic_json(OUT / "TASK27_P1_FROZEN_ASSETS.json", freeze)
    (OUT / "P1_CANDIDATE_PAIRS.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in pairs_raw), encoding="utf-8")
    report = [
        "# Task27 P1 CPU Freeze Report", "",
        "- Frozen seed 2026122900: S=19, T=19, disjoint.",
        "- P1 B has 32 questions and 256 frozen rollouts (8 each); B is disjoint from S/T.",
        "- Frozen Task25 candidate pairs: 22 total (4 Reward=1, 18 Reward=0), all pair members disjoint and within the frozen 16-question focal set.",
        f"- Conservative rollout-weight L2 radius from Task25 P1 historical arms: {r_ref:.16g}.",
        "- A0 weight map is copied from the frozen Task25 P1-baseline01 plan and relabeled for an independent Task27 execution.",
        "- Solver input includes no T gradient, activation, NLL, collateral, or outcome fields.",
        "- Task26 M2 implementation conflict is recorded in TASK27_P1_FROZEN_ASSETS.json; the deployed Task26 precondition-only map is retained.",
        "- No Task30 files or job were changed.",
    ]
    (OUT / "TASK27_P1_CPU_FREEZE_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "pair_validation": check, "radii": radii, "r_ref": r_ref,
                      "S": len(s_ids), "T": len(t_ids), "B": len(b_ids), "rollouts": len(rollouts),
                      "focal": len(focal_ids), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
