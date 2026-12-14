import csv
import json
import pathlib

ROOT = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
OUT = ROOT / "artifacts/p1b1_v2/task29_b_forgetting"
TASK18_2 = ROOT / "artifacts/p1b1_v2/task18_2"
TASK17_4B = ROOT / "artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b"

# 1. Learning Dev 64
learning_qids = []
with open(TASK18_2 / "TASK18_2_LEARNING_PER_PROMPT.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        learning_qids.append(row["question_id"])

# 2. Historically Exposed DAPO 58
dapo58_qids = []
with open(TASK18_2 / "TASK18_2_DAPO58_PER_PROMPT.csv", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        dapo58_qids.append(row["question_id"])

# 3. GSM8K Retained 38 (from confirm1_selection.json / retained_candidates_manifest.json)
c1 = json.loads((TASK17_4B / "confirm1_selection.json").read_text(encoding="utf-8"))
c1_qids = c1.get("question_ids", c1.get("selected_question_ids", []))
gsm8k_38_qids = c1_qids[:38]

# Build lookup from learning_manifest, train_sequence, retained_candidates_manifest
q_lookup = {}
lm = json.loads((TASK17_4B / "learning_manifest.json").read_text(encoding="utf-8"))
for item in lm.get("questions", lm if isinstance(lm, list) else []):
    q_lookup[item["question_id"]] = item

rc = json.loads((TASK17_4B / "retained_candidates_manifest.json").read_text(encoding="utf-8"))
for item in rc.get("questions", rc if isinstance(rc, list) else []):
    q_lookup[item["question_id"]] = item

ts = json.loads((TASK17_4B / "train_sequence.json").read_text(encoding="utf-8"))
for item in ts.get("questions", ts if isinstance(ts, list) else []):
    q_lookup[item["question_id"]] = item

# Check overlap
s_learn = set(learning_qids)
s_dapo = set(dapo58_qids)
s_gsm = set(gsm8k_38_qids)
assert len(s_learn) == 64, f"Expected 64 learning, got {len(s_learn)}"
assert len(s_dapo) == 58, f"Expected 58 dapo, got {len(s_dapo)}"
assert len(s_gsm) == 38, f"Expected 38 gsm8k, got {len(s_gsm)}"
assert len(s_learn & s_dapo) == 0
assert len(s_learn & s_gsm) == 0
assert len(s_dapo & s_gsm) == 0

manifest = {
    "task": "Task29-B 4B Historical Checkpoint High-Precision Forgetting Re-eval",
    "checkpoints": {
        "step0": str(ROOT / "models/Qwen3-4B-Base"),
        "step20": str(TASK17_4B / "training/eval_snapshots/step20"),
        "step50": str(ROOT / "artifacts/p1b1_v2/task18/t50_step21_50_retry2_20261205/4b/training/eval_snapshots/step50"),
    },
    "groups": {
        "learning_dev": learning_qids,
        "gsm8k_retained": gsm8k_38_qids,
        "historically_exposed_dapo": dapo58_qids,
    },
    "total_questions": len(s_learn) + len(s_dapo) + len(s_gsm),
    "data_isolation_verified": True,
}
(OUT / "task29b_questions_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# Generate requests for step0, step20, step50 (16 rollouts per question)
req_dir = OUT / "requests"
req_dir.mkdir(parents=True, exist_ok=True)
all_qids = [(qid, "learning_dev") for qid in learning_qids] + [(qid, "gsm8k_retained") for qid in gsm8k_38_qids] + [(qid, "historically_exposed_dapo") for qid in dapo58_qids]

for step, arm in [(0, "R0_A"), (20, "R20_A"), (50, "R50_A")]:
    sdir = req_dir / f"step{step}"
    sdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = sdir / f"{arm}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx, (qid, grp) in enumerate(all_qids):
            item = q_lookup.get(qid, {})
            prompt = item.get("prompt", item.get("question", ""))
            gt = item.get("ground_truth", item.get("answer", ""))
            for r_idx in range(16):
                seed = 2066900000 + idx * 100 + r_idx
                rec = {
                    "request_id": f"{arm}__{qid}__r{r_idx:02d}",
                    "arm": arm,
                    "checkpoint_step": step,
                    "group": grp,
                    "question_id": qid,
                    "rollout_index": r_idx,
                    "seed": seed,
                    "prompt": prompt,
                    "ground_truth": gt,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"MANIFEST_OK total={manifest['total_questions']} learning={len(learning_qids)} gsm8k={len(gsm8k_38_qids)} dapo={len(dapo58_qids)}")