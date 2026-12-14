import json
import pathlib

root = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
t31 = root / "artifacts/p1b1_v2/task31_forgetting_environment"
main_v1 = root / "artifacts/p1b1_v2/task32_online_iso_gain/main_v1"

fresh_proto = json.loads((t31 / "aligned_fresh_v1/evaluations/fresh_evaluation_protocol.json").read_text(encoding="utf-8"))
orig_proto = json.loads((t31 / "evaluations/evaluation_protocol.json").read_text(encoding="utf-8"))

methods = [
    ("standard", "STANDARD", "std", 0),
    ("iso_gain_norm", "NORM", "norm", 1),
    ("iso_gain_m2", "M2", "m2", 2),
]
steps = [500, 600, 700, 800, 900]
seed_bases = {}
base_counter = 700_000_000
for _, tag, _, _ in methods:
    for seed in [0, 1, 2]:
        seed_bases[(tag, seed)] = base_counter
        base_counter += 25_000_000

arms = []
for method, tag, short, m_order in methods:
    for seed in [0, 1, 2]:
        run_id = f"T32-MAIN-{tag}-S{seed}-S400-S900"
        s_base = seed_bases[(tag, seed)]
        for step in steps:
            arm_id = f"{run_id}_step{step:03d}"
            model_path = main_v1 / "runs" / run_id / "eval_checkpoints" / f"step_{step:06d}"
            arms.append({
                "arm_id": arm_id,
                "run_id": run_id,
                "method": method,
                "method_tag": tag,
                "short_job_tag": f"t32e-{short}-s{seed}-{step}",
                "training_seed": seed,
                "checkpoint_step": step,
                "seed_base": s_base,
                "model_path": str(model_path.resolve()),
                "checkpoint_kind": "lightweight_eval_checkpoint",
                "shared_step400_arm_id": f"T31-N-ALIGNED-FRESH-S{seed}_step400",
                "priority_rank": step * 100 + m_order * 10 + seed,
            })

# Verify disjoint seed intervals across all 45 Main arms and against Fresh max seed
intervals = []
for a in arms:
    lo = a["seed_base"] + a["checkpoint_step"] * 20000
    hi = lo + 500 * 32 - 1
    assert lo >= 700_000_000, f"Main seed overlaps Fresh range: {lo}"
    intervals.append((lo, hi, a["arm_id"]))
intervals.sort()
for l, r in zip(intervals, intervals[1:]):
    if l[1] >= r[0]:
        raise RuntimeError(f"Overlapping evaluation seed range: {l[2]} / {r[2]}")

protocol = {
    "status": "FROZEN_BEFORE_GPU_EVALUATION",
    "dataset_id": orig_proto["dataset_id"],
    "question_count": orig_proto["question_count"],
    "samples_per_question": orig_proto["samples_per_question"],
    "request_count_per_arm": orig_proto["request_count_per_arm"],
    "arm_count": len(arms),
    "total_requests": len(arms) * orig_proto["request_count_per_arm"],
    "sampling": fresh_proto["sampling"],
    "prediction_gold_boundary": fresh_proto["prediction_gold_boundary"],
    "shared_step400_reference": {
        f"S{s}": {
            "arm_id": f"T31-N-ALIGNED-FRESH-S{s}_step400",
            "per_question_csv": str((t31 / f"evaluations/predictions/T31-N-ALIGNED-FRESH-S{s}_step400/per_question_metrics.csv").resolve()),
        }
        for s in [0, 1, 2]
    },
    "planned_eval_steps": steps,
    "arms": arms,
}
out_p = main_v1 / "evaluations/manifests/task32_main_evaluation_protocol.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("TASK32_MAIN_EVAL_PROTOCOL_FROZEN", out_p, "arms=", len(arms))
