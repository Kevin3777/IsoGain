import csv
import gzip
import json
import math
import pathlib
import random

ROOT = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
T31 = ROOT / "artifacts/p1b1_v2/task31_forgetting_environment"
M1 = ROOT / "artifacts/p1b1_v2/task32_online_iso_gain/main_v1"

ARM_ID = "T32-MAIN-NORM-S0-S400-S900_step500"
ORIG_DIR = M1 / "evaluations/predictions" / ARM_ID
FAST_DIR = M1 / "evaluations/diagnostics/fast_eval_equiv_norm_s0_step500"
REF400_CSV = T31 / "evaluations/predictions/T31-N-ALIGNED-FRESH-S0_step400/per_question_metrics.csv"


def hypergeom_h(K: int, n: int = 32) -> float:
    denom = math.comb(2 * n, n)
    s = 0.0
    for a in range(max(0, K - n), min(n, K) + 1):
        if a >= 24 and (2 * a - K) >= 9:
            s += math.comb(n, a) * math.comb(n, K - a) / denom
    return s


def read_per_q(csv_path: pathlib.Path):
    out = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["question_id"]] = int(row["correct_count"])
    return out


def read_scored_requests(gz_path: pathlib.Path):
    out = {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["request_id"]] = r
    return out


def read_part_token_ids(parts_dir: pathlib.Path):
    out = {}
    for p in sorted(parts_dir.glob("part_*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["request_id"]] = r["response_token_ids"]
    return out


def calc_forgetting(cur_q, base_q):
    F = L = 0
    E = 0.0
    mastered_deltas = []
    for qid, ct in cur_q.items():
        cs = base_q[qid]
        if cs >= 24 and (cs - ct) >= 9:
            F += 1
        if ct >= 24 and (ct - cs) >= 9:
            L += 1
        E += hypergeom_h(cs + ct)
        if cs >= 24:
            mastered_deltas.append((ct - cs) / 32.0)
    m_cnt = len(mastered_deltas)
    return {
        "F_observed": F,
        "E_chance": E,
        "F_excess": F - E,
        "L_observed_symmetric": L,
        "step400_mastered_count": m_cnt,
        "mastered_prob_delta_mean": sum(mastered_deltas) / max(m_cnt, 1),
        "mastered_pos_deg_mean": sum(max(0.0, -d) for d in mastered_deltas) / max(m_cnt, 1),
    }


def main():
    orig_sum = json.loads((ORIG_DIR / "summary.json").read_text(encoding="utf-8"))
    fast_sum = json.loads((FAST_DIR / "summary.json").read_text(encoding="utf-8"))
    orig_comp = json.loads((ORIG_DIR / "complete.json").read_text(encoding="utf-8"))
    fast_comp = json.loads((FAST_DIR / "complete.json").read_text(encoding="utf-8"))

    orig_q = read_per_q(ORIG_DIR / "per_question_metrics.csv")
    fast_q = read_per_q(FAST_DIR / "per_question_metrics.csv")
    base_q = read_per_q(REF400_CSV)

    orig_reqs = read_scored_requests(ORIG_DIR / "scored_predictions.jsonl.gz")
    fast_reqs = read_scored_requests(FAST_DIR / "scored_predictions.jsonl.gz")
    orig_toks = read_part_token_ids(ORIG_DIR / "prediction_parts")
    fast_toks = read_part_token_ids(FAST_DIR / "prediction_parts")
    assert set(orig_reqs.keys()) == set(fast_reqs.keys()) and len(orig_reqs) == 16000
    assert set(orig_toks.keys()) == set(fast_toks.keys()) and len(orig_toks) == 16000

    reward_match = 0
    token_exact_match = 0
    orig_tokens_total = 0
    fast_tokens_total = 0
    for rid, o in orig_reqs.items():
        f = fast_reqs[rid]
        if int(o["semantic_correct"]) == int(f["semantic_correct"]):
            reward_match += 1
        if orig_toks[rid] == fast_toks[rid]:
            token_exact_match += 1
        orig_tokens_total += int(o["response_token_count"])
        fast_tokens_total += int(f["response_token_count"])

    qids = sorted(orig_q.keys())
    diffs = [fast_q[q] - orig_q[q] for q in qids]
    abs_diffs = [abs(d) for d in diffs]
    mean_diff = sum(diffs) / len(diffs)
    std_diff = (sum((d - mean_diff) ** 2 for d in diffs) / max(len(diffs) - 1, 1)) ** 0.5
    # Paired bootstrap 95% CI on mean per-question accuracy diff (fast - orig)
    rng = random.Random(42)
    n_q = len(diffs)
    boot_means = []
    for _ in range(2000):
        s = sum(diffs[rng.randrange(n_q)] for _ in range(n_q)) / (n_q * 32.0)
        boot_means.append(s)
    boot_means.sort()
    ci_lo, ci_hi = boot_means[int(0.025 * 2000)], boot_means[int(0.975 * 2000)]

    orig_f = calc_forgetting(orig_q, base_q)
    fast_f = calc_forgetting(fast_q, base_q)

    orig_wall = float(orig_comp.get("wall_seconds", 661.73))
    fast_wall = float(fast_comp.get("wall_seconds", 0.0))

    report = {
        "arm_id": ARM_ID,
        "orig": {
            "accuracy": orig_sum["accuracy"],
            "pass_at_32": orig_sum["pass_at_32_mean_per_question"],
            "truncation_rate": orig_sum["truncation_rate"],
            "mean_response_tokens": orig_sum["mean_response_tokens"],
            "generation_wall_seconds": orig_wall,
            "generation_tokens_per_second": orig_tokens_total / max(orig_wall, 1e-9),
            "forgetting_vs_400": orig_f,
        },
        "fast": {
            "accuracy": fast_sum["accuracy"],
            "pass_at_32": fast_sum["pass_at_32_mean_per_question"],
            "truncation_rate": fast_sum["truncation_rate"],
            "mean_response_tokens": fast_sum["mean_response_tokens"],
            "generation_wall_seconds": fast_wall,
            "generation_tokens_per_second": fast_tokens_total / max(fast_wall, 1e-9),
            "speedup_ratio": orig_wall / max(fast_wall, 1e-9),
            "evaluator_version": fast_comp.get("evaluator_version"),
            "inference_config": fast_comp.get("inference_config"),
            "forgetting_vs_400": fast_f,
        },
        "equivalence": {
            "request_count": 16000,
            "per_request_reward_agreement_rate": reward_match / 16000.0,
            "per_request_exact_token_match_rate": token_exact_match / 16000.0,
            "accuracy_diff_fast_minus_orig": fast_sum["accuracy"] - orig_sum["accuracy"],
            "accuracy_diff_bootstrap_95ci": [ci_lo, ci_hi],
            "per_question_correct_count_diff_mean": mean_diff,
            "per_question_correct_count_diff_std": std_diff,
            "per_question_correct_count_max_abs_diff": max(abs_diffs),
            "per_question_nonzero_diff_count": sum(1 for d in diffs if d != 0),
            "F_observed_diff": fast_f["F_observed"] - orig_f["F_observed"],
            "F_excess_diff": fast_f["F_excess"] - orig_f["F_excess"],
            "mastered_prob_delta_diff": fast_f["mastered_prob_delta_mean"] - orig_f["mastered_prob_delta_mean"],
        },
    }
    out_p = FAST_DIR / "fast_vs_orig_equivalence_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("EQUIV_REPORT_DONE:", out_p)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
