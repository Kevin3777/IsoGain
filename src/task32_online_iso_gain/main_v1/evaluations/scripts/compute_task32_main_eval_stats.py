import csv
import json
import math
import pathlib

ROOT = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
T31 = ROOT / "artifacts/p1b1_v2/task31_forgetting_environment"
MAIN = ROOT / "artifacts/p1b1_v2/task32_online_iso_gain/main_v1"
PROTO_P = MAIN / "evaluations/manifests/task32_main_evaluation_protocol.json"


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


def main():
    proto = json.loads(PROTO_P.read_text(encoding="utf-8"))
    ref400 = {}
    ref400_summary = {}
    for s in [0, 1, 2]:
        ref_arm = f"T31-N-ALIGNED-FRESH-S{s}_step400"
        pdir = T31 / "evaluations/predictions" / ref_arm
        if (pdir / "per_question_metrics.csv").is_file() and (pdir / "summary.json").is_file():
            ref400[s] = read_per_q(pdir / "per_question_metrics.csv")
            ref400_summary[s] = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))

    results = []
    for arm in proto["arms"]:
        arm_id = arm["arm_id"]
        pred_dir = MAIN / "evaluations/predictions" / arm_id
        summ_p = pred_dir / "summary.json"
        q_csv = pred_dir / "per_question_metrics.csv"
        if not summ_p.is_file() or not q_csv.is_file():
            continue
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        if summ.get("status") != "SCORED":
            continue
        seed = int(arm["training_seed"])
        cur_q = read_per_q(q_csv)
        base_q = ref400.get(seed)
        base_acc = ref400_summary[seed]["accuracy"] if seed in ref400_summary else None

        F_obs = L_sym = None
        E_chance = F_excess = None
        mastered_count = mastered_prob_delta = mastered_pos_deg_mean = None
        if base_q is not None:
            F_obs = 0
            L_sym = 0
            E_chance = 0.0
            mastered_deltas = []
            for qid, ct in cur_q.items():
                cs = base_q[qid]
                if cs >= 24 and (cs - ct) >= 9:
                    F_obs += 1
                if ct >= 24 and (ct - cs) >= 9:
                    L_sym += 1
                E_chance += hypergeom_h(cs + ct)
                if cs >= 24:
                    mastered_deltas.append((ct - cs) / 32.0)
            F_excess = F_obs - E_chance
            mastered_count = len(mastered_deltas)
            mastered_prob_delta = sum(mastered_deltas) / max(mastered_count, 1)
            degradations = [max(0.0, -d) for d in mastered_deltas]
            mastered_pos_deg_mean = sum(degradations) / max(mastered_count, 1)

        results.append({
            "arm_id": arm_id,
            "run_id": arm["run_id"],
            "method": arm["method"],
            "training_seed": seed,
            "checkpoint_step": arm["checkpoint_step"],
            "accuracy_pass_at_1": summ["accuracy"],
            "accuracy_gain_vs_400": None if base_acc is None else summ["accuracy"] - base_acc,
            "pass_at_32": summ["pass_at_32_mean_per_question"],
            "mean_response_tokens": summ["mean_response_tokens"],
            "truncation_rate": summ["truncation_rate"],
            "F_observed_vs_400": F_obs,
            "E_chance_vs_400": E_chance,
            "F_excess_vs_400": F_excess,
            "L_observed_symmetric_vs_400": L_sym,
            "step400_mastered_count": mastered_count,
            "step400_mastered_prob_delta_mean": mastered_prob_delta,
            "step400_mastered_positive_degradation_mean": mastered_pos_deg_mean,
        })

    out_p = MAIN / "evaluations/scored/task32_main_stats_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"scored_arms_count": len(results), "arms": results}, indent=2), encoding="utf-8")
    print("TASK32_MAIN_STATS_UPDATED", len(results), out_p)


if __name__ == "__main__":
    main()
