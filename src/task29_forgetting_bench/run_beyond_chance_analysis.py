#!/usr/bin/env python3
import json
import os
from collections import defaultdict
from beyond_chance_stats import QuestionPair, compute_beyond_chance_forgetting

ARMS = {
    "step0": "results/step0/R0_A_raw.jsonl",
    "step20": "results/step20/R20_A_raw.jsonl",
    "step50": "results/step50/R50_A_raw.jsonl",
    "step50_noop": "results/step50_noop/R50_NOOP_A_raw.jsonl",
}
GROUPS = ["learning_dev", "gsm8k_retained", "historically_exposed_dapo"]


def main():
    arm_data = {}
    coverage = {}
    for arm, path in ARMS.items():
        with open(path, "r", encoding="utf-8") as f:
            recs = [json.loads(l) for l in f if l.strip()]
        coverage[arm] = {
            "file": path,
            "total_lines": len(recs),
            "groups": defaultdict(int),
        }
        by_gq = defaultdict(lambda: defaultdict(list))
        trunc = 0
        tlen = 0
        for r in recs:
            coverage[arm]["groups"][r["group"]] += 1
            by_gq[r["group"]][r["question_id"]].append(r)
            if r.get("finish_reason") == "length":
                trunc += 1
            tlen += len(r.get("response_text", ""))
        coverage[arm]["groups"] = dict(coverage[arm]["groups"])
        coverage[arm]["truncation_rate"] = trunc / len(recs) if recs else 0.0
        coverage[arm]["mean_char_length"] = tlen / len(recs) if recs else 0.0
        arm_data[arm] = by_gq

    per_question = {}
    for g in GROUPS:
        per_question[g] = {}
        for q in sorted(arm_data["step0"][g].keys()):
            per_question[g][q] = {}
            for arm in ARMS:
                recs = arm_data[arm][g].get(q, [])
                n = len(recs)
                c = sum(1 for r in recs if bool(r.get("score", {}).get("semantic_correct", False)))
                per_question[g][q][arm] = {"n": n, "c": c, "acc": c / n if n else 0.0}

    summary = {"coverage": coverage, "groups": {}}
    transitions = [
        ("step0", "step20", "step0_to_step20"),
        ("step20", "step50", "step20_to_step50"),
        ("step0", "step50", "step0_to_step50"),
        ("step50", "step50_noop", "step50_to_noop"),
    ]

    for g in GROUPS:
        qids = sorted(per_question[g].keys())
        g_res = {
            "num_questions": len(qids),
            "accuracy": {},
            "truncation_rate": {},
            "mean_char_length": {},
            "transitions": {},
        }
        for arm in ARMS:
            tot_n = sum(per_question[g][q][arm]["n"] for q in qids)
            tot_c = sum(per_question[g][q][arm]["c"] for q in qids)
            g_res["accuracy"][arm] = tot_c / tot_n if tot_n else 0.0
            recs = [r for q in qids for r in arm_data[arm][g].get(q, [])]
            g_res["truncation_rate"][arm] = (
                sum(1 for r in recs if r.get("finish_reason") == "length") / len(recs)
                if recs
                else 0.0
            )
            g_res["mean_char_length"][arm] = (
                sum(len(r.get("response_text", "")) for r in recs) / len(recs)
                if recs
                else 0.0
            )

        noop_pairs = [
            QuestionPair(
                q,
                per_question[g][q]["step50"]["n"],
                per_question[g][q]["step50"]["c"],
                per_question[g][q]["step50_noop"]["n"],
                per_question[g][q]["step50_noop"]["c"],
            )
            for q in qids
        ]
        for b_arm, t_arm, t_name in transitions:
            pairs = [
                QuestionPair(
                    q,
                    per_question[g][q][b_arm]["n"],
                    per_question[g][q][b_arm]["c"],
                    per_question[g][q][t_arm]["n"],
                    per_question[g][q][t_arm]["c"],
                )
                for q in qids
            ]
            gg = sum(
                max(0.0, (p.c_target / p.n_target) - (p.c_base / p.n_base))
                for p in pairs
            )
            gl = sum(
                max(0.0, (p.c_base / p.n_base) - (p.c_target / p.n_target))
                for p in pairs
            )
            bc = compute_beyond_chance_forgetting(
                pairs, k=16, noop_pairs=noop_pairs if t_name == "step0_to_step50" else None
            )
            bc["gross_gain"] = gg
            bc["gross_loss"] = gl
            g_res["transitions"][t_name] = bc
        summary["groups"][g] = g_res

    os.makedirs("analysis_output", exist_ok=True)
    with open("analysis_output/beyond_chance_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open("analysis_output/per_question_counts.json", "w", encoding="utf-8") as f:
        json.dump(per_question, f, indent=2, ensure_ascii=False)

    print("ANALYSIS_DONE")
    for g in GROUPS:
        gr = summary["groups"][g]
        t050 = gr["transitions"]["step0_to_step50"]
        tnoop = gr["transitions"]["step50_to_noop"]
        print(f"=== {g} (N={gr['num_questions']}) ===")
        print("  Acc:", {k: round(v, 4) for k, v in gr["accuracy"].items()})
        print(
            f"  Step0->50: F={t050['F']:.4f}, E={t050['E']:.4f}, F-E={t050['F_beyond']:.4f}, "
            f"GG={t050['gross_gain']:.4f}, GL={t050['gross_loss']:.4f}"
        )
        print(
            f"  Step50->Noop: F={tnoop['F']:.4f}, E={tnoop['E']:.4f}, F-E={tnoop['F_beyond']:.4f}, "
            f"GL={tnoop['gross_loss']:.4f}"
        )


if __name__ == "__main__":
    main()
