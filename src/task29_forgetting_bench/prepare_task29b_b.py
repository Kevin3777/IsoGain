import json
import pathlib

OUT = pathlib.Path(/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task29_b_forgetting)
req_dir = OUT / requests

for step, arm_a, arm_b in [(0, R0_A, R0_B), (20, R20_A, R20_B), (50, R50_A, R50_B)]:
    sdir = req_dir / fstep{step}
    in_jsonl = sdir / f{arm_a}.jsonl
    out_jsonl = sdir / f{arm_b}.jsonl
    
    # Read A to preserve exact question order and prompts/gts
    seen_qids = []
    q_info = {}
    with in_jsonl.open(r, encoding=utf-8) as f:
        for line in f:
            rec = json.loads(line)
            qid = rec[question_id]
            if qid not in q_info:
                seen_qids.append(qid)
                q_info[qid] = {
                    group: rec[group],
                    prompt: rec[prompt],
                    ground_truth: rec[ground_truth],
                }
    
    count = 0
    with out_jsonl.open(w, encoding=utf-8) as f:
        for idx, qid in enumerate(seen_qids):
            info = q_info[qid]
            for r_idx in range(16, 32):
                seed = 2066900000 + idx * 100 + r_idx
                rec = {
                    request_id: f{arm_b}__{qid}__r{r_idx:02d},
                    arm: arm_b,
                    checkpoint_step: step,
                    group: info[group],
                    question_id: qid,
                    rollout_index: r_idx,
                    seed: seed,
                    prompt: info[prompt],
                    ground_truth: info[ground_truth],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + \n)
                count += 1
    print(fGenerated {out_jsonl}: {count} lines)
