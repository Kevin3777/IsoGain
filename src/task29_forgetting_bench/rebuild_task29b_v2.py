#!/usr/bin/env python3
import json
import os
import zipfile
from collections import defaultdict
from beyond_chance_stats_r11 import QuestionPair, compute_beyond_chance_forgetting_r11

ROOT = '/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task29_b_forgetting'
OUT_DIR = os.path.join(ROOT, 'analysis_output_r11')
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    ('step0', 'A', os.path.join(ROOT, 'results/step0/R0_A_raw.jsonl')),
    ('step0', 'B', os.path.join(ROOT, 'results/step0/R0_B_raw.jsonl')),
    ('step20', 'A', os.path.join(ROOT, 'results/step20/R20_A_raw.jsonl')),
    ('step20', 'B', os.path.join(ROOT, 'results/step20/R20_B_raw.jsonl')),
    ('step50', 'A', os.path.join(ROOT, 'results/step50/R50_A_raw.jsonl')),
    ('step50', 'B', os.path.join(ROOT, 'results/step50/R50_B_raw.jsonl')),
    ('step50_noop', 'A', os.path.join(ROOT, 'results/step50_noop/R50_NOOP_A_raw.jsonl')),
]

records = []
seen_req_ids = set()
stats = defaultdict(lambda: defaultdict(lambda: {'group': None, 'n': 0, 'c': 0}))

for step, arm, fpath in FILES:
    with open(fpath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            req_id = d['request_id']
            if req_id in seen_req_ids:
                continue
            seen_req_ids.add(req_id)
            qid = d['question_id']
            grp = d.get('group', 'unknown')
            sc = d.get('score') or {}
            sem_corr = bool(sc.get('semantic_correct', False))
            stats[step][qid]['group'] = grp
            stats[step][qid]['n'] += 1
            stats[step][qid]['c'] += int(sem_corr)
            resp_text = d.get('response_text') or ''
            records.append({
                'request_id': req_id,
                'question_id': qid,
                'rollout_index': d.get('rollout_index'),
                'seed': d.get('seed'),
                'arm': d.get('arm', arm),
                'reward': sc.get('reward'),
                'semantic_correct': sem_corr,
                'format_valid': sc.get('format_valid'),
                'generated_length': len(resp_text),
                'finish_reason': d.get('finish_reason'),
            })

total_unique = len(seen_req_ids)
print(f'Total unique requests: {total_unique}')
assert total_unique == 20480, f'Expected 20480 unique requests, got {total_unique}'

ld_qids = [qid for qid, info in stats['step0'].items() if info['group'] == 'learning_dev']
ld_c = sum(stats['step0'][qid]['c'] for qid in ld_qids)
ld_n = sum(stats['step0'][qid]['n'] for qid in ld_qids)
print(f'Step0 Learning Dev: {ld_c} / {ld_n} ({ld_c / ld_n * 100:.3f}%)')
assert ld_c == 314 and ld_n == 2048, f'Expected 314/2048, got {ld_c}/{ld_n}'

manifest_path = os.path.join(OUT_DIR, 'requests_lightweight_manifest.jsonl')
with open(manifest_path, 'w', encoding='utf-8') as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

all_qids = sorted(stats['step0'].keys())
per_q = {}
for qid in all_qids:
    per_q[qid] = {
        'group': stats['step0'][qid]['group'],
        'step0': {'n': stats['step0'][qid]['n'], 'c': stats['step0'][qid]['c']},
        'step20': {'n': stats['step20'][qid]['n'], 'c': stats['step20'][qid]['c']},
        'step50': {'n': stats['step50'][qid]['n'], 'c': stats['step50'][qid]['c']},
        'step50_noop': {'n': stats['step50_noop'][qid]['n'], 'c': stats['step50_noop'][qid]['c']},
    }

per_q_path = os.path.join(OUT_DIR, 'per_question_r11.json')
with open(per_q_path, 'w', encoding='utf-8') as f:
    json.dump(per_q, f, indent=2, ensure_ascii=False)

SUBSETS = ['learning_dev', 'gsm8k_retained', 'historically_exposed_dapo']
COMPARISONS = [
    ('step0_to_step20', 'step0', 'step20'),
    ('step20_to_step50', 'step20', 'step50'),
    ('step0_to_step50', 'step0', 'step50'),
    ('step50_to_step50_noop', 'step50', 'step50_noop'),
]

summary = {
    'total_unique_requests': total_unique,
    'step0_learning_dev': {'correct': ld_c, 'total': ld_n, 'rate': ld_c / ld_n},
    'comparisons': {},
}

for comp_name, base_step, target_step in COMPARISONS:
    summary['comparisons'][comp_name] = {}
    for sub in SUBSETS + ['overall']:
        qids = [q for q in all_qids if sub == 'overall' or per_q[q]['group'] == sub]
        pairs = [
            QuestionPair(
                qid=q,
                n_base=per_q[q][base_step]['n'],
                c_base=per_q[q][base_step]['c'],
                n_target=per_q[q][target_step]['n'],
                c_target=per_q[q][target_step]['c'],
            )
            for q in qids
        ]
        res = compute_beyond_chance_forgetting_r11(pairs)
        gross_gain = sum(max(0, p.c_target - p.c_base) for p in pairs)
        gross_loss = sum(max(0, p.c_base - p.c_target) for p in pairs)
        res['gross_gain'] = gross_gain
        res['gross_loss'] = gross_loss
        summary['comparisons'][comp_name][sub] = res

summary_path = os.path.join(OUT_DIR, 'beyond_chance_summary_r11.json')
with open(summary_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

zip_path = os.path.join(ROOT, 'TASK29_B_HIGH_PRECISION_FORGETTING_FINAL_REVIEW_V2.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.write(per_q_path, 'analysis_output_r11/per_question_r11.json')
    zf.write(summary_path, 'analysis_output_r11/beyond_chance_summary_r11.json')
    zf.write(manifest_path, 'analysis_output_r11/requests_lightweight_manifest.jsonl')
    zf.write(os.path.join(ROOT, 'beyond_chance_stats_r11.py'), 'beyond_chance_stats_r11.py')

print('Wrote zip:', zip_path)
