import json
import pathlib

TASK = pathlib.Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task29_b_forgetting')
manifest = json.loads((TASK / 'task29b_questions_manifest.json').read_text(encoding='utf-8'))

# Read prompt and ground_truth from frozen R50_A.jsonl
r50a_path = TASK / 'requests/step50/R50_A.jsonl'
q_info = {}
with r50a_path.open('r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            rec = json.loads(line)
            qid = rec['question_id']
            if qid not in q_info:
                q_info[qid] = {
                    'group': rec['group'],
                    'prompt': rec['prompt'],
                    'ground_truth': rec['ground_truth'],
                }

all_qids = []
for grp in ['learning_dev', 'gsm8k_retained', 'historically_exposed_dapo']:
    for qid in manifest['groups'][grp]:
        all_qids.append((qid, grp))

assert len(all_qids) == 160, f'Expected 160 questions, got {len(all_qids)}'

noop_manifest = {
    'task': 'Task29-B Step50 No-op Re-eval (32 rollouts/question)',
    'checkpoint_step': 'step50_noop',
    'checkpoint_path': manifest['checkpoints']['step50'],
    'arm': 'R50_NOOP_A',
    'rollouts_per_question': 32,
    'total_questions': len(all_qids),
    'total_requests': len(all_qids) * 32,
    'seed_base': 3066900000,
    'groups': manifest['groups'],
}
(TASK / 'task29b_step50_noop_manifest.json').write_text(json.dumps(noop_manifest, indent=2), encoding='utf-8')

out_dir = TASK / 'requests/step50_noop'
out_dir.mkdir(parents=True, exist_ok=True)
out_jsonl = out_dir / 'R50_NOOP_A.jsonl'

count = 0
non_empty_prompt = 0
with out_jsonl.open('w', encoding='utf-8') as f:
    for idx, (qid, grp) in enumerate(all_qids):
        info = q_info[qid]
        prompt = info['prompt']
        gt = info['ground_truth']
        for r_idx in range(32):
            seed = 3066900000 + idx * 100 + r_idx
            rec = {
                'request_id': f'R50_NOOP_A__{qid}__r{r_idx:02d}',
                'arm': 'R50_NOOP_A',
                'checkpoint_step': 'step50_noop',
                'group': grp,
                'question_id': qid,
                'rollout_index': r_idx,
                'seed': seed,
                'prompt': prompt,
                'ground_truth': gt,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            count += 1
            if isinstance(prompt, str) and prompt.strip():
                non_empty_prompt += 1

print(f'NOOP_PREP_OK total_requests={count} non_empty_prompt={non_empty_prompt}')
