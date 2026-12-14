#!/usr/bin/env python3
"""Select only frozen S-side base-correct responses; never parse T rows."""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T17 = ROOT / 'artifacts/p1b1_v2/task17'
T27 = ROOT / 'artifacts/p1b1_v2/task27_active_control'
FREEZE = T27 / 'manifests/TASK27_P1_FROZEN_ASSETS.json'
OUT = T27 / 'phase0/P1'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_s_rows_only(path, s_ids):
    """Filter physical lines by S ID before json.loads; T lines are never parsed."""
    picked = defaultdict(list)
    # Match the question_id JSON field exactly before parsing. A substring test
    # could accidentally match a different ID (for example q1 inside q10).
    qid_patterns = [
        (qid, re.compile(r'"question_id"\s*:\s*"' + re.escape(qid) + r'"'))
        for qid in s_ids
    ]
    with Path(path).open('r', encoding='utf-8', newline='') as f:
        for line_no, line in enumerate(f, 1):
            matched = [qid for qid, pattern in qid_patterns if pattern.search(line)]
            if not matched:
                continue
            row = json.loads(line)
            qid = str(row.get('question_id'))
            if qid not in s_ids or qid not in matched:
                raise RuntimeError(f'{path}:{line_no}: ID filter/parser mismatch')
            if row.get('checkpoint_tag') != 'base':
                raise RuntimeError(f'{qid}: expected frozen base/Step0 source, got {row.get("checkpoint_tag")}')
            if bool(row.get('semantic_correct')) and int(row.get('train_reward', 0)) == 1:
                ids = row.get('completion_token_ids') or []
                if ids:
                    picked[qid].append(row)
    return picked


def main():
    frozen = read_json(FREEZE)
    s_ids = set(map(str, frozen['S_question_ids']))
    core_manifest = read_json(T17 / 'attempt_train_closure_final_20261204/4b/retained_set_manifest.json')
    ext_manifest = read_json(T17 / 'attempt_train_closure_extension_20261204/4b/retained_extension_stable_manifest.json')
    core_ids = set(map(str, core_manifest['question_ids']))
    ext_ids = {str(x['question_id']) for x in ext_manifest['stable_questions']}
    if not s_ids <= (core_ids | ext_ids) or (core_ids & ext_ids):
        raise RuntimeError('S does not map exactly into frozen Core/Expanded retained manifests')
    sources = (
        ('Core', core_ids, T17 / 'attempt_train_closure_final_20261204/4b/evaluation/retained_step0/raw.jsonl'),
        ('Expanded', ext_ids, T17 / 'attempt_train_closure_extension_20261204/4b/evaluation/retained_step0/raw.jsonl'),
    )
    by_q = defaultdict(list)
    parsed_s_rows = 0
    for cohort, cohort_ids, path in sources:
        qset = s_ids & cohort_ids
        if not qset:
            continue
        found = read_s_rows_only(path, qset)
        for qid, rows in found.items():
            for row in rows:
                row['_task27_cohort'] = cohort
                by_q[qid].append(row)
                parsed_s_rows += 1
    if set(by_q) != s_ids:
        raise RuntimeError(f'missing frozen base-correct S responses: {sorted(s_ids-set(by_q))}')
    selected = []
    source_ids = set()
    for qid in sorted(s_ids):
        rows = by_q[qid]
        row = min(rows, key=lambda x: (int(x.get('rollout_index', 0)), str(x['request_id'])))
        rid = str(row['request_id'])
        if rid in source_ids:
            raise RuntimeError(f'duplicate frozen S response request ID: {rid}')
        source_ids.add(rid)
        selected.append({
            'question_id': qid,
            'cohort': row['_task27_cohort'],
            'source_request_id': rid,
            'source_rollout_index': int(row.get('rollout_index', 0)),
            'prompt_token_ids': list(map(int, row['prompt_token_ids'])),
            'response_token_ids': list(map(int, row['completion_token_ids'])),
            'response_tokens': len(row['completion_token_ids']),
            'source_checkpoint': 'base',
            'source_protocol': row.get('protocol'),
            'temperature': row.get('temperature'),
            'top_p': row.get('top_p'),
            'top_k': row.get('top_k'),
            'semantic_correct_at_base': True,
            'reward_at_base': 1,
        })
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl'
    tmp = dest.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, dest)
    report = {
        'status': 'FROZEN_S_PROBES_READY',
        'question_count': len(selected),
        'S_question_ids': sorted(s_ids),
        'selected_fixed_responses': len(selected),
        'base_source_rows_parsed_for_S': parsed_s_rows,
        'target_rows_parsed': 0,
        'target_labels_read': False,
        'selection_rule': 'lowest Step0 rollout_index with semantic_correct=true and strict reward=1; ties by request_id',
        'probability_protocol_for_gradient': 'Task26 FP32 mean-token NLL at temperature=0.6; no autocast; fixed token IDs',
        'output': str(dest),
    }
    p = OUT / 'TASK27_P1_S_PROBE_SELECTION.json'
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
