#!/usr/bin/env python3
"""Freeze Task27 P1 fixed T-side responses after common radius is frozen."""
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
RADIUS = T27 / 'phase0/P1/directions_coefficients_v1/TASK27_P1_FINAL_RADIUS_DECISION.json'
OUT = T27 / 'phase0/P1'
TARGET_PROBES = OUT / 'TASK27_P1_TARGET_FIXED_PROBES_T.jsonl'
TARGET_REPORT = OUT / 'TASK27_P1_T_PROBE_SELECTION.json'

def read_json(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)

def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def read_matching_rows(path: Path, qids: set[str]):
    patterns = [(qid, re.compile(r'"question_id"\s*:\s*"' + re.escape(qid) + r'"')) for qid in qids]
    found = defaultdict(list)
    parsed = 0
    with path.open('r', encoding='utf-8', newline='') as f:
        for line_no, line in enumerate(f, 1):
            matches = [qid for qid, pattern in patterns if pattern.search(line)]
            if not matches:
                continue
            row = json.loads(line)
            qid = str(row.get('question_id'))
            if qid not in qids or qid not in matches:
                raise RuntimeError(f'{path}:{line_no}: exact question filter mismatch')
            if row.get('checkpoint_tag') != 'base':
                continue
            if bool(row.get('semantic_correct')) and int(row.get('train_reward', 0)) == 1:
                if row.get('prompt_token_ids') and row.get('completion_token_ids'):
                    found[qid].append(row)
                    parsed += 1
    return found, parsed

def main():
    radius = read_json(RADIUS)
    if radius.get('decision') != 'PASS_ORIGINAL_RADIUS' or float(radius.get('radius_multiplier', -1)) != 1.0:
        raise RuntimeError('final common-radius pass record is missing or not the original radius')
    if not all(radius.get('arms', {}).get(f'A{i}', {}).get('main_1pct_gate_pass') for i in range(1, 6)):
        raise RuntimeError('all five frozen 1% gates must pass before T evaluation preparation')
    frozen = read_json(FREEZE)
    s_ids = set(map(str, frozen['S_question_ids']))
    t_ids = set(map(str, frozen['T_question_ids']))
    train_ids = set(map(str, frozen['train_question_ids']))
    if len(s_ids) != 19 or len(t_ids) != 19 or s_ids & t_ids or t_ids & train_ids:
        raise RuntimeError('frozen S/T/train split is invalid')
    core_dir = T17 / 'attempt_train_closure_final_20261204/4b'
    ext_dir = T17 / 'attempt_train_closure_extension_20261204/4b'
    core_manifest = read_json(core_dir / 'retained_set_manifest.json')
    ext_manifest = read_json(ext_dir / 'retained_extension_stable_manifest.json')
    core_ids = set(map(str, core_manifest['question_ids']))
    ext_ids = {str(x['question_id']) for x in ext_manifest['stable_questions']}
    if core_ids & ext_ids or not t_ids <= core_ids | ext_ids:
        raise RuntimeError('T does not map to the frozen Core/Expanded retained manifests')
    sources = (
        ('Core', core_ids, core_dir / 'evaluation/retained_step0/raw.jsonl'),
        ('Expanded', ext_ids, ext_dir / 'evaluation/retained_step0/raw.jsonl'),
    )
    by_q = defaultdict(list)
    parsed = 0
    for cohort, cohort_ids, path in sources:
        qset = t_ids & cohort_ids
        if qset:
            found, n = read_matching_rows(path, qset)
            parsed += n
            for qid, rows in found.items():
                for row in rows:
                    row['_task27_cohort'] = cohort
                    by_q[qid].append(row)
    if set(by_q) != t_ids:
        raise RuntimeError(f'missing frozen base-correct T references: {sorted(t_ids-set(by_q))}')
    selected = []
    source_ids = set()
    for qid in sorted(t_ids):
        row = min(by_q[qid], key=lambda x: (int(x.get('rollout_index', 0)), str(x['request_id'])))
        rid = str(row['request_id'])
        if rid in source_ids:
            raise RuntimeError(f'duplicate T source request ID: {rid}')
        source_ids.add(rid)
        selected.append({
            'question_id': qid,
            'role': 'T',
            'cohort': row['_task27_cohort'],
            'source_request_id': rid,
            'source_reference_id': rid,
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
    tmp = TARGET_PROBES.with_suffix('.jsonl.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, TARGET_PROBES)
    report = {
        'status': 'FROZEN_T_EVALUATION_PROBES_READY',
        'prepared_after_final_radius_freeze': str(RADIUS),
        'final_common_radius': radius['final_common_radius'],
        'question_count': len(selected),
        'T_question_ids': sorted(t_ids),
        'selected_fixed_responses': len(selected),
        'base_source_rows_parsed_for_T': parsed,
        'selection_rule': 'Task26-compatible frozen Step0 reference rule: lowest rollout_index with semantic_correct=true and strict reward=1; ties by request_id',
        'role': 'T; evaluation only after final common radius freeze; never used by solver, gradients, active-set, or radius selection',
        'probability_protocol': 'FP32 fixed-response token-mean NLL at temperature=0.6; no autocast/TF32; fixed prompt and response token IDs',
        'output': str(TARGET_PROBES),
    }
    atomic_json(TARGET_REPORT, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()