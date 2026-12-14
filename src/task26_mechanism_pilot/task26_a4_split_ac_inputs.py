#!/usr/bin/env python3
"""Create physically separate A/C-only records for Task26 A4 branch evaluation.

This filters public frozen role/tokenization metadata and never opens gold labels.
The already-separated A/C labels are consumed later by the A/C-only evaluator.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
A4 = ROOT / 'artifacts/p1b1_v2/task26_pilot2a_v3/a4/v2_step17_exposed_math'


def readj(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def writej(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    items = readj(A4 / 'TASK26_A4_FROZEN_ITEMS.jsonl')
    allowed = {str(x['question_id']): x for x in items if x['role'] in ('anchor', 'calibration')}
    if len(allowed) != 96:
        raise RuntimeError(f'expected 96 unique A/C QIDs, got {len(allowed)}')
    tokens = readj(A4 / 'TASK26_A4_PROMPT_TOKENIZATION.jsonl')
    selected = [x for x in tokens if str(x['question_id']) in allowed]
    if len(selected) != 96 or {str(x['question_id']) for x in selected} != set(allowed):
        raise RuntimeError('A/C tokenization coverage mismatch')
    if any(x.get('role') not in ('anchor', 'calibration') for x in selected):
        raise RuntimeError('non-A/C row entered the tokenization subset')
    items_ac = [{k: x[k] for k in ('question_id', 'task', 'domain', 'role', 'source_split', 'selection_seed', 'selection_order')}
                for x in allowed.values()]
    items_ac.sort(key=lambda x: (x['task'], x['selection_order']))
    selected.sort(key=lambda x: (x['task'], x['role'], x['question_id']))
    out_items = A4 / 'TASK26_A4_FROZEN_ITEMS_AC.jsonl'
    out_tokens = A4 / 'TASK26_A4_PROMPT_TOKENIZATION_AC.jsonl'
    # Refuse replacement so a rerun cannot silently change frozen A/C inputs.
    if out_items.exists() or out_tokens.exists():
        existing_items = readj(out_items) if out_items.exists() else []
        existing_tokens = readj(out_tokens) if out_tokens.exists() else []
        if existing_items != items_ac or existing_tokens != selected:
            raise RuntimeError('existing A/C-only input differs; refusing overwrite')
    else:
        writej(out_items, items_ac)
        writej(out_tokens, selected)
    print(json.dumps({'status': 'COMPLETE', 'items_ac': len(items_ac), 'tokenization_ac': len(selected),
                      'evaluation_rows_in_outputs': 0, 'gold_labels_opened': False,
                      'items_path': str(out_items), 'tokenization_path': str(out_tokens)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
