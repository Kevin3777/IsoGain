#!/usr/bin/env python3
"""Build large-scale training manifest from deepscaler.json, excluding all eval/dev/retained/test/lockbox/A5 sets."""
import json
import math
import re
from pathlib import Path

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
DEEPSCALER_PATH = ROOT / 'data/DeepScaleR-Preview-Dataset/deepscaler.json'
OUT_PATH = ROOT / 'artifacts/p1b1_v2/task30_a_engine/repair_r3/task30_a_500step_train_manifest.json'


def norm_text(s: str) -> str:
    return re.sub(r'\s+', ' ', str(s).strip())


def extract_prompts_from_obj(obj) -> list[str]:
    prompts = []
    if isinstance(obj, dict):
        for key in ('questions', 'items', 'data', 'rows', 'manifest'):
            if isinstance(obj.get(key), list):
                obj = obj[key]
                break
        else:
            for k in ('prompt', 'problem', 'question', 'rendered_prompt'):
                if isinstance(obj.get(k), str):
                    prompts.append(obj[k])
            return prompts
    if isinstance(obj, list):
        for row in obj:
            if isinstance(row, dict):
                for k in ('prompt', 'problem', 'question', 'rendered_prompt'):
                    if isinstance(row.get(k), str) and row[k].strip():
                        prompts.append(row[k])
    return prompts


def collect_excluded_prompts() -> tuple[set[str], list[str]]:
    excluded = set()
    sources = []
    patterns = [
        'artifacts/p1b1_v2/representative_dev_manifest.json',
        'artifacts/p1b1_v2/expanded_dev_32x32_manifest.json',
        'artifacts/p1b1_v2/step25_scientific_pilot/dev_evaluation_manifest.json',
        'artifacts/p1b1_v2/task12_retained_bank_prep/frozen_retained_manifest.json',
        'artifacts/p1b1_v2/task25_pilot1_20261208/TASK25_INDEPENDENT_BATCH_MANIFEST.json',
        'artifacts/p1b1_v2/task29_b_forgetting/task29b_questions_manifest.json',
        'artifacts/p1b1_v2/task30_b_screen/task30_b_screen_questions.json',
    ]
    for rel in patterns:
        p = ROOT / rel
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding='utf-8'))
                ps = extract_prompts_from_obj(data)
                for x in ps:
                    excluded.add(norm_text(x))
                sources.append(f'{rel} ({len(ps)})')
            except Exception as e:
                sources.append(f'{rel} (ERR: {e})')
    return excluded, sources


def main():
    excluded, sources = collect_excluded_prompts()
    raw = json.loads(DEEPSCALER_PATH.read_text(encoding='utf-8'))
    assert isinstance(raw, list), f'Expected list, got {type(raw)}'

    questions = []
    seen_prompts = set()
    skipped_excluded = 0
    skipped_invalid = 0
    skipped_dup = 0

    for idx, row in enumerate(raw):
        prob = row.get('problem')
        ans = row.get('answer')
        if not isinstance(prob, str) or not prob.strip() or ans is None or not str(ans).strip():
            skipped_invalid += 1
            continue
        np = norm_text(prob)
        if np in excluded:
            skipped_excluded += 1
            continue
        if np in seen_prompts:
            skipped_dup += 1
            continue
        seen_prompts.add(np)
        questions.append({
            'question_id': f'ds_train_{len(questions):05d}',
            'source_index': idx,
            'role': 'train',
            'split': 'train',
            'prompt': prob,
            'answer': str(ans),
        })

    total = len(questions)
    target_presentations = 500 * 32  # 16,000
    epochs_needed = target_presentations / total if total > 0 else float('inf')

    manifest = {
        'manifest_name': 'task30_a_500step_train_manifest',
        'source_dataset': str(DEEPSCALER_PATH),
        'total_raw': len(raw),
        'total_questions': total,
        'skipped_excluded': skipped_excluded,
        'skipped_invalid': skipped_invalid,
        'skipped_dup': skipped_dup,
        'target_steps': 500,
        'prompts_per_step': 32,
        'target_presentations': target_presentations,
        'epochs_needed': round(epochs_needed, 4),
        'max_repeats_per_question': math.ceil(epochs_needed),
        'excluded_sources': sources,
        'questions': questions,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'out_path': str(OUT_PATH),
        'total_raw': len(raw),
        'total_questions': total,
        'skipped_excluded': skipped_excluded,
        'skipped_invalid': skipped_invalid,
        'skipped_dup': skipped_dup,
        'target_presentations': target_presentations,
        'epochs_needed': round(epochs_needed, 4),
        'max_repeats_per_question': math.ceil(epochs_needed),
        'excluded_sources': sources,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
