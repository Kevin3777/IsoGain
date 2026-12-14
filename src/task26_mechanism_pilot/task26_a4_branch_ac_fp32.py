#!/usr/bin/env python3
"""FP32 A/C-only forward evaluation for frozen Task25 branch checkpoints.

This worker intentionally opens only the physically separated Anchor/Calibration
labels and tokenization file. It never reads Evaluation labels, prompts, gradients,
or branch outcomes. It computes raw data for later A/C predictor development; it
does not fit or select a predictor.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART = ROOT / 'artifacts/p1b1_v2'
T25 = ART / 'task25_pilot1_20261208'
T26 = ART / 'task26_pilot2a_v3'
A4 = T26 / 'a4/v2_step17_exposed_math'
STEP20 = ART / 'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
OUT_ROOT = A4 / 'branch_ac_fp32'
T25_SCRIPTS = T25 / 'scripts'
T25_SCRIPTS_STR = str(T25_SCRIPTS)
if T25_SCRIPTS_STR not in sys.path:
    sys.path.insert(0, T25_SCRIPTS_STR)

from task25_exact_gain_eval import configure_fp32, forward_log_probs_temp06, load_model

STATES = ('baseline01', 'baseline02', 'positive_A', 'positive_B', 'negative_A', 'negative_B')
EXPECTED_AC = {'math': 48, 'nonmath': 48}


def readj(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def appendj(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def state_checkpoint(batch_id: str, state: str) -> Path:
    branch_id = f'{batch_id}-{state}'
    branch_dir = T25 / 'updates' / batch_id / 'branches' / branch_id
    result_path = branch_dir / 'branch_train_result.json'
    if not result_path.is_file():
        raise FileNotFoundError(f'missing completed branch record: {result_path}')
    result = json.loads(result_path.read_text(encoding='utf-8'))
    if result.get('status') != 'BRANCH_UPDATE_COMPLETE' or int(result.get('global_step_after', -1)) != 21:
        raise RuntimeError(f'{branch_id}: branch update record is not complete')
    cp = Path(result['branch_checkpoint']).resolve()
    allowed = (T25 / 'updates' / batch_id / 'branches').resolve()
    if allowed not in cp.parents:
        raise RuntimeError(f'{branch_id}: checkpoint escaped frozen branch root: {cp}')
    for required in ('config.json', 'model.safetensors.index.json'):
        if not (cp / required).is_file():
            raise FileNotFoundError(f'{branch_id}: checkpoint missing {required}: {cp}')
    return cp


def score_mmlu_sequence(model, full_ids, suffix_ids, torch):
    import torch.nn.functional as F

    if len(full_ids) <= len(suffix_ids) or not suffix_ids:
        raise RuntimeError('invalid MMLU full sequence / suffix')
    ids = torch.tensor(list(map(int, full_ids)), dtype=torch.long, device='cuda:0').unsqueeze(0)
    mask = torch.ones_like(ids)
    keep = len(suffix_ids) + 1
    kwargs = {'input_ids': ids, 'attention_mask': mask, 'use_cache': False}
    try:
        kwargs['logits_to_keep'] = keep
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            logits = model(**kwargs).logits.float()
        if logits.shape[1] == keep:
            pred_logits = logits[0, :-1, :]
        else:
            # Some model versions accept the kwarg but ignore its semantics.
            kwargs.pop('logits_to_keep', None)
            with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
                logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
            pred_logits = logits[0, -keep:-1, :]
    except TypeError:
        kwargs.pop('logits_to_keep', None)
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
        pred_logits = logits[0, -keep:-1, :]
    if pred_logits.shape[0] != len(suffix_ids):
        raise RuntimeError(f'MMLU causal alignment mismatch: {pred_logits.shape[0]} vs {len(suffix_ids)}')
    targets = torch.tensor(list(map(int, suffix_ids)), dtype=torch.long, device='cuda:0')
    values = F.log_softmax(pred_logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    return values.detach().double().cpu().numpy()


def load_ac_inputs():
    # These are physically separated A/C-only files. Do not replace with the
    # combined scoring-label file or full-domain Evaluation inputs.
    items = readj(A4 / 'TASK26_A4_FROZEN_ITEMS_AC.jsonl')
    tokens = readj(A4 / 'TASK26_A4_PROMPT_TOKENIZATION_AC.jsonl')
    labels = readj(A4 / 'TASK26_A4_SCORING_AC_LABELS.jsonl')
    fixed_math = readj(A4 / 'baseline_step20/TASK26_A4_MATH_FIXED_PROBES.jsonl')

    roles = {str(x['question_id']): str(x['role']) for x in items}
    if any(role not in ('anchor', 'calibration') for role in roles.values()):
        raise RuntimeError('A/C items file contains non-AC role')
    allowed = set(roles)
    token_by = {str(x['question_id']): x for x in tokens}
    label_by = {str(x['question_id']): x for x in labels}
    if len(token_by) != len(tokens) or len(label_by) != len(labels):
        raise RuntimeError('duplicate A/C tokenization or label rows')
    if set(token_by) != allowed or set(label_by) != allowed:
        raise RuntimeError('A/C tokenization, items, and label question sets differ')
    if any(token_by[q].get('role') not in ('anchor', 'calibration') for q in token_by):
        raise RuntimeError('A/C tokenization contains Evaluation role')
    if len([q for q in allowed if token_by[q]['task'] == 'math']) != EXPECTED_AC['math']:
        raise RuntimeError('expected exactly 48 math Anchor/Calibration questions')
    if len([q for q in allowed if token_by[q]['task'] == 'nonmath']) != EXPECTED_AC['nonmath']:
        raise RuntimeError('expected exactly 48 MMLU Anchor/Calibration questions')
    if any(str(x['question_id']) not in allowed or roles[str(x['question_id'])] not in ('anchor', 'calibration') for x in fixed_math):
        raise RuntimeError('math fixed probes contain non-AC rows')
    if not all(x.get('completion_token_ids') for x in fixed_math):
        raise RuntimeError('empty fixed correct-response token IDs')
    for qid, item in token_by.items():
        if item['task'] == 'nonmath':
            if set(item['option_suffix_token_ids']) != {'A', 'B', 'C', 'D'}:
                raise RuntimeError(f'{qid}: incomplete frozen option suffixes')
            if any(len(item['option_suffix_token_ids'][k]) != item['option_suffix_token_counts'][k] for k in ('A','B','C','D')):
                raise RuntimeError(f'{qid}: option suffix count mismatch')
    return roles, token_by, label_by, fixed_math


def eval_one_state(batch_id, state, cp, roles, token_by, label_by, fixed_math, torch, device):
    outdir = OUT_ROOT / batch_id / state
    outdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = outdir / 'TASK26_A4_AC_FP32.jsonl'
    summary_path = outdir / 'TASK26_A4_AC_FP32_SUMMARY.json'
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if summary.get('status') == 'COMPLETE' and summary.get('checkpoint') == str(cp):
            print(json.dumps({'event': 'STATE_ALREADY_COMPLETE', 'batch_id': batch_id, 'state': state}), flush=True)
            return summary
    prior = readj(out_jsonl) if out_jsonl.is_file() else []
    prior_by = {(str(r['task']), str(r['question_id'])): r for r in prior}
    if len(prior_by) != len(prior):
        raise RuntimeError(f'{out_jsonl}: duplicate task/question rows')
    expected = {('math', str(x['question_id'])) for x in fixed_math}
    expected |= {('nonmath', q) for q, x in token_by.items() if x['task'] == 'nonmath'}
    if not set(prior_by).issubset(expected):
        raise RuntimeError(f'{out_jsonl}: contains unexpected/non-AC question')
    t0 = time.perf_counter()
    model = load_model(cp, torch, device)
    model.eval()
    print(json.dumps({'event': 'MODEL_LOADED', 'batch_id': batch_id, 'state': state,
                      'checkpoint': str(cp)}, ensure_ascii=False), flush=True)

    math_done = 0
    for probe in fixed_math:
        qid = str(probe['question_id'])
        key = ('math', qid)
        if key in prior_by:
            continue
        inp = list(map(int, token_by[qid]['prompt_token_ids']))
        response = list(map(int, probe['completion_token_ids']))
        lp = forward_log_probs_temp06(model, inp, response, torch, device).detach().double().cpu().numpy()
        row = {
            'batch_id': batch_id, 'state': state, 'task': 'math', 'question_id': qid,
            'role': roles[qid], 'checkpoint': str(cp), 'source_request_id': probe['source_request_id'],
            'response_tokens': int(len(lp)), 'temperature': 0.6,
            'score_definition': 'FP32 model/logits; log_softmax(logits/0.6); token-mean fixed correct-response NLL',
            'response_nll_token_mean': float(-np.mean(lp, dtype=np.float64)),
            'response_nll_sum': float(-np.sum(lp, dtype=np.float64)),
            'response_logprob_sum': float(np.sum(lp, dtype=np.float64)),
            'token_logprobs_fp64': lp.tolist(), 'backend': 'Transformers FP32',
        }
        appendj(out_jsonl, row); prior_by[key] = row; math_done += 1
        if math_done % 8 == 0:
            print(json.dumps({'event': 'MATH_AC_PROGRESS', 'batch_id': batch_id, 'state': state,
                              'done': math_done, 'total': len(fixed_math), 'elapsed_seconds': time.perf_counter()-t0}), flush=True)

    import torch.nn.functional as F
    mmlu_done = 0
    for qid, item in token_by.items():
        if item['task'] != 'nonmath':
            continue
        key = ('nonmath', qid)
        if key in prior_by:
            continue
        scores = {}
        token_scores = {}
        for label in ('A', 'B', 'C', 'D'):
            suffix = list(map(int, item['option_suffix_token_ids'][label]))
            full = list(map(int, item['option_full_token_ids'][label]))
            if full[-len(suffix):] != suffix:
                raise RuntimeError(f'{qid}/{label}: full token sequence/suffix mismatch')
            vals = score_mmlu_sequence(model, full, suffix, torch)
            scores[label] = float(np.sum(vals, dtype=np.float64))
            token_scores[label] = vals.tolist()
        gold_field = str(label_by[qid]['gold_field'])
        gold_value = label_by[qid]['gold_value']
        if isinstance(gold_value, str) and gold_value in ('A', 'B', 'C', 'D'):
            gold = ('A', 'B', 'C', 'D').index(gold_value)
        else:
            gold = int(gold_value)
        if not 0 <= gold < 4:
            raise RuntimeError(f'{qid}: invalid MMLU gold index {gold_value!r}')
        score_vec = np.asarray([scores[x] for x in ('A','B','C','D')], dtype=np.float64)
        shifted = score_vec - np.max(score_vec)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        order = np.argsort(score_vec)[::-1]
        gold_label = ('A','B','C','D')[gold]
        margin = float(score_vec[gold] - np.max(np.delete(score_vec, gold)))
        row = {
            'batch_id': batch_id, 'state': state, 'task': 'nonmath', 'question_id': qid,
            'role': roles[qid], 'checkpoint': str(cp), 'subject': item.get('subject'),
            'domain': item.get('domain'), 'gold_field': gold_field, 'gold_index': gold,
            'candidate_logprobs': scores, 'candidate_token_logprobs': token_scores,
            'gold_nll': float(-np.log(probs[gold])), 'gold_probability': float(probs[gold]),
            'gold_margin': margin, 'gold_rank': int(np.where(order == gold)[0][0]) + 1,
            'prediction_index': int(np.argmax(score_vec)), 'correct': int(np.argmax(score_vec)) == gold,
            'score_temperature': 1.0,
            'score_definition': 'FP32 conditional option sequence logprobs; four-choice -log_softmax(scores)[gold]; Task18 actual-newline tokenized prompt',
            'backend': 'Transformers FP32',
        }
        appendj(out_jsonl, row); prior_by[key] = row; mmlu_done += 1
        if mmlu_done % 8 == 0:
            print(json.dumps({'event': 'MMLU_AC_PROGRESS', 'batch_id': batch_id, 'state': state,
                              'done': mmlu_done, 'total': EXPECTED_AC['nonmath'], 'elapsed_seconds': time.perf_counter()-t0}), flush=True)
    del model
    torch.cuda.empty_cache()
    rows = readj(out_jsonl)
    keys = {(str(r['task']), str(r['question_id'])) for r in rows}
    if keys != expected:
        raise RuntimeError(f'{batch_id}/{state}: A/C coverage {len(keys)}/{len(expected)}')
    mmlu = [r for r in rows if r['task'] == 'nonmath']
    summary = {
        'status': 'COMPLETE', 'batch_id': batch_id, 'state': state, 'checkpoint': str(cp),
        'math_fixed_response_questions': len(fixed_math), 'math_roles': {
            'anchor': sum(roles[str(x['question_id'])] == 'anchor' for x in fixed_math),
            'calibration': sum(roles[str(x['question_id'])] == 'calibration' for x in fixed_math)},
        'mmlu_ac_questions': len(mmlu), 'mmlu_accuracy': sum(bool(x['correct']) for x in mmlu)/len(mmlu),
        'mmlu_mean_gold_nll': float(np.mean([x['gold_nll'] for x in mmlu])),
        'mmlu_mean_gold_margin': float(np.mean([x['gold_margin'] for x in mmlu])),
        'math_precision': 'FP32 model/logits, FP64 reductions/storage; no autocast/TF32',
        'mmlu_precision': 'FP32 model/logits, FP64 reductions/storage; no autocast/TF32',
        'evaluation_labels_opened': False, 'evaluation_gradients_or_damage_read': False,
        'anchor_calibration_only': True, 'rows': len(rows), 'elapsed_seconds': time.perf_counter()-t0,
        'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
        'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()), 'job_id': os.getenv('SLURM_JOB_ID'),
        'output_jsonl': str(out_jsonl),
    }
    atomic_json(summary_path, summary)
    print(json.dumps({'event': 'STATE_COMPLETE', **summary}, ensure_ascii=False), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', choices=[f'P{i}' for i in range(1, 9)])
    ap.add_argument('--step20-reference', action='store_true')
    args = ap.parse_args()
    if bool(args.batch_id) == bool(args.step20_reference):
        ap.error('select exactly one of --batch-id P1..P8 or --step20-reference')
    import torch
    configure_fp32(torch)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f'expected exactly one visible H100, got {torch.cuda.device_count()}')
    roles, token_by, label_by, fixed_math = load_ac_inputs()
    device = torch.device('cuda:0')
    if args.step20_reference:
        outdir = OUT_ROOT / 'step20_reference'
        out_jsonl = outdir / 'TASK26_A4_AC_FP32.jsonl'
        outdir.mkdir(parents=True, exist_ok=True)
        summary_path = outdir / 'TASK26_A4_AC_FP32_SUMMARY.json'
        if summary_path.is_file():
            prior_summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if prior_summary.get('status') == 'COMPLETE' and out_jsonl.is_file():
                print(json.dumps({'event':'STEP20_REFERENCE_ALREADY_COMPLETE', **prior_summary}, ensure_ascii=False), flush=True)
                return
        # Use a private work key so the shared reference is written once and
        # never races with any P1-P8 batch directory.
        summary = eval_one_state('REFERENCE', 'step20', STEP20, roles, token_by, label_by, fixed_math, torch, device)
        generated_dir = OUT_ROOT / 'REFERENCE' / 'step20'
        generated = generated_dir / 'TASK26_A4_AC_FP32.jsonl'
        generated_summary = generated_dir / 'TASK26_A4_AC_FP32_SUMMARY.json'
        if not generated.is_file() or not generated_summary.is_file():
            raise RuntimeError('Step20 reference evaluation did not produce complete outputs')
        if out_jsonl.exists():
            raise RuntimeError(f'refusing to overwrite existing reference output: {out_jsonl}')
        os.replace(generated, out_jsonl)
        os.replace(generated_summary, summary_path)
        summary['batch_id'] = 'STEP20'
        summary['state'] = 'step20'
        summary['output_jsonl'] = str(out_jsonl)
        atomic_json(summary_path, summary)
        print(json.dumps({'event':'STEP20_REFERENCE_COMPLETE', **summary}, ensure_ascii=False), flush=True)
        return
    batch_id = args.batch_id
    summaries = []
    for state in STATES:
        cp = state_checkpoint(batch_id, state)
        summaries.append(eval_one_state(batch_id, state, cp, roles, token_by, label_by, fixed_math, torch, device))
    atomic_json(OUT_ROOT / batch_id / 'TASK26_A4_BATCH_SUMMARY.json', {
        'status': 'COMPLETE', 'batch_id': batch_id, 'states': summaries,
        'evaluation_labels_opened': False, 'independent_batch_directory': str(OUT_ROOT / batch_id),
    })


if __name__ == '__main__':
    main()
