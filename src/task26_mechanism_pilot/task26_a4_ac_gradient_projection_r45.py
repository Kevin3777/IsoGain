#!/usr/bin/env python3
"""Task26-R4.3 A/C-only FP32 gradient projection worker.

Reads one immutable Task25 batch's Task26 map cache and physically separated
Task26 A/C inputs. It never opens Evaluation inputs or outcome labels. One
question's gradient is streamed into scalar projections, then discarded.
Outputs are per-question atomic JSON files in a batch/state-specific directory
so independent jobs can resume without sharing output or scratch paths.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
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
TOKENIZER = ROOT / 'models/Qwen3-4B-Base'
T25_SCRIPTS = T25 / 'scripts'
T19_SCRIPTS = ART / 'task19/pilot1_p0_20261205/scripts'
SOURCE_VERSION = 'task26-r4.5.1-a4-online-five-vector-v1'
COMPATIBLE_ROW_VERSIONS = {SOURCE_VERSION, 'task26-r4.3.5-a4-ac-grad-projection-v1.2',
                           'task26-r4.3.4-a4-ac-grad-projection-v1.1',
                           'task26-r4.3.3-a4-ac-grad-projection-v1'}
N_TOTAL = 4_022_468_096
VECTOR_BYTES = 4 * N_TOTAL
TEMP_MATH = 0.6
CHUNK = 1_000_000
LABELS = ('A', 'B', 'C', 'D')

if str(T25_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(T25_SCRIPTS))
if str(T19_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(T19_SCRIPTS))


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path):
    import csv
    with path.open('r', encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_json_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getenv("SLURM_JOB_ID", os.getpid())}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def canonical_layout(path: Path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    return raw['parameters'] if isinstance(raw, dict) else raw


def load_frozen_ac_inputs(batch_id: str):
    # These files contain only frozen Anchor/Calibration rows. Do not substitute
    # the combined label file or the all-role tokenization file.
    item_path = A4 / 'TASK26_A4_FROZEN_ITEMS_AC.jsonl'
    token_path = A4 / 'TASK26_A4_PROMPT_TOKENIZATION_AC.jsonl'
    label_path = A4 / 'TASK26_A4_SCORING_AC_LABELS.jsonl'
    fixed_path = A4 / 'baseline_step20/TASK26_A4_MATH_FIXED_PROBES.jsonl'
    items = read_jsonl(item_path)
    tokens = read_jsonl(token_path)
    labels = read_jsonl(label_path)
    fixed = read_jsonl(fixed_path)
    roles = {str(x['question_id']): str(x['role']) for x in items}
    allowed = set(roles)
    if not allowed or any(x not in ('anchor', 'calibration') for x in roles.values()):
        raise RuntimeError('A/C item file is empty or contains a non-A/C role')
    token_by = {str(x['question_id']): x for x in tokens}
    label_by = {str(x['question_id']): x for x in labels}
    if len(token_by) != len(tokens) or len(label_by) != len(labels):
        raise RuntimeError('duplicate A/C tokenization or label rows')
    if set(token_by) != allowed or set(label_by) != allowed:
        raise RuntimeError('A/C item/token/label ID sets do not match')
    if len([q for q in allowed if token_by[q]['task'] == 'math']) != 48:
        raise RuntimeError('expected 48 frozen A/C math questions')
    if len([q for q in allowed if token_by[q]['task'] == 'nonmath']) != 48:
        raise RuntimeError('expected 48 frozen A/C MMLU questions')
    if any(str(x['question_id']) not in allowed for x in fixed):
        raise RuntimeError('fixed math probe contains a non-A/C question')
    if any(not x.get('completion_token_ids') for x in fixed):
        raise RuntimeError('fixed math probe has empty completion tokens')
    if any(not x.get('prompt_token_ids') for x in token_by.values()):
        raise RuntimeError('A/C tokenization has empty prompt tokens')

    base_rows = read_csv(T26 / 'results/TASK26_A4_AC_BASELINE_AND_PAIRS.csv')
    baseline_delta = {}
    for row in base_rows:
        qid = str(row.get('question_id', ''))
        if row.get('batch_id') == batch_id and row.get('state') == 'baseline01' and qid in allowed:
            if qid in baseline_delta:
                raise RuntimeError(f'duplicate A/C baseline01 row for {batch_id}/{qid}')
            baseline_delta[qid] = float(row['state_delta_nll'])
    if not set(baseline_delta).issubset(allowed):
        raise RuntimeError('A/C baseline target rows include out-of-role IDs')
    return roles, token_by, label_by, fixed, baseline_delta


def selected_questions(task, role, roles, token_by, fixed):
    items = []
    fixed_by = {str(x['question_id']): x for x in fixed}
    for qid, tok in token_by.items():
        this_task = 'mmlu' if tok['task'] == 'nonmath' else 'math'
        this_role = roles[qid]
        if task != 'all' and this_task != task:
            continue
        if role != 'all' and this_role != role:
            continue
        if this_task == 'math' and qid not in fixed_by:
            continue
        items.append({'question_id': qid, 'task': this_task, 'role': this_role,
                      'tokenization': tok, 'fixed_probe': fixed_by.get(qid)})
    items.sort(key=lambda x: (x['task'], 0 if x['role'] == 'anchor' else 1, x['question_id']))
    return items


def score_mmlu_option(model, full_ids, suffix_ids, torch):
    import torch.nn.functional as F
    if not suffix_ids or len(full_ids) <= len(suffix_ids):
        raise RuntimeError('invalid MMLU full/suffix token sequence')
    if list(map(int, full_ids[-len(suffix_ids):])) != list(map(int, suffix_ids)):
        raise RuntimeError('frozen MMLU full option sequence does not end in frozen suffix')
    prompt_len = len(full_ids) - len(suffix_ids)
    ids = torch.tensor(list(map(int, full_ids)), dtype=torch.long, device='cuda:0').unsqueeze(0)
    attention = torch.ones_like(ids)
    with torch.autocast(device_type='cuda', enabled=False):
        hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        response_hidden = hidden[0, prompt_len - 1:prompt_len + len(suffix_ids) - 1, :]
        if response_hidden.shape[0] != len(suffix_ids):
            raise RuntimeError('MMLU causal alignment mismatch')
        logits = model.lm_head(response_hidden).float()
        targets = torch.tensor(list(map(int, suffix_ids)), dtype=torch.long, device='cuda:0')
        logp = F.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    return logp.sum()


def make_question_gradient(model, question, labels, torch):
    from task25_batch_sensitivity_v1 import logprobs
    tok = question['tokenization']
    if question['task'] == 'math':
        probe = question['fixed_probe']
        lp = logprobs(model, tok['prompt_token_ids'], probe['completion_token_ids'], torch, bf16=False)
        loss = -lp.double().mean()
        objective = 'FP32 fixed-correct-response token-mean NLL; log_softmax(logits/0.6)'
        aux = {'response_tokens': int(len(probe['completion_token_ids'])),
               'source_request_id': probe['source_request_id'], 'temperature': TEMP_MATH}
    else:
        qid = question['question_id']
        item = tok
        label = labels[qid]['gold_value']
        gold = LABELS.index(label) if isinstance(label, str) and label in LABELS else int(label)
        if not 0 <= gold < 4:
            raise RuntimeError(f'{qid}: invalid A/C MMLU gold value {label!r}')
        option_scores = []
        for letter in LABELS:
            suffix = item['option_suffix_token_ids'][letter]
            full = item['option_full_token_ids'][letter]
            option_scores.append(score_mmlu_option(model, full, suffix, torch))
        scores = torch.stack(option_scores)
        loss = -torch.log_softmax(scores, dim=0)[gold]
        objective = 'FP32 normalized four-option Gold NLL; -log_softmax(sequence_logprobs_ABCD)[gold], Task18 actual-newline tokens'
        aux = {'gold_index': gold, 'option_sequence_logprobs': [float(x.detach().double().cpu()) for x in scores],
               'score_temperature': 1.0}
    value = float(loss.detach().double().cpu())
    loss.backward()
    return value, objective, aux


def load_projection_maps(batch_id: str):
    cache_dir = A4 / 'map_cache' / batch_id
    meta_path = cache_dir / 'TASK26_A4_MAP_CACHE.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'{batch_id} Task26 map cache is not ready: {meta_path}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('status') != 'COMPLETE' or meta.get('batch_id') != batch_id:
        raise RuntimeError(f'{batch_id} map cache is not complete or mismatched')
    if int(meta.get('n_parameters', -1)) != N_TOTAL or int(meta.get('vector_bytes', -1)) != VECTOR_BYTES:
        raise RuntimeError(f'{batch_id} map cache dimension differs from frozen layout')
    maps = {}
    for direction in ('positive', 'negative'):
        maps[direction] = {}
        for name in ('Dg', 'du_precond_only', 'du_full_J', 'uA_finite', 'uB_finite'):
            path = cache_dir / f'{direction}_{name}.f32'
            if not path.is_file() or path.stat().st_size != VECTOR_BYTES:
                raise RuntimeError(f'invalid map cache vector: {path}')
            maps[direction][name] = np.memmap(path, dtype=np.float32, mode='r', shape=(N_TOTAL,))
        maps[direction]['euc_raw_scale'] = float(meta['map_scalars'][direction]['euc_raw_scale'])
        maps[direction]['euc_norm_scale'] = float(meta['map_scalars'][direction]['euc_norm_scale'])
    u0_path = cache_dir / 'u0_pred.f32'
    if not u0_path.is_file() or u0_path.stat().st_size != VECTOR_BYTES:
        raise RuntimeError(f'invalid shared u0 map: {u0_path}')
    maps['u0_pred'] = np.memmap(u0_path, dtype=np.float32, mode='r', shape=(N_TOTAL,))
    actual_path = T25 / 'updates' / batch_id / 'vectors' / f'{batch_id}-baseline01.rank0.update.f32'
    if not actual_path.is_file() or actual_path.stat().st_size != VECTOR_BYTES:
        raise FileNotFoundError(f'{batch_id} saved baseline01 update vector missing or wrong size: {actual_path}')
    maps['u0_actual'] = np.memmap(actual_path, dtype=np.float32, mode='r', shape=(N_TOTAL,))
    return maps, meta


def _project_gradient_cpu_reference(model, layout, maps, baseline_delta_nll, torch):
    from task25_batch_sensitivity_v1 import canonical_name
    params = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            key = canonical_name(name)
            if key in params:
                raise RuntimeError(f'duplicate canonical model parameter {key}')
            params[key] = param
    expected = {canonical_name(x['name']): x for x in layout}
    if params.keys() != expected.keys():
        raise RuntimeError('A4 gradient model parameter set differs from frozen vector layout')
    for key, item in expected.items():
        if list(params[key].shape) != item['shape']:
            raise RuntimeError(f'{key}: A4 gradient shape differs from frozen layout')

    sums = {}
    for name in ('a_pred_u0', 'a_actual_u0', 'gradient_norm_sq'):
        sums[name] = 0.0
    for d in ('positive', 'negative'):
        for name in ('Dg', 'du_precond_only', 'du_full_J', 'uA_finite', 'uB_finite'):
            sums[f'{d}_{name}'] = 0.0
        for name in ('diag_fullJ_actualU0', 'diag_fullJ_predU0', 'diag_finite'):
            sums[f'{d}_{name}'] = 0.0

    none_grad_params = 0
    offset = 0
    for item in layout:
        key = canonical_name(item['name'])
        param = params[key]
        n = int(item['numel'])
        grad = param.grad
        if grad is None:
            none_grad_params += 1
            gv = np.zeros(n, dtype=np.float32)
        else:
            gv = grad.detach().float().reshape(-1).cpu().numpy()
        if gv.size != n:
            raise RuntimeError(f'{key}: A4 gradient element count differs from frozen layout')
        for j in range(0, n, CHUNK):
            end = min(n, j + CHUNK)
            sl = slice(offset + j, offset + end)
            h = np.asarray(gv[j:end], dtype=np.float64)
            h2 = h * h
            u0p = np.asarray(maps['u0_pred'][sl], dtype=np.float64)
            u0a = np.asarray(maps['u0_actual'][sl], dtype=np.float64)
            sums['a_pred_u0'] += float(np.dot(h, u0p))
            sums['a_actual_u0'] += float(np.dot(h, u0a))
            sums['gradient_norm_sq'] += float(np.dot(h, h))
            for d in ('positive', 'negative'):
                mm = maps[d]
                dg = np.asarray(mm['Dg'][sl], dtype=np.float64)
                pre = np.asarray(mm['du_precond_only'][sl], dtype=np.float64)
                full = np.asarray(mm['du_full_J'][sl], dtype=np.float64)
                ua = np.asarray(mm['uA_finite'][sl], dtype=np.float64)
                ub = np.asarray(mm['uB_finite'][sl], dtype=np.float64)
                sums[f'{d}_Dg'] += float(np.dot(h, dg))
                sums[f'{d}_du_precond_only'] += float(np.dot(h, pre))
                sums[f'{d}_du_full_J'] += float(np.dot(h, full))
                sums[f'{d}_uA_finite'] += float(np.dot(h, ua))
                sums[f'{d}_uB_finite'] += float(np.dot(h, ub))
                sums[f'{d}_diag_fullJ_actualU0'] += float(np.dot(h2, u0a * full))
                sums[f'{d}_diag_fullJ_predU0'] += float(np.dot(h2, u0p * full))
                sums[f'{d}_diag_finite'] += 0.5 * float(np.dot(h2, ua * ua - ub * ub))
            offset += 0
        offset += n

    if offset != N_TOTAL:
        raise RuntimeError(f'A4 gradient projection consumed {offset} parameters, expected {N_TOTAL}')
    result = {'a_pred_u0': sums['a_pred_u0'], 'a_actual_u0_oracle': sums['a_actual_u0'],
              'gradient_norm': math.sqrt(max(sums['gradient_norm_sq'], 0.0)),
              'none_grad_parameter_count': none_grad_params}
    for d in ('positive', 'negative'):
        dd = sums[f'{d}_Dg']
        full = sums[f'{d}_du_full_J']
        ua = sums[f'{d}_uA_finite']
        ub = sums[f'{d}_uB_finite']
        raw = maps[d]['euc_raw_scale'] * dd
        norm = maps[d]['euc_norm_scale'] * dd
        finite = ua - ub
        a = sums['a_pred_u0']
        result[f'{d}_signed_euclidean_raw'] = raw
        result[f'{d}_signed_euclidean_norm_matched'] = norm
        result[f'{d}_signed_adamw_preconditioner'] = sums[f'{d}_du_precond_only']
        result[f'{d}_signed_adamw_full_jacobian'] = full
        result[f'{d}_finite_adamw'] = finite
        result[f'{d}_finite_A_projection'] = ua
        result[f'{d}_finite_B_projection'] = ub
        result[f'{d}_active_set_predcenter_fullJ'] = float(a > 0.0) * full
        bq = float(baseline_delta_nll)
        result[f'{d}_active_set_actualcenter_fullJ'] = float(bq > 0.0) * full
        result[f'{d}_finite_hinge_m3_predcenter'] = max(a + 0.5 * full, 0.0) - max(a - 0.5 * full, 0.0)
        result[f'{d}_finite_hinge_m4_predcenter'] = max(a + ua - a, 0.0) - max(a + ub - a, 0.0)
        result[f'{d}_finite_hinge_m3_actual_baseline_center'] = max(bq + 0.5 * full, 0.0) - max(bq - 0.5 * full, 0.0)
        result[f'{d}_finite_hinge_m4_actual_baseline_center'] = max(bq + ua - a, 0.0) - max(bq + ub - a, 0.0)
        result[f'{d}_finite_hinge_m3_actual_update_projection_center_DIAGNOSTIC'] = max(sums['a_actual_u0'] + 0.5 * full, 0.0) - max(sums['a_actual_u0'] - 0.5 * full, 0.0)
        result[f'{d}_finite_hinge_m4_actual_update_projection_center_DIAGNOSTIC'] = max(sums['a_actual_u0'] + ua - a, 0.0) - max(sums['a_actual_u0'] + ub - a, 0.0)
        result[f'{d}_empirical_diag_fullJ_actualU0_proxy'] = sums[f'{d}_diag_fullJ_actualU0']
        result[f'{d}_empirical_diag_fullJ_predU0_proxy'] = sums[f'{d}_diag_fullJ_predU0']
        result[f'{d}_empirical_diag_finite_proxy'] = sums[f'{d}_diag_finite']
        result[f'{d}_projected_full_second_moment_predU0'] = a * full
        result[f'{d}_projected_full_second_moment_actualU0'] = sums['a_actual_u0'] * full
        # Curvature values are explicitly empirical-gradient-moment proxies,
        # never labels for a Hessian or Fisher matrix.
        result[f'{d}_curvature_interpretation'] = 'empirical gradient second-moment proxy; not a Hessian or Fisher'
    return result


def load_clip_scales(batch_id):
    rows = read_csv(T26 / 'results' / f'TASK26_{batch_id}_OPTIMIZER_MAPPING_CHECK_EARLY.csv')
    output = {}
    for direction in ('positive', 'negative'):
        matches = [r for r in rows if r.get('batch_id') == batch_id and r.get('direction') == direction]
        if len(matches) != 1:
            raise RuntimeError(f'{batch_id}: expected one frozen clipping row for {direction}, got {len(matches)}')
        row = matches[0]
        output[direction] = (float(row['gradient_clip_scale_A']), float(row['gradient_clip_scale_B']))
    return output


def project_gradient(model, layout, maps, baseline_delta_nll, torch, batch_id, optimizer_state, clip_scales):
    from task26_r45_online_projection import project_gradient_online_cuda
    params = {name: param for name, param in model.named_parameters() if param.requires_grad}
    vector_dir = T25 / 'updates' / batch_id / 'vectors'
    cache_dir = A4 / 'map_cache' / batch_id
    common = {
        'euc_raw_scale': float(maps['positive']['euc_raw_scale']),
        'euc_norm_scale': float(maps['positive']['euc_norm_scale']),
        'baseline_delta_nll': float(baseline_delta_nll),
    }
    result, timings = project_gradient_online_cuda(
        params=params,
        layout=layout,
        baseline_gradient_path=vector_dir / f'{batch_id}-baseline01.rank0.grad.f32',
        dg_positive_path=cache_dir / 'positive_Dg.f32',
        dg_negative_path=cache_dir / 'negative_Dg.f32',
        actual_update_path=vector_dir / f'{batch_id}-baseline01.rank0.update.f32',
        optimizer_state=optimizer_state,
        optimizer_param_groups=optimizer_state['param_groups'],
        clip_scales=clip_scales,
        euc_scales=common,
        torch=torch,
        chunk_elements=500_000,
    )
    return result, timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(1, 9)])
    ap.add_argument('--state', required=True, choices=['theta0', 'theta1'])
    ap.add_argument('--task', default='all', choices=['all', 'math', 'mmlu'])
    ap.add_argument('--role', default='all', choices=['all', 'anchor', 'calibration'])
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    ap.add_argument('--question-ids', nargs='+', default=None,
                    help='explicit frozen A/C question IDs for a small resumable shard')
    ap.add_argument('--preflight-only', action='store_true', help='check physically separated A/C inputs without model/GPU/map loading')
    args = ap.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError('invalid shard index/count')
    print(json.dumps({'event': 'SOURCE_VERSION', 'version': SOURCE_VERSION,
                      'path': str(Path(__file__).resolve()),
                      'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                      'job_id': os.getenv('SLURM_JOB_ID'), 'batch_id': args.batch_id,
                      'state': args.state, 'task': args.task, 'role': args.role,
                      'shard': [args.shard_index, args.shard_count]}, ensure_ascii=False), flush=True)
    if not Path(TOKENIZER).is_dir() or not Path(STEP20).is_dir():
        raise FileNotFoundError('frozen Step20 or tokenizer directory missing')
    roles, token_by, labels, fixed, baseline_delta = load_frozen_ac_inputs(args.batch_id)
    questions = selected_questions(args.task, args.role, roles, token_by, fixed)
    if args.question_ids is not None:
        requested = list(args.question_ids)
        if len(set(requested)) != len(requested):
            raise ValueError('duplicate IDs in --question-ids')
        allowed_ids = {q['question_id'] for q in questions}
        unknown = set(requested) - allowed_ids
        if unknown:
            raise ValueError(f'--question-ids contains IDs outside the selected frozen A/C scope: {sorted(unknown)}')
        questions = [q for q in questions if q['question_id'] in set(requested)]
    questions = questions[args.shard_index::args.shard_count]
    if not questions:
        raise RuntimeError('requested A/C shard has no questions')
    if args.preflight_only:
        missing_base = [q['question_id'] for q in questions if q['question_id'] not in baseline_delta]
        if missing_base:
            raise RuntimeError(f'A/C baseline delta missing for {len(missing_base)} selected questions')
        print(json.dumps({'event': 'AC_INPUT_PREFLIGHT_COMPLETE', 'source_version': SOURCE_VERSION,
                          'batch_id': args.batch_id, 'task': args.task, 'role': args.role,
                          'shard_index': args.shard_index, 'shard_count': args.shard_count,
                          'questions': len(questions), 'mmlu_count': sum(q['task'] == 'mmlu' for q in questions),
                          'math_fixed_response_count': sum(q['task'] == 'math' for q in questions),
                          'roles_present': sorted({q['role'] for q in questions}),
                          'all_qids_in_anchor_calibration_files': True,
                          'evaluation_files_opened': [], 'checkpoint_or_cuda_loaded': False}), flush=True)
        return
    maps, cache_meta = load_projection_maps(args.batch_id)
    layout_path = T25 / 'updates' / args.batch_id / 'vectors' / f'{args.batch_id}-baseline01.rank0.layout.json'
    layout = canonical_layout(layout_path)
    if sum(int(x['numel']) for x in layout) != N_TOTAL:
        raise RuntimeError('Task25 layout parameter count does not match frozen Qwen3-4B layout')
    if args.state == 'theta0':
        checkpoint = STEP20
    else:
        result_path = T25 / 'updates' / args.batch_id / 'branches' / f'{args.batch_id}-baseline01' / 'branch_train_result.json'
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result.get('status') != 'BRANCH_UPDATE_COMPLETE' or int(result.get('global_step_after', -1)) != 21:
            raise RuntimeError(f'{args.batch_id} baseline01 Step21 checkpoint is not complete')
        checkpoint = Path(result['branch_checkpoint']).resolve()
        branch_root = (T25 / 'updates' / args.batch_id / 'branches').resolve()
        if branch_root not in checkpoint.parents:
            raise RuntimeError('baseline01 checkpoint escaped frozen branch directory')
    outdir = T26 / 'predictions' / 'a4_ac_gradient_projection' / args.batch_id / args.state
    outdir.mkdir(parents=True, exist_ok=True)
    if args.question_ids is not None:
        run_name = f'{args.task}_{args.role}_subset-{len(questions)}-{questions[0]["question_id"]}-{questions[-1]["question_id"]}'
    else:
        run_name = f'{args.task}_{args.role}_shard-{args.shard_index}-of-{args.shard_count}'
    done_path = outdir / f'{run_name}.manifest.json'
    expected_by_qid = {str(q['question_id']): q for q in questions}
    if len(expected_by_qid) != len(questions):
        raise RuntimeError('duplicate question_id in selected A/C shard')
    invalid_archive = outdir / 'invalid-row-archive'
    invalid_archive.mkdir(parents=True, exist_ok=True)
    # Salvage a complete row whose old Worker wrote it under another question's
    # path.  Preserve the mislabeled file and atomically place the row at its
    # canonical path so the continuation does not recompute valid work.
    for candidate in list(outdir.glob('*.json')):
        try:
            saved = json.loads(candidate.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError):
            continue
        qid = str(saved.get('question_id', ''))
        q = expected_by_qid.get(qid)
        if q is None:
            continue
        row_ok = (saved.get('status') == 'COMPLETE'
                  and saved.get('source_version') in COMPATIBLE_ROW_VERSIONS
                  and saved.get('batch_id') == args.batch_id
                  and saved.get('state') == args.state
                  and saved.get('task') == q['task']
                  and saved.get('role') == q['role'])
        target = outdir / f"{q['task']}__{q['question_id']}.json"
        if not row_ok or candidate == target:
            continue
        job_tag = os.getenv('SLURM_JOB_ID', 'manual')
        archive_path = invalid_archive / f'{candidate.name}.misrouted-job{job_tag}'
        if not archive_path.exists():
            archive_path.write_bytes(candidate.read_bytes())
        target_ok = False
        if target.is_file():
            try:
                old_target = json.loads(target.read_text(encoding='utf-8'))
                target_ok = (old_target.get('status') == 'COMPLETE'
                             and old_target.get('source_version') in COMPATIBLE_ROW_VERSIONS
                             and old_target.get('batch_id') == args.batch_id
                             and old_target.get('state') == args.state
                             and old_target.get('task') == q['task']
                             and old_target.get('question_id') == q['question_id']
                             and old_target.get('role') == q['role'])
            except (OSError, ValueError, TypeError):
                target_ok = False
        if not target_ok:
            write_json_atomic(target, saved)
        print(json.dumps({'event': 'SALVAGED_MISROUTED_QUESTION_ROW',
                          'question_id': qid, 'canonical_path': str(target),
                          'preserved_misrouted_path': str(archive_path)},
                         ensure_ascii=False), flush=True)
    if done_path.exists():
        old = json.loads(done_path.read_text(encoding='utf-8'))
        same_shard = (old.get('batch_id') == args.batch_id and old.get('state') == args.state
                      and old.get('task') == args.task and old.get('role') == args.role
                      and int(old.get('shard_index', -1)) == args.shard_index
                      and int(old.get('shard_count', -1)) == args.shard_count)
        if not same_shard:
            raise RuntimeError(f'existing conflicting shard manifest: {done_path}')
        if old.get('status') == 'COMPLETE' and old.get('source_version') in COMPATIBLE_ROW_VERSIONS:
            manifest_rows_complete = True
            for q in questions:
                check_path = outdir / f"{q['task']}__{q['question_id']}.json"
                try:
                    saved = json.loads(check_path.read_text(encoding='utf-8'))
                    row_ok = (saved.get('status') == 'COMPLETE'
                              and saved.get('source_version') in COMPATIBLE_ROW_VERSIONS
                              and saved.get('batch_id') == args.batch_id
                              and saved.get('state') == args.state
                              and saved.get('task') == q['task']
                              and saved.get('question_id') == q['question_id']
                              and saved.get('role') == q['role'])
                except (OSError, ValueError, TypeError):
                    row_ok = False
                if not row_ok:
                    manifest_rows_complete = False
                    break
            if manifest_rows_complete:
                print(json.dumps({'event': 'SHARD_ALREADY_COMPLETE', 'path': str(done_path),
                                  'question_rows_validated': len(questions)}), flush=True)
                return
        # A previous COMPLETE manifest is not sufficient if per-question files
        # are missing or mislabelled. Preserve it and recover from valid rows.
        invalid_archive = outdir / 'invalid-row-archive'
        invalid_archive.mkdir(parents=True, exist_ok=True)
        archive_path = invalid_archive / f'{done_path.name}.job{os.getenv("SLURM_JOB_ID", "manual")}'
        if not archive_path.exists():
            archive_path.write_bytes(done_path.read_bytes())
        print(json.dumps({'event': 'REPAIR_INCOMPLETE_SHARD_MANIFEST',
                          'path': str(done_path), 'preserved_copy': str(archive_path)},
                         ensure_ascii=False), flush=True)
    done = []
    for q in questions:
        rowpath = outdir / f"{q['task']}__{q['question_id']}.json"
        if rowpath.exists():
            try:
                old = json.loads(rowpath.read_text(encoding='utf-8'))
                row_ok = (old.get('status') == 'COMPLETE'
                          and old.get('source_version') in COMPATIBLE_ROW_VERSIONS
                          and old.get('batch_id') == args.batch_id
                          and old.get('state') == args.state
                          and old.get('task') == q['task']
                          and old.get('question_id') == q['question_id']
                          and old.get('role') == q['role'])
            except (OSError, ValueError, TypeError):
                row_ok = False
            if row_ok:
                done.append(q['question_id'])
            else:
                invalid_archive = outdir / 'invalid-row-archive'
                invalid_archive.mkdir(parents=True, exist_ok=True)
                archive_path = invalid_archive / f'{rowpath.name}.job{os.getenv("SLURM_JOB_ID", "manual")}'
                if not archive_path.exists():
                    archive_path.write_bytes(rowpath.read_bytes())
                print(json.dumps({'event': 'REPAIR_INVALID_QUESTION_ROW',
                                  'path': str(rowpath), 'preserved_copy': str(archive_path),
                                  'expected_question_id': q['question_id'],
                                  'expected_task': q['task']}, ensure_ascii=False), flush=True)
    todo = [q for q in questions if q['question_id'] not in set(done)]
    import torch
    from task19_fp32_eval import configure_fp32, load_model
    configure_fp32(torch)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('A4 gradient worker requires exactly one visible H100')
    device = torch.device('cuda:0')
    if not todo:
        write_json_atomic(done_path, {'status': 'COMPLETE', 'source_version': SOURCE_VERSION,
                                      'batch_id': args.batch_id, 'state': args.state,
                                      'task': args.task, 'role': args.role,
                                      'shard_index': args.shard_index, 'shard_count': args.shard_count,
                                          'questions': len(questions),
                                          'question_ids': [q['question_id'] for q in questions],
                                          'checkpoint': str(checkpoint),
                                      'map_cache': str(A4 / 'map_cache' / args.batch_id),
                                      'evaluation_inputs_opened': False})
        print(json.dumps({'event': 'SHARD_COMPLETE', 'questions': len(questions), 'already_complete': True}), flush=True)
        return
    optimizer_path = STEP20 / 'optimizer.bin'
    if not optimizer_path.is_file():
        raise FileNotFoundError(f'Step20 optimizer state missing: {optimizer_path}')
    optimizer_state = torch.load(optimizer_path, map_location='cpu', mmap=True, weights_only=False)
    clip_scales = load_clip_scales(args.batch_id)
    print(json.dumps({'event': 'MODEL_LOAD_START', 'checkpoint': str(checkpoint),
                      'device': torch.cuda.get_device_name(0), 'todo': len(todo),
                      'map_cache_status': cache_meta.get('status'),
                      'ac_inputs_opened': ['TASK26_A4_FROZEN_ITEMS_AC.jsonl',
                          'TASK26_A4_PROMPT_TOKENIZATION_AC.jsonl',
                          'TASK26_A4_SCORING_AC_LABELS.jsonl',
                          'baseline_step20/TASK26_A4_MATH_FIXED_PROBES.jsonl',
                          'results/TASK26_A4_AC_BASELINE_AND_PAIRS.csv'],
                      'evaluation_files_opened': []}, ensure_ascii=False), flush=True)
    t0 = time.perf_counter()
    model = load_model(checkpoint, torch, device)
    model.eval()
    from task25_batch_sensitivity_v1 import enable_layer_checkpointing
    ckpt_layers = enable_layer_checkpointing(model, torch)
    print(json.dumps({'event': 'MODEL_LOADED', 'checkpoint': str(checkpoint),
                      'activation_checkpoint_layers': ckpt_layers,
                      'peak_allocated_bytes': int(torch.cuda.max_memory_allocated())}, ensure_ascii=False), flush=True)
    for index, q in enumerate(todo, 1):
        qid = q['question_id']
        rowpath = outdir / f"{q['task']}__{q['question_id']}.json"
        if qid not in baseline_delta:
            raise RuntimeError(f'{args.batch_id}/{qid}: frozen baseline01 A/C delta unavailable')
        model.zero_grad(set_to_none=True)
        question_started = time.perf_counter()
        gradient_started = time.perf_counter()
        value, objective, aux = make_question_gradient(model, q, labels, torch)
        gradient_seconds = time.perf_counter() - gradient_started
        projection_started = time.perf_counter()
        proj, projection_timing = project_gradient(model, layout, maps, baseline_delta[qid], torch,
                                                   args.batch_id, optimizer_state, clip_scales)
        projection_seconds = time.perf_counter() - projection_started
        question_seconds = time.perf_counter() - question_started
        row = {'status': 'COMPLETE', 'source_version': SOURCE_VERSION,
               'batch_id': args.batch_id, 'state': args.state, 'task': q['task'],
               'question_id': qid, 'role': q['role'], 'checkpoint': str(checkpoint),
               'objective': objective, 'objective_value_at_checkpoint': value,
               'baseline01_delta_nll_A_C': float(baseline_delta[qid]),
               'predicted_baseline_center': float(proj['a_pred_u0']),
               'actual_baseline_update_projection_oracle': float(proj['a_actual_u0_oracle']),
               'gradient_norm': float(proj['gradient_norm']), **aux,
               'predictors': {k: v for k, v in proj.items() if k not in ('a_pred_u0', 'a_actual_u0_oracle', 'gradient_norm', 'none_grad_parameter_count')},
               'none_grad_parameter_count': int(proj['none_grad_parameter_count']),
               'maps_source': str(A4 / 'map_cache' / args.batch_id),
               'map_cache_version': cache_meta.get('source_version'),
               'actual_baseline_update_projection_is_oracle_not_predictor': True,
               'evaluation_labels_or_gradients_opened': False,
               'projection_backend': projection_timing['projection_backend'],
               'projection_timing': projection_timing,
               'gradient_seconds': gradient_seconds,
               'vector_projection_seconds': projection_timing['elapsed_seconds'],
               'question_compute_seconds': question_seconds,
               'elapsed_seconds_since_model_load': time.perf_counter() - t0}
        write_json_atomic(rowpath, row)
        done.append(qid)
        model.zero_grad(set_to_none=True)
        if index % 4 == 0 or index == len(todo):
            print(json.dumps({'event': 'QUESTION_PROJECTION_SAVED', 'batch_id': args.batch_id,
                              'state': args.state, 'task': q['task'], 'role': q['role'],
                              'done_this_shard': index, 'total_this_shard': len(todo),
                              'question_id': qid, 'elapsed_seconds': time.perf_counter()-t0,
                              'gradient_seconds': gradient_seconds,
                              'vector_projection_seconds': projection_timing['elapsed_seconds'],
                              'vector_read_seconds': projection_timing['vector_read_seconds'],
                              'gpu_event_seconds': projection_timing['gpu_event_seconds_including_h2d'],
                              'question_compute_seconds': question_seconds,
                              'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                              'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}), flush=True)
    write_json_atomic(done_path, {'status': 'COMPLETE', 'source_version': SOURCE_VERSION,
                                  'batch_id': args.batch_id, 'state': args.state,
                                  'task': args.task, 'role': args.role,
                                  'shard_index': args.shard_index, 'shard_count': args.shard_count,
                                  'questions': len(questions),
                                  'question_ids': [q['question_id'] for q in questions],
                                  'checkpoint': str(checkpoint),
                                  'map_cache': str(A4 / 'map_cache' / args.batch_id),
                                  'evaluation_inputs_opened': False,
                                  'completed_question_ids': done,
                                  'elapsed_seconds': time.perf_counter()-t0,
                                  'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                                  'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())})
    print(json.dumps({'event': 'SHARD_COMPLETE', 'batch_id': args.batch_id,
                      'state': args.state, 'task': args.task, 'role': args.role,
                      'questions': len(questions), 'elapsed_seconds': time.perf_counter()-t0,
                      'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
                      'peak_reserved_bytes': int(torch.cuda.max_memory_reserved())}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
