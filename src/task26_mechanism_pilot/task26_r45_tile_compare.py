"""Compare frozen CPU reference with tile-1/2/4 fused GPU projection."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task26_a4_ac_gradient_projection_r43 as worker
from task26_r45_online_projection import project_gradient_tile_online_cuda


def compare(reference, candidate, near_zero_abs=1e-12):
    rows = []
    for key, a0 in reference.items():
        b0 = candidate.get(key)
        if not isinstance(a0, (int, float)) or not isinstance(b0, (int, float)):
            continue
        a, b = float(a0), float(b0)
        err = abs(a - b)
        near = bool(abs(a) <= near_zero_abs and abs(b) <= near_zero_abs)
        sign_consistent = True if near else bool(a == 0 or b == 0 or np.signbit(a) == np.signbit(b))
        rows.append({'metric': key, 'reference': a, 'candidate': b,
                     'absolute_error': err,
                     'relative_error': err / max(abs(a), abs(b), near_zero_abs),
                     'near_zero': near,
                     'sign_consistent': sign_consistent})
    nonnear = [r for r in rows if not r['near_zero']]
    return {'metric_count': len(rows),
            'max_absolute_error': max((r['absolute_error'] for r in rows), default=0.0),
            'max_relative_error_non_near': max((r['relative_error'] for r in nonnear), default=0.0),
            'near_zero_count': sum(r['near_zero'] for r in rows),
            'near_zero_max_absolute_error': max((r['absolute_error'] for r in rows if r['near_zero']), default=0.0),
            'sign_consistency_non_near': (sum(r['sign_consistent'] for r in nonnear) / len(nonnear) if nonnear else None),
            'per_metric': rows}


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getenv("SLURM_JOB_ID", os.getpid())}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        def json_default(item):
            if isinstance(item, np.generic):
                return item.item()
            raise TypeError(f'unsupported JSON value: {type(item).__name__}')
        json.dump(value, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'), default=json_default)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def capture_gradient(model, layout):
    from task25_batch_sensitivity_v1 import canonical_name
    params = {canonical_name(n): p for n, p in model.named_parameters() if p.requires_grad}
    n_total = sum(int(x['numel']) for x in layout)
    out = np.empty(n_total, dtype=np.float32)
    off = none = 0
    for item in layout:
        name = canonical_name(item['name'])
        n = int(item['numel'])
        grad = params[name].grad
        if grad is None:
            out[off:off+n] = 0.0
            none += 1
        else:
            arr = grad.detach().float().reshape(-1).cpu().numpy()
            if arr.size != n:
                raise RuntimeError(f'{name}: captured gradient shape differs from layout')
            out[off:off+n] = arr
        off += n
    if off != n_total:
        raise RuntimeError('captured gradient did not cover the frozen parameter layout')
    return out, none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(1, 9)])
    ap.add_argument('--question-ids', nargs='+', required=True)
    ap.add_argument('--tile-sizes', nargs='+', type=int, default=[1, 2, 4])
    ap.add_argument('--chunk-elements', type=int, default=500_000)
    args = ap.parse_args()
    if len(set(args.question_ids)) != len(args.question_ids):
        raise RuntimeError('duplicate question IDs')
    if any(x not in (1, 2, 4) for x in args.tile_sizes):
        raise RuntimeError('supported tile sizes are 1, 2, and 4')
    print(json.dumps({'event': 'R45_TILE_BOOT', 'job_id': os.getenv('SLURM_JOB_ID'),
                      'batch_id': args.batch_id, 'question_ids': args.question_ids,
                      'tile_sizes': args.tile_sizes, 'chunk_elements': args.chunk_elements}, ensure_ascii=False), flush=True)

    from task19_fp32_eval import configure_fp32, load_model
    configure_fp32(torch)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('tile comparison requires one visible GPU')
    device = torch.device('cuda:0')
    roles, token_by, labels, fixed, baseline_delta = worker.load_frozen_ac_inputs(args.batch_id)
    all_questions = worker.selected_questions('all', 'all', roles, token_by, fixed)
    questions = {q['question_id']: q for q in all_questions}
    if set(args.question_ids) - set(questions) or set(args.question_ids) - set(baseline_delta):
        raise RuntimeError('question list includes IDs outside the frozen A/C math fixed-probe set')
    selected = [questions[qid] for qid in args.question_ids]
    if any(q['task'] != 'math' for q in selected):
        raise RuntimeError('tile gradient capture requires frozen fixed-response math questions')
    maps, map_meta = worker.load_projection_maps(args.batch_id)
    layout_path = worker.T25 / 'updates' / args.batch_id / 'vectors' / f'{args.batch_id}-baseline01.rank0.layout.json'
    layout = worker.canonical_layout(layout_path)
    optimizer_path = worker.STEP20 / 'optimizer.bin'
    optimizer_state = torch.load(optimizer_path, map_location='cpu', mmap=True, weights_only=False)
    mapping_path = worker.T26 / 'results' / f'TASK26_{args.batch_id}_OPTIMIZER_MAPPING_CHECK_EARLY.csv'
    with mapping_path.open('r', encoding='utf-8', newline='') as f:
        mapping_rows = list(csv.DictReader(f))
    clip_scales = {}
    for direction in ('positive', 'negative'):
        rows = [r for r in mapping_rows if r.get('batch_id') == args.batch_id and r.get('direction') == direction]
        if len(rows) != 1:
            raise RuntimeError(f'expected one frozen clip row for {direction}, found {len(rows)}')
        clip_scales[direction] = (float(rows[0]['gradient_clip_scale_A']), float(rows[0]['gradient_clip_scale_B']))
    vector_dir = worker.T25 / 'updates' / args.batch_id / 'vectors'
    cache_dir = worker.A4 / 'map_cache' / args.batch_id
    euc_scales = {'euc_raw_scale': float(maps['positive']['euc_raw_scale']),
                  'euc_norm_scale': float(maps['positive']['euc_norm_scale']),
                  'baseline_delta_nlls': [float(baseline_delta[q['question_id']]) for q in selected]}

    model = load_model(worker.STEP20, torch, device)
    from task25_batch_sensitivity_v1 import enable_layer_checkpointing
    ckpt = enable_layer_checkpointing(model, torch)
    model.eval()
    n_total = sum(int(x['numel']) for x in layout)
    output_root = worker.T26 / 'results' / 'R4_5_TILE_COMPARE_REUSE' / args.batch_id
    gradients, none_counts, cpu_reference = [], [], []
    for q in selected:
        model.zero_grad(set_to_none=True)
        q0 = time.perf_counter()
        value, objective, aux = worker.make_question_gradient(model, q, labels, torch)
        torch.cuda.synchronize(device)
        grad_seconds = time.perf_counter() - q0
        # Reuse the already-computed P1/theta0 CPU reference row. Re-running
        # the old per-question memmap projection scans many full 4B vectors
        # and is unnecessary for a backend comparison.
        reference_path = worker.T26 / 'predictions' / 'a4_ac_gradient_projection' / args.batch_id / 'theta0' / f"{q['task']}__{q['question_id']}.json"
        if not reference_path.is_file():
            raise FileNotFoundError(f'no persisted reference projection for {q["question_id"]}: {reference_path}')
        old_row = json.loads(reference_path.read_text(encoding='utf-8'))
        if (old_row.get('status') != 'COMPLETE'
                or old_row.get('batch_id') != args.batch_id
                or old_row.get('state') != 'theta0'
                or old_row.get('task') != q['task']
                or old_row.get('question_id') != q['question_id']
                or old_row.get('role') != q['role']
                or old_row.get('source_version') not in worker.COMPATIBLE_ROW_VERSIONS
                or not isinstance(old_row.get('predictors'), dict)):
            raise RuntimeError(f'persisted reference row is incompatible for {q["question_id"]}')
        if old_row.get('objective') != objective:
            raise RuntimeError(f'objective changed for persisted-reference comparison: {q["question_id"]}')
        if q['task'] == 'math' and old_row.get('source_request_id') != aux.get('source_request_id'):
            raise RuntimeError(f'fixed probe changed for persisted-reference comparison: {q["question_id"]}')
        objective_delta = abs(float(old_row['objective_value_at_checkpoint']) - float(value))
        if objective_delta > 1e-10 * max(1.0, abs(float(value))):
            raise RuntimeError(f'objective differs from frozen persisted reference for {q["question_id"]}: {objective_delta}')
        reference_seconds = 0.0
        gradient, none_count = capture_gradient(model, layout)
        gradients.append(gradient); none_counts.append(none_count)
        cpu_reference.append({'question_id': q['question_id'], 'objective_value': value,
                              'objective': objective, 'aux': aux,
                              'reference': old_row['predictors'],
                              'reference_source_file': str(reference_path),
                              'reference_source_version': old_row.get('source_version'),
                              'reference_reused_existing': True,
                              'gradient_seconds': grad_seconds,
                              'cpu_reference_seconds': reference_seconds,
                              'none_grad_parameter_count': none_count})
        print(json.dumps({'event': 'CPU_REFERENCE_AND_GRADIENT_SAVED', 'question_id': q['question_id'],
                          'gradient_seconds': grad_seconds, 'cpu_reference_seconds': reference_seconds,
                          'reference_reused_existing': True,
                          'gradient_bytes': int(gradient.nbytes)}, ensure_ascii=False), flush=True)
        model.zero_grad(set_to_none=True)

    tile_results = {q['question_id']: {} for q in selected}
    tile_timings = {}
    output_root.mkdir(parents=True, exist_ok=True)
    for tile_size in args.tile_sizes:
        wall0 = time.perf_counter()
        collected = []
        groups = [list(range(i, min(len(selected), i + tile_size)))
                  for i in range(0, len(selected), tile_size)]
        for inds in groups:
            group_qids = [selected[i]['question_id'] for i in inds]
            if all((output_root / f'{qid}.json').is_file() and
                   str(tile_size) in json.loads((output_root / f'{qid}.json').read_text(encoding='utf-8')).get('tile_predictions', {})
                   for qid in group_qids):
                for qid in group_qids:
                    previous = json.loads((output_root / f'{qid}.json').read_text(encoding='utf-8'))
                    tile_results[qid].update(previous.get('tile_predictions', {}))
                print(json.dumps({'event': 'TILE_GROUP_REUSED', 'tile_size': tile_size,
                                  'question_ids': group_qids}, ensure_ascii=False), flush=True)
                continue
            sub = [gradients[i] for i in inds]
            sub_euc = dict(euc_scales)
            sub_euc['baseline_delta_nlls'] = [euc_scales['baseline_delta_nlls'][i] for i in inds]
            preds, timing = project_gradient_tile_online_cuda(
                gradient_vectors=sub,
                layout=layout,
                baseline_gradient_path=vector_dir / f'{args.batch_id}-baseline01.rank0.grad.f32',
                dg_positive_path=cache_dir / 'positive_Dg.f32',
                dg_negative_path=cache_dir / 'negative_Dg.f32',
                actual_update_path=vector_dir / f'{args.batch_id}-baseline01.rank0.update.f32',
                optimizer_state=optimizer_state,
                optimizer_param_groups=optimizer_state['param_groups'],
                clip_scales=clip_scales,
                euc_scales=sub_euc,
                torch=torch,
                chunk_elements=args.chunk_elements,
                none_grad_parameter_counts=[none_counts[i] for i in inds],
            )
            for local, qi in enumerate(inds):
                qid = selected[qi]['question_id']
                collected.append(timing)
                tile_results[qid][str(tile_size)] = preds[local]
                reference = cpu_reference[qi]['reference']
                prior_path = output_root / f'{qid}.json'
                if prior_path.is_file():
                    prior = json.loads(prior_path.read_text(encoding='utf-8'))
                    if prior.get('question_id') != qid or prior.get('batch_id') != args.batch_id:
                        raise RuntimeError(f'partial tile output identity mismatch: {prior_path}')
                    persisted_preds = dict(prior.get('tile_predictions', {}))
                    persisted_preds.update(tile_results[qid])
                    persisted_timings = dict(prior.get('tile_timings_by_size', {}))
                else:
                    persisted_preds = dict(tile_results[qid])
                    persisted_timings = {}
                persisted_timings[str(tile_size)] = timing
                atomic_json(prior_path, {
                    'status': 'PARTIAL', 'source_version': 'task26-r4.5.1-tile-projection-compare-reuse-v2',
                    'job_id': os.getenv('SLURM_JOB_ID'), 'batch_id': args.batch_id,
                    'question_id': qid, 'role': selected[qi]['role'], 'task': selected[qi]['task'],
                    'objective': cpu_reference[qi]['objective'],
                    'objective_value': cpu_reference[qi]['objective_value'],
                    'aux': cpu_reference[qi]['aux'],
                    'gradient_seconds': cpu_reference[qi]['gradient_seconds'],
                    'reference_source_file': cpu_reference[qi]['reference_source_file'],
                    'reference_source_version': cpu_reference[qi]['reference_source_version'],
                    'reference_reused_existing': True,
                    'cpu_reference': reference, 'tile_predictions': persisted_preds,
                    'comparisons': {k: compare(reference, v) for k, v in persisted_preds.items()},
                    'tile_timings_by_size': persisted_timings,
                    'evaluation_files_opened': [],
                    'gradient_buffers': 'in-memory FP32; each question kept separate'})
                print(json.dumps({'event': 'TILE_QUESTION_PROJECTED', 'tile_size': tile_size,
                                  'question_id': qid, 'group_size': len(inds),
                                  'elapsed_seconds': timing['elapsed_seconds'],
                                  'vector_read_seconds': timing['vector_read_seconds'],
                                  'process_read_bytes_delta': timing['process_read_bytes_delta']}, ensure_ascii=False), flush=True)
        tile_timings[str(tile_size)] = {'groups': collected, 'wall_seconds': time.perf_counter() - wall0}

    for i, q in enumerate(selected):
        qid = q['question_id']
        prior_path = output_root / f'{qid}.json'
        prior = json.loads(prior_path.read_text(encoding='utf-8')) if prior_path.is_file() else {}
        merged_predictions = dict(prior.get('tile_predictions', {}))
        merged_predictions.update(tile_results[qid])
        comparisons = {key: compare(cpu_reference[i]['reference'], value)
                       for key, value in merged_predictions.items()}
        complete = all(str(size) in merged_predictions for size in args.tile_sizes)
        row = {'status': 'COMPLETE' if complete else 'PARTIAL', 'source_version': 'task26-r4.5.1-tile-projection-compare-reuse-v2',
               'job_id': os.getenv('SLURM_JOB_ID'), 'batch_id': args.batch_id,
               'question_id': qid, 'role': q['role'], 'task': q['task'],
               'activation_checkpoint_layers': ckpt,
               'objective': cpu_reference[i]['objective'],
               'objective_value': cpu_reference[i]['objective_value'],
               'aux': cpu_reference[i]['aux'],
               'gradient_seconds': cpu_reference[i]['gradient_seconds'],
               'cpu_reference_seconds': cpu_reference[i]['cpu_reference_seconds'],
               'reference_source_file': cpu_reference[i]['reference_source_file'],
               'reference_source_version': cpu_reference[i]['reference_source_version'],
               'reference_reused_existing': True,
               'cpu_reference': cpu_reference[i]['reference'],
               'tile_predictions': merged_predictions, 'comparisons': comparisons,
               'tile_timings_by_size': {**prior.get('tile_timings_by_size', {}),
                                         **{k: v for k, v in tile_timings.items()}},
               'map_cache_version': map_meta.get('source_version'),
               'evaluation_files_opened': [],
               'gradient_buffers': 'in-memory FP32 buffers; each question kept separate'}
        atomic_json(prior_path, row)
    print(json.dumps({'event': 'TILE_COMPARE_COMPLETE', 'questions': len(selected),
                      'tile_sizes': args.tile_sizes, 'output_root': str(output_root),
                      'tile_wall_seconds': {k: v['wall_seconds'] for k, v in tile_timings.items()}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
