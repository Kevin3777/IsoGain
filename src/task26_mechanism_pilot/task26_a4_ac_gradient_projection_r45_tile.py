#!/usr/bin/env python3
"""A/C-only theta0/theta1 gradient projection with shared online GPU tiles.

Each question keeps its own FP32 gradient buffer. A parameter chunk of the
frozen Step20 vectors is read once per tile and projected independently for
each question. No Evaluation file or label is opened.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task26_a4_ac_gradient_projection_r45 as worker
from task26_r45_online_projection import project_gradient_tile_online_cuda

SOURCE_VERSION = 'task26-r4.5.1-a4-online-tiled-v1'


def capture_gradient(model, layout):
    from task25_batch_sensitivity_v1 import canonical_name
    params = {canonical_name(n): p for n, p in model.named_parameters() if p.requires_grad}
    total = sum(int(x['numel']) for x in layout)
    out = np.empty(total, dtype=np.float32)
    off = none = 0
    for item in layout:
        name = canonical_name(item['name'])
        count = int(item['numel'])
        grad = params[name].grad
        if grad is None:
            out[off:off + count] = 0.0
            none += 1
        else:
            arr = grad.detach().float().reshape(-1).cpu().numpy()
            if arr.size != count:
                raise RuntimeError(f'{name}: captured gradient layout mismatch')
            out[off:off + count] = arr
        off += count
    if off != total:
        raise RuntimeError('captured gradient did not cover canonical layout')
    return out, none


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(1, 9)])
    ap.add_argument('--state', required=True, choices=['theta0', 'theta1'])
    ap.add_argument('--task', default='all', choices=['all', 'math', 'mmlu'])
    ap.add_argument('--role', default='all', choices=['all', 'anchor', 'calibration'])
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    ap.add_argument('--tile-size', type=int, default=2)
    ap.add_argument('--question-ids', nargs='+', default=None)
    ap.add_argument('--chunk-elements', type=int, default=500_000)
    args = ap.parse_args()
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError('invalid shard index/count')
    if args.tile_size not in (1, 2, 4):
        raise ValueError('tile size must be 1, 2, or 4')
    job_id = os.getenv('SLURM_JOB_ID', 'manual')
    print(json.dumps({'event': 'SOURCE_VERSION', 'source_version': SOURCE_VERSION,
                      'source_path': str(Path(__file__).resolve()), 'job_id': job_id,
                      'batch_id': args.batch_id, 'state': args.state,
                      'tile_size': args.tile_size}, ensure_ascii=False), flush=True)

    roles, token_by, labels, fixed, baseline_delta = worker.load_frozen_ac_inputs(args.batch_id)
    questions = worker.selected_questions(args.task, args.role, roles, token_by, fixed)
    if args.question_ids is not None:
        requested = list(args.question_ids)
        if len(requested) != len(set(requested)):
            raise RuntimeError('duplicate explicit question IDs')
        unknown = set(requested) - {q['question_id'] for q in questions}
        if unknown:
            raise RuntimeError(f'question IDs outside frozen A/C scope: {sorted(unknown)}')
        questions = [q for q in questions if q['question_id'] in set(requested)]
    questions = questions[args.shard_index::args.shard_count]
    if not questions:
        raise RuntimeError('empty frozen A/C shard')
    missing_baseline = [q['question_id'] for q in questions if q['question_id'] not in baseline_delta]
    if missing_baseline:
        raise RuntimeError(f'frozen baseline01 deltas missing for {len(missing_baseline)} questions')

    map_dir = worker.A4 / 'map_cache' / args.batch_id
    meta_path = map_dir / 'TASK26_A4_MAP_CACHE.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('status') != 'COMPLETE' or meta.get('batch_id') != args.batch_id:
        raise RuntimeError('frozen AdamW map metadata is missing or incomplete')
    n_total = worker.N_TOTAL
    vector_dir = worker.T25 / 'updates' / args.batch_id / 'vectors'
    paths = {
        'g0': vector_dir / f'{args.batch_id}-baseline01.rank0.grad.f32',
        'Dg_positive': map_dir / 'positive_Dg.f32',
        'Dg_negative': map_dir / 'negative_Dg.f32',
        'actual_update': vector_dir / f'{args.batch_id}-baseline01.rank0.update.f32',
    }
    for key, path in paths.items():
        if not path.is_file() or path.stat().st_size != 4 * n_total:
            raise FileNotFoundError(f'{key} vector is missing or has wrong size: {path}')
    layout_path = vector_dir / f'{args.batch_id}-baseline01.rank0.layout.json'
    layout = worker.canonical_layout(layout_path)
    if sum(int(x['numel']) for x in layout) != n_total:
        raise RuntimeError('canonical layout has wrong parameter count')

    if args.state == 'theta0':
        checkpoint = worker.STEP20
    else:
        branch_result_path = worker.T25 / 'updates' / args.batch_id / 'branches' / f'{args.batch_id}-baseline01' / 'branch_train_result.json'
        branch_result = json.loads(branch_result_path.read_text(encoding='utf-8'))
        if branch_result.get('status') != 'BRANCH_UPDATE_COMPLETE' or int(branch_result.get('global_step_after', -1)) != 21:
            raise RuntimeError('baseline01 Step21 checkpoint is not complete')
        checkpoint = Path(branch_result['branch_checkpoint']).resolve()
        branch_root = (worker.T25 / 'updates' / args.batch_id / 'branches').resolve()
        if branch_root not in checkpoint.parents or not checkpoint.is_dir():
            raise RuntimeError('theta1 checkpoint is missing or outside frozen branch directory')

    outdir = worker.T26 / 'predictions' / 'a4_ac_gradient_projection_r45_tile' / args.batch_id / args.state
    outdir.mkdir(parents=True, exist_ok=True)
    output_questions = []
    todo = []
    for q in questions:
        target = outdir / f"{q['task']}__{q['question_id']}.json"
        if target.is_file():
            try:
                old = json.loads(target.read_text(encoding='utf-8'))
                if (old.get('status') == 'COMPLETE' and old.get('source_version') == SOURCE_VERSION
                        and old.get('batch_id') == args.batch_id and old.get('state') == args.state
                        and old.get('question_id') == q['question_id'] and old.get('task') == q['task']
                        and old.get('role') == q['role']):
                    output_questions.append(q)
                    continue
            except (OSError, ValueError, TypeError):
                pass
            archive = outdir / 'invalid-row-archive'
            archive.mkdir(parents=True, exist_ok=True)
            archived = archive / f'{target.name}.job{job_id}'
            if not archived.exists():
                shutil.copy2(target, archived)
        output_questions.append(q)
        todo.append(q)

    if not todo:
        print(json.dumps({'event': 'SHARD_ALREADY_COMPLETE', 'questions': len(questions),
                          'outdir': str(outdir)}, ensure_ascii=False), flush=True)
        return

    import torch as _torch
    from task19_fp32_eval import configure_fp32, load_model
    configure_fp32(_torch)
    _torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    if not _torch.cuda.is_available() or _torch.cuda.device_count() != 1:
        raise RuntimeError('online A/C tile worker requires exactly one visible H100')
    device = _torch.device('cuda:0')
    optimizer_state = _torch.load(worker.STEP20 / 'optimizer.bin', map_location='cpu', mmap=True, weights_only=False)
    clip_scales = worker.load_clip_scales(args.batch_id)
    scales = meta['map_scalars']['positive']
    euc_scales = {'euc_raw_scale': float(scales['euc_raw_scale']),
                  'euc_norm_scale': float(scales['euc_norm_scale'])}
    model = load_model(checkpoint, _torch, device)
    model.eval()
    from task25_batch_sensitivity_v1 import enable_layer_checkpointing
    ckpt_layers = enable_layer_checkpointing(model, _torch)
    print(json.dumps({'event': 'MODEL_LOADED', 'checkpoint': str(checkpoint),
                      'activation_checkpoint_layers': ckpt_layers,
                      'todo_questions': len(todo), 'tile_size': args.tile_size,
                      'outputs': str(outdir)}, ensure_ascii=False), flush=True)

    started = time.perf_counter()
    for start in range(0, len(todo), args.tile_size):
        group = todo[start:start + args.tile_size]
        gradients, none_counts, metadata = [], [], []
        for q in group:
            model.zero_grad(set_to_none=True)
            qstart = time.perf_counter()
            value, objective, aux = worker.make_question_gradient(model, q, labels, _torch)
            _torch.cuda.synchronize(device)
            grad_seconds = time.perf_counter() - qstart
            grad, none = capture_gradient(model, layout)
            gradients.append(grad)
            none_counts.append(none)
            metadata.append({'question': q, 'objective_value': value,
                             'objective': objective, 'aux': aux,
                             'gradient_seconds': grad_seconds,
                             'none_grad_parameter_count': none})
            model.zero_grad(set_to_none=True)
            print(json.dumps({'event': 'QUESTION_GRADIENT_CAPTURED',
                              'question_id': q['question_id'], 'role': q['role'],
                              'gradient_seconds': grad_seconds,
                              'gradient_bytes': int(grad.nbytes)}, ensure_ascii=False), flush=True)

        qscales = dict(euc_scales)
        qscales['baseline_delta_nlls'] = [float(baseline_delta[q['question_id']]) for q in group]
        projection, timing = project_gradient_tile_online_cuda(
            gradient_vectors=gradients, layout=layout,
            baseline_gradient_path=paths['g0'], dg_positive_path=paths['Dg_positive'],
            dg_negative_path=paths['Dg_negative'], actual_update_path=paths['actual_update'],
            optimizer_state=optimizer_state, optimizer_param_groups=optimizer_state['param_groups'],
            clip_scales=clip_scales, euc_scales=qscales, torch=_torch,
            chunk_elements=args.chunk_elements,
            none_grad_parameter_counts=none_counts)

        for i, pred in enumerate(projection):
            q = group[i]
            info = metadata[i]
            qid = q['question_id']
            row = {'status': 'COMPLETE', 'source_version': SOURCE_VERSION,
                   'job_id': job_id, 'batch_id': args.batch_id, 'state': args.state,
                   'task': q['task'], 'question_id': qid, 'role': q['role'],
                   'checkpoint': str(checkpoint), 'objective': info['objective'],
                   'objective_value_at_checkpoint': info['objective_value'],
                   'baseline01_delta_nll_A_C': float(baseline_delta[qid]),
                   'predicted_baseline_center': float(pred['a_pred_u0']),
                   'actual_baseline_update_projection_oracle': float(pred['a_actual_u0_oracle']),
                   'gradient_norm': float(pred['gradient_norm']), **info['aux'],
                   'predictors': {k: v for k, v in pred.items() if k not in
                                  ('a_pred_u0', 'a_actual_u0_oracle', 'gradient_norm', 'none_grad_parameter_count')},
                   'none_grad_parameter_count': int(pred['none_grad_parameter_count']),
                   'maps_source': str(map_dir), 'map_cache_version': meta.get('source_version'),
                   'actual_baseline_update_projection_is_oracle_not_predictor': True,
                   'evaluation_labels_or_gradients_opened': False,
                   'projection_backend': timing['projection_backend'],
                   'projection_timing': timing, 'tile_group_question_ids': [x['question_id'] for x in group],
                   'gradient_seconds': info['gradient_seconds'],
                   'vector_projection_seconds': timing['elapsed_seconds'],
                   'question_compute_seconds': info['gradient_seconds'] + timing['elapsed_seconds'],
                   'elapsed_seconds_since_model_load': time.perf_counter() - started}
            worker.write_json_atomic(outdir / f"{q['task']}__{qid}.json", row)
        print(json.dumps({'event': 'TILE_GROUP_SAVED', 'batch_id': args.batch_id,
                          'state': args.state, 'question_ids': [q['question_id'] for q in group],
                          'tile_size': len(group), 'projection_seconds': timing['elapsed_seconds'],
                          'vector_read_seconds': timing['vector_read_seconds'],
                          'physical_read_bytes': timing['process_read_bytes_delta'],
                          'peak_gpu_allocated_bytes': timing['peak_gpu_allocated_bytes'],
                          'remaining_questions': max(0, len(todo) - start - len(group))},
                         ensure_ascii=False), flush=True)

    manifest_path = outdir / f'{args.task}_{args.role}_shard-{args.shard_index}-of-{args.shard_count}.manifest.json'
    worker.write_json_atomic(manifest_path, {
        'status': 'COMPLETE', 'source_version': SOURCE_VERSION,
        'batch_id': args.batch_id, 'state': args.state, 'task': args.task,
        'role': args.role, 'shard_index': args.shard_index, 'shard_count': args.shard_count,
        'question_ids': [q['question_id'] for q in questions],
        'completed_question_ids': [q['question_id'] for q in questions],
        'checkpoint': str(checkpoint), 'evaluation_inputs_opened': False,
        'tile_size': args.tile_size, 'elapsed_seconds': time.perf_counter() - started})
    print(json.dumps({'event': 'SHARD_COMPLETE', 'batch_id': args.batch_id,
                      'state': args.state, 'questions': len(questions),
                      'elapsed_seconds': time.perf_counter() - started,
                      'outdir': str(outdir)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
