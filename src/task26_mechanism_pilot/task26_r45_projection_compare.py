"""One-question real-gradient CPU-reference vs fused-GPU projection check."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
import math

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import task26_a4_ac_gradient_projection_r43 as worker
from task26_r45_online_projection import project_gradient_online_cuda


def compare_numeric_results(reference, candidate, near_zero_abs=1e-12):
    keys = sorted(k for k, v in reference.items()
                  if isinstance(v, (int, float)) and isinstance(candidate.get(k), (int, float)))
    rows = []
    for key in keys:
        a, b = float(reference[key]), float(candidate[key])
        error = abs(a - b)
        near = abs(a) <= near_zero_abs and abs(b) <= near_zero_abs
        rows.append({'metric': key, 'reference': a, 'candidate': b,
                     'absolute_error': error,
                     'relative_error': error / max(abs(a), abs(b), near_zero_abs),
                     'near_zero_reference_and_candidate': near,
                     'sign_consistent': True if near else (a == 0.0 or b == 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b))})
    non_near = [r for r in rows if not r['near_zero_reference_and_candidate']]
    return {'compared_numeric_metrics': len(rows), 'near_zero_absolute_tolerance': near_zero_abs,
            'max_absolute_error': max((r['absolute_error'] for r in rows), default=0.0),
            'max_relative_error_non_near_zero': max((r['relative_error'] for r in non_near), default=0.0),
            'near_zero_metric_count': sum(r['near_zero_reference_and_candidate'] for r in rows),
            'near_zero_max_absolute_error': max((r['absolute_error'] for r in rows if r['near_zero_reference_and_candidate']), default=0.0),
            'sign_consistency_non_near_zero': (sum(r['sign_consistent'] for r in non_near) / len(non_near) if non_near else None),
            'per_metric': rows}


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getenv("SLURM_JOB_ID", os.getpid())}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(1, 9)])
    ap.add_argument('--question-id', required=True)
    ap.add_argument('--chunk-elements', type=int, default=500_000)
    args = ap.parse_args()
    print(json.dumps({'event': 'R45_COMPARE_BOOT', 'source': str(Path(__file__).resolve()),
                      'batch_id': args.batch_id, 'question_id': args.question_id,
                      'chunk_elements': args.chunk_elements,
                      'job_id': os.getenv('SLURM_JOB_ID')}, ensure_ascii=False), flush=True)

    from task19_fp32_eval import configure_fp32, load_model
    configure_fp32(torch)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS', '12')))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('projection comparison requires exactly one visible GPU')
    device = torch.device('cuda:0')
    roles, token_by, labels, fixed, baseline_delta = worker.load_frozen_ac_inputs(args.batch_id)
    questions = worker.selected_questions('all', 'all', roles, token_by, fixed)
    by_qid = {q['question_id']: q for q in questions}
    if args.question_id not in by_qid:
        raise RuntimeError('selected QID is outside the frozen A/C gradient set')
    if args.question_id not in baseline_delta:
        raise RuntimeError('selected A/C QID has no frozen baseline01 target')
    question = by_qid[args.question_id]

    t0 = time.perf_counter()
    maps, map_meta = worker.load_projection_maps(args.batch_id)
    layout_path = worker.T25 / 'updates' / args.batch_id / 'vectors' / f'{args.batch_id}-baseline01.rank0.layout.json'
    layout = worker.canonical_layout(layout_path)
    print(json.dumps({'event': 'MAPS_AND_LAYOUT_READY', 'seconds': time.perf_counter() - t0,
                      'map_cache_version': map_meta.get('source_version'),
                      'n_parameters': sum(int(x['numel']) for x in layout)}, ensure_ascii=False), flush=True)

    print(json.dumps({'event': 'MODEL_LOAD_START', 'checkpoint': str(worker.STEP20)}, ensure_ascii=False), flush=True)
    model = load_model(worker.STEP20, torch, device)
    from task25_batch_sensitivity_v1 import enable_layer_checkpointing, canonical_name
    ckpt_layers = enable_layer_checkpointing(model, torch)
    model.eval()
    print(json.dumps({'event': 'MODEL_LOADED', 'activation_checkpoint_layers': ckpt_layers,
                      'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device))}, ensure_ascii=False), flush=True)

    t0 = time.perf_counter()
    model.zero_grad(set_to_none=True)
    value, objective, aux = worker.make_question_gradient(model, question, labels, torch)
    torch.cuda.synchronize(device)
    grad_seconds = time.perf_counter() - t0
    print(json.dumps({'event': 'SAME_QUESTION_GRADIENT_READY', 'question_id': args.question_id,
                      'objective_value': value, 'objective': objective, 'aux': aux,
                      'gradient_seconds': grad_seconds}, ensure_ascii=False), flush=True)

    t0 = time.perf_counter()
    reference = worker.project_gradient(model, layout, maps, baseline_delta[args.question_id], torch)
    torch.cuda.synchronize(device)
    reference_seconds = time.perf_counter() - t0
    print(json.dumps({'event': 'CPU_REFERENCE_COMPLETE', 'seconds': reference_seconds}, ensure_ascii=False), flush=True)

    optimizer_path = worker.STEP20 / 'optimizer.bin'
    if not optimizer_path.is_file():
        raise FileNotFoundError(f'Step20 optimizer state missing: {optimizer_path}')
    t0 = time.perf_counter()
    optimizer_state = torch.load(optimizer_path, map_location='cpu', mmap=True, weights_only=False)
    optimizer_load_seconds = time.perf_counter() - t0
    map_check_path = worker.T26 / 'results' / f'TASK26_{args.batch_id}_OPTIMIZER_MAPPING_CHECK_EARLY.csv'
    with map_check_path.open('r', encoding='utf-8', newline='') as f:
        mapping_rows = list(csv.DictReader(f))
    clip_scales = {}
    for direction in ('positive', 'negative'):
        matches = [r for r in mapping_rows if r.get('batch_id') == args.batch_id and r.get('direction') == direction]
        if len(matches) != 1:
            raise RuntimeError(f'expected one frozen mapping scalar row for {direction}, got {len(matches)}')
        row = matches[0]
        clip_scales[direction] = (float(row['gradient_clip_scale_A']), float(row['gradient_clip_scale_B']))

    vector_dir = worker.T25 / 'updates' / args.batch_id / 'vectors'
    cache_dir = worker.A4 / 'map_cache' / args.batch_id
    params = {canonical_name(name): param for name, param in model.named_parameters() if param.requires_grad}
    euc_scales = {'euc_raw_scale': float(maps['positive']['euc_raw_scale']),
                  'euc_norm_scale': float(maps['positive']['euc_norm_scale']),
                  'baseline_delta_nll': float(baseline_delta[args.question_id])}
    online, online_timing = project_gradient_online_cuda(
        params=params,
        layout=layout,
        baseline_gradient_path=vector_dir / f'{args.batch_id}-baseline01.rank0.grad.f32',
        dg_positive_path=cache_dir / 'positive_Dg.f32',
        dg_negative_path=cache_dir / 'negative_Dg.f32',
        actual_update_path=vector_dir / f'{args.batch_id}-baseline01.rank0.update.f32',
        optimizer_state=optimizer_state,
        optimizer_param_groups=optimizer_state['param_groups'],
        clip_scales=clip_scales,
        euc_scales=euc_scales,
        torch=torch,
        chunk_elements=args.chunk_elements,
    )
    comparison = compare_numeric_results(reference, online, near_zero_abs=1e-12)
    result = {
        'status': 'COMPLETE',
        'source_version': 'task26-r4.5.1-online-five-base-vector-compare-v1',
        'started_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'job_id': os.getenv('SLURM_JOB_ID'),
        'batch_id': args.batch_id,
        'question_id': args.question_id,
        'task': question['task'],
        'role': question['role'],
        'objective': objective,
        'objective_value': value,
        'gradient_seconds': grad_seconds,
        'cpu_reference_seconds': reference_seconds,
        'optimizer_mmap_load_seconds': optimizer_load_seconds,
        'online_timing': online_timing,
        'cpu_reference': reference,
        'gpu_online': online,
        'numeric_comparison': comparison,
        'scope': 'frozen Anchor/Calibration inputs only; Evaluation files opened: none',
    }
    out = worker.T26 / 'results' / 'R4_5_ONLINE_PROJECTION_COMPARE' / args.batch_id / f'{args.question_id}.json'
    atomic_json(out, result)
    print(json.dumps({'event': 'NUMERIC_COMPARISON_SAVED', 'path': str(out),
                      'max_abs_error': comparison['max_absolute_error'],
                      'max_relative_error_non_near_zero': comparison['max_relative_error_non_near_zero'],
                      'sign_consistency_non_near_zero': comparison['sign_consistency_non_near_zero'],
                      'cpu_reference_seconds': reference_seconds,
                      'online_seconds': online_timing['elapsed_seconds'],
                      'peak_gpu_allocated_bytes': online_timing['peak_gpu_allocated_bytes']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
