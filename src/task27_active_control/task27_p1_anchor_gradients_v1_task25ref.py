#!/usr/bin/env python3
"""Task27 P1 S-only FP32 anchor gradients and provisional active-set mean.

This worker reads only the frozen Step0-correct S probe file. It computes the
Task26 temperature-0.6 token-mean NLL gradients at Step20 and projects each
gradient on the supplied baseline update. T rows, labels, or outcomes are
never opened. The update source is recorded; if it is the Task25 reference,
the active mask must be checked against the actual P1-A0 update before use.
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
STEP20 = ART / 'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
PROBES = ART / 'task27_active_control/phase0/P1/TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl'
T25_SCRIPTS = ART / 'task25_pilot1_20261208/scripts'
T19_SCRIPTS = ART / 'task19/pilot1_p0_20261205/scripts'
if str(T25_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(T25_SCRIPTS))
if str(T19_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(T19_SCRIPTS))


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json_atomic(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp-{os.getenv("SLURM_JOB_ID", os.getpid())}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_layout(path: Path):
    obj = json.loads(path.read_text(encoding='utf-8'))
    return obj['parameters'] if isinstance(obj, dict) else obj


def write_float32_atomic(path: Path, source: np.ndarray, chunk_elements: int = 2_000_000):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        for start in range(0, source.size, chunk_elements):
            source[start:start + chunk_elements].astype(np.float32).tofile(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def l2_norm64(source: np.ndarray, chunk_elements: int = 2_000_000):
    total = 0.0
    for start in range(0, source.size, chunk_elements):
        block = source[start:start + chunk_elements]
        total += float(np.dot(block, block))
    return float(np.sqrt(max(total, 0.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--update-vector', required=True)
    ap.add_argument('--layout', required=True)
    ap.add_argument('--update-source', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--chunk-elements', type=int, default=250_000)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--static-preflight', action='store_true')
    args = ap.parse_args()

    update_path = Path(args.update_vector)
    layout_path = Path(args.layout)
    layout = read_layout(layout_path)
    n_total = sum(int(x['numel']) for x in layout)
    if update_path.stat().st_size != n_total * 4:
        raise RuntimeError(f'baseline update size mismatch: {update_path.stat().st_size} != {n_total * 4}')
    probes = read_jsonl(PROBES)
    qids = [str(x['question_id']) for x in probes]
    if len(probes) != 19 or len(set(qids)) != 19:
        raise RuntimeError(f'expected 19 unique frozen S probes, got {len(probes)}')
    if any(x.get('source_checkpoint') != 'base' or not x.get('semantic_correct_at_base')
           or int(x.get('reward_at_base', 0)) != 1 for x in probes):
        raise RuntimeError('S probe source/correctness condition changed')
    if any(not x.get('prompt_token_ids') or not x.get('response_token_ids') for x in probes):
        raise RuntimeError('empty fixed S probe tokens')
    outdir = Path(args.output_dir)
    if outdir.resolve().is_relative_to((ART / 'task25_pilot1_20261208').resolve()):
        raise RuntimeError('Task27 output must not point into Task25')
    if args.static_preflight:
        print(json.dumps({'status': 'CPU_PREFLIGHT_PASS', 'probe_count': len(probes),
                          'question_ids': qids, 'target_rows_opened': 0,
                          'target_labels_read': False, 'layout_parameters': len(layout),
                          'vector_elements': n_total, 'update_source': args.update_source,
                          'update_vector_bytes': update_path.stat().st_size,
                          'output_dir': str(outdir), 'sealed_data_accessed': False},
                         ensure_ascii=False, indent=2), flush=True)
        return

    import torch
    from task19_fp32_eval import configure_fp32, load_model
    from task25_batch_sensitivity_v1 import canonical_name, enable_layer_checkpointing
    from task25_p1_sensitivity_v3 import logprobs, TEMP

    configure_fp32(torch)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Task27 S-gradient worker requires exactly one visible GPU')
    device = torch.device('cuda:0')

    update = np.memmap(update_path, dtype=np.float32, mode='r', shape=(n_total,))

    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f'output directory must be unique and empty: {outdir}')
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(json.dumps({'event': 'TASK27_S_GRADIENT_START', 'source_version': 'task27-r1.0-s-gradient-v1',
                      'python': sys.executable, 'job_id': os.getenv('SLURM_JOB_ID', 'manual'),
                      'source_path': str(Path(__file__).resolve()), 'step20': str(STEP20),
                      'probe_count': len(probes), 'update_source': args.update_source,
                      'update_vector': str(update_path), 'layout': str(layout_path),
                      'temperature': float(TEMP), 'autocast': False, 'n_total': n_total,
                      'target_labels_read': False, 'output_dir': str(outdir)}, ensure_ascii=False), flush=True)

    model = load_model(STEP20, torch, device)
    model.eval()
    checkpoint_layers = enable_layer_checkpointing(model, torch)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = canonical_name(name)
        if key in params:
            raise RuntimeError(f'duplicate canonical model parameter: {key}')
        params[key] = p
    expected = {canonical_name(x['name']): x for x in layout}
    if params.keys() != expected.keys():
        missing = sorted(expected.keys() - params.keys())[:8]
        extra = sorted(params.keys() - expected.keys())[:8]
        raise RuntimeError(f'model/layout names differ: missing={missing}, extra={extra}')
    for key, item in expected.items():
        if list(params[key].shape) != item['shape'] or params[key].numel() != int(item['numel']):
            raise RuntimeError(f'{key}: model/layout shape mismatch')
    print(json.dumps({'event': 'S_GRADIENT_MODEL_LOADED', 'parameter_count': len(params),
                      'activation_checkpoint_layers': checkpoint_layers,
                      'parameter_dtype': sorted({str(p.dtype) for p in params.values()}),
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated()}, ensure_ascii=False), flush=True)

    # FP64 accumulators retain the mean over the 19-question S set; only the
    # final frozen vectors are stored as FP32 to match canonical model vectors.
    hbar = np.zeros(n_total, dtype=np.float64)
    hbar_plus = np.zeros(n_total, dtype=np.float64)
    scalar_rows = []
    for qi, probe in enumerate(probes, 1):
        model.zero_grad(set_to_none=True)
        lp = logprobs(model, probe['prompt_token_ids'], probe['response_token_ids'], torch, bf16=False)
        loss = -lp.double().mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"{probe['question_id']}: nonfinite fixed-response NLL")
        loss.backward()

        # First pass calculates a_q = h_q^T u0 and ||h_q|| without moving the
        # full gradient to host. Chunked transfer keeps H100 memory bounded.
        a_q = 0.0
        norm2 = 0.0
        offset = 0
        for item in layout:
            key = canonical_name(item['name'])
            n = int(item['numel'])
            grad = params[key].grad
            if grad is not None:
                gv = grad.detach().reshape(-1)
                for start in range(0, n, args.chunk_elements):
                    end = min(n, start + args.chunk_elements)
                    u_cpu = np.array(update[offset + start:offset + end], dtype=np.float32, copy=True)
                    u_gpu = torch.from_numpy(u_cpu).to(device=device, non_blocking=False)
                    g_gpu = gv[start:end]
                    gd = g_gpu.double()
                    a_q += float(torch.sum(gd * u_gpu.double(), dtype=torch.float64).item())
                    norm2 += float(torch.sum(gd * gd, dtype=torch.float64).item())
                    del u_gpu, g_gpu, gd
            offset += n
        if offset != n_total:
            raise RuntimeError('projection parameter layout did not cover model')
        grad_norm = float(np.sqrt(max(norm2, 0.0)))
        active = a_q > 0.0

        # Second pass accumulates each question independently into the S mean.
        offset = 0
        for item in layout:
            key = canonical_name(item['name'])
            n = int(item['numel'])
            grad = params[key].grad
            if grad is not None:
                g_cpu = grad.detach().reshape(-1).to(device='cpu', dtype=torch.float32).numpy()
                hbar[offset:offset + n] += g_cpu.astype(np.float64, copy=False) / 19.0
                if active:
                    hbar_plus[offset:offset + n] += g_cpu.astype(np.float64, copy=False) / 19.0
            offset += n
        if offset != n_total:
            raise RuntimeError('anchor aggregation parameter layout mismatch')
        row = {'question_id': str(probe['question_id']), 'source_request_id': probe['source_request_id'],
               'response_tokens': int(probe['response_tokens']), 'nll': float(loss.detach().cpu()),
               'dot_h_u0': a_q, 'gradient_norm': grad_norm, 'active_a_q_gt_zero': bool(active),
               'update_source': args.update_source, 'denominator_for_hbar_plus': 19}
        scalar_rows.append(row)
        write_json_atomic(outdir / f"anchor_{probe['question_id']}.json", row)
        model.zero_grad(set_to_none=True)
        print(json.dumps({'event': 'S_QUESTION_COMPLETE', 'completed': qi, 'total': len(probes),
                          'question_id': row['question_id'], 'dot_h_u0': a_q,
                          'gradient_norm': grad_norm, 'active': active,
                          'elapsed_seconds': time.perf_counter() - started,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                          'peak_reserved_bytes': torch.cuda.max_memory_reserved()}, ensure_ascii=False), flush=True)

    write_float32_atomic(outdir / 'hbar_S.f32', hbar)
    write_float32_atomic(outdir / 'hbar_Splus_provisional.f32', hbar_plus)
    summary = {'status': 'COMPLETE_PROVISIONAL_ACTIVE_SET',
               'source_version': 'task27-r1.0-s-gradient-v1', 'checkpoint': str(STEP20),
               'probe_count': len(probes), 'temperature': float(TEMP), 'autocast': False,
               'nll_objective': 'Task26 FP32 fixed-correct-response mean-token NLL, log_softmax(logits/0.6)',
               'update_source': args.update_source,
               'active_set_is_provisional_until_A0_update_alignment': True,
               'active_anchor_count_provisional': sum(bool(x['active_a_q_gt_zero']) for x in scalar_rows),
               'active_anchor_fraction_provisional': sum(bool(x['active_a_q_gt_zero']) for x in scalar_rows) / 19.0,
               'hbar_denominator': 19, 'hbar_plus_denominator': 19,
               'hbar_l2': l2_norm64(hbar),
               'hbar_plus_l2_provisional': l2_norm64(hbar_plus),
               'hbar_path': str(outdir / 'hbar_S.f32'),
               'hbar_plus_path': str(outdir / 'hbar_Splus_provisional.f32'),
               'scalar_rows': scalar_rows, 'target_rows_opened': 0, 'target_labels_read': False,
               'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
               'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
               'elapsed_seconds': time.perf_counter() - started}
    write_json_atomic(outdir / 'TASK27_P1_S_GRADIENT_SUMMARY.json', summary)
    print(json.dumps({'event': 'S_GRADIENT_COMPLETE', 'status': summary['status'],
                      'active_anchor_count_provisional': summary['active_anchor_count_provisional'],
                      'elapsed_seconds': summary['elapsed_seconds'], 'outputs': str(outdir)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
