#!/usr/bin/env python3
"""Task27 P1 S-only FP32 anchor gradients and predicted-active-set mean.

This worker reads only the frozen Step0-correct S probe file. It computes the
Task26 temperature-0.6 token-mean NLL gradients at Step20 and projects each
gradient on both the Task25 reference update and the actual Task27 P1-A0
update. The formal predicted active mask is 1[h_q^T u_A0 > 0]. The measured
Step20-to-Step21 S NLL mask is diagnostic only. T rows, labels, or outcomes
are never opened.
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
ACTUAL_A0_UPDATE = ART / 'task27_active_control/updates/P1_debug_a0/vectors/P1-A0.rank0.update.f32'
ACTUAL_S_MASK = ART / 'task27_active_control/phase0/P1/anchor_gradients/actual_a0_active_mask/TASK27_P1_S_A0_ACTUAL_ACTIVE_SET.jsonl'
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
    ap.add_argument('--question-ids-file', default=None,
                    help='Optional newline-separated subset of frozen S question IDs for a partial shard.')
    ap.add_argument('--global-anchor-count', type=int, default=19,
                    help='Frozen global S denominator; remains 19 for every shard.')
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
    all_probes = read_jsonl(PROBES)
    all_qids = [str(x['question_id']) for x in all_probes]
    if args.global_anchor_count != 19 or len(all_probes) != 19 or len(set(all_qids)) != 19:
        raise RuntimeError(f'expected exactly 19 unique frozen S probes and global denominator 19, got {len(all_probes)}')
    if args.question_ids_file:
        requested_qids = [x.strip() for x in Path(args.question_ids_file).read_text(encoding='utf-8').splitlines() if x.strip()]
        if not requested_qids or len(requested_qids) != len(set(requested_qids)):
            raise RuntimeError('shard question ID list must be nonempty and unique')
        if not set(requested_qids).issubset(set(all_qids)):
            raise RuntimeError('shard question IDs are not a subset of the frozen S probes')
        requested = set(requested_qids)
        probes = [x for x in all_probes if str(x['question_id']) in requested]
        if {str(x['question_id']) for x in probes} != requested:
            raise RuntimeError('shard question IDs failed exact manifest matching')
    else:
        probes = all_probes
    qids = [str(x['question_id']) for x in probes]
    if any(x.get('source_checkpoint') != 'base' or not x.get('semantic_correct_at_base')
           or int(x.get('reward_at_base', 0)) != 1 for x in probes):
        raise RuntimeError('S probe source/correctness condition changed')
    if any(not x.get('prompt_token_ids') or not x.get('response_token_ids') for x in probes):
        raise RuntimeError('empty fixed S probe tokens')
    n_total = sum(int(x['numel']) for x in layout)
    if not ACTUAL_A0_UPDATE.is_file() or ACTUAL_A0_UPDATE.stat().st_size != n_total * 4:
        raise RuntimeError(f'actual Task27 P1-A0 update missing or wrong size: {ACTUAL_A0_UPDATE}')
    actual_mask_rows = read_jsonl(ACTUAL_S_MASK)
    actual_mask = {str(x['question_id']): x for x in actual_mask_rows}
    if len(actual_mask) != len(actual_mask_rows) or set(actual_mask) != set(all_qids):
        raise RuntimeError('actual Step20-to-A0 S active-mask IDs do not match all frozen S probes')
    if any(x.get('role') != 'S' for x in actual_mask_rows):
        raise RuntimeError('actual active-mask input contains a non-S role')
    outdir = Path(args.output_dir)
    if outdir.resolve().is_relative_to((ART / 'task25_pilot1_20261208').resolve()):
        raise RuntimeError('Task27 output must not point into Task25')
    if args.static_preflight:
        print(json.dumps({'status': 'CPU_PREFLIGHT_PASS', 'probe_count': len(probes),
                          'global_anchor_count': args.global_anchor_count,
                          'aggregate_scope': 'partial_sum_divided_by_global_19' if len(probes) < 19 else 'full_global_mean',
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
    actual_a0_update = np.memmap(ACTUAL_A0_UPDATE, dtype=np.float32, mode='r', shape=(n_total,))

    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f'output directory must be unique and empty: {outdir}')
    outdir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print(json.dumps({'event': 'TASK27_S_GRADIENT_START', 'source_version': 'task27-r1.0-s-gradient-v4-sharded',
                      'python': sys.executable, 'job_id': os.getenv('SLURM_JOB_ID', 'manual'),
                      'source_path': str(Path(__file__).resolve()), 'step20': str(STEP20),
                      'probe_count': len(probes), 'reference_update_source': args.update_source,
                      'reference_update_vector': str(update_path),
                      'actual_p1_a0_update_vector': str(ACTUAL_A0_UPDATE),
                      'actual_s_mask_source': str(ACTUAL_S_MASK), 'layout': str(layout_path),
                      'temperature': float(TEMP), 'autocast': False, 'n_total': n_total,
                      'target_labels_read': False, 'output_dir': str(outdir)}, ensure_ascii=False), flush=True)

    model = load_model(STEP20, torch, device)
    model.eval()
    checkpoint_layers = enable_layer_checkpointing(model, torch)
    params = {}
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

    # Each shard contributes grad/19 to FP64 accumulators. Shard vector files are
    # partial contributions; the final merge sums them and never averages shard means.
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
        a_q_reference = 0.0
        a_q_actual = 0.0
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
                    u_actual_cpu = np.array(actual_a0_update[offset + start:offset + end], dtype=np.float32, copy=True)
                    u_gpu = torch.from_numpy(u_cpu).to(device=device, non_blocking=False)
                    u_actual_gpu = torch.from_numpy(u_actual_cpu).to(device=device, non_blocking=False)
                    g_gpu = gv[start:end]
                    gd = g_gpu.double()
                    a_q_reference += float(torch.sum(gd * u_gpu.double(), dtype=torch.float64).item())
                    a_q_actual += float(torch.sum(gd * u_actual_gpu.double(), dtype=torch.float64).item())
                    norm2 += float(torch.sum(gd * gd, dtype=torch.float64).item())
                    del u_gpu, u_actual_gpu, g_gpu, gd
            offset += n
        if offset != n_total:
            raise RuntimeError('projection parameter layout did not cover model')
        grad_norm = float(np.sqrt(max(norm2, 0.0)))
        active_reference = a_q_reference > 0.0
        active_predicted = a_q_actual > 0.0
        measured_row = actual_mask[str(probe['question_id'])]
        measured_signed_change = float(measured_row['actual_delta_nll'])
        active_measured = bool(measured_row['active_actual_baseline_damage'])

        # Second pass accumulates each question independently into the S mean.
        offset = 0
        for item in layout:
            key = canonical_name(item['name'])
            n = int(item['numel'])
            grad = params[key].grad
            if grad is not None:
                g_cpu = grad.detach().reshape(-1).to(device='cpu', dtype=torch.float32).numpy()
                hbar[offset:offset + n] += g_cpu.astype(np.float64, copy=False) / float(args.global_anchor_count)
                if active_predicted:
                    hbar_plus[offset:offset + n] += g_cpu.astype(np.float64, copy=False) / float(args.global_anchor_count)
            offset += n
        if offset != n_total:
            raise RuntimeError('anchor aggregation parameter layout mismatch')
        row = {'question_id': str(probe['question_id']), 'question_role': 'S',
               'source_request_id': probe['source_request_id'],
               'response_tokens': int(probe['response_tokens']), 'nll': float(loss.detach().cpu()),
               'dot_h_u0': a_q_actual, 'predicted_signed_change': a_q_actual,
               'predicted_active': bool(active_predicted),
               'dot_h_u0_task25_reference': a_q_reference,
               'active_task25_reference_projection': bool(active_reference),
               'actual_signed_change': measured_signed_change,
               'measured_active': active_measured,
               'gradient_norm': grad_norm,
               'active_a_q_gt_zero': bool(active_predicted),
               'reference_update_source': args.update_source,
               'prediction_update_source': 'Task27 P1-A0 actual parameter update, Step20 to Step21',
               'measured_active_source': str(ACTUAL_S_MASK),
               'denominator_for_hbar_plus': args.global_anchor_count,
               'global_anchor_count': args.global_anchor_count}
        scalar_rows.append(row)
        write_json_atomic(outdir / f"anchor_{probe['question_id']}.json", row)
        model.zero_grad(set_to_none=True)
        print(json.dumps({'event': 'S_QUESTION_COMPLETE', 'completed': qi, 'total': len(probes),
                          'question_id': row['question_id'], 'predicted_signed_change': a_q_actual,
                          'actual_signed_change': measured_signed_change,
                          'predicted_active': active_predicted, 'measured_active': active_measured,
                          'gradient_norm': grad_norm,
                          'elapsed_seconds': time.perf_counter() - started,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                          'peak_reserved_bytes': torch.cuda.max_memory_reserved()}, ensure_ascii=False), flush=True)

    partial = len(probes) < args.global_anchor_count
    hbar_name = 'hbar_S_partial.f32' if partial else 'hbar_S.f32'
    hbarplus_name = 'hbar_Splus_partial.f32' if partial else 'hbar_Splus_provisional.f32'
    write_float32_atomic(outdir / hbar_name, hbar)
    write_float32_atomic(outdir / hbarplus_name, hbar_plus)
    summary = {'status': 'PARTIAL_SHARD_OVER_GLOBAL_DENOMINATOR' if partial else 'COMPLETE_PREDICTED_ACTIVE_SET_A0',
               'source_version': 'task27-r1.0-s-gradient-v4-sharded', 'checkpoint': str(STEP20),
               'probe_count': len(probes), 'temperature': float(TEMP), 'autocast': False,
               'global_anchor_count': args.global_anchor_count, 'question_ids': qids,
               'aggregate_scope': 'partial_sum_divided_by_global_19' if partial else 'full_global_mean',
               'nll_objective': 'Task26 FP32 fixed-correct-response mean-token NLL, log_softmax(logits/0.6)',
               'reference_update_source': args.update_source,
               'prediction_update_source': str(ACTUAL_A0_UPDATE),
               'active_set_definition': 'predicted_signed_change = h_q^T u0; predicted_active = 1[predicted_signed_change > 0], using actual Task27 P1-A0 Step20-to-Step21 update',
               'measured_active_set_source': str(ACTUAL_S_MASK),
               'active_set_is_provisional_until_A0_update_alignment': False,
               'active_anchor_count_predicted': sum(bool(x['predicted_active']) for x in scalar_rows),
               'active_anchor_fraction_predicted': sum(bool(x['predicted_active']) for x in scalar_rows) / 19.0,
               'active_anchor_count_measured': sum(bool(x['measured_active']) for x in scalar_rows),
               'predicted_measured_active_agreement': sum(bool(x['predicted_active']) == bool(x['measured_active']) for x in scalar_rows),
               'hbar_denominator': args.global_anchor_count, 'hbar_plus_denominator': args.global_anchor_count,
               'active_anchor_count_predicted_shard': sum(bool(x['predicted_active']) for x in scalar_rows),
               'active_anchor_count_measured_shard': sum(bool(x['measured_active']) for x in scalar_rows),
               'hbar_l2_partial_contribution': l2_norm64(hbar) if not partial else None,
               'hbar_plus_l2_partial_contribution': l2_norm64(hbar_plus) if not partial else None,
               'hbar_plus_file_definition': 'Splus uses predicted_active = 1[h_q^T u0 > 0] from actual Task27 P1-A0 update; measured S NLL mask is diagnostic only',
               'hbar_path': str(outdir / hbar_name),
               'hbar_plus_path': str(outdir / hbarplus_name),
               'scalar_rows': scalar_rows, 'target_rows_opened': 0, 'target_labels_read': False,
               'peak_allocated_bytes': int(torch.cuda.max_memory_allocated()),
               'peak_reserved_bytes': int(torch.cuda.max_memory_reserved()),
               'elapsed_seconds': time.perf_counter() - started}
    write_json_atomic(outdir / 'TASK27_P1_S_GRADIENT_SUMMARY.json', summary)
    print(json.dumps({'event': 'S_GRADIENT_COMPLETE', 'status': summary['status'],
                      'active_anchor_count_predicted_shard': summary['active_anchor_count_predicted_shard'],
                      'elapsed_seconds': summary['elapsed_seconds'], 'outputs': str(outdir)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
