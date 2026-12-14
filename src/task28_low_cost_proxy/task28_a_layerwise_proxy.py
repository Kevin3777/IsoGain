#!/usr/bin/env python3
"""Task28-A: Single-pass layerwise gradient proxy decomposition on P1 theta0 (All38).

Reuses frozen P1 assets (Step20, frozen directions/weights, All38 probes) and
task26_r45_main_projection's gradient capture, without re-running Task25 or touching A4.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T26_SCRIPTS = ROOT / 'artifacts/p1b1_v2/task26_pilot2a_v3/scripts'
OUT_DIR = ROOT / 'artifacts/p1b1_v2/task28_a_proxy'
sys.path.insert(0, str(T26_SCRIPTS))

import task26_a1a2_matrix_v1 as worker
import task26_r45_main_projection as r45_main

LAYER_RE = re.compile(r'(?:^|\.)layers\.(\d+)\.')


def classify_param(name: str, num_layers: int) -> dict:
    m = LAYER_RE.search(name)
    layer_idx = int(m.group(1)) if m else None

    # 1. Structural mutually exclusive groups (5 groups)
    if 'embed_tokens' in name:
        struct_group = 'embedding'
    elif 'lm_head' in name:
        struct_group = 'lm_head'
    elif 'self_attn' in name:
        struct_group = 'attention'
    elif '.mlp.' in name:
        struct_group = 'mlp'
    else:
        struct_group = 'other'

    # 2. 6-layer non-overlapping groups + non-layer groups
    if layer_idx is not None:
        start = (layer_idx // 6) * 6
        end = min(start + 5, num_layers - 1)
        depth_group = f'layers_{start}_{end}'
    elif struct_group == 'embedding':
        depth_group = 'non_layer_embedding'
    elif struct_group == 'lm_head':
        depth_group = 'non_layer_lm_head'
    else:
        depth_group = 'non_layer_other'

    # 3. Nested groups
    nested = []
    if struct_group == 'lm_head':
        nested.extend([
            'lm_head_only',
            'last_1_block_plus_lm_head',
            'last_2_blocks_plus_lm_head',
            'last_4_blocks_plus_lm_head',
            'last_8_blocks_plus_lm_head',
        ])
    elif layer_idx is not None:
        if layer_idx >= num_layers - 1:
            nested.append('last_1_block_plus_lm_head')
        if layer_idx >= num_layers - 2:
            nested.append('last_2_blocks_plus_lm_head')
        if layer_idx >= num_layers - 4:
            nested.append('last_4_blocks_plus_lm_head')
        if layer_idx >= num_layers - 8:
            nested.append('last_8_blocks_plus_lm_head')

    return {
        'struct': struct_group,
        'depth': depth_group,
        'nested': nested,
    }


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float('nan')
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float((xc * xc).sum() * (yc * yc).sum()))
    return float((xc * yc).sum() / denom) if denom > 0.0 else float('nan')


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float('nan')
    return pearson_corr(rankdata_avg(x), rankdata_avg(y))


def sign_acc(pred: np.ndarray, target: np.ndarray, tol: float = 1e-12) -> float:
    correct = 0.0
    for p, t in zip(pred, target):
        ps = 0 if abs(p) <= tol else (1 if p > 0 else -1)
        ts = 0 if abs(t) <= tol else (1 if t > 0 else -1)
        if ps == ts:
            correct += 1.0
        elif ps == 0 or ts == 0:
            correct += 0.5
    return correct / max(len(pred), 1)


def main():
    t0_all = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', default='P1')
    ap.add_argument('--max-questions', type=int, default=0, help='0 means all 38')
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    args = ap.parse_args()

    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Load frozen P1 assets via worker helpers
    batch_id = args.batch_id
    from task19_fp32_eval import configure_fp32, load_model
    from task25_retention_collateral_eval import frozen_probes
    configure_fp32(torch)

    probes_all = sorted(frozen_probes(), key=lambda x: (x['cohort'], x['question_id']))
    probes = [p for i, p in enumerate(probes_all) if i % args.shard_count == args.shard_index]
    if args.max_questions > 0:
        probes = probes[:args.max_questions]

    batchdir = worker.T25 / 'updates' / batch_id
    layout = worker.canonical_layout(batchdir / 'vectors' / f'{batch_id}-baseline01.rank0.layout.json')
    g0_path = batchdir / 'vectors' / f'{batch_id}-baseline01.rank0.grad.f32'
    cache_dir = worker.OUT / 'a4' / 'v2_step17_exposed_math' / 'map_cache' / batch_id
    dg_pos_path = cache_dir / 'positive_Dg.f32'
    dg_neg_path = cache_dir / 'negative_Dg.f32'

    # Load actual_y from frozen P1 labels CSV
    actual_y = {}
    labels_csv = worker.OUT / 'results' / 'TASK26_PILOT1_PER_QUESTION_LABELS.csv'
    for row in worker.readcsv(labels_csv):
        if str(row.get('batch_id', '')) != batch_id:
            continue
        qid = str(row['question_id'])
        d = str(row['pair_type'])
        actual_y[(qid, d)] = {'signed': float(row['signed_A_minus_B'])}

    model = load_model(worker.STEP20, torch, device)
    model.eval()
    params = {worker.canonical_name(n): (n, p) for n, p in model.named_parameters()}
    num_layers = max(
        (int(LAYER_RE.search(worker.canonical_name(it['name'])).group(1))
         for it in layout if LAYER_RE.search(worker.canonical_name(it['name']))),
        default=0,
    ) + 1

    # Load frozen Step20 optimizer
    opt_state = torch.load(worker.STEP20 / 'optimizer.bin', map_location='cpu', mmap=True, weights_only=False)
    beta1, beta2 = opt_state['param_groups'][0]['betas']
    eps = opt_state['param_groups'][0]['eps']
    step = int(opt_state['state'][next(iter(opt_state['state']))]['step'])
    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)

    # Precompute parameter group memberships
    param_meta = []
    all_groups = {'full'}
    offset = 0
    for it in layout:
        name = worker.canonical_name(it['name'])
        numel = int(it['numel'])
        cls = classify_param(name, num_layers)
        groups = ['full', cls['struct'], cls['depth']] + cls['nested']
        all_groups.update(groups)
        param_meta.append((name, offset, numel, groups, it.get('param_group', 0)))
        offset += numel

    g0_mm = np.memmap(g0_path, dtype=np.float32, mode='r')
    dgp_mm = np.memmap(dg_pos_path, dtype=np.float32, mode='r')
    dgn_mm = np.memmap(dg_neg_path, dtype=np.float32, mode='r')

    # Build flat m0, v0 arrays aligned to layout
    total = offset
    m0_arr = np.empty(total, dtype=np.float32)
    v0_arr = np.empty(total, dtype=np.float32)
    for name, off, numel, _, pg_idx in param_meta:
        p_obj = params[name][1]
        st = opt_state['state'].get(p_obj, {})
        if 'exp_avg' in st:
            m0_arr[off:off + numel] = st['exp_avg'].detach().float().reshape(-1).cpu().numpy()
            v0_arr[off:off + numel] = st['exp_avg_sq'].detach().float().reshape(-1).cpu().numpy()
        else:
            m0_arr[off:off + numel] = 0.0
            v0_arr[off:off + numel] = 0.0

    # Single-pass gradient capture + layerwise FP64 projection on GPU
    t_loop_start = time.perf_counter()
    grad_seconds_total = 0.0
    proj_seconds_total = 0.0
    per_q_rows = []

    for q_idx, probe in enumerate(probes):
        qid = str(probe['question_id'])
        tg0 = time.perf_counter()
        grad_q, _, loss_val, resp_len = r45_main._capture_question_gradient(
            model, probe, params, layout, torch, device
        )
        grad_seconds_total += time.perf_counter() - tg0

        tp0 = time.perf_counter()
        group_sums = {g: {'pos': 0.0, 'neg': 0.0} for g in all_groups}

        for name, off, numel, groups, pg_idx in param_meta:
            lr = float(opt_state['param_groups'][pg_idx]['lr'])
            gq_t = torch.from_numpy(grad_q[off:off + numel]).to(device=device, dtype=torch.float64)
            g0_t = torch.from_numpy(np.array(g0_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)
            m0_t = torch.from_numpy(m0_arr[off:off + numel]).to(device=device, dtype=torch.float64)
            v0_t = torch.from_numpy(v0_arr[off:off + numel]).to(device=device, dtype=torch.float64)
            dgp_t = torch.from_numpy(np.array(dgp_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)
            dgn_t = torch.from_numpy(np.array(dgn_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)

            m1 = beta1 * m0_t + (1.0 - beta1) * g0_t
            v1 = beta2 * v0_t + (1.0 - beta2) * (g0_t * g0_t)
            m_hat = m1 / bc1
            v_hat = v1 / bc2
            denom = torch.sqrt(v_hat) + eps
            inv_denom = 1.0 / denom
            sqrt_v = torch.sqrt(v_hat)
            coeff_m = (1.0 - beta1) / bc1
            coeff_v = (1.0 - beta2) / bc2
            v_term = torch.where(
                sqrt_v > 0.0,
                m_hat * coeff_v * g0_t / (sqrt_v * denom * denom),
                torch.zeros_like(sqrt_v),
            )
            for d_name, dg_t in (('pos', dgp_t), ('neg', dgn_t)):
                du = -lr * (coeff_m * dg_t * inv_denom - v_term * dg_t)
                val = float(torch.dot(gq_t, du).item())
                for g in groups:
                    group_sums[g][d_name] += val

        torch.cuda.synchronize(device)
        proj_seconds_total += time.perf_counter() - tp0

        for d_name, d_full in (('pos', 'positive'), ('neg', 'negative')):
            target_val = float(actual_y[(qid, d_full)]['signed'])
            row = {
                'question_id': qid,
                'direction': d_full,
                'target_signed_nll': target_val,
                'loss': loss_val,
                'resp_len': resp_len,
            }
            for g in sorted(all_groups):
                row[f'm2_{g}'] = group_sums[g][d_name]
            per_q_rows.append(row)

        print(json.dumps({
            'event': 'TASK28_A_Q_DONE',
            'idx': q_idx + 1,
            'total': len(probes),
            'question_id': qid,
            'm2_full_pos': group_sums['full']['pos'],
            'm2_full_neg': group_sums['full']['neg'],
        }), flush=True)

    # Verify additivity of mutually exclusive groups
    struct_groups = ['embedding', 'lm_head', 'attention', 'mlp', 'other']
    depth_groups = sorted([g for g in all_groups if g.startswith('layers_') or g.startswith('non_layer_')])

    max_struct_err = 0.0
    max_depth_err = 0.0
    for r in per_q_rows:
        s_sum = sum(r.get(f'm2_{g}', 0.0) for g in struct_groups)
        d_sum = sum(r.get(f'm2_{g}', 0.0) for g in depth_groups)
        max_struct_err = max(max_struct_err, abs(s_sum - r['m2_full']))
        max_depth_err = max(max_depth_err, abs(d_sum - r['m2_full']))

    # Compute consistency metrics per group & direction
    summary_rows = []
    for d_full in ('positive', 'negative'):
        d_rows = [r for r in per_q_rows if r['direction'] == d_full]
        targets = np.array([r['target_signed_nll'] for r in d_rows], dtype=np.float64)
        for g in sorted(all_groups):
            preds = np.array([r.get(f'm2_{g}', 0.0) for r in d_rows], dtype=np.float64)
            summary_rows.append({
                'direction': d_full,
                'group': g,
                'n': len(d_rows),
                'spearman': spearman_corr(preds, targets),
                'pearson': pearson_corr(preds, targets),
                'sign_accuracy': sign_acc(preds, targets),
                'mae_native_scale': float(np.mean(np.abs(preds - targets))),
                'mean_abs_pred': float(np.mean(np.abs(preds))),
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'results').mkdir(parents=True, exist_ok=True)

    per_q_csv = OUT_DIR / 'results' / f'task28_a_per_question_shard{args.shard_index}.csv'
    with open(per_q_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_q_rows[0].keys()))
        w.writeheader()
        w.writerows(per_q_rows)

    sum_csv = OUT_DIR / 'results' / f'task28_a_summary_shard{args.shard_index}.csv'
    with open(sum_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    meta = {
        'status': 'COMPLETE',
        'batch_id': batch_id,
        'state': 'theta0',
        'n_questions': len(probes),
        'num_layers': num_layers,
        'max_struct_additivity_abs_err': max_struct_err,
        'max_depth_additivity_abs_err': max_depth_err,
        'grad_seconds': grad_seconds_total,
        'proj_seconds': proj_seconds_total,
        'loop_seconds': time.perf_counter() - t_loop_start,
        'total_seconds': time.perf_counter() - t0_all,
    }
    (OUT_DIR / 'results' / f'task28_a_meta_shard{args.shard_index}.json').write_text(
        json.dumps(meta, indent=2), encoding='utf-8'
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
