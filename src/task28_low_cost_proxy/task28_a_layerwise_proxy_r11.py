#!/usr/bin/env python3
"""Task28-A R1.1: Single-pass layerwise gradient proxy decomposition on P1 theta0.

Fixes:
1. Bug 1: Optimizer state keyed by canonical parameter name string & real param_groups mapping (no silent zeroing).
2. Bug 2: Pure M2 (du_precond_only), without M3 second-moment derivative term.
3. Bug 3: Bias correction at step+1=21 (1 - beta1**21, 1 - beta2**21).
4. Bug 4: Tied embed_tokens/lm_head counted once in mutually exclusive groups, and included once in lm_head_only & last_k_blocks_plus_lm_head with param counts recorded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import defaultdict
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

    # 3. Nested groups (Bug 4: tied embed_tokens/lm_head included once in lm_head_only & last_k_blocks_plus_lm_head)
    nested = []
    if struct_group in ('lm_head', 'embedding'):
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

    # Bug 1 & Bug 3: Load frozen Step20 optimizer, key state by canonical name string,
    # map real param_groups, and use step+1=21 for bias correction.
    opt_state = torch.load(worker.STEP20 / 'optimizer.bin', map_location='cpu', mmap=True, weights_only=False)
    opt_groups = opt_state['param_groups']
    group_sets = [set(worker.canonical_name(p) for p in g['params']) for g in opt_groups]
    state_dict = opt_state['state']

    param_meta = []
    all_groups = {'full'}
    group_param_counts = defaultdict(int)
    offset = 0
    for it in layout:
        name = worker.canonical_name(it['name'])
        numel = int(it['numel'])
        if name not in state_dict:
            raise KeyError(f'Missing optimizer state for canonical param: {name}')
        st = state_dict[name]
        step_val = float(st['step'].item()) if hasattr(st['step'], 'item') else float(st['step'])
        if step_val != 20.0:
            raise RuntimeError(f'{name} AdamW step={step_val}, expected 20.0')

        pg_idx = None
        for gi, gset in enumerate(group_sets):
            if name in gset:
                pg_idx = gi
                break
        if pg_idx is None:
            raise KeyError(f'Param {name} not found in any optimizer param_group')

        cls = classify_param(name, num_layers)
        groups = ['full', cls['struct'], cls['depth']] + cls['nested']
        all_groups.update(groups)
        for g in groups:
            group_param_counts[g] += numel
        param_meta.append((name, offset, numel, groups, pg_idx))
        offset += numel

    g0_mm = np.memmap(g0_path, dtype=np.float32, mode='r')
    dgp_mm = np.memmap(dg_pos_path, dtype=np.float32, mode='r')
    dgn_mm = np.memmap(dg_neg_path, dtype=np.float32, mode='r')

    total = offset
    m0_arr = np.empty(total, dtype=np.float32)
    v0_arr = np.empty(total, dtype=np.float32)
    for name, off, numel, _, _ in param_meta:
        st = state_dict[name]
        if 'exp_avg' not in st or 'exp_avg_sq' not in st:
            raise KeyError(f'Missing exp_avg/exp_avg_sq in optimizer state for {name}')
        m0_arr[off:off + numel] = st['exp_avg'].detach().float().reshape(-1).cpu().numpy()
        v0_arr[off:off + numel] = st['exp_avg_sq'].detach().float().reshape(-1).cpu().numpy()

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
            pg = opt_groups[pg_idx]
            lr = float(pg['lr'])
            beta1, beta2 = map(float, pg['betas'])
            eps = float(pg['eps'])
            # Bug 3: step + 1 = 21
            bc1 = 1.0 - (beta1 ** 21)
            bc2 = 1.0 - (beta2 ** 21)

            gq_t = torch.from_numpy(grad_q[off:off + numel]).to(device=device, dtype=torch.float64)
            g0_t = torch.from_numpy(np.array(g0_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)
            v0_t = torch.from_numpy(v0_arr[off:off + numel]).to(device=device, dtype=torch.float64)
            dgp_t = torch.from_numpy(np.array(dgp_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)
            dgn_t = torch.from_numpy(np.array(dgn_mm[off:off + numel], copy=True)).to(device=device, dtype=torch.float64)

            v1 = beta2 * v0_t + (1.0 - beta2) * (g0_t * g0_t)
            v_hat = v1 / bc2
            denom = torch.sqrt(torch.clamp(v_hat, min=0.0)) + eps
            # Bug 2: Pure M2 (du_precond_only), no v_term
            jpre = -lr * ((1.0 - beta1) / bc1) / denom

            for d_name, dg_t in (('pos', dgp_t), ('neg', dgn_t)):
                du = jpre * dg_t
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
            'event': 'TASK28_A_R11_Q_DONE',
            'idx': q_idx + 1,
            'total': len(probes),
            'question_id': qid,
            'm2_full_pos': group_sums['full']['pos'],
            'm2_full_neg': group_sums['full']['neg'],
        }), flush=True)

    struct_groups = [g for g in ('embedding', 'lm_head', 'attention', 'mlp', 'other') if g in all_groups]
    depth_groups = sorted([g for g in all_groups if g.startswith('layers_') or g.startswith('non_layer_')])

    max_struct_err = 0.0
    max_depth_err = 0.0
    for r in per_q_rows:
        s_sum = sum(r.get(f'm2_{g}', 0.0) for g in struct_groups)
        d_sum = sum(r.get(f'm2_{g}', 0.0) for g in depth_groups)
        max_struct_err = max(max_struct_err, abs(s_sum - r['m2_full']))
        max_depth_err = max(max_depth_err, abs(d_sum - r['m2_full']))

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
                'param_count': group_param_counts[g],
                'spearman': spearman_corr(preds, targets),
                'pearson': pearson_corr(preds, targets),
                'sign_accuracy': sign_acc(preds, targets),
                'mae_native_scale': float(np.mean(np.abs(preds - targets))),
                'mean_abs_pred': float(np.mean(np.abs(preds))),
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'results').mkdir(parents=True, exist_ok=True)

    per_q_csv = OUT_DIR / 'results' / f'task28_a_per_question_r11_shard{args.shard_index}.csv'
    with open(per_q_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(per_q_rows[0].keys()))
        w.writeheader()
        w.writerows(per_q_rows)

    sum_csv = OUT_DIR / 'results' / f'task28_a_summary_r11_shard{args.shard_index}.csv'
    with open(sum_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    meta = {
        'status': 'COMPLETE',
        'version': 'R1.1',
        'batch_id': batch_id,
        'state': 'theta0',
        'n_questions': len(probes),
        'num_layers': num_layers,
        'total_layout_params': total,
        'group_param_counts': dict(sorted(group_param_counts.items())),
        'max_struct_additivity_abs_err': max_struct_err,
        'max_depth_additivity_abs_err': max_depth_err,
        'grad_seconds': grad_seconds_total,
        'proj_seconds': proj_seconds_total,
        'loop_seconds': time.perf_counter() - t_loop_start,
        'total_seconds': time.perf_counter() - t0_all,
    }
    (OUT_DIR / 'results' / f'task28_a_meta_r11_shard{args.shard_index}.json').write_text(
        json.dumps(meta, indent=2), encoding='utf-8'
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
