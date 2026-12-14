#!/usr/bin/env python3
"""Freeze Task27 A1-A5 directions for one P2-P8 batch using only that batch and fixed S assets."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART = ROOT / 'artifacts/p1b1_v2'
TASK27 = ART / 'task27_active_control'
TASK25 = ART / 'task25_pilot1_20261208'
TASK19_SCRIPTS = ART / 'task19/pilot1_p0_20261205/scripts'
TASK25_SCRIPTS = TASK25 / 'scripts'
STEP20 = ART / 'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
OPTIMIZER = STEP20 / 'optimizer.bin'
N_PARAM = 4_022_468_096
VECTOR_BYTES = N_PARAM * 4
CHUNK = 2_000_000
ALPHA = 0.5
RADIUS_MULTIPLIERS = (1.0, 0.5, 0.25)
SOURCE_VERSION = 'task27-r1.1-batch-directions-parameterized-v1'


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path: Path):
    with Path(path).open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_json(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + '.tmp-', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def write_csv(path: Path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f'refusing to write empty CSV: {path}')
    tmp = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def canonical(name: str):
    return str(name).replace('_fsdp_wrapped_module.', '')


def layout_rows(path: Path):
    payload = read_json(path)
    return payload['parameters'] if isinstance(payload, dict) else payload


def file_norm(path: Path, n: int, chunk: int = CHUNK):
    x = np.memmap(path, dtype=np.float32, mode='r', shape=(n,))
    s = 0.0
    for st in range(0, n, chunk):
        a = np.asarray(x[st:st + chunk], dtype=np.float64)
        s += float(np.dot(a, a))
    del x
    return math.sqrt(s)


def choose_scratch(required_bytes: int, out: Path):
    candidates = []
    if os.environ.get('SLURM_TMPDIR'):
        candidates.append(Path(os.environ['SLURM_TMPDIR']))
    candidates.extend([Path('/tmp'), out])
    for root in candidates:
        try:
            root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(root).free >= required_bytes:
                return Path(tempfile.mkdtemp(prefix='task27-batch-dircoef-', dir=str(root)))
        except OSError:
            continue
    raise RuntimeError(f'no scratch location has {required_bytes} free bytes for temporary FP32 q vectors')


def build_q_maps(layout, g0_path, u0_path, hbar_s_path, hbar_splus_path, out_dir, chunk=CHUNK):
    import torch
    opt = torch.load(OPTIMIZER, map_location='cpu', mmap=True, weights_only=False)
    groups = opt['param_groups']
    state = opt['state']
    if len(groups) != 2 or len(state) != len(layout):
        raise RuntimeError('Step20 AdamW state/group count does not match frozen parameter layout')
    required_hyper = ('lr', 'betas', 'eps', 'weight_decay', 'foreach', 'fused')
    hyper = [{k: group[k] for k in required_hyper} for group in groups]
    if any(x != hyper[0] for x in hyper[1:]):
        raise RuntimeError(f'parameter groups do not share identical Task27 Step21 AdamW mapping: {hyper}')
    cfg = hyper[0]
    if (float(cfg['lr']) != 1e-6 or tuple(cfg['betas']) != (0.9, 0.999) or
            float(cfg['eps']) != 1e-8 or float(cfg['weight_decay']) != 0.0 or
            cfg['foreach'] is not False or cfg['fused'] is not False):
        raise RuntimeError(f'Step20 AdamW differs from frozen Task27 mapping: {cfg}')
    for p in (g0_path, u0_path, hbar_s_path, hbar_splus_path):
        if not p.is_file() or p.stat().st_size != VECTOR_BYTES:
            raise RuntimeError(f'missing or invalid full-model vector: {p}')
    g0 = np.memmap(g0_path, dtype=np.float32, mode='r', shape=(N_PARAM,))
    u0 = np.memmap(u0_path, dtype=np.float32, mode='r', shape=(N_PARAM,))
    hbar_s = np.memmap(hbar_s_path, dtype=np.float32, mode='r', shape=(N_PARAM,))
    hbar_splus = np.memmap(hbar_splus_path, dtype=np.float32, mode='r', shape=(N_PARAM,))
    qpaths = {k: out_dir / f'{k}.f32' for k in ('q_A2_JU_T_u0', 'q_A4_M2_hbarS', 'q_A5_M2_hbarSplus')}
    tmp_paths = {k: p.with_suffix(p.suffix + f'.tmp-{os.getpid()}') for k, p in qpaths.items()}
    handles = {k: p.open('wb') for k, p in tmp_paths.items()}
    gnorm2 = unorm2 = 0.0
    offset = 0
    try:
        for item in layout:
            name = canonical(item['name'])
            count = int(item['numel'])
            st = state.get(name)
            if st is None:
                st = state.get(item['name'])
            if st is None:
                raise RuntimeError(f'missing Step20 AdamW moments for parameter {name}')
            step = int(float(st['step'].item()))
            if step != 20:
                raise RuntimeError(f'{name}: expected optimizer step 20, got {step}')
            m = st['exp_avg'].detach().cpu().numpy().reshape(-1)
            v = st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
            if m.size != count or v.size != count:
                raise RuntimeError(f'{name}: AdamW moment shape differs from layout')
            for start in range(0, count, chunk):
                end = min(count, start + chunk)
                sl = slice(offset + start, offset + end)
                gg = np.asarray(g0[sl], dtype=np.float64)
                uu = np.asarray(u0[sl], dtype=np.float64)
                mm = np.asarray(m[start:end], dtype=np.float64)
                vv = np.asarray(v[start:end], dtype=np.float64)
                hs = np.asarray(hbar_s[sl], dtype=np.float64)
                hsp = np.asarray(hbar_splus[sl], dtype=np.float64)
                beta1, beta2 = map(float, cfg['betas'])
                step_next = 21
                bc1, bc2 = 1.0 - beta1 ** step_next, 1.0 - beta2 ** step_next
                mh = (beta1 * mm + (1.0 - beta1) * gg) / bc1
                vh = (beta2 * vv + (1.0 - beta2) * gg * gg) / bc2
                root = np.sqrt(vh)
                den = root + float(cfg['eps'])
                m2 = -float(cfg['lr']) * ((1.0 - beta1) / bc1) / den
                ju = m2 + float(cfg['lr']) * (((1.0 - beta2) / bc2) * mh * gg /
                    (np.maximum(root, np.finfo(np.float64).tiny) * den * den))
                ju[root == 0.0] = m2[root == 0.0]
                handles['q_A2_JU_T_u0'].write((ju * uu).astype(np.float32).tobytes())
                handles['q_A4_M2_hbarS'].write((m2 * hs).astype(np.float32).tobytes())
                handles['q_A5_M2_hbarSplus'].write((m2 * hsp).astype(np.float32).tobytes())
                gnorm2 += float(np.dot(gg, gg))
                unorm2 += float(np.dot(uu, uu))
            offset += count
    finally:
        for f in handles.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
    for name, path in qpaths.items():
        os.replace(tmp_paths[name], path)
        if path.stat().st_size != VECTOR_BYTES:
            raise RuntimeError(f'{name}: mapped vector length mismatch')
    del g0, u0, hbar_s, hbar_splus, opt
    return qpaths, hyper, math.sqrt(gnorm2), math.sqrt(unorm2)


def load_csv_by_id(path: Path, id_key: str):
    with path.open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    out = {str(r[id_key]): r for r in rows}
    if len(out) != len(rows):
        raise RuntimeError(f'duplicate {id_key} in {path}')
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(2, 9)])
    parser.add_argument('--static-preflight', action='store_true')
    args = parser.parse_args()
    bid = args.batch_id
    index = int(bid[1:])
    frozen_path = TASK27 / 'phase0' / bid / 'frozen_inputs' / f'TASK27_{bid}_FROZEN_INPUTS.json'
    frozen = read_json(frozen_path)
    if frozen.get('batch_id') != bid or frozen.get('status') != 'FROZEN_TRAIN_INPUTS_PREPARED':
        raise RuntimeError(f'{bid}: frozen Task27 batch inputs absent or inconsistent')
    if frozen.get('retention_results_used') is not False or frozen.get('T_evaluation_accessed') is not False:
        raise RuntimeError(f'{bid}: contamination flags do not confirm Train/S-only construction')
    roll_path = Path(frozen['frozen_rollout_path'])
    pair_path = Path(frozen['pair_manifest_path'])
    sens_path = Path(frozen['sensitivity_path'])
    g0_path = Path(frozen['baseline_gradient_path'])
    u0_path = Path(frozen['baseline_update_path'])
    layout_path = Path(frozen['parameter_layout_path'])
    hbar_s_path = Path(frozen['anchor_mean_gradient_path'])
    hbar_splus_path = Path(frozen['batch_active_mean_gradient_path'])
    sens_summary_path = Path(frozen['source_sensitivity_summary'])
    expected_source_pairs = Path(frozen['source_candidate_pairs'])
    rollouts = read_jsonl(roll_path)
    pairs = read_jsonl(pair_path)
    task25_pairs = read_jsonl(expected_source_pairs)
    summary = read_json(sens_summary_path)
    sens = load_csv_by_id(sens_path, 'pair_id')
    layout = layout_rows(layout_path)
    qids = [str(r['question_id']) for r in rollouts]
    request_ids = [str(r['request_id']) for r in rollouts]
    focal = set(map(str, frozen['focal_question_ids']))
    pair_ids = [str(r['pair_id']) for r in pairs]
    if len(rollouts) != 256 or len(set(request_ids)) != 256:
        raise RuntimeError(f'{bid}: frozen rollout input must have 256 unique request IDs')
    if len(set(qids)) != 32 or len(focal) != 16 or not focal.issubset(set(qids)):
        raise RuntimeError(f'{bid}: frozen Batch/focal question coverage mismatch')
    if any(str(r['batch_id']) != bid or r.get('role') != 'onpolicy_batch' for r in rollouts):
        raise RuntimeError(f'{bid}: rollout rows cross frozen batch or role boundary')
    if [str(r['pair_id']) for r in task25_pairs] != pair_ids:
        raise RuntimeError(f'{bid}: Task27 pair order differs from frozen Task25 pair order')
    if len(pairs) != int(frozen['candidate_pair_count']) or set(pair_ids) != set(sens) or set(pair_ids) != set(sens.keys()):
        raise RuntimeError(f'{bid}: candidate pair/sensitivity coverage mismatch')
    if summary.get('batch_id') != bid or int(summary.get('normalizer_tokens', -1)) != int(frozen['global_token_normalizer']):
        raise RuntimeError(f'{bid}: Task25 sensitivity normalizer differs from frozen Task27 inputs')
    if set(map(str, summary.get('focal_question_ids', []))) != focal or summary.get('retention_data_read') is not False:
        raise RuntimeError(f'{bid}: frozen focal IDs differ or sensitivity provenance is invalid')
    if sum(int(r['reward_class']) == 1 for r in pairs) != int(frozen['positive_pair_count']):
        raise RuntimeError(f'{bid}: positive candidate-pair count mismatch')
    if sum(int(r['reward_class']) == 0 for r in pairs) != int(frozen['negative_pair_count']):
        raise RuntimeError(f'{bid}: negative candidate-pair count mismatch')
    if sum(int(x['numel']) for x in layout) != N_PARAM:
        raise RuntimeError(f'{bid}: canonical parameter count differs from frozen Step20 layout')
    for p in (STEP20 / 'optimizer.bin', g0_path, u0_path, hbar_s_path, hbar_splus_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    for p in (g0_path, u0_path, hbar_s_path, hbar_splus_path):
        if p.stat().st_size != VECTOR_BYTES:
            raise RuntimeError(f'{bid}: wrong vector byte length for {p}')
    hbar_meta = read_json(hbar_splus_path.with_suffix('.f32.meta.json'))
    if (hbar_meta.get('status') != 'COMPLETE' or hbar_meta.get('batch_id') != bid or
            hbar_meta.get('denominator') != 19 or hbar_meta.get('active_set_definition') !=
            'active_q_b = 1[h_q^T u0_b > 0], where u0_b is that batch Task25 baseline01 Step20->Step21 update vector'):
        raise RuntimeError(f'{bid}: batch-specific predicted-active mean is not a valid 19-denominator asset')
    for r in pairs:
        a = next(x for x in rollouts if str(x['request_id']) == str(r['request_a']))
        b = next(x for x in rollouts if str(x['request_id']) == str(r['request_b']))
        if (a['question_id'] != b['question_id'] or int(a['train_reward']) != int(b['train_reward']) or
                int(a['train_reward']) != int(r['reward_class']) or
                not math.isclose(float(a['original_group_advantage']), float(b['original_group_advantage']), rel_tol=0, abs_tol=1e-7)):
            raise RuntimeError(f"{bid}/{r['pair_id']}: pair membership/reward/advantage invalid")
    if args.static_preflight:
        print(json.dumps({'status': 'CPU_PREFLIGHT_PASS', 'batch_id': bid, 'batch_index': index,
            'rollouts': len(rollouts), 'unique_questions': len(set(qids)), 'focal_questions': len(focal),
            'pairs': len(pairs), 'positive_pairs': int(frozen['positive_pair_count']),
            'negative_pairs': int(frozen['negative_pair_count']), 'global_normalizer': int(frozen['global_token_normalizer']),
            'reference_radius': float(frozen['reference_radius']), 'active_anchor_count': int(hbar_meta['active_count']),
            'active_denominator': 19, 'target_data_opened': False,
            'output_dir': str(TASK27 / 'phase0' / bid / 'directions')}, ensure_ascii=False, indent=2), flush=True)
        return

    import torch
    sys.path.insert(0, str(TASK19_SCRIPTS))
    sys.path.insert(0, str(TASK25_SCRIPTS))
    sys.path.insert(0, str(TASK27 / 'solver'))
    import task25_p1_sensitivity_v3 as sens_module
    from task19_fp32_eval import configure_fp32, load_model
    from task25_batch_sensitivity_v1 import canonical_name, enable_layer_checkpointing
    from task27_formal_solver import Pair as SolverPair, validate_pairs, build_arm_directions, freeze_common_weights, make_branch_plan, svd_nullspace
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Task27 batch direction worker requires exactly one visible GPU')
    if 'H100' not in torch.cuda.get_device_name(0).upper():
        raise RuntimeError(f'requires H100, got {torch.cuda.get_device_name(0)}')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure_fp32(torch)

    rollouts_by_id = {str(r['request_id']): r for r in rollouts}
    solver_pairs = [SolverPair(str(p['pair_id']), str(p['request_a']), str(p['request_b']),
                        str(p['question_id']), int(p['reward_class']),
                        float(p.get('advantage', p.get('advantage_a')))) for p in pairs]
    pair_validation = validate_pairs(solver_pairs, rollouts_by_id, focal)
    if pair_validation['pair_count'] != len(pairs) or pair_validation['unique_rollouts'] != 2 * len(pairs):
        raise RuntimeError(f'{bid}: frozen pairs are overlapping or incomplete')
    for pid in pair_ids:
        if pid not in sens or not all(k in sens[pid] for k in ('c_batch', 'c_focal')):
            raise RuntimeError(f'{bid}/{pid}: exact Task25 Batch/Focal sensitivity missing')
    out = TASK27 / 'phase0' / bid / 'directions'
    frozen_json_path = out / f'TASK27_{bid}_FROZEN_DIRECTIONS.json'
    if frozen_json_path.exists():
        raise FileExistsError(f'refusing to overwrite frozen direction plan: {frozen_json_path}')
    out.mkdir(parents=True, exist_ok=True)
    scratch = choose_scratch(58_000_000_000, out)
    job_id = os.environ.get('SLURM_JOB_ID', 'manual')
    try:
        t0 = time.perf_counter()
        qpaths, hyper, gnorm, unorm = build_q_maps(layout, g0_path, u0_path, hbar_s_path, hbar_splus_path, scratch)
        if not (gnorm > 0 and unorm > 0 and math.isfinite(gnorm) and math.isfinite(unorm)):
            raise RuntimeError(f'{bid}: invalid baseline gradient/update norm')
        eta_m0 = unorm / gnorm
        normalizer = int(frozen['global_token_normalizer'])
        coefficients = {'c_batch': [float(sens[pid]['c_batch']) for pid in pair_ids],
                        'c_focal': [float(sens[pid]['c_focal']) for pid in pair_ids]}
        pass_specs = [
            ('c_A2', qpaths['q_A2_JU_T_u0'], 1.0, 'D_b^T J_U,b^T u0_b'),
            ('c_A3', hbar_s_path, -eta_m0, 'D_b^T M0_b^T hbar_S; M0_b=-eta_b I'),
            ('c_A4', qpaths['q_A4_M2_hbarS'], 1.0, 'D_b^T M2_b^T hbar_S'),
            ('c_A5', qpaths['q_A5_M2_hbarSplus'], 1.0, 'D_b^T M2_b^T hbar_Splus_b; denominator=19'),
        ]
        scoring = {}
        model = load_model(STEP20, torch, torch.device('cuda:0'))
        model.eval()
        layers = enable_layer_checkpointing(model, torch)
        for label, qpath, scale, definition in pass_specs:
            saved_path = out / f'{label}_by_pair.json'
            if saved_path.exists():
                saved = read_json(saved_path)
                if saved.get('batch_id') != bid or saved.get('pair_ids') != pair_ids:
                    raise RuntimeError(f'{bid}/{label}: cached coefficient provenance/order mismatch')
                by_id = {str(k): float(v) for k, v in saved['coefficients'].items()}
            else:
                t_score = time.perf_counter()
                score_rows = sens_module.candidate_scores(model, pairs, rollouts_by_id, qpath,
                                    layout, N_PARAM, normalizer, torch, save_pair_path=None)
                by_id = {str(x['pair_id']): float(x['adamw_aware_score']) * scale for x in score_rows}
                if set(by_id) != set(pair_ids):
                    raise RuntimeError(f'{bid}/{label}: scorer did not return every frozen pair')
                atomic_json(saved_path, {'status': 'COMPLETE', 'batch_id': bid, 'source_version': SOURCE_VERSION,
                    'coefficient': label, 'definition': definition, 'pair_ids': pair_ids, 'coefficients': by_id,
                    'projection_scale': scale, 'precision': 'BF16 candidate-gradient autocast as Task25; FP64 dot reduction',
                    'target_data_opened': False, 'runtime_seconds': time.perf_counter() - t_score})
            if len(by_id) != len(pair_ids) or not np.isfinite(list(by_id.values())).all():
                raise RuntimeError(f'{bid}/{label}: non-finite or incomplete coefficient')
            coefficients[label] = [by_id[pid] for pid in pair_ids]
            scoring[label] = {'definition': definition, 'scale': float(scale), 'pair_count': len(pair_ids)}
        del model
        torch.cuda.empty_cache()
        H = np.zeros((len(request_ids), len(pair_ids)), dtype=np.float64)
        id_index = {rid: i for i, rid in enumerate(request_ids)}
        for j, p in enumerate(pairs):
            H[id_index[str(p['request_a'])], j] = 1.0
            H[id_index[str(p['request_b'])], j] = -1.0
        A = np.vstack((coefficients['c_batch'], coefficients['c_focal'])).astype(np.float64)
        directions, direction_report = build_arm_directions(
            coefficients['c_batch'], coefficients['c_focal'], coefficients['c_A2'],
            coefficients['c_A3'], coefficients['c_A4'], coefficients['c_A5'], batch_index=index)
        if set(directions) != {f'A{i}' for i in range(1, 6)}:
            raise RuntimeError(f'{bid}: solver omitted one or more frozen methods: {direction_report}')
        statuses = direction_report.get('direction_status', {})
        basis, rank_info = svd_nullspace(A)
        seed = int(direction_report['seed'])
        rng = np.random.default_rng(seed)
        z_raw = z_projected = None
        for _ in range(int(direction_report.get('random_resamples', 8))):
            candidate = rng.standard_normal(len(pair_ids))
            projected = basis @ (basis.T @ candidate) if basis.shape[1] else np.zeros(len(pair_ids), dtype=np.float64)
            if np.linalg.norm(projected) > 1e-12:
                z_raw, z_projected = candidate, projected
                break
        if z_raw is None:
            raise RuntimeError(f'{bid}: frozen A1 random vector projected to zero')
        # Keep the solver's per-batch seed and verify the recorded A1 direction matches its first valid projection.
        a1_projected = np.asarray(directions['A1'], dtype=np.float64)
        if abs(float(np.dot(a1_projected, z_projected / np.linalg.norm(z_projected)))) < 1.0 - 1e-10:
            raise RuntimeError(f'{bid}: saved A1 random direction differs from frozen solver seed')
        all_feasible = all(statuses.get(f'A{i}', {}).get('status') == 'FEASIBLE' for i in range(1, 6))
        weights_attempts = {}
        branch_plans = {}
        radius_report = None
        if all_feasible:
            w0, d0, radius_report = freeze_common_weights(solver_pairs, request_ids, directions,
                                                           float(frozen['reference_radius']), ALPHA)
            r0 = float(radius_report['common_radius'])
            for mult in RADIUS_MULTIPLIERS:
                attempt_reference = r0 * float(mult)
                w, d, rr = freeze_common_weights(solver_pairs, request_ids, directions, attempt_reference, ALPHA)
                if not math.isclose(float(rr['common_radius']), attempt_reference, rel_tol=1e-10, abs_tol=1e-12):
                    raise RuntimeError(f'{bid}: common radius backoff was not realized exactly for multiplier {mult}')
                plans = make_branch_plan(bid, request_ids, solver_pairs, w)
                weights_attempts[str(mult)] = {'requested_radius': attempt_reference, 'radius_report': rr,
                                                'weights': w, 'deltas': d}
                plan_path = out / f'TASK27_{bid}_BRANCH_PLAN_RADIUS_{str(mult).replace(".", "p")}.jsonl'
                tmp = plan_path.with_suffix(plan_path.suffix + f'.tmp-{os.getpid()}')
                with tmp.open('w', encoding='utf-8', newline='\n') as f:
                    for row in plans:
                        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    f.flush(); os.fsync(f.fileno())
                os.replace(tmp, plan_path)
                branch_plans[str(mult)] = str(plan_path)
            radius_report = {**radius_report, 'final_initial_radius': r0,
                             'fallback_rule': 'whole-Batch common radius multipliers 1.0, 0.5, 0.25; no arm-specific scaling'}
        coef_rows = [{'pair_id': pid, **{name: float(vals[j]) for name, vals in coefficients.items()}}
                     for j, pid in enumerate(pair_ids)]
        write_csv(out / f'TASK27_{bid}_DIRECTION_COEFFICIENTS.csv', coef_rows)
        write_csv(out / f'TASK27_{bid}_CONSTRAINT_MATRIX_A.csv', [
            {'constraint': name, **{pid: float(v) for pid, v in zip(pair_ids, coefficients[name])}}
            for name in ('c_batch', 'c_focal')])
        write_csv(out / f'TASK27_{bid}_PAIR_INCIDENCE_MATRIX_H.csv', [
            {'request_id': rid, **{pid: float(H[i, j]) for j, pid in enumerate(pair_ids)}}
            for i, rid in enumerate(request_ids)])
        payload = {
            'status': 'FROZEN_PRE_UPDATE_DIRECTIONS' if all_feasible else 'DIRECTION_SET_INFEASIBLE',
            'source_version': SOURCE_VERSION, 'batch_id': bid, 'batch_index': index,
            'model': 'Qwen3-4B-Base', 'starting_checkpoint': str(STEP20), 'next_step': 21,
            'Task27_batch_inputs': str(frozen_path), 'frozen_rollout_path': str(roll_path),
            'pair_manifest_path': str(pair_path), 'sensitivity_path': str(sens_path),
            'candidate_pair_count': len(pairs), 'positive_pairs': int(frozen['positive_pair_count']),
            'negative_pairs': int(frozen['negative_pair_count']), 'rollout_count': len(rollouts),
            'question_count': len(set(qids)), 'focal_question_ids': sorted(focal),
            'anchor_count': 19, 'anchor_ids': hbar_meta['S_question_ids'],
            'predicted_active_anchor_ids': hbar_meta['active_question_ids'],
            'predicted_active_anchor_count': int(hbar_meta['active_count']),
            'active_set_definition': hbar_meta['active_set_definition'],
            'active_set_denominator': 19, 'batch_active_mean_gradient_path': str(hbar_splus_path),
            'shared_unweighted_anchor_mean_gradient_path': str(hbar_s_path),
            'constraint_matrix_A': A.tolist(), 'pair_incidence_matrix_H_shape': list(H.shape),
            'pair_incidence_matrix_H_definition': 'H[row=request_id,column=pair_id] has +1 at request_a, -1 at request_b',
            'candidate_pair_order': pair_ids, 'candidate_rollout_order': request_ids,
            'coefficients': {k: [float(x) for x in v] for k, v in coefficients.items()},
            'coefficient_definitions': {
                'c_batch': 'Task25 frozen same-Batch AdamW-aware Batch gain coefficients',
                'c_focal': 'Task25 frozen same-Batch AdamW-aware Focal gain coefficients',
                'c_A2': 'D_b^T J_U,b^T u0_b; actual same-Batch Task25 baseline01 update',
                'c_A3': 'D_b^T M0_b^T hbar_S; M0_b=-eta_b I, eta_b=||u0_b||/||g0_b||',
                'c_A4': 'D_b^T M2_b^T hbar_S; frozen Task26 precondition-only map',
                'c_A5': 'D_b^T M2_b^T hbar_Splus_b; S-only active mask from h_q^T u0_b>0; denominator=19'},
            'M0_effective_scale_eta': eta_m0,
            'M2_definition': 'm2=-lr*((1-beta1)/(1-beta1^21))/(sqrt(vhat)+eps), vhat=(beta2*v+(1-beta2)*g0_b^2)/(1-beta2^21)',
            'J_U_definition': 'diagonal derivative of actual Step21 AdamW update with respect to batch baseline g0_b, including first/second moment terms; frozen Step20 optimizer',
            'optimizer_state': {'global_step': 20, 'next_step': 21, 'param_groups': hyper,
                                'baseline_gradient_norm': gnorm, 'actual_baseline_update_norm': unorm,
                                'max_grad_norm': 1.0, 'clipping_active': False},
            'coefficient_scoring': scoring, 'constraint_report': direction_report,
            'constraint_rank': rank_info['rank'], 'nullspace_dimension': rank_info['nullspace_dimension'],
            'random_seed_A1': seed, 'random_vector_A1': z_raw.tolist(),
            'projected_direction_A1_raw': z_projected.tolist(),
            'normalized_directions': {k: np.asarray(v).tolist() for k, v in directions.items()},
            'direction_status': statuses, 'reference_radius': float(frozen['reference_radius']),
            'radius_report': radius_report, 'radius_attempts': weights_attempts,
            'branch_plan_paths_by_multiplier': branch_plans,
            'initial_branch_plan_path': branch_plans.get('1.0'),
            'alpha': ALPHA, 'finite_step_gate': 'NOT_RUN; wait for actual frozen Batch/Focal exact gains; no Target read',
            'target_rows_opened': 0, 'target_gradients_read': False, 'target_activation_masks_read': False,
            'target_labels_read': False, 'target_collateral_read': False,
            'task25_baseline_exact_gain_source': str(TASK25 / 'updates' / bid / f'TASK25_{bid}_EXACT_GAIN.csv'),
            'pair_validation': pair_validation, 'job_id': job_id,
            'timing_seconds': {'total': time.perf_counter() - t0}, 'scratch_path': str(scratch)}
        atomic_json(frozen_json_path, payload)
        atomic_json(out / f'TASK27_{bid}_DIRECTION_WORKER_SUMMARY.json', {
            'status': payload['status'], 'batch_id': bid, 'job_id': job_id,
            'pair_count': len(pairs), 'normalizer': normalizer,
            'constraint_rank': rank_info['rank'], 'nullspace_dimension': rank_info['nullspace_dimension'],
            'direction_status': statuses, 'reference_radius': float(frozen['reference_radius']),
            'common_radius': None if radius_report is None else radius_report.get('final_initial_radius'),
            'target_accessed': False, 'elapsed_seconds': payload['timing_seconds']['total']})
        print(json.dumps({'event': 'BATCH_DIRECTIONS_FROZEN', 'batch_id': bid, 'status': payload['status'],
            'pair_count': len(pairs), 'common_radius': None if radius_report is None else radius_report.get('final_initial_radius'),
            'constraint_rank': rank_info['rank'], 'nullspace_dimension': rank_info['nullspace_dimension'],
            'target_accessed': False, 'output_dir': str(out)}, ensure_ascii=False, indent=2), flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
