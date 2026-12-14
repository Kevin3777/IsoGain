#!/usr/bin/env python3
"""Freeze Task27 P1 direction coefficients from frozen Train and S assets only."""
from __future__ import annotations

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
import torch

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
TASK27 = ROOT / 'artifacts/p1b1_v2/task27_active_control'
TASK25 = ROOT / 'artifacts/p1b1_v2/task25_pilot1_20261208'
TASK19_SCRIPTS = ROOT / 'artifacts/p1b1_v2/task19/pilot1_p0_20261205/scripts'
STEP20 = ROOT / 'artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
OUT = TASK27 / 'phase0/P1/directions_coefficients_v1'
S_MERGED = TASK27 / 'phase0/P1/anchor_gradients/merged_debug_r2'
SENS = TASK25 / 'updates/P1/sensitivity'
VECTORS = TASK25 / 'updates/P1/vectors'
OPT = STEP20 / 'optimizer.bin'
G0 = VECTORS / 'P1-baseline01.rank0.grad.f32'
U0 = TASK27 / 'updates/P1_debug_a0/vectors/P1-A0.rank0.update.f32'
LAYOUT_PATH = VECTORS / 'P1-baseline01.rank0.layout.json'
ROLLOUTS_PATH = TASK25 / 'rollouts/P1/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl'
TASK27_PAIRS_PATH = TASK27 / 'manifests/P1_CANDIDATE_PAIRS.jsonl'
TASK25_PAIRS_PATH = TASK25 / 'manifests/TASK25_P1_CANDIDATE_PAIRS.jsonl'
NORMALIZER = 244940
CHUNK = 2_000_000
MAX_GRAD_NORM = 1.0


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def canonical(name: str):
    return name.replace('_fsdp_wrapped_module.', '')


def choose_scratch(required_bytes: int):
    candidates = []
    if os.environ.get('SLURM_TMPDIR'):
        candidates.append(Path(os.environ['SLURM_TMPDIR']))
    candidates.extend([Path('/tmp'), OUT])
    for root in candidates:
        try:
            root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(root).free >= required_bytes:
                p = Path(tempfile.mkdtemp(prefix='task27-p1-dircoef-', dir=str(root)))
                return p
        except OSError:
            continue
    raise RuntimeError(f'no scratch location has {required_bytes} free bytes for temporary FP32 q vectors')


def norm64(path: Path, n: int):
    x = np.memmap(path, dtype=np.float32, mode='r', shape=(n,))
    s = 0.0
    for start in range(0, n, CHUNK):
        a = np.asarray(x[start:start + CHUNK], dtype=np.float64)
        s += float(np.dot(a, a))
    del x
    return math.sqrt(max(s, 0.0))


def build_q_maps(layout, scratch: Path):
    opt = torch.load(OPT, map_location='cpu', mmap=True, weights_only=False)
    groups = opt['param_groups']
    state = opt['state']
    if len(groups) != 2 or len(state) != len(layout):
        raise RuntimeError('optimizer group/state count does not match frozen Task25 layout')
    hyper = []
    for group in groups:
        cfg = {k: group[k] for k in ('lr', 'betas', 'eps', 'weight_decay', 'foreach', 'fused')}
        hyper.append(cfg)
        if (float(cfg['lr']) != 1e-6 or tuple(cfg['betas']) != (0.9, 0.999) or
                float(cfg['eps']) != 1e-8 or float(cfg['weight_decay']) != 0.0 or
                cfg['foreach'] is not False or cfg['fused'] is not False):
            raise RuntimeError(f'Step20 AdamW parameter group differs from frozen configuration: {cfg}')

    n = sum(int(x['numel']) for x in layout)
    size = n * 4
    for p in (G0, U0, S_MERGED / 'hbar_S.f32', S_MERGED / 'hbar_Splus_provisional.f32'):
        if not p.is_file() or p.stat().st_size != size:
            raise RuntimeError(f'vector absent or wrong length: {p}')
    g0 = np.memmap(G0, dtype=np.float32, mode='r', shape=(n,))
    u0 = np.memmap(U0, dtype=np.float32, mode='r', shape=(n,))
    hb = np.memmap(S_MERGED / 'hbar_S.f32', dtype=np.float32, mode='r', shape=(n,))
    hbp = np.memmap(S_MERGED / 'hbar_Splus_provisional.f32', dtype=np.float32, mode='r', shape=(n,))

    qpaths = {key: scratch / f'{key}.f32' for key in ('q_A2_JU_T_u0', 'q_A4_M2_hbarS', 'q_A5_M2_hbarSplus')}
    temps = {key: p.with_suffix('.f32.tmp') for key, p in qpaths.items()}
    handles = {key: p.open('wb') for key, p in temps.items()}
    gnorm2 = unorm2 = 0.0
    offset = 0
    try:
        for item in layout:
            name = canonical(item['name'])
            count = int(item['numel'])
            st = state.get(name)
            if st is None:
                raise RuntimeError(f'missing AdamW state for {name}')
            step = int(float(st['step'].item()))
            if step != 20:
                raise RuntimeError(f'{name}: expected optimizer step 20, got {step}')
            m = st['exp_avg'].detach().cpu().numpy().reshape(-1)
            v = st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
            if m.size != count or v.size != count:
                raise RuntimeError(f'{name}: moment tensor size differs from layout')
            group = groups[0] if name in groups[0]['params'] else groups[1]
            lr = float(group['lr'])
            beta1, beta2 = map(float, group['betas'])
            eps = float(group['eps'])
            step_next = 21
            bc1, bc2 = 1.0 - beta1 ** step_next, 1.0 - beta2 ** step_next
            for start in range(0, count, CHUNK):
                end = min(count, start + CHUNK)
                sl = slice(offset + start, offset + end)
                gg = np.asarray(g0[sl], dtype=np.float64)
                uu = np.asarray(u0[sl], dtype=np.float64)
                mm = np.asarray(m[start:end], dtype=np.float64)
                vv = np.asarray(v[start:end], dtype=np.float64)
                hs = np.asarray(hb[sl], dtype=np.float64)
                hsp = np.asarray(hbp[sl], dtype=np.float64)
                mh = (beta1 * mm + (1.0 - beta1) * gg) / bc1
                vh = (beta2 * vv + (1.0 - beta2) * gg * gg) / bc2
                root = np.sqrt(vh)
                den = root + eps
                m2 = -lr * ((1.0 - beta1) / bc1) / den
                ju = m2 + lr * (((1.0 - beta2) / bc2) * mh * gg /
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
    for key in qpaths:
        os.replace(temps[key], qpaths[key])
        if qpaths[key].stat().st_size != size:
            raise RuntimeError(f'{key}: mapped vector has wrong byte count')
    del g0, u0, hb, hbp, opt
    return qpaths, hyper, math.sqrt(gnorm2), math.sqrt(unorm2), n


def load_task25_module():
    scripts = TASK25 / 'scripts'
    sys.path.insert(0, str(scripts))
    import task25_p1_sensitivity_v3 as sens
    return sens


def main():
    t_start = time.perf_counter()
    job_id = os.environ.get('SLURM_JOB_ID', 'unknown')
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'TASK27_P1_FROZEN_DIRECTIONS.json').exists():
        raise FileExistsError('refusing to overwrite frozen direction artifact')

    sens = load_task25_module()
    task27_pairs = read_jsonl(TASK27_PAIRS_PATH)
    task25_pairs = read_jsonl(TASK25_PAIRS_PATH)
    if len(task27_pairs) != 22 or len(task25_pairs) != 22:
        raise RuntimeError('expected the frozen 22 P1 candidate pairs')
    pair_ids = [str(x['pair_id']) for x in task27_pairs]
    if len(set(pair_ids)) != 22 or pair_ids != [str(x['pair_id']) for x in task25_pairs]:
        raise RuntimeError('Task27 and Task25 frozen pair ordering differs')

    rollouts = read_jsonl(ROLLOUTS_PATH)
    if len(rollouts) != 256 or len({str(x['request_id']) for x in rollouts}) != 256:
        raise RuntimeError('frozen P1 rollout input must contain 256 unique requests')
    rollouts_by_id = {str(x['request_id']): x for x in rollouts}
    with (SENS / 'TASK25_P1_SENSITIVITY.csv').open('r', encoding='utf-8', newline='') as f:
        sensitivity = {str(r['pair_id']): r for r in csv.DictReader(f)}
    if set(sensitivity) != set(pair_ids):
        raise RuntimeError('frozen Task25 gain coefficients do not cover the P1 pair manifest exactly')
    sens_summary = read_json(SENS / 'TASK25_P1_SENSITIVITY_SUMMARY.json')
    focal_ids = set(map(str, sens_summary['focal_question_ids']))
    if sens_summary.get('retention_data_read') is not False:
        raise RuntimeError('Task25 sensitivity source indicates retention data was read')
    for pair in task27_pairs:
        if pair['request_a'] not in rollouts_by_id or pair['request_b'] not in rollouts_by_id:
            raise RuntimeError(f"{pair['pair_id']}: pair member missing from frozen P1 rollouts")
    sys.path.insert(0, str(TASK27 / 'solver'))
    from task27_formal_solver import Pair as SolverPair, validate_pairs, build_arm_directions, freeze_common_weights, make_branch_plan, svd_nullspace
    if not (TASK19_SCRIPTS / 'task19_fp32_eval.py').is_file():
        raise FileNotFoundError(TASK19_SCRIPTS / 'task19_fp32_eval.py')
    sys.path.insert(0, str(TASK19_SCRIPTS))
    from task19_fp32_eval import configure_fp32, load_model
    solver_pairs = [SolverPair(str(p['pair_id']), str(p['request_a']), str(p['request_b']),
                       str(p['question_id']), int(p['reward_class']),
                       float(p.get('advantage', p.get('advantage_a')))) for p in task27_pairs]
    pair_validation = validate_pairs(solver_pairs, rollouts_by_id, focal_ids)
    if pair_validation['pair_count'] != 22 or pair_validation['unique_rollouts'] != 44:
        raise RuntimeError('candidate pair validation did not match frozen 22 non-overlapping pairs')

    layout_payload = read_json(LAYOUT_PATH)
    layout = layout_payload['parameters']
    n_total = sum(int(x['numel']) for x in layout)
    if n_total != 4_022_468_096:
        raise RuntimeError(f'unexpected canonical parameter count {n_total}')
    assets = read_json(TASK27 / 'manifests/TASK27_P1_FROZEN_ASSETS.json')
    reference_radius = float(assets['conservative_reference_rollout_weight_l2_radius'])
    alpha = float(assets['alpha'])
    if not math.isclose(alpha, 0.5, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError('frozen rollout weight box cap differs from alpha=0.5')
    s_summary = read_json(S_MERGED / 'TASK27_P1_S_GRADIENT_SUMMARY.json')
    if s_summary.get('status') != 'COMPLETE_PREDICTED_ACTIVE_SET_A0_FROM_SHARDS' or s_summary.get('probe_count') != 19:
        raise RuntimeError('merged S anchor asset is not complete')
    if s_summary.get('target_rows_opened') != 0 or s_summary.get('target_labels_read') is not False:
        raise RuntimeError('S gradient summary reports Target access')
    if os.environ.get('TASK27_DIRECTION_CPU_PREFLIGHT') == '1':
        required_files = [OPT, G0, U0, LAYOUT_PATH, ROLLOUTS_PATH, TASK27_PAIRS_PATH,
                          TASK25_PAIRS_PATH, SENS / 'TASK25_P1_SENSITIVITY.csv',
                          S_MERGED / 'hbar_S.f32', S_MERGED / 'hbar_Splus_provisional.f32']
        missing = [str(p) for p in required_files if not p.is_file()]
        if missing:
            raise FileNotFoundError(missing)
        print(json.dumps({'status': 'CPU_PREFLIGHT_PASS', 'pair_validation': pair_validation,
                          'pair_count': len(pair_ids), 'rollout_count': len(rollouts),
                          'parameter_numel': n_total, 'reference_radius': reference_radius,
                          'anchor_count': s_summary['probe_count'], 'target_rows_opened': 0,
                          'target_labels_read': False}, indent=2), flush=True)
        return

    required = 58_000_000_000
    scratch = choose_scratch(required)
    print(json.dumps({'event': 'DIRECTION_COEFFICIENTS_START', 'job_id': job_id,
                      'source_version': 'task27-p1-directions-from-frozen-S-v1',
                      'scratch_dir': str(scratch), 'scratch_free_bytes': shutil.disk_usage(scratch).free,
                      'pair_count': 22, 'rollout_count': 256, 'anchor_count': 19,
                      'target_rows_opened': 0, 'target_labels_read': False}), flush=True)
    try:
        t_map = time.perf_counter()
        qpaths, hyper, gnorm, unorm, _ = build_q_maps(layout, scratch)
        eta_m0 = unorm / gnorm
        map_seconds = time.perf_counter() - t_map

        sys.path.insert(0, str(TASK27 / 'solver'))
        normalizer = int(sens_summary['normalizer_tokens'])
        if normalizer != NORMALIZER:
            raise RuntimeError('Task25 common valid-token normalizer differs from frozen P1 value')
        torch.cuda.set_device(0)
        configure_fp32(torch)
        model = load_model(STEP20, torch, torch.device('cuda:0'))
        checkpoint_layers = sens.enable_layer_checkpointing(model, torch)
        rows_by_id = rollouts_by_id

        coefficients = {"c_batch": [], "c_focal": [], "c_A2": [], "c_A3": [], "c_A4": [], "c_A5": []}
        for p in task27_pairs:
            r = sensitivity[str(p['pair_id'])]
            coefficients['c_batch'].append(float(r['c_batch']))
            coefficients['c_focal'].append(float(r['c_focal']))

        passes = [
            ('c_A2', qpaths['q_A2_JU_T_u0'], 1.0, 'D^T J_U^T u0'),
            ('c_A3', S_MERGED / 'hbar_S.f32', -eta_m0, 'D^T P_M0^T hbar_S; P_M0=-eta I'),
            ('c_A4', qpaths['q_A4_M2_hbarS'], 1.0, 'D^T P_M2^T hbar_S'),
            ('c_A5', qpaths['q_A5_M2_hbarSplus'], 1.0, 'D^T P_M2^T hbar_Splus; denominator=19'),
        ]
        scoring_reports = {}
        t_score_all = time.perf_counter()
        for label, qpath, scale, definition in passes:
            score_path = OUT / f'{label}_by_pair.json'
            if score_path.exists():
                saved = read_json(score_path)
                if saved.get('pair_ids') != pair_ids:
                    raise RuntimeError(f'{label}: cached coefficient pair ordering differs')
                vals = [float(saved['coefficients'][pid]) for pid in pair_ids]
                coefficients[label] = vals
                scoring_reports[label] = saved['measurement']
                continue
            t_score = time.perf_counter()
            score_rows = sens.candidate_scores(model, task27_pairs, rows_by_id, qpath,
                                layout, n_total, normalizer, torch, save_pair_path=None)
            by_id = {str(x['pair_id']): float(x['adamw_aware_score']) * scale for x in score_rows}
            if set(by_id) != set(pair_ids):
                raise RuntimeError(f'{label}: scorer omitted candidate pairs')
            vals = [by_id[pid] for pid in pair_ids]
            payload = {'status': 'COMPLETE', 'coefficient': label, 'definition': definition,
                       'pair_ids': pair_ids, 'coefficients': by_id,
                       'projection_scale': scale, 'runtime_seconds': time.perf_counter() - t_score,
                       'precision': 'FP32 candidate gradients and q vectors; FP64 dot accumulation',
                       'target_rows_opened': 0, 'target_labels_read': False}
            atomic_json(score_path, payload)
            coefficients[label] = vals
            scoring_reports[label] = {'runtime_seconds': payload['runtime_seconds'], 'definition': definition}
            print(json.dumps({'event': 'DIRECTION_COEFFICIENT_PASS_COMPLETE', 'coefficient': label,
                              'seconds': payload['runtime_seconds'], 'pair_count': len(vals)}), flush=True)

        del model
        torch.cuda.empty_cache()
        if any(len(v) != 22 or not np.isfinite(v).all() for v in coefficients.values()):
            raise RuntimeError('direction coefficient vector is incomplete or nonfinite')

        incidence_rollouts = [str(r['request_id']) for r in rollouts]
        index = {rid: i for i, rid in enumerate(incidence_rollouts)}
        H = np.zeros((len(incidence_rollouts), len(task27_pairs)), dtype=np.float64)
        for j, p in enumerate(task27_pairs):
            H[index[str(p['request_a'])], j] = 1.0
            H[index[str(p['request_b'])], j] = -1.0
        A = np.vstack([coefficients['c_batch'], coefficients['c_focal']]).astype(np.float64)
        directions, direction_report = build_arm_directions(
            coefficients['c_batch'], coefficients['c_focal'], coefficients['c_A2'],
            coefficients['c_A3'], coefficients['c_A4'], coefficients['c_A5'], batch_index=1)
        basis, _ = svd_nullspace(A)
        seed = 2027001
        rng = np.random.default_rng(seed)
        z_raw = None
        z_projected = None
        for _ in range(8):
            candidate = rng.standard_normal(22)
            projected = basis @ (basis.T @ candidate) if basis.shape[1] else np.zeros(22, dtype=np.float64)
            if np.linalg.norm(projected) > 1e-12:
                z_raw, z_projected = candidate, projected
                break
        if z_raw is None:
            raise RuntimeError('frozen A1 random projection is degenerate')

        statuses = direction_report.get('direction_status', {})
        all_directions_feasible = (set(directions) == {f'A{i}' for i in range(1, 6)} and
            all(v is not None for v in directions.values()) and
            all(statuses.get(k, {}).get('status') == 'FEASIBLE' for k in (f'A{i}' for i in range(1, 6))))
        radius_report = None
        branch_plan = None
        weight_map = None
        delta_map = None
        if all_directions_feasible:
            weight_map, delta_map, radius_report = freeze_common_weights(
                solver_pairs, incidence_rollouts, directions, reference_radius, alpha)
            branch_plan = make_branch_plan('P1', incidence_rollouts, solver_pairs, weight_map)
            # Recheck both equal-gain constraints in the frozen pair coordinate system.
            for arm, e in directions.items():
                residual = A @ ((radius_report['common_radius'] / math.sqrt(2.0)) * np.asarray(e, dtype=np.float64))
                if not np.isfinite(residual).all():
                    raise RuntimeError(f'{arm}: nonfinite equal-gain residual')
        else:
            radius_report = {'status': 'INFEASIBLE_DIRECTION_SET', 'reference_radius': reference_radius,
                             'reason': 'one or more frozen objective projections are degenerate or invalid-sign'}

        matrix_rows = []
        for name, vec in coefficients.items():
            row = {'coefficient': name}
            row.update({pid: float(x) for pid, x in zip(pair_ids, vec)})
            matrix_rows.append(row)
        write_csv(OUT / 'TASK27_P1_DIRECTION_COEFFICIENTS.csv', matrix_rows)
        A_rows = []
        for name in ('c_batch', 'c_focal'):
            A_rows.append({'constraint': name, **{pid: float(x) for pid, x in zip(pair_ids, coefficients[name])}})
        write_csv(OUT / 'TASK27_P1_CONSTRAINT_MATRIX_A.csv', A_rows)
        H_rows = []
        for i, rid in enumerate(incidence_rollouts):
            H_rows.append({'request_id': rid, **{pid: float(x) for pid, x in zip(pair_ids, H[i].tolist())}})
        write_csv(OUT / 'TASK27_P1_PAIR_INCIDENCE_MATRIX_H.csv', H_rows)
        with (OUT / 'TASK27_P1_CANDIDATE_PAIRS_FROZEN.jsonl').open('w', encoding='utf-8', newline='\n') as f:
            for row in task27_pairs:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        if branch_plan is not None:
            with (OUT / 'TASK27_P1_FROZEN_BRANCH_PLAN.jsonl').open('w', encoding='utf-8', newline='\n') as f:
                for row in branch_plan:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        frozen = {
            'status': 'FROZEN_PRE_UPDATE_DIRECTIONS' if all_directions_feasible else 'DIRECTION_SET_INFEASIBLE',
            'source_version': 'task27-p1-directions-from-frozen-S-v1', 'batch_id': 'P1',
            'model': 'Qwen3-4B-Base', 'starting_checkpoint': str(STEP20), 'next_step': 21,
            'candidate_pair_count': 22, 'positive_pairs': sum(int(x['reward_class']) == 1 for x in task27_pairs),
            'negative_pairs': sum(int(x['reward_class']) == 0 for x in task27_pairs),
            'rollout_count': 256, 'anchor_count': 19,
            'anchor_ids': list(s_summary['question_ids']),
            'predicted_active_anchor_ids': [str(x['question_id']) for x in s_summary['scalar_rows'] if x['predicted_active']],
            'predicted_active_anchor_count': int(s_summary['active_anchor_count_predicted']),
            'measured_active_anchor_count_diagnostic_only': int(s_summary['active_anchor_count_measured']),
            'predicted_measured_active_agreement_diagnostic_only': int(s_summary['predicted_measured_active_agreement']),
            'active_set_definition': '1[h_q^T u0 > 0] using the actual Task27 P1-A0 Step20-to-Step21 update; measured S NLL is diagnostic only',
            'constraint_matrix_A': A.tolist(), 'pair_incidence_matrix_H_shape': list(H.shape),
            'pair_incidence_matrix_H_definition': 'H[row=request_id, column=pair_id] has +1 at request_a, -1 at request_b, 0 otherwise',
            'candidate_pair_order': pair_ids, 'candidate_rollout_order': incidence_rollouts,
            'coefficients': {k: [float(x) for x in v] for k, v in coefficients.items()},
            'coefficient_definitions': {
                'c_batch': 'Task25 frozen P1 AdamW-aware Batch gain coefficients, reused without refitting',
                'c_focal': 'Task25 frozen P1 AdamW-aware Focal gain coefficients, reused without refitting',
                'c_A2': 'D^T J_U^T u0; u0 is the actual Task27 P1-A0 update',
                'c_A3': 'D^T P_M0^T hbar_S; P_M0=-eta I, eta=||u0||/||g0||',
                'c_A4': 'D^T P_M2^T hbar_S; deployed Task26 M2 diagonal map, not full J_U',
                'c_A5': 'D^T P_M2^T hbar_Splus; denominator remains all 19 S anchors'},
            'M0_effective_scale_eta': eta_m0,
            'M2_definition': 'm2=-lr*((1-beta1)/(1-beta1^21))/(sqrt(vhat)+eps), vhat=(beta2*v+(1-beta2)*g0^2)/(1-beta2^21)',
            'J_U_definition': 'diagonal derivative of actual Step21 AdamW update with respect to g0, including first- and second-moment terms; weight_decay=0, clipping inactive',
            'optimizer_state': {'global_step': 20, 'next_step': 21, 'param_groups': hyper,
                                'baseline_gradient_norm': gnorm, 'actual_A0_update_norm': unorm,
                                'max_grad_norm': MAX_GRAD_NORM, 'clipping_active': False},
            'coefficient_scoring': scoring_reports,
            'constraint_report': direction_report, 'random_seed_A1': seed,
            'random_vector_A1': None if z_raw is None else z_raw.tolist(),
            'projected_direction_A1_raw': None if z_projected is None else z_projected.tolist(),
            'normalized_directions': {k: np.asarray(v).tolist() for k, v in directions.items() if v is not None},
            'direction_status': statuses, 'reference_radius': reference_radius,
            'radius_report': radius_report,
            'finite_step_gain_gate': 'NOT_RUN; directions and pre-update common radius only',
            'actual_rollout_weights': weight_map, 'actual_rollout_weight_deltas': delta_map,
            'target_rows_opened': 0, 'target_gradients_read': False,
            'target_activation_masks_read': False, 'target_labels_read': False,
            'target_collateral_read': False,
            'timing_seconds': {'q_map_construction': map_seconds, 'pair_coefficient_scoring': time.perf_counter() - t_score_all,
                               'total': time.perf_counter() - t_start},
            'job_id': job_id, 'scratch_path': str(scratch),
            'pair_validation': pair_validation,
        }
        atomic_json(OUT / 'TASK27_P1_FROZEN_DIRECTIONS.json', frozen)
        atomic_json(OUT / 'TASK27_P1_DIRECTIONS_WORKER_SUMMARY.json', {
            'status': frozen['status'], 'job_id': job_id, 'timing_seconds': frozen['timing_seconds'],
            'optimizer_state': frozen['optimizer_state'], 'scratch_path': str(scratch),
            'target_rows_opened': 0, 'target_gradients_read': False,
            'target_activation_masks_read': False, 'target_labels_read': False,
            'direction_status': statuses, 'constraint_rank': direction_report.get('constraint', {}).get('rank'),
            'nullspace_dimension': direction_report.get('constraint', {}).get('nullspace_dimension'),
            'radius_report': radius_report})
        print(json.dumps({'event': 'TASK27_P1_DIRECTIONS_FROZEN', 'status': frozen['status'],
                          'common_radius': radius_report.get('common_radius'),
                          'nullspace_dimension': direction_report.get('constraint', {}).get('nullspace_dimension'),
                          'output_dir': str(OUT), 'target_rows_opened': 0}, indent=2), flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == '__main__':
    main()
