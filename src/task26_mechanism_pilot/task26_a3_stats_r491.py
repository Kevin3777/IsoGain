#!/usr/bin/env python3
"""Task26-R4.9 A3 held-out-question extrapolation, using only S predictors."""
from __future__ import annotations
import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np

BATCHES = [f'P{i}' for i in range(1, 9)]
TARGETS = ('signed', 'one_sided')

EXPLICIT_DIRECT_SIGNED = [
    ('direct:s_du_euc_raw', 's_{d}_du_euc_raw', 'native'),
    ('direct:s_du_euc_norm', 's_{d}_du_euc_norm', 'native'),
    ('direct:s_du_precond_only', 's_{d}_du_precond_only', 'native'),
    ('direct:s_du_full_J', 's_{d}_du_full_J', 'native'),
    ('direct:s_du_finite', 's_{d}_du_finite', 'native'),
]

EXPLICIT_DIRECT_ONE = [
    ('direct:active_set_du_euc_raw', 'active_set_{d}_du_euc_raw', 'native'),
    ('direct:active_set_du_euc_norm', 'active_set_{d}_du_euc_norm', 'native'),
    ('direct:unweighted_mean_du_precond_only', 's_{d}_du_precond_only', 'native'),
    ('direct:active_set_du_precond_only', 'active_set_{d}_du_precond_only', 'native'),
    ('direct:active_set_du_full_J', 'active_set_{d}_du_full_J', 'native'),
    ('direct:active_set_du_finite', 'active_set_{d}_du_finite', 'native'),
    ('direct:finite_hinge', 'finite_hinge_{d}', 'native'),
    ('direct:finite_hinge_m3', 'finite_hinge_m3_{d}', 'native'),
    ('direct:finite_hinge_m4', 'finite_hinge_m4_{d}', 'native'),
]

EXPLICIT_CURVATURE = [
    ('empirical_proxy:d_diag_fullJ_actualU0', 'd_diag_fullJ_actualU0_{d}', 'rms'),
    ('empirical_proxy:d_diag_fullJ_predU0', 'd_diag_fullJ_predU0_{d}', 'rms'),
    ('empirical_proxy:d_diag_finite', 'd_diag_finite_{d}', 'rms'),
    ('empirical_proxy:d_projected_full_predU0', 'd_projected_full_predU0_{d}', 'rms'),
    ('empirical_proxy:d_projected_full_actualU0', 'd_projected_full_actualU0_{d}', 'rms'),
]

ODD_CURVATURE_KEYS = {k for k, _, _ in EXPLICIT_CURVATURE}
NON_ODD_CURVATURE_REASONS = {}


def parse_bool(val, field_name='unknown'):
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ('', 'na', 'none', 'null'):
        return None
    if s in ('true', '1', 'yes', 't', 'y'):
        return True
    if s in ('false', '0', 'no', 'f', 'n'):
        return False
    raise ValueError(f'Invalid CSV bool value for {field_name}: {val!r}')


def read_csv(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('status\nNOT_MEASURED\n', encoding='utf-8')
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def validate_splits(obj):
    qs = obj['question_sets']
    exp = set(qs['Expanded'])
    core = set(qs['Core'])
    if len(exp) != 34 or len(core) != 4 or (exp & core):
        raise RuntimeError('frozen QID sets fail 34/4 disjoint check')
    if len(obj['splits']) != 100:
        raise RuntimeError('expected exactly 100 frozen random splits')
    seeds = [int(x['seed']) for x in obj['splits']]
    if seeds != list(range(2026122900, 2026123000)):
        raise RuntimeError('unexpected split seed sequence')
    for s in obj['splits']:
        S = set(s['S'])
        T = set(s['T'])
        if len(S) != 19 or len(T) != 19 or (S & T) or (S | T) != (exp | core):
            raise RuntimeError(f"bad random split {s['seed']}")
        for k in ('4', '8', '16', '19'):
            a = s['nested_anchor_sizes'][k]
            if len(a) != int(k) or not (set(a) <= S):
                raise RuntimeError(f"bad nested S size {s['seed']}:{k}")
    structural = {str(s['name']): s for s in obj['structural']}
    expected = {'Expanded34_to_Core4': (exp, core), 'Core4_to_Expanded34': (core, exp)}
    if set(structural) != set(expected):
        raise RuntimeError('structural splits must contain the two frozen Expanded/Core directions')
    for name, (expected_s, expected_t) in expected.items():
        s = structural[name]
        S = set(s['S'])
        T = set(s['T'])
        if S != expected_s or T != expected_t or (S & T) or (S | T) != (exp | core):
            raise RuntimeError(f'bad structural split: {name}')
    return {
        'random_splits': 100,
        'structural_splits': 2,
        'nested_sizes': [4, 8, 16, 19],
        'expanded_qids': 34,
        'core_qids': 4,
        'labels_or_gradients_used_to_construct_splits': False,
    }


def _mat_path(pred_dir, b):
    p = Path(pred_dir)
    for c in (p / f'TASK26_{b}_PER_QUESTION_SCORE_MATRIX.csv', p / f'TASK26_{b}_THETA0_EARLY_PER_QUESTION_SCORE_MATRIX.csv'):
        if c.is_file():
            return c
    return None


def _dir_path(result_dir, b):
    p = Path(result_dir)
    for c in (p / f'TASK26_CANDIDATE_DIRECTION_SCORES_{b}.csv', p / f'TASK26_{b}_CANDIDATE_DIRECTION_SCORES_EARLY.csv'):
        if c.is_file():
            return c
    return None


def _opt_check_path(result_dir, b):
    p = Path(result_dir)
    for c in (p / f'TASK26_OPTIMIZER_MAPPING_CHECK_{b}.csv', p / f'TASK26_{b}_OPTIMIZER_MAPPING_CHECK_EARLY.csv'):
        if c.is_file():
            return c
    return None


def _weighted_training_controls(task25, b, d):
    base = Path(task25) / 'updates' / b
    freeze_p = base / f'TASK25_{b}_DIRECTION_FREEZE.json'
    sens_p = base / 'sensitivity' / f'TASK25_{b}_SENSITIVITY.csv'
    out = {}
    if not (freeze_p.is_file() and sens_p.is_file()):
        return out
    fr = json.loads(freeze_p.read_text(encoding='utf-8'))
    cls = 1 if d == 'positive' else 0
    con = next((x for x in fr.get('constraint_checks', []) if int(x['reward_class']) == cls), None)
    if con is None:
        return out
    deltas = {str(k): float(v) for k, v in con.get('delta_by_pair', {}).items()}
    sgn = float(con.get('sign', 1.0))
    len_diff = 0.0
    trunc_diff = 0.0
    for r in read_csv(sens_p):
        pid = str(r.get('pair_id', ''))
        if pid not in deltas:
            continue
        w = deltas[pid] * sgn
        la = float(r.get('length_A', 0.0))
        lb = float(r.get('length_B', 0.0))
        ta = float(bool(parse_bool(r.get('truncated_A', 0), 'truncated_A')))
        tb = float(bool(parse_bool(r.get('truncated_B', 0), 'truncated_B')))
        len_diff += w * (la - lb)
        trunc_diff += w * (ta - tb)
    out['weighted_length_diff'] = len_diff
    out['weighted_truncation_diff'] = trunc_diff
    return out


def _row_feature_maps(d, target, state_prefix=''):
    direct_tmpl = EXPLICIT_DIRECT_SIGNED if target == 'signed' else EXPLICIT_DIRECT_ONE
    singles = []
    for key, tmpl, mode in direct_tmpl:
        singles.append((key, state_prefix + tmpl.format(d=d), mode))
    for key, tmpl, mode in EXPLICIT_CURVATURE:
        singles.append((key, state_prefix + tmpl.format(d=d), mode))
    anchor_col = state_prefix + (f's_{d}_du_full_J' if target == 'signed' else f'active_set_{d}_du_full_J')
    diag_col = state_prefix + f'd_diag_finite_{d}'
    return singles, anchor_col, diag_col


def _merge_dir_and_opt(dir_summary, opt_summary, b, d):
    drow = next((x for x in dir_summary if str(x.get('batch_id', b)) == b and str(x.get('direction')) == d), None)
    orow = next((x for x in opt_summary if str(x.get('batch_id', b)) == b and str(x.get('direction')) == d), None)
    merged = {}
    if drow:
        merged.update(drow)
    if orow:
        for k, v in orow.items():
            if k not in merged or merged[k] in ('', None):
                merged[k] = v
    return merged


def _summary_rows(matrix, dir_summary, opt_summary, split_qids, d, target, batch, task25, state_prefix='', missing_log=None):
    byq = {str(r['question_id']): r for r in matrix if str(r.get('direction')) == d}
    if not (set(split_qids) <= set(byq)):
        raise RuntimeError(f'{batch}/{d}: frozen S missing from matrix')
    singles, anchor_col, diag_col = _row_feature_maps(d, target, state_prefix=state_prefix)
    vals = {}
    for key, col, mode in singles:
        if all(col in byq[q] and byq[q][col] not in ('', None) for q in split_qids):
            vals[key] = float(np.mean([float(byq[q][col]) for q in split_qids]))
        elif missing_log is not None:
            missing_log.append({'batch_id': batch, 'direction': d, 'state_prefix': state_prefix or 'theta0', 'candidate_key': key, 'column_or_source': col, 'reason': 'missing_or_empty_in_matrix'})
    if all('response_tokens' in byq[q] and byq[q]['response_tokens'] not in ('', None) for q in split_qids):
        vals['nuisance:response_tokens'] = float(np.mean([float(byq[q]['response_tokens']) for q in split_qids]))
    if all(anchor_col in byq[q] and byq[q][anchor_col] not in ('', None) for q in split_qids):
        vals['anchor_first_order'] = float(np.mean([float(byq[q][anchor_col]) for q in split_qids]))
    if all(diag_col in byq[q] and byq[q][diag_col] not in ('', None) for q in split_qids):
        vals['diag_finite'] = float(np.mean([float(byq[q][diag_col]) for q in split_qids]))

    merged_dir = _merge_dir_and_opt(dir_summary, opt_summary, batch, d)
    ctrl_keys = (
        'v20_quadratic_raw', 'pred_norm_sq_finite', 'pred_norm_sq_linear_Ug0', 'pred_norm_sq_linear_actual_u0',
        'Dg_norm', 'g0_norm', 'u0_pred_norm', 'u0_actual_norm', 'finite_Du_norm',
        'gradient_norm_A_raw', 'gradient_norm_B_raw', 'update_norm_difference_A_minus_B',
        'gradient_clip_scale_A', 'gradient_clip_scale_B'
    )
    for key in ctrl_keys:
        if key in merged_dir and merged_dir[key] not in ('', None):
            vals[f'control:{key}'] = float(merged_dir[key])
        elif missing_log is not None and key == 'v20_quadratic_raw':
            missing_log.append({'batch_id': batch, 'direction': d, 'state_prefix': state_prefix or 'theta0', 'candidate_key': 'v20', 'column_or_source': key, 'reason': 'missing_in_dir_and_opt_check'})

    if 'control:gradient_norm_A_raw' in vals and 'control:gradient_norm_B_raw' in vals:
        vals['control:gradient_norm_diff_A_minus_B'] = vals['control:gradient_norm_A_raw'] - vals['control:gradient_norm_B_raw']
    vals.update({f'control:{k}': float(v) for k, v in _weighted_training_controls(task25, batch, d).items()})

    specs = []
    for key, _, mode in singles:
        if key in vals:
            if target == 'signed' and key in NON_ODD_CURVATURE_REASONS:
                continue
            specs.append((key, [key], mode, 'direct_nll' if mode == 'native' else 'empirical_curvature_proxy'))
    vals['zero_predictor'] = 0.0
    specs.append(('zero_predictor', ['zero_predictor'], 'native', 'baseline'))
    if 'control:v20_quadratic_raw' in vals:
        specs.append(('v20', ['control:v20_quadratic_raw'], 'rms', 'optimizer_v20'))
    for opt_k, opt_cls in (
        ('pred_norm_sq_finite', 'optimizer_only'),
        ('pred_norm_sq_linear_Ug0', 'optimizer_only'),
        ('pred_norm_sq_linear_actual_u0', 'optimizer_only_post_hoc'),
        ('update_norm_difference_A_minus_B', 'optimizer_only'),
    ):
        if f'control:{opt_k}' in vals:
            specs.append((f'optimizer:{opt_k}', [f'control:{opt_k}'], 'rms', opt_cls))
    if 'control:v20_quadratic_raw' in vals and 'anchor_first_order' in vals:
        specs.append(('v20_plus_anchor_first_order', ['control:v20_quadratic_raw', 'anchor_first_order'], 'rms', 'combined'))
    if 'control:v20_quadratic_raw' in vals and 'diag_finite' in vals:
        specs.append(('v20_plus_diag', ['control:v20_quadratic_raw', 'diag_finite'], 'rms', 'combined'))

    if target == 'signed':
        nuisance = [f'control:{k}' for k in ('gradient_norm_diff_A_minus_B', 'update_norm_difference_A_minus_B', 'weighted_length_diff', 'weighted_truncation_diff') if f'control:{k}' in vals]
    else:
        nuisance = [f'control:{k}' for k in ('gradient_norm_A_raw', 'gradient_norm_B_raw', 'update_norm_difference_A_minus_B', 'weighted_length_diff', 'weighted_truncation_diff') if f'control:{k}' in vals]
        if 'nuisance:response_tokens' in vals:
            nuisance.append('nuisance:response_tokens')
    if nuisance:
        specs.append(('nuisance_only', nuisance, 'rms', 'nuisance'))
    return vals, specs


def _fit_nonnegative(X, y, scale_mode):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    scales = np.ones(X.shape[1], dtype=np.float64)
    if scale_mode == 'rms':
        scales = np.sqrt(np.mean(X * X, axis=0))
        scales = np.where(scales > 1e-30, scales, 1.0)
    Z = X / scales
    beta = np.zeros(Z.shape[1], dtype=np.float64)
    norm = np.sum(Z * Z, axis=0)
    for _ in range(2000):
        old = beta.copy()
        for j in range(len(beta)):
            if norm[j] <= 1e-30:
                beta[j] = 0.0
                continue
            residual = y - Z @ beta + Z[:, j] * beta[j]
            beta[j] = max(0.0, float(Z[:, j] @ residual) / norm[j])
        if np.max(np.abs(beta - old)) < 1e-12:
            break
    bu = np.linalg.lstsq(Z, y, rcond=None)[0] if np.linalg.matrix_rank(Z) > 0 else np.zeros(Z.shape[1])
    return scales, beta, bu


def _rank_average(x):
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def _corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return None
    xc = x - x.mean()
    yc = y - y.mean()
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(xc @ yc / den) if den > 1e-300 else None


def _metrics(pred, actual, tol=1e-12):
    p = np.asarray(pred, dtype=np.float64)
    y = np.asarray(actual, dtype=np.float64)
    ties = (np.abs(p) <= tol) | (np.abs(y) <= tol)
    sign = np.where(ties, 0.5, (np.sign(p) == np.sign(y)).astype(float))
    den = float(np.linalg.norm(p) * np.linalg.norm(y))
    cos = float(p @ y / den) if den > 1e-300 else None
    return {
        'n_pair_directions': len(p),
        'mae': float(np.mean(np.abs(p - y))),
        'rmse': float(np.sqrt(np.mean((p - y) ** 2))),
        'direction_accuracy_ties_half': float(np.mean(sign)),
        'prediction_ties': int((np.abs(p) <= tol).sum()),
        'target_ties': int((np.abs(y) <= tol).sum()),
        'uncentered_cosine': cos,
        'pearson': _corr(p, y),
        'spearman': _corr(_rank_average(p), _rank_average(y)),
        'tie_tolerance_abs': tol,
    }


def run_ab_swap_test(matrices, dir_summaries, opt_summaries, labelmap, S, t25, batches):
    """Swap A/B inputs and odd controls; verify pred_fixed_coef(B,A) == -pred(A,B)."""
    def _build_records(mats, dsums, osums, lmap, swap_controls=False):
        rec = []
        for b in batches:
            for d in ('positive', 'negative'):
                vals, specs = _summary_rows(mats[b], dsums[b], osums[b], S, d, 'signed', b, t25)
                if swap_controls:
                    for k in ('control:weighted_length_diff', 'control:weighted_truncation_diff'):
                        if k in vals:
                            vals[k] = -vals[k]
                yS = [lmap[(b, d, q)]['signed'] for q in S]
                rec.append({'batch_id': b, 'direction': d, 'x': vals, 'specs': specs, 'yS_mean': float(np.mean(yS))})
        return rec

    orig_rec = _build_records(matrices, dir_summaries, opt_summaries, labelmap, swap_controls=False)
    swapped_mats, swapped_dsums, swapped_osums = {}, {}, {}
    for b in batches:
        sm = []
        for row in matrices[b]:
            nr = dict(row)
            for k, v in list(nr.items()):
                if (
                    k.startswith('s_') or k.startswith('theta1_s_')
                    or k.startswith('d_diag_') or k.startswith('theta1_d_diag_')
                    or k.startswith('d_projected_') or k.startswith('theta1_d_projected_')
                ):
                    if v not in ('', None):
                        nr[k] = str(-float(v))
            sm.append(nr)
        swapped_mats[b] = sm
        for src, dst in ((dir_summaries[b], swapped_dsums), (opt_summaries[b], swapped_osums)):
            sd = []
            for row in src:
                nr = dict(row)
                if 'gradient_norm_A_raw' in nr and 'gradient_norm_B_raw' in nr:
                    nr['gradient_norm_A_raw'], nr['gradient_norm_B_raw'] = nr['gradient_norm_B_raw'], nr['gradient_norm_A_raw']

                for odd_k in ('v20_quadratic_raw', 'pred_norm_sq_finite', 'pred_norm_sq_linear_Ug0', 'pred_norm_sq_linear_actual_u0', 'update_norm_difference_A_minus_B'):
                    if odd_k in nr and nr[odd_k] not in ('', None):
                        nr[odd_k] = str(-float(nr[odd_k]))
                sd.append(nr)
            dst[b] = sd
    swapped_lmap = {k: {'signed': -v['signed'], 'one_sided': v['one_sided']} for k, v in labelmap.items()}
    swap_rec = _build_records(swapped_mats, swapped_dsums, swapped_osums, swapped_lmap, swap_controls=True)

    common_pnames = [s[0] for s in orig_rec[0]['specs'] if all(any(sp[0] == s[0] for sp in r['specs']) for r in orig_rec)]
    report = {}
    max_err = 0.0
    for pname in common_pnames:
        errs = []
        for r_orig, r_swap in zip(orig_rec, swap_rec):
            train = [x for x in orig_rec if x['batch_id'] != r_orig['batch_id']]
            spec = next(s for s in r_orig['specs'] if s[0] == pname)
            cols = [c for c in spec[1] if all(c in t['x'] for t in orig_rec)]
            if not cols:
                continue
            mode = spec[2]
            X_tr = [[t['x'][c] for c in cols] for t in train]
            y_tr = [t['yS_mean'] for t in train]
            scales, beta, _ = _fit_nonnegative(X_tr, y_tr, mode)
            x_te_orig = np.array([r_orig['x'][c] for c in cols], dtype=np.float64) / scales
            x_te_swap = np.array([r_swap['x'][c] for c in cols], dtype=np.float64) / scales
            pred_orig = float(x_te_orig @ beta)
            pred_swap = float(x_te_swap @ beta)
            errs.append(abs(pred_orig + pred_swap))
        m = max(errs) if errs else 0.0
        max_err = max(max_err, m)
        report[pname] = {'max_abs_sum_err': m, 'passed': m <= 1e-9}
    # Production formula algebraic unit test (fixed baseline u0, swap gA <-> gB)
    rng = np.random.default_rng(20261210)
    dim = 64
    u0_actual = rng.normal(size=dim)
    u0_pred = rng.normal(size=dim)
    h = rng.normal(size=dim)
    h2 = h * h
    jfull = rng.uniform(0.1, 2.0, size=dim)
    jpre = rng.uniform(0.1, 2.0, size=dim)
    vv = rng.uniform(0.1, 2.0, size=dim)
    gA = rng.normal(size=dim)
    gB = rng.normal(size=dim)

    def _eval_formula(ga, gb):
        dd = ga - gb
        full = jfull * dd
        ua_hat = u0_pred + 0.5 * full
        ub_hat = u0_pred - 0.5 * full
        s_full = float(np.dot(h, full))
        a_pred = float(np.dot(h, u0_pred))
        a_act = float(np.dot(h, u0_actual))
        return {
            'd_diag_fullJ_actualU0': float(np.dot(h2, u0_actual * full)),
            'd_diag_fullJ_predU0': float(np.dot(h2, u0_pred * full)),
            'd_projected_full_predU0': a_pred * s_full,
            'd_projected_full_actualU0': a_act * s_full,
            'd_diag_finite': 0.5 * float(np.dot(h2, ua_hat * ua_hat - ub_hat * ub_hat)),
            'v20_quadratic_raw': 0.5 * float(np.dot(vv, ua_hat * ua_hat - ub_hat * ub_hat)),
            'pred_norm_sq_finite': 0.5 * float(np.dot(ua_hat, ua_hat) - np.dot(ub_hat, ub_hat)),
            'pred_norm_sq_linear_Ug0': float(np.dot(u0_pred, full)),
            'pred_norm_sq_linear_actual_u0': float(np.dot(u0_actual, full)),
            'update_norm_difference_A_minus_B': float(np.linalg.norm(ua_hat) - np.linalg.norm(ub_hat)),
        }

    f_ab = _eval_formula(gA, gB)
    f_ba = _eval_formula(gB, gA)
    formula_unit_test = {k: abs(f_ab[k] + f_ba[k]) for k in f_ab}
    formula_passed = all(v <= 1e-12 for v in formula_unit_test.values())

    return {
        'passed': (max_err <= 1e-9) and formula_passed,
        'max_abs_sum_err': max_err,
        'formula_algebraic_unit_test': {
            'passed': formula_passed,
            'max_abs_sum_err': max(formula_unit_test.values()),
            'per_formula_abs_sum_err': formula_unit_test,
        },
        'historical_csv_sign_test': {
            'passed': max_err <= 1e-9,
            'max_abs_sum_err': max_err,
            'predictors': report,
        },
        'one_sided_nuisance_parity_audit': {
            'signed_nuisance_features': ['gradient_norm_diff_A_minus_B', 'update_norm_difference_A_minus_B', 'weighted_length_diff', 'weighted_truncation_diff'],
            'signed_nuisance_all_odd': True,
            'one_sided_nuisance_features': ['gradient_norm_A_raw', 'gradient_norm_B_raw', 'update_norm_difference_A_minus_B', 'weighted_length_diff', 'weighted_truncation_diff', 'nuisance:response_tokens'],
            'one_sided_nuisance_contains_even_features': True,
            'even_features_in_one_sided_nuisance': ['gradient_norm_A_raw', 'gradient_norm_B_raw', 'nuisance:response_tokens'],
        },
        'excluded_non_odd_candidates': NON_ODD_CURVATURE_REASONS,
    }


def run(task26_dir, task25_dir, outdir):
    out = Path(outdir)
    task26 = Path(task26_dir)
    t25 = Path(task25_dir)
    split_path = task26 / 'TASK26_TIER2_SPLITS.json'
    splits = json.loads(split_path.read_text(encoding='utf-8'))
    split_validation = validate_splits(splits)
    pred_dir = task26 / 'predictions'
    res_dir = task26 / 'results'
    label_path = res_dir / 'TASK26_PILOT1_PER_QUESTION_LABELS.csv'

    matrices, dir_summaries, opt_summaries, missing = {}, {}, {}, []
    for b in BATCHES:
        mp = _mat_path(pred_dir, b)
        dp = _dir_path(res_dir, b)
        op = _opt_check_path(res_dir, b)
        if not mp or not dp:
            missing.append({
                'batch_id': b,
                'matrix': str(mp) if mp else 'NOT_AVAILABLE',
                'direction_summary': str(dp) if dp else 'NOT_AVAILABLE',
                'optimizer_mapping_check': str(op) if op else 'NOT_AVAILABLE',
            })
        else:
            matrices[b] = read_csv(mp)
            dir_summaries[b] = read_csv(dp)
            opt_summaries[b] = read_csv(op) if op else []
            if len(matrices[b]) != 76:
                raise RuntimeError(f'{b}: expected 76 direction-question rows, got {len(matrices[b])}')
            for d in ('positive', 'negative'):
                if sum(str(x.get('direction')) == d for x in matrices[b]) != 38:
                    raise RuntimeError(f'{b}/{d}: expected 38 rows')

    if missing:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'TASK26_A3_STATUS.json').write_text(json.dumps({
            'status': 'WAITING_FOR_P1_P8_MATRICES',
            'missing': missing,
            'split_validation': split_validation,
            'prediction_metrics': 'NOT_MEASURED; all eight batches are required for frozen LOBO',
        }, indent=2) + '\n', encoding='utf-8')
        print(json.dumps({'status': 'WAITING_FOR_P1_P8_MATRICES', 'missing': missing}, indent=2))
        return 2

    labels = read_csv(label_path)
    labelmap = {}
    for r in labels:
        b = str(r['batch_id'])
        d = 'positive' if str(r['pair_type']) == 'positive' else 'negative'
        qid = str(r['question_id'])
        labelmap[(b, d, qid)] = {'signed': float(r['signed_A_minus_B']), 'one_sided': float(r['one_sided_A_minus_B'])}

    ab_swap = run_ab_swap_test(matrices, dir_summaries, opt_summaries, labelmap, splits['structural'][0]['S'], t25, BATCHES)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'TASK26_A3_AB_SWAP_TEST.json').write_text(json.dumps(ab_swap, indent=2) + '\n', encoding='utf-8')

    predictions, metrics, batchloss, fold_fits, split_map, missing_log = [], [], [], [], [], []
    split_list = [('structural', s['name'], s['S'], s['T'], {str(len(s['S'])): s['S']}) for s in splits['structural']]
    split_list += [('random', str(s['seed']), s['S'], s['T'], s['nested_anchor_sizes']) for s in splits['splits']]

    for state_prefix, state_label in (('', 'theta0'), ('theta1_', 'theta1')):
        for split_type, sid, S0, T0, nested in split_list:
            for k, S in nested.items():
                S = list(S)
                T = list(T0)
                Sset, Tset = set(S), set(T)
                if Sset & Tset:
                    raise RuntimeError(f'{sid}/{k}: S/T overlap')
                if state_label == 'theta0':
                    split_map.append({
                        'split_type': split_type, 'split_id': sid, 'anchor_size': int(k),
                        'S_qids': '|'.join(S), 'T_qids': '|'.join(T),
                        'question_overlap': len(Sset & Tset), 'T_fixed_across_anchor_sizes': True,
                    })
                for target in TARGETS:
                    rec = []
                    for b in BATCHES:
                        for d in ('positive', 'negative'):
                            mlog = missing_log if (split_type == 'structural' and sid == 'Expanded34_to_Core4') else None
                            vals, specs = _summary_rows(matrices[b], dir_summaries[b], opt_summaries[b], S, d, target, b, t25, state_prefix=state_prefix, missing_log=mlog)
                            yS = [labelmap[(b, d, q)][target] for q in S]
                            yT = [labelmap[(b, d, q)][target] for q in T]
                            rec.append({'batch_id': b, 'direction': d, 'x': vals, 'specs': specs, 'yS_mean': float(np.mean(yS)), 'yT_mean': float(np.mean(yT))})
                    if not rec or not rec[0]['specs']:
                        continue
                    common_pnames = [s[0] for s in rec[0]['specs'] if all(any(sp[0] == s[0] for sp in r['specs']) for r in rec)]
                    grouped = defaultdict(list)
                    for pname in common_pnames:
                        for r in rec:
                            train = [x for x in rec if x['batch_id'] != r['batch_id']]
                            spec = next(s for s in r['specs'] if s[0] == pname)
                            cols = [c for c in spec[1] if all(c in t['x'] for t in rec)]
                            if not cols:
                                continue
                            mode, pclass = spec[2], spec[3]
                            X_tr = [[t['x'][c] for c in cols] for t in train]
                            y_tr = [t['yS_mean'] for t in train]
                            scales, beta, bu = _fit_nonnegative(X_tr, y_tr, mode)
                            x_te = np.array([r['x'][c] for c in cols], dtype=np.float64) / scales
                            pred_cal = float(x_te @ beta)
                            pred_nat = float(np.mean([r['x'][c] for c in cols])) if mode == 'native' else 'NA'
                            pred_unc = float(x_te @ bu)
                            row_p = {
                                'state': state_label, 'split_type': split_type, 'split_id': sid, 'anchor_size': int(k),
                                'target': target, 'predictor': pname, 'predictor_class': pclass,
                                'batch_id': r['batch_id'], 'direction': r['direction'],
                                'predicted_T_mean': pred_cal, 'predicted_T_native': pred_nat,
                                'prediction_unconstrained_slope': pred_unc, 'actual_T_mean': r['yT_mean'],
                            }
                            predictions.append(row_p)
                            grouped[pname].append(row_p)
                            fold_fits.append({
                                'state': state_label, 'split_type': split_type, 'split_id': sid, 'anchor_size': int(k),
                                'target': target, 'predictor': pname, 'held_out_batch': r['batch_id'],
                                'direction': r['direction'], 'beta_nonneg': json.dumps(beta.tolist()), 'beta_unconstrained': json.dumps(bu.tolist()),
                            })
                    for pname, rows in grouped.items():
                        actual = [r['actual_T_mean'] for r in rows]
                        m_cal = _metrics([r['predicted_T_mean'] for r in rows], actual)
                        has_native = all(r['predicted_T_native'] != 'NA' for r in rows)
                        m_nat = _metrics([r['predicted_T_native'] for r in rows], actual) if has_native else {'mae': 'NA', 'rmse': 'NA'}
                        m_unc = _metrics([r['prediction_unconstrained_slope'] for r in rows], actual)
                        bm = {b: float(np.mean([abs(r['predicted_T_mean'] - r['actual_T_mean']) for r in rows if r['batch_id'] == b])) for b in BATCHES}
                        metrics.append({
                            'state': state_label, 'split_type': split_type, 'split_id': sid, 'anchor_size': int(k),
                            'target': target, 'predictor': pname, 'predictor_class': rows[0]['predictor_class'],
                            'calibration': 'calibrated', **m_cal,
                            'native_mae': m_nat['mae'], 'native_rmse': m_nat['rmse'],
                            'unconstrained_mae': m_unc['mae'], 'unconstrained_rmse': m_unc['rmse'],
                            'batch_mean_mae': float(np.mean(list(bm.values()))),
                            'n_independent_batches': len(bm), 'random_split_is_inferential_n': False,
                        })
                        for b in BATCHES:
                            batchloss.append({'state': state_label, 'split_type': split_type, 'split_id': sid, 'anchor_size': int(k), 'target': target, 'predictor': pname, 'batch_id': b, 'batch_mae': bm[b]})

    atomic_csv(out / 'TASK26_TIER2_PREDICTIONS.csv', predictions)
    atomic_csv(out / 'TASK26_A3_FOLD_FITS.csv', fold_fits)
    atomic_csv(out / 'TASK26_A3_SPLIT_MAP.csv', split_map)
    atomic_csv(out / 'TASK26_TIER2_METRICS.csv', metrics)
    atomic_csv(out / 'TASK26_TIER2_METRICS_SIGNED.csv', [r for r in metrics if r['target'] == 'signed' and r['state'] == 'theta0'])
    atomic_csv(out / 'TASK26_TIER2_METRICS_ONE_SIDED.csv', [r for r in metrics if r['target'] == 'one_sided' and r['state'] == 'theta0'])
    atomic_csv(out / 'TASK26_TIER2_METRICS_THETA1.csv', [r for r in metrics if r['state'] == 'theta1'])
    atomic_csv(out / 'TASK26_BATCH_PAIRED_LOSSES.csv', batchloss)
    atomic_csv(out / 'TASK26_A3_MISSING_FIELDS.csv', missing_log)
    (out / 'TASK26_A3_STATUS.json').write_text(json.dumps({
        'status': 'COMPLETE', 'split_validation': split_validation, 'ab_swap_test_passed': ab_swap['passed'],
        'prediction_rows': len(predictions), 'metric_rows': len(metrics), 'missing_field_rows': len(missing_log),
    }, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'COMPLETE', 'ab_swap_passed': ab_swap['passed'], 'predictions': len(predictions), 'metrics': len(metrics)}, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task26-dir', required=True)
    p.add_argument('--task25-dir', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--validate-only', action='store_true')
    a = p.parse_args()
    if a.validate_only:
        obj = json.loads((Path(a.task26_dir) / 'TASK26_TIER2_SPLITS.json').read_text(encoding='utf-8'))
        print(json.dumps(validate_splits(obj), indent=2))
        return
    raise SystemExit(run(a.task26_dir, a.task25_dir, a.outdir))


if __name__ == '__main__':
    main()
