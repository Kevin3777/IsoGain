#!/usr/bin/env python3
"""Task26-R4.9 Part 2.4 Direct Dg finite-difference noise diagnostics (P1-P8)."""
import argparse, csv, json
from pathlib import Path

BATCHES = [f'P{i}' for i in range(1, 9)]


def read_csv(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _find_first(base, names):
    for n in names:
        p = base / n
        if p.is_file():
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task26-dir', required=True)
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()

    res_dir = Path(args.task26_dir) / 'results'
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for b in BATCHES:
        opt_p = _find_first(res_dir, [f'TASK26_OPTIMIZER_MAPPING_CHECK_{b}.csv', f'TASK26_{b}_OPTIMIZER_MAPPING_CHECK_EARLY.csv'])
        dir_p = _find_first(res_dir, [f'TASK26_CANDIDATE_DIRECTION_SCORES_{b}.csv', f'TASK26_{b}_CANDIDATE_DIRECTION_SCORES_EARLY.csv'])
        if not opt_p and not dir_p:
            for d in ('positive', 'negative'):
                rows.append({'batch_id': b, 'direction': d, 'status': 'NOT_MEASURED', 'reason': 'missing_optimizer_mapping_and_dir_scores'})
            continue
        opt_rows = read_csv(opt_p) if opt_p else []
        dir_rows = read_csv(dir_p) if dir_p else []
        for d in ('positive', 'negative'):
            orow = next((r for r in opt_rows if str(r.get('batch_id', b)) == b and str(r.get('direction')) == d), {})
            drow = next((r for r in dir_rows if str(r.get('batch_id', b)) == b and str(r.get('direction')) == d), {})
            merged = {**drow, **orow}
            if not merged:
                rows.append({'batch_id': b, 'direction': d, 'status': 'NOT_MEASURED', 'reason': 'direction_row_missing'})
                continue
            g0 = float(merged['g0_norm']) if merged.get('g0_norm') not in ('', None) else None
            dg = float(merged['Dg_norm']) if merged.get('Dg_norm') not in ('', None) else None
            rows.append({
                'batch_id': b,
                'direction': d,
                'status': 'MEASURED',
                'source_opt': opt_p.name if opt_p else 'NONE',
                'source_dir': dir_p.name if dir_p else 'NONE',
                'g0_norm': g0,
                'Dg_norm': dg,
                'Dg_over_g0_ratio': (dg / g0) if (dg is not None and g0 and g0 > 0) else None,
                'Dg_cosine_with_g0': merged.get('Dg_cosine_with_g0'),
                'finite_midpoint_error_norm': merged.get('finite_midpoint_error_norm'),
                'analytic_vs_torch_fp64_relative_l2': merged.get('analytic_vs_torch_fp64_relative_l2'),
                'direct_gradient_vs_branch_gradient_rel_l2': merged.get('direct_gradient_vs_branch_gradient_rel_l2'),
                'direct_gradient_vs_branch_gradient_cosine': merged.get('direct_gradient_vs_branch_gradient_cosine'),
                'weight_delta_l2': merged.get('weight_delta_l2'),
            })

    out_csv = out_dir / 'TASK26_DIRECT_DG_DIAGNOSTICS_R49.csv'
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with out_csv.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    summary = {
        'measured_batches': sorted({r['batch_id'] for r in rows if r['status'] == 'MEASURED'}),
        'not_measured_batches': sorted({r['batch_id'] for r in rows if r['status'] == 'NOT_MEASURED'}),
        'rows': rows,
    }
    (out_dir / 'TASK26_DIRECT_DG_DIAGNOSTICS_R49.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'measured_batches': summary['measured_batches'], 'not_measured_batches': summary['not_measured_batches'], 'csv': str(out_csv)}, indent=2))


if __name__ == '__main__':
    main()
