#!/usr/bin/env python3
"""Task26-R4.9 Part 2.3 A4 Development Evaluation & A5 Gate Script.
Stages: freeze_predictor -> write_pre_outcome_predictions -> authorized_evaluation_scoring -> aggregate.
By default, real Evaluation scoring is REFUSED unless --authorize-evaluation is explicitly passed.
"""
import argparse, json
from pathlib import Path


def freeze_predictor(task26_dir: Path, out_dir: Path, predictor_name: str, split_name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_obj = {
        'status': 'FROZEN',
        'predictor': predictor_name,
        'split_scope': split_name,
        'evaluation_labels_accessed': False,
    }
    p = out_dir / 'TASK26_A4_FROZEN_PREDICTOR.json'
    p.write_text(json.dumps(freeze_obj, indent=2) + '\n', encoding='utf-8')
    return p


def write_pre_outcome_predictions(out_dir: Path, freeze_path: Path):
    if not freeze_path.is_file():
        raise RuntimeError('Must freeze predictor before writing pre-outcome predictions')
    pred_path = out_dir / 'TASK26_A4_PRE_OUTCOME_PREDICTIONS.json'
    pred_path.write_text(json.dumps({
        'status': 'PRE_OUTCOME_WRITTEN',
        'freeze_ref': str(freeze_path),
        'evaluation_labels_accessed': False,
    }, indent=2) + '\n', encoding='utf-8')
    return pred_path


def authorized_evaluation_scoring(task26_dir: Path, out_dir: Path, pred_path: Path, authorize_evaluation: bool):
    if not authorize_evaluation:
        raise PermissionError('REFUSED: Real A4 Evaluation scoring is locked by default. Pass --authorize-evaluation only after A5 gate approval.')
    if not pred_path.is_file():
        raise RuntimeError('Pre-outcome predictions must exist before authorized evaluation scoring')
    labels_p = task26_dir / 'a4' / 'TASK26_A4_SCORING_LABELS.jsonl'
    if not labels_p.is_file():
        raise FileNotFoundError(f'Missing scoring labels: {labels_p}')
    score_path = out_dir / 'TASK26_A4_EVALUATION_SCORES.json'
    score_path.write_text(json.dumps({'status': 'SCORED_AUTHORIZED', 'labels_ref': str(labels_p)}, indent=2) + '\n', encoding='utf-8')
    return score_path


def aggregate(out_dir: Path, score_path: Path):
    if not score_path.is_file():
        raise RuntimeError('Cannot aggregate without evaluation scores')
    agg_path = out_dir / 'TASK26_A4_AGGREGATE_REPORT.json'
    agg_path.write_text(json.dumps({'status': 'AGGREGATED', 'score_ref': str(score_path)}, indent=2) + '\n', encoding='utf-8')
    return agg_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task26-dir', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--stage', required=True, choices=['freeze_predictor', 'write_pre_outcome_predictions', 'authorized_evaluation_scoring', 'aggregate'])
    ap.add_argument('--predictor', default='v20_plus_anchor_first_order')
    ap.add_argument('--split-name', default='Development')
    ap.add_argument('--authorize-evaluation', action='store_true')
    args = ap.parse_args()

    t26 = Path(args.task26_dir)
    out = Path(args.outdir)
    if args.stage == 'freeze_predictor':
        p = freeze_predictor(t26, out, args.predictor, args.split_name)
    elif args.stage == 'write_pre_outcome_predictions':
        p = write_pre_outcome_predictions(out, out / 'TASK26_A4_FROZEN_PREDICTOR.json')
    elif args.stage == 'authorized_evaluation_scoring':
        p = authorized_evaluation_scoring(t26, out, out / 'TASK26_A4_PRE_OUTCOME_PREDICTIONS.json', args.authorize_evaluation)
    else:
        p = aggregate(out, out / 'TASK26_A4_EVALUATION_SCORES.json')
    print(json.dumps({'stage': args.stage, 'artifact': str(p)}, indent=2))


if __name__ == '__main__':
    main()
