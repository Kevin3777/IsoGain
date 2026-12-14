#!/usr/bin/env python3
import tempfile, shutil, json, sys
from pathlib import Path

sys.path.insert(0, 'artifacts/p1b1_v2/task26_pilot2a_v3/scripts')
import task26_a3_stats_r49 as r49

# 1. parse_bool checks
assert r49.parse_bool('True') is True
assert r49.parse_bool('0') is False
try:
    r49.parse_bool('maybe', 'test_field')
    raise AssertionError('Expected ValueError')
except ValueError:
    pass

# 2. Full fixture run using P1/P6 real assets + synthetic P2-P5, P7-P8
with tempfile.TemporaryDirectory() as tmp:
    t26 = Path(tmp) / 't26'
    (t26 / 'predictions').mkdir(parents=True)
    (t26 / 'results').mkdir(parents=True)
    shutil.copy('artifacts/p1b1_v2/task26_pilot2a_v3/TASK26_TIER2_SPLITS.json', t26 / 'TASK26_TIER2_SPLITS.json')
    shutil.copy('artifacts/p1b1_v2/task26_pilot2a_v3/results/TASK26_PILOT1_PER_QUESTION_LABELS.csv', t26 / 'results/TASK26_PILOT1_PER_QUESTION_LABELS.csv')
    for b in [f'P{i}' for i in range(1, 9)]:
        src_b = 'P1' if b in ('P1', 'P2', 'P3', 'P4') else 'P6'
        shutil.copy(f'artifacts/p1b1_v2/task26_pilot2a_v3/predictions/TASK26_{src_b}_PER_QUESTION_SCORE_MATRIX.csv', t26 / f'predictions/TASK26_{b}_PER_QUESTION_SCORE_MATRIX.csv')
        shutil.copy(f'artifacts/p1b1_v2/task26_pilot2a_v3/results/TASK26_{src_b}_CANDIDATE_DIRECTION_SCORES_EARLY.csv', t26 / f'results/TASK26_{b}_CANDIDATE_DIRECTION_SCORES_EARLY.csv')
        opt_src = f'artifacts/p1b1_v2/task26_pilot2a_v3/results/TASK26_OPTIMIZER_MAPPING_CHECK_{src_b}.csv'
        if not Path(opt_src).is_file():
            opt_src = f'artifacts/p1b1_v2/task26_pilot2a_v3/results/TASK26_{src_b}_OPTIMIZER_MAPPING_CHECK_EARLY.csv'
        shutil.copy(opt_src, t26 / f'results/TASK26_OPTIMIZER_MAPPING_CHECK_{b}.csv')
    out = Path(tmp) / 'out'
    r49.run(str(t26), 'artifacts/p1b1_v2/task25', str(out))
    st = json.loads((out / 'TASK26_A3_STATUS.json').read_text())
    ab = json.loads((out / 'TASK26_A3_AB_SWAP_TEST.json').read_text())
    print('SELFTEST_STATUS:', json.dumps(st))
    print('AB_SWAP_PASSED:', ab['passed'], 'MAX_ERR:', ab['max_abs_sum_err'])
    assert st['status'] == 'COMPLETE'
    assert ab['passed'] is True
    for fn in ('TASK26_TIER2_METRICS_SIGNED.csv', 'TASK26_TIER2_METRICS_ONE_SIDED.csv', 'TASK26_TIER2_METRICS_THETA1.csv'):
        assert (out / fn).is_file(), f'Missing {fn}'
