#!/usr/bin/env python3
"""A/C-only descriptive aggregation for Task26; never opens Evaluation inputs."""
import csv, json, math
from collections import defaultdict
from pathlib import Path

BASE = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task26_pilot2a_v3/a4/v2_step17_exposed_math/branch_ac_fp32')
OUT = BASE.parent / 'TASK26_A4_AC_DEVELOPMENT_SUMMARY.csv'
STATES = ('baseline01','baseline02','positive_A','positive_B','negative_A','negative_B')
BATCHES = tuple(f'P{i}' for i in range(1,9))

def read_rows(p):
    with p.open('r', encoding='utf-8', newline='') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except Exception as e: raise RuntimeError(f'{p}:{line_no}: invalid JSON: {e}')

def mean(xs): return sum(xs)/len(xs) if xs else None
def median(xs):
    if not xs: return None
    ys=sorted(xs); n=len(ys); mid=n//2
    return ys[mid] if n%2 else (ys[mid-1]+ys[mid])/2

def fmt(x): return '' if x is None else format(x, '.12g')

ref_path = BASE / 'step20_reference' / 'TASK26_A4_AC_FP32.jsonl'
ref = {}
for row in read_rows(ref_path):
    if row.get('role') not in ('anchor','calibration'): raise RuntimeError('non-AC row in Step20 reference')
    key=(row['task'], row['question_id'])
    if key in ref: raise RuntimeError(f'duplicate reference row {key}')
    ref[key]=row
if len(ref) != 69: raise RuntimeError(f'Step20 reference expected 69 rows, got {len(ref)}')

records=[]
for batch in BATCHES:
    for state in STATES:
        p=BASE/batch/state/'TASK26_A4_AC_FP32.jsonl'
        rows=list(read_rows(p))
        if len(rows)!=69: raise RuntimeError(f'{batch}/{state}: expected 69 rows, got {len(rows)}')
        keys=set()
        for r in rows:
            if r.get('role') not in ('anchor','calibration'): raise RuntimeError(f'non-AC role in {p}: {r.get("role")}')
            k=(r['task'],r['question_id'])
            if k in keys: raise RuntimeError(f'duplicate row {batch}/{state}/{k}')
            keys.add(k)
            if k not in ref: raise RuntimeError(f'row absent from Step20 reference: {k}')
        if len({k for k in keys if k[0]=='math'})!=21 or len({k for k in keys if k[0]=='nonmath'})!=48:
            raise RuntimeError(f'{batch}/{state}: wrong task coverage')
        records.extend(rows)

headers=['batch_id','state','task','role','n','accuracy','mean_metric','median_metric','mean_delta_vs_step20','mean_positive_delta_vs_step20','mean_abs_delta_vs_step20','mean_gold_probability','mean_gold_margin','metric_definition','evaluation_labels_opened']
outrows=[]
groups=defaultdict(list)
for r in records: groups[(r['batch_id'],r['state'],r['task'],r['role'])].append(r)
for (batch,state,task,role), rows in sorted(groups.items()):
    vals=[]; deltas=[]; pos=[]; probs=[]; margins=[]; correct=[]
    for r in rows:
        metric = r['response_nll_token_mean'] if task=='math' else r['gold_nll']
        base = ref[(task,r['question_id'])]['response_nll_token_mean' if task=='math' else 'gold_nll']
        vals.append(float(metric)); deltas.append(float(metric)-float(base));
        if task=='nonmath':
            pos.append(max(0.0,float(metric)-float(base)))
            probs.append(float(r['gold_probability'])); margins.append(float(r['gold_margin'])); correct.append(int(bool(r['correct'])))
    outrows.append({
        'batch_id':batch,'state':state,'task':task,'role':role,'n':len(rows),
        'accuracy':fmt(mean(correct)) if task=='nonmath' else '',
        'mean_metric':fmt(mean(vals)),'median_metric':fmt(median(vals)),
        'mean_delta_vs_step20':fmt(mean(deltas)),
        'mean_positive_delta_vs_step20':fmt(mean(pos)) if task=='nonmath' else '',
        'mean_abs_delta_vs_step20':fmt(mean([abs(x) for x in deltas])),
        'mean_gold_probability':fmt(mean(probs)) if task=='nonmath' else '',
        'mean_gold_margin':fmt(mean(margins)) if task=='nonmath' else '',
        'metric_definition':'Math fixed-response token-mean NLL at temperature 0.6' if task=='math' else 'MMLU normalized four-choice Gold NLL; Task18 newline prompt; conditional option sequence scores',
        'evaluation_labels_opened':'false'
    })
OUT.parent.mkdir(parents=True,exist_ok=True)
with OUT.open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(outrows)
audit={'status':'COMPLETE','input_scope':'A/C branch JSONL and A/C Step20 reference only','batches':list(BATCHES),'states_per_batch':list(STATES),'expected_rows_per_state':69,'branch_states':len(records),'step20_reference_rows':len(ref),'output_csv':str(OUT),'evaluation_labels_opened':False,'predictor_fit_or_selection_performed':False}
with (OUT.parent/'TASK26_A4_AC_DEVELOPMENT_SUMMARY.json').open('w',encoding='utf-8') as f: json.dump(audit,f,indent=2);f.write('\n')
print(json.dumps(audit,indent=2))