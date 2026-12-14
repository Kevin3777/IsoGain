#!/usr/bin/env python3
"""CPU-only recovery of Task27 S/T CSV summary from complete atomic raw rows."""
from __future__ import annotations
import csv, json, math, os, time
from pathlib import Path

T27=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task27_active_control')
BASE=T27/'evaluation/P1_S_T_final_radius_v1'
RAW=BASE/'per_question'
OUTCSV=BASE/'TASK27_P1_S_T_PER_QUESTION_NLL.csv'
OUTSUMMARY=BASE/'TASK27_P1_S_T_EVAL_SUMMARY.json'
PROGRESS=BASE/'TASK27_P1_ST_EVAL_PROGRESS.json'
FREEZE=T27/'manifests/TASK27_P1_FROZEN_ASSETS.json'
PROBES=T27/'phase0/P1'
RADIUS=T27/'phase0/P1/directions_coefficients_v1/TASK27_P1_FINAL_RADIUS_DECISION.json'
STATES=['Step20','A0','A1','A2','A3','A4','A5']

def readj(p):
    with p.open('r',encoding='utf-8') as f: return json.load(f)
def readjl(p):
    with p.open('r',encoding='utf-8',newline='') as f: return [json.loads(x) for x in f if x.strip()]
def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def atomic_csv(path,rows):
    fields=['batch_id','arm_id','question_id','role','cohort','source_reference_id','source_request_id',
            'source_rollout_index','source_checkpoint','evaluation_checkpoint','nll_before','nll_after',
            'delta_nll_after_minus_before','valid_reference_tokens','temperature','precision',
            'aggregation_metadata']
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def main():
    t0=time.time()
    radius=readj(RADIUS)
    if radius.get('decision')!='PASS_ORIGINAL_RADIUS' or float(radius.get('radius_multiplier',-1))!=1.0:
        raise RuntimeError('radius freeze record is not the expected final decision')
    frozen=readj(FREEZE)
    expected_ids={'S':set(map(str,frozen['S_question_ids'])),'T':set(map(str,frozen['T_question_ids']))}
    s=readjl(PROBES/'TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl')
    t=readjl(PROBES/'TASK27_P1_TARGET_FIXED_PROBES_T.jsonl')
    for row in s: row.setdefault('role','S')
    probe_by={(str(x['role']),str(x['question_id'])):x for x in s+t}
    if len(probe_by)!=38 or {q for r,q in probe_by if r=='S'}!=expected_ids['S'] or {q for r,q in probe_by if r=='T'}!=expected_ids['T']:
        raise RuntimeError('fixed S/T probe coverage differs from frozen identities')
    expected_sources={}
    for (role,qid),p in probe_by.items():
        expected_sources[(role,qid)]=str(p.get('source_reference_id',p['source_request_id']))
    rows=[]
    per_state={}
    base_nll={}
    for state in STATES:
        state_rows=[]
        for (role,qid),p in probe_by.items():
            path=RAW/f'{state}__{role}__{qid}.json'
            if not path.is_file():
                raise RuntimeError(f'missing atomic raw row: {path}')
            row=readj(path)
            if row.get('arm_id')!=state or row.get('question_id')!=qid or row.get('role')!=role:
                raise RuntimeError(f'identity mismatch in {path}')
            if row.get('source_reference_id')!=expected_sources[(role,qid)]:
                raise RuntimeError(f'reference ID mismatch in {path}')
            if int(row.get('valid_reference_tokens',-1))!=len(p['response_token_ids']):
                raise RuntimeError(f'token count mismatch in {path}')
            vals=row.get('token_nll_fp64')
            if not isinstance(vals,list) or len(vals)!=len(p['response_token_ids']) or not all(math.isfinite(float(x)) for x in vals):
                raise RuntimeError(f'per-token NLL invalid in {path}')
            if not all(math.isfinite(float(row[k])) for k in ('nll_before','nll_after','delta_nll_after_minus_before')):
                raise RuntimeError(f'non-finite NLL in {path}')
            state_rows.append(row)
        if len(state_rows)!=38 or len({(r['role'],r['question_id']) for r in state_rows})!=38:
            raise RuntimeError(f'{state}: expected 38 unique rows')
        per_state[state]={'total':len(state_rows),'S':sum(r['role']=='S' for r in state_rows),'T':sum(r['role']=='T' for r in state_rows)}
        if per_state[state]!={'total':38,'S':19,'T':19}:
            raise RuntimeError(f'{state}: role coverage mismatch {per_state[state]}')
        if state=='Step20':
            base_nll={(r['role'],r['question_id']):float(r['nll_after']) for r in state_rows}
        else:
            for r in state_rows:
                key=(r['role'],r['question_id'])
                if key not in base_nll or abs(float(r['nll_before'])-base_nll[key])>1e-12:
                    raise RuntimeError(f'{state}: nll_before does not match Step20 for {key}')
        rows.extend(state_rows)
    if len(rows)!=266:
        raise RuntimeError(f'expected 7 states x 38 questions = 266; got {len(rows)}')
    csv_rows=[]
    for r in rows:
        csv_rows.append({k:r[k] for k in ['batch_id','arm_id','question_id','role','cohort','source_reference_id',
                                          'source_request_id','source_rollout_index','source_checkpoint','evaluation_checkpoint',
                                          'nll_before','nll_after','delta_nll_after_minus_before','valid_reference_tokens',
                                          'temperature','precision','aggregation_metadata']})
    atomic_csv(OUTCSV,csv_rows)
    summary={
        'status':'COMPLETE',
        'source_version':'task27-p1-st-eval-r3-raw-rows; cpu-finalizer-r1',
        'original_gpu_evaluation_job':'1077303',
        'original_gpu_evaluation_job_state':'FAILED_POSTPROCESS_EXPECTED_ROW_COUNT_BUG',
        'finalization_mode':'CPU_ONLY_FROM_COMPLETE_ATOMIC_RAW_ROWS',
        'raw_rows_reused':len(rows),
        'states':STATES,
        'per_state_coverage':per_state,
        'S_questions':19,'T_questions':19,'expected_rows':266,'actual_rows':len(rows),
        'temperature':0.6,'autocast':False,'tf32':False,
        'final_common_radius':radius['final_common_radius'],
        'nll_definition':'FP32 fixed-response token-mean NLL at temperature 0.6; per-token logprob reductions stored in FP64',
        'per_question_csv':str(OUTCSV),'raw_question_files':str(RAW),
        'T_evaluation_only':True,'T_used_for_solver_or_radius':False,
        'cpu_finalizer_elapsed_seconds':time.time()-t0
    }
    atomic_json(OUTSUMMARY,summary)
    prior=readj(PROGRESS) if PROGRESS.is_file() else {'states':{}}
    prior['status']='COMPLETE'
    prior['finalized_from_raw_rows_by']='task27-finalize-st-eval-cpu-r1'
    atomic_json(PROGRESS,prior)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()