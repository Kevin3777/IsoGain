#!/usr/bin/env python3
"""Task27 batch fixed-response S/T per-question FP32 NLL evaluation."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART = ROOT / 'artifacts/p1b1_v2'
T27 = ART / 'task27_active_control'
T25S = ART / 'task25_pilot1_20261208/scripts'
T19S = ART / 'task19/pilot1_p0_20261205/scripts'
for item in (str(T25S), str(T19S)):
    if item not in sys.path:
        sys.path.insert(0, item)
from task19_fp32_eval import configure_fp32, load_model
from task25_p1_sensitivity_v3 import logprobs, TEMP

STEP20 = ART / 'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
FREEZE = T27 / 'manifests/TASK27_P1_FROZEN_ASSETS.json'
S_PROBES = T27 / 'phase0/P1/TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl'
T_PROBES = T27 / 'phase0/P1/TASK27_P1_TARGET_FIXED_PROBES_T.jsonl'

def read_json(path: Path):
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)

def read_jsonl(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]

def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(payload, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def write_csv_atomic(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    fields = ['batch_id','arm_id','question_id','role','cohort','source_reference_id',
              'source_request_id','source_rollout_index','source_checkpoint','evaluation_checkpoint',
              'nll_before','nll_after','delta_nll_after_minus_before','valid_reference_tokens',
              'temperature','precision','aggregation_metadata','token_nll_fp64']
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def state_checkpoints(batch_id: str, radius_label: str):
    baseline = T25S.parent / 'updates' / batch_id / 'branches' / f'{batch_id}-baseline01' / 'trainer' / 'checkpoint-21'
    states = [('Step20', STEP20), ('A0', baseline)]
    intervention_root = T27 / 'updates' / f'{batch_id}_acd_r11_{radius_label}_AALL'
    for arm in ['A1','A2','A3','A4','A5']:
        result_path = intervention_root / 'branches' / f'{batch_id}-{arm}' / 'branch_train_result.json'
        if not result_path.is_file():
            raise FileNotFoundError(f'{arm}: completed branch result missing: {result_path}')
        result = read_json(result_path)
        if result.get('status') != 'BRANCH_UPDATE_COMPLETE' or int(result.get('global_step_after', -1)) != 21:
            raise RuntimeError(f'{arm}: branch update is not a completed Step21 state')
        cp = Path(result['branch_checkpoint'])
        if not (cp / 'model.safetensors.index.json').is_file():
            raise FileNotFoundError(f'{arm}: checkpoint index missing: {cp}')
        states.append((arm, cp))
    for label, cp in states:
        if not (cp / 'config.json').is_file():
            raise FileNotFoundError(f'{label}: model config missing: {cp}')
        if not (cp / 'model.safetensors.index.json').is_file():
            raise FileNotFoundError(f'{label}: model index missing: {cp}')
    return states

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(2,9)])
    args = ap.parse_args()
    bid = args.batch_id
    radius_path = T27 / 'phase0' / bid / 'directions' / f'TASK27_{bid}_FINAL_RADIUS_DECISION.json'
    radius = read_json(radius_path)
    if radius.get('decision') != 'PASS_COMMON_RADIUS' or radius.get('target_data_opened') is not False:
        raise RuntimeError(f'{bid}: S/T evaluation requires a frozen pre-Target common radius')
    if not all(radius.get('selected_attempt', {}).get('arms', {}).get(f'A{i}', {}).get('main_1pct_gate_pass') for i in range(1,6)):
        raise RuntimeError(f'{bid}: S/T evaluation requires all five 1% gates')
    mult = float(radius['radius_multiplier'])
    radius_labels = {1.0:'1p0', 0.5:'0p5', 0.25:'0p25'}
    if mult not in radius_labels:
        raise RuntimeError(f'{bid}: unknown frozen radius multiplier {mult}')
    radius_label = radius_labels[mult]
    OUT = T27 / 'evaluation' / f'{bid}_S_T_final_radius_v1'
    RAW = OUT / 'per_question'
    frozen = read_json(FREEZE)
    s_ids = set(map(str, frozen['S_question_ids']))
    t_ids = set(map(str, frozen['T_question_ids']))
    if len(s_ids) != 19 or len(t_ids) != 19 or s_ids & t_ids:
        raise RuntimeError('frozen S/T identity split invalid')
    s_probes = read_jsonl(S_PROBES)
    for row in s_probes:
        row.setdefault('role', 'S')
    t_probes = read_jsonl(T_PROBES)
    probes = s_probes + t_probes
    if len(probes) != 38:
        raise RuntimeError(f'expected 38 frozen S/T probes; found {len(probes)}')
    by_id = {str(x['question_id']): x for x in probes}
    if len(by_id) != 38 or set(by_id) != s_ids | t_ids:
        raise RuntimeError('probe identities do not match frozen S/T split')
    if {str(x['question_id']) for x in probes if x.get('role') == 'T'} != t_ids:
        raise RuntimeError('T evaluation probe role mismatch')
    if {str(x['question_id']) for x in probes if x.get('role') != 'T'} != s_ids:
        raise RuntimeError('S evaluation probe role mismatch')
    if any(x.get('source_checkpoint') != 'base' or not x.get('prompt_token_ids') or not x.get('response_token_ids') for x in probes):
        raise RuntimeError('fixed reference input is incomplete or not from Step0')
    source_ids = [str(x['source_reference_id'] if 'source_reference_id' in x else x['source_request_id']) for x in probes]
    if len(set(source_ids)) != 38:
        raise RuntimeError('duplicate fixed-reference source request IDs')
    if not STEP20.is_dir():
        raise FileNotFoundError('Step20 checkpoint missing')
    states = state_checkpoints(bid, radius_label)
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    import torch
    configure_fp32(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Task27 S/T evaluation requires exactly one visible GPU')
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    print(json.dumps({'event':'TASK27_ST_EVAL_START','source_version':'task27-batch-st-eval-r1_1-20261211',
                      'job_id':os.getenv('SLURM_JOB_ID','unknown'),'states':[x[0] for x in states],
                      'S_count':len(s_ids),'T_count':len(t_ids),'radius':radius['final_common_radius'],
                      'temperature':TEMP,'autocast':False,'tf32':False,'output':str(OUT)}),flush=True)
    base_nll = {}
    shared_step20_raw = T27 / 'evaluation/P1_S_T_final_radius_v1/per_question'
    for p in probes:
        qid = str(p['question_id'])
        shared_path = shared_step20_raw / f'Step20__{p["role"]}__{qid}.json'
        if not shared_path.is_file():
            raise FileNotFoundError(f'missing shared Step20 fixed-response row: {shared_path}')
        shared = read_json(shared_path)
        if shared.get('arm_id') != 'Step20' or shared.get('question_id') != qid or shared.get('role') != p['role']:
            raise RuntimeError(f'invalid shared Step20 row: {shared_path}')
        copied = dict(shared)
        copied['batch_id'] = bid
        copied['shared_reference_source'] = str(shared_path)
        target_path = RAW / f'Step20__{p["role"]}__{qid}.json'
        if not target_path.exists():
            atomic_json(target_path, copied)
        base_nll[qid] = float(copied['nll_after'])
    progress = {'states':{},'status':'RUNNING','shared_step20_reference':str(shared_step20_raw)}
    for label, cp in states:
        state_t0 = time.perf_counter()
        row_paths = [(p, RAW / f'{label}__{p["role"]}__{p["question_id"]}.json') for p in probes]
        remaining = []
        for p, path in row_paths:
            if path.is_file():
                row = read_json(path)
                expected_source = str(p.get('source_reference_id', p['source_request_id']))
                if row.get('arm_id') != label or row.get('question_id') != p['question_id'] or row.get('role') != p['role'] or row.get('source_reference_id') != expected_source:
                    raise RuntimeError(f'preexisting row disagrees with frozen input: {path}')
                if label == 'Step20':
                    base_nll[str(p['question_id'])] = float(row['nll_after'])
            else:
                remaining.append((p,path))
        if remaining and label == 'Step20':
            raise RuntimeError('shared Step20 fixed-reference rows must already cover all probes')
        if remaining:
            model = load_model(cp, torch, device)
            for i, (p,path) in enumerate(remaining, 1):
                vals_t = logprobs(model, p['prompt_token_ids'], p['response_token_ids'], torch, bf16=False)
                vals = vals_t.detach().double().cpu().tolist()
                token_nll = [-float(x) for x in vals]
                mean_nll = float(sum(token_nll)/len(token_nll))
                qid = str(p['question_id'])
                if label == 'Step20':
                    base_nll[qid] = mean_nll
                    before = mean_nll
                else:
                    if qid not in base_nll:
                        base_path = RAW / f'Step20__{p["role"]}__{qid}.json'
                        if not base_path.is_file():
                            raise RuntimeError(f'missing Step20 reference NLL for {qid}')
                        base_nll[qid] = float(read_json(base_path)['nll_after'])
                    before = base_nll[qid]
                row = {
                    'batch_id':bid,'arm_id':label,'question_id':qid,'role':p['role'],'cohort':p.get('cohort'),
                    'source_reference_id':str(p.get('source_reference_id',p['source_request_id'])),
                    'source_request_id':str(p['source_request_id']),
                    'source_rollout_index':int(p['source_rollout_index']),
                    'source_checkpoint':str(p['source_checkpoint']),
                    'evaluation_checkpoint':str(cp),
                    'nll_before':before,'nll_after':mean_nll,'delta_nll_after_minus_before':mean_nll-before,
                    'valid_reference_tokens':len(p['response_token_ids']),
                    'temperature':TEMP,'precision':'FP32 model/logits; no autocast or TF32; FP64 reduction/storage',
                    'aggregation_metadata':'token NLL = -log_softmax(logits/0.6)[fixed response token]; per-question arithmetic mean over valid reference tokens',
                    'token_nll_fp64':token_nll,
                }
                atomic_json(path,row)
                del vals_t
                if i % 4 == 0 or i == len(remaining):
                    print(json.dumps({'event':'TASK27_ST_EVAL_PROGRESS','state':label,
                                      'completed_new':i,'remaining_new':len(remaining),
                                      'elapsed_seconds':time.perf_counter()-state_t0,'peak_allocated_bytes':torch.cuda.max_memory_allocated()}),flush=True)
            del model
            torch.cuda.empty_cache()
        done = sum(1 for _,path in row_paths if path.is_file())
        progress['states'][label]={'completed':done,'expected':len(probes),'checkpoint':str(cp)}
        atomic_json(OUT/f'TASK27_{bid}_ST_EVAL_PROGRESS.json',progress)
    all_rows = []
    for label,cp in states:
        for p in probes:
            row = read_json(RAW / f'{label}__{p["role"]}__{p["question_id"]}.json')
            all_rows.append(row)
    if len(all_rows) != len(states)*38:
        raise RuntimeError(f'expected {len(states)*38} state-question rows, found {len(all_rows)}')
    csv_rows = []
    for row in all_rows:
        csv_rows.append({k:row[k] for k in ['batch_id','arm_id','question_id','role','cohort','source_reference_id',
                                            'source_request_id','source_rollout_index','source_checkpoint','evaluation_checkpoint',
                                            'nll_before','nll_after','delta_nll_after_minus_before','valid_reference_tokens',
                                            'temperature','precision','aggregation_metadata']})
    write_csv_atomic(OUT/f'TASK27_{bid}_S_T_PER_QUESTION_NLL.csv',csv_rows)
    final = {'status':'COMPLETE','source_version':'task27-batch-st-eval-r1_1-20261211',
             'batch_id':bid,'states':[x[0] for x in states],'S_questions':19,'T_questions':19,'rows':len(all_rows),
             'temperature':TEMP,'autocast':False,'tf32':False,'final_common_radius':radius['final_common_radius'],
             'nll_definition':'FP32 fixed-response token-mean NLL at temperature 0.6; FP64 token reduction',
             'raw_question_files':str(RAW),'per_question_csv':str(OUT/f'TASK27_{bid}_S_T_PER_QUESTION_NLL.csv'),
             'T_evaluation_only':True,'T_used_for_solver_or_radius':False}
    atomic_json(OUT/f'TASK27_{bid}_S_T_EVAL_SUMMARY.json',final)
    progress['status']='COMPLETE'
    atomic_json(OUT/f'TASK27_{bid}_ST_EVAL_PROGRESS.json',progress)
    print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)

if __name__ == '__main__':
    main()