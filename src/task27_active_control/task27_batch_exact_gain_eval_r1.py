#!/usr/bin/env python3
"""Exact FP32 T=0.6 DAPO evaluation for one Task27 P1 arm against frozen Step20."""
from __future__ import annotations

import csv
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
TASK27 = ROOT / 'artifacts/p1b1_v2/task27_active_control'
TASK25 = ROOT / 'artifacts/p1b1_v2/task25_pilot1_20261208'
STEP20 = ROOT / 'artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
DEFAULT_A0_OUT = TASK27 / 'updates/P1_debug_a0'
T19_SCRIPT = ROOT / 'artifacts/p1b1_v2/task19/pilot1_p0_20261205/scripts'
sys.path.insert(0, str(T19_SCRIPT))
from task19_fp32_eval import configure_fp32, load_model

TEMP = 0.6
EPS_LOW = EPS_HIGH = 0.20


def readj(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return [json.loads(line) for line in f if line.strip()]


def appendj(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def writecsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def forward_log_probs_temp06(model, prompt_ids, response_ids, torch, device):
    import torch.nn.functional as F
    if not prompt_ids or not response_ids:
        raise RuntimeError('empty prompt or response')
    ids = list(map(int, prompt_ids)) + list(map(int, response_ids))
    input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    attention = torch.ones_like(input_ids)
    kwargs = {'input_ids': input_ids, 'attention_mask': attention, 'use_cache': False}
    keep = len(response_ids) + 1
    try:
        kwargs['logits_to_keep'] = keep
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            logits = model(**kwargs).logits.float()
        if logits.shape[1] != keep:
            raise RuntimeError(f'logits_to_keep returned {logits.shape[1]}, expected {keep}')
        logits = logits[:, :-1, :]
    except TypeError:
        kwargs.pop('logits_to_keep', None)
        with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=False):
            logits = model(**kwargs).logits.float()[:, -keep:-1, :]
    logp = F.log_softmax(logits[0] / TEMP, dim=-1)
    target = torch.tensor(response_ids, dtype=torch.long, device=device)
    selected = logp.gather(1, target[:, None]).squeeze(1)
    if selected.numel() != len(response_ids):
        raise RuntimeError('token alignment mismatch')
    return selected


def evaluate_state(batch_id, state, model_path, data, trace_tokens, device, torch, output_dir):
    token_dir = output_dir / 'exact_tokens'
    token_dir.mkdir(parents=True, exist_ok=True)
    path = token_dir / f'{state}.tokens.jsonl'
    expected = {str(r['request_id']) for r in data}
    prior = readj(path) if path.exists() else []
    prior_map = {str(r['request_id']): r for r in prior}
    if len(prior_map) != len(prior) or not set(prior_map).issubset(expected):
        raise RuntimeError(f'{path}: duplicate or unexpected request IDs')
    start = time.perf_counter()
    model = load_model(model_path, torch, device)
    new = 0
    for row in data:
        rid = str(row['request_id'])
        if rid in prior_map:
            continue
        response_ids = row['completion_token_ids']
        if len(response_ids) != trace_tokens[rid]:
            raise RuntimeError(f'{rid}: completion length differs from frozen A0 actual loss mask')
        lp = forward_log_probs_temp06(model, row['prompt_token_ids'], response_ids, torch, device)
        vals = lp.detach().double().cpu().numpy()
        appendj(path, {
            'batch_id': batch_id, 'state': state, 'request_id': rid,
            'question_id': str(row['question_id']), 'rollout_slot': int(row['rollout_slot']),
            'reward': int(row['train_reward']), 'advantage': float(row['original_group_advantage']),
            'valid_tokens': len(vals), 'temperature': TEMP,
            'probability_definition': 'FP32 logits; log_softmax(logits/0.6); FP64 saved',
            'token_logprobs_fp64': vals.tolist(), 'checkpoint': str(model_path),
        })
        new += 1
        if new % 16 == 0:
            print(json.dumps({'event':'TASK27_EXACT_GAIN_PROGRESS','state':state,
                'new':new,'total':len(prior)+new,'elapsed_seconds':time.perf_counter()-start}), flush=True)
    del model
    torch.cuda.empty_cache()
    rows = readj(path)
    by_id = {str(r['request_id']): r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != expected:
        raise RuntimeError(f'{state}: exact logprob coverage {len(by_id)}/256')
    summary = {
        'status':'COMPLETE','batch_id':batch_id,'state':state,'checkpoint':str(model_path),
        'temperature':TEMP,'samples':len(rows),'valid_tokens':sum(int(r['valid_tokens']) for r in rows),
        'actual_trainer_normalizer':sum(trace_tokens.values()),'token_mask_matches_frozen_completion':True,
        'autocast':False,'tf32':False,'elapsed_seconds':time.perf_counter()-start,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'jsonl':str(path),
    }
    path.with_suffix('.summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return rows


def exact_gain(batch_id, data, focal, ref_rows, now_rows, normalizer, label):
    ref = {str(r['request_id']):r for r in ref_rows}
    cur = {str(r['request_id']):r for r in now_rows}
    ids = {str(r['request_id']) for r in data}
    if len(ref)!=len(data) or len(cur)!=len(data) or set(ref)!=ids or set(cur)!=ids:
        raise RuntimeError('token rows do not exactly cover the frozen batch rollouts')
    batch_before=batch_after=focal_before=focal_after=0.0
    perq=defaultdict(lambda:{'before':0.0,'after':0.0,'tokens':0,'reward0':0,'reward1':0})
    clipped_tokens=all_tokens=0
    max_abs_logratio=0.0
    for r in data:
        rid,qid=str(r['request_id']),str(r['question_id'])
        x=np.asarray(ref[rid]['token_logprobs_fp64'],dtype=np.float64)
        y=np.asarray(cur[rid]['token_logprobs_fp64'],dtype=np.float64)
        n=int(r['completion_tokens'])
        if len(x)!=n or len(y)!=n:
            raise RuntimeError(f'{rid}: exact token/mask mismatch')
        adv=float(r['original_group_advantage'])
        dlp=y-x
        ratio=1.0+np.expm1(dlp)
        if not np.all(np.isfinite(ratio)):
            raise FloatingPointError(f'{rid}: nonfinite ratio')
        clipped=np.clip(ratio,1.0-EPS_LOW,1.0+EPS_HIGH)
        b=float(np.sum(np.full_like(dlp,-adv),dtype=np.float64))
        a=float(np.sum(-np.minimum(ratio*adv,clipped*adv),dtype=np.float64))
        batch_before+=b; batch_after+=a
        perq[qid]['before']+=b; perq[qid]['after']+=a; perq[qid]['tokens']+=n
        perq[qid][f"reward{int(r['train_reward'])}"]+=1
        if qid in focal:
            focal_before+=b; focal_after+=a
        max_abs_logratio=max(max_abs_logratio,float(np.max(np.abs(dlp))))
        clipped_tokens+=int(np.count_nonzero((ratio<1.0-EPS_LOW)|(ratio>1.0+EPS_HIGH)))
        all_tokens+=n
    qrows=[]
    for qid,v in sorted(perq.items()):
        qrows.append({'batch_id':batch_id,'state':label,'question_id':qid,'focal':qid in focal,
            'reward0_rollouts':v['reward0'],'reward1_rollouts':v['reward1'],'valid_tokens':v['tokens'],
            'loss_before_sum':v['before'],'loss_after_sum':v['after'],
            'exact_dapo_gain_global_normalizer':(v['before']-v['after'])/normalizer,
            'exact_dapo_gain_question_token_mean':(v['before']-v['after'])/v['tokens']})
    summary={'batch_id':batch_id,'state':label,'temperature':TEMP,'epsilon_low':EPS_LOW,'epsilon_high':EPS_HIGH,
        'normalizer_tokens':normalizer,'rollouts':len(data),'questions':len(perq),'focal_questions':len(focal),
        'batch_gain':(batch_before-batch_after)/normalizer,
        'focal_gain_global_normalizer':(focal_before-focal_after)/normalizer,
        'loss_before_unweighted':batch_before/normalizer,'loss_after_unweighted':batch_after/normalizer,
        'focal_gain_over_focal_tokens':(focal_before-focal_after)/sum(v['tokens'] for q,v in perq.items() if q in focal),
        'max_abs_logratio':max_abs_logratio,'clipped_token_fraction':clipped_tokens/all_tokens,
        'probability_definition':'FP32 logits; log_softmax(logits/0.6); FP64 reductions',
        'loss_definition':'exact frozen-Step20-reference clipped DAPO; unweighted common evaluation objective',
        'per_question_rows':qrows}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-id', required=True, choices=[f'P{i}' for i in range(2, 9)])
    parser.add_argument('--arm-id', required=True)
    parser.add_argument('--checkpoint-path', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--branch-plan', required=True)
    parser.add_argument('--static-preflight', action='store_true')
    args = parser.parse_args()
    batch_id = str(args.batch_id)
    arm_id = str(args.arm_id)
    if arm_id not in {f'{batch_id}-A{i}' for i in range(1, 6)}:
        parser.error(f'--arm-id must be one of {batch_id}-A1 through {batch_id}-A5')
    checkpoint_path = Path(args.checkpoint_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    input_path=TASK27/'phase0'/batch_id/'frozen_inputs'/f'TASK27_{batch_id}_FROZEN_INPUTS.json'
    frozen=json.loads(input_path.read_text(encoding='utf-8'))
    if frozen.get('batch_id')!=batch_id or frozen.get('T_evaluation_accessed') is not False:
        raise RuntimeError(f'{batch_id}: frozen Train input manifest mismatch')
    data=readj(Path(frozen['frozen_rollout_path']))
    expected={str(r['request_id']) for r in data}
    focal=set(map(str,frozen['focal_question_ids']))
    if len(data)!=256 or len(expected)!=256 or len({str(r['question_id']) for r in data})!=32 or len(focal)!=16:
        raise RuntimeError(f'{batch_id}: frozen Batch/focal manifest mismatch')
    plan_rows=readj(Path(args.branch_plan))
    plan_by_id={str(r['branch_id']):r for r in plan_rows}
    if len(plan_by_id)!=len(plan_rows) or arm_id not in plan_by_id:
        raise RuntimeError(f'{batch_id}: branch missing/duplicated in frozen branch plan')
    weight_map={str(k):float(v) for k,v in plan_by_id[arm_id]['weight_map'].items()}
    if set(weight_map)!=expected or any(not np.isfinite(v) for v in weight_map.values()):
        raise RuntimeError(f'{arm_id}: frozen weight map does not exactly cover the Batch')
    task25_dir=TASK25/'updates'/batch_id
    baseline_trace_path=task25_dir/'branches'/f'{batch_id}-baseline01'/'task22_microsteps.jsonl'
    baseline_trace=readj(baseline_trace_path)
    baseline_rows=[r for s in baseline_trace for r in s.get('rows',[])]
    base_ids=[str(r['request_id']) for r in baseline_rows]
    base_tokens={str(r['request_id']):int(r['tokens']) for r in baseline_rows}
    base_normalizers={int(s['normalizer']) for s in baseline_trace}
    if len(baseline_trace)!=128 or len(baseline_rows)!=256 or set(base_ids)!=expected or len(set(base_ids))!=256:
        raise RuntimeError(f'{batch_id}: reusable Task25 A0 trace does not exactly cover frozen rollouts')
    if len(base_normalizers)!=1 or next(iter(base_normalizers))!=sum(base_tokens.values()):
        raise RuntimeError(f'{batch_id}: reusable A0 global loss normalizer mismatch')
    for r in data:
        rid=str(r['request_id'])
        if base_tokens[rid]!=int(r['completion_tokens']):
            raise RuntimeError(f'{rid}: Task25 A0 loss mask differs from the frozen batch')
    branch_out=out/'branches'/arm_id
    result_path=branch_out/'branch_train_result.json'
    branch_trace_path=branch_out/'task22_microsteps.jsonl'
    if not result_path.is_file() or not branch_trace_path.is_file():
        raise FileNotFoundError(f'{arm_id}: completed branch training result/trace missing')
    branch_result=json.loads(result_path.read_text(encoding='utf-8'))
    if (branch_result.get('status')!='BRANCH_UPDATE_COMPLETE' or branch_result.get('batch_id')!=batch_id or
            int(branch_result.get('global_step_before',-1))!=20 or int(branch_result.get('global_step_after',-1))!=21 or
            Path(branch_result.get('branch_checkpoint',''))!=checkpoint_path):
        raise RuntimeError(f'{arm_id}: actual branch checkpoint/update metadata mismatch')
    branch_trace=readj(branch_trace_path)
    trace_rows=[r for s in branch_trace for r in s.get('rows',[])]
    trace_ids=[str(r['request_id']) for r in trace_rows]
    trace_tokens={str(r['request_id']):int(r['tokens']) for r in trace_rows}
    normalizers={int(s['normalizer']) for s in branch_trace}
    if len(branch_trace)!=128 or len(trace_rows)!=256 or set(trace_ids)!=expected or len(set(trace_ids))!=256:
        raise RuntimeError(f'{arm_id}: actual loss trace does not exactly cover the frozen Batch')
    if len(normalizers)!=1 or next(iter(normalizers))!=sum(trace_tokens.values()):
        raise RuntimeError(f'{arm_id}: actual global loss normalizer mismatch')
    normalizer=next(iter(normalizers))
    if normalizer!=next(iter(base_normalizers)):
        raise RuntimeError(f'{arm_id}: intervention normalizer differs from reused A0 normalizer')
    for r in data:
        rid=str(r['request_id'])
        if trace_tokens[rid]!=int(r['completion_tokens']) or base_tokens[rid]!=trace_tokens[rid]:
            raise RuntimeError(f'{rid}: actual loss mask differs between frozen data and A0/arm traces')
    for row in trace_rows:
        rid=str(row['request_id'])
        if not math.isclose(float(row['weight']),weight_map[rid],rel_tol=0,abs_tol=1e-9):
            raise RuntimeError(f'{arm_id}/{rid}: actual trainer weight differs from frozen plan')
    ref_path=task25_dir/'exact_tokens'/'step20.tokens.jsonl'
    ref=readj(ref_path)
    ref_map={str(r['request_id']):r for r in ref}
    if len(ref_map)!=len(ref) or set(ref_map)!=expected:
        raise RuntimeError(f'{batch_id}: existing Task25 Step20 reference does not exactly cover frozen batch')
    for r in data:
        rid=str(r['request_id'])
        if int(ref_map[rid]['valid_tokens'])!=int(r['completion_tokens']) or len(ref_map[rid]['token_logprobs_fp64'])!=int(r['completion_tokens']):
            raise RuntimeError(f'{rid}: reused Step20 reference mask/token count mismatch')
        if float(ref_map[rid]['temperature'])!=TEMP:
            raise RuntimeError(f'{rid}: reused Step20 reference temperature mismatch')
    a0_ref_path=task25_dir/f'TASK25_{batch_id}_EXACT_GAIN.csv'
    with a0_ref_path.open('r',encoding='utf-8',newline='') as f:
        a0_rows=[r for r in csv.DictReader(f) if r.get('state')==f'{batch_id}-baseline01']
    if len(a0_rows)!=1:
        raise RuntimeError(f'{batch_id}: expected one compatible historical Task25 baseline01 exact gain row')
    a0=a0_rows[0]
    if int(a0['normalizer_tokens'])!=normalizer or float(a0['temperature'])!=TEMP or float(a0['epsilon_low'])!=EPS_LOW or float(a0['epsilon_high'])!=EPS_HIGH:
        raise RuntimeError(f'{batch_id}: Task25 A0 exact objective metadata differs from Task27 frozen protocol')
    a0_batch=float(a0['batch_gain']); a0_focal=float(a0['focal_gain_global_normalizer'])
    if not np.isfinite([a0_batch,a0_focal]).all() or a0_batch==0 or a0_focal==0:
        raise RuntimeError(f'{batch_id}: Task25 A0 gain is zero/nonfinite; relative gate is not identifiable')
    if args.static_preflight:
        print(json.dumps({'status':'CPU_PREFLIGHT_PASS','batch_id':batch_id,'arm_id':arm_id,
            'rollouts':len(data),'normalizer':normalizer,'baseline_batch_gain':a0_batch,
            'baseline_focal_gain':a0_focal,'step20_reference_rows':len(ref_map),
            'target_data_opened':False},ensure_ascii=False,indent=2),flush=True)
        return
    if not (checkpoint_path/'config.json').is_file():
        raise FileNotFoundError(f'checkpoint config missing: {checkpoint_path}')
    import torch
    configure_fp32(torch)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Task27 exact evaluation requires one visible GPU')
    device=torch.device('cuda:0')
    now=evaluate_state(batch_id,arm_id,checkpoint_path,data,trace_tokens,device,torch,out)
    summary=exact_gain(batch_id,data,focal,ref,now,normalizer,arm_id)
    summary['step20_reference_source']=str(ref_path)
    summary['task25_baseline_trace_source']=str(baseline_trace_path)
    summary['task27_actual_loss_trace_source']=str(branch_trace_path)
    summary['a0_reference_source']=str(a0_ref_path)
    summary['a0_reference_state']=str(a0['state'])
    summary['a0_reference_batch_gain']=a0_batch
    summary['a0_reference_focal_gain_global_normalizer']=a0_focal
    summary['batch_relative_gap_vs_a0']=abs(float(summary['batch_gain'])-a0_batch)/abs(a0_batch)
    summary['focal_relative_gap_vs_a0']=abs(float(summary['focal_gain_global_normalizer'])-a0_focal)/abs(a0_focal)
    summary['main_1pct_gate_pass']=bool(summary['batch_relative_gap_vs_a0']<=0.01 and summary['focal_relative_gap_vs_a0']<=0.01)
    summary['sensitivity_0_5pct_gate_pass']=bool(summary['batch_relative_gap_vs_a0']<=0.005 and summary['focal_relative_gap_vs_a0']<=0.005)
    summary['sensitivity_2pct_gate_pass']=bool(summary['batch_relative_gap_vs_a0']<=0.02 and summary['focal_relative_gap_vs_a0']<=0.02)
    summary['comparison_protocol']='same-Batch Task25 baseline01 from Step20; reused only after rollout, optimizer, loss normalizer, epsilon, FP32 reference and token-mask compatibility checks'
    summary['target_data_opened']=False
    qrows=summary.pop('per_question_rows')
    safe_arm=arm_id.replace(f'{batch_id}-','')
    writecsv(out/f'TASK27_{batch_id}_{safe_arm}_EXACT_GAIN.csv',[summary])
    writecsv(out/f'TASK27_{batch_id}_{safe_arm}_PER_QUESTION_EXACT_GAIN.csv',qrows)
    tmp=out/f'TASK27_{batch_id}_{safe_arm}_EXACT_GAIN.json.tmp-{os.getpid()}'
    tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,out/f'TASK27_{batch_id}_{safe_arm}_EXACT_GAIN.json')
    print(json.dumps({'status':'COMPLETE','summary':summary,'per_question_rows':len(qrows)},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
