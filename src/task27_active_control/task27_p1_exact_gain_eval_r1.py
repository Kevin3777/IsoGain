#!/usr/bin/env python3
"""Exact FP32 T=0.6 DAPO evaluation for one Task27 P1 arm against frozen Step20."""
from __future__ import annotations

import csv
import argparse
import json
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


def evaluate_state(state, model_path, data, trace_tokens, device, torch, output_dir):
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
            'batch_id': 'P1', 'state': state, 'request_id': rid,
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
        'status':'COMPLETE','batch_id':'P1','state':state,'checkpoint':str(model_path),
        'temperature':TEMP,'samples':len(rows),'valid_tokens':sum(int(r['valid_tokens']) for r in rows),
        'actual_trainer_normalizer':sum(trace_tokens.values()),'token_mask_matches_frozen_completion':True,
        'autocast':False,'tf32':False,'elapsed_seconds':time.perf_counter()-start,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'jsonl':str(path),
    }
    path.with_suffix('.summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return rows


def exact_gain(data, focal, ref_rows, now_rows, normalizer, label):
    ref = {str(r['request_id']):r for r in ref_rows}
    cur = {str(r['request_id']):r for r in now_rows}
    ids = {str(r['request_id']) for r in data}
    if len(ref)!=256 or len(cur)!=256 or set(ref)!=ids or set(cur)!=ids:
        raise RuntimeError('token rows do not exactly cover the frozen P1 rollouts')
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
        qrows.append({'batch_id':'P1','state':label,'question_id':qid,'focal':qid in focal,
            'reward0_rollouts':v['reward0'],'reward1_rollouts':v['reward1'],'valid_tokens':v['tokens'],
            'loss_before_sum':v['before'],'loss_after_sum':v['after'],
            'exact_dapo_gain_global_normalizer':(v['before']-v['after'])/normalizer,
            'exact_dapo_gain_question_token_mean':(v['before']-v['after'])/v['tokens']})
    summary={'batch_id':'P1','state':label,'temperature':TEMP,'epsilon_low':EPS_LOW,'epsilon_high':EPS_HIGH,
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
    parser.add_argument('--arm-id', required=True)
    parser.add_argument('--checkpoint-path', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    arm_id = str(args.arm_id)
    if arm_id not in {f'P1-A{i}' for i in range(1, 6)}:
        parser.error('--arm-id must be one of P1-A1 through P1-A5')
    checkpoint_path = Path(args.checkpoint_path)
    if not (checkpoint_path / 'config.json').is_file():
        raise FileNotFoundError(f'checkpoint config missing: {checkpoint_path}')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    configure_fp32(torch)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Task27 exact evaluation requires one visible GPU')
    data=readj(TASK25/'rollouts/P1/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl')
    if len(data)!=256 or len({str(r['request_id']) for r in data})!=256:
        raise RuntimeError('expected 256 unique frozen Task25 P1 rollouts')
    man=json.loads((TASK25/'TASK25_INDEPENDENT_BATCH_MANIFEST.json').read_text(encoding='utf-8'))
    batch=next(x for x in man['batches'] if x['batch_id']=='P1')
    focal=set(map(str,batch['focal_question_ids']))
    if len({str(r['question_id']) for r in data})!=32 or len(focal)!=16:
        raise RuntimeError('frozen P1 question/focal manifest mismatch')
    trace_path=TASK27/'updates/P1_debug_a0/branches/P1-A0/task22_microsteps.jsonl'
    trace=readj(trace_path)
    trace_rows=[r for s in trace for r in s.get('rows',[])]
    trace_ids=[str(r['request_id']) for r in trace_rows]
    expected={str(r['request_id']) for r in data}
    trace_tokens={str(r['request_id']):int(r['tokens']) for r in trace_rows}
    normalizers={int(s['normalizer']) for s in trace}
    if len(trace)!=128 or len(trace_rows)!=256 or set(trace_ids)!=expected or len(set(trace_ids))!=256:
        raise RuntimeError('A0 actual-loss trace does not cover the frozen P1 batch exactly')
    if len(normalizers)!=1 or next(iter(normalizers))!=sum(trace_tokens.values()):
        raise RuntimeError('A0 actual global loss normalizer mismatch')
    for r in data:
        if trace_tokens[str(r['request_id'])]!=int(r['completion_tokens']):
            raise RuntimeError(f"{r['request_id']}: actual loss mask mismatch")
    # Reuse the already completed Task25 Step20 FP32 reference for this exact frozen batch.
    # This avoids redundant model inference and preserves the same reference log-probabilities.
    ref_path=TASK25/'updates/P1/exact_tokens/step20.tokens.jsonl'
    ref=readj(ref_path)
    ref_map={str(r['request_id']):r for r in ref}
    if len(ref_map)!=len(ref) or set(ref_map)!=expected:
        raise RuntimeError('existing Task25 Step20 reference does not exactly cover frozen P1')
    for r in data:
        rid=str(r['request_id'])
        if int(ref_map[rid]['valid_tokens'])!=int(r['completion_tokens']) or len(ref_map[rid]['token_logprobs_fp64'])!=int(r['completion_tokens']):
            raise RuntimeError(f'{rid}: reused Step20 reference mask/token count mismatch')
        if float(ref_map[rid]['temperature'])!=TEMP:
            raise RuntimeError(f'{rid}: reused Step20 reference temperature mismatch')
    device=torch.device('cuda:0')
    now=evaluate_state(arm_id,checkpoint_path,data,trace_tokens,device,torch,out)
    summary=exact_gain(data,focal,ref,now,next(iter(normalizers)),arm_id)
    summary['step20_reference_source']=str(ref_path)
    summary['a0_actual_loss_trace_source']=str(trace_path)
    a0_ref_path=DEFAULT_A0_OUT/'TASK27_P1_A0_EXACT_GAIN.json'
    a0=json.loads(a0_ref_path.read_text(encoding='utf-8'))
    a0_batch=float(a0['batch_gain'])
    a0_focal=float(a0['focal_gain_global_normalizer'])
    summary['a0_reference_source']=str(a0_ref_path)
    summary['a0_reference_batch_gain']=a0_batch
    summary['a0_reference_focal_gain_global_normalizer']=a0_focal
    summary['batch_relative_gap_vs_a0']=abs(float(summary['batch_gain'])-a0_batch)/abs(a0_batch)
    summary['focal_relative_gap_vs_a0']=abs(float(summary['focal_gain_global_normalizer'])-a0_focal)/abs(a0_focal)
    summary['main_1pct_gate_pass']=bool(summary['batch_relative_gap_vs_a0']<=0.01 and summary['focal_relative_gap_vs_a0']<=0.01)
    summary['sensitivity_0_5pct_gate_pass']=bool(summary['batch_relative_gap_vs_a0']<=0.005 and summary['focal_relative_gap_vs_a0']<=0.005)
    qrows=summary.pop('per_question_rows')
    safe_arm=arm_id.replace('P1-','')
    writecsv(out/f'TASK27_P1_{safe_arm}_EXACT_GAIN.csv',[summary])
    writecsv(out/f'TASK27_P1_{safe_arm}_PER_QUESTION_EXACT_GAIN.csv',qrows)
    (out/f'TASK27_P1_{safe_arm}_EXACT_GAIN.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'COMPLETE','summary':summary,'per_question_rows':len(qrows)},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
