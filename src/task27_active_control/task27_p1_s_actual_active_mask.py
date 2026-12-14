#!/usr/bin/env python3
"""Measure the frozen S-only active mask from actual Task27 P1 A0 Step21 NLL."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'
TASK27=ART/'task27_active_control'
STEP20=ART/'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
A0=TASK27/'updates/P1_debug_a0/branches/P1-A0/trainer/checkpoint-21'
PROBES=TASK27/'phase0/P1/TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl'
OUT=TASK27/'phase0/P1/anchor_gradients/actual_a0_active_mask'
T25=ART/'task25_pilot1_20261208/scripts'
T19=ART/'task19/pilot1_p0_20261205/scripts'
for p in (str(T25),str(T19)):
    if p not in sys.path: sys.path.insert(0,p)

def readj(p):
    with p.open('r',encoding='utf-8',newline='') as f:
        return [json.loads(line) for line in f if line.strip()]

def append_atomic_jsonl(p,row):
    # One row per file enables safe continuation without shared append races.
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.tmp-{os.getenv("SLURM_JOB_ID",os.getpid())}')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def main():
    import torch
    from task19_fp32_eval import configure_fp32,load_model
    from task25_p1_sensitivity_v3 import logprobs,TEMP
    configure_fp32(torch)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('requires exactly one visible H100')
    probes=readj(PROBES)
    qids=[str(x['question_id']) for x in probes]
    if len(probes)!=19 or len(set(qids))!=19:
        raise RuntimeError('expected 19 frozen unique S probes')
    if any(x.get('source_checkpoint')!='base' or not x.get('semantic_correct_at_base') or int(x.get('reward_at_base',0))!=1 for x in probes):
        raise RuntimeError('probe eligibility changed')
    if any(not x.get('prompt_token_ids') or not x.get('response_token_ids') for x in probes):
        raise RuntimeError('empty fixed S tokens')
    OUT.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0')
    results={}
    for label,path in (('step20',STEP20),('p1_a0_step21',A0)):
        model=load_model(path,torch,device); model.eval()
        state={}; start=time.perf_counter()
        for i,p in enumerate(probes,1):
            qid=str(p['question_id'])
            lp=logprobs(model,p['prompt_token_ids'],p['response_token_ids'],torch,bf16=False)
            nll=float((-lp.double().mean()).detach().cpu())
            state[qid]=nll
            append_atomic_jsonl(OUT/f'{label}_{qid}.jsonl',{
                'question_id':qid,'state':label,'nll':nll,'response_tokens':len(p['response_token_ids']),
                'source_request_id':p['source_request_id'],'temperature':float(TEMP),
                'objective':'FP32 fixed-response token-mean NLL; log_softmax(logits/0.6)',
                'prompt_token_ids':p['prompt_token_ids'],'response_token_ids':p['response_token_ids'],
                'source_checkpoint':str(path),'role':'S'})
            if i%4==0 or i==len(probes):
                print(json.dumps({'event':'S_ACTIVE_NLL_PROGRESS','state':label,'completed':i,
                    'total':len(probes),'elapsed_seconds':time.perf_counter()-start,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated()},ensure_ascii=False),flush=True)
        results[label]=state
        del model; torch.cuda.empty_cache()
    merged=[]
    for p in probes:
        qid=str(p['question_id']); before=results['step20'][qid]; after=results['p1_a0_step21'][qid]
        delta=after-before
        merged.append({'question_id':qid,'source_request_id':p['source_request_id'],
            'step20_nll':before,'p1_a0_step21_nll':after,'actual_delta_nll':delta,
            'active_actual_baseline_damage':bool(delta>0.0),'response_tokens':len(p['response_token_ids']),'role':'S'})
    out_jsonl=OUT/'TASK27_P1_S_A0_ACTUAL_ACTIVE_SET.jsonl'
    tmp=out_jsonl.with_suffix('.jsonl.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for row in merged:
            f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,out_jsonl)
    payload={'status':'COMPLETE','source_version':'task27-p1-s-a0-active-v1',
        'n_questions':len(merged),'active_count':sum(r['active_actual_baseline_damage'] for r in merged),
        'active_question_ids':[r['question_id'] for r in merged if r['active_actual_baseline_damage']],
        'mask_definition':'actual Task27 P1-A0 Step21 FP32 NLL minus Step20 FP32 NLL > 0 on fixed S probes',
        'temperature':float(TEMP),'autocast':False,'target_rows_opened':0,'target_labels_read':False,
        'sealed_data_accessed':False,'jsonl':str(out_jsonl),'rows':merged}
    summary=OUT/'TASK27_P1_S_A0_ACTUAL_ACTIVE_SET_SUMMARY.json'
    stmp=summary.with_suffix('.json.tmp'); stmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8'); os.replace(stmp,summary)
    print(json.dumps({k:v for k,v in payload.items() if k!='rows'},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
