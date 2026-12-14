#!/usr/bin/env python3
"""Task26 A4 Step20 Anchor screen and independent AC probe sampling.

Loads only frozen Anchor/Calibration rows and labels. Evaluation IDs/labels are
not passed to model scoring or branch/predictor fitting in this worker.
"""
from __future__ import annotations
import json, math, os, time
from pathlib import Path
from collections import Counter

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'
SET=ART/'task26_pilot2a_v3/a4/v2_step17_exposed_math'
MODEL=ROOT/'artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
TOKENIZER=ROOT/'models/Qwen3-4B-Base'
OUT=SET/'baseline_step20'
MATH_SCREEN_SEED=2026120801
MATH_PROBE_SEED=2026120802
TEMP=0.6; TOP_P=0.95; TOP_K=0; MAX_NEW=2048
N_SCREEN=16; N_PROBE=8
LABELS=['A','B','C','D']

def read_jsonl(p):
    rows=[]
    if p.exists():
        with p.open(encoding='utf-8',newline='') as f:
            for line in f:
                if line.strip(): rows.append(json.loads(line))
    return rows

def append_group(p, rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f: json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
    os.replace(tmp,p)

def logprob_value(entry, token_id):
    if entry is None: raise RuntimeError('missing prompt_logprobs entry')
    value=entry.get(int(token_id))
    if value is None: raise RuntimeError(f'missing target token {token_id}')
    if hasattr(value,'logprob'): value=value.logprob
    x=float(value)
    if not math.isfinite(x): raise RuntimeError('nonfinite option suffix logprob')
    return x

def softmax(v):
    m=max(v); e=[math.exp(x-m) for x in v]; s=sum(e); return [x/s for x in e]

def main():
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import sys
    # The frozen Math-Verify package exists in the isolated Task16 environment,
    # not the vLLM inference environment. Append that site-packages path only
    # after torch/vLLM are imported, preserving their active runtime versions.
    scorer_site=ART/'task16_p1_direct_grpo/env/lib/python3.12/site-packages'
    if not scorer_site.is_dir(): raise FileNotFoundError(f'Math-Verify scorer environment missing: {scorer_site}')
    sys.path.append(str(scorer_site))
    sys.path[:0]=[str(ART/'task16_p0_2/scripts'),str(ART/'task16_p1_direct_grpo/scripts')]
    from dapo_math_reward_p0_2 import diagnostics, extract_last_boxed
    from task16_p1_runner import reward_text

    sets=json.loads((SET/'TASK26_A4_FROZEN_SETS.json').read_text(encoding='utf-8'))
    items=read_jsonl(SET/'TASK26_A4_FROZEN_ITEMS.jsonl')
    tokrows=read_jsonl(SET/'TASK26_A4_PROMPT_TOKENIZATION.jsonl')
    tok_by={x['question_id']:x for x in tokrows}
    eligible=[x for x in items if x['role'] in {'anchor','calibration'}]
    allowed={x['question_id'] for x in eligible}
    # This R4 worker accepts a physically separated Anchor/Calibration-only file.
    # It never opens the combined scoring labels or any Evaluation label row.
    labels={}
    label_path=SET/'TASK26_A4_SCORING_AC_LABELS.jsonl'
    with label_path.open(encoding='utf-8',newline='') as f:
        for line in f:
            if not line.strip(): continue
            row=json.loads(line)
            if row.get('question_id') in allowed: labels[row['question_id']]=row['gold_value']
    if set(labels)!=allowed: raise RuntimeError('missing Anchor/Calibration scorer labels')
    if not MODEL.is_dir() or not TOKENIZER.is_dir(): raise FileNotFoundError('Step20 model or tokenizer path absent')
    OUT.mkdir(parents=True,exist_ok=True)
    math_anchors=[x for x in eligible if x['task']=='math' and x['role']=='anchor']
    math_ac=[x for x in eligible if x['task']=='math']
    mmlu_ac=[x for x in eligible if x['task']=='nonmath']
    if len(math_anchors)!=32 or len(math_ac)!=48 or len(mmlu_ac)!=48: raise RuntimeError('frozen A4 role sizes mismatch')
    tok=AutoTokenizer.from_pretrained(str(TOKENIZER),local_files_only=True,use_fast=True)
    print(json.dumps({'event':'BOOT','job_id':os.getenv('SLURM_JOB_ID'),'model':str(MODEL),'vllm':'0.21.0','dtype':'bfloat16','math_anchors':len(math_anchors),'math_probe_questions':len(math_ac),'mmlu_anchor_calibration':len(mmlu_ac),'evaluation_qids_loaded_for_scoring':0,'cuda_visible':torch.cuda.device_count()},ensure_ascii=False),flush=True)
    llm=LLM(model=str(MODEL),tokenizer=str(TOKENIZER),dtype='bfloat16',gpu_memory_utilization=0.90,max_model_len=4096,max_num_batched_tokens=16384,max_num_seqs=128,tensor_parallel_size=1,trust_remote_code=False,disable_log_stats=True,seed=MATH_SCREEN_SEED)
    print(json.dumps({'event':'MODEL_LOADED','peak_allocated':int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None}),flush=True)

    # Step20 pre-update screening: 16 fresh C2 rollouts per frozen math Anchor.
    screen_summary=[]
    for qi,item in enumerate(math_anchors):
        qid=item['question_id']; path=OUT/'math_screen'/f'{qid}.jsonl'; prior=read_jsonl(path)
        if prior:
            if len(prior)!=N_SCREEN: raise RuntimeError(f'partial math screen group {qid}; refusing to resample')
            rows=prior
        else:
            inp=list(map(int,tok_by[qid]['prompt_token_ids']))
            seed=MATH_SCREEN_SEED+(int(item['selection_order'])+1)*1009
            params=SamplingParams(n=N_SCREEN,temperature=TEMP,top_p=TOP_P,top_k=TOP_K,max_tokens=MAX_NEW,seed=seed)
            start=time.perf_counter(); out=llm.generate([{'prompt_token_ids':inp}],sampling_params=params,use_tqdm=False)[0]
            if len(out.outputs)!=N_SCREEN: raise RuntimeError(f'{qid}: screen sample count {len(out.outputs)} != {N_SCREEN}')
            rows=[]
            for slot,c in enumerate(out.outputs):
                completion=tok.decode(c.token_ids,skip_special_tokens=True)
                response=reward_text(completion); diag=diagnostics(response,str(labels[qid])); boxed=extract_last_boxed(response)
                reward=int(boxed is not None and bool(diag.get('semantic_correct_from_boxed')))
                rows.append({'request_id':f't26-a4-screen-{qid}-s{seed}-r{slot:02d}','question_id':qid,'task':'math','role':'anchor_screen','screen_seed':seed,'rollout_slot':slot,'checkpoint':'Task17 Step20','protocol':'C2','temperature':TEMP,'top_p':TOP_P,'top_k':TOP_K,'max_new_tokens':MAX_NEW,'completion':completion,'completion_token_ids':list(map(int,c.token_ids)),'completion_tokens':len(c.token_ids),'truncated_at_cap':getattr(c,'finish_reason',None)=='length','format_valid':boxed is not None,'semantic_correct':bool(diag.get('semantic_correct_from_boxed')),'reward':reward,'reward_diagnostics':diag,'scorer':'Task17 dapo_math_reward_p0_2 strict boxed binary','backend':'vLLM 0.21.0','dtype':'bfloat16','generation_seconds':time.perf_counter()-start})
            append_group(path,rows)
        screen_summary.append({'question_id':qid,'n':len(rows),'correct':sum(int(r['reward']) for r in rows),'accuracy':sum(int(r['reward']) for r in rows)/len(rows),'at_least_14_of_16':sum(int(r['reward']) for r in rows)>=14,'status':'one-round screen only; not two-round Strict Stable mastery'})
        print(json.dumps({'event':'SCREEN_GROUP_SAVED','qid':qid,'done':qi+1,'total':len(math_anchors),'correct':screen_summary[-1]['correct'],'tokens':sum(r['completion_tokens'] for r in rows)}),flush=True)
    write_json(OUT/'TASK26_A4_MATH_ANCHOR_SCREEN_SUMMARY.json',{'checkpoint':'Task17 Step20','seed_base':MATH_SCREEN_SEED,'rollouts_per_anchor':N_SCREEN,'summary':screen_summary,'n_questions':len(screen_summary),'strict_stable_mastery_claimed':False})

    # Independent response probes for math Anchor + Calibration, used only for
    # fixed-response NLL/features; retain all samples and first-valid rule.
    probe_summary=[]; fixed=[]
    for qi,item in enumerate(math_ac):
        qid=item['question_id']; path=OUT/'math_probe'/f'{qid}.jsonl'; prior=read_jsonl(path)
        if prior:
            if len(prior)!=N_PROBE: raise RuntimeError(f'partial math probe group {qid}; refusing to resample')
            rows=prior
        else:
            inp=list(map(int,tok_by[qid]['prompt_token_ids']))
            seed=MATH_PROBE_SEED+(int(item['selection_order'])+1)*2017
            params=SamplingParams(n=N_PROBE,temperature=TEMP,top_p=TOP_P,top_k=TOP_K,max_tokens=MAX_NEW,seed=seed)
            start=time.perf_counter(); out=llm.generate([{'prompt_token_ids':inp}],sampling_params=params,use_tqdm=False)[0]
            if len(out.outputs)!=N_PROBE: raise RuntimeError(f'{qid}: probe sample count {len(out.outputs)} != {N_PROBE}')
            rows=[]
            for slot,c in enumerate(out.outputs):
                completion=tok.decode(c.token_ids,skip_special_tokens=True)
                response=reward_text(completion); diag=diagnostics(response,str(labels[qid])); boxed=extract_last_boxed(response)
                reward=int(boxed is not None and bool(diag.get('semantic_correct_from_boxed')))
                rows.append({'request_id':f't26-a4-probe-{qid}-s{seed}-r{slot:02d}','question_id':qid,'task':'math','role':item['role'],'probe_seed':seed,'rollout_slot':slot,'checkpoint':'Task17 Step20','protocol':'C2','temperature':TEMP,'top_p':TOP_P,'top_k':TOP_K,'max_new_tokens':MAX_NEW,'completion':completion,'completion_token_ids':list(map(int,c.token_ids)),'completion_tokens':len(c.token_ids),'truncated_at_cap':getattr(c,'finish_reason',None)=='length','format_valid':boxed is not None,'semantic_correct':bool(diag.get('semantic_correct_from_boxed')),'reward':reward,'reward_diagnostics':diag,'scorer':'Task17 dapo_math_reward_p0_2 strict boxed binary','backend':'vLLM 0.21.0','dtype':'bfloat16','generation_seconds':time.perf_counter()-start})
            append_group(path,rows)
        correct=next((r for r in sorted(rows,key=lambda r:r['rollout_slot']) if r['reward']==1),None)
        if correct:
            fixed.append({'question_id':qid,'task':'math','role':item['role'],'completion':correct['completion'],'completion_token_ids':correct['completion_token_ids'],'source_request_id':correct['request_id'],'source_seed':correct['probe_seed'],'source_rollout_slot':correct['rollout_slot'],'selection_rule':'first semantically correct completion in independent frozen probe stream, ascending rollout_slot','gold_label_used_only_for_verification':True})
        probe_summary.append({'question_id':qid,'role':item['role'],'n':len(rows),'correct':sum(int(r['reward']) for r in rows),'format_valid':sum(bool(r['format_valid']) for r in rows),'truncated':sum(bool(r['truncated_at_cap']) for r in rows),'fixed_correct_response_available':bool(correct)})
        print(json.dumps({'event':'PROBE_GROUP_SAVED','qid':qid,'done':qi+1,'total':len(math_ac),'correct':probe_summary[-1]['correct'],'fixed_response':bool(correct),'tokens':sum(r['completion_tokens'] for r in rows)}),flush=True)
    with (OUT/'TASK26_A4_MATH_FIXED_PROBES.jsonl').open('w',encoding='utf-8',newline='\n') as f:
        for r in fixed: f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    write_json(OUT/'TASK26_A4_MATH_PROBE_SUMMARY.json',{'checkpoint':'Task17 Step20','seed_base':MATH_PROBE_SEED,'rollouts_per_question':N_PROBE,'summary':probe_summary,'fixed_correct_responses_available':len(fixed),'missing_question_ids':[x['question_id'] for x in probe_summary if not x['fixed_correct_response_available']]})

    # MMLU Anchor+Calibration only; conditional sequence scores over the same
    # four option suffixes used by the verified Task18 scorer. Evaluation rows
    # are not evaluated or loaded from the gold-label file.
    mmlu_out=OUT/'TASK26_A4_MMLU_AC_BASELINE.jsonl'; prior={x['question_id']:x for x in read_jsonl(mmlu_out)}
    pending=[x for x in mmlu_ac if x['question_id'] not in prior]
    for base in range(0,len(pending),12):
        chunk=pending[base:base+12]; reqs=[]
        for item in chunk:
            ids=tok_by[item['question_id']]['option_full_token_ids']; plen=tok_by[item['question_id']]['prompt_token_count']
            for label in LABELS: reqs.append((item,label,list(map(int,ids[label])),plen))
        prompts=[{'prompt_token_ids':r[2]} for r in reqs]
        params=SamplingParams(temperature=0.0,top_p=1.0,top_k=0,max_tokens=1,prompt_logprobs=1,seed=MATH_SCREEN_SEED,detokenize=False)
        start=time.perf_counter(); outputs=llm.generate(prompts,sampling_params=params,use_tqdm=False)
        if len(outputs)!=len(reqs): raise RuntimeError('MMLU option scoring output count mismatch')
        grouped={}
        for (item,label,expected,plen),o in zip(reqs,outputs):
            observed=getattr(o,'prompt_token_ids',None)
            if observed is None or list(map(int,observed))!=expected: raise RuntimeError(f'MMLU prompt token mismatch {item["question_id"]}/{label}')
            pl=getattr(o,'prompt_logprobs',None)
            if pl is None or len(pl)!=len(expected): raise RuntimeError('MMLU prompt_logprobs length mismatch')
            ids=tok_by[item['question_id']]['option_suffix_token_ids'][label]
            vals=[logprob_value(pl[pos],expected[pos]) for pos in range(plen,len(expected))]
            if len(vals)!=len(ids): raise RuntimeError('MMLU option suffix length mismatch')
            grouped.setdefault(item['question_id'],{})[label]={'sequence_logprob':sum(vals),'token_logprobs':vals,'suffix_token_ids':ids}
        rows=[]
        for item in chunk:
            qid=item['question_id']; scores=[grouped[qid][l]['sequence_logprob'] for l in LABELS]
            gold=int(labels[qid]); probs=softmax(scores); pred=max(range(4),key=lambda z:scores[z]); margin=scores[gold]-max(scores[i] for i in range(4) if i!=gold)
            rows.append({'request_id':f't26-a4-step20-{item["role"]}-{qid}','question_id':qid,'task':'nonmath','role':item['role'],'checkpoint':'Task17 Step20','subject':item['subject'],'domain':item['domain'],'prompt_template':'Task18 actual-newline Question/choices/Answer protocol','score_definition':'conditional sequence logprob of A/B/C/D followed by newline; option Gold NLL=-log_softmax(four sequence logprobs)[gold]','score_temperature':1.0,'candidate_logprobs':{l:grouped[qid][l]['sequence_logprob'] for l in LABELS},'candidate_token_logprobs':{l:grouped[qid][l]['token_logprobs'] for l in LABELS},'candidate_suffix_token_ids':{l:grouped[qid][l]['suffix_token_ids'] for l in LABELS},'gold_index':gold,'gold_nll':-math.log(probs[gold]),'gold_probability':probs[gold],'gold_margin':margin,'prediction_index':pred,'correct':pred==gold,'backend':'vLLM 0.21.0','dtype':'bfloat16','prompt_logprobs_temperature':'raw model logprobs (score temperature 1.0)','job_id':os.getenv('SLURM_JOB_ID')})
        # Atomic append once per item batch; resume skips complete question IDs.
        prior.update({r['question_id']:r for r in rows})
        tmp=mmlu_out.with_suffix('.jsonl.tmp')
        with tmp.open('w',encoding='utf-8',newline='\n') as f:
            for r in prior.values(): f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,mmlu_out)
        print(json.dumps({'event':'MMLU_AC_SCORED','done':len(prior),'total':len(mmlu_ac),'candidate_sequences':len(reqs),'seconds':time.perf_counter()-start}),flush=True)

    if len(prior)!=len(mmlu_ac): raise RuntimeError(f'MMLU A/C incomplete {len(prior)}/{len(mmlu_ac)}')
    summary={'status':'COMPLETE','checkpoint':'Task17 Step20','math_anchor_screen_q':len(screen_summary),'math_probe_q':len(probe_summary),'math_fixed_correct_response_count':len(fixed),'mmlu_anchor_calibration_q':len(prior),'mmlu_accuracy':sum(bool(x['correct']) for x in prior.values())/len(prior),'mmlu_gold_nll_mean':sum(float(x['gold_nll']) for x in prior.values())/len(prior),'mmlu_roles':dict(Counter(x['role'] for x in prior.values())),'screen_seed_base':MATH_SCREEN_SEED,'probe_seed_base':MATH_PROBE_SEED,'screen_rollouts_per_q':N_SCREEN,'probe_rollouts_per_q':N_PROBE,'sampling':{'temperature':TEMP,'top_p':TOP_P,'top_k':TOP_K,'max_new_tokens':MAX_NEW},'mmlu_score_temperature':1.0,'evaluation_questions_scored':0,'evaluation_gradients_or_damage_read':False,'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated()),'peak_cuda_reserved_bytes':int(torch.cuda.max_memory_reserved()),'job_id':os.getenv('SLURM_JOB_ID')}
    write_json(OUT/'TASK26_A4_ANCHOR_CALIBRATION_SUMMARY.json',summary)
    print(json.dumps({'event':'A4_AC_COMPLETE',**summary},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
