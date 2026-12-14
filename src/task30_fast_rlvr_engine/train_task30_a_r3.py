#!/usr/bin/env python3
"""Task30 single-GPU engineering validation; not a released long-run trainer.
Fresh rollouts, one optimizer step per batch; full-softmax T=1 sampling.
Persistent vLLM reloads a private BF16 snapshot while sleeping.
"""
import argparse
import functools
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_path', required=True)
    p.add_argument('--questions_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--group_size', type=int, default=8)
    p.add_argument('--microbatch_size', type=int, default=2)
    p.add_argument('--max_num_seqs', type=int, default=128)
    p.add_argument('--max_tokens', type=int, default=512)
    p.add_argument('--max_model_len', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=36127)
    p.add_argument('--max_attempts', type=int, default=8)
    p.add_argument('--verify_microbatch_invariance', action='store_true')
    p.add_argument('--grad_rel_tol', type=float, default=0.05)
    p.add_argument('--logprob_mae_tol', type=float, default=0.10)
    p.add_argument('--preflight_only', action='store_true')
    return p.parse_args()

def event(name, **data):
    print(json.dumps({'event': name, **data}, ensure_ascii=False), flush=True)

def load_questions(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = obj['questions'] if isinstance(obj, dict) else obj
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected nonempty questions list')
    result, seen = [], set()
    for row in rows:
        qid = str(row['question_id'])
        if qid in seen:
            raise ValueError('Duplicate question_id: ' + qid)
        seen.add(qid)
        gold = next((row[k] for k in ('answer','ground_truth','gold_answer_reward_only') if row.get(k) is not None), None)
        prompt = row.get('rendered_prompt') or row.get('prompt') or row.get('question')
        if not isinstance(prompt, str) or not prompt.strip() or gold is None or not str(gold).strip():
            raise ValueError('Missing prompt/gold: ' + qid)
        role = str(row.get('role', row.get('split',''))).lower()
        if any(x in role for x in ('test','lockbox','evaluation','retained','calibration','dev','anchor')):
            raise ValueError('Non-training/screen role: ' + qid + ' ' + role)
        result.append({'id': qid, 'prompt': prompt, 'rendered': bool(row.get('rendered_prompt')), 'gold': str(gold)})
    return result

def render(q, tokenizer):
    if q['rendered'] or '<|im_start|>' in q['prompt']:
        return q['prompt']
    return tokenizer.apply_chat_template([
        {'role':'system','content':r'Solve the problem. Put the final answer in \boxed{...}.'},
        {'role':'user','content':q['prompt']}], tokenize=False, add_generation_prompt=True)

def load_scorer():
    for name in ('attempt_r1_4_20261203','attempt_protocol_calibration_20261204'):
        sys.path.insert(0, str(ROOT / 'artifacts/p1b1_v2/task17' / name / 'scripts'))
    import run_protocol_calibration as rpc
    return rpc

def advantage_values(rewards):
    mean = sum(rewards)/len(rewards)
    std = math.sqrt(sum((r-mean)**2 for r in rewards)/(len(rewards)-1))
    return [(r-mean)/(std+1e-4) for r in rewards]

def prepare_batch(items, pad_id, device):
    import torch
    B, L = len(items), max(len(x['ids']) for x in items)
    ids = torch.full((B,L), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    positions, targets, adv, sampled = [], [], [], []
    for j,x in enumerate(items):
        n, p = len(x['ids']), x['prompt_len']
        assert 0 < p < n and len(x['sampled_lp']) == n-p
        ids[j,:n] = torch.tensor(x['ids'], device=device)
        mask[j,:n] = 1
        positions.extend(j*L+k for k in range(p-1,n-1))
        targets.extend(x['ids'][p:])
        adv.extend([x['adv']]*(n-p))
        sampled.extend(x['sampled_lp'])
    return ids, mask, torch.tensor(positions,device=device), torch.tensor(targets,device=device), torch.tensor(adv,dtype=torch.float32,device=device), torch.tensor(sampled,dtype=torch.float32,device=device)

def selected_logprobs(model, ids, mask, positions, targets):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    selected = hidden.reshape(-1, hidden.shape[-1]).index_select(0,positions)
    head = model.get_output_embeddings()
    def calc(h,t):
        logits = head(h).float()
        return logits.gather(1,t[:,None]).squeeze(1) - torch.logsumexp(logits, dim=1)
    # Recompute each head chunk during backward; never materialize B*T*V.
    return torch.cat([checkpoint(calc, selected[i:i+64], targets[i:i+64], use_reentrant=False) for i in range(0,len(targets),64)])

def backward_batch(model, items, pad_id, mb, total):
    import torch
    model.zero_grad(set_to_none=True)
    loss_sum, lp_abs, lp_max, tokens = 0.,0.,0.,0
    for i in range(0,len(items),mb):
        ids, mask, pos, target, adv, sampled = prepare_batch(items[i:i+mb],pad_id,model.device)
        lp = selected_logprobs(model,ids,mask,pos,target)
        if not torch.isfinite(lp).all(): raise RuntimeError('Nonfinite logprobs')
        # Exactly one update on fresh rollouts. Ratio=1 by construction; not a sync test.
        ratio = torch.exp(lp-lp.detach())
        loss = -(ratio*adv).sum()/total
        loss.backward()
        err = (lp.detach()-sampled).abs()
        lp_abs += err.sum().item(); lp_max=max(lp_max,err.max().item()); tokens+=len(target)
        loss_sum += loss.detach().item()
    if tokens != total: raise RuntimeError('Token denominator mismatch')
    return {'loss':loss_sum,'raw_logprob_mae':lp_abs/total,'raw_logprob_max':lp_max,'valid_tokens':tokens}

def check_microbatch(model, items, pad, mb, tolerance):
    import torch
    active = [x for x in items if x['adv'] != 0]
    sub = active[:min(4,len(active))]
    if len(sub)<2: raise RuntimeError('No nonzero advantage microbatch test')
    n=sum(len(x['ids'])-x['prompt_len'] for x in sub)
    backward_batch(model,sub,pad,len(sub),n)
    ref={name:p.grad.detach().cpu().float().clone() for name,p in model.named_parameters() if p.grad is not None}
    backward_batch(model,sub,pad,1,n)
    diff, norm, dot, norm2 = 0.,0.,0.,0.
    for name,p in model.named_parameters():
        if (p.grad is None) != (name not in ref): raise RuntimeError('Gradient coverage mismatch')
        if p.grad is None: continue
        a,b=ref[name],p.grad.detach().cpu().float()
        diff+=(a-b).square().sum().item();norm+=a.square().sum().item()
        norm2+=b.square().sum().item();dot+=(a*b).sum().item()
    model.zero_grad(set_to_none=True)
    if norm<=0 or norm2<=0: raise RuntimeError('Zero reference gradient')
    rel=math.sqrt(diff/norm); cos=dot/math.sqrt(norm*norm2)
    event('MICROBATCH_CHECK',relative_l2=rel,cosine=cos,threshold=tolerance)
    if not math.isfinite(rel) or rel>tolerance: raise RuntimeError('Microbatch tolerance exceeded')
    return {'relative_l2':rel,'cosine':cos}

def read_worker_probes(model, spec):
    # Executed in vLLM worker by public apply_model API. No hashes.
    import torch
    params=dict(model.named_parameters())
    values={}
    for name, indices in spec.items():
        if name not in params: raise RuntimeError('Missing vLLM probe parameter '+name)
        p=params[name].detach().reshape(-1)
        values[name]=p.index_select(0,torch.tensor(indices,device=p.device)).float().cpu().tolist()
    return values

def sync_check(llm, model, spec):
    import torch
    expected=read_worker_probes(model,spec)
    workers=llm.apply_model(functools.partial(read_worker_probes,spec=spec))
    if len(workers)!=1: raise RuntimeError('Expected single TP worker')
    for name,v in expected.items():
        if not torch.equal(torch.tensor(v),torch.tensor(workers[0][name])):
            raise RuntimeError('vLLM weight mismatch: '+name)
    return expected

def write_snapshot(model, tokenizer, path):
    # One BF16 safetensors file (<10GB for both requested models).
    stage=path.with_name(path.name+'_staging')
    if stage.exists(): shutil.rmtree(stage)
    model.save_pretrained(stage,safe_serialization=True,max_shard_size='10GB')
    tokenizer.save_pretrained(stage)
    if not (stage/'model.safetensors').is_file(): raise RuntimeError('Expected single safetensors file')
    if path.exists():
        os.replace(stage/'model.safetensors',path/'model.safetensors')
        shutil.rmtree(stage)
    else: os.rename(stage,path)

def collect_rollouts(llm, tokenizer, questions, args, rpc, attempt):
    from vllm import SamplingParams
    prompts=[]; params=[]
    for j,q in enumerate(questions):
        text=render(q,tokenizer)
        ids=tokenizer.encode(text,add_special_tokens=False)
        if not ids or len(ids)+args.max_tokens>args.max_model_len: raise ValueError('Prompt exceeds context budget: '+q['id'])
        prompts.append({'prompt_token_ids':ids})
        params.append(SamplingParams(n=args.group_size,temperature=1.,top_p=1.,top_k=-1,max_tokens=args.max_tokens,logprobs=1,seed=args.seed+attempt*100000+j))
    outputs=llm.generate(prompts,params,use_tqdm=False)
    items=[]; groups=[]
    if len(outputs)!=len(questions): raise RuntimeError('Missing prompt results')
    for q,request,out in zip(questions,prompts,outputs):
        ids=list(out.prompt_token_ids)
        if ids!=request['prompt_token_ids'] or len(out.outputs)!=args.group_size: raise RuntimeError('Rollout coverage/token mismatch')
        rewards=[]; comps=[]
        for cand in out.outputs:
            fmt,sem,reward,_=rpc.score('C2',cand.text,q['gold'])
            reward=float(reward)
            if reward not in (0.,1.): raise RuntimeError('Nonbinary reward')
            comp=list(cand.token_ids)
            if not comp or cand.logprobs is None or len(cand.logprobs)!=len(comp): raise RuntimeError('Missing completion tokens/logprobs')
            lps=[float(d[t].logprob) for t,d in zip(comp,cand.logprobs)]
            if not all(math.isfinite(x) for x in lps): raise RuntimeError('Nonfinite sampler logprobs')
            comps.append({'ids':ids+comp,'prompt_len':len(ids),'sampled_lp':lps,'reward':reward,'finish_reason':cand.finish_reason,'question_id':q['id'],'format_valid':bool(fmt),'semantic_correct':bool(sem)})
            rewards.append(reward)
        for x,a in zip(comps,advantage_values(rewards)): x['adv']=a
        items.extend(comps);groups.append(sum(rewards))
    return items,groups

def save_recover(model, tokenizer, masters, optimizer, out, step, cursor, args):
    import torch
    from transformers import AutoModelForCausalLM
    folder=out/'ckpt_final'
    model.save_pretrained(folder,safe_serialization=True,max_shard_size='10GB')
    tokenizer.save_pretrained(folder)
    payload={'master':[p.detach().cpu() for p in masters],'optimizer':optimizer.state_dict(),'step':step,'cursor':cursor,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'python_rng':random.getstate(),'args':vars(args)}
    torch.save(payload,folder/'training_state.pt')
    del payload
    state=torch.load(folder/'training_state.pt',map_location='cpu',weights_only=False)
    restored=AutoModelForCausalLM.from_pretrained(folder,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa')
    a,b=model.state_dict(),restored.state_dict()
    model_equal=set(a)==set(b) and all(torch.equal(a[k].detach().cpu(),b[k]) for k in a)
    fresh=[torch.nn.Parameter(x) for x in state['master']]
    fresh_opt=torch.optim.AdamW(fresh,lr=args.lr,weight_decay=0.,foreach=False)
    fresh_opt.load_state_dict(state['optimizer'])
    master_equal=len(fresh)==len(masters) and all(torch.equal(p.detach().cpu(),q.detach()) for p,q in zip(masters,fresh))
    opt_equal=True
    for p,q in zip(masters,fresh):
        sa,sb=optimizer.state[p],fresh_opt.state[q]
        if set(sa)!=set(sb): opt_equal=False;break
        for k,v in sa.items():
            if isinstance(v,torch.Tensor): opt_equal &= torch.equal(v.detach().cpu(),sb[k])
            else: opt_equal &= v==sb[k]
    if fresh_opt.param_groups[0]['lr']!=optimizer.param_groups[0]['lr']: opt_equal=False
    event('CHECKPOINT_RECOVERY_COMPLETED',model_equal=model_equal,master_equal=master_equal,optimizer_equal=bool(opt_equal),step=state['step'],cursor=state['cursor'])
    if not (model_equal and master_equal and opt_equal and state['step']==step and state['cursor']==cursor): raise RuntimeError('Checkpoint mismatch')
    return {'model_equal':model_equal,'master_equal':master_equal,'optimizer_equal':bool(opt_equal)}

def main():
    args=arguments()
    if min(args.steps,args.batch_size,args.microbatch_size,args.max_tokens,args.max_attempts)<1 or args.group_size<2: raise ValueError('Invalid batch/step arguments')
    if not Path(args.model_path).is_dir(): raise FileNotFoundError(args.model_path)
    questions=load_questions(args.questions_path)
    if args.batch_size>len(questions): raise ValueError('Batch exceeds screen question count')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import vllm
    from vllm import LLM
    rpc=load_scorer()
    event('ENVIRONMENT_READY',python=sys.executable,torch=torch.__version__,vllm=vllm.__version__,scorer=rpc.__file__,questions=len(questions))
    if args.preflight_only: return
    if torch.cuda.device_count()!=1: raise RuntimeError('R3 expects one GPU')
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=False)
    snapshot=out/'rollout_snapshot'
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id=tokenizer.eos_token_id
    model=AutoModelForCausalLM.from_pretrained(args.model_path,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa')
    if model.config.model_type!='qwen3': raise RuntimeError('R3 specifically uses Qwen3 decoder body')
    if float(getattr(model.config,'attention_dropout',0.))!=0.: raise RuntimeError('Nonzero attention dropout breaks on-policy smoke')
    write_snapshot(model,tokenizer,snapshot)
    t=time.perf_counter()
    llm=LLM(model=str(snapshot),dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=0.35,max_model_len=args.max_model_len,max_num_seqs=args.max_num_seqs,enable_sleep_mode=True,enable_prefix_caching=False,enforce_eager=True,trust_remote_code=False,seed=args.seed)
    event('VLLM_INITIALIZED',seconds=time.perf_counter()-t)
    # Common, unfused Qwen3 parameters (TP=1). Probe the actual worker, not the input path alone.
    names=dict(model.named_parameters())
    probe_names=[n for n in names if n=='model.embed_tokens.weight' or n=='model.norm.weight' or n.endswith('mlp.down_proj.weight')]
    if len(probe_names)<3: raise RuntimeError('Unexpected Qwen3 parameter layout')
    spec={n:sorted(set([0,names[n].numel()//2,names[n].numel()-1])) for n in probe_names}
    sync_check(llm,model,spec)
    llm.sleep(level=2)
    model.cuda();model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=list(model.parameters())
    masters=[torch.nn.Parameter(p.detach().float().clone()) for p in params]
    optimizer=torch.optim.AdamW(masters,lr=args.lr,weight_decay=0.,foreach=False)
    # Full master and optimizer states are FP32; BF16 execution copy matches sampler snapshot.
    step,cursor,attempt=0,0,0;metrics=[];mbcheck=None
    while step<args.steps and attempt<args.max_attempts:
        start=time.perf_counter();sync_start=time.perf_counter()
        torch.cuda.synchronize();torch.cuda.empty_cache()
        llm.wake_up(tags=['weights']);llm.collective_rpc('reload_weights');sync_check(llm,model,spec);llm.wake_up(tags=['kv_cache'])
        sync_s=time.perf_counter()-sync_start
        event('WEIGHT_SYNC_COMPLETED',policy_step=step,seconds=sync_s)
        batch=[questions[(cursor+i)%len(questions)] for i in range(args.batch_size)]
        cursor+=args.batch_size
        t=time.perf_counter();items,groups=collect_rollouts(llm,tokenizer,batch,args,rpc,attempt);rollout_s=time.perf_counter()-t
        llm.sleep(level=2);attempt+=1
        mixed=sum(0<g<args.group_size for g in groups)
        event('FIRST_ROLLOUT_COMPLETED' if attempt==1 else 'ROLLOUT_COMPLETED',policy_step=step,rollouts=len(items),seconds=rollout_s)
        event('REWARD_COMPLETED',policy_step=step,mixed_groups=mixed,group_correct=groups)
        if mixed==0:
            event('SKIP_ZERO_SIGNAL',attempt=attempt);continue
        total=sum(len(x['ids'])-x['prompt_len'] for x in items)
        if args.verify_microbatch_invariance and mbcheck is None:
            mbcheck=check_microbatch(model,items,tokenizer.pad_token_id,args.microbatch_size,args.grad_rel_tol)
        t=time.perf_counter();m=backward_batch(model,items,tokenizer.pad_token_id,args.microbatch_size,total)
        event('BACKWARD_COMPLETED',**m)
        if m['raw_logprob_mae']>args.logprob_mae_tol: raise RuntimeError('Sampler/trainer raw logprob mismatch')
        optimizer.zero_grad(set_to_none=True)
        for p,master in zip(params,masters):
            if p.grad is not None: master.grad=p.grad.detach().float()
        gn=float(torch.nn.utils.clip_grad_norm_(masters,1.,error_if_nonfinite=True))
        if not math.isfinite(gn) or gn<=0: raise RuntimeError('No finite nonzero gradient')
        # Capture a genuinely changed coordinate in at least one directly comparable worker tensor.
        optimizer.step();model.zero_grad(set_to_none=True);optimizer.zero_grad(set_to_none=True)
        changed=0;changed_probe=None
        with torch.no_grad():
            for name,p,master in zip([n for n,_ in model.named_parameters()],params,masters):
                new=master.to(p.dtype)
                unequal=new.ne(p)
                num=int(unequal.sum().item());changed+=num
                if changed_probe is None and num and name in spec:
                    idx=int(unequal.reshape(-1).to(torch.uint8).argmax().item())
                    spec[name]=sorted(set(spec[name]+[idx]));changed_probe=name
                p.copy_(new)
        if changed<=0 or changed_probe is None: raise RuntimeError('Update not observable in BF16 worker-comparable parameters')
        step+=1;train_s=time.perf_counter()-t
        event('OPTIMIZER_STEP_COMPLETED',step=step,grad_norm=gn,changed_bf16_elements=changed,changed_probe=changed_probe)
        t=time.perf_counter();write_snapshot(model,tokenizer,snapshot);save_s=time.perf_counter()-t
        m.update(step=step,attempt=attempt,mixed_groups=mixed,rollouts=len(items),mean_reward=sum(x['reward'] for x in items)/len(items),truncated=sum(x['finish_reason']=='length' for x in items),rollout_s=rollout_s,train_s=train_s,sync_s=sync_s,snapshot_s=save_s,step_s=time.perf_counter()-start,grad_norm=gn,changed_bf16_elements=changed,peak_trainer_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        metrics.append(m);event('STEP_METRICS',**m)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(m)+'\n')
    if step!=args.steps: raise RuntimeError('Insufficient mixed-reward batches; do not fabricate updates')
    # Confirm final update is actually loaded as well, even if no next rollout is requested.
    torch.cuda.synchronize();torch.cuda.empty_cache()
    llm.wake_up(tags=['weights']);llm.collective_rpc('reload_weights');sync_check(llm,model,spec);llm.wake_up(tags=['kv_cache']);llm.sleep(level=2)
    event('WEIGHT_SYNC_COMPLETED',policy_step=step,final=True)
    recovery=save_recover(model,tokenizer,masters,optimizer,out,step,cursor,args)
    summary={'status':'SMOKE_PASS','steps':metrics,'microbatch':mbcheck,'recovery':recovery,'attempts':attempt,'scope':'single_GPU_screen_smoke_only','sampling':{'temperature':1.,'top_p':1.,'top_k':-1},'truncation':'include generated tokens, record length finishes','advantage':'sample std, epsilon 1e-4','loss':'single fresh batch one update, global completion token normalization','weights':'BF16 execution with FP32 master and AdamW moments','sync':'disk snapshot reload plus actual worker probe, not full tensor audit'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    event('SMOKE_PASS',steps=step,output=str(out))

if __name__=='__main__': main()
