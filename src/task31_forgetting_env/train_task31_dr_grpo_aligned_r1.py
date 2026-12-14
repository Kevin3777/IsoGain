#!/usr/bin/env python3
"""Independent Task31 paper-style Dr.GRPO runner using validated R4.1 primitives."""
from __future__ import annotations
import argparse, gzip, json, math, os, random, signal, shutil, sys, time
from pathlib import Path
import torch

BASE = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
TASK = BASE / 'artifacts/p1b1_v2/task31_forgetting_environment'
sys.path.insert(0, str(TASK / 'src'))
sys.path.insert(0, str(TASK / 'upstream/beyond-chance/examples/agn'))
from drgrpo_core_aligned_r1 import FrozenRandomBatchStream, drgrpo_loss, group_centered_advantages, response_layout
import train_task30_a_r3 as r4
import score as official_score

STOP_REQUESTED = False
def _request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(json.dumps({'event':'SAFE_STOP_REQUESTED','signal':int(signum)}), flush=True)
for _s in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
    signal.signal(_s, _request_stop)

def emit(name, **fields):
    print(json.dumps({'event':name, **fields}, ensure_ascii=False, allow_nan=False), flush=True)

def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def atomic_gzip_jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=4,mtime=0) as gz:
            for row in rows: gz.write((json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
        raw.flush(); os.fsync(raw.fileno())
    os.replace(tmp,path)

def atomic_publish_dir(stage, dest):
    stage,dest=Path(stage),Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    old=dest.with_name(dest.name+'.old')
    if old.exists(): shutil.rmtree(old)
    if dest.exists(): os.replace(dest,old)
    os.replace(stage,dest)
    if old.exists(): shutil.rmtree(old)

def load_questions(path):
    rows=[]; seen=set()
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            q=json.loads(line); qid=str(q['question_id'])
            if qid in seen: raise ValueError('duplicate training question '+qid)
            seen.add(qid)
            if q.get('split_role')!='train': raise ValueError('non-train data passed to trainer '+qid)
            prompt=q.get('rendered_prompt'); gold=q.get('reference_answer')
            if not prompt or not gold: raise ValueError('missing prompt/gold '+qid)
            rows.append({'id':qid,'prompt':prompt,'gold':str(gold),'data_source':str(q.get('data_source','math')),
                         'source_row_index':int(q['source_row_index'])})
    if not rows: raise ValueError('empty training set')
    return rows

def cpu_tree(v):
    if isinstance(v,torch.Tensor): return v.detach().cpu()
    if isinstance(v,dict): return {k:cpu_tree(x) for k,x in v.items()}
    if isinstance(v,list): return [cpu_tree(x) for x in v]
    if isinstance(v,tuple): return tuple(cpu_tree(x) for x in v)
    return v

def exact_tree(a,b):
    if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)): return isinstance(b,type(a)) and len(a)==len(b) and all(exact_tree(x,y) for x,y in zip(a,b))
    return a==b

def save_full_checkpoint(model,tokenizer,masters,optimizer,scheduler,sampler,anchor_index,out,step,cursor,attempt,args,permanent):
    root=out/'checkpoints' if permanent else out/'recovery'
    if permanent:
        dest=root/f'step_{step:06d}'
    else:
        root.mkdir(parents=True,exist_ok=True)
        latest_file=out/'latest_recovery.json'
        latest_rel=json.loads(latest_file.read_text(encoding='utf-8'))['path'] if latest_file.is_file() else ''
        latest_name=Path(latest_rel).name if latest_rel.startswith('recovery/') else ''
        latest_slot=int(latest_name[-1]) if latest_name in ('rolling_0','rolling_1') else None
        slots=[]
        for slot in (0,1):
            folder=root/f'rolling_{slot}'
            try: saved_step=int(json.loads((folder/'complete.json').read_text())['step'])
            except Exception: saved_step=-1
            slots.append((saved_step,slot))
        available=[x for x in slots if x[1]!=latest_slot]
        chosen=min(available or slots)[1]
        dest=root/f'rolling_{chosen}'
    stage=dest.with_name(dest.name+f'.staging.{os.getpid()}')
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True)
    model.save_pretrained(stage,safe_serialization=True,max_shard_size='10GB'); tokenizer.save_pretrained(stage)
    payload={'step':step,'cursor':cursor,'attempt':attempt,'masters':[m.detach().cpu() for m in masters],
             'optimizer':cpu_tree(optimizer.state_dict()),'scheduler':scheduler.state_dict(),'sampler':sampler.state_dict(),
             'anchor_index':anchor_index,'rng_python':random.getstate(),'rng_torch':torch.get_rng_state(),
             'rng_cuda':torch.cuda.get_rng_state_all(),'args':vars(args)}
    torch.save(payload,stage/'trainer_state.pt')
    with (stage/'trainer_state.pt').open('rb') as f: os.fsync(f.fileno())
    with (stage/'complete.json').open('w',encoding='utf-8') as f:
        json.dump({'complete':True,'step':step,'cursor':cursor,'attempt':attempt,'permanent':permanent},f); f.flush(); os.fsync(f.fileno())
    atomic_publish_dir(stage,dest)
    atomic_json(out/'latest_recovery.json',{'path':str(dest.relative_to(out)),'step':step,'cursor':cursor,'attempt':attempt})
    return dest

def restore_full_checkpoint(path,model,masters,optimizer,scheduler,sampler):
    payload=torch.load(path/'trainer_state.pt',map_location='cpu',weights_only=False)
    # The saved HF model must match the FP32 master state after BF16 conversion.
    for p,m in zip(model.parameters(),payload['masters']):
        if not torch.equal(p.detach().cpu(),m.to(dtype=p.dtype)):
            raise RuntimeError('loaded model weight differs from saved FP32 master cast')
    for m,saved in zip(masters,payload['masters']): m.data.copy_(saved.to(m.device,dtype=m.dtype))
    optimizer.load_state_dict(payload['optimizer']); scheduler.load_state_dict(payload['scheduler']); sampler.load_state_dict(payload['sampler'])
    random.setstate(payload['rng_python']); torch.set_rng_state(payload['rng_torch']); torch.cuda.set_rng_state_all(payload['rng_cuda'])
    checks={'model_vs_master_cast':True,'master_state':all(torch.equal(m.detach().cpu(),s) for m,s in zip(masters,payload['masters'])),
            'optimizer_state':exact_tree(cpu_tree(optimizer.state_dict()),payload['optimizer']),
            'scheduler_state':exact_tree(scheduler.state_dict(),payload['scheduler']),
            'sampler_state':exact_tree(sampler.state_dict(),payload['sampler']),
            'rng_cpu':torch.equal(torch.get_rng_state(),payload['rng_torch']),
            'rng_cuda':all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(torch.cuda.get_rng_state_all(),payload['rng_cuda']))}
    checks['anchor_state']=isinstance(payload.get('anchor_index'),dict)
    if not all(checks.values()): raise RuntimeError('checkpoint restoration check failed: '+repr(checks))
    return payload,payload['anchor_index'],checks

def save_lightweight_eval_checkpoint(model, tokenizer, out, step, run_id=''):
    dest = out / 'eval_checkpoints' / f'step_{step:06d}'
    ready_file = dest / 'EVAL_READY.json'
    if ready_file.exists():
        meta = json.loads(ready_file.read_text(encoding='utf-8'))
        if meta.get('run_id') == run_id:
            return dest
        raise RuntimeError(f'eval checkpoint conflict at {dest}: existing run_id={meta.get("run_id")} != {run_id}')
    stage = dest.parent / f'.tmp_eval_{step:06d}_{os.getpid()}'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    model.save_pretrained(stage, safe_serialization=True, max_shard_size='10GB')
    tokenizer.save_pretrained(stage)
    atomic_json(stage / 'EVAL_READY.json', {'step': step, 'run_id': run_id, 'kind': 'lightweight_eval_checkpoint'})
    atomic_publish_dir(stage, dest)
    return dest

def write_sync_snapshot(model,tokenizer,path):
    stage=path.with_name(path.name+f'.staging.{os.getpid()}')
    if stage.exists(): shutil.rmtree(stage)
    stage.mkdir(parents=True); model.save_pretrained(stage,safe_serialization=True,max_shard_size='10GB'); tokenizer.save_pretrained(stage)
    atomic_publish_dir(stage,path)

def sync_spec(model):
    params=dict(model.named_parameters()); names=[n for n,p in params.items() if p.numel() and
        (n in ('model.embed_tokens.weight','model.norm.weight') or n.endswith('.mlp.down_proj.weight'))]
    if len(names)<3: raise RuntimeError('unexpected Qwen3 parameter layout')
    return {n:sorted(set([0,params[n].numel()//2,params[n].numel()-1])) for n in names[:8]}

def selected_logprobs(model,ids,attention,positions,targets):
    from torch.utils.checkpoint import checkpoint
    hidden=model.model(input_ids=ids,attention_mask=attention,use_cache=False).last_hidden_state
    selected=hidden.reshape(-1,hidden.shape[-1]).index_select(0,positions); head=model.get_output_embeddings()
    def calc(h,t):
        logits=head(h).float()
        return logits.gather(1,t[:,None]).squeeze(1)-torch.logsumexp(logits,dim=1)
    return torch.cat([checkpoint(calc,selected[i:i+64],targets[i:i+64],use_reentrant=False) for i in range(0,len(targets),64)])

def backward_full_batch(model,items,pad_id,micro_responses,args):
    model.zero_grad(set_to_none=True); loss_sum=0.; count=0; lp_abs=0.; ratio_total=0.; ratio_min=float('inf'); ratio_max=0.
    for start in range(0,len(items),micro_responses):
        chunk=items[start:start+micro_responses]
        ids,attention,positions,targets,old,adv=response_layout(chunk,pad_id,model.device)
        current=selected_logprobs(model,ids,attention,positions,targets)
        mode_lp = getattr(args, 'old_logprob_mode', None) or 'vllm_sampled'
        if mode_lp == 'vllm_sampled':
            obj_old = old
        elif mode_lp == 'actor_recomputed':
            with torch.no_grad():
                obj_old = selected_logprobs(model,ids,attention,positions,targets)
        elif mode_lp == 'current_detach':
            obj_old = current.detach()
        else:
            raise ValueError(f'unsupported old_logprob_mode: {mode_lp}')
        valid=torch.ones_like(current,dtype=torch.float32)
        loss,ratio,_,dual_mask=drgrpo_loss(
            current,obj_old,adv,valid,args.fixed_denominator,args.clip_range,
            objective_mode=args.objective_mode,clip_ratio_c=args.clip_ratio_c,log_ratio_clamp=args.log_ratio_clamp)
        if not torch.isfinite(loss) or not torch.isfinite(current).all() or not torch.isfinite(ratio).all(): raise FloatingPointError('nonfinite DrGRPO objective')
        loss.backward(); loss_sum+=float(loss.detach()); count+=len(current)
        lp_abs+=float((current.detach()-old).abs().sum()); ratio_total+=float(ratio.sum()); ratio_min=min(ratio_min,float(ratio.min())); ratio_max=max(ratio_max,float(ratio.max()))
    if count==0: raise RuntimeError('no response token loss positions')
    return {'policy_loss':loss_sum,'valid_response_tokens':count,'sampler_trainer_logprob_mae':lp_abs/count,
            'ratio_mean':ratio_total/count,'ratio_min':ratio_min,'ratio_max':ratio_max}

def collect_batch(llm,tokenizer,batch,args,update_index,attempt):
    from vllm import SamplingParams
    prompts=[];params=[];seeds=[];prompt_ids=[]
    for j,q in enumerate(batch):
        pids=tokenizer.encode(q['prompt'],add_special_tokens=False)
        if not pids or len(pids)>args.max_prompt_length or len(pids)+args.max_response_length>args.max_model_len:
            raise ValueError(f'prompt exceeds frozen token budget: {q["id"]}/{len(pids)}')
        seed=args.seed+update_index*1_000_000+j*100; seeds.append(seed); prompt_ids.append(pids)
        prompts.append({'prompt_token_ids':pids})
        params.append(SamplingParams(n=args.group_size,temperature=args.temperature,top_p=args.top_p,top_k=args.top_k,
                                     max_tokens=args.max_response_length,logprobs=1,seed=seed))
    outs=llm.generate(prompts,params,use_tqdm=False)
    if len(outs)!=len(batch): raise RuntimeError('vLLM request count mismatch')
    items=[];group_rows=[];anchors=[];lengths=[]
    for q,pids,seed,out in zip(batch,prompt_ids,seeds,outs):
        if list(out.prompt_token_ids)!=pids or len(out.outputs)!=args.group_size: raise RuntimeError('prompt token/group count mismatch')
        per=[]; rewards=[]
        for ri,cand in enumerate(out.outputs):
            comp=list(cand.token_ids)
            if not comp or cand.logprobs is None or len(cand.logprobs)!=len(comp): raise RuntimeError('missing sampled token logprobs')
            old=[]
            for tid,dist in zip(comp,cand.logprobs):
                entry=dist.get(tid) if hasattr(dist,'get') else dist[tid]
                if entry is None: raise RuntimeError('sampled token absent from sampler logprobs')
                old.append(float(entry.logprob))
            detail=official_score.score_detail(q['data_source'],cand.text,q['gold']); reward=float(detail['score'])
            if reward not in (0.,1.): raise RuntimeError('official MATH reward is not binary')
            it={'question_id':q['id'],'source_row_index':q['source_row_index'],'prompt':q['prompt'],'prompt_token_ids':pids,
                'response_token_ids':comp,'ids':pids+comp,'prompt_len':len(pids),'old_lp':old,'completion_mask':[1]*len(comp),
                'rollout_index':ri,'update_index':update_index,'attempt':attempt,'sampling_seed':seed,'generated_text':cand.text,
                'extracted_answer':detail.get('pred'),'answer_tier':detail.get('tier'),'format_valid':detail.get('tier') is not None,
                'semantic_correct':bool(reward),'reference_answer':q['gold'],'reward':reward,'finish_reason':cand.finish_reason,
                'response_token_count':len(comp),'truncated':cand.finish_reason=='length',
                'scoring_metadata':{'scorer':'official beyond-chance examples/agn/score.py','data_source':q['data_source'],'numeric':detail.get('numeric')}}
            rewards.append(reward);per.append(it);lengths.append(len(comp))
        advantages=group_centered_advantages(rewards,args.group_size)
        for row,a in zip(per,advantages): row['adv']=a
        items.extend(per); group_rows.append({'question_id':q['id'],'correct':int(sum(rewards)),'rewards':rewards})
        if sum(rewards)==args.group_size:
            anchors.append({'question_id':q['id'],'policy_step':update_index+1,'acquisition_step':update_index+1,
                            'group_size':args.group_size,'group_correct':args.group_size,'prompt':q['prompt'],'prompt_token_ids':pids,
                            'reference_answer':q['gold'],'rollouts':[{'rollout_index':x['rollout_index'],'response_token_ids':x['response_token_ids'],
                            'generated_text':x['generated_text'],'reward':x['reward'],'finish_reason':x['finish_reason'],
                            'response_length':x['response_token_count'],'sampling_seed':seed,'semantic_correct':x['semantic_correct'],
                            'format_valid':x['format_valid']} for x in per]})
    return items,group_rows,anchors,lengths

def update_anchor_index(index,events,step):
    for row in events:
        qid=row['question_id']
        if qid not in index: index[qid]={'first_acquisition_step':step,'latest_acquisition_step':step,'all_correct_events':1}
        else: index[qid]['latest_acquisition_step']=step; index[qid]['all_correct_events']+=1

def validate_aligned_config_and_paths(args, out):
    if args.objective_mode == 'official_aligned' and not args.old_logprob_mode:
        raise ValueError('official_aligned requires explicit --old_logprob_mode (NOT_VERIFIED cannot silently fall back)')
    out_res = out.resolve()
    ext_ckpt = getattr(args, 'resume_from_checkpoint', '') or ''
    if ext_ckpt:
        ext_res = Path(ext_ckpt).resolve()
        if ext_res == out_res or out_res in ext_res.parents or ext_res in out_res.parents:
            raise ValueError(f'output_dir {out_res} must be isolated from external checkpoint {ext_res}')
    latest_file = out_res / 'latest_recovery.json'
    config_path = out_res / 'run_config.json'
    eval_steps_list = sorted({int(x) for x in args.eval_steps.split(',') if x.strip()}) if getattr(args, 'eval_steps', '') else []
    eff_old_lp = args.old_logprob_mode or ('vllm_sampled' if args.objective_mode == 'original' else 'NOT_VERIFIED')
    out_identity = getattr(args, 'output_run_identity', '') or f"{args.run_id}-{args.objective_mode}"

    if args.resume or latest_file.is_file():
        if not args.resume:
            raise FileExistsError('run output already contains configuration/recovery; use --resume explicitly')
        if not latest_file.is_file() or not config_path.is_file():
            raise FileNotFoundError('resume requested without latest_recovery.json or run_config.json')
        latest_meta = json.loads(latest_file.read_text(encoding='utf-8'))
        effective_resume = str((out_res / latest_meta['path']).resolve())
        start_mode = 'self_resume'
        frozen = json.loads(config_path.read_text(encoding='utf-8'))
        for k, expected in [
            ('objective_mode', args.objective_mode),
            ('old_logprob_mode', eff_old_lp),
            ('clip_ratio_c', args.clip_ratio_c),
            ('log_ratio_clamp', args.log_ratio_clamp),
            ('length_protection_mode', args.length_protection_mode),
            ('eval_steps', eval_steps_list),
            ('eval_every', args.eval_every),
        ]:
            if frozen.get(k) != expected:
                raise ValueError(f'resume configuration differs on {k}: {frozen.get(k)} != {expected}')
        initial_step = frozen.get('initial_step', 0)
        parent_ckpt = frozen.get('parent_checkpoint')
    elif ext_ckpt:
        ext_res = Path(ext_ckpt).resolve()
        comp_file = ext_res / 'complete.json'
        if not comp_file.is_file():
            raise FileNotFoundError(f'external checkpoint missing complete.json: {comp_file}')
        comp_meta = json.loads(comp_file.read_text(encoding='utf-8'))
        initial_step = int(comp_meta['step'])
        effective_resume = str(ext_res)
        start_mode = 'external_branch'
        parent_ckpt = str(ext_res)
    else:
        effective_resume = ''
        start_mode = 'fresh'
        initial_step = 0
        parent_ckpt = None

    run_cfg = {
        'objective_mode': args.objective_mode,
        'old_logprob_mode': eff_old_lp,
        'clip_ratio_c': args.clip_ratio_c,
        'log_ratio_clamp': args.log_ratio_clamp,
        'length_protection_mode': args.length_protection_mode,
        'eval_steps': eval_steps_list,
        'eval_every': args.eval_every,
        'parent_checkpoint': parent_ckpt,
        'initial_step': initial_step,
        'output_run_identity': out_identity,
        'start_mode': start_mode,
    }
    return effective_resume, eval_steps_list, run_cfg

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run_id',required=True,choices=['T31-H','T31-N','T31-N-ALIGNED-FRESH-S0','T31-N-ALIGNED-FRESH-S1','T31-N-ALIGNED-FRESH-S2']); p.add_argument('--model_path',required=True)
    p.add_argument('--questions_path',required=True); p.add_argument('--output_dir',required=True); p.add_argument('--lr',type=float,required=True)
    p.add_argument('--target_steps',type=int,default=900); p.add_argument('--batch_size',type=int,default=64); p.add_argument('--group_size',type=int,default=8)
    p.add_argument('--response_normalization_length',type=int,default=2048); p.add_argument('--micro_responses',type=int,default=8)
    # Upstream sets 1024, but the frozen 3,504-row MATH train pool has one 1,059-token prompt.
    # Use the observed maximum to retain the entire frozen pool without truncating that example.
    p.add_argument('--max_prompt_length',type=int,default=1059); p.add_argument('--max_response_length',type=int,default=2048)
    p.add_argument('--max_model_len',type=int,default=4096); p.add_argument('--max_num_seqs',type=int,default=128)
    p.add_argument('--gpu_memory_utilization',type=float,default=.35); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--temperature',type=float,default=1.); p.add_argument('--top_p',type=float,default=1.); p.add_argument('--top_k',type=int,default=-1)
    p.add_argument('--clip_range',type=float,default=.2); p.add_argument('--save_every',type=int,default=10)
    p.add_argument('--objective_mode',choices=['original','official_aligned'],default='original')
    p.add_argument('--old_logprob_mode',choices=['vllm_sampled','actor_recomputed','current_detach'],default=None)
    p.add_argument('--clip_ratio_c',type=float,default=None)
    p.add_argument('--log_ratio_clamp',type=float,default=None)
    p.add_argument('--length_protection_mode',choices=['strict','warning_only'],default='strict')
    p.add_argument('--eval_every',type=int,default=20)
    p.add_argument('--eval_steps',type=str,default='')
    p.add_argument('--resume_from_checkpoint',type=str,default='')
    p.add_argument('--output_run_identity',type=str,default='')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--permanent_steps',default='100,200,300,400,600,900'); p.add_argument('--resume',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    args=p.parse_args(); args.fixed_denominator=args.batch_size*args.group_size*args.response_normalization_length
    if (args.batch_size,args.group_size,args.response_normalization_length,args.fixed_denominator)!=(64,8,2048,1048576): raise ValueError('frozen Dr.GRPO batch/denominator changed')
    if args.lr not in (3e-6,1e-6) or args.seed not in (0, 1, 2): raise ValueError('only authorized LR and seed are permitted')
    if args.save_every<1: raise ValueError('save_every must be positive')
    out=Path(args.output_dir).resolve()
    effective_resume, eval_steps_list, run_cfg = validate_aligned_config_and_paths(args, out)
    questions=load_questions(args.questions_path); out.mkdir(parents=True,exist_ok=True)
    if not Path(args.model_path).is_dir(): raise FileNotFoundError(args.model_path)
    if args.plan_only:
        plan_payload = {'effective_resume': effective_resume, 'eval_steps_list': eval_steps_list, 'run_cfg': run_cfg}
        atomic_json(out / 'launch_plan.json', {**run_cfg, 'run_id': args.run_id, 'lr': args.lr, 'seed': args.seed})
        emit('PLAN_ONLY_READY', **plan_payload)
        return
    if args.preflight_only:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True,trust_remote_code=False)
        lens=[len(tok.encode(q['prompt'],add_special_tokens=False)) for q in questions]
        too_long=sum(n>args.max_prompt_length or n+args.max_response_length>args.max_model_len for n in lens)
        if too_long: raise ValueError(f'{too_long} prompts exceed frozen token/context limits')
        atomic_json(out/'preflight.json',{'run_id':args.run_id,'lr':args.lr,'seed':args.seed,'train_questions':len(questions),
            'batch_size':args.batch_size,'group_size':args.group_size,'responses_per_update':args.batch_size*args.group_size,
            'response_cap':args.max_response_length,'fixed_denominator':args.fixed_denominator,'prompt_tokens_min':min(lens),
            'prompt_tokens_p95':sorted(lens)[int(.95*(len(lens)-1))],'prompt_tokens_max':max(lens),'out_of_budget':too_long})
        emit('CPU_PREFLIGHT_PASS',run_id=args.run_id,questions=len(questions),responses_per_update=args.batch_size*args.group_size,
             fixed_denominator=args.fixed_denominator,prompt_tokens_max=max(lens),output_dir=str(out))
        return
    config_path=out/'run_config.json'
    if not args.resume and (config_path.exists() or (out/'latest_recovery.json').exists()):
        raise FileExistsError('run output already contains a configuration/recovery; use --resume explicitly')
    if args.resume:
        if not config_path.is_file(): raise FileNotFoundError('resume run_config.json missing')
        frozen=json.loads(config_path.read_text(encoding='utf-8'))
        if frozen.get('run_id')!=args.run_id or float(frozen.get('lr'))!=args.lr or int(frozen.get('seed'))!=args.seed:
            raise ValueError('resume configuration differs from frozen run identity/LR/seed')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from vllm import LLM
    if torch.cuda.device_count()!=1: raise RuntimeError('single-GPU Task31 runner required')
    gpu=torch.cuda.get_device_properties(0); random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    tokenizer=AutoTokenizer.from_pretrained(args.model_path,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id=tokenizer.eos_token_id
    latest_file=out/'latest_recovery.json'; resume_dir=Path(effective_resume) if effective_resume else None
    model_source=resume_dir if resume_dir else Path(args.model_path)
    model=AutoModelForCausalLM.from_pretrained(model_source,torch_dtype=torch.bfloat16,local_files_only=True,
                                                attn_implementation='sdpa',trust_remote_code=False)
    if model.config.model_type!='qwen3': raise RuntimeError('expected Qwen3 base architecture')
    model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    sync_snapshot=out/'sync_snapshot'; write_sync_snapshot(model,tokenizer,sync_snapshot)
    llm=LLM(model=str(sync_snapshot),tokenizer=str(sync_snapshot),dtype='bfloat16',tensor_parallel_size=1,
             gpu_memory_utilization=args.gpu_memory_utilization,max_model_len=args.max_model_len,max_num_seqs=args.max_num_seqs,
             enable_sleep_mode=True,enable_prefix_caching=False,enforce_eager=True,trust_remote_code=False,seed=args.seed)
    spec=sync_spec(model); r4.sync_check(llm,model,spec); llm.sleep(level=2)
    model=model.to('cuda'); model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=list(model.parameters()); masters=[torch.nn.Parameter(x.detach().float().clone()) for x in params]
    optimizer=torch.optim.AdamW(masters,lr=args.lr,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda _:1.0)
    sampler=FrozenRandomBatchStream(len(questions),args.batch_size,args.seed)
    step=cursor=attempt=0; anchor_index={}
    if resume_dir:
        payload,anchor_index,restore_checks=restore_full_checkpoint(resume_dir,model,masters,optimizer,scheduler,sampler)
        step=int(payload['step']); cursor=int(payload['cursor']); attempt=int(payload['attempt'])
        if run_cfg['start_mode'] == 'external_branch':
            comp = json.loads((resume_dir / 'complete.json').read_text(encoding='utf-8'))
            if not comp.get('complete', True) or int(comp['step']) != step or ('cursor' in comp and int(comp['cursor']) != cursor):
                raise RuntimeError('external checkpoint complete.json mismatch')
        else:
            if step!=int(latest_file.read_text(encoding='utf-8') and json.loads(latest_file.read_text(encoding='utf-8'))['step']): raise RuntimeError('latest recovery pointer mismatch')
        emit('RECOVERY_RESTORED',step=step,cursor=cursor,attempt=attempt,checks=restore_checks,sampler_epoch=sampler.epoch,
             sampler_offset=sampler.offset,anchor_count=len(anchor_index),optimizer_steps=int(optimizer.state[next(iter(optimizer.state))]['step'].item()) if optimizer.state else 0)
        # Preserve every generated attempt; committed training metrics stop at the restored optimizer boundary.
        import re
        seen_attempts=[]
        for f in (out/'rollouts').glob('update_*_attempt_*.jsonl.gz'):
            m=re.match(r'update_\d+_attempt_(\d+)\.jsonl\.gz$',f.name)
            if m: seen_attempts.append(int(m.group(1)))
        attempt=max([attempt]+seen_attempts)
        if (out/'metrics.jsonl').exists():
            kept=[]
            for line in (out/'metrics.jsonl').read_text(encoding='utf-8').splitlines():
                try:
                    if int(json.loads(line).get('global_step',0))<=step: kept.append(line)
                except Exception: continue
            tmp=out/'metrics.jsonl.tmp'; tmp.write_text('\n'.join(kept)+('\n' if kept else ''),encoding='utf-8'); os.replace(tmp,out/'metrics.jsonl')
        write_sync_snapshot(model,tokenizer,sync_snapshot)
    if run_cfg['start_mode'] in ('fresh', 'external_branch'):
        atomic_json(out/'run_config.json',{**run_cfg,'run_id':args.run_id,'lr':args.lr,'seed':args.seed,'target_steps':args.target_steps,
            'batch_size':args.batch_size,'group_size':args.group_size,'fixed_denominator':args.fixed_denominator,'max_response_length':args.max_response_length,
            'max_prompt_length':args.max_prompt_length,
            'prompt':'raw official rendered MATH prompt; no chat template and no synthetic BOS',
            'reward':'official beyond-chance examples/agn/score.py, strict binary MATH correctness',
            'optimizer':{'type':'AdamW','betas':[.9,.999],'eps':1e-8,'weight_decay':.01,'global_clip':1.,'scheduler':'constant'},
            'objective':'Dr.GRPO; group-centred binary rewards; no std normalization; no KL; no entropy; no dynamic resampling',
            'sampling':{'temperature':args.temperature,'top_p':args.top_p,'top_k':args.top_k,'max_tokens':args.max_response_length,
                        'seed_rule':'run_seed + zero_based_update*1_000_000 + prompt_position*100'},
            'micro_responses':args.micro_responses,'attention':'PyTorch SDPA','dtype':'BF16 policy with FP32 master/AdamW',
            'length_runaway_rule':{'status':'local engineering stop rule; paper v1 supplies no numeric threshold',
                                   'consecutive_updates':3,'mean_completion_tokens_at_least':int(.9*args.max_response_length),
                                   'truncation_fraction_at_least':.5}})
    permanent={int(x) for x in args.permanent_steps.split(',') if x.strip()}
    if step==0 and not (out/'checkpoints/step_000000_reference.json').exists():
        atomic_json(out/'checkpoints/step_000000_reference.json',{'step':0,'shared_base_model':str(Path(args.model_path).resolve()),
            'optimizer_state':'fresh AdamW initialized on first process','seed':args.seed,'lr':args.lr})
    emit('TRAINER_READY',run_id=args.run_id,step=step,cursor=cursor,attempt=attempt,python=sys.executable,torch=torch.__version__,
         model_type=model.config.model_type,dtype=str(next(model.parameters()).dtype),attention_impl=getattr(model.config,'_attn_implementation',None),
         gradient_checkpointing=model.is_gradient_checkpointing,gpu=gpu.name,gpu_total_gib=gpu.total_memory/2**30,
         prompts=len(questions),fixed_denominator=args.fixed_denominator)
    recent_metrics=[]
    if (out/'metrics.jsonl').is_file():
        for line in (out/'metrics.jsonl').read_text(encoding='utf-8').splitlines():
            try:
                row=json.loads(line)
                if int(row.get('global_step',0))<=step: recent_metrics.append(row)
            except Exception: pass
    instability=False
    if (out/'algorithmic_instability.json').is_file():
        emit('ALGORITHMIC_INSTABILITY_PREVIOUSLY_FLAGGED',path=str(out/'algorithmic_instability.json'))
        raise SystemExit(20)
    while step<args.target_steps:
        update_index=step; indices=sampler.next_indices(); batch=[questions[i] for i in indices]; cursor+=len(batch)
        atomic_json(out/'updates'/f'step_{step+1:06d}_input.json',{'run_id':args.run_id,'policy_step':step+1,'sampler_epoch':sampler.epoch,
            'sampler_offset':sampler.offset,'question_ids':[q['id'] for q in batch],'source_row_indices':[q['source_row_index'] for q in batch],
            'prompts':[q['prompt'] for q in batch],'sampling_seeds':[args.seed+update_index*1_000_000+j*100 for j in range(args.batch_size)]})
        start=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t=time.perf_counter(); llm.wake_up(tags=['weights']); llm.collective_rpc('reload_weights'); r4.sync_check(llm,model,spec); llm.wake_up(tags=['kv_cache']); sync_s=time.perf_counter()-t
        t=time.perf_counter(); items,groups,anchor_events,lengths=collect_batch(llm,tokenizer,batch,args,update_index,attempt+1); generation_s=time.perf_counter()-t
        llm.sleep(level=2); attempt+=1
        atomic_gzip_jsonl(out/'rollouts'/f'update_{step+1:06d}_attempt_{attempt:06d}.jsonl.gz',items)
        atomic_gzip_jsonl(out/'anchors'/f'step_{step+1:06d}_attempt_{attempt:06d}.jsonl.gz',anchor_events)
        update_anchor_index(anchor_index,anchor_events,step+1)
        rewards=[x['reward'] for x in items]; mixed=sum(0<g['correct']<args.group_size for g in groups)
        allright=sum(g['correct']==args.group_size for g in groups); allwrong=sum(g['correct']==0 for g in groups)
        sorted_lengths=sorted(lengths); p95=sorted_lengths[min(len(sorted_lengths)-1,int(.95*(len(sorted_lengths)-1)))]
        emit('ROLLOUT_COMPLETED',step=step+1,attempt=attempt,rollouts=len(items),mixed_groups=mixed,all_correct_groups=allright,all_wrong_groups=allwrong,
             mean_reward=sum(rewards)/len(rewards),mean_response_tokens=sum(lengths)/len(lengths),p95_response_tokens=p95,
             truncation_count=sum(x['truncated'] for x in items),generation_seconds=generation_s,generated_tokens=sum(lengths),
             generated_tokens_per_second=sum(lengths)/max(generation_s,1e-9),allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        t=time.perf_counter(); loss_metrics=backward_full_batch(model,items,tokenizer.pad_token_id,args.micro_responses,args); backward_s=time.perf_counter()-t
        if loss_metrics['sampler_trainer_logprob_mae']>.10:
            raise RuntimeError(f"sampler/trainer logprob MAE {loss_metrics['sampler_trainer_logprob_mae']:.6f} exceeds inherited R4.1 0.10 check")
        optimizer.zero_grad(set_to_none=True)
        for pm,pf in zip(params,masters): pf.grad=None if pm.grad is None else pm.grad.detach().float()
        grad_norm=float(torch.nn.utils.clip_grad_norm_(masters,1.,error_if_nonfinite=True))
        if not math.isfinite(grad_norm): raise FloatingPointError('nonfinite global gradient norm')
        clipped=grad_norm>1.0; t=time.perf_counter(); optimizer.step(); scheduler.step(); model.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
        update_sq=0.; update_absmax=0.; changed=0
        with torch.no_grad():
            for pm,pf in zip(params,masters):
                if not torch.isfinite(pf).all(): raise FloatingPointError('nonfinite FP32 master parameter after AdamW step')
                new=pf.to(pm.dtype); delta=new.float()-pm.float(); update_sq+=float(torch.sum(delta*delta)); update_absmax=max(update_absmax,float(delta.abs().max()))
                changed+=int(torch.count_nonzero(delta).item()); pm.copy_(new)
        optimizer_s=time.perf_counter()-t; step+=1; torch.cuda.synchronize()
        # vLLM reload_weights reads from this disk snapshot. Refresh it after
        # every optimizer update before the next worker probe/rollout.
        t=time.perf_counter(); write_sync_snapshot(model,tokenizer,sync_snapshot)
        snapshot_s=time.perf_counter()-t
        metric={'run_id':args.run_id,'training_seed':args.seed,'global_step':step,'actual_optimizer_step':step,'actual_question_ids':[q['id'] for q in batch],
            'data_sampler_cursor':cursor,'attempt':attempt,'rollout_count':len(items),'reward_counts':{'correct':int(sum(rewards)),'incorrect':len(rewards)-int(sum(rewards))},
            'mean_reward':sum(rewards)/len(rewards),'all_correct_groups':allright,'mixed_groups':mixed,'all_wrong_groups':allwrong,
            'valid_response_tokens':loss_metrics['valid_response_tokens'],'mean_response_length':sum(lengths)/len(lengths),'p95_response_length':p95,
            'truncated_count':sum(x['truncated'] for x in items),'truncation_fraction':sum(x['truncated'] for x in items)/len(items),
            'policy_loss':loss_metrics['policy_loss'],'learning_rate':optimizer.param_groups[0]['lr'],'gradient_norm_preclip':grad_norm,'gradient_clipped':clipped,
            'model_bf16_update_l2':math.sqrt(update_sq),'model_update_absmax':update_absmax,'changed_bf16_elements':changed,
            'sampler_trainer_logprob_mae':loss_metrics['sampler_trainer_logprob_mae'],'ratio_mean':loss_metrics['ratio_mean'],
            'ratio_min':loss_metrics['ratio_min'],'ratio_max':loss_metrics['ratio_max'],'generation_seconds':generation_s,'backward_seconds':backward_s,
            'optimizer_seconds':optimizer_s,'snapshot_seconds':snapshot_s,'synchronization_seconds':sync_s,'step_seconds':time.perf_counter()-start,'generated_tokens':sum(lengths),
            'generated_tokens_per_second':sum(lengths)/max(generation_s,1e-9),'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
            'gpu_peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'sampler_epoch':sampler.epoch,'sampler_offset':sampler.offset,
            'anchor_buffer_size':len(anchor_index)}
        recent_metrics.append(metric)
        runaway_window=recent_metrics[-3:]
        instability_raw=(len(runaway_window)==3 and all(
            x['mean_response_length']>=.9*args.max_response_length and x['truncation_fraction']>=.5
            for x in runaway_window))
        instability = instability_raw and (args.length_protection_mode == 'strict')
        metric['length_runaway_local_flag']=bool(instability_raw)
        metric['length_protection_mode']=args.length_protection_mode
        if instability_raw and args.length_protection_mode == 'warning_only':
            emit('LENGTH_PROTECTION_WARNING', step=step, trigger_steps=[x['global_step'] for x in runaway_window])
        if instability:
            atomic_json(out/'algorithmic_instability.json',{'status':'ALGORITHMICALLY_UNSTABLE','rule':'local engineering rule, not numeric threshold from paper',
                'trigger_steps':[x['global_step'] for x in runaway_window],'mean_response_length_min':int(.9*args.max_response_length),
                'truncation_fraction_min':.5,'action':'stop after saving this valid optimizer boundary; no LR reduction or automatic resume'})
        with (out/'metrics.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(metric,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        emit('OPTIMIZER_STEP_COMPLETED',step=step,grad_norm=grad_norm,update_l2=metric['model_bf16_update_l2'],changed_bf16_elements=changed,loss=metric['policy_loss'])
        eval_steps_set = set(eval_steps_list) if 'eval_steps_list' in locals() else set()
        should_eval_save = (step in eval_steps_set) if eval_steps_set else (step % args.eval_every == 0 or step == args.target_steps)
        if should_eval_save:
            eval_dest = save_lightweight_eval_checkpoint(model, tokenizer, out, step, run_id=args.run_id)
            emit('LIGHTWEIGHT_EVAL_CHECKPOINT_SAVED', step=step, path=str(eval_dest))
        must_save=step%args.save_every==0 or step in permanent or step==args.target_steps or STOP_REQUESTED or instability
        if must_save:
            t=time.perf_counter(); is_permanent=step in permanent and step>0
            dest=save_full_checkpoint(model,tokenizer,masters,optimizer,scheduler,sampler,anchor_index,out,step,cursor,attempt,args,is_permanent)
            save_seconds=time.perf_counter()-t; metric['checkpoint_save_seconds']=save_seconds; metric['checkpoint_path']=str(dest)
            lines=(out/'metrics.jsonl').read_text(encoding='utf-8').splitlines(); lines[-1]=json.dumps(metric,ensure_ascii=False,allow_nan=False)
            tmp=out/'metrics.jsonl.tmp'; tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8'); os.replace(tmp,out/'metrics.jsonl')
            emit('CHECKPOINT_SAVED',step=step,path=str(dest),seconds=save_seconds,permanent=is_permanent)
        if STOP_REQUESTED:
            emit('SAFE_STOP_COMPLETED',step=step,cursor=cursor); break
        if instability:
            emit('ALGORITHMIC_INSTABILITY_STOP',step=step,flag=str(out/'algorithmic_instability.json')); break
    llm.wake_up(tags=['weights']); llm.collective_rpc('reload_weights'); r4.sync_check(llm,model,spec); llm.wake_up(tags=['kv_cache']); llm.sleep(level=2)
    emit('TRAINING_SEGMENT_COMPLETED',run_id=args.run_id,step=step,target_steps=args.target_steps,cursor=cursor,attempt=attempt,
         anchor_count=len(anchor_index),safe_stop=STOP_REQUESTED,algorithmically_unstable=instability)
    if step<args.target_steps and not STOP_REQUESTED and not instability: raise RuntimeError('training exited before target without safe-stop signal')
    if instability: raise SystemExit(20)

if __name__=='__main__': main()
