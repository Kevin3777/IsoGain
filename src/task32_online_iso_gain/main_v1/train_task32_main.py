#!/usr/bin/env python3
"""Task32 R5 three-arm smoke derived from the deployed Task32 R4 candidate and aligned Task31 R1. Fixed per-batch actor reference logprobs are used across objective, finite differences, weighted backward, and frozen-gain evaluation."""
from __future__ import annotations
import argparse, copy, gzip, json, math, os, pathlib, random, re, sys, time
import torch

ROOT=pathlib.Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'
TASK32=ART/'task32_online_iso_gain'
TASK=TASK32/'main_v1'
TASK31=ART/'task31_forgetting_environment'
TASK31_ALIGNED=TASK31/'aligned_fresh_v1'
INIT=None  # supplied explicitly by --initial-checkpoint
MODEL=ROOT/'models/Qwen3-0.6B-Base'
QUESTIONS=TASK31/'data/processed/train.jsonl'
sys.path.insert(0,str(TASK31/'src'))
sys.path.insert(0,str(TASK31/'upstream/beyond-chance/examples/agn'))
sys.path.insert(0,str(TASK31_ALIGNED/'src'))
sys.path.insert(0,str(TASK))
import train_task31_dr_grpo_aligned_r1 as t31
from drgrpo_core_aligned_r1 import FrozenRandomBatchStream
from src.adamw_mapping import AdamWSpec, actual_adamw_update, adamw_vjp_global, m2_preconditioned_anchor
from src.iso_gain_solver import eligible_mixed_questions, project_weight_delta, equality_projection
from src.rolling_anchor_buffer import RollingAnchorBuffer

SOFT_SECONDS=21*60

def emit(event,**kw): print(json.dumps({'event':event,**kw},ensure_ascii=False,allow_nan=False),flush=True)
def atomic_json(path,doc):
    path=pathlib.Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w',encoding='utf-8') as f: json.dump(doc,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
def vec_dot(a,b): return sum(torch.sum(x.detach().double()*y.detach().double()) for x,y in zip(a,b,strict=True))
def vec_norm(a): return torch.sqrt(sum(torch.sum(x.detach().double()*x.detach().double()) for x in a))
def grad_diff_cpu(g_ref,g_cur):
    sq_diff=0.; sq_ref=0.; sq_cur=0.; dot=0.
    for a,b in zip(g_ref,g_cur,strict=True):
        va=a.reshape(-1).double(); vb=b.reshape(-1).double()
        sq_diff+=float(((va-vb)**2).sum().item()); sq_ref+=float((va**2).sum().item())
        sq_cur+=float((vb**2).sum().item()); dot+=float((va*vb).sum().item())
    return {'ref_norm':sq_ref**.5,'cur_norm':sq_cur**.5,'relative_l2':(sq_diff**.5)/max(sq_ref**.5,1e-30),
            'cosine':dot/max((sq_ref**.5)*(sq_cur**.5),1e-30)}
def sync_fd_worker(fd_model,model):
    t0=time.perf_counter()
    with torch.no_grad():
        for p_fd,p_bf16 in zip(fd_model.parameters(),model.parameters(),strict=True):
            p_fd.copy_(p_bf16.detach().float())
    return time.perf_counter()-t0
def update_length_runaway_state(consecutive_runaway,mean_response_length,truncation_fraction,
                                threshold_len=0.9*2048.0,threshold_trunc=0.5,consecutive_limit=3):
    if float(mean_response_length)>=float(threshold_len) and float(truncation_fraction)>=float(threshold_trunc):
        new_c=int(consecutive_runaway)+1
    else:
        new_c=0
    return new_c,(new_c>=int(consecutive_limit))
def task31_run_config(checkpoint):
    checkpoint=pathlib.Path(checkpoint).expanduser().resolve()
    run_root=checkpoint.parent.parent if checkpoint.parent.name in ('recovery','checkpoints') else checkpoint.parent
    path=run_root/'run_config.json'
    if not path.is_file(): raise FileNotFoundError(f'Task31 run_config.json missing: {path}')
    cfg=json.loads(path.read_text(encoding='utf-8'))
    checks={
      'batch_size':int(cfg.get('batch_size',-1))==64,'group_size':int(cfg.get('group_size',-1))==8,
      'fixed_denominator':int(cfg.get('fixed_denominator',-1))==64*8*2048,
      'response_cap':int(cfg.get('max_response_length',-1))==2048,
      'sampling':cfg.get('sampling',{}).get('temperature')==1.0 and cfg.get('sampling',{}).get('top_p')==1.0 and cfg.get('sampling',{}).get('top_k')==-1 and cfg.get('sampling',{}).get('max_tokens')==2048,
      'objective_mode':cfg.get('objective_mode')=='official_aligned',
      'old_logprob_mode':cfg.get('old_logprob_mode')=='actor_recomputed',
      'clip_ratio_c':float(cfg.get('clip_ratio_c',-1))==3.0}
    if not all(checks.values()): raise RuntimeError(f'checkpoint is not the frozen Task31 official-aligned protocol: {checks}')
    for k in ('lr','seed','micro_responses','max_prompt_length'):
        if k not in cfg: raise RuntimeError(f'Task31 run_config lacks {k}')
    return run_root,cfg

def validate_complete_checkpoint(checkpoint,require_task31=True):
    checkpoint=pathlib.Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_dir(): raise FileNotFoundError(f'checkpoint directory missing: {checkpoint}')
    state=checkpoint/'trainer_state.pt'; marker=checkpoint/'complete.json'
    if not state.is_file() or state.stat().st_size==0 or not marker.is_file(): raise RuntimeError(f'incomplete full checkpoint: {checkpoint}')
    doc=json.loads(marker.read_text(encoding='utf-8'))
    if doc.get('complete') is not True: raise RuntimeError(f'checkpoint not committed: {doc}')
    step=int(doc.get('step',-1)); cursor=int(doc.get('cursor',-1))
    if step<0 or cursor<0 or not (checkpoint/'config.json').is_file(): raise RuntimeError(f'invalid checkpoint boundary/model config: {doc}')
    if not (any(checkpoint.glob('*.safetensors')) or any(checkpoint.glob('pytorch_model*.bin'))):
        raise RuntimeError('checkpoint HF model weights missing')
    root=cfg=None
    if require_task31: root,cfg=task31_run_config(checkpoint)
    return {'path':str(checkpoint),'step':step,'cursor':cursor,'permanent':bool(doc.get('permanent',False)),
            'trainer_state_bytes':state.stat().st_size,'run_root':None if root is None else str(root),'run_config':cfg}

def cpu_preflight(checkpoint,target_step,output_dir,questions_path):
    meta=validate_complete_checkpoint(checkpoint,True)
    if int(target_step)<=meta['step']: raise ValueError('target_step must exceed the checkpoint step')
    questions=t31.load_questions(questions_path)
    if len(questions)!=3504: raise RuntimeError(f'frozen Task31 Train pool size changed: {len(questions)}')
    report={'status':'CPU_PREFLIGHT_PASS','gpu_used':False,'model_load_attempted':False,'checkpoint_tensor_payload_loaded':False,
      'checkpoint':meta,'target_step':int(target_step),'train_questions':len(questions),'prompts_per_update':64,
      'rollouts_per_prompt':8,'response_cap':2048,'fixed_denominator':64*8*2048,
      'candidate_defaults':{'gain_constraint':'halfspace','total_l2_radius':.5,'per_weight_alpha':.5,
        'intervention_interval':1,'K':16,'M':1,'diagnostics':True,'permanent_checkpoint_every':10},
      'directional_backend':'R3 central finite difference of actual clipped Dr.GRPO loss in FP32',
      'fd_cpu_regression':cpu_fd_regression(),'projection_cpu_regression':cpu_solver_self_test(),
      'task31_jobs_untouched':[1090669,1090670],'Target_T_or_Lockbox_accessed':False}
    target=pathlib.Path(output_dir); target.mkdir(parents=True,exist_ok=True); atomic_json(target/'cpu_preflight_r4.json',report)
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)

def cpu_fd_regression():
    """CPU finite-difference check against the deployed clipped loss autograd."""
    current=torch.tensor([.08,.34,2.0,.04],dtype=torch.float64,requires_grad=True)
    old=torch.zeros_like(current); adv=torch.tensor([1.,1.,-1.,0.],dtype=torch.float64)
    mask=torch.ones_like(current); direction=torch.tensor([.3,-.2,.4,.1],dtype=torch.float64)
    def objective(x): return t31.drgrpo_loss(x,old,adv,mask,denominator=128,clip_range=.2,objective_mode='official_aligned',clip_ratio_c=3.0,log_ratio_clamp=None)[0]
    loss=objective(current); grad=torch.autograd.grad(loss,current)[0]; exact=float(torch.dot(grad,direction))
    h=1e-5
    with torch.no_grad(): fd=float((objective(current+h*direction)-objective(current-h*direction))/(2*h))
    rel=abs(fd-exact)/max(abs(exact),1e-12)
    if not math.isfinite(fd) or rel>1e-6: raise RuntimeError(f'CPU clipped FD regression failed: exact={exact} fd={fd} rel={rel}')
    _,_,_,dual=t31.drgrpo_loss(current.detach(),old,adv,mask,denominator=128,clip_range=.2,objective_mode='official_aligned',clip_ratio_c=3.0,log_ratio_clamp=None)
    if not bool(dual[2]): raise RuntimeError('CPU aligned objective regression did not activate negative-advantage dual clip')
    return {'status':'PASS','objective_mode':'official_aligned','clip_ratio_c':3.0,'log_ratio_clamp':None,
            'exact_directional_derivative':exact,'central_fd':fd,'relative_error':rel,
            'covers_unclipped_and_active_clipped_positive_negative_advantage':True,'dual_clip_branch_activated':True,'zero_advantage_score_is_zero':True}

def anchor_io(model,anchor):
    dev=next(model.parameters()).device; p=list(map(int,anchor['prompt_token_ids'])); c=list(map(int,anchor['reference_token_ids']))
    ids=torch.tensor([p+c],device=dev,dtype=torch.long); att=torch.ones_like(ids)
    pos=torch.arange(len(p)-1,len(p)+len(c)-1,device=dev); tgt=torch.tensor(c,device=dev,dtype=torch.long)
    return ids,att,pos,tgt
def anchor_backward(model,anchors):
    model.zero_grad(set_to_none=True); nll=[]; tok=0
    for a in anchors:
        ids,att,pos,tgt=anchor_io(model,a); lp=t31.selected_logprobs(model,ids,att,pos,tgt)
        if not torch.isfinite(lp).all(): raise FloatingPointError('nonfinite Anchor logprob')
        loss=-lp.mean()/len(anchors); loss.backward(); nll.append(float((-lp.mean()).detach())); tok+=len(tgt)
    h=[torch.zeros_like(p,dtype=torch.float32) if p.grad is None else p.grad.detach().float().clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return h,sum(nll)/max(len(nll),1),tok
def anchor_nll(model,anchors):
    if not anchors: return None
    model.eval(); vals=[]
    with torch.inference_mode():
        for a in anchors:
            ids,att,pos,tgt=anchor_io(model,a); vals.append(float(-t31.selected_logprobs(model,ids,att,pos,tgt).mean()))
    model.train(); return sum(vals)/len(vals)
def evaluate_frozen(model,items,pad,args,micro):
    model.eval(); lp_sum=old_sum=0.; count=0
    with torch.inference_mode():
        for st in range(0,len(items),micro):
            ids,att,pos,tgt,old,adv=t31.response_layout(items[st:st+micro],pad,model.device)
            lp=t31.selected_logprobs(model,ids,att,pos,tgt); lp_sum+=float(lp.sum()); old_sum+=float(old.sum()); count+=len(lp)
    model.train(); return {'mean_logprob_per_token':lp_sum/max(count,1),'mean_old_logprob_per_token':old_sum/max(count,1),
                           'mean_logprob_shift_per_token':(lp_sum-old_sum)/max(count,1),'tokens':count}
def freeze_actor_old_logprobs(model,items,pad_id,micro_responses):
    """Freeze actor-recomputed old logprobs once at pre-update theta0 (BF16 policy)."""
    was_training=model.training; model.eval(); total=0; sampler_abs=0.0
    try:
        with torch.no_grad():
            for start in range(0,len(items),micro_responses):
                chunk=items[start:start+micro_responses]
                ids,att,pos,tgt,_,_=t31.response_layout(chunk,pad_id,model.device)
                lp=t31.selected_logprobs(model,ids,att,pos,tgt).detach().float().cpu(); offset=0
                for row in chunk:
                    n=len(row['response_token_ids']); sampled=list(map(float,row['old_lp']))
                    row['sampler_old_lp']=sampled
                    fixed=lp[offset:offset+n].tolist()
                    if len(fixed)!=n: raise RuntimeError('actor-reference response split mismatch')
                    sampler_abs+=sum(abs(a-b) for a,b in zip(fixed,sampled,strict=True))
                    row['old_lp']=fixed; row['actor_old_lp_bf16']=fixed
                    row['old_logprob_reference']='actor_recomputed_at_theta0_bf16'
                    offset+=n; total+=n
                if offset!=len(lp): raise RuntimeError('actor-reference token offset mismatch')
    finally: model.train(was_training)
    return {'source':'aligned_actor_recomputed_at_theta0','policy_dtype':str(next(model.parameters()).dtype),
            'tokens':total,'sampler_actor_mean_abs_difference':sampler_abs/max(total,1)}

def compute_reference_field(model,items,pad_id,micro_responses,field):
    """Compute a fixed actor reference at theta0 in the model's current precision."""
    was_training=model.training; model.eval(); total=0
    try:
        with torch.no_grad():
            for start in range(0,len(items),micro_responses):
                chunk=items[start:start+micro_responses]
                ids,att,pos,tgt,_,_=t31.response_layout(chunk,pad_id,model.device)
                lp=t31.selected_logprobs(model,ids,att,pos,tgt).detach().float().cpu(); offset=0
                for row in chunk:
                    n=len(row['response_token_ids']); fixed=lp[offset:offset+n].tolist()
                    if len(fixed)!=n: raise RuntimeError(f'{field} response split mismatch')
                    row[field]=fixed; offset+=n; total+=n
                if offset!=len(lp): raise RuntimeError(f'{field} token offset mismatch')
    finally: model.train(was_training)
    return {'field':field,'dtype':str(next(model.parameters()).dtype),'tokens':total}

def backward_full_batch_fixed(model,items,pad_id,micro_responses,args):
    """Official-aligned Dr.GRPO backward using frozen per-batch theta0 Actor references."""
    model.zero_grad(set_to_none=True); loss_sum=0.0; count=0; sampler_abs=0.0
    ratio_sum=0.0; ratio_min=float('inf'); ratio_max=0.0; dual_count=0
    for start in range(0,len(items),micro_responses):
        chunk=items[start:start+micro_responses]
        ids,attention,positions,targets,old,adv=t31.response_layout(chunk,pad_id,model.device)
        current=t31.selected_logprobs(model,ids,attention,positions,targets)
        loss,ratio,_,dual=t31.drgrpo_loss(current,old,adv,torch.ones_like(current,dtype=torch.float32),
            args.fixed_denominator,args.clip_range,objective_mode=args.objective_mode,
            clip_ratio_c=args.clip_ratio_c,log_ratio_clamp=args.log_ratio_clamp)
        if not torch.isfinite(loss) or not torch.isfinite(current).all() or not torch.isfinite(ratio).all():
            raise FloatingPointError('nonfinite fixed-reference official-aligned Dr.GRPO objective')
        loss.backward(); loss_sum+=float(loss.detach()); count+=len(current)
        ratio_sum+=float(ratio.sum()); ratio_min=min(ratio_min,float(ratio.min())); ratio_max=max(ratio_max,float(ratio.max())); dual_count+=int(dual.sum())
        offset=0
        for row in chunk:
            n=len(row['response_token_ids']); sampled=row.get('sampler_old_lp')
            if sampled is not None: sampler_abs+=float((current[offset:offset+n].detach().cpu()-torch.tensor(sampled,dtype=torch.float32)).abs().sum())
            offset+=n
        if offset!=len(current): raise RuntimeError('fixed-reference sampler diagnostic response split mismatch')
    if count==0: raise RuntimeError('no response token loss positions')
    return {'policy_loss':loss_sum,'valid_response_tokens':count,'sampler_trainer_logprob_mae':sampler_abs/count,
            'ratio_mean':ratio_sum/count,'ratio_min':ratio_min,'ratio_max':ratio_max,'dual_clip_tokens':dual_count,
            'old_logprob_reference':'fixed_actor_recomputed_at_theta0'}

def evaluate_fixed_objective(model,items,pad_id,micro_responses,args):
    was_training=model.training; model.eval(); total_loss=0.0; count=0; ratio_sum=0.0; ratio_min=float('inf'); ratio_max=0.0; dual_count=0
    try:
        with torch.no_grad():
            for start in range(0,len(items),micro_responses):
                chunk=items[start:start+micro_responses]
                ids,attention,positions,targets,old,adv=t31.response_layout(chunk,pad_id,model.device)
                current=t31.selected_logprobs(model,ids,attention,positions,targets)
                loss,ratio,_,dual=t31.drgrpo_loss(current,old,adv,torch.ones_like(current,dtype=torch.float32),
                    args.fixed_denominator,args.clip_range,objective_mode=args.objective_mode,
                    clip_ratio_c=args.clip_ratio_c,log_ratio_clamp=args.log_ratio_clamp)
                total_loss+=float(loss); count+=len(current); ratio_sum+=float(ratio.sum())
                ratio_min=min(ratio_min,float(ratio.min())); ratio_max=max(ratio_max,float(ratio.max())); dual_count+=int(dual.sum())
    finally: model.train(was_training)
    return {'objective_loss':total_loss,'valid_response_tokens':count,'ratio_mean':ratio_sum/max(count,1),
            'ratio_min':ratio_min,'ratio_max':ratio_max,'dual_clip_tokens':dual_count,
            'reference':'fixed_actor_recomputed_at_theta0'}

def snapshot_model_grads(params):
    present=[p.grad is not None for p in params]
    grads=[torch.zeros_like(p,dtype=torch.float32) if p.grad is None else p.grad.detach().float().clone() for p in params]
    return grads,present,float(vec_norm(grads).item())

def install_saved_master_grads(masters,grads,present):
    if not (len(masters)==len(grads)==len(present)):
        raise RuntimeError('master-gradient installation length mismatch')
    for m,g,has_grad in zip(masters,grads,present,strict=True):
        m.grad=None if not has_grad else g.to(device=m.device,dtype=m.dtype).clone()
    installed=[torch.zeros_like(m,dtype=torch.float32) if m.grad is None else m.grad.detach().float() for m in masters]
    return float(vec_norm(installed).item()),sum(m.grad is not None for m in masters)
def candidate_from_scores(cost,learn,items,gain_constraint='halfspace',alpha=.5,total_radius=.5):
    qids=[str(x['question_id']) for x in items]; rewards=[float(x['reward']) for x in items]
    keys=list(zip(qids,rewards,strict=True)); eligible=eligible_mixed_questions(qids,rewards)
    eligible_rollouts=sum(q in eligible for q in qids)
    raw=-cost.detach().double().clone(); raw=equality_projection(raw,keys,eligible)
    raw_norm=float(torch.linalg.vector_norm(raw).item())
    if raw_norm>0: raw=raw/raw_norm
    kwargs={'eligible_groups':eligible,'alpha':float(alpha),'radius':float(total_radius)}
    if gain_constraint=='equality': kwargs['gain_equality_normal']=learn.detach().double()
    elif gain_constraint=='halfspace': kwargs['halfspace_normal']=learn.detach().double()
    else: raise ValueError(f'unsupported gain constraint: {gain_constraint}')
    result=project_weight_delta(raw,keys,**kwargs)
    meta={'eligible_question_count':len(eligible),'eligible_rollout_count':eligible_rollouts,
      'candidate_direction_l2_before_projection':raw_norm,'configured_total_l2_radius':float(total_radius),
      'configured_per_weight_alpha':float(alpha),'actual_weight_delta_l2':result.l2_norm,
      'actual_max_abs_weight_delta':float(result.delta.abs().max().item()) if result.delta.numel() else 0.,
      'predicted_learning_gain_delta':float(torch.dot(result.delta,learn.detach().double()).item()),
      'predicted_cost_delta':float(torch.dot(result.delta,cost.detach().double()).item()),
      'gain_constraint':gain_constraint,'box_violation':result.box_violation}
    return result,keys,eligible,meta

def cpu_solver_self_test():
    rows=[]
    for q,rewards in [('mixed-a',[1,1,1,1,0,0,0,0]),('mixed-b',[0,1,0,1,0,1,0,1]),('all-correct',[1]*8)]:
        for slot,r in enumerate(rewards): rows.append({'question_id':q,'reward':float(r),'rollout_index':slot})
    cost=torch.tensor([float(i%7-3) for i in range(len(rows))],dtype=torch.float64)
    learn=torch.tensor([float(i%5-2) for i in range(len(rows))],dtype=torch.float64)
    cases={}
    for method in ('iso_gain_norm','iso_gain_m2'):
      for constraint in ('halfspace','equality'):
        proj,keys,eligible,meta=candidate_from_scores(cost,learn,rows,constraint,.5,.5)
        assert (meta['eligible_question_count'],meta['eligible_rollout_count'])==(2,16),meta
        assert proj.l2_norm<=.5+1e-8 and meta['actual_max_abs_weight_delta']<=.5+1e-8 and proj.box_violation<=1e-8
        for key in set(keys):
            ids=[i for i,k in enumerate(keys) if k==key]
            assert abs(float(proj.delta[ids].sum()))<1e-6
        dot=float(torch.dot(proj.delta,learn))
        assert dot>=-1e-7 if constraint=='halfspace' else abs(dot)<1e-6
        cases[f'{method}_{constraint}']={'l2':proj.l2_norm,'max_abs':meta['actual_max_abs_weight_delta'],
            'eligible_questions':meta['eligible_question_count'],'eligible_rollouts':meta['eligible_rollout_count'],'gain_dot':dot}
    zero,_,_,zm=candidate_from_scores(torch.zeros_like(cost),learn,rows,'halfspace',.5,.5)
    assert zero.l2_norm==0. and zm['candidate_direction_l2_before_projection']==0.
    return {'status':'PASS','Norm_M2_share_projection_configuration':True,'cases':cases,'zero_cost':'PASS'}

def fd_row_clipped_losses(model,items,indices,pad,denominator,clip_range,args,micro=8):
    """Per-rollout fixed-denominator clipped Dr.GRPO loss in an FP32 forward."""
    result={}
    with torch.inference_mode():
        for start in range(0,len(indices),micro):
            batch_ids=indices[start:start+micro]; chunk=[]
            for idx in batch_ids:
                row=dict(items[idx])
                if 'old_lp_fp32' not in row: raise RuntimeError('missing theta0 FP32 old-logprob reference for finite difference')
                row['old_lp']=row['old_lp_fp32']; chunk.append(row)
            ids,att,pos,tgt,old,adv=t31.response_layout(chunk,pad,model.device)
            hidden=model.model(input_ids=ids,attention_mask=att,use_cache=False,return_dict=True).last_hidden_state
            selected=hidden.reshape(-1,hidden.shape[-1]).index_select(0,pos); head=model.get_output_embeddings(); parts=[]
            for token_start in range(0,len(tgt),64):
                logits=head(selected[token_start:token_start+64]).float(); target=tgt[token_start:token_start+64]
                parts.append(logits.gather(1,target[:,None]).squeeze(1)-torch.logsumexp(logits,dim=1))
            current=torch.cat(parts); offset=0
            for idx,row in zip(batch_ids,chunk,strict=True):
                n=len(row['response_token_ids']); lp=current[offset:offset+n]; old_lp=old[offset:offset+n]
                a=float(row['adv']); av=torch.full_like(lp,a); valid=torch.ones_like(lp,dtype=torch.float32)
                value,_,_,_=t31.drgrpo_loss(lp,old_lp,av,valid,denominator,clip_range,
                    objective_mode=args.objective_mode,clip_ratio_c=args.clip_ratio_c,log_ratio_clamp=args.log_ratio_clamp)
                result[idx]=float(value.item()); offset+=n
            if offset!=len(current): raise RuntimeError('FD clipped-loss response split mismatch')
    return result

def direction_scores(fd_model,items,pad,args,learn_dir,cost_dir,progress):
    """Central FP32 finite differences on an isolated FP32 worker model with fixed FP32 theta0 reference."""
    rng_py=random.getstate(); rng_cpu=torch.get_rng_state(); rng_cuda=torch.cuda.get_rng_state_all()
    start=time.perf_counter()
    learn=[0.]*len(items); cost=[0.]*len(items); active=[i for i,r in enumerate(items) if float(r['adv'])!=0.]
    if not active:
        progress.update({'status':'ZERO_ADVANTAGE_BATCH','backend':'central_fd_isolated_fp32_worker','active_rollouts':0})
        atomic_json(progress['progress_path'],progress)
        return learn,cost,time.perf_counter()-start
    fd_model.eval()
    params=list(fd_model.parameters())
    if params[0].dtype!=torch.float32: raise RuntimeError(f'fd_model must be float32, got {params[0].dtype}')
    fp32_reference=compute_reference_field(fd_model,items,pad,args.micro_responses,'old_lp_fp32')
    base=[p.detach().clone() for p in params]
    direction_meta={}; epsilon=1e-3
    try:
        for name,direction,target in (('learn',learn_dir,learn),('cost',cost_dir,cost)):
            norm=float(vec_norm(direction).item())
            if not math.isfinite(norm): raise FloatingPointError(f'nonfinite {name} direction norm')
            if norm==0.:
                direction_meta[name]={'norm':0.,'scores_zero':True}; continue
            unit=[v.detach().to(device=p.device,dtype=torch.float32)/norm for p,v in zip(params,direction,strict=True)]
            scalar=epsilon/norm; perturb_meta=[]; losses={}
            for sign in (1.,-1.):
                with torch.no_grad():
                    for p,b,u in zip(params,base,unit,strict=True): p.copy_(b+u*(sign*epsilon))
                effective_num=0.; effective_den=0.
                for p,b,v in zip(params,base,direction,strict=True):
                    d=p.detach().float()-b; vv=v.detach().float(); effective_num+=float(torch.sum(d.double()*vv.double()).item()); effective_den+=float(torch.sum(vv.double()*vv.double()).item())
                effective_scalar=effective_num/max(effective_den,1e-300); perturb_meta.append(effective_scalar)
                values=fd_row_clipped_losses(fd_model,items,active,pad,args.fixed_denominator,args.clip_range,args,args.micro_responses)
                losses[sign]=values
                progress.update({'status':'RUNNING','backend':'central_fd_isolated_fp32_worker','fixed_old_logprob':fp32_reference,'direction':name,
                    'active_rollouts':len(active),'direction_norm':norm,'epsilon_l2':epsilon,'sign_completed':int(sign),
                    'elapsed_seconds':time.perf_counter()-start})
                atomic_json(progress['progress_path'],progress)
            denom=perturb_meta[0]-perturb_meta[1]
            if not denom>0: raise RuntimeError(f'{name} FD perturbations collapsed: {perturb_meta}')
            for i in active: target[i]=(losses[1.][i]-losses[-1.][i])/denom
            direction_meta[name]={'norm':norm,'epsilon_l2':epsilon,'effective_plus_scalar':perturb_meta[0],
                'effective_minus_scalar':perturb_meta[1],'coefficient_denominator':denom,
                'plus_minus_parameter_distance':epsilon*2.,'scores':target.copy()}
            progress.update({'status':'RUNNING','backend':'central_fd_isolated_fp32_worker',
                'direction':name,'directions_complete':list(direction_meta),'direction_meta':direction_meta,
                'directional_rows_completed':len(active),'directional_rows_total':len(active),
                'directional_elapsed_seconds':time.perf_counter()-start})
            atomic_json(progress['progress_path'],progress)
        return learn,cost,time.perf_counter()-start
    finally:
        with torch.no_grad():
            for p,b in zip(params,base,strict=True): p.copy_(b)
        fd_model.zero_grad(set_to_none=True)
        random.setstate(rng_py); torch.set_rng_state(rng_cpu); torch.cuda.set_rng_state_all(rng_cuda)
def strict_anchor_event(event):
    rows=event.get('rollouts',[]); slots=[int(x.get('rollout_index',-1)) for x in rows]
    return (int(event.get('group_size',-1))==8 and int(event.get('group_correct',-1))==8 and len(rows)==8
            and sorted(slots)==list(range(8)) and all(float(x.get('reward',0.))==1. and bool(x.get('response_token_ids')) for x in rows))

def add_task31_anchors(buf,source_roots):
    history_ids=set()
    for task31_run_root,max_step in source_roots:
        for path in sorted((pathlib.Path(task31_run_root)/'anchors').glob('step_*.jsonl.gz')):
            m=re.search(r'step_(\d+)_',path.name)
            if not m or int(m.group(1))>int(max_step): continue
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        ev=json.loads(line)
                        if strict_anchor_event(ev):
                            history_ids.add(str(ev['question_id']))
                            buf.add_task31_anchor_event(ev,acquisition_step=int(m.group(1)))
    return history_ids
def update_anchor_meta(index,events,step):
    for ev in events:
        q=ev['question_id']
        if q not in index: index[q]={'first_acquisition_step':step,'latest_acquisition_step':step,'all_correct_events':1}
        else: index[q]['latest_acquisition_step']=step; index[q]['all_correct_events']+=1
def optimizer_map(masters,grads,optimizer,step):
    groups=optimizer.param_groups
    if len(groups)!=1: raise RuntimeError(f'expected one Task31 AdamW group, got {len(groups)}')
    g=groups[0]; states=[optimizer.state.get(p,{}) for p in masters]
    av=[]; vv=[]; found=[]
    for p,s in zip(masters,states,strict=True):
        av.append(s.get('exp_avg',torch.zeros_like(p)).detach()); vv.append(s.get('exp_avg_sq',torch.zeros_like(p)).detach())
        if 'step' in s: found.append(int(s['step'].item()))
    if found and (min(found)!=max(found) or max(found)!=step-1): raise RuntimeError(f'AdamW state step mismatch {min(found)}..{max(found)}; expected {step-1}')
    spec=AdamWSpec(lr=float(g['lr']),beta1=float(g['betas'][0]),beta2=float(g['betas'][1]),eps=float(g['eps']),
                   weight_decay=float(g['weight_decay']),step=step,clip_norm=1.0)
    grad_norm=float(vec_norm(grads).item()); clip=min(1.,1./max(grad_norm,1e-30))
    plain=AdamWSpec(lr=spec.lr,beta1=spec.beta1,beta2=spec.beta2,eps=spec.eps,weight_decay=spec.weight_decay,step=step)
    u0=[]
    for p,gg,m,v in zip(masters,grads,av,vv,strict=True):
        row=actual_adamw_update(p.detach(),gg.detach()*clip,m,v,plain); u0.append(row['update'].detach()); del row
    vl=[-x for x in adamw_vjp_global(grads,grads,av,vv,spec)]
    vn=adamw_vjp_global(grads,u0,av,vv,spec)
    return spec,av,vv,vl,vn,u0,grad_norm,clip
def second_moment_summary(optimizer,step):
    raw_sum=hat_sum=0.; raw_max=hat_max=0.; n=0; b2=float(optimizer.param_groups[0]['betas'][1]); den=1.-b2**step
    for p,s in optimizer.state.items():
        if 'exp_avg_sq' not in s: continue
        v=s['exp_avg_sq'].detach(); raw_sum+=float(v.double().sum()); hat_sum+=float((v.double()/den).sum()); raw_max=max(raw_max,float(v.max())); hat_max=max(hat_max,float((v/den).max())); n+=v.numel()
    return {'raw_exp_avg_sq_mean':raw_sum/max(n,1),'raw_exp_avg_sq_max':raw_max,
            'bias_corrected_exp_avg_sq_mean':hat_sum/max(n,1),'bias_corrected_exp_avg_sq_max':hat_max,'elements':n}


def cpu_candidate_self_test():
    import tempfile
    from types import SimpleNamespace
    projection=cpu_solver_self_test(); fd=cpu_fd_regression()
    class _TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.emb=torch.nn.Embedding(8,4)
        def forward(self,input_ids,attention_mask=None,use_cache=False,return_dict=True):
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))
    class _TinyLM(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.model=_TinyBackbone(); self.head=torch.nn.Linear(4,8)
        @property
        def device(self): return next(self.parameters()).device
        def get_output_embeddings(self): return self.head
    tiny=_TinyLM().eval()
    fixture=[{'ids':[1,2,3],'prompt_len':2,'response_token_ids':[3],'old_lp':[-2.0],
      'old_lp_fp32':[-2.0],'adv':1.0,'completion_mask':[1]}]
    fd_args=argparse.Namespace(objective_mode='official_aligned',clip_ratio_c=3.0,log_ratio_clamp=None)
    fd_worker=fd_row_clipped_losses(tiny,fixture,[0],0,1048576,.2,fd_args,1)
    if 0 not in fd_worker or not math.isfinite(fd_worker[0]): raise RuntimeError('CPU FP32 finite-difference worker regression failed')
    with tempfile.TemporaryDirectory(prefix='task32_r4_ckpt_') as td:
        root=pathlib.Path(td)/'run'; cp=root/'checkpoints'/'step_000012'; cp.mkdir(parents=True)
        cfg={'batch_size':64,'group_size':8,'fixed_denominator':1048576,'max_response_length':2048,'max_prompt_length':1059,
          'prompt':'raw official rendered MATH prompt; no chat template and no synthetic BOS',
          'reward':'official beyond-chance examples/agn/score.py, strict binary MATH correctness',
          'objective':'Dr.GRPO; group-centred binary rewards; no std normalization; no KL; no entropy; no dynamic resampling',
        'objective_mode':'official_aligned','old_logprob_mode':'actor_recomputed','clip_ratio_c':3.0,'log_ratio_clamp':None,
          'optimizer':{'type':'AdamW'},'sampling':{'temperature':1.0,'top_p':1.0,'top_k':-1,'max_tokens':2048},
          'objective_mode':'official_aligned','old_logprob_mode':'actor_recomputed','clip_ratio_c':3.0,'log_ratio_clamp':None,
          'lr':3e-6,'seed':0,'micro_responses':8}
        (root/'run_config.json').write_text(json.dumps(cfg),encoding='utf-8')
        (cp/'complete.json').write_text(json.dumps({'complete':True,'step':12,'cursor':768,'permanent':True}),encoding='utf-8')
        (cp/'trainer_state.pt').write_bytes(b'contract-only-placeholder'); (cp/'config.json').write_text('{}',encoding='utf-8')
        (cp/'model.safetensors').write_bytes(b'contract-only-placeholder')
        meta=validate_complete_checkpoint(cp,True); assert meta['step']==12 and meta['cursor']==768
    return {'status':'PASS','projection':projection,'clipped_fd':fd,'finite_difference_worker':'PASS',
      'finite_difference_fixture_loss':fd_worker[0],'synthetic_checkpoint_contract':'PASS',
      'checkpoint_tensor_payload_loaded':False,'gpu_used':False}

def main():
    p=argparse.ArgumentParser(description='Task32 R5 aligned three-arm short-run')
    p.add_argument('--method',required=True,choices=['standard','iso_gain_norm','iso_gain_m2'])
    p.add_argument('--initial-checkpoint',default=None); p.add_argument('--target-step',type=int,default=None)
    p.add_argument('--resume',action='store_true'); p.add_argument('--cpu-preflight',action='store_true')
    p.add_argument('--cpu-self-test',action='store_true'); p.add_argument('--output-dir',default=None)
    p.add_argument('--gain-constraint',choices=['equality','halfspace'],default='halfspace')
    p.add_argument('--total-radius',type=float,default=.5); p.add_argument('--alpha',type=float,default=.5)
    p.add_argument('--intervention-interval',type=int,default=1); p.add_argument('--anchor-capacity',type=int,default=16)
    p.add_argument('--anchor-buffer-capacity',type=int,default=80)
    p.add_argument('--anchor-refresh-period',type=int,default=1)
    p.add_argument('--diagnostics',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--checkpoint-save-every',type=int,default=10); p.add_argument('--soft-seconds',type=int,default=0)
    p.add_argument('--eval-steps',type=str,default=''); p.add_argument('--permanent-steps',type=str,default='')
    p.add_argument('--run-id',type=str,default='')
    p.add_argument('--detailed-diagnostic-interval',type=int,default=20)
    p.add_argument('--zero-perturbation-check-first-step',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--model-path',default=str(MODEL)); p.add_argument('--questions-path',default=str(QUESTIONS))
    cli=p.parse_args()
    if cli.cpu_self_test:
        result=cpu_candidate_self_test(); print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
        if cli.output_dir:
            target=pathlib.Path(cli.output_dir); target.mkdir(parents=True,exist_ok=True); atomic_json(target/'cpu_self_test_r4.json',result)
        return
    if not cli.initial_checkpoint or not cli.output_dir or cli.target_step is None:
        p.error('--initial-checkpoint, --target-step and --output-dir are required')
    if min(cli.intervention_interval,cli.anchor_capacity,cli.anchor_buffer_capacity,cli.anchor_refresh_period,cli.checkpoint_save_every)<1 or cli.alpha<0 or cli.total_radius<0:
        p.error('invalid interval, anchor capacity or projection budget')
    initial=validate_complete_checkpoint(cli.initial_checkpoint,True); task_cfg=initial['run_config']; initial_step=int(initial['step'])
    if cli.anchor_capacity<1 or cli.anchor_buffer_capacity<cli.anchor_capacity:
        raise RuntimeError('anchor capacity and buffer capacity must be valid')
    if task_cfg.get('objective_mode')!='official_aligned' or task_cfg.get('old_logprob_mode')!='actor_recomputed' or float(task_cfg.get('clip_ratio_c',-1))!=3.0:
        raise RuntimeError('initial checkpoint is not the confirmed official-aligned Actor-recomputed objective')
    if cli.target_step<=initial['step']: p.error('target-step must exceed initial checkpoint step')
    if cli.cpu_preflight:
        cpu_preflight(cli.initial_checkpoint,cli.target_step,cli.output_dir,cli.questions_path); return
    t0=time.perf_counter(); out=pathlib.Path(cli.output_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    config_path=out/'run_config.json'; latest=out/'latest_recovery.json'
    run_id=cli.run_id.strip() if cli.run_id and cli.run_id.strip() else f'T32-MAIN-{cli.method.upper()}-S{int(task_cfg["seed"])}'
    eval_steps_cfg=sorted({int(x) for x in cli.eval_steps.split(',') if x.strip()})
    perm_steps_cfg=sorted({int(x) for x in cli.permanent_steps.split(',') if x.strip()})
    cfg={'runner_version':'task32-main-v1','run_id':run_id,'method':cli.method,'initial_checkpoint':initial['path'],
      'isolated_fd_worker_enabled':bool(cli.method!='standard'),
      'initial_step':initial['step'],'initial_cursor':initial['cursor'],'target_step':int(cli.target_step),
      'eval_steps':eval_steps_cfg,'permanent_steps':perm_steps_cfg,
      'detailed_diagnostic_interval':int(cli.detailed_diagnostic_interval),
      'gain_constraint':cli.gain_constraint,'total_l2_radius':float(cli.total_radius),'per_weight_alpha':float(cli.alpha),
      'gain_constraint':cli.gain_constraint,'total_l2_radius':float(cli.total_radius),'per_weight_alpha':float(cli.alpha),
      'intervention_interval':int(cli.intervention_interval),'anchor_capacity_K':int(cli.anchor_capacity),'anchor_buffer_capacity':int(cli.anchor_buffer_capacity),
       'objective_mode':task_cfg['objective_mode'],'old_logprob_mode':task_cfg['old_logprob_mode'],'clip_ratio_c':float(task_cfg['clip_ratio_c']),'log_ratio_clamp':task_cfg.get('log_ratio_clamp'),
       'fixed_reference_policy':'single per-batch Actor-recomputed theta0 reference; fixed for baseline backward, FD, weighted backward, and frozen gain',
       'fd_reference_dtype':'FP32 theta0 reference recomputed once before central finite differences',
      'anchor_gradient_refresh_period_M':int(cli.anchor_refresh_period),'diagnostics_enabled':bool(cli.diagnostics),
      'permanent_checkpoint_every':int(cli.checkpoint_save_every),'rolling_recovery_every':1,
      'model_path':str(pathlib.Path(cli.model_path).resolve()),'questions_path':str(pathlib.Path(cli.questions_path).resolve()),
      'seed':int(task_cfg['seed']),'lr':float(task_cfg['lr']),'batch_size':64,'group_size':8,'responses_per_update':512,
      'max_response_length':2048,'fixed_denominator':64*8*2048,'sampling':task_cfg['sampling'],
      'objective':'Task31 official_aligned Dr.GRPO; actor-recomputed theta0 old logprobs; PPO clip [0.8,1.2]; Dual-Clip c=3; no KL or entropy',
      'log_ratio_clamp':task_cfg.get('log_ratio_clamp'),
      'anchor_rule':'exactly 8 distinct slots, all reward=1; exclude current batch; persist IDs/count/age',
      'task31_jobs_untouched':[1090669,1090670],'Target_T_or_Lockbox_accessed':False}
    if cli.resume:
        if not config_path.is_file() or not latest.is_file(): raise FileNotFoundError('resume requires frozen run_config and latest_recovery')
        if json.loads(config_path.read_text(encoding='utf-8'))!=cfg: raise RuntimeError('resume configuration differs from frozen candidate settings')
        rel=json.loads(latest.read_text(encoding='utf-8')).get('path',''); resume_dir=(out/rel).resolve()
        if out not in resume_dir.parents: raise RuntimeError('latest recovery escapes output directory')
        source_meta=validate_complete_checkpoint(resume_dir,False); init_source=resume_dir
        if source_meta['step']>=cli.target_step: raise RuntimeError('latest recovery already reached target')
    else:
        if config_path.exists() or latest.exists(): raise FileExistsError('output already initialized; use --resume or a new directory')
        resume_dir=None; init_source=pathlib.Path(cli.initial_checkpoint).resolve(); source_meta=initial
        atomic_json(config_path,cfg)
    if not pathlib.Path(cli.model_path).is_dir() or not pathlib.Path(cli.questions_path).is_file(): raise FileNotFoundError('base model or frozen train data missing')
    questions=t31.load_questions(cli.questions_path)
    if len(questions)!=3504: raise RuntimeError(f'frozen Task31 training pool changed: {len(questions)}')
    seed=int(task_cfg['seed']); args=argparse.Namespace(run_id=run_id,model_path=str(cli.model_path),
      questions_path=str(cli.questions_path),output_dir=str(out),lr=float(task_cfg['lr']),target_steps=int(cli.target_step),
      batch_size=64,group_size=8,response_normalization_length=2048,fixed_denominator=64*8*2048,
      max_response_length=2048,max_prompt_length=int(task_cfg['max_prompt_length']),max_model_len=4096,max_num_seqs=128,
      gpu_memory_utilization=.35,seed=seed,temperature=float(task_cfg['sampling']['temperature']),
      top_p=float(task_cfg['sampling']['top_p']),top_k=int(task_cfg['sampling']['top_k']),clip_range=.2,
      objective_mode='official_aligned',old_logprob_mode='actor_recomputed',clip_ratio_c=float(task_cfg['clip_ratio_c']),
      log_ratio_clamp=task_cfg.get('log_ratio_clamp'),length_protection_mode='strict',
      micro_responses=int(task_cfg['micro_responses']),save_every=1,permanent_steps=str(cli.target_step),resume=bool(cli.resume))
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from vllm import LLM
    if torch.cuda.device_count()!=1: raise RuntimeError('P1 requires one allocated GPU')
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tokenizer=AutoTokenizer.from_pretrained(str(cli.model_path),local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id=tokenizer.eos_token_id
    model=AutoModelForCausalLM.from_pretrained(init_source,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa',trust_remote_code=False)
    model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    sync=out/'sync_snapshot'; t31.write_sync_snapshot(model,tokenizer,sync)
    llm=LLM(model=str(sync),tokenizer=str(sync),dtype='bfloat16',tensor_parallel_size=1,gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,max_num_seqs=args.max_num_seqs,enable_sleep_mode=True,enable_prefix_caching=False,enforce_eager=True,trust_remote_code=False,seed=seed)
    spec_sync=t31.sync_spec(model); t31.r4.sync_check(llm,model,spec_sync); llm.sleep(level=2)
    model=model.to('cuda'); model.train(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    fd_model=None; fd_init_seconds=0.0; fd_storage_isolated=None
    if cli.method!='standard':
        t_fd_init=time.perf_counter()
        fd_model=AutoModelForCausalLM.from_pretrained(init_source,torch_dtype=torch.float32,local_files_only=True,attn_implementation='sdpa',trust_remote_code=False).to('cuda')
        fd_model.eval()
        for p_fd in fd_model.parameters(): p_fd.requires_grad_(False)
        fd_init_seconds=time.perf_counter()-t_fd_init
        main_ptrs={p.data_ptr() for p in model.parameters()}|{b.data_ptr() for b in model.buffers()}
        fd_ptrs={p.data_ptr() for p in fd_model.parameters()}|{b.data_ptr() for b in fd_model.buffers()}
        fd_storage_isolated=(len(main_ptrs.intersection(fd_ptrs))==0)
        if not fd_storage_isolated: raise RuntimeError('isolated FP32 FD worker shares storage with main BF16 policy')
        emit('FD_WORKER_MODEL_INITIALIZED',method=cli.method,dtype=str(next(fd_model.parameters()).dtype),init_seconds=fd_init_seconds,storage_isolated=fd_storage_isolated,gpu_allocated_gib=torch.cuda.memory_allocated()/2**30)
    params=list(model.parameters()); masters=[torch.nn.Parameter(x.detach().float().clone()) for x in params]
    optimizer=torch.optim.AdamW(masters,lr=args.lr,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda _:1.0)
    sampler=FrozenRandomBatchStream(len(questions),64,seed)
    payload,anchor_index,restore=t31.restore_full_checkpoint(init_source,model,masters,optimizer,scheduler,sampler)
    step=int(payload['step']); cursor=int(payload['cursor']); attempt=int(payload['attempt'])
    if step!=int(source_meta['step']) or cursor!=int(source_meta['cursor']): raise RuntimeError('checkpoint trainer state differs from complete.json')
    seen_attempts=[]
    for f in (out/'rollouts').glob('update_*_attempt_*.jsonl.gz'):
        m=re.match(r'update_\d+_attempt_(\d+)\.jsonl\.gz$',f.name)
        if m: seen_attempts.append(int(m.group(1)))
    attempt=max([attempt]+seen_attempts)
    consecutive_runaway=int(anchor_index.pop('__task32_consecutive_runaway__',0))
    if resume_dir:
        buf_state=anchor_index.pop('__task32_anchor_buffer_state__',None)
        if not isinstance(buf_state,dict): raise RuntimeError('Task32 checkpoint lacks Anchor buffer state')
        buf=RollingAnchorBuffer.from_state_dict(buf_state)
        if buf.capacity!=cli.anchor_buffer_capacity: raise RuntimeError('restored Anchor history buffer capacity differs from frozen candidate setting')
        anchor_index.pop('__task32_anchor_buffer_size__',None)
    else:
        if task_cfg.get('parent_checkpoint'):
            parent_checkpoint=pathlib.Path(task_cfg['parent_checkpoint']).expanduser().resolve()
            parent_run_root=parent_checkpoint.parent.parent
            source_roots=[(parent_run_root,int(task_cfg['initial_step'])),(pathlib.Path(initial['run_root']),step)]
        else:
            source_roots=[(pathlib.Path(initial['run_root']),step)]
        buf=RollingAnchorBuffer(capacity=cli.anchor_buffer_capacity,trajectories_per_question=1)
        history_ids=add_task31_anchors(buf,source_roots)
        restored_ids={str(q) for q in anchor_index if not str(q).startswith('__')}
        if history_ids!=restored_ids: raise RuntimeError(f'Anchor history reconstruction mismatch: logs={len(history_ids)} checkpoint_index={len(restored_ids)} missing={len(restored_ids-history_ids)} extra={len(history_ids-restored_ids)}')
        if len(buf)<cli.anchor_capacity: raise RuntimeError(f'insufficient historical all-correct anchors: {len(buf)} < K={cli.anchor_capacity}')
    if not resume_dir:
        anchor_preview=buf.select([],step)[-cli.anchor_capacity:]
        emit('INITIAL_STATE_RESTORED',method=cli.method,step=step,cursor=cursor,restore_checks=restore,buffer_count=len(buf),checkpoint_anchor_index_count=len(restored_ids),anchor_history_roots=[{'root':str(r),'max_step':m} for r,m in source_roots],anchor_buffer_capacity=buf.capacity,anchor_active_K=cli.anchor_capacity,anchor_ids=[x['question_id'] for x in anchor_preview],optimizer_step=step)
    eval_steps_set={int(x) for x in cli.eval_steps.split(',') if x.strip()}
    perm_steps_set={int(x) for x in cli.permanent_steps.split(',') if x.strip()}
    deadline=(t0+cli.soft_seconds) if int(cli.soft_seconds)>0 else float('inf'); instability=False; anchor_cache=None
    while step<args.target_steps:
        if time.perf_counter()>=deadline: break
        update_index=step; next_step=step+1; indices=sampler.next_indices(); batch=[questions[i] for i in indices]; cursor+=len(batch)
        attempt+=1
        input_path=out/'updates'/f'step_{next_step:06d}_attempt_{attempt:06d}_input.json'
        t31.atomic_json(input_path,{'method':cli.method,'global_step':next_step,'question_ids':[q['id'] for q in batch],
            'source_row_indices':[q['source_row_index'] for q in batch],'sampling_seeds':[seed+update_index*1_000_000+j*100 for j in range(64)],
            'cursor_after_batch':cursor,'anchor_buffer_before':[x['question_id'] for x in buf.select([],next_step)]})
        started=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); timings={}
        t=time.perf_counter(); llm.wake_up(tags=['weights']); llm.collective_rpc('reload_weights'); t31.r4.sync_check(llm,model,spec_sync); llm.wake_up(tags=['kv_cache']); timings['synchronization_seconds']=time.perf_counter()-t
        emit('VLLM_SYNC_CONFIRMED_FOR_PREVIOUS_UPDATE',loaded_model_step=update_index,upcoming_update=next_step,seconds=timings['synchronization_seconds'])
        t=time.perf_counter(); items,groups,events,lengths=t31.collect_batch(llm,tokenizer,batch,args,update_index,attempt); timings['rollout_seconds']=time.perf_counter()-t
        llm.sleep(level=2)
        reference_meta=freeze_actor_old_logprobs(model,items,tokenizer.pad_token_id,args.micro_responses)
        t31.atomic_gzip_jsonl(out/'rollouts'/f'update_{next_step:06d}_attempt_{attempt:06d}.jsonl.gz',items)
        t31.atomic_gzip_jsonl(out/'anchors'/f'step_{next_step:06d}_attempt_{attempt:06d}.jsonl.gz',events)
        rewards=[float(x['reward']) for x in items]; mixed=sum(0<g['correct']<8 for g in groups); allright=sum(g['correct']==8 for g in groups); allwrong=sum(g['correct']==0 for g in groups)
        qids_list=[str(x['question_id']) for x in items]; qids=set(qids_list); available_anchors=buf.select(qids,next_step)
        if len(available_anchors)<cli.anchor_capacity and cli.method=='iso_gain_m2':
            raise RuntimeError(f'only {len(available_anchors)} nonoverlapping valid anchors remain; M2 requires K={cli.anchor_capacity}')
        anchors=available_anchors[-cli.anchor_capacity:]
        diag_this_step=bool(cli.diagnostics and (next_step==initial_step+1 or next_step==args.target_steps or (int(cli.detailed_diagnostic_interval)>0 and next_step%int(cli.detailed_diagnostic_interval)==0)))
        batch_before=None; anchor_before=None; anchor_tokens=sum(len(a['reference_token_ids']) for a in anchors)
        if diag_this_step:
            t=time.perf_counter(); batch_before=evaluate_frozen(model,items,tokenizer.pad_token_id,args,args.micro_responses); timings['pre_update_eval_seconds']=time.perf_counter()-t
            anchor_before=anchor_nll(model,anchors) if anchors else None
        else: timings['pre_update_eval_seconds']=0.
        t=time.perf_counter(); loss0=backward_full_batch_fixed(model,items,tokenizer.pad_token_id,args.micro_responses,args); timings['baseline_backward_seconds']=time.perf_counter()-t
        if loss0['sampler_trainer_logprob_mae']>.10: raise RuntimeError('sampler/trainer logprob MAE > 0.10')
        g0_present=[p.grad is not None for p in params]
        g0=[torch.zeros_like(p,dtype=torch.float32) if p.grad is None else p.grad.detach().float().clone() for p in params]
        grad_norm0=float(vec_norm(g0).item()); model.zero_grad(set_to_none=True)
        intervention=(cli.method!='standard' and ((next_step-initial_step)%cli.intervention_interval==0))
        anchor_refresh_step=None; anchor_cache_reused=False; anchors_for_gradient=[]
        if not intervention:
            delta=torch.zeros(len(items),dtype=torch.float64,device='cuda'); projection={'fallback':False,'l2_norm':0.,'equality_residual':0.,'halfspace_margin':None,'gain_equality_residual':None,'iterations':0}
            score_rows=None; learn_dir=None; cost_dir=None; timings['anchor_backward_seconds']=0.; timings['adamw_mapping_seconds']=0.; timings['directional_derivative_seconds']=0.; timings['solver_seconds']=0.
            directional_backend='not_applicable_standard'; directional_fd_active=0; directional_fd_epsilon=None
            hS=[]; anchor_before=anchor_before if diag_this_step else None; anchor_tokens=anchor_tokens if cli.diagnostics else 0
            u0=[]; spec=None; av=[]; vv=[]; clip_scale=1.
        else:
            t=time.perf_counter(); anchor_refresh_step=None; anchor_cache_reused=False
            if cli.method=='iso_gain_m2':
                refresh=(anchor_cache is None or next_step-int(anchor_cache['step'])>=cli.anchor_refresh_period or bool(qids.intersection(anchor_cache['question_ids'])))
                if refresh:
                    if anchors: hS,_,_=anchor_backward(model,anchors)
                    else: hS=[torch.zeros_like(g) for g in g0]
                    anchor_cache={'step':next_step,'anchors':anchors,'grads':hS,'question_ids':{x['question_id'] for x in anchors}}
                else: hS=anchor_cache['grads']; anchor_cache_reused=True
                anchors_for_gradient=anchor_cache['anchors']; anchor_refresh_step=int(anchor_cache['step'])
            else: hS=[torch.zeros_like(g) for g in g0]; anchors_for_gradient=[]
            timings['anchor_backward_seconds']=time.perf_counter()-t
            optimizer.zero_grad(set_to_none=True)
            t=time.perf_counter(); spec,av,vv,learn_dir,norm_dir,u0,grad_norm0,clip_scale=optimizer_map(masters,g0,optimizer,next_step)
            if cli.method=='iso_gain_norm': cost_dir=norm_dir
            else: cost_dir=[m2_preconditioned_anchor(h,g,v,spec.lr,spec.beta1,spec.beta2,spec.eps,next_step) for h,g,v in zip(hS,g0,vv,strict=True)]
            timings['adamw_mapping_seconds']=time.perf_counter()-t
            directional_backend='central_fd_isolated_fp32_worker'; directional_fd_active=sum(float(x['adv'])!=0. for x in items); directional_fd_epsilon=1e-3
            zero_pert_ctrl=None
            if cli.zero_perturbation_check_first_step and next_step==initial_step+1:
                pre_fd_params=[p.detach().cpu().clone() for p in params]
                pre_fd_dtypes=[str(p.dtype) for p in params]
                pre_fd_training=model.training
                pre_fd_old_lp=[list(map(float,r['old_lp'])) for r in items]
                g0_cpu=[g.detach().float().cpu().clone() for g in g0]
            timings['fd_worker_sync_seconds']=sync_fd_worker(fd_model,model)
            t=time.perf_counter(); progress={'progress_path':str(out/'updates'/f'step_{next_step:06d}_directional_progress.json')}
            learn_scores,cost_scores,timing=direction_scores(fd_model,items,tokenizer.pad_token_id,args,learn_dir,cost_dir,progress); timings['directional_derivative_seconds']=timing
            if cli.zero_perturbation_check_first_step and next_step==initial_step+1:
                post_fd_equal=all(torch.equal(a,b.cpu()) for a,b in zip(pre_fd_params,params))
                post_fd_dtypes_equal=([str(p.dtype) for p in params]==pre_fd_dtypes)
                post_fd_training_equal=(model.training==pre_fd_training)
                old_lp_unchanged=(all(list(map(float,r['old_lp']))==ref for r,ref in zip(items,pre_fd_old_lp)))
                model.zero_grad(set_to_none=True)
                m_zero=backward_full_batch_fixed(model,items,tokenizer.pad_token_id,args.micro_responses,args)
                g_zero_cpu=[torch.zeros_like(p,dtype=torch.float32).cpu() if p.grad is None else p.grad.detach().float().cpu().clone() for p in params]
                model.zero_grad(set_to_none=True)
                zero_pert_ctrl={'params_torch_equal':post_fd_equal,'dtypes_equal':post_fd_dtypes_equal,'training_flag_equal':post_fd_training_equal,'actor_old_lp_unchanged':old_lp_unchanged,'zero_backward_metrics':m_zero,'grad_diff_vs_g0':grad_diff_cpu(g0_cpu,g_zero_cpu)}
                emit('R6_FIRST_STEP_ZERO_PERTURBATION_CHECK',step=next_step,**zero_pert_ctrl)
                del pre_fd_params,g0_cpu,g_zero_cpu
            t=time.perf_counter(); cost=torch.tensor(cost_scores,device='cuda',dtype=torch.float64); learn=torch.tensor(learn_scores,device='cuda',dtype=torch.float64)
            proj,keys,eligible,projection_meta=candidate_from_scores(cost,learn,items,cli.gain_constraint,cli.alpha,cli.total_radius); delta=proj.delta; projection={**projection_meta,'fallback':proj.fallback,'l2_norm':proj.l2_norm,'equality_residual':proj.equality_residual,
                'halfspace_margin':proj.halfspace_margin,'gain_equality_residual':proj.gain_equality_residual,'box_violation':proj.box_violation,'iterations':proj.iterations,
                'eligible_question_count':len(eligible),'eligible_rollout_count':sum(q in eligible for q in qids_list),
                'predicted_learning_gain_delta':float(torch.dot(delta,learn).item()),'predicted_cost_delta':float(torch.dot(delta,cost).item()),
                'learn_score_sum':float(learn.sum().item()),'cost_score_sum':float(cost.sum().item())}
            timings['solver_seconds']=time.perf_counter()-t
            del cost,learn,cost_scores,learn_scores,learn_dir,cost_dir,norm_dir,hS,av,vv,u0
        weight_rows=[]
        for row,dw in zip(items,delta.detach().cpu().tolist(),strict=True):
            qid=str(row['question_id']); slot=int(row['rollout_index']); rs=int(row['sampling_seed'])
            weight_rows.append({'request_id':f'{run_id}:step{next_step:06d}:{qid}:slot{slot}:seed{rs}',
                'question_id':qid,'source_row_index':int(row['source_row_index']),'rollout_slot':slot,
                'sampling_seed':rs,'reward':float(row['reward']),'advantage':float(row['adv']),'delta_w':float(dw)})
        atomic_json(out/'updates'/f'step_{next_step:06d}_delta_w.json',{'global_step':next_step,'method':cli.method,
            'intervention_applied':intervention,'gain_constraint':cli.gain_constraint if intervention else None,
            'configured_total_l2_radius':cli.total_radius if intervention else 0.,
            'configured_per_weight_alpha':cli.alpha if intervention else 0.,'projection':projection,'request_weights':weight_rows})
        optimizer.zero_grad(set_to_none=True)
        if not intervention:
            source_grads,source_present=g0,g0_present
            weighted=items; weighted_metrics=loss0; timings['weighted_backward_seconds']=0.
            model_grad_norm=grad_norm0
        else:
            model.zero_grad(set_to_none=True)
            weighted=[]
            for row,dw in zip(items,delta.tolist(),strict=True):
                r=dict(row); r['adv']=float(row['adv'])*(1.+float(dw)); weighted.append(r)
            t=time.perf_counter(); weighted_metrics=backward_full_batch_fixed(model,weighted,tokenizer.pad_token_id,args.micro_responses,args); timings['weighted_backward_seconds']=time.perf_counter()-t
            source_grads,source_present,model_grad_norm=snapshot_model_grads(params)
            model.zero_grad(set_to_none=True)
        installed_grad_norm,master_grad_nonempty=install_saved_master_grads(masters,source_grads,source_present)
        grad_install_norm_abs_error=abs(installed_grad_norm-model_grad_norm)
        grad_install_norm_relative_error=grad_install_norm_abs_error/max(abs(model_grad_norm),1e-30)
        grad_norm=float(torch.nn.utils.clip_grad_norm_(masters,1.,error_if_nonfinite=True))
        if not math.isfinite(grad_norm): raise FloatingPointError('nonfinite weighted gradient norm')
        if mixed>0 and grad_norm<=0:
            raise RuntimeError('mixed-reward batch produced a zero installed Master gradient')
        if not intervention: optimizer_map_meta={'baseline_grad_norm':grad_norm0,'clip_scale':min(1.,1./max(grad_norm0,1e-30)),'mapping_step':next_step}
        else: optimizer_map_meta={'baseline_grad_norm':grad_norm0,'weighted_grad_norm_preclip':grad_norm,'clip_scale_baseline':clip_scale,'mapping_step':next_step}
        oldv=[]; b2=optimizer.param_groups[0]['betas'][1]
        for m in masters:
            st=optimizer.state.get(m,{})
            oldv.append(st.get('exp_avg_sq',torch.zeros_like(m)).detach())
        second_before=second_moment_summary(optimizer,next_step-1) if next_step>1 else {'raw_exp_avg_sq_mean':0.,'bias_corrected_exp_avg_sq_mean':0.,'elements':0}
        master_before_cpu=[m.detach().cpu().clone() for m in masters]
        master_grad_norm_preclip=installed_grad_norm
        master_grad_norm_postclip=float(vec_norm([torch.zeros_like(m,dtype=torch.float32) if m.grad is None else m.grad.detach().float() for m in masters]).item())
        master_grad_nonzero_parameters=sum(bool(m.grad is not None and torch.count_nonzero(m.grad).item()>0) for m in masters)
        step_before=[int(st['step'].item()) for st in optimizer.state.values() if 'step' in st]
        if not math.isfinite(grad_norm): raise FloatingPointError('nonfinite before optimizer')
        t=time.perf_counter(); optimizer.step(); scheduler.step(); model.zero_grad(set_to_none=True); optimizer.zero_grad(set_to_none=True)
        stepped=[int(st['step'].item()) for st in optimizer.state.values() if 'step' in st]
        if not stepped or min(stepped)!=next_step or max(stepped)!=next_step:
            raise RuntimeError(f'AdamW did not advance exactly once to Step{next_step}: {min(stepped) if stepped else None}..{max(stepped) if stepped else None}')
        update_sq=0.; update_absmax=0.; changed=0; master_update_sq=0.; master_changed=0
        with torch.no_grad():
            for pm,pf,old_master_cpu in zip(params,masters,master_before_cpu,strict=True):
                if not torch.isfinite(pf).all(): raise FloatingPointError('nonfinite FP32 master after update')
                master_delta=pf.detach().cpu()-old_master_cpu
                master_update_sq+=float(torch.sum(master_delta.double()*master_delta.double()).item())
                master_changed+=int(torch.count_nonzero(master_delta).item())
                new=pf.to(pm.dtype); d=new.float()-pm.float(); update_sq+=float(torch.sum(d.double()*d.double()).item()); update_absmax=max(update_absmax,float(d.abs().max())); changed+=int(torch.count_nonzero(d).item()); pm.copy_(new)
        master_update_l2=math.sqrt(master_update_sq)
        if master_grad_nonzero_parameters>0 and master_update_l2<=0:
            raise RuntimeError('nonzero Master gradients produced no FP32 Master parameter update')
        timings['optimizer_seconds']=time.perf_counter()-t; step=next_step; torch.cuda.synchronize()
        post=None; anchor_after=None; frozen_base_after=None; frozen_weighted_after=None
        if diag_this_step:
            t=time.perf_counter(); post=evaluate_frozen(model,items,tokenizer.pad_token_id,args,args.micro_responses); anchor_after=anchor_nll(model,anchors) if anchors else None
            frozen_base_after=evaluate_fixed_objective(model,items,tokenizer.pad_token_id,args.micro_responses,args)
            frozen_weighted_after=evaluate_fixed_objective(model,weighted,tokenizer.pad_token_id,args.micro_responses,args)
            eval_s=time.perf_counter()-t
        else: eval_s=0.0
        mean_resp_len=sum(lengths)/len(lengths)
        trunc_frac=sum(x['truncated'] for x in items)/len(items)
        consecutive_runaway,instability=update_length_runaway_state(consecutive_runaway,mean_resp_len,trunc_frac)
        accepted_anchor_events=0; accepted_events=[]
        for ev in events:
            if strict_anchor_event(ev) and buf.add_task31_anchor_event(ev,acquisition_step=step):
                accepted_anchor_events+=1; accepted_events.append(ev)
        update_anchor_meta(anchor_index,accepted_events,step)
        t=time.perf_counter(); t31.write_sync_snapshot(model,tokenizer,out/'sync_snapshot'); timings['snapshot_sync_seconds']=time.perf_counter()-t
        t=time.perf_counter(); meta={**anchor_index,'__task32_anchor_buffer_state__':buf.state_dict(),'__task32_anchor_buffer_size__':len(buf),'__task32_consecutive_runaway__':consecutive_runaway}
        final=(step%cli.checkpoint_save_every==0 or step==args.target_steps or step in perm_steps_set or instability); ck=t31.save_full_checkpoint(model,tokenizer,masters,optimizer,scheduler,sampler,meta,out,step,cursor,attempt,args,final); timings['checkpoint_save_seconds']=time.perf_counter()-t
        if step in eval_steps_set or instability:
            t31.save_lightweight_eval_checkpoint(model,tokenizer,out,step,run_id=run_id)
        metric={'runner_version':'task32_main_v1','run_id':run_id,'method':cli.method,'seed':seed,'global_step':step,'actual_optimizer_step':step,'cursor':cursor,'attempt':attempt,'question_ids':[q['id'] for q in batch],
            'detailed_diagnostic_executed':diag_this_step,'detailed_diagnostic_interval':int(cli.detailed_diagnostic_interval),
            'length_runaway_consecutive':consecutive_runaway,'length_runaway_triggered':instability,'truncation_fraction':trunc_frac,
            'isolated_fd_worker_enabled':bool(fd_model is not None),'fd_worker_init_seconds':fd_init_seconds,'fd_worker_storage_isolated':fd_storage_isolated,
            'first_step_zero_perturbation_control':zero_pert_ctrl if intervention else None,
            'rollouts':len(items),'reward_correct':int(sum(rewards)),'reward_incorrect':len(rewards)-int(sum(rewards)),'mixed_groups':mixed,'all_correct_groups':allright,'all_wrong_groups':allwrong,
            'mean_reward':sum(rewards)/len(rewards),'generated_tokens':sum(lengths),'mean_response_tokens':sum(lengths)/len(lengths),'truncations':sum(x['truncated'] for x in items),
            'generated_tokens_per_second':sum(lengths)/max(timings['rollout_seconds'],1e-9),'baseline_policy_loss':loss0['policy_loss'],'weighted_policy_loss':weighted_metrics['policy_loss'],
            'sampler_actor_logprob_mae':loss0['sampler_trainer_logprob_mae'],'baseline_gradient_norm':grad_norm0,
            'objective_mode':args.objective_mode,'old_logprob_mode':args.old_logprob_mode,'clip_ratio_c':args.clip_ratio_c,'log_ratio_clamp':args.log_ratio_clamp,
            'old_logprob_reference_source':'single actor-recomputed theta0 reference, fixed across objective/FD/weighted backward/frozen evaluation',
            'actor_old_logprob_reference':reference_meta,'baseline_ratio_mean':loss0['ratio_mean'],'baseline_ratio_min':loss0['ratio_min'],'baseline_ratio_max':loss0['ratio_max'],'baseline_dual_clip_tokens':loss0['dual_clip_tokens'],
            'weighted_ratio_mean':weighted_metrics['ratio_mean'],'weighted_ratio_min':weighted_metrics['ratio_min'],'weighted_ratio_max':weighted_metrics['ratio_max'],'weighted_dual_clip_tokens':weighted_metrics['dual_clip_tokens'],
            'frozen_base_objective_before':loss0['policy_loss'],'frozen_base_objective_after':None if frozen_base_after is None else frozen_base_after['objective_loss'],
            'frozen_base_objective_gain_loss_reduction':None if frozen_base_after is None else loss0['policy_loss']-frozen_base_after['objective_loss'],
            'frozen_weighted_objective_before':weighted_metrics['policy_loss'],'frozen_weighted_objective_after':None if frozen_weighted_after is None else frozen_weighted_after['objective_loss'],
            'frozen_weighted_objective_gain_loss_reduction':None if frozen_weighted_after is None else weighted_metrics['policy_loss']-frozen_weighted_after['objective_loss'],
            'frozen_base_objective_after_metrics':frozen_base_after,'frozen_weighted_objective_after_metrics':frozen_weighted_after,
            'model_gradient_norm_before_master_install':model_grad_norm,'master_gradient_norm_after_install':installed_grad_norm,
            'gradient_install_norm_abs_error':grad_install_norm_abs_error,'gradient_install_norm_relative_error':grad_install_norm_relative_error,
            'master_gradient_nonempty_parameter_count':master_grad_nonempty,'master_gradient_nonzero_parameter_count':master_grad_nonzero_parameters,
            'master_gradient_norm_preclip':master_grad_norm_preclip,'master_gradient_norm_postclip':master_grad_norm_postclip,
            'gradient_clip_returned_preclip_norm':grad_norm,'master_parameter_update_l2_fp32':master_update_l2,
            'master_parameters_changed':master_changed,'policy_update_l2_bf16':math.sqrt(update_sq),'policy_update_absmax_bf16':update_absmax,'changed_bf16_elements':changed,
            'optimizer_state_step_before_minmax':[min(step_before) if step_before else None,max(step_before) if step_before else None],
            'optimizer_step_once':True,'optimizer_state_step':next_step,'optimizer_state_step_minmax':[min(stepped),max(stepped)],
            'vllm_sync_verified_for_previous_update':True,'vllm_loaded_model_step_before_rollout':update_index,'vllm_sync_method':'write_sync_snapshot + reload_weights + sync_check at beginning of subsequent update',
            'runtime_environment':{k:os.environ.get(k) for k in ('VLLM_USE_FLASHINFER_SAMPLER','VLLM_ALLOW_INSECURE_SERIALIZATION','VLLM_ATTENTION_BACKEND','TMPDIR','VLLM_CACHE_ROOT','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR')},
            'adamw_moments_before':second_before,'adamw_moments_after':second_moment_summary(optimizer,step),
            'anchor_count':len(anchors),'anchor_ids':[a['question_id'] for a in anchors],'anchor_ages':[a['age_steps'] for a in anchors],
            'anchor_history_buffer_capacity':buf.capacity,'anchor_active_K':cli.anchor_capacity,'anchor_current_batch_overlap_excluded':True,
            'anchor_tokens':anchor_tokens,'anchor_nll_before':anchor_before,'anchor_nll_after':anchor_after,'anchor_nll_change':None if anchor_before is None else anchor_after-anchor_before,
            'frozen_batch_pre_update':batch_before,'frozen_batch_post_update':post,
            'measured_frozen_batch_logprob_shift_per_token':None if post is None or batch_before is None else post['mean_logprob_per_token']-batch_before['mean_logprob_per_token'],
            'directional_derivative_backend':directional_backend,'directional_fd_epsilon_l2':directional_fd_epsilon,'directional_fd_active_rollouts':directional_fd_active,
            'projection':projection,'intervention_applied':intervention,'gain_constraint':cli.gain_constraint,'total_l2_radius':cli.total_radius,'per_weight_alpha':cli.alpha,
            'intervention_interval':cli.intervention_interval,'anchor_gradient_refresh_period_M':cli.anchor_refresh_period,
            'anchor_gradient_refresh_step':anchor_refresh_step,'anchor_gradient_cache_reused':anchor_cache_reused,
            'anchor_gradient_ids':[x['question_id'] for x in anchors_for_gradient],
            'anchor_gradient_ages':[max(0,next_step-int(x['acquisition_step'])) for x in anchors_for_gradient],
            'anchor_events_accepted':accepted_anchor_events,'anchor_buffer_size':len(buf),'K':cli.anchor_capacity,
            'diagnostics_enabled':cli.diagnostics,'weight_delta_l2':float(torch.linalg.vector_norm(delta.double()).item()),'weight_min':float(delta.min()),'weight_max':float(delta.max()),
            'weight_zero_sum_max':projection.get('equality_residual'),'optimizer_map':optimizer_map_meta,'timings':timings,'post_eval_seconds':eval_s,
            'policy_snapshot_ready_for_next_step':True,
            'total_step_seconds':time.perf_counter()-started,'checkpoint_path':str(ck),'gpu_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
            'gpu_peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'gpu':torch.cuda.get_device_name(0)}
        with (out/'metrics.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(metric,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
        atomic_json(out/'steps'/f'step_{step:06d}.json',metric); emit('TASK32_ONLINE_STEP_COMPLETED',**metric)
        if instability: emit('TASK32_LENGTH_RUNAWAY_STOP',run_id=run_id,step=step,consecutive_runaway=consecutive_runaway,mean_response_length=mean_resp_len,truncation_fraction=trunc_frac); break
        if int(cli.soft_seconds)>0 and time.perf_counter()-t0>=cli.soft_seconds: emit('SAFE_STOP_AT_UPDATE_BOUNDARY',step=step); break
    llm.sleep(level=2)
    emit('TASK32_ONLINE_METHOD_SEGMENT_COMPLETE',method=cli.method,step=step,target_step=args.target_steps,completed_updates=step-initial_step,
         checkpoint=str(out/'latest_recovery.json'),elapsed_seconds=time.perf_counter()-t0)
    if step<int(args.target_steps) and not instability and (int(cli.soft_seconds)<=0 or time.perf_counter()-t0<cli.soft_seconds): raise RuntimeError('method stopped before target without soft cutoff')

if __name__=='__main__': main()
