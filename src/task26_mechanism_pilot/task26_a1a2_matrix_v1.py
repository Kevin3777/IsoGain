#!/usr/bin/env python3
"""Task26 A1/A2 first-Batch matrix using frozen Task25 assets only.

Directly differentiates the frozen weighted A-B loss at Step20 in the exact
microbatch order, then applies the saved Step20 AdamW state. It performs no
optimizer step and no model update. The only persistent outputs are compact
direction/question matrices; full vectors live in node-local scratch.
"""
from __future__ import annotations
import argparse, csv, gc, json, math, os, sys, time, datetime, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T25=ROOT/'artifacts/p1b1_v2/task25_pilot1_20261208'
OUT=ROOT/'artifacts/p1b1_v2/task26_pilot2a_v3'
STEP20=ROOT/'artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
T25S=T25/'scripts'
sys.path.insert(0,str(T25S))
from task25_batch_sensitivity_v1 import canonical_name, enable_layer_checkpointing, logprobs, save_param_grads
from task25_retention_collateral_eval import frozen_probes

CHUNK=1_000_000
TEMP=0.6
SOURCE_VERSION='task26-r4.3.3-20261209.4'

def readj(path):
    with Path(path).open('r',encoding='utf-8',newline='') as f:
        return [json.loads(line) for line in f if line.strip()]

def readcsv(path):
    with Path(path).open('r',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def write_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def write_csv(path,rows):
    if not rows:return
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def canonical_layout(path):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    return d['parameters'] if isinstance(d,dict) else d

def nrm(v): return math.sqrt(max(float(v),0.0))

def stream_pair_compare(path_a,path_b,n):
    a=np.memmap(path_a,dtype=np.float32,mode='r',shape=(n,));b=np.memmap(path_b,dtype=np.float32,mode='r',shape=(n,))
    aa=bb=dd=ab=0.0
    for i in range(0,n,CHUNK):
        x=np.asarray(a[i:i+CHUNK],dtype=np.float64);y=np.asarray(b[i:i+CHUNK],dtype=np.float64)
        aa+=float(np.dot(x,x));bb+=float(np.dot(y,y));d=x-y;dd+=float(np.dot(d,d));ab+=float(np.dot(x,y))
    del a,b
    return {'relative_l2':math.sqrt(dd)/max(math.sqrt(bb),1e-300),'cosine':ab/max(math.sqrt(aa*bb),1e-300),'norm_a':math.sqrt(aa),'norm_b':math.sqrt(bb)}

def fp64_torch_adamw_reference(gpath,layout,opt,actual_upath,n_total,torch):
    """FP64 Torch AdamW reference on real Step20 slices plus streamed full-vector reconstruction."""
    state=opt['state'];groups=opt['param_groups']
    if len(groups)!=2: raise RuntimeError(f'expected two frozen AdamW parameter groups, got {len(groups)}')
    hyper=[(float(g['lr']),tuple(map(float,g['betas'])),float(g['eps']),float(g['weight_decay']),g.get('foreach'),g.get('fused')) for g in groups]
    if len(set(hyper))!=1: raise RuntimeError(f'FP64 reference requires equivalent frozen groups: {hyper}')
    lr,(b1,b2),eps,wd,foreach,fused=hyper[0]
    if foreach is not False or fused is not False: raise RuntimeError('Task25 AdamW foreach/fused mismatch')
    names=[canonical_name(x['name']) for x in layout]
    group_sets=[set(canonical_name(n) for n in g['params']) for g in groups]
    if len(state)!=len(names): raise RuntimeError(f'optimizer/layout entries differ: {len(state)} != {len(names)}')
    gmap=np.memmap(gpath,dtype=np.float32,mode='r',shape=(n_total,))
    uactual=np.memmap(actual_upath,dtype=np.float32,mode='r',shape=(n_total,))
    err2=ref2=actual2=actual_err2=actual_dot=analytic2=0.0
    sampled={0:0,1:0}; sample_limit=1_000_000
    offset=0;bc1=1-b1**21;bc2=1-b2**21
    for item,name in zip(layout,names,strict=True):
        st=state.get(name)
        if st is None: raise RuntimeError(f'missing Step20 optimizer state for {name}')
        if float(st['step'].item())!=20.0: raise RuntimeError(f'{name}: AdamW state is not at step20')
        if name in group_sets[0]: gi=0
        elif name in group_sets[1]: gi=1
        else: raise RuntimeError(f'{name}: parameter absent from optimizer groups')
        n=int(item['numel']);m=st['exp_avg'].detach().cpu().numpy().reshape(-1);v=st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
        for j in range(0,n,CHUNK):
            end=min(n,j+CHUNK);sl=slice(offset+j,offset+end)
            g=np.asarray(gmap[sl],dtype=np.float64);mm=np.asarray(m[j:end],dtype=np.float64);vv=np.asarray(v[j:end],dtype=np.float64)
            mh=(b1*mm+(1-b1)*g)/bc1;vh=(b2*vv+(1-b2)*g*g)/bc2
            ana=-lr*mh/(np.sqrt(np.maximum(vh,0))+eps)
            au=np.asarray(uactual[sl],dtype=np.float64);de=ana-au
            actual2+=float(np.dot(au,au));actual_err2+=float(np.dot(de,de));actual_dot+=float(np.dot(ana,au));analytic2+=float(np.dot(ana,ana))
            if sampled[gi]<sample_limit:
                take=min(end-j,sample_limit-sampled[gi])
                gg=np.array(g[:take],copy=True);mm0=np.array(mm[:take],copy=True);vv0=np.array(vv[:take],copy=True)
                # Compute before Torch AdamW mutates its state tensors.
                analytic=-lr*((b1*mm0+(1-b1)*gg)/bc1)/(np.sqrt(np.maximum((b2*vv0+(1-b2)*gg*gg)/bc2,0))+eps)
                p=torch.nn.Parameter(torch.zeros(take,dtype=torch.float64,device='cpu'))
                p.grad=torch.from_numpy(gg.copy())
                optimizer=torch.optim.AdamW([p],lr=lr,betas=(b1,b2),eps=eps,weight_decay=wd,foreach=False,fused=False)
                optimizer.state[p]={'step':torch.tensor(20.0,dtype=torch.float32),'exp_avg':torch.from_numpy(mm0.copy()),'exp_avg_sq':torch.from_numpy(vv0.copy())}
                optimizer.step();ref=p.detach().numpy()
                difference=analytic-ref;err2+=float(np.dot(difference,difference));ref2+=float(np.dot(ref,ref))
                sampled[gi]+=take
                del p,optimizer,ref,gg,mm0,vv0,analytic,difference
            del g,mm,vv,mh,vh,ana,au,de
        offset+=n
    del gmap,uactual,state
    gc.collect()
    if any(v==0 for v in sampled.values()): raise RuntimeError(f'no FP64 Torch reference coordinates for a parameter group: {sampled}')
    return {'reference':'FP64 torch.optim.AdamW on 1M real Step20 coordinates from each parameter group; full-vector mapping streamed in FP64',
        'optimizer_step_before':20,'optimizer_step_after':21,'parameter_groups':len(groups),'reference_coordinates_by_group':sampled,
        'lr':lr,'betas':[b1,b2],'eps':eps,'weight_decay':wd,'foreach':foreach,'fused':fused,
        'analytic_vs_torch_fp64_relative_l2':math.sqrt(err2)/max(math.sqrt(ref2),1e-300),
        'actual_fp32_update_reconstruction_relative_l2':math.sqrt(actual_err2)/max(math.sqrt(actual2),1e-300),
        'actual_fp32_update_reconstruction_cosine':actual_dot/max(math.sqrt(actual2*analytic2),1e-300),
        'actual_fp32_update_norm_ratio_analytic_to_observed':math.sqrt(analytic2)/max(math.sqrt(actual2),1e-300)}

def adamw_formula(x,m,v,lr,b1,b2,eps):
    bc1=1-b1**21;bc2=1-b2**21
    mh=(b1*m+(1-b1)*x)/bc1
    vh=(b2*v+(1-b2)*x*x)/bc2
    return -lr*mh/(np.sqrt(np.maximum(vh,0))+eps),mh,vh

def prepare_mapping(batch_id,direction,dg_path,layout,opt,gpath,upath,scratch,torch):
    mapping_started=time.perf_counter()
    state=opt['state'];groups=opt['param_groups'];names=[canonical_name(x['name']) for x in layout]
    group_sets=[set(canonical_name(x) for x in g['params']) for g in groups]
    if any(not isinstance(x,str) for g in groups for x in g['params']):
        raise RuntimeError('Frozen optimizer parameter groups do not use named parameters; inspect saved FSDP mapping')
    if any(not (name in group_sets[0] or name in group_sets[1]) for name in names): raise RuntimeError('layout/AdamW group membership mismatch')
    total=sum(int(x['numel']) for x in layout)
    g0=np.memmap(gpath,dtype=np.float32,mode='r',shape=(total,));d=np.memmap(dg_path,dtype=np.float32,mode='r',shape=(total,));ua=np.memmap(upath,dtype=np.float32,mode='r',shape=(total,))
    outdir=scratch/'maps'/direction;outdir.mkdir(parents=True,exist_ok=True)
    shared_u0_path=scratch/'maps'/'_shared_u0_pred.f32'
    shared_u0_exists=shared_u0_path.exists()
    shared_u0=np.memmap(shared_u0_path,dtype=np.float32,mode='r+' if shared_u0_exists else 'w+',shape=(total,))
    # Raw and norm-matched Euclidean maps are scalar multiples of Dg; do not
    # persist full duplicate parameter vectors for either direction.
    outnames=['du_precond_only','du_full_J','uA_finite','uB_finite','du_finite']
    outs={k:np.memmap(outdir/f'{k}.f32',dtype=np.float32,mode='w+',shape=(total,)) for k in outnames}
    # RMS-normalized euclidean map uses the actual baseline update by the frozen protocol.
    gnorm2=unorm2=0.0
    for i in range(0,total,CHUNK):
        gg=np.asarray(g0[i:i+CHUNK],dtype=np.float64);uu=np.asarray(ua[i:i+CHUNK],dtype=np.float64)
        gnorm2+=float(np.dot(gg,gg));unorm2+=float(np.dot(uu,uu))
    eta=math.sqrt(unorm2)/max(math.sqrt(gnorm2),1e-300)
    # Compute each finite intervention's global pre-clip norm first. Task25's
    # frozen max_grad_norm is 1.0 and clipping uses max_norm/(norm+1e-6).
    # The Jacobian at g0 is unclipped (A0 measured ||g0|| < 1); finite A/B
    # mappings still apply their own clipping independently as required.
    side_norm_sq={'A':0.0,'B':0.0}
    offset_item=0
    for item in layout:
        n=int(item['numel'])
        for j in range(0,n,CHUNK):
            end=min(n,j+CHUNK);sl=slice(offset_item+j,offset_item+end)
            gg=np.asarray(g0[sl],dtype=np.float64);dd=np.asarray(d[sl],dtype=np.float64)
            ga=gg+0.5*dd;gb=gg-0.5*dd
            side_norm_sq['A']+=float(np.dot(ga,ga));side_norm_sq['B']+=float(np.dot(gb,gb))
        offset_item+=n
    raw_side_norm={k:math.sqrt(v) for k,v in side_norm_sq.items()}
    max_grad_norm=1.0
    clip_scale={k:min(1.0,max_grad_norm/(v+1e-6)) for k,v in raw_side_norm.items()}
    stats=defaultdict(float);offset=0;max_abs_u0=0.0
    for item,name in zip(layout,names,strict=True):
        n=int(item['numel']);st=state[name];step=float(st['step'].item())
        if step!=20.0: raise RuntimeError(f'{name} AdamW step={step}, expected20')
        m=st['exp_avg'].detach().cpu().numpy().reshape(-1);v=st['exp_avg_sq'].detach().cpu().numpy().reshape(-1)
        gi=0 if name in group_sets[0] else 1
        lr=float(groups[gi]['lr']);b1,b2=map(float,groups[gi]['betas']);eps=float(groups[gi]['eps']);wd=float(groups[gi]['weight_decay'])
        if wd!=0.0: raise RuntimeError('nonzero weight decay requires theta0 in the mapping implementation')
        bc1=1-b1**21;bc2=1-b2**21
        for j in range(0,n,CHUNK):
            end=min(n,j+CHUNK);sl=slice(offset+j,offset+end)
            gg=np.asarray(g0[sl],dtype=np.float64);dd=np.asarray(d[sl],dtype=np.float64)
            mm=np.asarray(m[j:end],dtype=np.float64);vv=np.asarray(v[j:end],dtype=np.float64)
            u0,mh,vh=adamw_formula(gg,mm,vv,lr,b1,b2,eps)
            root=np.sqrt(np.maximum(vh,0));den=root+eps
            jpre=-lr*((1-b1)/bc1)/den
            jfull=jpre.copy();nz=root>0
            jfull[nz]+=lr*((1-b2)/bc2)*mh[nz]*gg[nz]/(root[nz]*den[nz]*den[nz])
            ga=(gg+0.5*dd)*clip_scale['A'];gb=(gg-0.5*dd)*clip_scale['B']
            uA,_,_=adamw_formula(ga,mm,vv,lr,b1,b2,eps)
            uB,_,_=adamw_formula(gb,mm,vv,lr,b1,b2,eps)
            if shared_u0_exists:
                stored=np.asarray(shared_u0[sl],dtype=np.float64)
                if np.max(np.abs(stored-u0),initial=0.0)>2e-7:
                    raise RuntimeError('shared baseline AdamW prediction differs across reward directions')
            else:
                shared_u0[sl]=u0.astype(np.float32)
            vals={'du_precond_only':jpre*dd,'du_full_J':jfull*dd,'uA_finite':uA,'uB_finite':uB,'du_finite':uA-uB}
            for k,val in vals.items():outs[k][sl]=val.astype(np.float32)
            # Scale and direction summaries in FP64.
            stats['g0_norm_sq']+=float(np.dot(gg,gg));stats['Dg_norm_sq']+=float(np.dot(dd,dd))
            stats['pred_u0_norm_sq']+=float(np.dot(u0,u0));stats['u0_actual_norm_sq']+=float(np.dot(np.asarray(ua[sl],dtype=np.float64),np.asarray(ua[sl],dtype=np.float64)))
            stats['grad_direction_cos_num']+=float(np.dot(gg,dd))
            stats['delta_u_finite_norm_sq']+=float(np.dot(uA-uB,uA-uB))
            stats['uA_finite_norm_sq']+=float(np.dot(uA,uA));stats['uB_finite_norm_sq']+=float(np.dot(uB,uB))
            stats['pred_norm_sq_finite']+=0.5*float(np.dot(uA,uA)-np.dot(uB,uB))
            stats['pred_norm_sq_linear_Ug0']+=float(np.dot(u0,jfull*dd))
            au=np.asarray(ua[sl],dtype=np.float64)
            stats['pred_norm_sq_linear_actual_u0']+=float(np.dot(au,jfull*dd))
            stats['v20_quadratic_raw']+=0.5*float(np.dot(vv,uA*uA-uB*uB))
            stats['finite_midpoint_error_sq']+=float(np.dot((0.5*(uA+uB)-u0),(0.5*(uA+uB)-u0)))
            stats['gradient_norm_A_sq']+=float(np.dot(gg+dd/2,gg+dd/2));stats['gradient_norm_B_sq']+=float(np.dot(gg-dd/2,gg-dd/2))
            offset+=0
        offset+=n
        if len(stats) and (names.index(name)+1)%40==0: print(json.dumps({'event':'ADAMW_MAP_PROGRESS','batch_id':batch_id,'direction':direction,'params':names.index(name)+1,'total_params':len(names)}),flush=True)
    for x in outs.values():x.flush()
    shared_u0.flush()
    del g0,d,ua,shared_u0
    return {'paths':{**{k:str(outdir/f'{k}.f32') for k in outnames},'u0_pred':str(shared_u0_path)},
            'euc_raw_scale':-float(groups[0]['lr']),'euc_norm_scale':-eta,'eta_eff_actual_u0_over_g0':eta,
            'mapping_elapsed_seconds':time.perf_counter()-mapping_started,
            'g0_norm':math.sqrt(stats['g0_norm_sq']),'Dg_norm':math.sqrt(stats['Dg_norm_sq']),
            'Dg_cosine_with_g0':stats['grad_direction_cos_num']/max(math.sqrt(stats['g0_norm_sq']*stats['Dg_norm_sq']),1e-300),
            'u0_pred_norm':math.sqrt(stats['pred_u0_norm_sq']),'u0_actual_norm':math.sqrt(stats['u0_actual_norm_sq']),
            'finite_Du_norm':math.sqrt(stats['delta_u_finite_norm_sq']),
            'pred_norm_sq_finite':stats['pred_norm_sq_finite'],'pred_norm_sq_linear_Ug0':stats['pred_norm_sq_linear_Ug0'],
            'pred_norm_sq_linear_actual_u0':stats['pred_norm_sq_linear_actual_u0'],'v20_quadratic_raw':stats['v20_quadratic_raw'],
            'finite_midpoint_error_norm':math.sqrt(stats['finite_midpoint_error_sq']),
            'gradient_norm_A_raw':raw_side_norm['A'],'gradient_norm_B_raw':raw_side_norm['B'],
            'gradient_clip_scale_A':clip_scale['A'],'gradient_clip_scale_B':clip_scale['B'],
            'gradient_clipping_active_A':clip_scale['A']<1.0,'gradient_clipping_active_B':clip_scale['B']<1.0,
            'gradient_norm_A_after_clip':raw_side_norm['A']*clip_scale['A'],'gradient_norm_B_after_clip':raw_side_norm['B']*clip_scale['B'],
            'update_norm_A_finite':math.sqrt(stats['uA_finite_norm_sq']),'update_norm_B_finite':math.sqrt(stats['uB_finite_norm_sq']),
            'update_norm_difference_A_minus_B':math.sqrt(stats['uA_finite_norm_sq'])-math.sqrt(stats['uB_finite_norm_sq']),
            'half_update_norm_squared_difference':stats['pred_norm_sq_finite']}

def make_direction_gradient(batch_id,direction,model,layout,torch,device,scratch):
    batch_dir=T25/'updates'/batch_id
    rolls=readj(T25/'rollouts'/batch_id/'TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl')
    byid={str(r['request_id']):r for r in rolls}
    if len(byid)!=256:raise RuntimeError(f'{batch_id} frozen Rollout request coverage is not256')
    freeze=json.loads((batch_dir/f'TASK25_{batch_id}_DIRECTION_FREEZE.json').read_text(encoding='utf-8'))
    cls=1 if direction=='positive' else 0
    frozen=next(x for x in freeze['constraint_checks'] if int(x['reward_class'])==cls)
    delta_map={str(k):float(v) for k,v in frozen['delta_by_pair'].items()}
    branches={str(x['branch_id']):x for x in readj(T25/'manifests'/f'TASK25_{batch_id}_INTERVENTION_BRANCHES.jsonl')}
    ba=branches[f'{batch_id}-{direction}_A']['weight_map'];bb=branches[f'{batch_id}-{direction}_B']['weight_map']
    diff={rid:float(ba[rid])-float(bb[rid]) for rid in byid}
    pairrows={str(x['pair_id']):x for x in readj(T25/'manifests'/f'TASK25_{batch_id}_CANDIDATE_PAIRS.jsonl')}
    # The frozen constraint record stores delta_by_pair but omits sign. Derive
    # the sign from the authoritative frozen A/B weight maps and verify every pair.
    sign_candidates=[]
    for pid,delta in delta_map.items():
        p=pairrows[pid];denom=2.0*delta
        if abs(denom)>1e-15:
            sign_candidates.append(diff[str(p['request_a'])]/denom)
    if not sign_candidates:raise RuntimeError(f'{batch_id}/{direction}: no nonzero frozen deltas to establish A/B sign')
    sign=1.0 if sign_candidates[0]>0 else -1.0
    if any(not math.isclose(x,sign,rel_tol=0,abs_tol=1e-10) for x in sign_candidates):
        raise RuntimeError(f'{batch_id}/{direction}: frozen branch weights do not share one A/B sign: {sign_candidates}')
    expected={}
    for pid,delta in delta_map.items():
        p=pairrows[pid];fac=2.0*sign*delta
        expected[str(p['request_a'])]=fac;expected[str(p['request_b'])]=-fac
        if int(p['reward_class'])!=cls or str(p['question_id'])!=str(byid[str(p['request_a'])]['question_id']):
            raise RuntimeError(f'{pid}: candidate pair metadata mismatch')
        if not math.isclose(float(byid[str(p['request_a'])]['original_group_advantage']),float(byid[str(p['request_b'])]['original_group_advantage']),abs_tol=1e-7):
            raise RuntimeError(f'{pid}: paired advantages differ')
    for rid in byid:
        if not math.isclose(diff[rid],expected.get(rid,0.0),rel_tol=0,abs_tol=1e-12):
            raise RuntimeError(f'{rid}: frozen branch delta does not match direction manifest')
    trace=readj(batch_dir/'branches'/f'{batch_id}-baseline01'/'task22_microsteps.jsonl')
    if len(trace)!=128:raise RuntimeError(f'{batch_id}: expected128 frozen actual microsteps')
    normset={int(x['normalizer']) for x in trace};trace_ids=[str(r['request_id']) for x in trace for r in x['rows']]
    if len(normset)!=1 or len(trace_ids)!=256 or len(set(trace_ids))!=256 or set(trace_ids)!=set(byid):raise RuntimeError('microbatch order/coverage mismatch')
    normalizer=next(iter(normset));out=scratch/f'Dg_{direction}.f32';model.zero_grad(set_to_none=True)
    changed=0;changed_steps=0;t0=time.perf_counter()
    for si,step in enumerate(trace):
        terms=[];local=0
        for meta in step['rows']:
            rid=str(meta['request_id']);dw=diff[rid]
            if abs(dw)<1e-15:continue
            row=byid[rid];adv=float(row['original_group_advantage'])
            if not math.isclose(float(meta['frozen_advantage']),adv,rel_tol=0,abs_tol=1e-7):raise RuntimeError(f'{rid}: actual microstep advantage mismatch')
            if int(meta['tokens'])!=len(row['completion_token_ids']):raise RuntimeError(f'{rid}: mask/completion mismatch')
            lp=logprobs(model,row['prompt_token_ids'],row['completion_token_ids'],torch,bf16=True)
            terms.append((-dw*adv/normalizer)*lp.sum())
            changed+=1;local+=1
        if terms:
            torch.stack(terms).sum().backward();changed_steps+=1
        if (si+1)%16==0:print(json.dumps({'event':'DIRECTION_GRAD_PROGRESS','batch_id':batch_id,'direction':direction,'microsteps':si+1,'changed_rows':changed,'elapsed_seconds':time.perf_counter()-t0}),flush=True)
    if changed!=len(expected):raise RuntimeError(f'{direction}: changed row count {changed} != frozen expected {len(expected)}')
    save_param_grads(model,out,layout)
    # Norm of the directly differentiated perturbation vector.
    n_total=sum(int(x['numel']) for x in layout);dg=np.memmap(out,dtype=np.float32,mode='r',shape=(n_total,));norm2=0.0
    for i in range(0,n_total,CHUNK):
        v=np.asarray(dg[i:i+CHUNK],dtype=np.float64);norm2+=float(np.dot(v,v))
    del dg;model.zero_grad(set_to_none=True)
    return {'status':'COMPLETE','direction':direction,'changed_rows':changed,'changed_microsteps':changed_steps,
            'normalizer_tokens':normalizer,'gradient_norm':math.sqrt(norm2),'vector':str(out),
            'direct_loss':'negative weighted BF16 temperature-0.6 training logprob, denominator unchanged, exact baseline01 microstep order',
            'elapsed_seconds':time.perf_counter()-t0,'frozen_sign':sign,'candidate_pairs':len(delta_map),'weight_delta_l2':math.sqrt(sum((2*sign*x)**2 for x in delta_map.values()))}

def compare_direct_to_branch_grads(batch_id,direction,dg_path,layout):
    vecdir=T25/'updates'/batch_id/'vectors'
    a=vecdir/f'{batch_id}-{direction}_A.rank0.grad.f32'
    b=vecdir/f'{batch_id}-{direction}_B.rank0.grad.f32'
    if not a.is_file() or not b.is_file():
        raise FileNotFoundError(f'missing saved Task25 gradient vectors: {a}, {b}')
    n=sum(int(x['numel']) for x in layout)
    # Robust resolution without guessing the directory contents.
    candidates_a=list((T25/'updates'/batch_id/'vectors').glob(f'{batch_id}-{direction}_A.rank0.grad.f32'))
    candidates_b=list((T25/'updates'/batch_id/'vectors').glob(f'{batch_id}-{direction}_B.rank0.grad.f32'))
    # More common exact branch suffix is '<batch>-positive_A.rank0.grad.f32'.
    if len(candidates_a)!=1 or len(candidates_b)!=1:raise FileNotFoundError(f'cannot resolve actual branch gradient vectors for {batch_id}/{direction}')
    a,b=candidates_a[0],candidates_b[0]
    ga=np.memmap(a,dtype=np.float32,mode='r',shape=(n,));gb=np.memmap(b,dtype=np.float32,mode='r',shape=(n,));gd=np.memmap(dg_path,dtype=np.float32,mode='r',shape=(n,))
    err2=actual2=direct2=dot=0.0
    for i in range(0,n,CHUNK):
        x=np.asarray(ga[i:i+CHUNK],dtype=np.float64)-np.asarray(gb[i:i+CHUNK],dtype=np.float64)
        y=np.asarray(gd[i:i+CHUNK],dtype=np.float64);e=y-x
        err2+=float(np.dot(e,e));actual2+=float(np.dot(x,x));direct2+=float(np.dot(y,y));dot+=float(np.dot(x,y))
    del ga,gb,gd
    return {'actual_branch_gradient_difference_relative_l2':math.sqrt(err2)/max(math.sqrt(actual2),1e-300),
            'actual_branch_gradient_difference_cosine':dot/max(math.sqrt(actual2*direct2),1e-300),
            'direct_Dg_norm':math.sqrt(direct2),'saved_A_minus_B_gradient_norm':math.sqrt(actual2),
            'classification':'saved branch gradient comparison is post-update diagnostic only'}

def persist_a4_map_cache(batch_id,maps,direction_metrics,layout):
    """Persist only frozen Step20 Dg/AdamW maps needed by the separate A4 pass."""
    total=sum(int(x['numel']) for x in layout);vector_bytes=4*total
    parent=OUT/'a4'/'v2_step17_exposed_math'/'map_cache';parent.mkdir(parents=True,exist_ok=True)
    dest=parent/batch_id
    sources={}
    for direction in ('positive','negative'):
        sources[f'{direction}_Dg.f32']=Path(maps[direction]['Dg'])
        for name in ('du_precond_only','du_full_J','uA_finite','uB_finite'):
            sources[f'{direction}_{name}.f32']=Path(maps[direction][name])
    sources['u0_pred.f32']=Path(maps['positive']['u0_pred'])
    if len(sources)!=11:raise RuntimeError(f'A4 map cache expected 11 vectors, got {len(sources)}')
    if dest.exists():
        meta_path=dest/'TASK26_A4_MAP_CACHE.json'
        if not meta_path.is_file():raise RuntimeError(f'partial existing A4 map cache: {dest}')
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('batch_id')!=batch_id or int(meta.get('vector_bytes',-1))!=vector_bytes:
            raise RuntimeError(f'existing A4 map cache metadata mismatch: {dest}')
        for name in sources:
            if not (dest/name).is_file() or (dest/name).stat().st_size!=vector_bytes:
                raise RuntimeError(f'existing A4 map cache vector invalid: {dest/name}')
        return {'status':'REUSED_COMPLETE','path':str(dest),'vectors':len(sources),
                'bytes':len(sources)*vector_bytes,'manifest':str(meta_path)}
    job=os.environ.get('SLURM_JOB_ID',f'manual-{os.getpid()}')
    tmp=parent/f'.{batch_id}.tmp-{job}'
    if tmp.exists():raise RuntimeError(f'A4 map cache temp path already exists: {tmp}')
    tmp.mkdir()
    for name,src in sources.items():
        if not src.is_file() or src.stat().st_size!=vector_bytes:
            raise RuntimeError(f'A4 map cache source vector invalid: {src}')
        shutil.copyfile(src,tmp/name)
        if (tmp/name).stat().st_size!=vector_bytes:
            raise RuntimeError(f'A4 map cache copy size mismatch: {tmp/name}')
    meta={'status':'COMPLETE','batch_id':batch_id,'source_version':SOURCE_VERSION,
          'mapping_protocol':'Task26-v3 frozen Step20 direct Dg and AdamW maps',
          'optimizer_step':20,'n_parameters':total,'vector_bytes':vector_bytes,
          'vectors':list(sources),
          'map_scalars':{d:{'euc_raw_scale':float(direction_metrics[d]['euc_raw_scale']),
                            'euc_norm_scale':float(direction_metrics[d]['euc_norm_scale'])}
                         for d in ('positive','negative')},
          'created_job_id':os.environ.get('SLURM_JOB_ID'),'evaluation_data_read':False}
    write_json(tmp/'TASK26_A4_MAP_CACHE.json',meta)
    os.replace(tmp,dest)
    return {'status':'COMPLETE','path':str(dest),'vectors':len(sources),
            'bytes':len(sources)*vector_bytes,'manifest':str(dest/'TASK26_A4_MAP_CACHE.json')}

def adamw_map_direction_inputs(batch_id,direction,freeze,branch_plan,rollouts):
    return None

def save_metrics_for_questions(model, state_name, probes, layouts, maps, actual_y, baseline_delta, oracle_updates, outdir, torch, device):
    from torch.utils.checkpoint import checkpoint
    n_total=sum(int(x['numel']) for x in layouts)
    params={canonical_name(n):(n,p) for n,p in model.named_parameters() if p.requires_grad}
    expected={canonical_name(x['name']):x for x in layouts}
    if params.keys()!=expected.keys():raise RuntimeError('retention model parameter set differs from frozen Task25 vector layout')
    for name,item in expected.items():
        if tuple(params[name][1].shape)!=tuple(item['shape']):raise RuntimeError(f'{name}: model/layout shape mismatch')
    qrows=[];t0=time.perf_counter();backward_seconds=0.0;vector_inner_seconds=0.0;device0=torch.device(device)
    # Local maps are read-only memmaps; only one current question gradient exists.
    mapped={};mapped_scales={}
    for dname,files in maps.items():
        mapped[dname]={k:np.memmap(v,dtype=np.float32,mode='r',shape=(n_total,)) for k,v in files.items() if isinstance(v,(str,Path))}
        mapped_scales[dname]={k:float(v) for k,v in files.items() if not isinstance(v,(str,Path))}
    common={'u0_actual':np.memmap(outdir/'_scratch_u0_actual.f32',dtype=np.float32,mode='r',shape=(n_total,)),
            'u0_pred':np.memmap(outdir/'_scratch_u0_pred.f32',dtype=np.float32,mode='r',shape=(n_total,))}
    for qi,probe in enumerate(probes,1):
        model.zero_grad(set_to_none=True)
        ids=list(map(int,probe['prompt_token_ids']))+list(map(int,probe['response_token_ids']))
        if not ids:raise RuntimeError(f"{probe['question_id']}: empty fixed response")
        input_ids=torch.tensor(ids,dtype=torch.long,device=device0).unsqueeze(0);mask=torch.ones_like(input_ids)
        keep=len(probe['response_token_ids'])+1;kwargs={'input_ids':input_ids,'attention_mask':mask,'use_cache':False}
        try:
            kwargs['logits_to_keep']=keep
            with torch.autocast(device_type='cuda',enabled=False): logits=model(**kwargs).logits.float()
            if logits.shape[1]!=keep:raise RuntimeError(f'logits_to_keep alignment: {logits.shape[1]} != {keep}')
            logits=logits[:,:-1,:]
        except TypeError:
            kwargs.pop('logits_to_keep',None)
            with torch.autocast(device_type='cuda',enabled=False): logits=model(**kwargs).logits.float()[:,-keep:-1,:]
        tok=torch.tensor(probe['response_token_ids'],dtype=torch.long,device=device0)
        if logits.shape[1]!=tok.numel():raise RuntimeError('retention response token alignment mismatch')
        lp=torch.log_softmax(logits[0]/TEMP,dim=-1).gather(1,tok[:,None]).squeeze(1)
        loss=-lp.double().mean();tb=time.perf_counter();loss.backward();backward_seconds+=time.perf_counter()-tb
        ti=time.perf_counter()
        scalar=defaultdict(float);off=0
        for item in layouts:
            name=canonical_name(item['name']);p=params[name][1];n=int(item['numel']);g=p.grad
            if g is None:raise RuntimeError(f'{name}: missing per-question NLL gradient')
            gv=g.detach().float().reshape(-1).cpu().numpy()
            for j in range(0,n,CHUNK):
                end=min(n,j+CHUNK);sl=slice(off+j,off+end);h=np.asarray(gv[j:end],dtype=np.float64);h2=h*h
                ua=np.asarray(common['u0_actual'][sl],dtype=np.float64);up=np.asarray(common['u0_pred'][sl],dtype=np.float64)
                scalar['a_actual_u0']+=float(np.dot(h,ua));scalar['a_pred_Ug0']+=float(np.dot(h,up))
                for dname,mm in mapped.items():
                    dg=np.asarray(mm['Dg'][sl],dtype=np.float64)
                    scalar[f's_{dname}_du_euc_raw']+=mapped_scales[dname]['euc_raw_scale']*float(np.dot(h,dg))
                    scalar[f's_{dname}_du_euc_norm']+=mapped_scales[dname]['euc_norm_scale']*float(np.dot(h,dg))
                    for mapname in ['du_precond_only','du_full_J','du_finite']:
                        vv=np.asarray(mm[mapname][sl],dtype=np.float64);scalar[f's_{dname}_{mapname}']+=float(np.dot(h,vv))
                    ua_hat=np.asarray(mm['uA_finite'][sl],dtype=np.float64);ub_hat=np.asarray(mm['uB_finite'][sl],dtype=np.float64)
                    scalar[f'finite_A_{dname}']+=float(np.dot(h,ua_hat));scalar[f'finite_B_{dname}']+=float(np.dot(h,ub_hat))
                    full=np.asarray(mm['du_full_J'][sl],dtype=np.float64)
                    scalar[f'd_diag_fullJ_actualU0_{dname}']+=float(np.dot(h2,ua*full))
                    scalar[f'd_diag_fullJ_predU0_{dname}']+=float(np.dot(h2,up*full))
                    scalar[f'd_diag_finite_{dname}']+=0.5*float(np.dot(h2,ua_hat*ua_hat-ub_hat*ub_hat))
                off+=0
            off+=n
        qid=str(probe['question_id']);base=float(baseline_delta[qid])
        row={'state':state_name,'question_id':qid,'cohort':probe['cohort'],'response_tokens':len(probe['response_token_ids']),
             'source_request_id':probe['source_request_id'],'nll_gradient_definition':'FP32 model/logits, no autocast/TF32, log_softmax(logits/0.6), mean-token NLL',
             'a_actual_u0':scalar['a_actual_u0'],'a_pred_Ug0':scalar['a_pred_Ug0'],'actual_baseline01_delta_nll_per_token':base,
             'actual_baseline01_active':bool(base>0.0),
             'actual_y_positive_signed_nll':actual_y[(qid,'positive')]['signed'],'actual_y_positive_one_sided_nll':actual_y[(qid,'positive')]['one_sided'],
             'actual_y_negative_signed_nll':actual_y[(qid,'negative')]['signed'],'actual_y_negative_one_sided_nll':actual_y[(qid,'negative')]['one_sided']}
        for dname in mapped:
            for mapname in ['du_euc_raw','du_euc_norm','du_precond_only','du_full_J','du_finite']:
                row[f's_{dname}_{mapname}']=scalar[f's_{dname}_{mapname}']
            row[f'finite_A_{dname}']=scalar[f'finite_A_{dname}'];row[f'finite_B_{dname}']=scalar[f'finite_B_{dname}']
            row[f'finite_hinge_{dname}']=max(scalar[f'finite_A_{dname}'],0.0)-max(scalar[f'finite_B_{dname}'],0.0)
            row[f'finite_hinge_midpoint_{dname}']=max(scalar['a_pred_Ug0']+0.5*scalar[f's_{dname}_du_finite'],0.0)-max(scalar['a_pred_Ug0']-0.5*scalar[f's_{dname}_du_finite'],0.0)
            row[f'd_diag_fullJ_actualU0_{dname}']=scalar[f'd_diag_fullJ_actualU0_{dname}']
            row[f'd_diag_fullJ_predU0_{dname}']=scalar[f'd_diag_fullJ_predU0_{dname}']
            row[f'd_diag_finite_{dname}']=scalar[f'd_diag_finite_{dname}']
            row[f'd_projected_full_predU0_{dname}']=scalar['a_pred_Ug0']*scalar[f's_{dname}_du_full_J']
            row[f'd_projected_full_actualU0_{dname}']=scalar['a_actual_u0']*scalar[f's_{dname}_du_full_J']
            # theta0 uses its predicted baseline activation; theta1 uses the
            # actual baseline01 activation, frozen by the protocol.
            hinge_center=base if state_name.startswith('theta1') else scalar['a_pred_Ug0']
            active=float(base>0.0) if state_name.startswith('theta1') else float(scalar['a_pred_Ug0']>0.0)
            for mapname in ['du_euc_raw','du_euc_norm','du_precond_only','du_full_J','du_finite']:
                row[f'active_set_{dname}_{mapname}']=active*scalar[f's_{dname}_{mapname}']
            sfull=scalar[f's_{dname}_du_full_J']
            row[f'finite_hinge_m3_{dname}']=max(hinge_center+0.5*sfull,0.0)-max(hinge_center-0.5*sfull,0.0)
            ua=scalar[f'finite_A_{dname}'];ub=scalar[f'finite_B_{dname}'];u0=scalar['a_pred_Ug0']
            row[f'finite_hinge_m4_{dname}']=max(hinge_center+ua-u0,0.0)-max(hinge_center+ub-u0,0.0)
        # Post-update oracle diagnostics use saved real A/B and baseline01
        # update vectors. They are not deployable predictor inputs.
        for dname,upath in oracle_updates.items():
            av=np.memmap(upath[0],dtype=np.float32,mode='r',shape=(n_total,));bv=np.memmap(upath[1],dtype=np.float32,mode='r',shape=(n_total,))
            dot_a=dot_b=dot_ab=0.0;off=0
            for item in layouts:
                name=canonical_name(item['name']);n=int(item['numel']);gg=params[name][1].grad.detach().float().reshape(-1).cpu().numpy()
                for j in range(0,n,CHUNK):
                    end=min(n,j+CHUNK);sl=slice(off+j,off+end);h=np.asarray(gg[j:end],dtype=np.float64)
                    aa=np.asarray(av[sl],dtype=np.float64)-np.asarray(common['u0_actual'][sl],dtype=np.float64)
                    bb=np.asarray(bv[sl],dtype=np.float64)-np.asarray(common['u0_actual'][sl],dtype=np.float64)
                    dot_a+=float(np.dot(h,aa));dot_b+=float(np.dot(h,bb));dot_ab+=float(np.dot(h,aa-bb))
                off+=n
            active=float(base>0.0)
            row[f'post_update_oracle_signed_{dname}']=dot_ab
            row[f'post_update_oracle_active_set_{dname}']=active*dot_ab
            row[f'post_update_oracle_finite_hinge_{dname}']=max(base+dot_a,0.0)-max(base+dot_b,0.0)
            row[f'post_update_oracle_finite_hinge_m3_{dname}']=max(base+0.5*dot_ab,0.0)-max(base-0.5*dot_ab,0.0)
            del av,bv
        vector_inner_seconds+=time.perf_counter()-ti
        qrows.append(row)
        model.zero_grad(set_to_none=True);del input_ids,mask,logits,tok,lp,loss
        if qi%8==0:print(json.dumps({'event':'QUESTION_GRAD_PROGRESS','state':state_name,'done':qi,'total':len(probes),
            'elapsed_seconds':time.perf_counter()-t0,'cumulative_backward_seconds':backward_seconds,
            'cumulative_vector_inner_seconds':vector_inner_seconds}),flush=True)
    del mapped,common
    return qrows,{'state':state_name,'questions':len(qrows),'elapsed_seconds':time.perf_counter()-t0,
                  'backward_seconds':backward_seconds,'vector_inner_seconds':vector_inner_seconds,
                  'peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),'peak_reserved_bytes':int(torch.cuda.max_memory_reserved())}

def _average_ranks(values):
    values=np.asarray(values,dtype=np.float64);order=np.argsort(values,kind='mergesort');ranks=np.empty(len(values),dtype=np.float64)
    i=0
    while i<len(values):
        j=i+1
        while j<len(values) and values[order[j]]==values[order[i]]:j+=1
        ranks[order[i:j]]=0.5*((i+1)+j)
        i=j
    return ranks

def _spearman_numpy(x,y):
    rx=_average_ranks(x);ry=_average_ranks(y)
    if len(rx)<2 or np.std(rx)==0 or np.std(ry)==0:return None
    return float(np.corrcoef(rx,ry)[0,1])

def tier1_fidelity(rows, sets, state_prefix='', state_name='theta0'):
    """Evaluate each predictor against its predeclared signed or one-sided target."""
    out=[];tie_tol=1e-12
    for direction in ['positive','negative']:
        signed=[(f's_{direction}_{m}',f's_{direction}_{m}','signed_nll') for m in
                ['du_euc_raw','du_euc_norm','du_precond_only','du_full_J','du_finite']]
        one_sided=[(f'active_set_{direction}_{m}',f'active_set_{direction}_{m}','one_sided_nll') for m in
                   ['du_euc_raw','du_euc_norm','du_precond_only','du_full_J','du_finite']]
        one_sided += [(f'finite_hinge_m3_{direction}',f'finite_hinge_m3_{direction}','one_sided_nll'),
                      (f'finite_hinge_m4_{direction}',f'finite_hinge_m4_{direction}','one_sided_nll')]
        oracle_signed=(f'post_update_oracle_signed_{direction}',f'post_update_oracle_signed_{direction}','signed_nll')
        oracle_one=[(f'post_update_oracle_active_set_{direction}',f'post_update_oracle_active_set_{direction}','one_sided_nll'),
                    (f'post_update_oracle_finite_hinge_{direction}',f'post_update_oracle_finite_hinge_{direction}','one_sided_nll'),
                    (f'post_update_oracle_finite_hinge_m3_{direction}',f'post_update_oracle_finite_hinge_m3_{direction}','one_sided_nll')]
        signed.append(oracle_signed);one_sided.extend(oracle_one)
        curvature=[(f'd_diag_fullJ_actualU0_{direction}',f'd_diag_fullJ_actualU0_{direction}'),
                   (f'd_diag_fullJ_predU0_{direction}',f'd_diag_fullJ_predU0_{direction}'),
                   (f'd_diag_finite_{direction}',f'd_diag_finite_{direction}'),
                   (f'd_projected_full_predU0_{direction}',f'd_projected_full_predU0_{direction}'),
                   (f'd_projected_full_actualU0_{direction}',f'd_projected_full_actualU0_{direction}')]
        candidates=[(name,col,'signed_first_order',target) for name,col,target in signed]
        candidates += [(name,col,'active_set_or_finite_hinge',target) for name,col,target in one_sided]
        candidates += [(name,col,'empirical_curvature_proxy','one_sided_nll') for name,col in curvature]
        for setname,qids in sets.items():
            sub=[r for r in rows if r.get('direction')==direction and r.get('question_id') in qids]
            for name,rawcol,pclass,target_kind in candidates:
                col=state_prefix+rawcol
                if not sub or any(col not in r for r in sub):
                    out.append({'batch_id':sub[0].get('batch_id') if sub else None,'state':state_name,'direction':direction,'set':setname,
                                'predictor':state_prefix+name,'predictor_class':pclass,'outcome_target':target_kind,'n':len(sub),
                                'status':'NOT_AVAILABLE','note':'prediction column missing; no substitute was used'})
                    continue
                pred=np.asarray([float(r[col]) for r in sub],dtype=np.float64)
                ycol=f'actual_y_{direction}_{target_kind}'
                actual=np.asarray([float(r[ycol]) for r in sub],dtype=np.float64)
                target_tie=np.abs(actual)<=tie_tol;pred_tie=np.abs(pred)<=tie_tol
                sign_scores=np.where(target_tie|pred_tie,0.5,(np.sign(pred)==np.sign(actual)).astype(np.float64))
                cosine=float(np.dot(pred,actual)/max(float(np.linalg.norm(pred)*np.linalg.norm(actual)),1e-300))
                spearman=_spearman_numpy(pred,actual)
                row={'batch_id':sub[0].get('batch_id'),'state':state_name,'direction':direction,'set':setname,'predictor':state_prefix+name,
                     'predictor_class':pclass,'outcome_target':target_kind,'n':len(sub),'mae_native_scale':None,'rmse_native_scale':None,
                     'sign_accuracy_ties_half':float(np.mean(sign_scores)),'n_target_ties':int(target_tie.sum()),'n_prediction_ties':int(pred_tie.sum()),
                     'tie_tolerance_abs':tie_tol,'uncentered_cosine':cosine,'spearman':spearman,'pearson':None,
                     'interpretation':'raw empirical curvature direction/rank/cosine only; empirical proxy is not a Hessian or Fisher'}
                if pclass!='empirical_curvature_proxy':
                    row['mae_native_scale']=float(np.mean(np.abs(pred-actual)))
                    row['rmse_native_scale']=float(np.sqrt(np.mean((pred-actual)**2)))
                    row['pearson']=float(np.corrcoef(pred,actual)[0,1]) if np.std(pred)>0 and np.std(actual)>0 else None
                    row['interpretation']='Tier1 same-set local linearization fidelity; direct and one-sided targets are matched by predictor family'
                out.append(row)
    return out

def merge_theta1_prediction_columns(q0, q1, batch_id):
    theta1by={str(x['question_id']):x for x in q1}
    identity={'state','question_id','cohort','response_tokens','source_request_id','nll_gradient_definition'}
    rows=[]
    for r in q0:
        qid=str(r['question_id'])
        if qid not in theta1by:raise RuntimeError(f'theta1 row missing for {qid}')
        for direction in ['positive','negative']:
            row={'batch_id':batch_id,'direction':direction,**r}
            for k,v in theta1by[qid].items():
                if k not in identity and isinstance(v,(int,float,np.integer,np.floating)) and not isinstance(v,bool):
                    row[f'theta1_{k}']=v
            rows.append(row)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--batch-id',default='P1',choices=[f'P{i}' for i in range(1,9)]);ap.add_argument('--skip-fp64-reference',action='store_true');args=ap.parse_args()
    print(json.dumps({'event':'SOURCE_VERSION','version':SOURCE_VERSION,'path':str(Path(__file__).resolve()),
        'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},ensure_ascii=False),flush=True)
    import torch
    from task19_fp32_eval import configure_fp32,load_model
    configure_fp32(torch);torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','16')))
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Task26 A1/A2 worker requires exactly one visible H100')
    device=torch.device('cuda:0');bid=args.batch_id;batchdir=T25/'updates'/bid;resultdir=OUT/'results';pred_dir=OUT/'predictions';pred_dir.mkdir(parents=True,exist_ok=True)
    job=os.environ.get('SLURM_JOB_ID','manual');scratch=Path(os.environ.get('SLURM_TMPDIR',f'/tmp/task26-{job}'))
    scratch.mkdir(parents=True,exist_ok=True)
    rolls=readj(T25/'rollouts'/bid/'TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl');byid={str(r['request_id']):r for r in rolls}
    if len(byid)!=256 or len({str(r['question_id']) for r in rolls})!=32:raise RuntimeError('frozen Rollout manifest does not contain256 unique rows and32 prompts')
    layout=canonical_layout(batchdir/'vectors'/f'{bid}-baseline01.rank0.layout.json');n_total=sum(int(x['numel']) for x in layout)
    if n_total!=4022468096:raise RuntimeError(f'Unexpected canonical parameter count: {n_total}')
    vector_bytes=4*n_total
    # Unique large scratch vectors after R4: two Dg directions, one shared
    # u0 prediction, and five per-direction AdamW maps. Euclidean maps are
    # scalar Dg products and are no longer materialized.
    planned_unique_vectors=2+1+2*5
    planned_scratch_bytes=planned_unique_vectors*vector_bytes
    disk=shutil.disk_usage(scratch)
    host_pages=os.sysconf('SC_PHYS_PAGES');host_page_size=os.sysconf('SC_PAGE_SIZE')
    host_ram_bytes=int(host_pages*host_page_size)
    if disk.free < planned_scratch_bytes:
        shared_fallback=OUT/'scratch'/f'task26-{job}'
        shared_fallback.mkdir(parents=True,exist_ok=True)
        fallback_disk=shutil.disk_usage(shared_fallback)
        if fallback_disk.free > disk.free:
            scratch=shared_fallback;disk=fallback_disk
    print(json.dumps({'event':'SCRATCH_CAPACITY','scratch_path':str(scratch),'scratch_total_bytes':disk.total,
        'scratch_free_bytes':disk.free,'planned_unique_vectors':planned_unique_vectors,'vector_bytes':vector_bytes,
        'planned_scratch_bytes':planned_scratch_bytes,'capacity_sufficient':disk.free>=planned_scratch_bytes,
        'host_ram_bytes':host_ram_bytes,'slurm_tmpdir':os.environ.get('SLURM_TMPDIR')},ensure_ascii=False),flush=True)
    g0path=batchdir/'vectors'/f'{bid}-baseline01.rank0.grad.f32';u0path=batchdir/'vectors'/f'{bid}-baseline01.rank0.update.f32'
    if g0path.stat().st_size!=4*n_total or u0path.stat().st_size!=4*n_total:raise RuntimeError('baseline vector size mismatch')
    trace=readj(batchdir/'branches'/f'{bid}-baseline01'/'task22_microsteps.jsonl')
    normalizers={int(x['normalizer']) for x in trace}
    if len(trace)!=128 or len(normalizers)!=1:raise RuntimeError('baseline actual microstep trace is incomplete')
    # Resume from the fully validated A1/mapping artifact after a later-stage
    # failure.  The direct Dg vectors are persisted in the A4 map cache; this
    # avoids repeating their GPU construction.  AdamW maps are regenerated
    # from those frozen vectors and the original Step20 optimizer state.
    ready_path=resultdir/f'TASK26_{bid}_A1_MAPPING_READY.json'
    cache_dir=OUT/'a4'/'v2_step17_exposed_math'/'map_cache'/bid
    cache_meta_path=cache_dir/'TASK26_A4_MAP_CACHE.json'
    resume_mapping=ready_path.is_file() and cache_meta_path.is_file()
    if resume_mapping:
        prior=json.loads(ready_path.read_text(encoding='utf-8'))
        cache_meta=json.loads(cache_meta_path.read_text(encoding='utf-8'))
        if prior.get('status')!='A1_MAPPING_READY' or prior.get('batch_id')!=bid or cache_meta.get('status')!='COMPLETE' or cache_meta.get('batch_id')!=bid:
            raise RuntimeError(f'{bid}: existing A1/map-cache resume metadata is invalid')
        if int(cache_meta.get('n_parameters',-1))!=n_total or int(cache_meta.get('vector_bytes',-1))!=vector_bytes:
            raise RuntimeError(f'{bid}: existing A1/map-cache parameter layout mismatch')
        cached_names=set(cache_meta.get('vectors',[]))
        direction_rows=prior.get('direction_gradients',[])
        gradient_crosschecks=prior.get('gradient_crosschecks',[])
        if {x.get('direction') for x in direction_rows}!={'positive','negative'} or {x.get('direction') for x in gradient_crosschecks}!={'positive','negative'}:
            raise RuntimeError(f'{bid}: existing A1 direction records are incomplete')
        for dsum in direction_rows:
            dname=dsum['direction'];fname=f'{dname}_Dg.f32'
            p=cache_dir/fname
            if fname not in cached_names or not p.is_file() or p.stat().st_size!=vector_bytes:
                raise RuntimeError(f'{bid}: persisted direct-gradient vector is missing or invalid: {p}')
            dsum['vector']=str(p)
        fp64ref=prior.get('fp64_adamw_reference')
        if not fp64ref or float(fp64ref.get('analytic_vs_torch_fp64_relative_l2',float('inf')))>=1e-6:
            raise RuntimeError(f'{bid}: persisted FP64 AdamW reference did not pass the frozen tolerance')
        print(json.dumps({'event':'RESUME_FROM_VALIDATED_A1_MAPPING','batch_id':bid,'source_version':SOURCE_VERSION,
            'mapping_ready':str(ready_path),'map_cache':str(cache_dir),'direct_gradients_reused':True,
            'fp64_reference_reused':True,'optimizer_maps_regenerated':True},ensure_ascii=False),flush=True)
    else:
        # First real Step20 model load, then direct Dg construction in the frozen actual microbatch order.
        print(json.dumps({'event':'MODEL_LOAD_START','batch_id':bid,'checkpoint':str(STEP20),'scratch':str(scratch),'device':torch.cuda.get_device_name(0)}),flush=True)
        model=load_model(STEP20,torch,device);model.eval();ckpt_layers=enable_layer_checkpointing(model,torch)
        print(json.dumps({'event':'MODEL_LOADED','parameter_dtype':'FP32','activation_checkpoint_layers':ckpt_layers,'peak_allocated':int(torch.cuda.max_memory_allocated())}),flush=True)
        direction_rows=[];gradient_crosschecks=[]
        for direction in ['positive','negative']:
            dsum=make_direction_gradient(bid,direction,model,layout,torch,device,scratch);direction_rows.append(dsum)
            cross=compare_direct_to_branch_grads(bid,direction,dsum['vector'],layout);gradient_crosschecks.append({'batch_id':bid,'direction':direction,**cross})
        del model;torch.cuda.empty_cache();gc.collect()
    opt=torch.load(STEP20/'optimizer.bin',map_location='cpu',mmap=True,weights_only=False)
    optpath=STEP20/'optimizer.bin'
    # The analytic formula is compared to PyTorch's actual FP64 AdamW implementation before mapping files are staged.
    fp64ref=None
    if not args.skip_fp64_reference:
        print(json.dumps({'event':'FP64_ADAMW_REFERENCE_START','numel':n_total}),flush=True)
        fp64ref=fp64_torch_adamw_reference(g0path,layout,opt,u0path,n_total,torch)
        print(json.dumps({'event':'FP64_ADAMW_REFERENCE_DONE',**fp64ref}),flush=True)
        if fp64ref['analytic_vs_torch_fp64_relative_l2']>=1e-6:raise RuntimeError('AdamW analytic mapping failed frozen FP64 reference tolerance')
    mapping_rows=[];maps={};direction_metrics={}
    for dsum in direction_rows:
        name=dsum['direction'];meta=prepare_mapping(bid,name,dsum['vector'],layout,opt,g0path,u0path,scratch,torch)
        maps[name]={**meta['paths'],'Dg':dsum['vector'],'euc_raw_scale':meta['euc_raw_scale'],'euc_norm_scale':meta['euc_norm_scale']};direction_metrics[name]=meta
        direction_metrics[name].update({k:v for k,v in dsum.items() if k not in ['vector']})
        # Check direct Dg against post-update branch-gradient diagnostic and compare full-J score to frozen Task25 pairwise sensitivities.
        cross=next(x for x in gradient_crosschecks if x['direction']==name)
        # Branch filenames use direction suffixes; stored pair scores are the independent sensitivity projection.
        sensrows=readcsv(batchdir/'sensitivity'/f'TASK25_{bid}_SENSITIVITY.csv')
        fz=json.loads((batchdir/f'TASK25_{bid}_DIRECTION_FREEZE.json').read_text())
        cls=1 if name=='positive' else 0;cf=next(x for x in fz['constraint_checks'] if int(x['reward_class'])==cls);sg=float(dsum['frozen_sign'])
        if sg not in (-1.0,1.0):raise RuntimeError(f'{bid}/{name}: direct frozen-weight sign is invalid: {sg}')
        dmap={str(k):float(v) for k,v in cf['delta_by_pair'].items()}
        ps={str(x['pair_id']):x for x in readj(T25/'manifests'/f'TASK25_{bid}_CANDIDATE_PAIRS.jsonl')}
        sel=[x for x in sensrows if str(x['pair_id']) in dmap]
        linear={k:sum(2*sg*dmap[pid]*float(row[k]) for row in sel for pid in [str(row['pair_id'])]) for k in ['c_batch','c_focal']}
        qpaths={k:batchdir/'sensitivity'/f'q_{k}.f32' for k in ['batch','focal']}
        pred_dot={}
        dg=np.memmap(dsum['vector'],dtype=np.float32,mode='r',shape=(n_total,))
        for k,p in qpaths.items():
            q=np.memmap(p,dtype=np.float32,mode='r',shape=(n_total,));val=0.0
            for i in range(0,n_total,CHUNK):val+=float(np.dot(np.asarray(q[i:i+CHUNK],dtype=np.float64),np.asarray(dg[i:i+CHUNK],dtype=np.float64)))
            pred_dot['c_'+k]=val;del q
        del dg
        meta['task25_pairwise_linear_projection']={'direct_Dg_dot_h_batch':pred_dot['c_batch'],'pair_score_weighted_sum_h_batch':linear['c_batch'],
             'direct_Dg_dot_h_focal':pred_dot['c_focal'],'pair_score_weighted_sum_h_focal':linear['c_focal'],
             'batch_abs_error':abs(pred_dot['c_batch']-linear['c_batch']),'focal_abs_error':abs(pred_dot['c_focal']-linear['c_focal']),
             'note':'existing Task25 q vectors are post-update objective diagnostics, not deployed predictor inputs'}
        if fp64ref:meta['analytic_vs_torch_fp64_relative_l2']=fp64ref['analytic_vs_torch_fp64_relative_l2']
        mapping_rows.append({'batch_id':bid,'direction':name,**meta,'direct_gradient_vs_branch_gradient_rel_l2':cross['actual_branch_gradient_difference_relative_l2'],
                             'direct_gradient_vs_branch_gradient_cosine':cross['actual_branch_gradient_difference_cosine']})
    a4_map_cache=persist_a4_map_cache(bid,maps,direction_metrics,layout)
    print(json.dumps({'event':'A4_MAP_CACHE_READY','batch_id':bid,**a4_map_cache},ensure_ascii=False),flush=True)
    # Persist a minimal A1 mapping checkpoint before retention-gradient passes.
    # This is diagnostic/output only; it does not alter any scientific inputs.
    write_csv(resultdir/f'TASK26_{bid}_CANDIDATE_DIRECTION_SCORES_EARLY.csv',direction_rows)
    write_csv(resultdir/f'TASK26_{bid}_OPTIMIZER_MAPPING_CHECK_EARLY.csv',mapping_rows)
    write_json(resultdir/f'TASK26_{bid}_A1_MAPPING_READY.json',{'status':'A1_MAPPING_READY','batch_id':bid,'source_version':SOURCE_VERSION,'n_parameters':n_total,
        'optimizer_step20':True,'fp64_adamw_reference':fp64ref,'direction_gradients':direction_rows,
        'gradient_crosschecks':gradient_crosschecks,'mapping_rows':mapping_rows,'a4_crossdomain_map_cache':a4_map_cache,
        'note':'Dg, direct-gradient crosscheck, FP64 mapping check and M0-M4 mappings complete; theta0/1 retention matrices pending.'})
    # Copy common maps into node-local names consumed by the q-gradient pass.
    common_u0_pred=Path(maps['positive']['u0_pred'])
    # Direct mappings for both intervention directions are preserved only in node-local scratch.
    probes=sorted(frozen_probes(),key=lambda x:(x['cohort'],x['question_id']))
    if len(probes)!=38:raise RuntimeError(f'Expected38 frozen Retained probes, found{len(probes)}')
    baseline_delta={}
    retention_rows=readcsv(T25/'TASK25_RETENTION_PER_QUESTION.csv')
    rr={(x['batch_id'],x['state'],x['question_id']):x for x in retention_rows}
    branch_a={};branch_b={};actual_y={}
    for d in ['positive','negative']:
        aa=f'{bid}-{d}_A';bb=f'{bid}-{d}_B'
        # Actual directory IDs contain the same strings used by Task25.
        aa=f'{bid}-{d}_A';bb=f'{bid}-{d}_B'
        branch_a[d]=batchdir/'vectors'/f'{aa}.rank0.update.f32';branch_b[d]=batchdir/'vectors'/f'{bb}.rank0.update.f32'
        # Find exact path names and require one match.
        ca=list((batchdir/'vectors').glob(f'{bid}-{d}_A.rank0.update.f32'));cb=list((batchdir/'vectors').glob(f'{bid}-{d}_B.rank0.update.f32'))
        if len(ca)!=1 or len(cb)!=1:raise FileNotFoundError(f'actual A/B update vector missing for {d}')
        branch_a[d]=ca[0];branch_b[d]=cb[0]
        for p in probes:
            qid=p['question_id'];base=rr[(bid,f'{bid}-baseline01',qid)]['signed_collateral_nll_per_token']
            baseline_delta[qid]=float(base)
            a=float(rr[(bid,aa,qid)]['signed_collateral_nll_per_token']);b=float(rr[(bid,bb,qid)]['signed_collateral_nll_per_token'])
            oa=float(rr[(bid,aa,qid)]['one_sided_collateral_nll_per_token']);ob=float(rr[(bid,bb,qid)]['one_sided_collateral_nll_per_token'])
            actual_y[(qid,d)]={'signed':a-b,'one_sided':oa-ob,'delta_A':a,'delta_B':b}
    oracle_updates={d:(branch_a[d],branch_b[d]) for d in ['positive','negative']}
    # Theta0 fixed-response gradients and all predeclared prediction maps.
    from task19_fp32_eval import configure_fp32,load_model
    configure_fp32(torch);model=load_model(STEP20,torch,device);model.eval();ckpt0=enable_layer_checkpointing(model,torch)
    maps_for_q={d:{k:v for k,v in paths.items() if k!='u0_pred'} for d,paths in maps.items()}
    # expose u0_pred under common key and actual u0 separately
    for d in maps_for_q:maps_for_q[d]['u0_pred']=str(common_u0_pred)
    for source,target in [(u0path,scratch/'maps'/'_scratch_u0_actual.f32'),
                          (common_u0_pred,scratch/'maps'/'_scratch_u0_pred.f32')]:
        if target.exists() or target.is_symlink(): target.unlink()
        os.symlink(source,target)
    q0,summary0=save_metrics_for_questions(model,'theta0',probes,layout,maps_for_q,actual_y,baseline_delta,oracle_updates,scratch/'maps',torch,device)
    # Early P1/Pn matrix checkpoint: all 38 frozen question scores at theta0,
    # both directions, every predeclared map, plus the frozen post-update y.
    # This lets P2-P8 begin after the first valid matrix without waiting for
    # the separate theta1 diagnostic pass.
    early_rows=[{'batch_id':bid,'direction':d,**r} for r in q0 for d in ['positive','negative']]
    early_path=pred_dir/f'TASK26_{bid}_THETA0_EARLY_PER_QUESTION_SCORE_MATRIX.csv'
    write_csv(early_path,early_rows)
    sets_early={'Expanded34':{p['question_id'] for p in probes if p['cohort']=='Expanded'},
                'Core4':{p['question_id'] for p in probes if p['cohort']=='Core'},
                'All38':{p['question_id'] for p in probes}}
    early_fidelity=tier1_fidelity(early_rows,sets_early,state_prefix='',state_name='theta0')
    write_csv(resultdir/f'TASK26_{bid}_TIER1_THETA0_EARLY_FIDELITY.csv',early_fidelity)
    write_json(resultdir/f'TASK26_{bid}_THETA0_MATRIX_READY.json',{'status':'THETA0_MATRIX_READY','batch_id':bid,'source_version':SOURCE_VERSION,'questions':len(q0),
        'direction_rows':len(early_rows),'tier1_rows':len(early_fidelity),'fp64_adamw_reference':fp64ref,
        'gradient_crosschecks':gradient_crosschecks,'theta0':summary0,'early_matrix':str(early_path),
        'theta1_status':'PENDING','notes':['Frozen Step20 Dg and all M0-M4 mappings were completed first.','Actual y labels are preexisting Task25 branch outcomes on frozen Expanded/Core questions.','No new model update or rollout was run.']})
    print(json.dumps({'event':'TASK26_THETA0_MATRIX_READY','batch_id':bid,'questions':len(q0),'direction_rows':len(early_rows),
        'tier1_rows':len(early_fidelity),'path':str(early_path)},ensure_ascii=False),flush=True)
    del model;torch.cuda.empty_cache();gc.collect()
    # theta1 is P1 baseline01; its q-gradient is an explicit local diagnostic, not a predictor input.
    base_result=json.loads((batchdir/'branches'/f'{bid}-baseline01'/'branch_train_result.json').read_text())
    theta1=Path(base_result['branch_checkpoint'])
    model=load_model(theta1,torch,device);model.eval();ckpt1=enable_layer_checkpointing(model,torch)
    q1,summary1=save_metrics_for_questions(model,'theta1_baseline01',probes,layout,maps_for_q,actual_y,baseline_delta,oracle_updates,scratch/'maps',torch,device)
    del model;torch.cuda.empty_cache();gc.collect()
    # Merge theta0/theta1 q rows by question and direction into a compact long CSV.
    rows=merge_theta1_prediction_columns(q0,q1,bid)
    qcsv=pred_dir/f'TASK26_{bid}_PER_QUESTION_SCORE_MATRIX.csv';write_csv(qcsv,rows)
    # Tier1 predictor fidelity on fixed same-set anchors, raw scale only where mathematically meaningful.
    sets={'Expanded34':{p['question_id'] for p in probes if p['cohort']=='Expanded'},'Core4':{p['question_id'] for p in probes if p['cohort']=='Core'},'All38':{p['question_id'] for p in probes}}
    fidelity=tier1_fidelity(rows,sets,state_prefix='',state_name='theta0')
    fidelity+=tier1_fidelity(rows,sets,state_prefix='theta1_',state_name='theta1_baseline01')
    write_csv(resultdir/f'TASK26_OPTIMIZER_MAPPING_CHECK_{bid}.csv',mapping_rows)
    write_csv(resultdir/f'TASK26_CANDIDATE_DIRECTION_SCORES_{bid}.csv',direction_rows)
    write_csv(resultdir/f'TASK26_TIER1_FIDELITY_{bid}.csv',fidelity)
    aggregate_rows=[]
    for d in ['positive','negative']:
        for setname,ids in sets.items():
            sub=[x for x in rows if x['direction']==d and x['question_id'] in ids]
            if not sub: continue
            a=np.asarray([float(x['a_pred_Ug0']) for x in sub],dtype=np.float64)
            for mapname in ['du_euc_raw','du_euc_norm','du_precond_only','du_full_J','du_finite']:
                s=np.asarray([float(x[f's_{d}_{mapname}']) for x in sub],dtype=np.float64)
                hinge=np.mean(np.maximum(a+0.5*s,0)-np.maximum(a-0.5*s,0))
                aggregate_rows.append({'batch_id':bid,'direction':d,'set':setname,'map':mapname,'n':len(sub),
                    'signed_first_order_mean':float(np.mean(s)),
                    'active_set_mean_all_questions':float(np.mean((a>0)*s)),
                    'finite_hinge_mean':float(hinge),
                    'exact_map_hinge_mean':float(np.mean([max(float(x[f'finite_A_{d}']),0)-max(float(x[f'finite_B_{d}']),0) for x in sub])) if mapname=='du_finite' else None,
                    'diag_empirical_second_moment_mean':float(np.mean([float(x[f'd_diag_finite_{d}']) for x in sub])),
                    'projected_full_second_moment_mean':float(np.mean(a*s)),
                    'note':'question-mean anchor aggregate; empirical gradient moments are not Hessians/Fisher'})
    write_csv(resultdir/f'TASK26_ANCHOR_AGGREGATES_{bid}.csv',aggregate_rows)
    write_json(resultdir/f'TASK26_{bid}_A1_A2_SUMMARY.json',{'status':f'{bid}_A1_A2_COMPLETE','batch_id':bid,'source_version':SOURCE_VERSION,'n_parameters':n_total,'optimizer_step20':True,
        'fp64_adamw_reference':fp64ref,'direction_gradients':direction_rows,'gradient_crosschecks':gradient_crosschecks,
        'mapping_rows':mapping_rows,'a4_crossdomain_map_cache':a4_map_cache,'theta0':summary0,'theta1':summary1,'activation_checkpoint_layers_theta0':ckpt0,
        'activation_checkpoint_layers_theta1':ckpt1,'npz_source_csv':str(qcsv),'tier1_rows':len(fidelity),
        'local_scratch':str(scratch),'gpu_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),'gpu_peak_reserved_bytes':int(torch.cuda.max_memory_reserved()),
        'notes':['Task25 saved A/B gradient vectors are used only for post-update Dg diagnostics.','The prospective predictor matrix uses the direct frozen-weight Dg differentiation at Step20.','No model/optimizer update was performed.','theta1 gradient rows are local diagnostics; true y labels remain branch outcomes.']})
    # Build the compact NPZ (no full parameter vectors or token-level model tensors).
    npzpath=pred_dir/f'TASK26_PER_QUESTION_SCORE_MATRICES_{bid}.npz'
    metrics=[c for c in rows[0] if any(t in c for t in ['a_actual','a_pred','s_positive','s_negative','active_set','finite_A','finite_B','finite_hinge','d_diag','d_projected','actual_y','post_update_oracle','actual_update_oracle'])]
    np.savez_compressed(npzpath,question_ids=np.asarray([str(x['question_id']) for x in rows]),
        cohorts=np.asarray([str(x['cohort']) for x in rows]),directions=np.asarray([str(x['direction']) for x in rows]),
        metrics=np.asarray(metrics,dtype=str),values=np.asarray([[float(x[c]) for c in metrics] for x in rows],dtype=np.float64))
    print(json.dumps({'event':'TASK26_P1_MATRIX_COMPLETE','batch_id':bid,'question_rows':len(rows),'tier1_rows':len(fidelity),'npz':str(npzpath),'gpu_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),'gpu_peak_reserved_bytes':int(torch.cuda.max_memory_reserved())},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
