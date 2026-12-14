#!/usr/bin/env python3
"""Compute shared Step20 S-anchor gradients once and batch-specific predicted-active means.

Reads only the fixed S probe file and P2-P8 Task25 baseline01 update vectors.
Stores each full S gradient once on HPC so all seven batch projections share it.
No T/Evaluation input is opened.
"""
from __future__ import annotations
import argparse,csv,json,os,sys,time,shutil
from pathlib import Path
import numpy as np
ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'; TASK25=ART/'task25_pilot1_20261208'; TASK27=ART/'task27_active_control'
TASK19_SCRIPTS=ART/'task19/pilot1_p0_20261205/scripts'
TASK25_SCRIPTS=TASK25/'scripts'
STEP20=ART/'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
S_PROBES=TASK27/'phase0/P1/TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl'
SHARED=TASK27/'phase0/shared_S_anchor_gradients_step20_fp32'
GRAD_DIR=SHARED/'gradients'
LAYOUT_PATH=TASK25/'updates/P2/vectors/P2-baseline01.rank0.layout.json'
H_BAR_S=TASK27/'phase0/P1/anchor_gradients/merged_debug_r2/hbar_S.f32'
N_PARAM=4_022_468_096; EXPECTED_BYTES=N_PARAM*4; GLOBAL_S=19
SOURCE_VERSION='task27-r1.1-shared-s-gradient-seven-batch-projection-v2'

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def read_jsonl(p):
    with Path(p).open('r',encoding='utf-8',newline='') as f: return [json.loads(x) for x in f if x.strip()]
def atomic_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+f'.tmp-{os.getpid()}')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
def layout_rows(p):
    d=read_json(p); return d['parameters'] if isinstance(d,dict) else d
def canonical(x): return str(x).replace('_fsdp_wrapped_module.','')
def probe_path(qid): return GRAD_DIR/f'anchor_{qid}.grad.f32'
def scalar_path(qid): return SHARED/'scalar_rows'/f'anchor_{qid}.json'
def atomic_vec_from_memmap(src,dst,n,chunk=2_000_000):
    dst=Path(dst); dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_name(dst.name+f'.tmp-{os.getpid()}')
    x=np.memmap(src,dtype=np.float64,mode='r',shape=(n,))
    with tmp.open('wb') as f:
        for st in range(0,n,chunk): np.asarray(x[st:st+chunk],dtype=np.float32).tofile(f)
        f.flush(); os.fsync(f.fileno())
    del x; os.replace(tmp,dst)
    if dst.stat().st_size!=n*4: raise RuntimeError(f'bad output size {dst}')
def save_grad_file(params,layout,path,torch):
    path=Path(path); tmp=path.with_name(path.name+f'.tmp-{os.getpid()}')
    with tmp.open('wb') as f:
        for item in layout:
            key=canonical(item['name']); n=int(item['numel']); grad=params[key].grad
            if grad is None:
                zeros=np.zeros(min(n,2_000_000),dtype=np.float32)
                left=n
                while left:
                    take=min(left,zeros.size); zeros[:take].tofile(f); left-=take
                continue
            flat=grad.detach().reshape(-1)
            for st in range(0,n,2_000_000):
                z=flat[st:min(n,st+2_000_000)].to(device='cpu',dtype=torch.float32).numpy()
                z.tofile(f)
        f.flush(); os.fsync(f.fileno())
    if tmp.stat().st_size!=EXPECTED_BYTES: raise RuntimeError(f'gradient file byte mismatch: {tmp.stat().st_size}')
    os.replace(tmp,path)
def project_existing_gradient(path,updates,torch,chunk=2_000_000):
    g=np.memmap(path,dtype=np.float32,mode='r',shape=(N_PARAM,)); sums=np.zeros(7,dtype=np.float64)
    for st in range(0,N_PARAM,chunk):
        en=min(N_PARAM,st+chunk); gg=np.asarray(g[st:en],dtype=np.float32)
        stack=np.empty((7,en-st),dtype=np.float32)
        for j,u in enumerate(updates): stack[j]=u[st:en]
        gd=torch.from_numpy(gg).to('cuda:0',dtype=torch.float64)
        ud=torch.from_numpy(stack).to('cuda:0',dtype=torch.float64)
        sums += torch.sum(ud*gd.unsqueeze(0),dim=1,dtype=torch.float64).cpu().numpy()
    del g
    return sums

def merge_hbarplus(probes,scalars,layout,chunk=1_000_000):
    qids=[str(x['question_id']) for x in probes]
    grad_maps=[np.memmap(probe_path(qid),dtype=np.float32,mode='r',shape=(N_PARAM,)) for qid in qids]
    by_q={str(x['question_id']):x for x in scalars}
    if set(by_q)!=set(qids): raise RuntimeError('scalar question coverage does not match fixed S')
    batch_ids=[f'P{i}' for i in range(2,9)]
    active={b:[bool(by_q[q]['batch_predictions'][b]['predicted_active']) for q in qids] for b in batch_ids}
    for bi,b in enumerate(batch_ids):
        dst=TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32'
        if dst.exists():
            meta=read_json(dst.with_suffix('.f32.meta.json')) if dst.with_suffix('.f32.meta.json').exists() else None
            if meta and meta.get('source_version')==SOURCE_VERSION and meta.get('S_question_ids')==qids and meta.get('active_question_ids')==[q for q,a in zip(qids,active[b]) if a]:
                continue
        dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_name(dst.name+f'.tmp-{os.getpid()}')
        handles=tmp.open('wb')
        try:
            for st in range(0,N_PARAM,chunk):
                en=min(N_PARAM,st+chunk); acc=np.zeros(en-st,dtype=np.float64)
                for qi,q in enumerate(qids):
                    if active[b][qi]: acc += np.asarray(grad_maps[qi][st:en],dtype=np.float64)/float(GLOBAL_S)
                np.asarray(acc,dtype=np.float32).tofile(handles)
            handles.flush(); os.fsync(handles.fileno())
        finally: handles.close()
        if tmp.stat().st_size!=EXPECTED_BYTES: raise RuntimeError(f'{b}: hbarplus byte mismatch')
        os.replace(tmp,dst)
        meta={'status':'COMPLETE','source_version':SOURCE_VERSION,'batch_id':b,'mean_gradient_path':str(dst),
              'checkpoint':str(STEP20),'temperature':0.6,'loss':'Task26 FP32 fixed-response token-mean NLL with logits/0.6, FP64 reduction',
              'active_set_definition':'active_q_b = 1[h_q^T u0_b > 0], where u0_b is that batch Task25 baseline01 Step20->Step21 update vector',
              'denominator':19,'S_question_ids':qids,'active_question_ids':[q for q,a in zip(qids,active[b]) if a],
              'active_count':sum(active[b]),'gradient_aggregation':'sequential FP64 accumulation of grad_q/19 in frozen S question order; cast once to FP32',
              'target_rows_opened':0,'target_labels_read':False,'sealed_data_accessed':False}
        atomic_json(dst.with_suffix('.f32.meta.json'),meta)
    del grad_maps
    return batch_ids,active

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--static-preflight',action='store_true'); ap.add_argument('--chunk-elements',type=int,default=2_000_000); ap.add_argument('--threads',type=int,default=8); ap.add_argument('--skip-merge',action='store_true'); args=ap.parse_args()
    probes=read_jsonl(S_PROBES); qids=[str(x['question_id']) for x in probes]
    if len(probes)!=GLOBAL_S or len(set(qids))!=GLOBAL_S: raise RuntimeError('fixed S input must have 19 unique rows')
    if any(x.get('role','S')!='S' or x.get('source_checkpoint')!='base' or not x.get('semantic_correct_at_base') or int(x.get('reward_at_base',0))!=1 for x in probes): raise RuntimeError('S-only fixed probe conditions changed')
    if any(not x.get('prompt_token_ids') or not x.get('response_token_ids') for x in probes): raise RuntimeError('empty S token sequence')
    layout=layout_rows(LAYOUT_PATH)
    if sum(int(x['numel']) for x in layout)!=N_PARAM: raise RuntimeError('unexpected canonical parameter count')
    if not H_BAR_S.is_file() or H_BAR_S.stat().st_size!=EXPECTED_BYTES: raise RuntimeError('shared P1 hbar_S missing or wrong length')
    batches=[]; updates=[]
    for i in range(2,9):
        b=f'P{i}'; frozen=read_json(TASK27/'phase0'/b/'frozen_inputs'/f'TASK27_{b}_FROZEN_INPUTS.json')
        if frozen['batch_id']!=b or frozen['retention_results_used'] is not False: raise RuntimeError(f'{b}: batch inputs not frozen or contamination flag')
        p=Path(frozen['baseline_update_path'])
        if not p.is_file() or p.stat().st_size!=EXPECTED_BYTES: raise RuntimeError(f'{b}: actual baseline update missing/wrong length')
        lay=layout_rows(Path(frozen['parameter_layout_path']))
        if [(canonical(x['name']),int(x['numel']),tuple(x['shape'])) for x in lay] != [(canonical(x['name']),int(x['numel']),tuple(x['shape'])) for x in layout]: raise RuntimeError(f'{b}: canonical parameter layout differs')
        batches.append((b,frozen)); updates.append(np.memmap(p,dtype=np.float32,mode='r',shape=(N_PARAM,)))
    out=SHARED; grad_dir=GRAD_DIR
    if args.static_preflight:
        print(json.dumps({'status':'CPU_PREFLIGHT_PASS','source_version':SOURCE_VERSION,'S_count':len(probes),'batches':[x[0] for x in batches],
            'baseline_updates':{b:cfg['baseline_update_path'] for b,cfg in batches},'shared_hbar_S':str(H_BAR_S),'target_opened':False,
            'gradient_cache_dir':str(grad_dir),'required_gradient_cache_bytes':len(probes)*EXPECTED_BYTES},ensure_ascii=False,indent=2)); return
    sys.path.insert(0,str(TASK19_SCRIPTS))
    sys.path.insert(0,str(TASK25_SCRIPTS))
    import torch
    from task19_fp32_eval import configure_fp32,load_model
    from task25_batch_sensitivity_v1 import canonical_name,enable_layer_checkpointing
    from task25_p1_sensitivity_v3 import logprobs,TEMP
    configure_fp32(torch); torch.set_num_threads(args.threads); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('requires exactly one visible GPU')
    device=torch.device('cuda:0'); out.mkdir(parents=True,exist_ok=True); grad_dir.mkdir(parents=True,exist_ok=True); (out/'scalar_rows').mkdir(parents=True,exist_ok=True)
    cache_required=len(probes)*EXPECTED_BYTES+120_000_000_000
    usage=shutil.disk_usage(out)
    if usage.free<cache_required: raise RuntimeError(f'insufficient persistent free space for shared gradient cache and outputs: {usage.free} < {cache_required}')
    print(json.dumps({'event':'TASK27_SHARED_S_GRADIENT_START','source_version':SOURCE_VERSION,'python':sys.executable,'job_id':os.getenv('SLURM_JOB_ID','manual'),
        'source_path':str(Path(__file__).resolve()),'checkpoint':str(STEP20),'S_count':19,'batch_ids':[b for b,_ in batches],
        'persistent_gradient_cache':str(grad_dir),'required_cache_bytes':len(probes)*EXPECTED_BYTES,'torch_cuda_devices':torch.cuda.device_count(),
        'target_rows_opened':0,'target_labels_read':False},ensure_ascii=False),flush=True)
    model=load_model(STEP20,torch,device); model.eval(); ck_layers=enable_layer_checkpointing(model,torch)
    params={}
    for name,p in model.named_parameters():
        if p.requires_grad:
            key=canonical_name(name)
            if key in params: raise RuntimeError(f'duplicate canonical parameter {key}')
            params[key]=p
    expected={canonical(x['name']):x for x in layout}
    if params.keys()!=expected.keys(): raise RuntimeError('Step20 model parameter names differ from frozen layout')
    for key,item in expected.items():
        if tuple(params[key].shape)!=tuple(item['shape']) or params[key].numel()!=int(item['numel']): raise RuntimeError(f'{key}: shape/layout mismatch')
    print(json.dumps({'event':'MODEL_LOADED','parameter_count':len(params),'activation_checkpoint_layers':ck_layers,
        'parameter_dtypes':sorted({str(p.dtype) for p in params.values()}),'peak_allocated_bytes':torch.cuda.max_memory_allocated()},ensure_ascii=False),flush=True)
    completed=[]; t0=time.perf_counter(); update_mmaps=updates
    for qi,probe in enumerate(probes,1):
        qid=str(probe['question_id']); grad_path=probe_path(qid); scalar=scalar_path(qid)
        if grad_path.is_file() and grad_path.stat().st_size==EXPECTED_BYTES and scalar.is_file():
            obj=read_json(scalar)
            if obj.get('question_id')==qid and obj.get('source_version')==SOURCE_VERSION and set(obj.get('batch_predictions',{}))=={b for b,_ in batches}:
                completed.append(qid); print(json.dumps({'event':'S_ANCHOR_REUSED','question_id':qid,'completed':len(completed),'total':19}),flush=True); continue
        if grad_path.exists() and not scalar.exists() and grad_path.stat().st_size==EXPECTED_BYTES:
            dots=project_existing_gradient(grad_path,update_mmaps,torch,args.chunk_elements)
            preds={b:{'dot_h_u0':float(dots[j]),'predicted_signed_change':float(dots[j]),'predicted_active':bool(dots[j]>0.0)} for j,(b,_) in enumerate(batches)}
            atomic_json(scalar,{'source_version':SOURCE_VERSION,'question_id':qid,'question_role':'S','batch_predictions':preds,'gradient_file':str(grad_path),'recovered_projection_from_saved_gradient':True})
            completed.append(qid); print(json.dumps({'event':'S_ANCHOR_PROJECTION_RECOVERED','question_id':qid,'completed':len(completed),'total':19}),flush=True); continue
        if grad_path.exists(): grad_path.unlink()
        if scalar.exists(): scalar.unlink()
        model.zero_grad(set_to_none=True)
        lp=logprobs(model,probe['prompt_token_ids'],probe['response_token_ids'],torch,bf16=False)
        loss=-lp.double().mean()
        if not torch.isfinite(loss): raise RuntimeError(f'{qid}: nonfinite S fixed-response NLL')
        loss.backward()
        dots=np.zeros(len(batches),dtype=np.float64); grad_norm2=0.0; offset=0
        tmp=grad_path.with_name(grad_path.name+f'.tmp-{os.getenv("SLURM_JOB_ID",os.getpid())}')
        with tmp.open('wb') as f:
            for item in layout:
                key=canonical(item['name']); n=int(item['numel']); grad=params[key].grad
                if grad is None:
                    z=np.zeros(min(args.chunk_elements,n),dtype=np.float32); left=n
                    while left:
                        take=min(left,z.size); z[:take].tofile(f); left-=take
                    offset+=n; continue
                flat=grad.detach().reshape(-1)
                for st in range(0,n,args.chunk_elements):
                    en=min(n,st+args.chunk_elements); g=flat[st:en]
                    gcpu=g.to(device='cpu',dtype=torch.float32).numpy(); gcpu.tofile(f)
                    grad_norm2+=float(torch.sum(g.double()*g.double(),dtype=torch.float64).item())
                    u_np=np.empty((len(batches),en-st),dtype=np.float32)
                    sl=slice(offset+st,offset+en)
                    for j,u in enumerate(update_mmaps): u_np[j]=u[sl]
                    ugpu=torch.from_numpy(u_np).to(device=device,dtype=torch.float64,non_blocking=False)
                    gd=g.double()
                    dots += torch.sum(ugpu*gd.unsqueeze(0),dim=1,dtype=torch.float64).detach().cpu().numpy()
                    del ugpu,gd,u_np,gcpu
                offset+=n
            f.flush(); os.fsync(f.fileno())
        if offset!=N_PARAM or tmp.stat().st_size!=EXPECTED_BYTES: raise RuntimeError(f'{qid}: gradient layout/byte mismatch')
        os.replace(tmp,grad_path)
        preds={b:{'dot_h_u0':float(dots[j]),'predicted_signed_change':float(dots[j]),'predicted_active':bool(dots[j]>0.0)} for j,(b,_) in enumerate(batches)}
        atomic_json(scalar,{'source_version':SOURCE_VERSION,'question_id':qid,'question_role':'S','source_checkpoint':'Step20 fixed S correct response',
            'valid_tokens':len(probe['response_token_ids']),'temperature':float(TEMP),'autocast':False,'gradient_norm':float(np.sqrt(grad_norm2)),
            'batch_predictions':preds,'gradient_file':str(grad_path),'target_rows_opened':0,'target_labels_read':False})
        completed.append(qid)
        model.zero_grad(set_to_none=True)
        print(json.dumps({'event':'S_ANCHOR_GRADIENT_COMPLETE','question_id':qid,'completed':len(completed),'total':19,
            'active_counts_so_far':{b:sum(bool(read_json(scalar_path(x))['batch_predictions'][b]['predicted_active']) for x in completed) for b,_ in batches},
            'elapsed_seconds':time.perf_counter()-t0,'gradient_norm':float(np.sqrt(grad_norm2)),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()},ensure_ascii=False),flush=True)
    scalar_rows=[read_json(scalar_path(q)) for q in qids]
    if len(scalar_rows)!=19 or any(not probe_path(q).is_file() or probe_path(q).stat().st_size!=EXPECTED_BYTES for q in qids):
        print(json.dumps({'status':'PARTIAL','completed':len(scalar_rows),'required':19,'gradient_cache':str(grad_dir),'target_opened':False}),flush=True); return
    if not args.skip_merge:
        merge_start=time.perf_counter(); batch_ids,active=merge_hbarplus(probes,scalar_rows,layout,args.chunk_elements)
        for b,_ in batches:
            active_q=[q for q,a in zip(qids,active[b]) if a]
            summary={'status':'COMPLETE','source_version':SOURCE_VERSION,'batch_id':b,'checkpoint':str(STEP20),'global_anchor_count':19,
                'question_ids':qids,'active_question_ids':active_q,'active_count':len(active_q),'active_set_definition':'active_q_b = 1[h_q^T u0_b > 0], u0_b is that batch actual Task25 baseline01 Step20->Step21 update',
                'mean_gradient_path':str(TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32'),'mean_gradient_denominator':19,
                'gradient_source_dir':str(grad_dir),'gradient_parameters_fp32':True,'nll_gradient_precision':'FP32 weights/logits, logits divided by 0.6, FP64 token-mean loss reduction; gradient persisted FP32',
                'aggregation_precision':'per-anchor contributions accumulated sequentially in FP64 as grad_q/19 in frozen S order, cast once to FP32',
                'target_rows_opened':0,'target_labels_read':False,'sealed_data_accessed':False,'merge_elapsed_seconds':time.perf_counter()-merge_start}
            atomic_json(TASK27/'phase0'/b/'frozen_inputs'/f'TASK27_{b}_S_ACTIVE_SET.json',summary)
    print(json.dumps({'status':'COMPLETE','source_version':SOURCE_VERSION,'S_anchors':19,'batch_ids':[b for b,_ in batches],
        'active_counts':{b:sum(bool(read_json(scalar_path(q))['batch_predictions'][b]['predicted_active']) for q in qids) for b,_ in batches},
        'gradient_cache':str(grad_dir),'hbar_Splus_outputs':{b:str(TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32') for b,_ in batches},
        'elapsed_seconds':time.perf_counter()-t0,'target_rows_opened':0,'target_labels_read':False},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
