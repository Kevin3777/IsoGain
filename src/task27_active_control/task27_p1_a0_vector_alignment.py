#!/usr/bin/env python3
"""Streamed FP64 vector alignment of Task27 P1-A0 vs Task25 P1-baseline01."""
import json
import time
import csv
from pathlib import Path

import numpy as np

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T25=ROOT/'artifacts/p1b1_v2/task25_pilot1_20261208/updates/P1/vectors'
T27=ROOT/'artifacts/p1b1_v2/task27_active_control/updates/P1_debug_a0/vectors'
OUT=ROOT/'artifacts/p1b1_v2/task27_active_control/updates/P1_debug_a0/TASK27_P1_A0_VECTOR_ALIGNMENT.json'
T27_Q=ROOT/'artifacts/p1b1_v2/task27_active_control/updates/P1_debug_a0/TASK27_P1_A0_PER_QUESTION_EXACT_GAIN.csv'
T25_Q=ROOT/'artifacts/p1b1_v2/task25_pilot1_20261208/updates/P1/TASK25_P1_PER_QUESTION_EXACT_GAIN.csv'
N=4_022_468_096
CHUNK=4_194_304

def load_layout(path):
    return json.loads(path.read_text(encoding='utf-8'))

def compare(name, a_path, b_path):
    a=np.memmap(a_path,dtype=np.float32,mode='r',shape=(N,))
    b=np.memmap(b_path,dtype=np.float32,mode='r',shape=(N,))
    ss_d=ss_a=ss_b=dot=0.0
    max_abs=0.0
    t0=time.perf_counter()
    for lo in range(0,N,CHUNK):
        hi=min(N,lo+CHUNK)
        x=np.asarray(a[lo:hi],dtype=np.float64)
        y=np.asarray(b[lo:hi],dtype=np.float64)
        d=x-y
        ss_d+=float(np.dot(d,d))
        ss_a+=float(np.dot(x,x))
        ss_b+=float(np.dot(y,y))
        dot+=float(np.dot(x,y))
        max_abs=max(max_abs,float(np.max(np.abs(d))))
        if (lo//CHUNK+1)%16==0:
            print(json.dumps({'event':'VECTOR_ALIGN_PROGRESS','vector':name,'elements_done':hi,
                'total':N,'elapsed_seconds':time.perf_counter()-t0}),flush=True)
    na=float(np.sqrt(ss_a)); nb=float(np.sqrt(ss_b))
    result={'vector':name,'elements':N,'relative_l2_to_task25':float(np.sqrt(ss_d)/nb),
        'cosine':float(dot/(na*nb)),'norm_task27':na,'norm_task25':nb,
        'norm_ratio_task27_over_task25':float(na/nb),'max_abs_delta':max_abs,
        'elapsed_seconds':time.perf_counter()-t0}
    del a,b
    return result

def read_csv(path):
    with path.open('r',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def compare_question_gains():
    a=[r for r in read_csv(T27_Q) if r.get('state')=='P1-A0']
    b=[r for r in read_csv(T25_Q) if r.get('state')=='P1-baseline01']
    amap={str(r['question_id']):r for r in a}
    bmap={str(r['question_id']):r for r in b}
    if len(amap)!=32 or len(bmap)!=32 or set(amap)!=set(bmap):
        raise RuntimeError(f'per-question Task25/Task27 comparison mismatch: {len(amap)} vs {len(bmap)}')
    metrics={}
    for field in ('exact_dapo_gain_global_normalizer','exact_dapo_gain_question_token_mean'):
        x=np.asarray([float(amap[q][field]) for q in sorted(amap)],dtype=np.float64)
        y=np.asarray([float(bmap[q][field]) for q in sorted(bmap)],dtype=np.float64)
        d=x-y
        corr=float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else None
        metrics[field]={'mean_abs_difference':float(np.mean(np.abs(d))),
            'rmse':float(np.sqrt(np.mean(d*d))),'max_abs_difference':float(np.max(np.abs(d))),
            'pearson_r':corr,'same_sign_count':int(np.count_nonzero(np.sign(x)==np.sign(y))),
            'n':len(x)}
    return metrics

def main():
    a_layout=load_layout(T27/'P1-A0.rank0.layout.json')
    b_layout=load_layout(T25/'P1-baseline01.rank0.layout.json')
    def entries(x):
        return x.get('parameters',x.get('layout',x))
    ae,be=entries(a_layout),entries(b_layout)
    if isinstance(ae,list) and isinstance(be,list):
        def compact(rows):
            return [(r.get('name'),tuple(r.get('shape',[])),r.get('numel')) for r in rows]
        layout_match=compact(ae)==compact(be)
    else:
        layout_match=a_layout.get('numel')==b_layout.get('numel')==N
    if not layout_match:
        raise RuntimeError('canonical parameter layout differs; refusing vector comparison')
    results=[]
    results.append(compare('gradient',T27/'P1-A0.rank0.grad.f32',T25/'P1-baseline01.rank0.grad.f32'))
    results.append(compare('update',T27/'P1-A0.rank0.update.f32',T25/'P1-baseline01.rank0.update.f32'))
    q_alignment=compare_question_gains()
    payload={'status':'COMPLETE','baseline':'Task25 P1-baseline01','candidate':'Task27 P1-A0',
        'dtype':'float32 stored; FP64 chunk reductions','parameter_elements':N,
        'canonical_layout_match':layout_match,'chunk_elements':CHUNK,'comparisons':results,
        'per_question_exact_dapo_alignment':q_alignment}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    tmp=OUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    tmp.replace(OUT)
    print(json.dumps(payload,indent=2),flush=True)

if __name__=='__main__':
    main()
