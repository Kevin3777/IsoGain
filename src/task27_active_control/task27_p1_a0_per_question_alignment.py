#!/usr/bin/env python3
"""CPU-only standard-library comparison of frozen P1 per-question exact gains."""
import csv, json, math
from pathlib import Path

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2')
T25=ROOT/'task25_pilot1_20261208/updates/P1'
T27=ROOT/'task27_active_control/updates/P1_debug_a0'

def rows(path):
    with path.open('r',encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def metrics(x,y):
    d=[a-b for a,b in zip(x,y)]
    mae=sum(abs(v) for v in d)/len(d)
    rmse=math.sqrt(sum(v*v for v in d)/len(d))
    mx=max(abs(v) for v in d)
    mx0=sum(x)/len(x); my0=sum(y)/len(y)
    cov=sum((a-mx0)*(b-my0) for a,b in zip(x,y))
    vx=sum((a-mx0)**2 for a in x); vy=sum((b-my0)**2 for b in y)
    corr=cov/math.sqrt(vx*vy) if vx>0 and vy>0 else None
    sx=[1 if a>0 else (-1 if a<0 else 0) for a in x]
    sy=[1 if b>0 else (-1 if b<0 else 0) for b in y]
    non_tie=[i for i in range(len(x)) if sx[i] and sy[i]]
    return {'mean_abs_difference':mae,'rmse':rmse,'max_abs_difference':mx,
            'pearson_r':corr,'same_sign_non_ties':sum(sx[i]==sy[i] for i in non_tie),
            'non_tie_n':len(non_tie),'tie_in_either':len(x)-len(non_tie),'n':len(x)}

def main():
    base=[r for r in rows(T25/'TASK25_P1_PER_QUESTION_EXACT_GAIN.csv') if r['state']=='P1-baseline01']
    cand=[r for r in rows(T27/'TASK27_P1_A0_PER_QUESTION_EXACT_GAIN.csv') if r['state']=='P1-A0']
    bm={r['question_id']:r for r in base}; cm={r['question_id']:r for r in cand}
    if len(bm)!=32 or len(cm)!=32 or set(bm)!=set(cm):
        raise RuntimeError(f'coverage mismatch Task25={len(bm)} Task27={len(cm)}')
    qids=sorted(bm)
    out={}
    for field in ('exact_dapo_gain_global_normalizer','exact_dapo_gain_question_token_mean'):
        x=[float(cm[q][field]) for q in qids]
        y=[float(bm[q][field]) for q in qids]
        out[field]=metrics(x,y)
    a=rows(T25/'TASK25_P1_EXACT_GAIN.csv')
    b=rows(T27/'TASK27_P1_A0_EXACT_GAIN.csv')
    baseagg=next(r for r in a if r['state']=='P1-baseline01')
    candagg=b[0]
    out['aggregate']={}
    for field in ('batch_gain','focal_gain_global_normalizer'):
        va=float(candagg[field]); vb=float(baseagg[field])
        out['aggregate'][field]={'task25':vb,'task27_a0':va,'difference':va-vb,
            'relative_difference':(va-vb)/vb if vb else None}
    out['status']='COMPLETE'
    out['question_ids']=qids
    path=T27/'TASK27_P1_A0_PER_QUESTION_ALIGNMENT.json'
    path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
