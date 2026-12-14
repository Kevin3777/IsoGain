#!/usr/bin/env python3
"""Frozen Task26 A3 held-out-question extrapolation, using only S predictors."""
from __future__ import annotations
import argparse, csv, json, math, random
from collections import defaultdict
from pathlib import Path
import numpy as np

BATCHES=[f'P{i}' for i in range(1,9)]
TARGETS=('signed','one_sided')
DIRECT_SIGNED=['s_{d}_du_euc_raw','s_{d}_du_euc_norm','s_{d}_du_precond_only','s_{d}_du_full_J','s_{d}_du_finite']
DIRECT_ONE=['active_set_{d}_du_euc_raw','active_set_{d}_du_euc_norm','active_set_{d}_du_precond_only','active_set_{d}_du_full_J','active_set_{d}_du_finite','finite_hinge_{d}','finite_hinge_m3_{d}','finite_hinge_m4_{d}']
CURVATURE=['d_diag_fullJ_actualU0_{d}','d_diag_fullJ_predU0_{d}','d_diag_finite_{d}','d_projected_full_predU0_{d}','d_projected_full_actualU0_{d}']

def read_csv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def read_jsonl(p):
    out=[]
    with Path(p).open(encoding='utf-8',newline='') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: out.append(json.loads(line))
                except Exception as e: raise RuntimeError(f'{p}:{n}: {e}')
    return out

def atomic_csv(path, rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text('status,NOT_MEASURED\n',encoding='utf-8');return
    keys=[]
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    tmp.replace(path)

def validate_splits(obj):
    qs=obj['question_sets']; exp=set(qs['Expanded']);core=set(qs['Core'])
    if len(exp)!=34 or len(core)!=4 or exp&core: raise RuntimeError('frozen QID sets fail 34/4 disjoint check')
    if len(obj['splits'])!=100: raise RuntimeError('expected exactly 100 frozen random splits')
    seeds=[int(x['seed']) for x in obj['splits']]
    if seeds!=list(range(2026122900,2026123000)): raise RuntimeError('unexpected split seed sequence')
    for s in obj['splits']:
        S=set(s['S']);T=set(s['T'])
        if len(S)!=19 or len(T)!=19 or S&T or S|T!=exp|core: raise RuntimeError(f"bad random split {s['seed']}")
        for k in ('4','8','16','19'):
            a=s['nested_anchor_sizes'][k]
            if len(a)!=int(k) or not set(a)<=S: raise RuntimeError(f"bad nested S size {s['seed']}:{k}")
    structural={str(s['name']):s for s in obj['structural']}
    expected={
        'Expanded34_to_Core4':(exp,core),
        'Core4_to_Expanded34':(core,exp),
    }
    if set(structural)!=set(expected): raise RuntimeError('structural splits must contain the two frozen Expanded/Core directions')
    for name,(expected_s,expected_t) in expected.items():
        s=structural[name];S=set(s['S']);T=set(s['T'])
        if S!=expected_s or T!=expected_t or S&T or S|T!=exp|core: raise RuntimeError(f'bad structural split: {name}')
    return {'random_splits':100,'structural_splits':2,'nested_sizes':[4,8,16,19],'expanded_qids':34,'core_qids':4,'labels_or_gradients_used_to_construct_splits':False}

def _mat_path(pred_dir,b):
    p=Path(pred_dir)
    cands=[p/f'TASK26_{b}_THETA0_EARLY_PER_QUESTION_SCORE_MATRIX.csv',p/f'TASK26_{b}_PER_QUESTION_SCORE_MATRIX.csv']
    return next((x for x in cands if x.is_file()),None)

def _dir_path(result_dir,b):
    p=Path(result_dir)
    cands=[p/f'TASK26_{b}_CANDIDATE_DIRECTION_SCORES_EARLY.csv',p/f'TASK26_CANDIDATE_DIRECTION_SCORES_{b}.csv']
    return next((x for x in cands if x.is_file()),None)

def _weighted_training_controls(task25,b,d):
    base=Path(task25)/'updates'/b
    freeze_p=base/f'TASK25_{b}_DIRECTION_FREEZE.json'
    sens_p=base/'sensitivity'/f'TASK25_{b}_SENSITIVITY.csv'
    out={}
    if not (freeze_p.is_file() and sens_p.is_file()): return out
    fr=json.loads(freeze_p.read_text(encoding='utf-8'))
    cls=1 if d=='positive' else 0
    con=next((x for x in fr.get('constraint_checks',[]) if int(x['reward_class'])==cls),None)
    if con is None:return out
    deltas={str(k):float(v) for k,v in con.get('delta_by_pair',{}).items()};sgn=float(con.get('sign',1.0))
    sens=read_csv(sens_p);by={str(x['pair_id']):x for x in sens}; den=0.0;length=trunc=grad=0.0
    for pid,delta in deltas.items():
        if pid not in by: continue
        r=by[pid];fac=2.0*sgn*delta;w=abs(fac);den+=w
        length+=fac*(float(r['length_a'])-float(r['length_b']))
        trunc+=fac*(float(bool(r['truncated_a']))-float(bool(r['truncated_b'])))
        grad+=w*float(r.get('candidate_pair_gradient_norm',0.0))
    if den:
        out['weighted_length_diff']=length/den
        out['weighted_truncation_diff']=trunc/den
        out['selected_pair_gradient_norm_mean']=grad/den
        out['selected_pair_abs_weight_sum']=den
    return out

def _row_feature_maps(d,target):
    if target=='signed':
        direct=[x.format(d=d) for x in DIRECT_SIGNED]
        anchor=f's_{d}_du_full_J'
    else:
        direct=[x.format(d=d) for x in DIRECT_ONE]
        anchor=f'active_set_{d}_du_full_J'
    curv=[x.format(d=d) for x in CURVATURE]
    singles=[]
    for col in direct:
        short=col.replace(f'{d}_','')
        singles.append((f'direct:{short}',col,'native'))
    for col in curv: singles.append((f'empirical_proxy:{col}',col,'rms'))
    return singles,anchor,f'd_diag_finite_{d}'

def _summary_rows(matrix,dir_summary,split_qids,d,target,batch,task25):
    # Only S-question prediction rows are read here. T prediction features are never accessed.
    byq={str(r['question_id']):r for r in matrix if str(r.get('direction'))==d}
    if not set(split_qids)<=set(byq): raise RuntimeError(f'{batch}/{d}: frozen S missing from matrix')
    singles,anchor,diag=_row_feature_maps(d,target)
    vals={}
    for name,col,mode in singles:
        if all(col in byq[q] for q in split_qids): vals[name]=float(np.mean([float(byq[q][col]) for q in split_qids]))
    if all('response_tokens' in byq[q] for q in split_qids): vals['nuisance:response_tokens']=float(np.mean([float(byq[q]['response_tokens']) for q in split_qids]))
    if anchor in byq[next(iter(split_qids))]: vals['anchor_first_order']=float(np.mean([float(byq[q][anchor]) for q in split_qids]))
    if diag in byq[next(iter(split_qids))]: vals['diag_finite']=float(np.mean([float(byq[q][diag]) for q in split_qids]))
    drow=next((x for x in dir_summary if str(x.get('direction'))==d),None)
    if drow:
        for key in ('v20_quadratic_raw','pred_norm_sq_finite','pred_norm_sq_linear_Ug0','pred_norm_sq_linear_actual_u0','Dg_norm','g0_norm','u0_pred_norm','u0_actual_norm','finite_Du_norm','gradient_norm_A_raw','gradient_norm_B_raw','update_norm_difference_A_minus_B','gradient_clip_scale_A','gradient_clip_scale_B'):
            if key in drow and drow[key] not in ('',None): vals[f'control:{key}']=float(drow[key])
    vals.update({f'control:{k}':float(v) for k,v in _weighted_training_controls(task25,batch,d).items()})
    # All features used for prediction are summarized from S only; no T gradient/activation enters.
    specs=[]
    for name,_,mode in singles:
        if name in vals: specs.append((name,[name],mode,'direct_nll' if mode=='native' else 'empirical_curvature_proxy'))
    if 'control:v20_quadratic_raw' in vals: specs.append(('v20',['control:v20_quadratic_raw'],'rms','optimizer_v20'))
    if 'control:v20_quadratic_raw' in vals and 'anchor_first_order' in vals:
        specs.append(('v20_plus_anchor_first_order',['control:v20_quadratic_raw','anchor_first_order'],'rms','combined'))
    if 'control:v20_quadratic_raw' in vals and 'diag_finite' in vals:
        specs.append(('v20_plus_diag',['control:v20_quadratic_raw','diag_finite'],'rms','combined'))
    nuisance=[f'control:{k}' for k in ('gradient_norm_A_raw','gradient_norm_B_raw','update_norm_difference_A_minus_B','weighted_length_diff','weighted_truncation_diff') if f'control:{k}' in vals]
    if 'nuisance:response_tokens' in vals:nuisance.append('nuisance:response_tokens')
    if nuisance: specs.append(('nuisance_only',nuisance,'rms','nuisance'))
    # Preserve all predeclared non-oracle map features; missing columns are recorded upstream.
    return vals,specs

def _fit_nonnegative(X,y,scale_mode):
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if X.ndim==1:X=X[:,None]
    scales=np.ones(X.shape[1],dtype=np.float64)
    if scale_mode=='rms':
        scales=np.sqrt(np.mean(X*X,axis=0));scales=np.where(scales>1e-30,scales,1.0)
    Z=X/scales
    # Deterministic NNLS for the fixed 1- or 2-feature models; nuisance is solved by cyclic coordinate descent.
    beta=np.zeros(Z.shape[1],dtype=np.float64);norm=np.sum(Z*Z,axis=0)
    for _ in range(2000):
        old=beta.copy()
        for j in range(len(beta)):
            if norm[j]<=1e-30: beta[j]=0.0;continue
            residual=y-Z@beta+Z[:,j]*beta[j]
            beta[j]=max(0.0,float(Z[:,j]@residual)/norm[j])
        if np.max(np.abs(beta-old))<1e-12:break
    # Unconstrained sensitivity, no intercept, same feature scaling.
    bu=np.linalg.lstsq(Z,y,rcond=None)[0] if np.linalg.matrix_rank(Z)>0 else np.zeros(Z.shape[1])
    return scales,beta,bu

def _rank_average(x):
    """Average ranks, including ties, without a SciPy dependency."""
    x=np.asarray(x,dtype=np.float64)
    order=np.argsort(x,kind='mergesort'); ranks=np.empty(len(x),dtype=np.float64)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and x[order[j]]==x[order[i]]: j+=1
        ranks[order[i:j]]=(i+1+j)/2.0
        i=j
    return ranks

def _corr(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if len(x)<2:return None
    xc=x-x.mean();yc=y-y.mean();den=float(np.linalg.norm(xc)*np.linalg.norm(yc))
    return float(xc@yc/den) if den>1e-300 else None

def _metrics(pred,actual,tol=1e-12):
    p=np.asarray(pred,dtype=np.float64);y=np.asarray(actual,dtype=np.float64)
    ties=(np.abs(p)<=tol)|(np.abs(y)<=tol)
    sign=np.where(ties,.5,(np.sign(p)==np.sign(y)).astype(float))
    den=float(np.linalg.norm(p)*np.linalg.norm(y));cos=float(p@y/den) if den>1e-300 else None
    return {'n_pair_directions':len(p),'mae':float(np.mean(np.abs(p-y))),'rmse':float(np.sqrt(np.mean((p-y)**2))),
            'direction_accuracy_ties_half':float(np.mean(sign)),'prediction_ties':int((np.abs(p)<=tol).sum()),'target_ties':int((np.abs(y)<=tol).sum()),
            'uncentered_cosine':cos,'pearson':_corr(p,y),'spearman':_corr(_rank_average(p),_rank_average(y)),'tie_tolerance_abs':tol}

def _boot_ci(values,seed,nboot=5000):
    v=list(map(float,values));n=len(v)
    if not n:return [None,None]
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,n,size=(nboot,n))
    z=np.mean(np.asarray(v,dtype=np.float64)[draws],axis=1)
    return [float(np.quantile(z,.025,method='nearest')),float(np.quantile(z,.975,method='nearest'))]

def run(task26_dir,task25_dir,outdir):
    out=Path(outdir);task26=Path(task26_dir);t25=Path(task25_dir)
    split_path=task26/'TASK26_TIER2_SPLITS.json';splits=json.loads(split_path.read_text(encoding='utf-8'));split_validation=validate_splits(splits)
    pred_dir=task26/'predictions';res_dir=task26/'results';label_path=res_dir/'TASK26_PILOT1_PER_QUESTION_LABELS.csv'
    matrices={};dir_summaries={};missing=[]
    for b in BATCHES:
        mp=_mat_path(pred_dir,b);dp=_dir_path(res_dir,b)
        if not mp or not dp:missing.append({'batch_id':b,'matrix':str(mp) if mp else 'NOT_AVAILABLE','direction_summary':str(dp) if dp else 'NOT_AVAILABLE'})
        else:
            matrices[b]=read_csv(mp);dir_summaries[b]=read_csv(dp)
            if len(matrices[b])!=76:raise RuntimeError(f'{b}: expected 76 direction-question rows, got {len(matrices[b])}')
            for d in ('positive','negative'):
                if sum(str(x.get('direction'))==d for x in matrices[b])!=38:raise RuntimeError(f'{b}/{d}: expected 38 rows')
    if missing:
        out.mkdir(parents=True,exist_ok=True)
        (out/'TASK26_A3_STATUS.json').write_text(json.dumps({'status':'WAITING_FOR_P1_P8_MATRICES','missing':missing,'split_validation':split_validation,'prediction_metrics':'NOT_MEASURED; all eight batches are required for frozen LOBO'},indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'status':'WAITING_FOR_P1_P8_MATRICES','missing':missing},indent=2));return 2
    labels=read_csv(label_path)
    labelmap={}
    for r in labels:
        b=str(r['batch_id']);d='positive' if str(r['pair_type'])=='positive' else 'negative';qid=str(r['question_id'])
        labelmap[(b,d,qid)]={'signed':float(r['signed_A_minus_B']),'one_sided':float(r['one_sided_A_minus_B'])}
    predictions=[];metrics=[];batchloss=[];fold_fits=[];split_map=[]
    split_list=[('structural',s['name'],s['S'],s['T'],{str(len(s['S'])):s['S']}) for s in splits['structural']]
    split_list += [('random',str(s['seed']),s['S'],s['T'],s['nested_anchor_sizes']) for s in splits['splits']]
    for split_type,sid,S0,T0,nested in split_list:
      for k,S in nested.items():
        S=list(S);T=list(T0); Sset=set(S);Tset=set(T)
        if Sset&Tset:raise RuntimeError(f'{sid}/{k}: S/T overlap')
        split_map.append({'split_type':split_type,'split_id':sid,'anchor_size':int(k),'S_qids':'|'.join(S),'T_qids':'|'.join(T),
                          'question_overlap':len(Sset&Tset),'T_fixed_across_anchor_sizes':True})
        for target in TARGETS:
          # One sample per Batch x intervention direction: training target is the mean on S,
          # predictor inputs are S-only aggregates; held-out target T is read only after prediction.
          rec=[]
          for b in BATCHES:
            for d in ('positive','negative'):
              vals,specs=_summary_rows(matrices[b],dir_summaries[b],S,d,target,b,t25)
              yS=[labelmap[(b,d,q)][target] for q in S]
              rec.append({'batch_id':b,'direction':d,'x':vals,'specs':specs,'yS':float(np.mean(yS)),'S_qids':S,'T_qids':T})
          folds=[]
          for held in BATCHES:
            train=[r for r in rec if r['batch_id']!=held];test=[r for r in rec if r['batch_id']==held]
            model_names=sorted(set(n for r in rec for n,_,_,_ in r['specs']))
            preds=[]
            for name in model_names:
              template=next((s for r in rec for s in r['specs'] if s[0]==name),None)
              if template is None:continue
              _,cols,scale_mode,klass=template
              if any(any(c not in r['x'] for c in cols) for r in train+test):continue
              X=np.asarray([[r['x'][c] for c in cols] for r in train],dtype=np.float64); y=np.asarray([r['yS'] for r in train],dtype=np.float64)
              scales,beta,bu=_fit_nonnegative(X,y,scale_mode)
              Xtest=np.asarray([[r['x'][c] for c in cols] for r in test],dtype=np.float64)/scales
              ph=Xtest@beta;pu=Xtest@bu
              fit_id=f'{split_type}:{sid}:{k}:{target}:{held}:{name}'
              fold_fits.append({'fit_id':fit_id,'split_type':split_type,'split_id':sid,'anchor_size':int(k),'target':target,'heldout_batch':held,
                'predictor':name,'predictor_class':template[3],'feature_columns':'|'.join(cols),'scale_mode':scale_mode,
                'training_fold_rms_scales':json.dumps(scales.tolist()),'nonnegative_scaled_coefficients':json.dumps(beta.tolist()),
                'unconstrained_scaled_coefficients':json.dumps(bu.tolist()),'fit_intercept':0.0,'feature_mean_subtracted':False,
                'train_fold_batches':'|'.join(x for x in BATCHES if x!=held),'train_targets':'S means only','T_target_used_for_fit':False})
              for j,r in enumerate(test):
                # Target T is accessed only after the S-only model and predictions are frozen.
                yT=float(np.mean([labelmap[(held,r['direction'],q)][target] for q in T]))
                preds.append({'split_type':split_type,'split_id':sid,'anchor_size':int(k),'target':target,'batch_id':held,'direction':r['direction'],
                  'predictor':name,'predictor_class':klass,'prediction_scope':'S-derived batch-direction mean forecast of heldout-T mean',
                  'fit_id':fit_id,'predicted_T_mean':float(ph[j]),'actual_T_mean':yT,'prediction_unconstrained_slope':float(pu[j]),
                  'target_labels_from_T_used_for_fit':False,'T_question_gradient_used':False,'T_baseline_activation_used':False})
            folds.extend(preds)
          predictions.extend(folds)
          grouped=defaultdict(list)
          for r in folds:grouped[r['predictor']].append(r)
          for pname,rows in grouped.items():
            rows=sorted(rows,key=lambda x:(x['batch_id'],x['direction']))
            pred=[r['predicted_T_mean'] for r in rows];actual=[r['actual_T_mean'] for r in rows]
            m=_metrics(pred,actual)
            byb=defaultdict(list)
            for r in rows:byb[r['batch_id']].append(abs(r['predicted_T_mean']-r['actual_T_mean']))
            bm={b:float(np.mean(v)) for b,v in byb.items()}
            baseline_name='direct:s_du_full_J' if target=='signed' else 'direct:active_set_du_full_J'
            base=grouped.get(baseline_name)
            delta=None;delta_ci=[None,None]
            if base:
              base_byb=defaultdict(list)
              for r in base:base_byb[r['batch_id']].append(abs(r['predicted_T_mean']-r['actual_T_mean']))
              diffs=[bm[b]-float(np.mean(base_byb[b])) for b in BATCHES]
              delta=float(np.mean(diffs));delta_ci=_boot_ci(diffs,2026120800+int(sid[-4:]) if sid[-4:].isdigit() else 2026120800)
            v20=grouped.get('v20')
            delta_v20=None;delta_v20_ci=[None,None]
            v20_byb={}
            if v20:
              tmp=defaultdict(list)
              for r in v20:tmp[r['batch_id']].append(abs(r['predicted_T_mean']-r['actual_T_mean']))
              v20_byb={b:float(np.mean(tmp[b])) for b in BATCHES}
              diffs_v20=[bm[b]-v20_byb[b] for b in BATCHES]
              delta_v20=float(np.mean(diffs_v20));delta_v20_ci=_boot_ci(diffs_v20,2026120900+int(sid[-4:]) if sid[-4:].isdigit() else 2026120900)
            unconstrained=_metrics([r['prediction_unconstrained_slope'] for r in rows],actual)
            metrics.append({'split_type':split_type,'split_id':sid,'anchor_size':int(k),'target':target,'predictor':pname,'predictor_class':rows[0]['predictor_class'],**m,
              'unconstrained_mae':unconstrained['mae'],'unconstrained_rmse':unconstrained['rmse'],'unconstrained_direction_accuracy_ties_half':unconstrained['direction_accuracy_ties_half'],'unconstrained_uncentered_cosine':unconstrained['uncentered_cosine'],'unconstrained_pearson':unconstrained['pearson'],'unconstrained_spearman':unconstrained['spearman'],
              'batch_mean_mae':float(np.mean(list(bm.values()))),'batch_macro_rmse':float(np.mean([math.sqrt(np.mean([ (r['predicted_T_mean']-r['actual_T_mean'])**2 for r in rows if r['batch_id']==b])) for b in BATCHES])),
              'delta_mae_vs_direct_fullJ':delta,'delta_mae_vs_direct_fullJ_batch_bootstrap_95ci':json.dumps(delta_ci),
              'delta_mae_vs_v20':delta_v20,'delta_mae_vs_v20_batch_bootstrap_95ci':json.dumps(delta_v20_ci),
              'n_independent_batches':len(bm),'random_split_is_inferential_n':False})
            for b in BATCHES:batchloss.append({'split_type':split_type,'split_id':sid,'anchor_size':int(k),'target':target,'predictor':pname,'batch_id':b,'batch_mae':bm[b],'v20_batch_mae':v20_byb.get(b),'delta_mae_vs_v20':(bm[b]-v20_byb[b]) if b in v20_byb else None})
    out.mkdir(parents=True,exist_ok=True)
    atomic_csv(out/'TASK26_TIER2_PREDICTIONS.csv',predictions)
    atomic_csv(out/'TASK26_A3_FOLD_FITS.csv',fold_fits)
    atomic_csv(out/'TASK26_A3_SPLIT_MAP.csv',split_map)
    atomic_csv(out/'TASK26_TIER2_METRICS.csv',metrics)
    atomic_csv(out/'TASK26_BATCH_PAIRED_LOSSES.csv',batchloss)
    # Split-sensitivity ranges are descriptive across 100 frozen seeds, not confidence intervals.
    ss=[]
    random_metrics=[r for r in metrics if r['split_type']=='random']
    key=defaultdict(list)
    for r in random_metrics:key[(r['anchor_size'],r['target'],r['predictor'])].append(r)
    for (k,t,p),rows in key.items():
        summary={'anchor_size':k,'target':t,'predictor':p,'n_splits':len(rows),
                 'interpretation':'split sensitivity only; not 100 independent samples or a CI'}
        for field in ('mae','rmse','direction_accuracy_ties_half','uncentered_cosine'):
            vv=sorted(float(r[field]) for r in rows if r[field] is not None)
            if vv:
                summary[f'{field}_mean']=float(np.mean(vv));summary[f'{field}_p10']=float(np.quantile(vv,.1))
                summary[f'{field}_median']=float(np.median(vv));summary[f'{field}_p90']=float(np.quantile(vv,.9))
        ss.append(summary)
    atomic_csv(out/'TASK26_A3_SPLIT_SENSITIVITY.csv',ss)
    (out/'TASK26_A3_STATUS.json').write_text(json.dumps({'status':'COMPLETE','split_validation':split_validation,'prediction_rows':len(predictions),'metric_rows':len(metrics),'random_split_summary':'descriptive sensitivity only','target_family':'signed_A_minus_B / one_sided_A_minus_B','S_only_inputs':True,'T_gradient_used':False,'independent_statistical_unit':'8 Task25 batches'},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'COMPLETE','predictions':len(predictions),'metrics':len(metrics),'batch_losses':len(batchloss)},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--task26-dir',required=True);p.add_argument('--task25-dir',required=True);p.add_argument('--outdir',required=True);p.add_argument('--validate-only',action='store_true');a=p.parse_args()
    if a.validate_only:
        obj=json.loads((Path(a.task26_dir)/'TASK26_TIER2_SPLITS.json').read_text(encoding='utf-8'))
        print(json.dumps(validate_splits(obj),indent=2));return
    rc=run(a.task26_dir,a.task25_dir,a.outdir)
    raise SystemExit(rc)
if __name__=='__main__':main()
