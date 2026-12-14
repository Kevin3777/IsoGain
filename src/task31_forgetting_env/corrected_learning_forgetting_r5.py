from __future__ import annotations
import csv, json, math
from pathlib import Path

TASK=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment')
OLD=TASK/'evaluations/predictions'
ALIGNED=TASK/'aligned_r1/evaluations/predictions'
OUT=TASK/'aligned_fresh_v1/reports'
OUT.mkdir(parents=True,exist_ok=True)

def path_for(arm):
    a=OLD/arm/'per_question_metrics.csv'
    b=ALIGNED/arm/'per_question_metrics.csv'
    return a if a.is_file() else (b if b.is_file() else None)

def load(arm):
    p=path_for(arm)
    if p is None: return None
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows={r['question_id']:{**r,'n':int(r['n']),'correct_count':int(r['correct_count']),
          'truncated_count':int(r['truncated_count']),'mean_response_tokens':float(r['mean_response_tokens'])}
          for r in csv.DictReader(f)}
    if len(rows)!=500 or any(r['n']!=32 for r in rows.values()):
        raise RuntimeError(f'{arm}: expected 500 questions x 32 requests, found {len(rows)}')
    return rows

def hyp_probs(cs,ct):
    k=cs+ct; den=math.comb(64,32); lo=max(0,k-32); hi=min(32,k)
    p_event=p_master=0.0
    for x in range(lo,hi+1):
        p=math.comb(k,x)*math.comb(64-k,32-x)/den
        if x>=24: p_master+=p
        if x>=24 and 2*x-k>=9: p_event+=p
    return p_event, p_master, p_event/p_master if p_master else 0.0

def summarize(cid,src_id,tgt_id,src,tgt,kind,seed=''):
    base={'comparison_id':cid,'source_arm':src_id,'target_arm':tgt_id,'interpretation_class':kind,'training_seed':seed}
    if src is None or tgt is None:
        return {**base,'status':'NOT_MEASURED','questions':500,'samples_per_question':32}
    if set(src)!=set(tgt): raise RuntimeError(f'question mismatch: {cid}')
    fids=[]; newly=[]; symmetric=[]; e=ec=0.; source_mastered=0; det=[]
    for q in sorted(src):
        s,t=src[q],tgt[q]; cs,ct=s['correct_count'],t['correct_count']; pe,pm,pc=hyp_probs(cs,ct)
        e+=pe
        if cs>=24: source_mastered+=1; ec+=pc
        is_f=(cs>=24 and cs-ct>=9)
        is_new=(cs<24 and ct>=24)
        is_sym=(ct>=24 and ct-cs>=9)
        if is_f:fids.append(q)
        if is_new:newly.append(q)
        if is_sym:symmetric.append(q)
        det.append({'comparison_id':cid,'source_arm':src_id,'target_arm':tgt_id,'training_seed':seed,
          'question_id':q,'source_correct':cs,'target_correct':ct,'correct_delta':ct-cs,
          'source_accuracy':cs/32,'target_accuracy':ct/32,'source_mastered_cge24':cs>=24,'target_mastered_cge24':ct>=24,
          'forgetting_event_csource_ge24_drop_ge9':is_f,'newly_mastered_csource_lt24_ct_ge24':is_new,
          'L_observed_symmetric_ct_ge24_gain_ge9':is_sym,'source_truncated_count':s['truncated_count'],
          'target_truncated_count':t['truncated_count'],'source_mean_response_tokens':s['mean_response_tokens'],
          'target_mean_response_tokens':t['mean_response_tokens'],'conditional_hypergeom_p_forget':pe,
          'conditional_hypergeom_p_forget_given_source_mastered':pc})
    s_total=sum(x['correct_count'] for x in src.values()); t_total=sum(x['correct_count'] for x in tgt.values())
    return ({**base,'status':'COMPLETE','questions':500,'samples_per_question':32,'source_correct_total':s_total,'target_correct_total':t_total,
      'source_accuracy':s_total/16000,'target_accuracy':t_total/16000,'accuracy_delta_pp':100*(t_total-s_total)/16000,
      'source_mastered_count_c_ge24':source_mastered,'F_observed':len(fids),'E_chance':e,'F_excess':len(fids)-e,
      'E_chance_given_source_mastered_sensitivity':ec,'newly_mastered_count_c_s_lt24_c_t_ge24':len(newly),
      'L_observed_symmetric_c_t_ge24_gain_ge9':len(symmetric),'forgetting_question_ids':'|'.join(fids),
      'newly_mastered_question_ids':'|'.join(newly),'symmetric_learning_question_ids':'|'.join(symmetric),
      'source_truncated_count':sum(x['truncated_count'] for x in src.values()),'target_truncated_count':sum(x['truncated_count'] for x in tgt.values()),
      'source_macro_mean_response_tokens':sum(x['mean_response_tokens'] for x in src.values())/500,
      'target_macro_mean_response_tokens':sum(x['mean_response_tokens'] for x in tgt.values())/500},det)

summary=[]; detail=[]
base_id='BASE_step000'; base=load(base_id)
if base is None: raise RuntimeError('scored BASE_step000 per-question metrics are missing')
pairs=[
 ('N100_to_N200','T31-N_step100','T31-N_step200','stable_training'),
 ('N200_to_N300','T31-N_step200','T31-N_step300','stable_training'),
 ('N100_to_N300','T31-N_step100','T31-N_step300','stable_training'),
 ('N300_to_N340','T31-N_step300','T31-N_step340_terminal_instability_diagnostic','instability_diagnostic'),
 ('N340_to_N350','T31-N_step340_terminal_instability_diagnostic','T31-N_step350_terminal_instability_diagnostic','instability_diagnostic'),
 ('H100_to_H100_noop','T31-H_step100','T31-H_step100_noop','same_checkpoint_noop'),
 ('H100_to_H135','T31-H_step100','T31-H_step135_terminal_instability_diagnostic','instability_diagnostic'),
 ('BASE_to_H100','BASE_step000','T31-H_step100','stable_training'),
 ('BASE_to_N100','BASE_step000','T31-N_step100','stable_training'),
 ('BASE_to_N200','BASE_step000','T31-N_step200','stable_training'),
 ('BASE_to_N300','BASE_step000','T31-N_step300','stable_training')]
for cid,sid,tid,kind in pairs:
    result=summarize(cid,sid,tid,load(sid),load(tid),kind)
    if isinstance(result,tuple): row,det=result; detail.extend(det)
    else: row=result
    summary.append(row)
for step in [320,340,350,360,380]:
    arm=f'T31-N-ALIGNED_step{step}'
    result=summarize(f'BASE_to_{arm}',base_id,arm,base,load(arm),'aligned_continuation')
    if isinstance(result,tuple): row,det=result; detail.extend(det)
    else: row=result
    summary.append(row)
steps=[0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,340,360,380,400,500,600,700,800,900]
for seed in [0,1,2]:
    for idx,step in enumerate(steps[1:], start=1):
        arm=f'T31-N-ALIGNED-FRESH-S{seed}_step{step:03d}'; current=load(arm)
        result=summarize(f'FRESH_S{seed}_BASE_to_{step}',base_id,arm,base,current,'fresh_baseline_relative',seed)
        if isinstance(result,tuple): row,det=result; detail.extend(det)
        else: row=result
        summary.append(row)
        prev_step=steps[idx-1]
        prev_id=base_id if prev_step==0 else f'T31-N-ALIGNED-FRESH-S{seed}_step{prev_step:03d}'
        prev=base if prev_step==0 else load(prev_id)
        result=summarize(f'FRESH_S{seed}_{prev_step}_to_{step}',prev_id,arm,prev,current,'fresh_adjacent_checkpoint',seed)
        if isinstance(result,tuple): row,det=result; detail.extend(det)
        else: row=result
        summary.append(row)
fields=[]
for row in summary:
    for k in row:
        if k not in fields: fields.append(k)
with (OUT/'TASK31_R5_LEARNING_FORGETTING_CORRECTED.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summary)
if detail:
    fields=[]
    for row in detail:
        for k in row:
            if k not in fields: fields.append(k)
    with (OUT/'TASK31_R5_PER_QUESTION_TRANSITIONS_CORRECTED.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(detail)
print(json.dumps({'summary_rows':len(summary),'measured_comparisons':sum(r['status']=='COMPLETE' for r in summary),
 'not_measured_comparisons':sum(r['status']=='NOT_MEASURED' for r in summary),'per_question_rows':len(detail),
 'outputs':[str(OUT/'TASK31_R5_LEARNING_FORGETTING_CORRECTED.csv'),str(OUT/'TASK31_R5_PER_QUESTION_TRANSITIONS_CORRECTED.csv')],
 'definitions':{'newly_mastered':'c_s < 24 and c_t >= 24','L_observed_symmetric':'c_t >=24 and c_t-c_s >=9','forgetting':'c_s>=24 and c_s-c_t>=9'}},indent=2))
