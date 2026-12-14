#!/usr/bin/env python3
from __future__ import annotations
import ast,csv,json,os,subprocess,struct
from pathlib import Path
from collections import defaultdict
import torch
ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T25=ROOT/'artifacts/p1b1_v2/task25_pilot1_20261208'
T17=ROOT/'artifacts/p1b1_v2/task17'
OUT=ROOT/'artifacts/p1b1_v2/task26_pilot2a_v3'
STEP20=T17/'attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'

def readcsv(p):
    with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def readjson(p):return json.loads(p.read_text(encoding='utf8'))
def writecsv(p,rows,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def add_inventory(rows,rel,role):
    p=ROOT/rel if not str(rel).startswith('/') else Path(rel)
    rows.append({'asset':str(p),'role':role,'exists':p.exists(),'is_dir':p.is_dir() if p.exists() else False,'size_bytes':p.stat().st_size if p.exists() and p.is_file() else '', 'mtime':p.stat().st_mtime if p.exists() else '', 'status':'PRESENT' if p.exists() else 'MISSING'})
def check_safetensors(path):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0];h=json.loads(f.read(n))
    return next(v.get('dtype') for k,v in h.items() if k!='__metadata__')

inventory=[]
for p,role in [
 (OUT/'protocols/TASK26_v3_PILOT2_EXECUTION_PLAN.md','authoritative execution plan'),
 (OUT/'TASK26_V3_FROZEN_PROTOCOL.md','frozen A0-A4 protocol'),
 (STEP20/'config.json','Task25 Step20 model config'),
 (STEP20/'model.safetensors.index.json','Step20 HF model index'),
 (STEP20/'pytorch_model_fsdp.bin','Step20 FSDP model state'),
 (STEP20/'optimizer.bin','Step20 AdamW state'),
 (STEP20/'scheduler.pt','Step20 scheduler state'),
 (STEP20/'trainer_state.json','Step20 global trainer state'),
 (STEP20/'rng_state_0.pth','Step20 RNG state rank0'),
 (T25/'TASK25_INDEPENDENT_BATCH_MANIFEST.json','frozen P1-P8 batch manifest'),
 (T25/'TASK25_PILOT1_FROZEN_PROTOCOL.md','Task25 frozen protocol'),
 (T25/'TASK25_RETENTION_PER_QUESTION.csv','Task25 per-question retention results'),
 (T25/'TASK25_RETENTION_COLLATERAL.csv','Task25 collateral summaries'),
 (T25/'TASK25_PAIRWISE_SCIENCE_SUMMARY.csv','Task25 pairwise frozen directions/results'),
 (T25/'TASK25_COUNTERFACTUAL_GAIN.csv','Task25 branch training metrics'),
 (T25/'TASK25_EQUIVALENCE_RESULTS.csv','Task25 exact objective equivalence'),
 (T25/'scripts/task25_batch_sensitivity_v1.py','verified Task25 sensitivity implementation'),
 (T25/'scripts/task25_retention_collateral_eval.py','verified Task25 retention evaluator'),
 (T25/'scripts/task25_exact_gain_eval.py','verified FP32 exact evaluator')]: add_inventory(inventory,p,role)

# Retention tables and all 16 frozen A/B labels.
ret=readcsv(T25/'TASK25_RETENTION_PER_QUESTION.csv')
retmap={(r['batch_id'],r['state'],r['question_id']):r for r in ret}
qset=defaultdict(set); cohort_by_q={}
for r in ret:
    qset[r['cohort']].add(r['question_id']);cohort_by_q[r['question_id']]=r['cohort']
assert len(qset['Expanded'])==34 and len(qset['Core'])==4 and not(qset['Expanded']&qset['Core'])
allq=sorted(qset['Expanded']|qset['Core'])
assert len(allq)==38
pairs=readcsv(T25/'TASK25_PAIRWISE_SCIENCE_SUMMARY.csv')
assert len(pairs)==16
pair_labels=[]
for r in pairs:
    bid,ptype=r['batch_id'],r['pair_type'];sa,sb=r['state_A'],r['state_B']
    for q in allq:
        a=retmap[(bid,sa,q)];b=retmap[(bid,sb,q)]
        asig=float(a['signed_collateral_nll_per_token']);bsig=float(b['signed_collateral_nll_per_token'])
        aon=float(a['one_sided_collateral_nll_per_token']);bon=float(b['one_sided_collateral_nll_per_token'])
        pair_labels.append({'batch_id':bid,'pair_type':ptype,'reward_class':r['reward_class'],'question_id':q,'cohort':cohort_by_q[q],
           'state_A':sa,'state_B':sb,'signed_A_minus_B':asig-bsig,'one_sided_A_minus_B':aon-bon,
           'one_sided_abs_A_minus_B':abs(aon-bon),'nll_A_minus_B':asig-bsig,
           'collateral_A':asig,'collateral_B':bsig,'one_sided_A':aon,'one_sided_B':bon})
assert len(pair_labels)==16*38
writecsv(OUT/'results/TASK26_PILOT1_PER_QUESTION_LABELS.csv',pair_labels)

baseline=[]
for b in range(1,9):
    bid=f'P{b}'
    for q in allq:
        base=retmap[(bid,'step20',q)]
        a=retmap[(bid,f'{bid}-baseline01',q)]
        b2=retmap[(bid,f'{bid}-baseline02',q)]
        baseline.append({'batch_id':bid,'question_id':q,'cohort':cohort_by_q[q],
          'step20_nll_per_token':base['response_nll_token_mean'] if 'response_nll_token_mean' in base else '',
          'baseline01_collateral':a['signed_collateral_nll_per_token'],'baseline02_collateral':b2['signed_collateral_nll_per_token'],
          'baseline01_one_sided':a['one_sided_collateral_nll_per_token'],'baseline02_one_sided':b2['one_sided_collateral_nll_per_token'],
          'baseline_repeat_signed_diff':float(a['signed_collateral_nll_per_token'])-float(b2['signed_collateral_nll_per_token']),
          'baseline_repeat_one_sided_diff':float(a['one_sided_collateral_nll_per_token'])-float(b2['one_sided_collateral_nll_per_token'])})
writecsv(OUT/'results/TASK26_BASELINE_QUESTION_RECORDS.csv',baseline)

# R1/R0: exact original one-sided collateral A/B absolute difference, Expanded34.
ret_summary=readcsv(T25/'TASK25_RETENTION_COLLATERAL.csv')
repeat={(r['batch_id'],r['cohort']):float(r['mean_one_sided_collateral_nll_per_token']) for r in ret_summary if r['state']=='baseline_repeat'}
breakdown=[]
for r in pairs:
    bid,ptype=r['batch_id'],r['pair_type']
    d=ast.literal_eval(r['delta_by_pair'])
    base=repeat[(bid,'Expanded')]
    absd=abs(float(r['expanded_one_sided_A_minus_B']))
    breakdown.append({'batch_id':bid,'reward_stratum':'R1' if int(r['reward_class'])==1 else 'R0','pair_type':ptype,'n_candidate_groups':int(r['candidate_pairs']),
      'rank':int(r['matrix_rank']),'nullspace_dimension':int(r['nullspace_dimension']),'max_abs_delta':r['max_abs_delta'],
      'delta_l2_norm':sum(float(v)**2 for v in d.values())**0.5,'expanded_signed_A_minus_B':r['expanded_signed_A_minus_B'],
      'expanded_one_sided_A_minus_B':r['expanded_one_sided_A_minus_B'],'expanded_one_sided_abs_difference':absd,
      'baseline_repeat_expanded_one_sided':base,'abs_difference_over_baseline_repeat':absd/base if base else '',
      'delta_gradient_l2_norm':'NOT_COMPUTED_A1','delta_update_l2_norm':'NOT_COMPUTED_A1'})
writecsv(OUT/'TASK26_PILOT1_R1_VS_R0_BREAKDOWN.csv',breakdown)

# Branch/checkpoint/vector, frozen masks/normalizers, clip and coverage audit.
branch_rows=[]; batch_rows=[]; vector_rows=[]
for bi in range(1,9):
    bid=f'P{bi}'; bdir=T25/'updates'/bid
    for state in ['baseline01','baseline02','positive_A','positive_B','negative_A','negative_B']:
        name=f'{bid}-{state}'
        rp=bdir/'branches'/name/'branch_train_result.json'
        if not rp.is_file(): branch_rows.append({'batch_id':bid,'branch_id':name,'result':'MISSING'}); continue
        d=readjson(rp); bm=d['branch_metrics']; cp=Path(d['branch_checkpoint'])
        raw=float(d.get('raw_preclip_gradient_norm',bm.get('raw_preclip_gradient_norm',float('nan'))))
        gr=(bdir/'vectors'/f'{name}.rank0.grad.f32'); up=(bdir/'vectors'/f'{name}.rank0.update.f32'); lp=(bdir/'vectors'/f'{name}.rank0.layout.json')
        cov=readjson(bdir/'branches'/name/'frozen_rollout_coverage.json')
        branch_rows.append({'batch_id':bid,'branch_id':name,'status':d.get('status'),'global_step_before':d.get('global_step_before'),'global_step_after':d.get('global_step_after'),
          'checkpoint_path':str(cp),'checkpoint_config':(cp/'config.json').is_file(),'safetensors_index':(cp/'model.safetensors.index.json').is_file(),
          'rank0_result_gradient_norm':bm.get('rank_updates',[{}])[0].get('gradient_norm_global'),'raw_preclip_norm':raw,'max_grad_norm':1.0,
          'global_clip_active':raw>=1.0,'normalizer_tokens':bm.get('loss_normalizer_value'),'rollouts':bm.get('global_rollouts'),'unique_request_ids':bm.get('unique_request_ids'),
          'nonzero_advantages':bm.get('advantages_nonzero'),'coverage_status':cov.get('status',cov.get('overall_status','UNKNOWN')),
          'grad_exists':gr.is_file(),'grad_bytes':gr.stat().st_size if gr.is_file() else '', 'update_exists':up.is_file(),'update_bytes':up.stat().st_size if up.is_file() else '', 'layout_exists':lp.is_file()})
        for kind,path in [('grad',gr),('update',up),('layout',lp)]:
          vector_rows.append({'batch_id':bid,'branch_id':name,'kind':kind,'path':str(path),'exists':path.is_file(),'bytes':path.stat().st_size if path.is_file() else ''})
    rp=bdir/'branches'/f'{bid}-baseline01'/'branch_train_result.json'
    d=readjson(rp); bm=d['branch_metrics']
    tracep=bdir/'branches'/f'{bid}-baseline01'/'task22_microsteps.jsonl'
    trace=[json.loads(x) for x in tracep.read_text(encoding='utf8').splitlines() if x.strip()]
    entries=[row for step in trace for row in step.get('rows',[])]
    norms=sorted({int(x['normalizer']) for x in trace}); ids=[str(x['request_id']) for x in entries]
    cov=readjson(bdir/'branches'/f'{bid}-baseline01'/'frozen_rollout_coverage.json')
    batch_rows.append({'batch_id':bid,'candidate_pair_manifest':(T25/'manifests'/f'TASK25_{bid}_CANDIDATE_PAIRS.jsonl').is_file(),
      'direction_freeze':(bdir/f'TASK25_{bid}_DIRECTION_FREEZE.json').is_file(),'branch_plan':(T25/'manifests'/f'TASK25_{bid}_INTERVENTION_BRANCHES.jsonl').is_file(),
      'baseline01_microsteps':len(trace),'baseline01_rows':len(entries),'unique_microstep_request_ids':len(set(ids)),
      'normalizer_values':','.join(map(str,norms)),'baseline01_raw_preclip_norm':d.get('raw_preclip_gradient_norm',bm.get('raw_preclip_gradient_norm')),
      'baseline01_clip_inactive':float(d.get('raw_preclip_gradient_norm',bm.get('raw_preclip_gradient_norm',99)))<1.0,
      'baseline01_rollouts':bm.get('global_rollouts'),'coverage_status':cov.get('status',cov.get('overall_status','UNKNOWN'))})
writecsv(OUT/'inventory/TASK26_BRANCH_ASSET_AUDIT.csv',branch_rows)
writecsv(OUT/'inventory/TASK26_VECTOR_ASSET_AUDIT.csv',vector_rows)
writecsv(OUT/'inventory/TASK26_BATCH_ASSET_AUDIT.csv',batch_rows)

# Retained outputs: 8 batches x 7 states x 38 questions, one row/question/state.
state_counts=defaultdict(int); state_ids=defaultdict(set)
for r in ret:
    state_counts[(r['batch_id'],r['state'])]+=1;state_ids[(r['batch_id'],r['state'])].add(r['question_id'])
retained_ok=(len(ret)==8*7*38 and all(len(state_ids[(f'P{i}',s)])==38 for i in range(1,9) for s in ['step20',f'P{i}-baseline01',f'P{i}-baseline02',f'P{i}-positive_A',f'P{i}-positive_B',f'P{i}-negative_A',f'P{i}-negative_B']))

# Step20 AdamW metadata is read in mmap mode; inspect tensor metadata only.
opt=torch.load(STEP20/'optimizer.bin',map_location='cpu',mmap=True,weights_only=False)
steps=[]; dtypes=defaultdict(int)
for s in opt['state'].values():
 st=s.get('step'); steps.append(float(st.item()) if torch.is_tensor(st) else float(st))
 for k in ('exp_avg','exp_avg_sq'):
  t=s.get(k)
  if torch.is_tensor(t): dtypes[str(t.dtype)]+=1
opt_groups=[]
for i,g in enumerate(opt['param_groups']): opt_groups.append({'group':i,'params':len(g['params']),'lr':g.get('lr'),'betas':g.get('betas'),'eps':g.get('eps'),'weight_decay':g.get('weight_decay'),'foreach':g.get('foreach'),'fused':g.get('fused')})
opt_meta={'state_entries':len(opt['state']),'steps_min':min(steps),'steps_max':max(steps),'step_values':sorted(set(steps)),'moment_dtypes':dict(dtypes),'param_groups':opt_groups}
(OUT/'inventory/TASK26_ADAMW_METADATA.json').write_text(json.dumps(opt_meta,indent=2)+'\n',encoding='utf8')

# Queue snapshot. Keep existing valid 8B work intact.
queue=subprocess.run(['squeue','-h','-u','ywang404','-o','%i|%j|%P|%T|%M|%l|%R'],text=True,capture_output=True,check=True).stdout.splitlines()
job_rows=[]
for line in queue:
    f=line.split('|')
    if len(f)>=7: job_rows.append({'job_id':f[0],'job_name':f[1],'partition':f[2],'state':f[3],'elapsed':f[4],'time_limit':f[5],'reason_or_node':f[6],'task26_status':'NOT_STARTED'})
writecsv(OUT/'TASK26_JOB_LEDGER.csv',job_rows,['job_id','job_name','partition','state','elapsed','time_limit','reason_or_node','task26_status'])

# Top-level inventory for every expected asset and aggregate result.
add_inventory(inventory,T25/'manifests/TASK25_P1_CANDIDATE_PAIRS.jsonl','frozen P1 pair manifest')
for bi in range(1,9):
 bid=f'P{bi}'; bd=T25/'updates'/bid
 for state in ['baseline01','baseline02','positive_A','positive_B','negative_A','negative_B']:
  name=f'{bid}-{state}'; res=bd/'branches'/name/'branch_train_result.json'
  if res.exists():
   d=readjson(res); cp=Path(d['branch_checkpoint'])
   add_inventory(inventory,cp/'config.json',f'{name} branch checkpoint config')
   add_inventory(inventory,cp/'model.safetensors.index.json',f'{name} branch checkpoint index')
   add_inventory(inventory,bd/'vectors'/f'{name}.rank0.grad.f32',f'{name} training gradient')
   add_inventory(inventory,bd/'vectors'/f'{name}.rank0.update.f32',f'{name} actual update')
   add_inventory(inventory,bd/'vectors'/f'{name}.rank0.layout.json',f'{name} canonical vector layout')
   add_inventory(inventory,bd/'branches'/name/'task22_microsteps.jsonl',f'{name} actual microstep masks and normalizers')
   add_inventory(inventory,bd/'branches'/name/'frozen_rollout_coverage.json',f'{name} actual rollout coverage')
writecsv(OUT/'TASK26_ASSET_INVENTORY.csv',inventory)

# Evaluation protocol source inspection evidence.
ret_eval=T25/'scripts/task25_retention_collateral_eval.py'
exact_eval=T25/'scripts/task25_exact_gain_eval.py'
source=ret_eval.read_text(encoding='utf8')
assert 'temperature\': 0.6' in source and 'FP32 model/logits; no autocast or TF32; FP64 reduction/storage' in source
# Check stored Step20 rows are all the declared FP32 T=.6 records.
step_rows=[]
for r in ret:
 if r['state']=='step20': step_rows.append(r)
evaljson=[json.loads(x) for x in (T25/'updates/P1/retention/step20.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
assert len(evaljson)==38 and all(x['temperature']==0.6 and x['precision'].startswith('FP32 model/logits; no autocast or TF32') for x in evaljson)

# Freeze all random Tier2 splits now, using question IDs only (no target values).
rngbase=2026122900
splitrows=[]
for seed in range(rngbase,rngbase+100):
 import random
 order=allq.copy(); random.Random(seed).shuffle(order)
 S=order[:19]; T=order[19:]
 splitrows.append({'seed':seed,'S':S,'T':T,'nested_anchor_sizes':{str(k):S[:k] for k in (4,8,16,19)}})
sets={'Expanded':sorted(qset['Expanded']),'Core':sorted(qset['Core']),'All38':allq}
tier2={'protocol':'Frozen 19/19 random splits; question IDs only, no labels used to generate splits. Fixed S-order and T=19 for nested anchor sizes.','seed_start':rngbase,'seed_end':rngbase+99,'splits':splitrows,
 'structural':[{'name':'Expanded34_to_Core4','S':sets['Expanded'],'T':sets['Core']},{'name':'Core4_to_Expanded34','S':sets['Core'],'T':sets['Expanded']}],
 'question_sets':sets,'statistical_note':'100 splits are split-sensitivity analyses, not independent experimental units; bootstrap by Task25 batch.'}
(OUT/'TASK26_TIER2_SPLITS.json').write_text(json.dumps(tier2,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

# A0 summary with explicit protocol checks.
all_branches=[r for r in branch_rows if r.get('result')!='MISSING']
missing=[r['branch_id'] for r in all_branches if not (r['checkpoint_config'] and r['safetensors_index'] and r['grad_exists'] and r['update_exists'] and r['layout_exists'])]
norms=[float(r['raw_preclip_norm']) for r in all_branches if r.get('raw_preclip_norm') not in (None,'')]
report={'task26_existing_output_dir_preexisting':False,'step20_checkpoint_present':STEP20.is_dir(),'step20_optimizer_metadata':opt_meta,
 'branch_results_found':len(all_branches),'expected_branch_results':48,'branches_missing_core_assets':missing,
 'retention_rows':len(ret),'retention_coverage_pass':retained_ok,'retention_eval_temperature':0.6,'retention_eval_precision':'FP32 no autocast/TF32, FP64 reduction/storage',
 'baseline_clip_check':{'baseline_branches':sum(1 for r in all_branches if '-baseline' in r['branch_id']),'max_raw_preclip_norm':max(norms),'clip_limit':1.0,'any_active_clip':any(x>=1.0 for x in norms)},
 'batch_audit':batch_rows,'queue':job_rows,'frozen_split_file':str(OUT/'TASK26_TIER2_SPLITS.json'),
 'status':'A0_ASSETS_PRESENT' if not missing and retained_ok and len(all_branches)==48 and not any(x>=1.0 for x in norms) else 'A0_REVIEW_REQUIRED'}
(OUT/'inventory/TASK26_A0_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'status':report['status'],'branch_results':len(all_branches),'missing_assets':missing,'retention_rows':len(ret),'retention_ok':retained_ok,'max_preclip_norm':max(norms),'optimizer':opt_meta,'queue':job_rows},ensure_ascii=False,indent=2))
