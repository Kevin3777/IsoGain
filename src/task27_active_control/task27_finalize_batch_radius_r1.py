#!/usr/bin/env python3
"""Freeze a Task27 batch-wide common radius using only Batch/Focal exact gains."""
from __future__ import annotations
import argparse,csv,json,math,os
from pathlib import Path
ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
T25=ROOT/'artifacts/p1b1_v2/task25_pilot1_20261208'
T27=ROOT/'artifacts/p1b1_v2/task27_active_control'
ATTEMPTS=[('1p0','1.0'),('0p5','0.5'),('0p25','0.25')]
ARMS=[f'A{i}' for i in range(1,6)]

def readj(p):
 with Path(p).open('r',encoding='utf-8',newline='') as f:return [json.loads(x) for x in f if x.strip()]
def readjson(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.tmp-{os.getpid()}')
 with tmp.open('w',encoding='utf-8',newline='\n') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def fnear(a,b,rtol=1e-10,atol=1e-12):return math.isclose(float(a),float(b),rel_tol=rtol,abs_tol=atol)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--batch-id',required=True,choices=[f'P{i}' for i in range(2,9)]);args=ap.parse_args();bid=args.batch_id
 inpath=T27/'phase0'/bid/'frozen_inputs'/f'TASK27_{bid}_FROZEN_INPUTS.json'
 frozen=readjson(inpath)
 if frozen.get('batch_id')!=bid or frozen.get('T_evaluation_accessed') is not False or frozen.get('retention_results_used') is not False:
  raise RuntimeError(f'{bid}: frozen Train-only input provenance invalid')
 dpath=T27/'phase0'/bid/'directions'/f'TASK27_{bid}_FROZEN_DIRECTIONS.json'
 if not dpath.is_file():raise FileNotFoundError(dpath)
 directions=readjson(dpath)
 if directions.get('status')!='FROZEN_PRE_UPDATE_DIRECTIONS' or directions.get('target_rows_opened') not in (False,0) or directions.get('target_gradients_read') is not False or directions.get('target_collateral_read') is not False:
  raise RuntimeError(f'{bid}: directions are not a clean pre-Target frozen set')
 if set(directions.get('direction_status',{}))!={f'A{i}' for i in range(1,6)} or any(directions['direction_status'][a].get('status')!='FEASIBLE' for a in directions['direction_status']):
  decision={'record_type':'TASK27_BATCH_FINAL_COMMON_RADIUS_FREEZE','batch_id':bid,'decision':'DIRECTION_SET_INFEASIBLE','s_eval_started':False,'t_eval_started':False,'target_accessed':False,'direction_status':directions.get('direction_status')}
  out=T27/'phase0'/bid/'directions'/f'TASK27_{bid}_FINAL_RADIUS_DECISION.json';atomic_json(out,decision);print(json.dumps(decision,indent=2));return
 pair_rows=readj(Path(frozen['pair_manifest_path']))
 roll_rows=readj(Path(frozen['frozen_rollout_path']))
 reqids={str(x['request_id']) for x in roll_rows}
 if len(reqids)!=256:raise RuntimeError(f'{bid}: frozen rollout IDs are incomplete')
 ref_csv=T25/'updates'/bid/f'TASK25_{bid}_EXACT_GAIN.csv'
 with ref_csv.open('r',encoding='utf-8',newline='') as f: refs=[r for r in csv.DictReader(f) if r.get('state')==f'{bid}-baseline01']
 if len(refs)!=1:raise RuntimeError(f'{bid}: expected exactly one compatible Task25 baseline01 gain row')
 a0_batch=float(refs[0]['batch_gain']);a0_focal=float(refs[0]['focal_gain_global_normalizer'])
 if not (math.isfinite(a0_batch) and math.isfinite(a0_focal) and abs(a0_batch)>1e-12 and abs(a0_focal)>1e-12):raise RuntimeError(f'{bid}: baseline gain denominator is not identifiable')
 progress=[];chosen=None;waiting=None
 for radius_label,mult_text in ATTEMPTS:
  planpath=T27/'phase0'/bid/'directions'/f'TASK27_{bid}_BRANCH_PLAN_RADIUS_{radius_label}.jsonl'
  if not planpath.is_file():raise FileNotFoundError(planpath)
  plans=readj(planpath);plan={str(x['branch_id']):x for x in plans}
  expected_branches={f'{bid}-A{i}' for i in range(6)}
  if len(plan)!=len(plans) or set(plan)!=expected_branches:raise RuntimeError(f'{bid}/{radius_label}: branch plan must contain A0-A5 exactly')
  perturb_norms={}
  for arm in sorted(expected_branches):
   w={str(k):float(v) for k,v in plan[arm]['weight_map'].items()}
   if set(w)!=reqids or any(not math.isfinite(v) for v in w.values()):raise RuntimeError(f'{arm}: weight map coverage/nonfinite')
   if not fnear(sum(w.values()),256.0,rtol=0,atol=1e-9):raise RuntimeError(f'{arm}: rollout weight sum differs from 256')
   perturb_norms[arm]=math.sqrt(sum((v-1.0)**2 for v in w.values()))
   for pair in pair_rows:
    ra,rb=str(pair['request_a']),str(pair['request_b'])
    if not fnear(w[ra]+w[rb],2.0,rtol=0,atol=1e-9):raise RuntimeError(f'{arm}: same-reward pair weight sum is not 2 for {pair["pair_id"]}')
  req_radius=float(directions['radius_attempts'][mult_text]['requested_radius'])
  if any(not fnear(perturb_norms[f'{bid}-A{i}'],req_radius,rtol=1e-9,atol=1e-10) for i in range(1,6)):
   raise RuntimeError(f'{bid}/{radius_label}: five intervention weight vectors do not share requested common radius')
  arm_rows={};missing=[]
  for arm in ARMS:
   group='A123' if arm in ('A1','A2','A3') else 'A45'
   outdir=T27/'updates'/f'{bid}_debug_r11_{radius_label}_{group}'
   gainpath=outdir/f'TASK27_{bid}_{arm}_EXACT_GAIN.json'
   if not gainpath.is_file():missing.append(f'{arm}:EXACT_GAIN');continue
   row=readjson(gainpath)
   if row.get('batch_id')!=bid or row.get('state')!=f'{bid}-{arm}' or row.get('target_data_opened') is not False:
    raise RuntimeError(f'{bid}-{arm}: exact gain provenance/state mismatch')
   if (float(row.get('temperature',-1))!=0.6 or float(row.get('epsilon_low',-1))!=0.2 or float(row.get('epsilon_high',-1))!=0.2 or
       int(row.get('rollouts',-1))!=256 or int(row.get('questions',-1))!=32 or int(row.get('focal_questions',-1))!=16):
    raise RuntimeError(f'{bid}-{arm}: exact gain protocol mismatch')
   if not fnear(float(row['a0_reference_batch_gain']),a0_batch,rtol=1e-10,atol=1e-14) or not fnear(float(row['a0_reference_focal_gain_global_normalizer']),a0_focal,rtol=1e-10,atol=1e-14):
    raise RuntimeError(f'{bid}-{arm}: evaluator A0 reference differs from Task25 frozen baseline')
   batch_gap=abs(float(row['batch_gain'])-a0_batch)/abs(a0_batch)
   focal_gap=abs(float(row['focal_gain_global_normalizer'])-a0_focal)/abs(a0_focal)
   if not fnear(batch_gap,float(row['batch_relative_gap_vs_a0']),rtol=1e-9,atol=1e-14) or not fnear(focal_gap,float(row['focal_relative_gap_vs_a0']),rtol=1e-9,atol=1e-14):
    raise RuntimeError(f'{bid}-{arm}: saved relative gate residual fails recomputation')
   main=bool(batch_gap<=0.01 and focal_gap<=0.01)
   if bool(row.get('main_1pct_gate_pass'))!=main:raise RuntimeError(f'{bid}-{arm}: saved 1% gate flag mismatch')
   arm_rows[arm]={'batch_gain':float(row['batch_gain']),'focal_gain_global_normalizer':float(row['focal_gain_global_normalizer']),
    'batch_relative_gap_vs_a0':batch_gap,'focal_relative_gap_vs_a0':focal_gap,'main_1pct_gate_pass':main,
    'sensitivity_0_5pct_gate_pass':bool(batch_gap<=.005 and focal_gap<=.005),
    'sensitivity_2pct_gate_pass':bool(batch_gap<=.02 and focal_gap<=.02),
    'branch_output':str(outdir/'branches'/f'{bid}-{arm}')}
  if missing:
   waiting={'radius_multiplier':float(mult_text),'missing':missing}
   break
  passed=all(arm_rows[a]['main_1pct_gate_pass'] for a in ARMS)
  attempt={'radius_multiplier':float(mult_text),'requested_common_radius':req_radius,'arms':arm_rows,
   'all_five_pass_main_1pct':passed,'all_five_pass_sensitivity_0_5pct':all(arm_rows[a]['sensitivity_0_5pct_gate_pass'] for a in ARMS),
   'all_five_pass_sensitivity_2pct':all(arm_rows[a]['sensitivity_2pct_gate_pass'] for a in ARMS),
   'intervention_weight_l2_norms':{a:perturb_norms[f'{bid}-{a}'] for a in ARMS}}
  progress.append(attempt)
  if passed:
   chosen=attempt;break
 if waiting is not None:
  prog={'record_type':'TASK27_BATCH_RADIUS_GATE_PROGRESS','batch_id':bid,'status':'WAITING_FOR_ALL_FIVE_ARMS_AT_COMMON_RADIUS',
   'waiting':waiting,'completed_radius_attempts':progress,'target_data_opened':False,'s_eval_started':False,'t_eval_started':False}
  atomic_json(T27/'phase0'/bid/'directions'/f'TASK27_{bid}_RADIUS_GATE_PROGRESS.json',prog);print(json.dumps(prog,indent=2));return
 if chosen is None:
  decision={'record_type':'TASK27_BATCH_FINAL_COMMON_RADIUS_FREEZE','batch_id':bid,'decision':'NO_COMMON_RADIUS_PASSED',
   'reference_radius':float(directions['reference_radius']),'final_common_radius':None,'attempts':progress,
   'rule':'Batch-wide uniform radius fallback 1.0, 0.5, 0.25; main Batch and Focal relative gain deviation <=1%; no Target data used',
   'target_data_opened':False,'s_eval_started':False,'t_eval_started':False}
 else:
  decision={'record_type':'TASK27_BATCH_FINAL_COMMON_RADIUS_FREEZE','batch_id':bid,'decision':'PASS_COMMON_RADIUS',
   'radius_multiplier':chosen['radius_multiplier'],'reference_radius':float(directions['reference_radius']),
   'final_common_radius':chosen['requested_common_radius'],'rule':'Freeze first batch-wide radius where all five A1-A5 arms pass both Batch and Focal 1% exact-gain gates; common fallback order 1.0, 0.5, 0.25',
   'step20_and_a0_reference':{'batch_gain':a0_batch,'focal_gain_global_normalizer':a0_focal},
   'selected_attempt':chosen,'attempts':progress,'evaluated_before_S_or_T_access':True,
   'target_data_opened':False,'s_eval_started':False,'t_eval_started':False}
 out=T27/'phase0'/bid/'directions'/f'TASK27_{bid}_FINAL_RADIUS_DECISION.json'
 if out.exists():raise FileExistsError(f'refusing to overwrite frozen final radius decision: {out}')
 atomic_json(out,decision);print(json.dumps({'output':str(out),**decision},ensure_ascii=False,indent=2))
if __name__=='__main__':main()