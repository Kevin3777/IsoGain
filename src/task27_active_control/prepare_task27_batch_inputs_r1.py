#!/usr/bin/env python3
"""Prepare Task27 P2-P8 Train-only immutable inputs from validated Task25 assets."""
import csv, json, math, os
from pathlib import Path
ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'
T25=ART/'task25_pilot1_20261208'
T27=ART/'task27_active_control'
STEP20=ART/'task17/attempt_train_closure_final_20261204/4b/training/trainer/checkpoint-20'
NBYTES=4_022_468_096*4

def jload(p): return json.loads(p.read_text(encoding='utf-8'))
def jlread(p):
    with p.open('r',encoding='utf-8',newline='') as f: return [json.loads(x) for x in f if x.strip()]
def atomic_json(p,o):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f'.tmp-{os.getpid()}')
    with t.open('w',encoding='utf-8',newline='\n') as f: json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(t,p)
def atomic_jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f'.tmp-{os.getpid()}')
    with t.open('w',encoding='utf-8',newline='\n') as f:
        for x in rows: f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(t,p)

def main():
    manifest=jload(T25/'TASK25_INDEPENDENT_BATCH_MANIFEST.json')
    rows_all=jlread(T25/'rollouts/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl')
    reqs=jlread(T25/'manifests/TASK25_REQUESTS_MANIFEST.jsonl')
    task25_plan=jlread(T25/'manifests/TASK25_BRANCH_PLAN.jsonl')
    branch_by_id={str(x['branch_id']):x for x in task25_plan}
    nparam=4_022_468_096
    out=[]
    for bi in range(2,9):
        bid=f'P{bi}'; batch=next(x for x in manifest['batches'] if x['batch_id']==bid)
        rout=[x for x in rows_all if str(x.get('batch_id'))==bid]
        ids=[str(x['request_id']) for x in rout]
        if len(rout)!=256 or len(set(ids))!=256 or len({str(x['question_id']) for x in rout})!=32:
            raise RuntimeError(f'{bid}: expected 256 unique rollout rows/32 prompts')
        if any(x.get('role')!='onpolicy_batch' for x in rout): raise RuntimeError(f'{bid}: non-training rollout role')
        if any(x.get('checkpoint')!=str(STEP20) or x.get('protocol')!='C2' or float(x.get('temperature'))!=0.6 for x in rout):
            raise RuntimeError(f'{bid}: frozen on-policy rollout metadata mismatch')
        if {str(x['question_id']) for x in rout}!=set(map(str,batch['question_ids'])): raise RuntimeError(f'{bid}: manifest question IDs mismatch')
        focal=set(map(str,batch['focal_question_ids']))
        if len(focal)!=16: raise RuntimeError(f'{bid}: expected 16 focal prompts')
        pair_src=T25/'manifests'/f'TASK25_{bid}_CANDIDATE_PAIRS.jsonl'; pairs=jlread(pair_src)
        if not pairs or any(str(x.get('batch_id'))!=bid for x in pairs): raise RuntimeError(f'{bid}: pair batch mismatch')
        byid={str(x['request_id']):x for x in rout}; pair_ids=[str(x['pair_id']) for x in pairs]
        if len(set(pair_ids))!=len(pair_ids): raise RuntimeError(f'{bid}: duplicate pair IDs')
        used=set()
        for p in pairs:
            a,b=str(p['request_a']),str(p['request_b'])
            if a not in byid or b not in byid or a==b or a in used or b in used: raise RuntimeError(f'{bid}: pair member missing/reused')
            used|={a,b}; ra,rb=byid[a],byid[b]
            if ra['question_id']!=p['question_id'] or rb['question_id']!=p['question_id'] or int(ra['train_reward'])!=int(rb['train_reward']) or int(ra['train_reward'])!=int(p['reward_class']):
                raise RuntimeError(f'{bid}: pair question/reward mismatch {p["pair_id"]}')
            if not math.isclose(float(ra['original_group_advantage']),float(rb['original_group_advantage']),rel_tol=0,abs_tol=1e-7): raise RuntimeError(f'{bid}: pair advantage mismatch')
            if str(p['question_id']) not in focal: raise RuntimeError(f'{bid}: pair outside frozen focal set')
        sensdir=T25/'updates'/bid/'sensitivity'; sens=jload(sensdir/f'TASK25_{bid}_SENSITIVITY_SUMMARY.json')
        if sens.get('retention_data_read') is not False: raise RuntimeError(f'{bid}: sensitivity has retention access')
        if set(map(str,sens['focal_question_ids']))!=focal: raise RuntimeError(f'{bid}: sensitivity focal mismatch')
        norm=int(sens['normalizer_tokens']); norm_calc=sum(int(x['completion_tokens']) for x in rout)
        if norm!=norm_calc: raise RuntimeError(f'{bid}: Task25 actual token normalizer differs from frozen rollout data')
        with (sensdir/f'TASK25_{bid}_SENSITIVITY.csv').open('r',encoding='utf-8',newline='') as f: sensrows={str(x['pair_id']):x for x in csv.DictReader(f)}
        if set(sensrows)!=set(pair_ids): raise RuntimeError(f'{bid}: sensitivity rows do not exactly match frozen candidate pairs')
        baseline=T25/'updates'/bid/'branches'/f'{bid}-baseline01'
        result=jload(baseline/'branch_train_result.json')
        if result.get('status')!='BRANCH_UPDATE_COMPLETE' or result.get('batch_id')!=bid or int(result.get('global_step_before',-1))!=20 or int(result.get('global_step_after',-1))!=21:
            raise RuntimeError(f'{bid}: historical A0 branch update is not complete/step-aligned')
        if Path(result.get('source_checkpoint','')).resolve()!=STEP20.resolve(): raise RuntimeError(f'{bid}: A0 source checkpoint is not common Step20')
        restore=Path(result.get('restore_checkpoint',''))
        restore_state=restore/'trainer_state.json'
        if not restore.is_dir() or not (restore/'optimizer.bin').is_file() or not (restore/'scheduler.pt').is_file() or not restore_state.is_file(): raise RuntimeError(f'{bid}: full Step20 restore state missing')
        if int(jload(restore_state).get('global_step',-1))!=20: raise RuntimeError(f'{bid}: restore trainer state is not global_step 20')
        cp=Path(result['branch_checkpoint'])
        if not cp.is_dir() or not (cp/'config.json').is_file(): raise RuntimeError(f'{bid}: historical A0 checkpoint incomplete')
        vecdir=T25/'updates'/bid/'vectors'; grad=vecdir/f'{bid}-baseline01.rank0.grad.f32'; upd=vecdir/f'{bid}-baseline01.rank0.update.f32'; layout=vecdir/f'{bid}-baseline01.rank0.layout.json'
        for p in (grad,upd,layout):
            if not p.is_file(): raise RuntimeError(f'{bid}: baseline vector/layout missing: {p}')
        if grad.stat().st_size!=NBYTES or upd.stat().st_size!=NBYTES: raise RuntimeError(f'{bid}: baseline vector byte count wrong')
        ex=T25/'updates'/bid/f'TASK25_{bid}_EXACT_GAIN.csv'
        with ex.open('r',encoding='utf-8',newline='') as f: gainrows=list(csv.DictReader(f))
        a0=next((x for x in gainrows if x.get('state')==f'{bid}-baseline01'),None)
        if not a0 or float(a0['normalizer_tokens'])!=norm: raise RuntimeError(f'{bid}: exact A0 gain missing/mismatched normalizer')
        if float(a0['batch_gain'])<=0 or float(a0['focal_gain_global_normalizer'])<=0: raise RuntimeError(f'{bid}: historical baseline gains not both positive per frozen gate')
        historical=[]
        for arm in ('positive_A','positive_B','negative_A','negative_B'):
            row=branch_by_id.get(f'{bid}-{arm}')
            if row is None or str(row.get('batch_id'))!=bid: raise RuntimeError(f'{bid}: missing historical safe-radius arm {arm}')
            wm=row['weight_map']
            if set(map(str,wm))!=set(ids) or not all(math.isfinite(float(v)) for v in wm.values()): raise RuntimeError(f'{bid}: historical weight map coverage/finite check failed for {arm}')
            radius=math.sqrt(sum((float(v)-1.0)**2 for v in wm.values()))
            historical.append({'branch_id':row['branch_id'],'rollout_weight_l2_radius':radius,'changed_rollouts':int(row.get('changed_rollouts',-1))})
        rref=min(x['rollout_weight_l2_radius'] for x in historical)
        if not math.isfinite(rref) or rref<=0: raise RuntimeError(f'{bid}: invalid historical reference radius')
        outdir=T27/'phase0'/bid/'frozen_inputs'; outdir.mkdir(parents=True,exist_ok=True)
        pair_dst=T27/'manifests'/f'{bid}_CANDIDATE_PAIRS.jsonl'
        rollout_dst=outdir/f'TASK27_{bid}_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl'
        atomic_jsonl(pair_dst,pairs); atomic_jsonl(rollout_dst,rout)
        payload={'status':'FROZEN_TRAIN_INPUTS_PREPARED','batch_id':bid,'batch_index':bi,
            'source_task25_batch_manifest':str(T25/'TASK25_INDEPENDENT_BATCH_MANIFEST.json'),
            'source_rollouts':str(T25/'rollouts/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl'),
            'source_candidate_pairs':str(pair_src),'source_sensitivity_summary':str(sensdir/f'TASK25_{bid}_SENSITIVITY_SUMMARY.json'),
            'source_sensitivity_csv':str(sensdir/f'TASK25_{bid}_SENSITIVITY.csv'),
            'batch_id':bid,'batch_index':bi,'rollout_count':256,'question_count':32,'focal_question_ids':sorted(focal),
            'candidate_pair_count':len(pairs),'positive_pair_count':sum(int(x['reward_class'])==1 for x in pairs),'negative_pair_count':sum(int(x['reward_class'])==0 for x in pairs),
            'global_token_normalizer':norm,'frozen_rollout_path':str(rollout_dst),'pair_manifest_path':str(pair_dst),
            'sensitivity_path':str(sensdir/f'TASK25_{bid}_SENSITIVITY.csv'),'baseline_checkpoint_path':str(cp),
            'step20_checkpoint_path':str(STEP20),'baseline_gradient_path':str(grad),'baseline_update_path':str(upd),'parameter_layout_path':str(layout),
            'anchor_mean_gradient_path':str(T27/'phase0/P1/anchor_gradients/merged_debug_r2/hbar_S.f32'),
            'batch_active_mean_gradient_path':str(outdir/f'hbar_Splus_{bid}.f32'),'reference_radius':rref,
            'reference_radius_definition':'minimum rollout-weight L2 norm of the four same-Batch Task25 historical positive_A/positive_B/negative_A/negative_B intervention branches, computed over the exact 256 frozen request IDs before Task27 Target evaluation',
            'historical_radii':historical,'alpha':0.5,'relative_gain_margin_primary':0.01,'relative_gain_margin_sensitivity':[0.005,0.02],
            'common_radius_backoff_multipliers':[1.0,0.5,0.25],'epsilon_low':0.20,'epsilon_high':0.20,
            'normalizer_source':'Task25 actual frozen rollout completion-token count; independently matches sensitivity summary and baseline exact-gain record',
            'A0_reuse':{'status':'TASK25_BASELINE01_COMPATIBLE_PENDING_TASK27_S_T_EVALUATION','branch_result':str(baseline/'branch_train_result.json'),
                'step20_reference_exact_gain':str(ex),'batch_gain':float(a0['batch_gain']),'focal_gain_global_normalizer':float(a0['focal_gain_global_normalizer']),
                'checkpoint':str(cp),'gradient':str(grad),'update':str(upd),'restore_checkpoint':str(STEP20),'global_step_before':20,'global_step_after':21},
            'retention_results_used':False,'S_role_gradient_only_for_future_A5':'not yet computed for this batch','T_evaluation_accessed':False,'sealed_data_accessed':False}
        atomic_json(outdir/f'TASK27_{bid}_FROZEN_INPUTS.json',payload)
        out.append({'batch_id':bid,'questions':32,'rollouts':256,'candidate_pairs':len(pairs),'positive_pairs':payload['positive_pair_count'],'negative_pairs':payload['negative_pair_count'],'normalizer_tokens':norm,'reference_radius':rref,'A0_checkpoint_exists':True,'baseline_gradient_bytes':grad.stat().st_size,'baseline_update_bytes':upd.stat().st_size,'baseline_gain':payload['A0_reuse']['batch_gain'],'baseline_focal_gain':payload['A0_reuse']['focal_gain_global_normalizer'],'outputs':str(outdir)})
    ledger=T27/'PARALLEL_RESEARCH_JOB_LEDGER.csv'
    if not ledger.exists():
        ledger.parent.mkdir(parents=True,exist_ok=True)
        with ledger.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['batch_id','branch_id','task','job_id','partition','gpu','state','elapsed','exit_code','output_dir','checkpoint','scientific_status','notes']);w.writeheader()
    print(json.dumps({'status':'PASS','batches':out,'task30_job_preserved':1068919,'target_accessed':False},ensure_ascii=False,indent=2))
if __name__=='__main__': main()