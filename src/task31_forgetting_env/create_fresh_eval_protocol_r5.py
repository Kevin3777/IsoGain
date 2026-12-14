import json, pathlib, sys
root=pathlib.Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
base=root/'artifacts/p1b1_v2/task31_forgetting_environment'
fresh=base/'aligned_fresh_v1'
orig=json.loads((base/'evaluations/evaluation_protocol.json').read_text())
aligned=json.loads((base/'aligned_r1/evaluations/aligned_evaluation_protocol.json').read_text())
for key in ('dataset_id','question_count','samples_per_question','request_count_per_arm','sampling'):
    if orig.get(key)!=aligned.get(key):
        raise RuntimeError(f'evaluation protocol mismatch for {key}; Step0 cannot be shared')
if orig.get('status')!='FROZEN_BEFORE_GPU_EVALUATION' or aligned.get('status')!='FROZEN_BEFORE_GPU_EVALUATION':
    raise RuntimeError('source evaluation protocol not frozen')
base_arm=next(a for a in orig['arms'] if a.get('arm_id')=='BASE_step000')
base_model=pathlib.Path(base_arm['model_path']).resolve()
expected_model=(root/'models/Qwen3-0.6B-Base').resolve()
if base_model!=expected_model:
    raise RuntimeError(f'Step0 base model mismatch: {base_model} != {expected_model}')
base_eval=base/'evaluations/predictions/BASE_step000'
complete=json.loads((base_eval/'complete.json').read_text())
summary=json.loads((base_eval/'summary.json').read_text())
if complete.get('status')!='COMPLETE' or complete.get('request_count')!=16000 or complete.get('unique_request_count')!=16000 or summary.get('status')!='SCORED':
    raise RuntimeError(f'Shared Step0 evaluation is not complete/scored: {complete} / {summary}')
steps=[0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,340,360,380,400,500,600,700,800,900]
seedbases={0:631000000,1:651000000,2:671000000}
arms=[]
for train_seed,seed_base in seedbases.items():
    run_id=f'T31-N-ALIGNED-FRESH-S{train_seed}'
    cfg=json.loads((fresh/'runs'/run_id/'run_config.json').read_text())
    if cfg.get('seed')!=train_seed or cfg.get('eval_steps')!=steps or cfg.get('initial_step')!=0 or cfg.get('target_steps')!=900:
        raise RuntimeError(f'Fresh branch config differs from frozen Task31-R5 plan: {run_id}')
    for step in steps[1:]:
        arm_id=f'{run_id}_step{step:03d}'
        model_path=fresh/'runs'/run_id/'eval_checkpoints'/f'step_{step:06d}'
        arms.append({'arm_id':arm_id,'run_id':run_id,'source_run_id':run_id,'checkpoint_run_id':run_id,
                     'training_seed':train_seed,'checkpoint_step':step,'seed_base':seed_base,
                     'model_path':str(model_path.resolve()),'checkpoint_kind':'lightweight_eval_checkpoint'})
# Prove formula ranges are disjoint across branches and adjacent checkpoint windows do not collide.
intervals=[]
for a in arms:
    lo=a['seed_base']+a['checkpoint_step']*20000
    hi=lo+500*32-1
    intervals.append((lo,hi,a['arm_id']))
ordered=sorted(intervals)
for left,right in zip(ordered,ordered[1:]):
    if left[1]>=right[0]: raise RuntimeError(f'Overlapping evaluation seed range: {left[2]} / {right[2]}')
protocol={
 'status':'FROZEN_BEFORE_GPU_EVALUATION','dataset_id':orig['dataset_id'],
 'question_count':orig['question_count'],'samples_per_question':orig['samples_per_question'],
 'request_count_per_arm':orig['request_count_per_arm'],'arm_count':len(arms),
 'total_requests':len(arms)*orig['request_count_per_arm'],
 'total_unique_requests_including_shared_step0':(len(arms)+1)*orig['request_count_per_arm'],
 'shared_step0':True,'shared_step0_reference':{'arm_id':'BASE_step000','protocol_path':str((base/'evaluations/evaluation_protocol.json').resolve()),
   'output_dir':str(base_eval.resolve()),'model_path':str(base_model)},
 'prediction_gold_boundary':aligned['prediction_gold_boundary'],
 'prediction_storage':aligned['prediction_storage'],'sampling':aligned['sampling'],
 'arm_seeds':'Fresh S0=631M, S1=651M, S2=671M; each checkpoint uses seed_base + checkpoint_step*20000 + q_idx*32 + sample_idx. Seed windows are disjoint across checkpoints and training seeds. Step0 is shared from scored BASE_step000 because the model, dataset, prompt, tokenizer, and sampling configuration match.',
 'planned_eval_steps_per_seed':steps,'evaluation_points_per_seed_including_shared_step0':len(steps),
 'training_seeds':[0,1,2],'seed_bases':{str(k):v for k,v in seedbases.items()},
 'arms':arms,
 'evaluation_is_independent_of_training_seed':'Evaluation seed_base values are independently frozen and disjoint; training seed is metadata only.'
}
out=fresh/'evaluations/fresh_evaluation_protocol.json'; out.parent.mkdir(parents=True,exist_ok=True)
tmp=out.with_suffix('.json.tmp'); tmp.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n'); tmp.replace(out)
print(json.dumps({'status':'FROZEN','path':str(out),'fresh_arms':len(arms),'shared_step0':'BASE_step000','unique_requests':protocol['total_unique_requests_including_shared_step0'],'seed_ranges':'PASS','gold_labels_read':False},indent=2))