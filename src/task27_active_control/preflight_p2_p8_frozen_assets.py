import csv,json
from pathlib import Path
root=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2')
t25=root/'task25_pilot1_20261208'; t27=root/'task27_active_control'
reqs=[]
with (t25/'manifests/TASK25_REQUESTS_MANIFEST.jsonl').open(encoding='utf-8',newline='') as f:
 for line in f:
  if line.strip(): reqs.append(json.loads(line))
man=json.loads((t25/'TASK25_INDEPENDENT_BATCH_MANIFEST.json').read_text())
out=[]
for i in range(2,9):
 bid=f'P{i}'; d=t27/'phase0'/bid/'frozen_inputs'
 fi=json.loads((d/f'TASK27_{bid}_FROZEN_INPUTS.json').read_text())
 rolls=[json.loads(x) for x in (d/f'TASK27_{bid}_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl').read_text().splitlines() if x.strip()]
 req=[x for x in reqs if x.get('role')=='onpolicy_batch' and str(x.get('batch_id'))==bid]
 batch=next(x for x in man['batches'] if x['batch_id']==bid)
 qset={str(x['question_id']) for x in rolls}; rq={str(x['question_id']) for x in req}; bq=set(map(str,batch['question_ids']))
 ids=[str(x['request_id']) for x in rolls]; byid={str(x['request_id']):x for x in rolls}
 slots={q:sorted(int(x['rollout_slot']) for x in rolls if str(x['question_id'])==q) for q in qset}
 pairfile=Path(fi['pair_manifest_path']); pairs=[json.loads(x) for x in pairfile.read_text().splitlines() if x.strip()]
 srcpairs=[json.loads(x) for x in Path(fi['source_candidate_pairs']).read_text().splitlines() if x.strip()]
 sens=list(csv.DictReader(Path(fi['sensitivity_path']).open(newline='',encoding='utf-8')))
 valid=True; problems=[]
 for cond,label in [(len(rolls)==256,'rollout_count'),(len(set(ids))==256,'request_unique'),(len(qset)==32,'question_count'),(qset==rq,'request_qids'),(qset==bq,'batch_qids'),(len(fi['focal_question_ids'])==16 and set(fi['focal_question_ids']).issubset(qset),'focal'),(all(slots[q]==list(range(8)) for q in qset),'slots'),(len(pairs)==int(fi['candidate_pair_count']),'pair_count'),([str(x['pair_id']) for x in pairs]==[str(x['pair_id']) for x in srcpairs],'pair_order'),(set(x['pair_id'] for x in pairs)==set(x['pair_id'] for x in sens),'sensitivity_pairs')]:
  if not cond: valid=False; problems.append(label)
 seen=[]
 for p in pairs:
  a=byid.get(str(p['request_a'])); b=byid.get(str(p['request_b']))
  if not a or not b or str(a['question_id'])!=str(b['question_id']) or int(a['train_reward'])!=int(b['train_reward']) or int(a['train_reward'])!=int(p['reward_class']) or abs(float(a['original_group_advantage'])-float(b['original_group_advantage']))>1e-7:
   valid=False; problems.append('pair_semantics'); break
  seen.extend([str(p['request_a']),str(p['request_b'])])
 if len(seen)!=len(set(seen)): valid=False; problems.append('pair_rollout_overlap')
 out.append({'batch_id':bid,'status':'PASS' if valid else 'FAIL','rollouts':len(rolls),'questions':len(qset),'focal':len(fi['focal_question_ids']),'pairs':len(pairs),'positive_pairs':sum(int(p['reward_class'])==1 for p in pairs),'negative_pairs':sum(int(p['reward_class'])==0 for p in pairs),'normalizer':fi['global_token_normalizer'],'reference_radius':fi['reference_radius'],'problems':problems})
print(json.dumps(out,indent=2))
if any(x['status']!='PASS' for x in out): raise SystemExit(1)