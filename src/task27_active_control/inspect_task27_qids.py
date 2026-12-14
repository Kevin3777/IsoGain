import json
from pathlib import Path
root=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2')
t27=root/'task27_active_control/phase0/P2/frozen_inputs/TASK27_P2_FROZEN_INPUTS.json'
t25=root/'task25_pilot1_20261208/manifests/TASK25_REQUESTS_MANIFEST.jsonl'
a=json.loads(t27.read_text())
print('TASK27 batch',a.get('batch_id'),'question_count',a.get('question_count'))
print('TASK27 IDs',len(a.get('question_ids',[])),[repr(x) for x in a.get('question_ids',[])[:8]])
rows=[]
with t25.open() as f:
 for line in f:
  if not line.strip(): continue
  x=json.loads(line)
  if str(x.get('batch_id'))=='P2': rows.append(x)
print('TASK25 P2 rows',len(rows))
for x in rows[:4]: print('row_keys',sorted(x.keys()),'role',repr(x.get('role')),'qid',repr(x.get('question_id')),'batch',repr(x.get('batch_id')))
ids=[str(x.get('question_id')) for x in rows]
print('unique task25 ids',len(set(ids)))
print('missing_from_task25',sorted(set(map(str,a.get('question_ids',[])))-set(ids)))
print('extra_in_task25',sorted(set(ids)-set(map(str,a.get('question_ids',[])))))