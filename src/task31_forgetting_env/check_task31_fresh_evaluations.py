import json
from pathlib import Path
task=Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment")
protocol=json.loads((task/"aligned_fresh_v1/evaluations/fresh_evaluation_protocol.json").read_text())
arms=[a for a in protocol["arms"] if str(a.get("run_id","")).startswith("T31-N-ALIGNED-FRESH-S")]
ok=[]
missing=[]
for arm in arms:
    out=task/"evaluations/predictions"/arm["arm_id"]
    try:
        c=json.loads((out/"complete.json").read_text())
        s=json.loads((out/"summary.json").read_text())
        good=(c.get("status")=="COMPLETE" and c.get("request_count")==16000 and
              c.get("unique_request_count")==16000 and s.get("status")=="SCORED")
    except Exception:
        good=False
    (ok if good else missing).append(arm["arm_id"])
print(json.dumps({"status":"ALL_COMPLETE" if not missing else "IN_PROGRESS",
                  "arms_total":len(arms),"scored_complete":len(ok),
                  "missing_or_unscored":len(missing),"next_missing":missing[:8]}))