#!/usr/bin/env python3
import argparse, json, os
from pathlib import Path
import numpy as np

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)
def write_sum(paths, out, n, chunk=2_000_000):
    temp=Path(str(out)+".tmp")
    with temp.open("wb") as f:
        mm=[np.memmap(p,dtype=np.float32,mode="r",shape=(n,)) for p in paths]
        for start in range(0,n,chunk):
            end=min(n,start+chunk)
            acc=np.zeros(end-start,dtype=np.float64)
            for x in mm: acc += np.asarray(x[start:end],dtype=np.float64)
            acc.astype(np.float32).tofile(f)
        f.flush(); os.fsync(f.fileno())
        del mm
    os.replace(temp,out)
def norm64(path,n,chunk=2_000_000):
    x=np.memmap(path,dtype=np.float32,mode="r",shape=(n,))
    s=0.0
    for start in range(0,n,chunk):
        a=np.asarray(x[start:start+chunk],dtype=np.float64)
        s+=float(np.dot(a,a))
    return float(np.sqrt(max(s,0.0)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe-file",required=True)
    ap.add_argument("--layout",required=True)
    ap.add_argument("--shard-dir",action="append",required=True)
    ap.add_argument("--output-dir",required=True)
    ap.add_argument("--chunk-elements",type=int,default=2_000_000)
    args=ap.parse_args()
    probes=[json.loads(x) for x in Path(args.probe_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    qids=[str(x["question_id"]) for x in probes]
    if len(qids)!=19 or len(set(qids))!=19: raise RuntimeError("expected the 19 unique frozen S anchors")
    layout_obj=read_json(args.layout)
    layout=layout_obj["parameters"] if isinstance(layout_obj,dict) else layout_obj
    n=sum(int(x["numel"]) for x in layout); expected_bytes=n*4
    shards=[Path(x) for x in args.shard_dir]
    all_rows=[]; seen=[]
    h_paths=[]; hp_paths=[]
    for d in shards:
        s=read_json(d/"TASK27_P1_S_GRADIENT_SUMMARY.json")
        if s.get("status")!="PARTIAL_SHARD_OVER_GLOBAL_DENOMINATOR": raise RuntimeError(f"{d}: not a completed partial shard")
        if s.get("global_anchor_count")!=19 or s.get("hbar_denominator")!=19 or s.get("hbar_plus_denominator")!=19:
            raise RuntimeError(f"{d}: denominator mismatch")
        if s.get("aggregate_scope")!="partial_sum_divided_by_global_19": raise RuntimeError(f"{d}: wrong aggregate scope")
        if s.get("prediction_update_source","").find("P1-A0")<0: raise RuntimeError(f"{d}: wrong predicted update source")
        expected=set(map(str,s.get("question_ids",[])))
        if len(expected)!=s.get("probe_count"): raise RuntimeError(f"{d}: question ID count mismatch")
        rows=[]
        for q in s["question_ids"]:
            p=d/("anchor_%s.json"%q)
            row=read_json(p)
            if str(row.get("question_id"))!=str(q) or row.get("question_role")!="S": raise RuntimeError(f"{p}: ID/role mismatch")
            if bool(row.get("predicted_active")) != (float(row["predicted_signed_change"])>0.0):
                raise RuntimeError(f"{p}: predicted active-set definition mismatch")
            rows.append(row)
        if {str(x["question_id"]) for x in rows}!=expected: raise RuntimeError(f"{d}: summary/anchor files mismatch")
        if seen and expected.intersection(seen): raise RuntimeError(f"{d}: duplicate question IDs across shards")
        seen.extend(expected)
        all_rows.extend(rows)
        for name in ["hbar_S_partial.f32","hbar_Splus_partial.f32"]:
            p=d/name
            if not p.is_file() or p.stat().st_size!=expected_bytes: raise RuntimeError(f"{p}: missing or wrong vector length")
        h_paths.append(d/"hbar_S_partial.f32"); hp_paths.append(d/"hbar_Splus_partial.f32")
    if set(seen)!=set(qids) or len(seen)!=19: raise RuntimeError(f"shard coverage mismatch: {len(seen)}/19")
    out=Path(args.output_dir)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"refusing nonempty final output: {out}")
    out.mkdir(parents=True,exist_ok=True)
    h_final=out/"hbar_S.f32"; hp_final=out/"hbar_Splus_provisional.f32"
    write_sum(h_paths,h_final,n,args.chunk_elements)
    write_sum(hp_paths,hp_final,n,args.chunk_elements)
    order={q:i for i,q in enumerate(qids)}
    all_rows.sort(key=lambda r:order[str(r["question_id"])])
    active=sum(bool(x["predicted_active"]) for x in all_rows)
    measured=sum(bool(x["measured_active"]) for x in all_rows)
    summary={
      "status":"COMPLETE_PREDICTED_ACTIVE_SET_A0_FROM_SHARDS",
      "source_version":"task27-r1.0-s-gradient-v4-sharded-merge",
      "checkpoint":"Qwen3-4B-Base Step20",
      "probe_count":19,"global_anchor_count":19,"question_ids":qids,
      "shard_directories":[str(x) for x in shards],
      "merge_rule":"FP64 chunk accumulation of shard FP32 partial vectors, cast once to final canonical FP32 vectors; shard contributions were each divided by global denominator 19.",
      "aggregate_scope":"full_global_mean",
      "temperature":0.6,"autocast":False,
      "active_set_definition":"predicted_signed_change = h_q^T u0; predicted_active = 1[predicted_signed_change > 0], using actual Task27 P1-A0 Step20-to-Step21 update",
      "measured_active_set_role":"diagnostic only; does not define predicted hbar_Splus",
      "active_anchor_count_predicted":active,"active_anchor_fraction_predicted":active/19.0,
      "active_anchor_count_measured":measured,
      "predicted_measured_active_agreement":sum(bool(x["predicted_active"])==bool(x["measured_active"]) for x in all_rows),
      "hbar_denominator":19,"hbar_plus_denominator":19,
      "hbar_l2":norm64(h_final,n),"hbar_plus_l2_predicted_active_a0":norm64(hp_final,n),
      "hbar_path":str(h_final),"hbar_plus_path":str(hp_final),
      "scalar_rows":all_rows,"target_rows_opened":0,"target_labels_read":False
    }
    atomic_json(out/"TASK27_P1_S_GRADIENT_SUMMARY.json",summary)
    with (out/"TASK27_P1_S_GRADIENT_SCALARS.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        for row in all_rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"status":summary["status"],"probe_count":19,"predicted_active":active,
                      "measured_active_diagnostic":measured,"hbar_bytes":h_final.stat().st_size,
                      "hbarplus_bytes":hp_final.stat().st_size,"output":str(out)},indent=2))
if __name__=="__main__": main()

