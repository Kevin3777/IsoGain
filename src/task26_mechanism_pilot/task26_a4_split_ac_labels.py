#!/usr/bin/env python3
import argparse, json, os, re, tempfile
from pathlib import Path
QID_RE=re.compile(r'"question_id"\s*:\s*"([^"]+)"')

def read_jsonl(path):
    out=[]
    with Path(path).open(encoding='utf-8',newline='') as f:
        for n,line in enumerate(f,1):
            if line.strip(): out.append(json.loads(line))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--set-dir',required=True);a=p.parse_args();d=Path(a.set_dir)
    items=read_jsonl(d/'TASK26_A4_FROZEN_ITEMS.jsonl')
    allowed={str(x['question_id']) for x in items if x.get('role') in {'anchor','calibration'}}
    if len(allowed)!=96: raise RuntimeError(f'expected 96 frozen Anchor/Calibration QIDs, got {len(allowed)}')
    source=d/'TASK26_A4_SCORING_LABELS.jsonl'; dest=d/'TASK26_A4_SCORING_AC_LABELS.jsonl'
    selected={}; skipped_lines=0; matched_lines=0
    fd,tmp=tempfile.mkstemp(prefix=dest.name+'.',suffix='.tmp',dir=d); os.close(fd)
    try:
        with source.open(encoding='utf-8',newline='') as f, open(tmp,'w',encoding='utf-8',newline='\n') as out:
            for n,line in enumerate(f,1):
                if not line.strip(): continue
                m=QID_RE.search(line)
                if not m: raise RuntimeError(f'{source}:{n}: question_id key unavailable without parsing row')
                qid=m.group(1)
                if qid not in allowed:
                    skipped_lines+=1
                    continue
                row=json.loads(line); matched_lines+=1
                if str(row.get('question_id'))!=qid: raise RuntimeError('QID regex/JSON mismatch')
                if qid in selected: raise RuntimeError(f'duplicate A/C scoring label: {qid}')
                selected[qid]=row
                out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
            out.flush(); os.fsync(out.fileno())
        if set(selected)!=allowed: raise RuntimeError(f'missing A/C labels: {len(allowed-set(selected))}')
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    meta={'status':'COMPLETE','source':source.name,'output':dest.name,'frozen_anchor_calibration_qids':len(allowed),
          'ac_label_records_written':len(selected),'non_ac_records_skipped_without_json_parse':skipped_lines,
          'evaluation_label_rows_parsed':0,'evaluation_labels_exported':False,
          'selection':'question_id regex prefilter against frozen non-evaluation role manifest; json.loads called only for Anchor/Calibration rows'}
    mpath=d/'TASK26_A4_AC_LABEL_SPLIT_RECORD.json'; t=mpath.with_suffix('.json.tmp')
    t.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8'); os.replace(t,mpath)
    print(json.dumps(meta,ensure_ascii=False))
if __name__=='__main__': main()
