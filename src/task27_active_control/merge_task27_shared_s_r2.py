#!/usr/bin/env python3
"""Single-pass exact FP64 accumulation of batch-specific S active means."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
SCRIPT_DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(SCRIPT_DIR))
import task27_batch_s_anchor_gradients_r1 as base


def main():
    started=time.perf_counter()
    probes=base.read_jsonl(base.S_PROBES)
    qids=[str(x['question_id']) for x in probes]
    if len(qids)!=19 or len(set(qids))!=19:
        raise RuntimeError('fixed S probe coverage is not 19 unique question IDs')
    scalars=[]
    byq={}
    for q in qids:
        p=base.scalar_path(q)
        if not p.is_file(): raise FileNotFoundError(p)
        row=base.read_json(p)
        if str(row.get('question_id'))!=q or row.get('question_role')!='S':
            raise RuntimeError(f'invalid S scalar row for {q}')
        if bool(row.get('target_rows_opened')) or row.get('target_labels_read') is not False:
            raise RuntimeError(f'target access flag invalid in S scalar row {q}')
        if set(row.get('batch_predictions',{}))!={f'P{i}' for i in range(2,9)}:
            raise RuntimeError(f'batch scalar coverage incomplete for {q}')
        byq[q]=row
        gp=base.probe_path(q)
        if not gp.is_file() or gp.stat().st_size!=base.EXPECTED_BYTES:
            raise RuntimeError(f'gradient missing or wrong byte count: {gp}')
    batch_ids=[f'P{i}' for i in range(2,9)]
    active={b:[bool(byq[q]['batch_predictions'][b]['predicted_active']) for q in qids] for b in batch_ids}
    missing=[]
    for b in batch_ids:
        dst=base.TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32'
        mp=dst.with_suffix('.f32.meta.json')
        valid=False
        if dst.is_file() and dst.stat().st_size==base.EXPECTED_BYTES and mp.is_file():
            meta=base.read_json(mp)
            expected_active=[q for q,a in zip(qids,active[b]) if a]
            valid=(meta.get('status')=='COMPLETE' and meta.get('source_version')==base.SOURCE_VERSION and
                   meta.get('batch_id')==b and meta.get('S_question_ids')==qids and
                   meta.get('active_question_ids')==expected_active and meta.get('denominator')==19)
        if not valid: missing.append(b)
    if not missing:
        print(json.dumps({'status':'ALL_BATCH_ACTIVE_MEANS_ALREADY_VALID','batches':batch_ids,'elapsed_seconds':time.perf_counter()-started}),flush=True)
        return
    maps={q:np.memmap(base.probe_path(q),dtype=np.float32,mode='r',shape=(base.N_PARAM,)) for q in qids}
    chunk=1_000_000
    handles={}
    tmp_paths={}
    try:
        for b in missing:
            dst=base.TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32'
            dst.parent.mkdir(parents=True,exist_ok=True)
            tmp=dst.with_name(dst.name+f'.tmp-r2-{os.getpid()}')
            tmp_paths[b]=tmp
            handles[b]=tmp.open('wb')
        for st in range(0,base.N_PARAM,chunk):
            en=min(base.N_PARAM,st+chunk)
            acc=np.zeros((len(missing),en-st),dtype=np.float64)
            for qi,q in enumerate(qids):
                needed=[bi for bi,b in enumerate(missing) if active[b][qi]]
                if not needed: continue
                contribution=np.asarray(maps[q][st:en],dtype=np.float64)/19.0
                for bi in needed:
                    acc[bi]+=contribution
            for bi,b in enumerate(missing):
                np.asarray(acc[bi],dtype=np.float32).tofile(handles[b])
            if ((st//chunk)+1)%128==0:
                print(json.dumps({'event':'MERGE_PROGRESS','elements_done':en,'elements_total':base.N_PARAM,'batches':missing}),flush=True)
        for f in handles.values():
            f.flush(); os.fsync(f.fileno()); f.close()
        handles.clear()
        elapsed=time.perf_counter()-started
        for b in missing:
            dst=base.TASK27/'phase0'/b/'frozen_inputs'/f'hbar_Splus_{b}.f32'
            tmp=tmp_paths[b]
            if tmp.stat().st_size!=base.EXPECTED_BYTES: raise RuntimeError(f'{b}: output byte mismatch {tmp.stat().st_size}')
            os.replace(tmp,dst)
            active_ids=[q for q,a in zip(qids,active[b]) if a]
            meta={'status':'COMPLETE','source_version':base.SOURCE_VERSION,'batch_id':b,'mean_gradient_path':str(dst),
                  'checkpoint':str(base.STEP20),'temperature':0.6,
                  'loss':'Task26 FP32 fixed-response token-mean NLL with logits/0.6, FP64 reduction',
                  'active_set_definition':'active_q_b = 1[h_q^T u0_b > 0], where u0_b is that batch Task25 baseline01 Step20->Step21 update vector',
                  'denominator':19,'S_question_ids':qids,'active_question_ids':active_ids,'active_count':len(active_ids),
                  'gradient_aggregation':'sequential FP64 accumulation of grad_q/19 in frozen S question order; cast once to FP32',
                  'merge_implementation':'single-pass q-major tiled aggregation across all missing batches',
                  'target_rows_opened':False,'target_labels_read':False,'sealed_data_accessed':False,
                  'merge_elapsed_seconds':elapsed}
            base.atomic_json(dst.with_suffix('.f32.meta.json'),meta)
            summary={'status':'COMPLETE','source_version':base.SOURCE_VERSION,'batch_id':b,'checkpoint':str(base.STEP20),
                     'global_anchor_count':19,'question_ids':qids,'active_question_ids':active_ids,'active_count':len(active_ids),
                     'active_set_definition':meta['active_set_definition'],'mean_gradient_path':str(dst),
                     'mean_gradient_denominator':19,'gradient_source_dir':str(base.GRAD_DIR),
                     'gradient_parameters_fp32':True,'nll_gradient_precision':'FP32 weights/logits, logits divided by 0.6, FP64 token-mean loss reduction; gradient persisted FP32',
                     'aggregation_precision':'per-anchor contributions accumulated sequentially in FP64 as grad_q/19 in frozen S question order, cast once to FP32',
                     'target_rows_opened':False,'target_labels_read':False,'sealed_data_accessed':False,
                     'merge_elapsed_seconds':elapsed}
            base.atomic_json(base.TASK27/'phase0'/b/'frozen_inputs'/f'TASK27_{b}_S_ACTIVE_SET.json',summary)
            print(json.dumps({'event':'BATCH_ACTIVE_MEAN_COMPLETE','batch_id':b,'active_count':len(active_ids),'bytes':dst.stat().st_size,'elapsed_seconds':elapsed}),flush=True)
        print(json.dumps({'status':'COMPLETE','missing_batches':missing,'elapsed_seconds':time.perf_counter()-started,'target_opened':False}),flush=True)
    finally:
        for f in handles.values():
            try:f.close()
            except Exception:pass
        for mm in maps.values():
            try:mm._mmap.close()
            except Exception:pass

if __name__=='__main__':main()