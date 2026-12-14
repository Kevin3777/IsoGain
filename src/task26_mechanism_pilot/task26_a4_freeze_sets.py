#!/usr/bin/env python3
"""Freeze Task26-v3.1 A4 cross-domain Anchor/Calibration/Evaluation roles.

This CPU-only script reads permitted DAPO Train and public MMLU Validation data,
applies the previously frozen exposure exclusions, and writes role assignment
before any new Task26 A4 screening or damage measurement. Gold labels are kept
in a separate scoring file and are not used for role selection.
"""
from __future__ import annotations

import collections
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART = ROOT / 'artifacts/p1b1_v2'
OUT = ART / 'task26_pilot2a_v3/a4/v2_step17_exposed_math'
SEED = 2026120801
MMLU_REV = 'c30699e8356da336a370243923dbaf21066bb9fe'
MATH_SYSTEM = 'Solve the following math problem step by step. Put the final mathematical answer in exactly one \\boxed{...} expression.'
MMLU_LABELS = ['A', 'B', 'C', 'D']
MMLU_DOMAINS = {
    'humanities': ['high_school_european_history','high_school_us_history','high_school_world_history','international_law','jurisprudence','logical_fallacies','moral_disputes','moral_scenarios','philosophy','prehistory','professional_law','world_religions'],
    'social_sciences': ['business_ethics','high_school_geography','high_school_government_and_politics','high_school_macroeconomics','high_school_microeconomics','high_school_psychology','human_sexuality','management','marketing','professional_psychology','public_relations','security_studies','sociology','us_foreign_policy'],
}
MATH_SUBJECTS = {'abstract_algebra','college_mathematics','elementary_mathematics','high_school_mathematics','high_school_statistics','econometrics'}
NON_DOMAIN_SUBJECTS = {'global_facts'}
MANUAL_EXCLUDE = {
 'mmlu-val-college_medicine-0136','mmlu-val-high_school_physics-0527','mmlu-val-medical_genetics-0788','mmlu-val-high_school_chemistry-0337','mmlu-val-electrical_engineering-0214','mmlu-val-high_school_computer_science-0347','mmlu-val-high_school_macroeconomics-0430','mmlu-val-college_physics-0152','mmlu-val-high_school_physics-0521','mmlu-val-college_physics-0158','mmlu-val-high_school_physics-0522','mmlu-val-college_computer_science-0106','mmlu-val-electrical_engineering-0215','mmlu-val-college_computer_science-0111','mmlu-val-machine_learning-0742','mmlu-val-electrical_engineering-0209','mmlu-val-computer_security-0163','mmlu-val-computer_security-0169','mmlu-val-machine_learning-0739','mmlu-val-machine_learning-0747','mmlu-val-electrical_engineering-0217','mmlu-val-high_school_microeconomics-0508','mmlu-val-high_school_macroeconomics-0431'}
CALC_RE = re.compile(r'\b(calculate|calculation|compute|computationally|numerically|arithmetic|probability|percentage|percent of|what percent|ratio|proportion|average|median|standard deviation|solve for|evaluate (?:the )?(?:expression|equation)|simplify (?:the )?(?:expression|equation)|MSE|mean-square error|Rydberg equation|time constant)\b|\b\d+\s*(?:[+*/=]|\*\*)\s*\d+\b|\bf\s*\(\s*\d+\s*\)|\b\d+\s*/\s*\d+\b', re.I)


def norm(s: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s).casefold().replace('\u00a0', ' ')).strip()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def recursive_ids(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in {'question_id','qid'} and isinstance(v, (str,int)):
                out.add(str(v))
            elif k in {'question_ids','qid_list','selected_qids','excluded_qids'} and isinstance(v, list):
                out.update(str(x) for x in v if isinstance(x, (str,int)))
            recursive_ids(v, out)
    elif isinstance(obj, list):
        for x in obj:
            recursive_ids(x, out)


def prompt_content(value: Any) -> str:
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, list):
        return '\n'.join(str(x.get('content','')) for x in value if isinstance(x,dict) and isinstance(x.get('content'),str))
    return value if isinstance(value,str) else ''


def read_jsonl_ids(path: Path, idset: set[str]) -> list[dict]:
    rows=[]
    if not path.exists():
        return rows
    with path.open(encoding='utf-8', newline='') as f:
        for line in f:
            if not line.strip():
                continue
            row=json.loads(line); rows.append(row); recursive_ids(row,idset)
    return rows


def collect_exclusions() -> tuple[set[str], dict[str,int], set[str], dict[str,set[str]]]:
    groups: dict[str,set[str]] = collections.defaultdict(set)
    paths = {
      'task25_frozen_and_prior_exposures': [ART/'task25_pilot1_20261208/TASK25_INDEPENDENT_BATCH_MANIFEST.json'],
      'task19_frozen_batches_and_probes': [ART/'task19/pilot1_p0_20261205/TASK19_FROZEN_BATCH_MANIFEST.json', ART/'task19/pilot1_p0_20261205/manifests/TASK19_REQUESTS_MANIFEST.jsonl', ART/'task19/pilot1_p0_20261205/results/TASK19_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl', ART/'task19/pilot1_p0_20261205/results/B1/TASK19_EVAL_INPUTS_MANIFEST.jsonl', ART/'task19/pilot1_p0_20261205/results/B2/TASK19_EVAL_INPUTS_MANIFEST.jsonl'],
      'task22_exposed_probes': [ART/'task22_measurement_recovery_20261207/results/TASK22_LOCAL_PROBE_FROZEN.jsonl'],
      'task17_train': [ART/'task17/attempt_train_closure_final_20261204/4b/train_sequence.json', ART/'task17/attempt_train_closure_extension_20261204/4b/train_sequence_step21_50.json'],
      'task17_eval': [ART/'task17/attempt_train_closure_final_20261204/4b/request_manifest.json', ART/'task17/attempt_train_closure_final_20261204/8b/train_sequence.json', ART/'task17/attempt_train_closure_final_20261204/8b/request_manifest.json', ART/'task17/attempt_train_closure_final_20261204/4b/learning_manifest.json', ART/'task17/attempt_train_closure_final_20261204/8b/learning_manifest.json', ART/'task17/attempt_train_closure_final_20261204/4b/retained_set_manifest.json', ART/'task17/attempt_train_closure_final_20261204/8b/retained_set_manifest.json', ART/'task17/attempt_train_closure_final_20261204/4b/retained_candidates_manifest.json', ART/'task17/attempt_train_closure_final_20261204/8b/retained_candidates_manifest.json'],
      'task17_protocol_calibration': [ART/'task17/attempt_protocol_calibration_20261204/requests/4b/manifest.json', ART/'task17/attempt_protocol_calibration_20261204/requests/8b/manifest.json'],
      'task16_dev': [ART/'task16_p0/data/prepared/splits/learning_dev.parquet', ART/'task16_p0/data/prepared/splits/retention_dev.parquet'],
      'task23_c_batches': [ART/'task23_learning_gain_calibration_20261207/TASK23_C_BATCH_MANIFEST.json', ART/'task23_learning_gain_calibration_20261207/train_input/manifests/TASK19_REQUESTS_MANIFEST.jsonl'],
      'task24_c_requests': [ART/'task23_learning_gain_calibration_20261207/task24_c_calibration_20261207/eval_input/C1/TASK23_B_MANIFEST.json', ART/'task23_learning_gain_calibration_20261207/task24_c_calibration_20261207/eval_input/C2/TASK23_B_MANIFEST.json', ART/'task23_learning_gain_calibration_20261207/task24_c_calibration_20261207/eval_input/C3/TASK23_B_MANIFEST.json', ART/'task23_learning_gain_calibration_20261207/task24_c_calibration_20261207/eval_input/C4/TASK23_B_MANIFEST.json'],
    }
    for name, ps in paths.items():
        for p in ps:
            if not p.exists():
                continue
            if p.suffix == '.parquet':
                frame=pd.read_parquet(p, columns=['question_id']); groups[name].update(frame.question_id.astype(str))
            elif p.suffix == '.jsonl':
                read_jsonl_ids(p, groups[name])
            else:
                recursive_ids(read_json(p), groups[name])
    # The Task25 manifest freezes the complete previous eligible/excluded sets.
    t25=read_json(ART/'task25_pilot1_20261208/TASK25_INDEPENDENT_BATCH_MANIFEST.json') or {}
    groups['task25_manifest_union'].update(map(str,t25.get('excluded_qids_union_ids',[])))
    groups['task25_selected'].update(map(str,t25.get('selected_qids',[])))
    # Explicitly add all frozen QIDs from the actual P1-P8 batches.
    groups['task25_selected'].update(map(str,t25.get('selected_qids',[])))
    excluded=set().union(*groups.values()) if groups else set()
    counts={k:len(v) for k,v in groups.items()}

    # Legal prior non-math exposure IDs: all Task18 non-math per-question and item records.
    mmlu_exposed=set()
    t18=ART/'task18/nonmath_probe'
    for name in ['TASK18_NONMATH_ITEMS.jsonl','TASK18_NONMATH_PER_QUESTION.jsonl']:
        rows=read_jsonl_ids(t18/name,mmlu_exposed)
        for r in rows:
            if r.get('question_id'): mmlu_exposed.add(str(r['question_id']))
    for name in ['TASK18_NONMATH_MANIFEST.json']:
        obj=read_json(t18/name) or {}
        mmlu_exposed.update(map(str,obj.get('selected_ids',[])))
    # Additional Task18 output tables may use question_id with prior exposed prompts.
    for p in t18.glob('*PER_QUESTION*.jsonl'):
        read_jsonl_ids(p,mmlu_exposed)
    counts['prior_mmlu_exposed_items']=len(mmlu_exposed)
    return excluded, counts, mmlu_exposed, dict(groups)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f'A4 output exists; refusing to refreeze or replace: {OUT}')
    dapo_path=ART/'task16_p0/data/prepared/splits/train.parquet'
    mmlu_path=ART/'task18/nonmath_probe/data/raw/mmlu_all_validation.parquet'
    if not dapo_path.exists() or not mmlu_path.exists():
        raise FileNotFoundError(f'required permitted source missing: {dapo_path} or {mmlu_path}')
    dapo=pd.read_parquet(dapo_path)
    if 'question_id' not in dapo or 'prompt' not in dapo or 'reward_model' not in dapo:
        raise RuntimeError(f'unexpected DAPO fields: {list(dapo.columns)}')
    excluded, exclusion_counts, mmlu_exposed, exclusion_groups=collect_exclusions()
    # A4 math development uses historically exposed Task17 Step1-50 DAPO
    # questions as old-task retention material. It is explicitly not an
    # unseen-training or independent-test set. Exclude every other prior use.
    task17_train_qids=set(exclusion_groups.get('task17_train',set()))
    other_qid_exclusions=set().union(*(v for k,v in exclusion_groups.items() if k!='task17_train'))
    eligible_historical_math=task17_train_qids-other_qid_exclusions
    exposure_step={}
    for seq_path in [ART/'task17/attempt_train_closure_final_20261204/4b/train_sequence.json', ART/'task17/attempt_train_closure_extension_20261204/4b/train_sequence_step21_50.json']:
        seq=read_json(seq_path) or {}
        steps=seq.get('steps',[])
        if not isinstance(steps,list):
            steps=seq.get('steps_manifest',[])
        for entry in steps:
            st=int(entry.get('optimizer_step',-1))
            prompts=entry.get('prompts',[])
            for item in prompts:
                qid=str(item.get('question_id',''))
                if qid: exposure_step.setdefault(qid,[]).append(st)
    dapo_rows=[]
    seen_text={}
    dapo_dupes=0
    for _,r in dapo.iterrows():
        qid=str(r.question_id)
        raw=prompt_content(r.prompt)
        question=raw.split('\n\n',1)[1] if '\n\n' in raw else raw
        nq=norm(question)
        if qid not in eligible_historical_math:
            continue
        if not nq or nq in seen_text:
            dapo_dupes+=1; continue
        seen_text[nq]=qid
        dapo_rows.append({'question_id':qid,'domain':'math_dapo','source_split':'task16_p0_train','source_path':str(dapo_path),'question_text':question,'user_prompt':question,'system_prompt':MATH_SYSTEM,'gold_answer':str(r.reward_model.get('ground_truth','')),'historical_training_steps':sorted(exposure_step.get(qid,[]))})
    dapo_rows.sort(key=lambda x:x['question_id'])
    rng=random.Random(SEED)
    rng.shuffle(dapo_rows)
    math_selected=dapo_rows[:80]

    # Reuse the already frozen Task18 non-STEM validation filtering rules and category frame.
    t18_script=ART/'task18/nonmath_probe/prepare_nonmath_mmlu.py'
    # Filter directly from the exact raw validation artifact; no test split is touched.
    mmlu=pd.read_parquet(mmlu_path)
    required={'question','subject','choices','answer'}
    if not required.issubset(mmlu.columns):
        raise RuntimeError(f'unexpected MMLU columns: {list(mmlu.columns)}')
    t18_items=[]
    for n in ['TASK18_NONMATH_ITEMS.jsonl','TASK18_NONMATH_PER_QUESTION.jsonl']:
        t18_items.extend(read_jsonl_ids(ART/'task18/nonmath_probe'/n,set()))
    exposed_text={norm(str(x.get('question',''))) for x in t18_items if x.get('question')}
    # Reuse Task18's exact, already frozen public/non-sealed overlap-screening
    # function without invoking its writer or changing its selected items.
    import importlib.util
    spec=importlib.util.spec_from_file_location('task18_prepare_nonmath_mmlu', ART/'task18/nonmath_probe/prepare_nonmath_mmlu.py')
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load the established Task18 MMLU screening helper')
    task18=importlib.util.module_from_spec(spec); spec.loader.exec_module(task18)
    reference_texts, reference_counts=task18.load_reference_corpus()
    reference_norms=[x[1] for x in reference_texts]
    valid_subjects=set(sum(MMLU_DOMAINS.values(),[]))
    mmlu_candidates={k:[] for k in MMLU_DOMAINS}
    seen_q={}
    exclude_counts=collections.Counter()
    for idx,row in mmlu.iterrows():
        q=str(row['question']); subject=str(row['subject']); choices=[str(x) for x in row['choices']]
        qid=f'mmlu-val-{subject}-{int(idx):04d}'
        nq=norm(q)
        if subject in MATH_SUBJECTS or subject in NON_DOMAIN_SUBJECTS or subject not in valid_subjects:
            exclude_counts['not_in_predefined_nonmath_domains']+=1; continue
        if CALC_RE.search(q+'\n'+'\n'.join(choices)):
            exclude_counts['calculation_content']+=1; continue
        if qid in MANUAL_EXCLUDE:
            exclude_counts['manual_calculation_exclusion']+=1; continue
        if qid in mmlu_exposed:
            exclude_counts['previous_mmlu_exposure']+=1; continue
        if nq in exposed_text:
            exclude_counts['previous_mmlu_text_exposure']+=1; continue
        # Same exact/substring rule and reference corpus as Task18's frozen
        # legal non-math development set; no fuzzy semantic matching.
        if len(nq)>=40 and any(nq==t or nq in t or t in nq for _,t in reference_texts):
            exclude_counts['task18_reference_corpus_overlap']+=1; continue
        if nq in seen_q:
            prior=seen_q[nq]
            if prior['gold_index']!=int(row['answer']) or prior['choices']!=choices:
                prior['conflict']=True
                exclude_counts['conflicting_duplicate_question_text']+=2
            else:
                exclude_counts['duplicate_question_text']+=1
            continue
        dom=next(k for k,ss in MMLU_DOMAINS.items() if subject in ss)
        rec={'question_id':qid,'domain':dom,'subject':subject,'source_split':'cais_mmlu_all_validation','source_revision':MMLU_REV,'source_path':str(mmlu_path),'question_text':q,'choices':choices,'prompt':f"Question:\n{q}\nA. {choices[0]}\nB. {choices[1]}\nC. {choices[2]}\nD. {choices[3]}\nAnswer:\n",'answer_suffixes':['A\n','B\n','C\n','D\n'],'gold_index':int(row['answer'])}
        seen_q[nq]=rec
        mmlu_candidates[dom].append(rec)
    for domain in mmlu_candidates:
        mmlu_candidates[domain]=[r for r in mmlu_candidates[domain] if not r.get('conflict')]
    # Freeze a broad non-STEM cross-domain sample with an equal 40-question
    # contribution from the already-established Task18 Humanities/Social
    # Sciences frames.
    mmlu_sample=[]
    domain_counts={}
    for di,(domain,rows) in enumerate(sorted(mmlu_candidates.items())):
        rows.sort(key=lambda x:x['question_id'])
        random.Random(SEED+100+di).shuffle(rows)
        take=min(40,len(rows)); domain_counts[domain]={'eligible':len(rows),'selected':take}
        mmlu_sample.extend(rows[:take])
    random.Random(SEED+500).shuffle(mmlu_sample)
    # Preserve a fixed role composition (32/16/32) if a domain has sufficient candidates.
    all_items=[]
    for task,rows in [('math',math_selected),('nonmath',mmlu_sample)]:
        if len(rows)<80:
            raise RuntimeError(f'{task} has only {len(rows)} eligible candidates for fixed 32/16/32 split')
        for i,row in enumerate(rows):
            role='anchor' if i<32 else ('calibration' if i<48 else 'evaluation')
            rr={k:v for k,v in row.items() if k not in {'gold_answer','gold_index'}}
            rr.update({'task':task,'role':role,'selection_seed':SEED,'selection_order':i})
            all_items.append(rr)
    label_rows=[]
    for rows,field in [(math_selected,'gold_answer'),(mmlu_sample,'gold_index')]:
        for row in rows:
            label_rows.append({'question_id':row['question_id'],'task':'math' if field=='gold_answer' else 'nonmath','gold_field':field,'gold_value':row[field]})

    # These split assignments become immutable. Anchor-only screening is a later
    # step; Calibration/Evaluation questions are never replaced based on scores.
    OUT.mkdir(parents=True,exist_ok=False)
    sets_path=OUT/'TASK26_A4_FROZEN_SETS.json'
    items_path=OUT/'TASK26_A4_FROZEN_ITEMS.jsonl'
    labels_path=OUT/'TASK26_A4_SCORING_LABELS.jsonl'
    manifest={
      'status':'FROZEN_BEFORE_A4_ANCHOR_SCREENING_OR_ANY_A_B_DAMAGE_MEASUREMENT',
      'task':'Task26-v3.1 A4 cross-domain development sets',
      'selection_seed':SEED,'selection_rule':'Math: seeded shuffle of DAPO Train QIDs exposed in Task17 4B Step1-50, excluding every other prior training/evaluation/probe exposure. MMLU: 40 seeded items from each established Task18 Humanities and Social Sciences non-STEM frame, followed by a seeded shuffle. Roles assigned by frozen order: first 32 Anchor, next 16 Calibration, final 32 Evaluation.',
      'supersedes':'../TASK26_A4_FROZEN_SETS.json, frozen before any screening or damage measurement; superseded solely to comply with the A4 rule prioritizing historically exposed old math questions. No outcome values were used in this correction.',
      'role_counts_per_domain':{'anchor':32,'calibration':16,'evaluation':32},
      'math_source':{'path':str(dapo_path),'split':'train','rows':len(dapo),'eligible_after_exclusions':len(dapo_rows),'historically_exposed_qids_in_T17_1_50':len(task17_train_qids),'selected':len(math_selected),'historical_training_steps_recorded_per_item':True,'interpretation':'historically exposed Task17 DAPO questions for old-task development; not training-unseen and not an independent test set','prompt':'Task25 C2 system plus raw DAPO question; gold kept in separate scorer label file','strict_reward':'existing Task25 semantic boxed binary verifier; report response log-likelihood separately from reward'},
      'nonmath_source':{'repo':'cais/mmlu','revision':MMLU_REV,'split':'all/validation only','path':str(mmlu_path),'raw_rows':len(mmlu),'license':'MIT','sealed_test_accessed':False,'eligible_after_frozen_filters':{k:len(v) for k,v in mmlu_candidates.items()},'selected_per_domain':domain_counts,'reference_corpus_counts':reference_counts,'prompt':'Task18 verified actual-newline Question/choices/Answer template','suffix_scoring':'conditional sequence log-likelihood for A\\n/B\\n/C\\n/D\\n, then normalized over the four options; same NLL for gradient and collateral'},
      'exclusions':{'task_qid_exclusions':exclusion_counts,'prior_mmlu_exposed_qids':len(mmlu_exposed),'mmlu_content_filters':dict(exclude_counts),'dapotrain_exact_text_duplicates_skipped':dapo_dupes,'sources_excluded':['Task19 B1/B2 and probes','Task22 exposed probes','Task23 C1-C4','Task24 C1-C4','Task25 P1-P8 and prior exposures','Task16 Learning/Retention Dev','Task17 evaluation sets','Task18 prior MMLU exposure','exact/normalized text overlaps where available'],'independent_test_task12_lockbox':'not accessed'},
      'items_file':str(items_path),'labels_file_separate_do_not_use_for_predictor_construction':str(labels_path),
      'prediction_isolation':'Predictor construction, feature scale, model calibration, and hyperparameter selection use Anchor/Calibration only. No Evaluation gradients or A/B damage enter predictors or tuning. Evaluation labels are joined only after predictor freeze for final held-out scoring.',
      'missing_data_policy':'No role reassignment based on Step20 score or damage. If Anchor mastery/probe availability is insufficient, report NA and reason.'
    }
    sets_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with items_path.open('w',encoding='utf-8',newline='\n') as f:
        for x in all_items: f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    with labels_path.open('w',encoding='utf-8',newline='\n') as f:
        for x in label_rows: f.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
    print(json.dumps({'status':manifest['status'],'math':{'selected':len(math_selected),'historical_exposed_pool':len(task17_train_qids),'eligible_after_other_exclusions':len(dapo_rows),'dapo_total':len(dapo),'role_counts':dict(collections.Counter(x['role'] for x in all_items if x['task']=='math'))},'nonmath':{'selected':len(mmlu_sample),'role_counts':dict(collections.Counter(x['role'] for x in all_items if x['task']=='nonmath')),'per_domain':domain_counts,'eligible_by_domain':{k:len(v) for k,v in mmlu_candidates.items()}},'prior_mmlu_exposed':len(mmlu_exposed),'excluded_dapo_qids':len(excluded),'output':str(OUT)},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
