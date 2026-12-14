#!/usr/bin/env python3
"""Build a source-and-raw-data-only final Task27 P1 review package on HPC."""
from __future__ import annotations
import csv, json, os, shutil, subprocess, sys, zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART = ROOT / 'artifacts/p1b1_v2'
T27 = ART / 'task27_active_control'
T25 = ART / 'task25_pilot1_20261208'
BUILD = T27 / 'review_package_build_final_20261211_r2'
STAGE = BUILD / 'TASK27_PHASE0_AND_P1_REVIEW'
ZIP = BUILD / 'TASK27_PHASE0_AND_P1_REVIEW.zip'
JOBS = [1069954,1070111,1070127,1070227,1069836,1069908,1071745,
        1076825,1076826,1076827,1076828,1076829,1076952,1076953,1076954,
        1077228,1077256,1077281,1077303]
FORBIDDEN_SUFFIXES = {'.f32','.pt','.safetensors','.bin','.pth','.ckpt'}
missing = []
copied = []

if BUILD.exists() or ZIP.exists():
    raise SystemExit(f'refusing to overwrite an existing final build: {BUILD}')
STAGE.mkdir(parents=True)

def copy_file(src: Path, rel: str | None = None):
    src = Path(src)
    if not src.is_file():
        missing.append(str(src))
        return
    if src.suffix.lower() in FORBIDDEN_SUFFIXES:
        return
    relpath = Path(rel) if rel else Path(src.name)
    dst = STAGE / relpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(dst)

def copy_tree_allowlisted(root: Path, dest: str, suffixes: set[str] | None = None):
    root = Path(root)
    if not root.is_dir():
        missing.append(str(root))
        return
    for p in root.rglob('*'):
        if not p.is_file():
            continue
        if any(part.startswith('checkpoint-') for part in p.parts):
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            continue
        if suffixes and p.suffix.lower() not in suffixes:
            continue
        copy_file(p, (Path(dest) / p.relative_to(root)))

# Formal protocol and actual deployed solver/worker sources.
for rel in [
    'TASK27_FORMAL_EXECUTION_PROTOCOL.md',
    'protocols/TASK27_R1_0_FORMAL_EXECUTION_PLAN.md',
    'solver/task27_formal_solver.py','solver/task27_isogain_interface.py',
    'solver/test_task27_formal_solver.py','solver/test_task27_interface.py',
    'solver/TASK27_MATH_AND_INTERFACE.md',
    'scripts/task27_train_worker.py','scripts/task27_p1_freeze_assets.py',
    'scripts/task27_prepare_s_probes.py','scripts/task27_prepare_t_probes_r1.py',
    'scripts/compute_task27_p1_directions.py','scripts/merge_task27_anchor_shards.py',
    'scripts/task27_p1_anchor_gradients_sharded.py',
    'scripts/task27_p1_anchor_gradient_shard_r2.sbatch',
    'scripts/task27_p1_a0.sbatch','scripts/task27_p1_a0_debug.sbatch',
    'scripts/task27_p1_a0_exact_eval.py','scripts/task27_p1_a0_exact_eval.sbatch',
    'scripts/task27_p1_a0_vector_alignment.py','scripts/task27_p1_a0_vector_alignment.sbatch',
    'scripts/task27_p1_a0_per_question_alignment.py',
    'scripts/task27_p1_s_actual_active_mask.py','scripts/task27_p1_s_actual_active_mask.sbatch',
    'scripts/task27_p1_intervention_arm_debug.sbatch',
    'scripts/task27_p1_intervention_arm_debug_r2.sbatch',
    'scripts/task27_p1_a1a2a3_eval_recovery.sbatch',
    'scripts/task27_p1_a1a2_eval_recovery.sbatch',
    'scripts/task27_p1_exact_gain_eval_r1.py',
    'scripts/task27_p1_st_eval_r1.py','scripts/task27_p1_st_eval_debug.sbatch',
    'scripts/task27_p1_st_eval_r2.py','scripts/task27_p1_st_eval_debug_r2.sbatch',
    'scripts/task27_p1_st_eval_r3.py','scripts/task27_p1_st_eval_debug_r3.sbatch',
]:
    copy_file(T27 / rel, 'actual_hpc/' + rel)

# Reused, actually imported FP32 probability helpers.
copy_file(T25 / 'scripts/task25_exact_gain_eval.py',
          'dependencies/task25_pilot1_20261208/scripts/task25_exact_gain_eval.py')
copy_file(T25 / 'scripts/task25_p1_sensitivity_v3.py',
          'dependencies/task25_pilot1_20261208/scripts/task25_p1_sensitivity_v3.py')
copy_file(ART / 'task19/pilot1_p0_20261205/scripts/task19_fp32_eval.py',
          'dependencies/task19/pilot1_p0_20261205/scripts/task19_fp32_eval.py')

# Frozen identities, train-only rollouts, branch/direction assets and radius decision.
for rel in [
    'manifests/TASK27_P1_FROZEN_ASSETS.json',
    'manifests/TASK27_P1_CPU_FREEZE_REPORT.md',
    'manifests/P1_CANDIDATE_PAIRS.jsonl',
    'manifests/P1_A0_BRANCH_PLAN.jsonl',
    'manifests/TASK27_JOB_LEDGER.csv',
    'phase0/P1/TASK27_P1_ANCHOR_FIXED_PROBES_S.jsonl',
    'phase0/P1/TASK27_P1_S_PROBE_SELECTION.json',
    'phase0/P1/TASK27_P1_TARGET_FIXED_PROBES_T.jsonl',
    'phase0/P1/TASK27_P1_T_PROBE_SELECTION.json',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_CANDIDATE_PAIRS_FROZEN.jsonl',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_CONSTRAINT_MATRIX_A.csv',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_PAIR_INCIDENCE_MATRIX_H.csv',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_DIRECTION_COEFFICIENTS.csv',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_DIRECTIONS_WORKER_SUMMARY.json',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_FROZEN_DIRECTIONS.json',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_FROZEN_BRANCH_PLAN.jsonl',
    'phase0/P1/directions_coefficients_v1/TASK27_P1_FINAL_RADIUS_DECISION.json',
    'phase0/P1/directions_coefficients_v1/c_A2_by_pair.json',
    'phase0/P1/directions_coefficients_v1/c_A3_by_pair.json',
    'phase0/P1/directions_coefficients_v1/c_A4_by_pair.json',
    'phase0/P1/directions_coefficients_v1/c_A5_by_pair.json',
    'phase0/P1/TASK27_P1_S_A0_ACTUAL_ACTIVE_SET.jsonl',
]:
    copy_file(T27 / rel, 'actual_hpc/' + rel)
copy_tree_allowlisted(T27 / 'phase0/P1/anchor_gradients/actual_a0_active_mask',
                      'actual_hpc/phase0/P1/anchor_gradients/actual_a0_active_mask',
                      {'.json','.jsonl'})
copy_tree_allowlisted(T27 / 'phase0/P1/anchor_gradients/debug_shards_r2',
                      'actual_hpc/phase0/P1/anchor_gradients/debug_shards_r2',
                      {'.json','.jsonl','.txt'})

# Frozen Task25 training input and reference token logprobs required to replay the exact DAPO calculation.
for rel in [
    'rollouts/P1/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl',
    'manifests/TASK25_REQUESTS_MANIFEST.jsonl',
    'updates/P1/exact_tokens/step20.tokens.jsonl',
    'updates/P1/exact_tokens/step20.tokens.summary.json',
    'updates/P1/TASK25_P1_EXACT_GAIN.csv',
    'updates/P1/TASK25_P1_PER_QUESTION_EXACT_GAIN.csv',
]:
    copy_file(T25 / rel, 'actual_hpc/task25_reference/' + rel)

# A0 and all five arms: raw exact-token likelihoods, gains, per-question values,
# actual optimizer/coverage/loss traces; no checkpoint or full model vectors.
arms = [('A0', T27 / 'updates/P1_debug_a0')]
arms += [(f'A{i}', T27 / f'updates/P1_debug_interventions_A{i}') for i in range(1,6)]
for arm, base in arms:
    dest = Path('actual_hpc/updates') / arm
    for name in [
        f'TASK27_P1_{arm}_EXACT_GAIN.json',
        f'TASK27_P1_{arm}_EXACT_GAIN.csv',
        f'TASK27_P1_{arm}_PER_QUESTION_EXACT_GAIN.csv',
        'TASK27_P1_A0_PER_QUESTION_ALIGNMENT.json' if arm == 'A0' else '',
        'TASK27_P1_A0_VECTOR_ALIGNMENT.json' if arm == 'A0' else '',
        'TASK27_P1_A0_EXACT_GAIN.json' if arm == 'A0' else '',
        'TASK27_P1_A0_EXACT_GAIN.csv' if arm == 'A0' else '',
    ]:
        if name:
            copy_file(base / name, (dest / name).as_posix())
    copy_tree_allowlisted(base / 'exact_tokens', (dest / 'exact_tokens').as_posix(), {'.json','.jsonl'})
    branch = base / 'branches' / f'P1-{arm}'
    for name in ['branch_train_result.json','branch_train_step_metrics.json',
                 'frozen_rollout_coverage.json','task22_actual_loss_coverage.json',
                 'task22_microsteps.jsonl','TASK27_BRANCH_PROGRESS.json']:
        copy_file(branch / name, (dest / 'branches' / f'P1-{arm}' / name).as_posix())
    copy_file(base / 'rollout_coverage' / f'P1-{arm}.generation_1.json',
              (dest / 'rollout_coverage' / f'P1-{arm}.generation_1.json').as_posix())

# S/T evaluation: include fixed inputs and per-question raw outputs only after radius freeze.
copy_tree_allowlisted(T27 / 'evaluation/P1_S_T_final_radius_v1',
                      'actual_hpc/evaluation/P1_S_T_final_radius_v1',
                      {'.json','.jsonl','.csv'})

# Task27 logs only. Include failed starts and corrected attempts, preserving history.
logs = T27 / 'logs'
if logs.is_dir():
    for p in sorted(logs.glob('*')):
        if p.is_file() and p.name.startswith('t27-p1-'):
            copy_file(p, Path('actual_hpc/logs') / p.name)

# Capture saved Slurm scripts and state snapshots; leave unrelated Task30 untouched.
slurm_dir = STAGE / 'slurm'
slurm_dir.mkdir(parents=True, exist_ok=True)
status = []
for job in JOBS:
    dest = slurm_dir / f'job_{job}.sbatch'
    p = subprocess.run(['scontrol','write','batch_script',str(job),str(dest)],
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
    if p.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        if dest.exists(): dest.unlink()
        status.append({'job_id':job,'batch_script':'UNAVAILABLE','message':p.stdout.strip()})
    else:
        status.append({'job_id':job,'batch_script':dest.name,'bytes':dest.stat().st_size})
def capture(args):
    p = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
    return p.stdout
(slurm_dir / 'squeue_task27_jobs.txt').write_text(
    capture(['squeue','-j',','.join(map(str,JOBS+[1068919])),'-o','%.18i %.24j %.12P %.12T %.10M %.10l %R'])+'\n',
    encoding='utf-8')
(slurm_dir / 'sacct_task27_jobs.psv').write_text(
    capture(['sacct','-X','-j',','.join(map(str,JOBS+[1068919])),'--format=JobID,JobName%24,Partition,State,Elapsed,Timelimit,ExitCode,Start,End','-P'])+'\n',
    encoding='utf-8')
(slurm_dir / 'batch_script_capture_status.json').write_text(
    json.dumps(status,indent=2)+'\n',encoding='utf-8')

# Compact raw gate ledger and status summary.
gate_rows=[]
for arm in ['A1','A2','A3','A4','A5']:
    p=T27/f'updates/P1_debug_interventions_{arm}/TASK27_P1_{arm}_EXACT_GAIN.json'
    d=json.loads(p.read_text(encoding='utf-8'))
    gate_rows.append({'batch_id':'P1','arm_id':arm,'batch_gain':d['batch_gain'],
                      'focal_gain_global_normalizer':d['focal_gain_global_normalizer'],
                      'batch_relative_gap_vs_a0':d['batch_relative_gap_vs_a0'],
                      'focal_relative_gap_vs_a0':d['focal_relative_gap_vs_a0'],
                      'main_1pct_gate_pass':d['main_1pct_gate_pass'],
                      'sensitivity_0_5pct_gate_pass':d['sensitivity_0_5pct_gate_pass']})
with (STAGE/'actual_hpc/TASK27_P1_FINAL_GATE_LEDGER.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(gate_rows[0]))
    w.writeheader(); w.writerows(gate_rows)
radius=json.loads((T27/'phase0/P1/directions_coefficients_v1/TASK27_P1_FINAL_RADIUS_DECISION.json').read_text(encoding='utf-8'))
eval_summary=T27/'evaluation/P1_S_T_final_radius_v1/TASK27_P1_S_T_EVAL_SUMMARY.json'
if not eval_summary.is_file():
    raise SystemExit('S/T evaluation summary missing; do not build incomplete final package')
status_summary={
    'created_at':datetime.now().astimezone().isoformat(),
    'final_radius_decision':radius['decision'],
    'final_common_radius':radius['final_common_radius'],
    'all_five_main_gates_pass':all(x['main_1pct_gate_pass'] for x in gate_rows),
    'all_five_0_5pct_sensitivity_gates_pass':all(x['sensitivity_0_5pct_gate_pass'] for x in gate_rows),
    's_t_evaluation':json.loads(eval_summary.read_text(encoding='utf-8')),
    'task30_job_1068919':'preserved; not included in Task27 computation/package beyond status note',
    'job_batch_script_capture':status,
}
(STAGE/'actual_hpc/TASK27_P1_FINAL_EXECUTION_STATUS.json').write_text(
    json.dumps(status_summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

# Environment provenance from the actual project Python, without loading model weights.
ENV=ART/'task16_p1_direct_grpo/env/bin/python'
real_env=subprocess.run(['readlink','-f',str(ENV)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10).stdout.strip()
site_roots=[ENV.parent.parent/'lib/python3.12/site-packages',Path(real_env).parent.parent/'lib/python3.12/site-packages']
lines=[f'project_python={ENV}',f'resolved_python={real_env}',f'Python package metadata read directly; heavy framework imports skipped during package build.']
for pkg in ['torch','transformers','accelerate','trl']:
    found=[]
    for root in site_roots:
        for meta in root.glob(f'{pkg}-*.dist-info/METADATA'):
            vals={}
            for line in meta.read_text(encoding='utf-8',errors='replace').splitlines()[:20]:
                if line.startswith(('Name: ','Version: ')):
                    k,v=line.split(': ',1); vals[k]=v
            found.append(f"{vals.get('Name',pkg)}=={vals.get('Version','unknown')} ({meta.parent})")
    lines.extend(found or [f'{pkg}=NOT_FOUND_IN_SITE_PACKAGE_METADATA'])
(STAGE/'actual_hpc/environment_versions.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')

readme=f'''Task27 Phase0 + P1 raw review package
Created: {datetime.now().astimezone().isoformat()}

This is an engineering/data handoff for independent scientific audit. It contains the actual deployed protocol, worker/evaluator sources, frozen P1 direction/weight/radius assets, raw A0 and A1-A5 finite-step gain inputs/results, per-question S/T FP32 fixed-response NLL, logs and Slurm records.

Frozen decision: {radius['decision']}; common radius multiplier 1.0; radius {radius['final_common_radius']}.
S/T evaluation was started only after all five arms passed the frozen Batch and Focal 1% gates. T inputs are present only as fixed-response evaluation probes/results; no T data entered direction, gradient, active-set, solver, or radius selection.

A1-A3 first Slurm attempts exited FAILED after the real update because a shell post-check looked in the wrong vector directory. Their valid Step21 updates were retained, exact-gain evaluation was recovered in Job 1076952, and no training updates were repeated. A4/A5 completed normally. S/T evaluation attempts 1077228/1077256 failed before model evaluation / after four atomically saved Step20 S rows respectively; the r3 job resumed by skipping saved rows. See actual logs and per-row files.

No model checkpoint/weights, AdamW state tensors, full gradient/update vectors, optimizer probe tensors, or sealed data are included. Task30 job 1068919 was left untouched.
'''
(STAGE/'README.md').write_text(readme,encoding='utf-8')

# Inventory, with byte sizes.
files=sorted(p for p in STAGE.rglob('*') if p.is_file())
with (STAGE/'PACKAGE_FILE_INVENTORY.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f); w.writerow(['path','bytes'])
    for p in files: w.writerow([p.relative_to(STAGE).as_posix(),p.stat().st_size])

if not radius.get('decision')=='PASS_ORIGINAL_RADIUS' or not all(x['main_1pct_gate_pass'] for x in gate_rows):
    raise SystemExit('final-radius gate ledger invalid')
if json.loads(eval_summary.read_text(encoding='utf-8')).get('status')!='COMPLETE':
    raise SystemExit('S/T evaluation incomplete')

with zipfile.ZipFile(ZIP,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(p for p in STAGE.rglob('*') if p.is_file()):
        z.write(p,p.relative_to(STAGE.parent).as_posix())
with zipfile.ZipFile(ZIP) as z:
    bad=z.testzip()
    names=z.namelist()
    forbidden=[n for n in names if Path(n).suffix.lower() in FORBIDDEN_SUFFIXES or '/checkpoint-' in n]
    if bad or forbidden:
        raise RuntimeError(f'zip integrity={bad}; forbidden entries={forbidden[:10]}')
print(json.dumps({'zip':str(ZIP),'files':len(names),'bytes':ZIP.stat().st_size,
                  'copied_files':len(copied),'missing_optional':missing,
                  'zip_integrity':'PASS','forbidden_entries':forbidden},indent=2))