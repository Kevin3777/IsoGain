#!/usr/bin/env python3
from __future__ import annotations
import argparse, collections, copy, json, math, os, pathlib, random, sys, time
from torch.distributed.elastic.multiprocessing.errors import record

ROOT=pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
TASK=ROOT/"artifacts/p1b1_v2/task25_pilot1_20261208"
TASK27=ROOT/"artifacts/p1b1_v2/task27_active_control"
RECOVERY=TASK27/"run"
BATCH_OUT=pathlib.Path(os.environ.get("TASK27_BATCH_OUTPUT",str(TASK27/"updates/P1")))
T17=ROOT/"artifacts/p1b1_v2/task17/attempt_train_closure_final_20261204"
T18=ROOT/"artifacts/p1b1_v2/task18/t50_step21_50_retry2_20261205"
STEP20=pathlib.Path(os.environ.get("TASK27_STEP20_CHECKPOINT",str(T17/"4b/training/trainer/checkpoint-20")))
RESTORE_CHECKPOINT=pathlib.Path(os.environ.get("TASK27_RESTORE_CHECKPOINT",str(STEP20)))
BRANCH_PLAN_PATH=pathlib.Path(os.environ.get("TASK27_BRANCH_PLAN",str(TASK27/"manifests/TASK27_P1_BRANCH_PLAN.jsonl")))
BASE=pathlib.Path(os.environ.get("TASK27_BASE_MODEL",str(ROOT/"models/Qwen3-4B-Base")))
FROZEN_ROLLOUTS_PATH=pathlib.Path(os.environ.get("TASK27_FROZEN_ROLLOUTS",str(TASK/"rollouts/TASK25_FROZEN_ROLLOUTS_WITH_ADVANTAGES.jsonl")))
REQUEST_MANIFEST_PATH=pathlib.Path(os.environ.get("TASK27_REQUEST_MANIFEST",str(TASK/"manifests/TASK25_REQUESTS_MANIFEST.jsonl")))
BATCH_INPUTS_PATH=pathlib.Path(os.environ.get("TASK27_BATCH_INPUTS", "")) if os.environ.get("TASK27_BATCH_INPUTS") else None
EXPECTED_BATCH=os.environ.get("TASK27_BATCH_ID")
ACCEL_YAML=ROOT/"artifacts/p1b1_v2/task17/configs/accelerate_fsdp_2h100.yaml"
sys.path[:0]=[str(ROOT/"artifacts/p1b1_v2/task16_p0_2/scripts"),
              str(ROOT/"artifacts/p1b1_v2/task16_p1_direct_grpo/scripts"),str(T18/"scripts")]

def readj(p):
    with pathlib.Path(p).open("r",encoding="utf-8",newline="") as f:
        return [json.loads(x) for x in f if x.strip()]
def writej(p,x):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=str)+"\n",encoding="utf-8");os.replace(t,p)
def event(name,**kw): print(json.dumps({"event":name,"unix_time":time.time(),**kw},ensure_ascii=False,default=str),flush=True)
def optbase(opt): return opt.optimizer if hasattr(opt,"optimizer") else opt
def stepval(x): return int(x.item()) if hasattr(x,"item") else int(x)

def static_preflight():
    import torch
    from transformers import AutoConfig,AutoTokenizer
    import task18_4b_step21_50 as t18
    from task16_p1_runner import load_grpo_trainer_without_vllm
    if torch.cuda.is_available(): raise RuntimeError("static preflight must not allocate CUDA")
    for p in (STEP20,BASE,ACCEL_YAML):
        if not p.exists(): raise FileNotFoundError(p)
    st=json.loads((STEP20/"trainer_state.json").read_text(encoding="utf-8"))
    ck=t18.has_full_checkpoint(STEP20)
    keys=("checkpoint_exists","trainer_state","optimizer_state","scheduler_state","rng_state","model_weight")
    if int(st.get("global_step",-1))!=20 or not all(ck[k] for k in keys): raise RuntimeError(f"Step20 full checkpoint gate failed: {st.get('global_step')} {ck}")
    cfg=AutoConfig.from_pretrained(str(BASE),local_files_only=True)
    AutoTokenizer.from_pretrained(str(STEP20),local_files_only=True,use_fast=True)
    if 1024+2048>cfg.max_position_embeddings: raise RuntimeError("context exceeds limit")
    trainer,_=load_grpo_trainer_without_vllm()
    if not callable(trainer): raise RuntimeError("Transformers-only GRPO import failed")
    p=t18.preflight("4b",emulate_distributed_world=True)
    req=[x for x in readj(REQUEST_MANIFEST_PATH) if x.get("role")=="onpolicy_batch" and
         (EXPECTED_BATCH is None or str(x.get("batch_id"))==EXPECTED_BATCH)]
    if len(req)!=32 or len({str(x.get("question_id")) for x in req})!=32 or any(not x.get("gold_answer_reward_only") for x in req):
        raise RuntimeError("frozen Train-only prompt/Gold manifest mismatch")
    if BATCH_INPUTS_PATH is not None:
        fi=json.loads(BATCH_INPUTS_PATH.read_text(encoding="utf-8"))
        if fi.get("batch_id")!=EXPECTED_BATCH or str(fi.get("frozen_rollout_path"))!=str(FROZEN_ROLLOUTS_PATH):
            raise RuntimeError("parameterized Task27 batch input/rollout paths disagree")
        if int(fi.get("question_count",-1))!=32 or int(fi.get("rollout_count",-1))!=256:
            raise RuntimeError("parameterized Task27 frozen batch counts differ from the frozen 32x8 protocol")
        t25man=json.loads((TASK/"TASK25_INDEPENDENT_BATCH_MANIFEST.json").read_text(encoding="utf-8"))
        t25batch=next(x for x in t25man["batches"] if x["batch_id"]==EXPECTED_BATCH)
        source_qids=set(map(str,t25batch["question_ids"]))
        source_focal=set(map(str,t25batch["focal_question_ids"]))
        if len(source_qids)!=32 or source_qids!={str(x["question_id"]) for x in req}:
            raise RuntimeError("Task27 Train-only Gold rows differ from the source Task25 Batch manifest")
        if set(map(str,fi.get("focal_question_ids",[])))!=source_focal or len(source_focal)!=16:
            raise RuntimeError("Task27 frozen focal IDs differ from the source Task25 Batch manifest")
    rolls=[x for x in readj(FROZEN_ROLLOUTS_PATH) if x.get("role")=="onpolicy_batch" and
           (EXPECTED_BATCH is None or str(x.get("batch_id"))==EXPECTED_BATCH)]
    roll_ids=[str(x.get("request_id")) for x in rolls]
    byq=collections.defaultdict(list)
    for row in rolls: byq[str(row["question_id"])].append(row)
    request_qids={str(x["question_id"]) for x in req}
    rollout_qids=set(byq)
    if request_qids!=rollout_qids:
        raise RuntimeError(f"Task27 frozen rollout question IDs differ from Train-only Gold manifest: missing={sorted(request_qids-rollout_qids)} extra={sorted(rollout_qids-request_qids)}")
    if len(rolls)!=256 or len(set(roll_ids))!=256 or len(byq)!=32 or any(len(v)!=8 or
       sorted(int(x["rollout_slot"]) for x in v)!=list(range(8)) for v in byq.values()):
        raise RuntimeError("frozen Task27 rollout request/slot manifest mismatch")
    out={"status":"CPU_PREFLIGHT_PASS","batch_id":EXPECTED_BATCH or "P1","frozen_rollout_path":str(FROZEN_ROLLOUTS_PATH),
         "batch_inputs_path":None if BATCH_INPUTS_PATH is None else str(BATCH_INPUTS_PATH),
         "step20_checkpoint":str(STEP20),"checkpoint_components":ck,
         "model":str(BASE),"revision":"906bfd4b4dc7f14ee4320094d8b41684abff8539","world_size":1,
         "global_prompts":32,"rollouts_per_prompt":8,"global_rollouts":256,"microbatch":2,"gradient_accumulation":128,
         "generation_batch_size":256,"steps_per_generation":128,"lr":1e-6,"scheduler":"constant",
         "loss":"TRL 0.26.2 DAPO","weighting":"advantage numerator only; denominator unchanged",
         "frozen_question_count":len(req),"frozen_rollout_count":len(rolls),
         "trl_preflight":p,"sealed_data_accessed":False}
    writej(RECOVERY/"results/TASK27_BRANCH_CPU_PREFLIGHT.json",out);print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)

@record
def main():
    import torch, torch.distributed as dist
    from datasets import Dataset
    from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer,TrainerCallback
    import task18_4b_step21_50 as t18
    from task16_p1_runner import load_grpo_trainer_without_vllm
    from dapo_math_reward_p0_2 import diagnostics,extract_last_boxed
    from task16_p1_runner import reward_text
    parser=argparse.ArgumentParser();parser.add_argument("--branch-id");parser.add_argument("--branch-sequence",nargs="+");parser.add_argument("--paired-branch-sequence",action="store_true");parser.add_argument("--static-preflight",action="store_true")
    cli=parser.parse_args()
    if cli.static_preflight: static_preflight();return
    selections=sum(bool(x) for x in (cli.branch_id,cli.branch_sequence,cli.paired_branch_sequence))
    if selections!=1: parser.error("choose exactly one of --branch-id, --branch-sequence, or --paired-branch-sequence")
    if cli.paired_branch_sequence:
        branch_ids=["B1-r1-p04-A","B1-r1-p04-B","B1-baseline-repeat"]
    elif cli.branch_sequence:
        branch_ids=list(cli.branch_sequence)
        if len(set(branch_ids))!=len(branch_ids): raise RuntimeError(f"duplicate branch ids in sequence: {branch_ids}")
    else:
        branch_ids=[cli.branch_id]
    branch_id=branch_ids[0]
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError("debug branch needs exactly 1 visible H100")
    if not all("H100" in torch.cuda.get_device_name(i).upper() for i in range(torch.cuda.device_count())): raise RuntimeError("debug branch requires H100")
    # Accelerate launch exports ranks but does not initialize torch.distributed until Accelerator is constructed.
    # This worker performs checks before Trainer construction, so initialize the same env:// process group here.
    world_env=int(os.environ.get("WORLD_SIZE", "0"));rank_env=int(os.environ.get("RANK", "-1"));local_rank=int(os.environ.get("LOCAL_RANK", "-1"))
    if world_env!=1 or rank_env!=0 or local_rank!=0:
        raise RuntimeError(f"branch requires launch-provided WORLD_SIZE=1/RANK/LOCAL_RANK; got {world_env}/{rank_env}/{local_rank}")
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized(): dist.init_process_group(backend="nccl",init_method="env://")
    if dist.get_world_size()!=1 or dist.get_rank()!=rank_env: raise RuntimeError("initialized single-card process group does not match launch rank")
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rank=dist.get_rank();world=dist.get_world_size()
    event("TASK27_WORKER_START",source_version="task27-r1.1.1-derived-full-qids-from-frozen-task25-manifest-v1",worker=__file__,
          branch_plan=str(BRANCH_PLAN_PATH),batch_output=str(BATCH_OUT),restore_checkpoint=str(RESTORE_CHECKPOINT),
          python=sys.executable,job_id=os.environ.get("SLURM_JOB_ID"),partition=os.environ.get("SLURM_JOB_PARTITION"))
    all_plan=readj(BRANCH_PLAN_PATH)
    branch_plan_by_id={x["branch_id"]:x for x in all_plan}
    if len(branch_plan_by_id)!=len(all_plan): raise RuntimeError("duplicate frozen Task25 branch ID")
    if any(x not in branch_plan_by_id for x in branch_ids): raise RuntimeError(f"requested branch absent from frozen plan: {branch_ids}")
    plan=[branch_plan_by_id[branch_id]]
    branch=plan[0];bid=branch["batch_id"];weights={str(k):float(v) for k,v in branch["weight_map"].items()}
    if EXPECTED_BATCH is not None and bid!=EXPECTED_BATCH: raise RuntimeError(f"branch batch {bid} does not match TASK27_BATCH_ID={EXPECTED_BATCH}")
    frozen=readj(FROZEN_ROLLOUTS_PATH)
    rolls=[x for x in frozen if x.get("role")=="onpolicy_batch" and x.get("batch_id")==bid]
    if len(rolls)!=256: raise RuntimeError(f"{bid} must have 256 rollouts, got {len(rolls)}")
    # The frozen rollout JSONL intentionally omits Gold; recover it by request_id from the frozen Train-only request manifest.
    request_rows=[x for x in readj(REQUEST_MANIFEST_PATH) if x.get("role")=="onpolicy_batch" and x.get("batch_id")==bid]
    gold_by_question={str(x["question_id"]):str(x["gold_answer_reward_only"]) for x in request_rows}
    prompt_by_question={str(x["question_id"]):x["prompt"] for x in request_rows}
    if len(request_rows)!=32 or len(gold_by_question)!=32: raise RuntimeError(f"frozen request manifest Gold mapping mismatch for {bid}")
    if BATCH_INPUTS_PATH is not None:
        batch= json.loads(BATCH_INPUTS_PATH.read_text(encoding="utf-8"))
        if batch.get("batch_id")!=bid or str(batch.get("frozen_rollout_path"))!=str(FROZEN_ROLLOUTS_PATH):
            raise RuntimeError("Task27 frozen batch manifest does not match worker inputs")
        if int(batch.get("question_count",-1))!=32 or int(batch.get("rollout_count",-1))!=256:
            raise RuntimeError("Task27 frozen batch counts differ from the 32x8 protocol")
        t25man=json.loads((TASK/"TASK25_INDEPENDENT_BATCH_MANIFEST.json").read_text(encoding="utf-8"))
        t25batch=next(x for x in t25man["batches"] if x["batch_id"]==bid)
        qids=list(map(str,t25batch["question_ids"]))
        focal=set(map(str,batch["focal_question_ids"]))
        if len(qids)!=32 or set(qids)!={str(x["question_id"]) for x in request_rows}:
            raise RuntimeError("Task27 Train-only Gold rows differ from the source Task25 Batch")
        if len(focal)!=16 or not focal.issubset(set(qids)) or focal!=set(map(str,t25batch["focal_question_ids"])):
            raise RuntimeError("Task27 frozen focal IDs are incomplete or differ from the source Task25 Batch")
    else:
        man=json.loads((TASK/"TASK25_INDEPENDENT_BATCH_MANIFEST.json").read_text(encoding="utf-8"))
        batch=next(x for x in man["batches"] if x["batch_id"]==bid);qids=list(map(str,batch["question_ids"]))
    byq=collections.defaultdict(list)
    for r in rolls:byq[str(r["question_id"])].append(r)
    if set(byq)!=set(qids) or len(byq)!=32:raise RuntimeError("frozen Batch qid mismatch")
    rows_by_q={};prompt_to_qid={};dataset_rows=[]
    for qid in qids:
        gr=sorted(byq[qid],key=lambda x:int(x["rollout_slot"]))
        if len(gr)!=8 or [int(x["rollout_slot"]) for x in gr]!=list(range(8)):raise RuntimeError(f"invalid frozen slots: {qid}")
        prompt=gr[0]["prompt"]
        if qid not in gold_by_question: raise RuntimeError(f"question ID absent from frozen Train Gold manifest: {qid}")
        gold=gold_by_question[qid]
        if any(x["prompt"]!=prompt for x in gr) or prompt_by_question[qid]!=prompt:
            raise RuntimeError(f"group prompt/Ground Truth differs from frozen request manifest: {qid}")
        if prompt in prompt_to_qid:raise RuntimeError("duplicate prompt maps to more than one qid")
        prompt_to_qid[prompt]=qid;rows_by_q[qid]=gr
        dataset_rows.append({"prompt":prompt,"question_id":qid,"gold_answer":gold,"data_source":"dapo-math-train"})
    if set(weights)!={x["request_id"] for x in rolls} or len(weights)!=256 or abs(sum(weights.values())-256)>1e-9:
        raise RuntimeError("frozen branch weights do not cover 256 rollouts with invariant sum")
    tok=AutoTokenizer.from_pretrained(str(STEP20),local_files_only=True,use_fast=True)
    for qid in qids:
        r=rows_by_q[qid][0];pids=list(map(int,r["prompt_token_ids"]))
        if tok.encode(r["prompt"],add_special_tokens=False)!=pids and tok.encode(r["prompt"],add_special_tokens=True)!=pids:
            raise RuntimeError(f"prompt/token IDs differ: {qid}")
    ds=Dataset.from_list(dataset_rows);info=t18.MODEL_INFO["4b"]
    if info["protocol"]!="C2" or info["revision"]!="906bfd4b4dc7f14ee4320094d8b41684abff8539":raise RuntimeError("model/protocol revision mismatch")
    config=AutoConfig.from_pretrained(str(BASE),local_files_only=True)
    if 1024+2048>config.max_position_embeddings:raise RuntimeError("context exceeds limit")
    devices=[torch.cuda.get_device_name(i) for i in range(world)]
    event("DISTRIBUTED_READY",branch_id=branch_id,rank=rank,world_size=world,gpus=devices)
    _model_load_t0=time.time()
    model=AutoModelForCausalLM.from_pretrained(str(BASE),local_files_only=True,torch_dtype=torch.float32,
        low_cpu_mem_usage=True,attn_implementation="sdpa")
    event("MODEL_LOADED",branch_id=branch_id,elapsed_seconds=time.time()-_model_load_t0,
          peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    if any(p.dtype!=torch.float32 for p in model.parameters() if p.requires_grad):raise RuntimeError("trainable params not FP32")
    model.config.use_cache=False
    GRPOConfig,GRPOTrainer,_,_,_,_=t18.load_training_components()
    if not RESTORE_CHECKPOINT.is_dir():raise FileNotFoundError(f"restore checkpoint missing: {RESTORE_CHECKPOINT}")
    restore_state=json.loads((RESTORE_CHECKPOINT/"trainer_state.json").read_text(encoding="utf-8"))
    if int(restore_state.get("global_step",-1))!=20:raise RuntimeError("RAM-backed restore snapshot is not global_step20")
    out=BATCH_OUT/"branches"/branch_id; trainer_dir=out/"trainer"
    if (out/"branch_train_result.json").is_file():raise FileExistsError(f"branch update already completed: {out}")
    if rank==0:
        if out.exists() and any(out.iterdir()):
            archive=TASK27/"incomplete_attempts"/f"{branch_id}_{int(time.time())}"
            archive.parent.mkdir(parents=True,exist_ok=True)
            os.replace(out,archive)
            event("ARCHIVED_INCOMPLETE_BRANCH_ATTEMPT",branch_id=branch_id,archive=str(archive))
        out.mkdir(parents=True,exist_ok=True)
    dist.barrier()
    fsdp={"use_orig_params":True,"limit_all_gathers":True,"sync_module_states":True,
          "transformer_layer_cls_to_wrap":["Qwen3DecoderLayer"],"state_dict_type":"FULL_STATE_DICT"}
    args=GRPOConfig(output_dir=str(trainer_dir),max_steps=21,per_device_train_batch_size=2,
        gradient_accumulation_steps=128,generation_batch_size=256,num_generations=8,num_iterations=1,
        max_prompt_length=1024,max_completion_length=2048,temperature=.6,top_p=.95,top_k=0,
        bf16=True,fp16=False,optim="adamw_torch",learning_rate=1e-6,weight_decay=0.0,
        lr_scheduler_type="constant",warmup_steps=0,beta=0.0,loss_type="dapo",scale_rewards="group",
        use_vllm=False,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        remove_unused_columns=False,shuffle_dataset=False,dataloader_num_workers=0,ignore_data_skip=True,
        max_grad_norm=1.0,save_strategy="steps",save_steps=1,save_total_limit=1,save_only_model=True,
        save_safetensors=True,logging_strategy="steps",logging_steps=1,report_to="none",disable_tqdm=True,
        seed=17017017,data_seed=17017017,fsdp="shard_grad_op",fsdp_config=fsdp)
    if (args.generation_batch_size,args.steps_per_generation,args.gradient_accumulation_steps)!=(256,128,128):
        raise RuntimeError("TRL single-card effective batch semantics mismatch")
    if args.per_device_train_batch_size*world*args.gradient_accumulation_steps!=256:
        raise RuntimeError("single-card effective rollout batch is not 256")
    gen=__import__("transformers").GenerationConfig.from_model_config(model.config)
    gen.update(max_new_tokens=2048,do_sample=True,temperature=.6,top_p=.95,top_k=0,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
    if (float(gen.temperature),float(gen.top_p),int(gen.top_k))!=(.6,.95,0):raise RuntimeError("C2 GenerationConfig mismatch")
    results=[];advstat={"count":0,"nonzero":0,"finite":True};slot_counter=collections.Counter()
    vecdir=BATCH_OUT/"vectors";vecdir.mkdir(parents=True,exist_ok=True)
    cpu_snapshot={}
    layout_file=vecdir/f"{branch_id}.rank{rank}.layout.json"
    restore_file=BATCH_OUT/"restore_probes"/f"{branch_id}.rank{rank}.pt"

    def scorer(prompts,completions,question_id=None,gold_answer=None,request_id=None,frozen_reward=None,**kwargs):
        if any(x is None for x in (question_id,gold_answer,request_id,frozen_reward)):raise RuntimeError("frozen reward fields missing")
        q=list(question_id) if isinstance(question_id,(list,tuple)) else [question_id]
        g=list(gold_answer) if isinstance(gold_answer,(list,tuple)) else [gold_answer]
        ids=list(request_id) if isinstance(request_id,(list,tuple)) else [request_id]
        old=list(frozen_reward) if isinstance(frozen_reward,(list,tuple)) else [frozen_reward]
        if not(len(completions)==len(q)==len(g)==len(ids)==len(old)):raise RuntimeError("reward metadata length mismatch")
        out=[]
        for qid,gold,rid,frozen_reward_value,text in zip(q,g,ids,old,completions,strict=True):
            d=diagnostics(reward_text(text),str(gold));box=extract_last_boxed(reward_text(text))
            score=int(box is not None and bool(d.get("semantic_correct_from_boxed")))
            if score!=int(frozen_reward_value):raise RuntimeError(f"Reward mismatch {rid}: {score} != frozen {frozen_reward_value}")
            results.append({"request_id":str(rid),"question_id":str(qid),"reward":score});out.append(float(score))
        return out

    # Task22: stable row IDs are carried through TRL shuffle and split.
    task22_mode=os.environ.get("TASK22_ORDER","fixed")
    if task22_mode not in ("native","fixed"): raise RuntimeError("invalid TASK22_ORDER")
    task22_ids=sorted(str(r["request_id"]) for r in rolls)
    task22_index={rid:i for i,rid in enumerate(task22_ids)}
    task22_by_id={str(r["request_id"]):r for r in rolls}
    task22_expected_den=sum(len(r["completion_token_ids"]) for r in rolls)

    class FrozenTrainer(GRPOTrainer):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);self._slot_counts=collections.Counter();self._generate_calls=0;self._consumed_request_ids=[]
        def create_optimizer(self):
            opt=super().create_optimizer()
            if opt is None:return opt
            from accelerate.optimizer import AcceleratedOptimizer
            if isinstance(opt,AcceleratedOptimizer):
                if not isinstance(opt.optimizer,torch.optim.AdamW):raise RuntimeError("non-AdamW AcceleratedOptimizer")
                opt._is_accelerate_prepared=True;return opt
            if not isinstance(opt,torch.optim.AdamW):raise RuntimeError("optimizer is not AdamW")
            self.optimizer=t18.rebuild_task17_adamw(opt);return self.optimizer
        def _generate(self,prompts):
            self._generate_calls+=1
            call_id=self._generate_calls
            local=[prompt_to_qid[x] for x in prompts]
            gathered=[None for _ in range(world)];dist.all_gather_object(gathered,local)
            assigned=[[] for _ in range(world)];global_qid_counts=collections.Counter();global_request_ids=[]
            for rr,qlist in enumerate(gathered):
                for qid in qlist:
                    slot=self._slot_counts[qid]
                    if slot>=8:raise RuntimeError(f"too many slots for qid={qid}")
                    assigned[rr].append((qid,slot));self._slot_counts[qid]+=1
                    global_qid_counts[qid]+=1
                    global_request_ids.append(str(rows_by_q[qid][slot]["request_id"]))
            self._consumed_request_ids.extend(global_request_ids)
            coverage_dir=BATCH_OUT/"rollout_coverage";coverage_dir.mkdir(parents=True,exist_ok=True)
            if rank==0:
                writej(coverage_dir/f"{branch_id}.generation_{call_id}.json",{
                    "branch_id":branch_id,"generation_call":call_id,"world_size":world,
                    "local_prompt_rows_by_rank":[len(x) for x in gathered],"global_prompt_rows":sum(map(len,gathered)),
                    "qid_counts":dict(global_qid_counts),"request_ids":global_request_ids,
                    "unique_request_ids":len(set(global_request_ids))})
            event("FROZEN_ROLLOUT_GENERATION_BATCH",branch_id=branch_id,call_id=call_id,rank=rank,world_size=world,
                  local_prompt_rows=len(prompts),global_prompt_rows=sum(map(len,gathered)),
                  qids=len(global_qid_counts),min_slots=min(global_qid_counts.values(),default=0),
                  max_slots=max(global_qid_counts.values(),default=0),unique_request_ids=len(set(global_request_ids)))
            mine=assigned[rank]
            if len(mine)!=len(prompts):raise RuntimeError("global frozen mapping misaligned")
            localrows=[rows_by_q[q][s] for q,s in mine]
            pids=[list(map(int,r["prompt_token_ids"])) for r in localrows]
            cids=[list(map(int,r["completion_token_ids"])) for r in localrows]
            texts=[tok.decode(x,skip_special_tokens=True) for x in cids]
            lengths=torch.tensor([len(x) for x in cids],device=self.accelerator.device,dtype=torch.long)
            total=self.accelerator.gather(lengths).sum()
            extra={"question_id":[str(r["question_id"]) for r in localrows],
                "gold_answer":[gold_by_question[str(r["question_id"])] for r in localrows],
                "data_source":["dapo-math-train" for _ in localrows],
                "request_id":[str(r["request_id"]) for r in localrows],
                "frozen_reward":[int(r["train_reward"]) for r in localrows],
                "original_group_advantage":[float(r["original_group_advantage"]) for r in localrows],
                "loss_weight":[float(weights[r["request_id"]]) for r in localrows]}
            return pids,cids,None,texts,total,None,extra
        def _generate_and_score_completions(self,inputs):
            out=super()._generate_and_score_completions(inputs)
            adv=out["advantages"].detach().float()
            orig=torch.tensor([float(x["original_group_advantage"]) for x in inputs],device=adv.device,dtype=torch.float32)
            err=float((adv-orig).abs().max().item()) if adv.numel() else 0.
            if err>1e-5:raise RuntimeError(f"recomputed TRL advantage differs from frozen value: maxerr={err}")
            w=torch.tensor([float(x["loss_weight"]) for x in inputs],device=adv.device,dtype=torch.float32)
            weighted=adv*w
            if not torch.isfinite(weighted).all():raise RuntimeError("non-finite weighted advantage")
            out["advantages"]=weighted;advstat["count"]+=weighted.numel()
            advstat["nonzero"]+=int(torch.count_nonzero(weighted).item())
            advstat["finite"]=advstat["finite"] and bool(torch.isfinite(weighted).all().item())
            ids=[str(x["request_id"]) for x in inputs]
            if len(ids)!=len(weighted) or len(set(ids))!=len(ids):
                raise RuntimeError("Task22 row IDs missing or duplicate before shuffle")
            out["task22_row_id"]=torch.tensor([task22_index[rid] for rid in ids],device=adv.device,dtype=torch.long)
            return out

        def _prepare_inputs(self, generation_batch):
            if task22_mode=="native":
                return super()._prepare_inputs(generation_batch)
            if not self.model.training:
                raise RuntimeError("Task22 fixed replay is training-only")
            # Same TRL text-only buffer/split semantics, with canonical row order instead of random shuffle.
            from trl.trainer.grpo_trainer import split_pixel_values_by_grid, split_tensor_dict, unsplit_pixel_values_by_grid
            generate_every=self.args.steps_per_generation*self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                batch=split_pixel_values_by_grid(self._generate_and_score_completions(generation_batch))
                index=batch["task22_row_id"]
                n=index.numel()
                if n!=256 or world!=1 or self.num_iterations!=1 or self.tools:
                    raise RuntimeError("Task22 patch supports only frozen text B1, one rank, one iteration")
                perm=torch.argsort(index)
                for k,v in list(batch.items()):
                    if torch.is_tensor(v) and v.ndim>0 and v.shape[0]==n:
                        batch[k]=v.index_select(0,perm.to(v.device))
                    elif isinstance(v,(list,tuple)) or (torch.is_tensor(v) and v.numel()!=1):
                        raise RuntimeError(f"unexpected non-row field in fixed B1 replay: {k}")
                self._buffered_inputs=[unsplit_pixel_values_by_grid(x) for x in split_tensor_dict(batch,self.args.steps_per_generation)]
            return self._buffered_inputs[self._step % self.args.steps_per_generation]

        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            # Inspect exactly the rows received by the real TRL loss, not merely the generation interface.
            inp=dict(inputs)
            indexes=inp.pop("task22_row_id").detach().cpu().tolist()
            pids=inp["prompt_ids"].detach().cpu(); pm=inp["prompt_mask"].detach().cpu()
            cids=inp["completion_ids"].detach().cpu(); cm=inp["completion_mask"].detach().cpu()
            adv=inp["advantages"].detach().float().cpu().reshape(-1).tolist()
            den=inp["num_items_in_batch"]
            den=float(den.item() if hasattr(den,"item") else den)
            if den!=task22_expected_den: raise RuntimeError(f"Task22 denominator mismatch {den} != {task22_expected_den}")
            trace_rows=[]
            for i,idx in enumerate(indexes):
                rid=task22_ids[idx]; r=task22_by_id[rid]
                expected_p=list(map(int,r["prompt_token_ids"])); expected_c=list(map(int,r["completion_token_ids"]))
                if pids[i][pm[i].bool()].tolist()!=expected_p or cids[i,:len(expected_c)].tolist()!=expected_c:
                    raise RuntimeError(f"Task22 token/row mismatch {rid}")
                mask=cm[i].tolist()
                expected_n=len(expected_c)
                if self.mask_truncated_completions and expected_c[-1] not in (self.eos_token_id,self.pad_token_id):
                    expected_n=0
                if mask!=[1]*expected_n+[0]*(len(mask)-expected_n):
                    raise RuntimeError(f"Task22 completion mask mismatch {rid}")
                frozen_adv=float(r["original_group_advantage"]); w=float(weights[rid])
                if abs(adv[i]-frozen_adv*w)>2e-5:
                    raise RuntimeError(f"Task22 advantage/weight mismatch {rid}")
                if rid in self._task22_seen:
                    raise RuntimeError(f"Task22 duplicate actual loss consumption {rid}")
                trace_rows.append({"request_id":rid,"question_id":str(r["question_id"]),"slot":int(r["rollout_slot"]),"tokens":expected_n,"frozen_advantage":frozen_adv,"weight":w,"actual_weighted_advantage":adv[i]})
            loss=super().compute_loss(model,inp,return_outputs=return_outputs,num_items_in_batch=num_items_in_batch)
            for row in trace_rows: self._task22_seen.add(row["request_id"])
            self._task22_steps+=1
            trainer_items=None if num_items_in_batch is None else float(num_items_in_batch.item() if hasattr(num_items_in_batch,"item") else num_items_in_batch)
            trainer_divides=((not self.model_accepts_loss_kwargs or num_items_in_batch is None) and self.compute_loss_func is None)
            trainer_divisor=int(self.current_gradient_accumulation_steps) if trainer_divides else 1
            accel_divisor=1 if str(self.accelerator.distributed_type).lower().endswith("deepspeed") else int(getattr(self.accelerator,"gradient_accumulation_steps",1))
            payload={"branch_id":branch_id,"mode":task22_mode,"microstep":self._task22_steps,"trl_step":int(self._step),"ga":int(self.current_gradient_accumulation_steps),"sync_gradients":bool(self.accelerator.sync_gradients),"normalizer":den,"mask_truncated_completions":bool(self.mask_truncated_completions),"trainer_num_items_in_batch":trainer_items,"model_accepts_loss_kwargs":bool(self.model_accepts_loss_kwargs),"compute_loss_func_present":self.compute_loss_func is not None,"trainer_outer_divisor":trainer_divisor,"accelerator_backward_divisor":accel_divisor,"has_old_logps":"old_per_token_logps" in inp,"loss_before_trainer_scaling":float(loss.detach().float().item()),"rows":trace_rows}
            with (out/"task22_microsteps.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(payload,allow_nan=False)+"\n")
            return loss

    class ResetGlobalStepCallback(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            if int(state.global_step) not in (0,20):
                raise RuntimeError(f"cannot reset branch train state from global_step={state.global_step}")
            state.global_step=20
            if cpu_snapshot:
                tr=trainer_ref["value"]
                # Trainer.train() reinitializes its scheduler clock when called a
                # second time on the same Trainer. Reapply the captured Step20
                # state after Trainer initialization, then verify the actual LR.
                tr.lr_scheduler.load_state_dict(copy.deepcopy(cpu_snapshot["scheduler"]))
                if tr.lr_scheduler.state_dict()!=cpu_snapshot["scheduler"]:
                    raise RuntimeError("scheduler state did not restore after Trainer.train initialization")
                if abs(float(tr.optimizer.param_groups[0]["lr"])-1e-6)>1e-12:
                    raise RuntimeError("restored scheduler changed the frozen constant learning rate")
                random.setstate(cpu_snapshot["rng"]["python"])
                import numpy as np
                np.random.set_state(cpu_snapshot["rng"]["numpy"])
                torch.set_rng_state(cpu_snapshot["rng"]["torch_cpu"])
                torch.cuda.set_rng_state_all(cpu_snapshot["rng"]["torch_cuda"])
            event("SAME_PROCESS_STEP_STATE_READY",branch_id=branch_id,rank=rank,global_step=int(state.global_step),
                  cpu_snapshot_restored=bool(cpu_snapshot),process_id=os.getpid())
            return control

    class Trace(TrainerCallback):
        def __init__(self):self.before={};self.grad_norm=0.;self.update=None;self.t0=None;self.step_started=None;self.forward_backward_seconds=None
        def on_step_begin(self,args,state,control,**kwargs):
            self.step_started=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            event("OPTIMIZER_STEP_BEGIN",branch_id=branch_id,rank=rank,global_step=int(state.global_step))
            return control
        def on_train_begin(self,args,state,control,**kwargs):
            tr=trainer_ref["value"];opt=optbase(tr.optimizer)
            local_generation_rows=int(tr._train_batch_size)*int(tr.args.steps_per_generation)
            global_generation_rows=local_generation_rows*world
            if int(tr._train_batch_size)!=2 or global_generation_rows!=256 or int(tr.args.generation_batch_size)!=256:
                raise RuntimeError(f"effective generation batch mismatch: train_batch_size={tr._train_batch_size}, world={world}, steps_per_generation={tr.args.steps_per_generation}, global_rows={global_generation_rows}, configured={tr.args.generation_batch_size}")
            event("EFFECTIVE_GENERATION_BATCH",branch_id=branch_id,rank=rank,world_size=world,
                  trainer_train_batch_size=int(tr._train_batch_size),per_device_train_batch_size=int(tr.args.per_device_train_batch_size),
                  steps_per_generation=int(tr.args.steps_per_generation),local_generation_rows=local_generation_rows,
                  global_generation_rows=global_generation_rows,generation_batch_size=int(tr.args.generation_batch_size),
                  gradient_accumulation_steps=int(tr.args.gradient_accumulation_steps))
            restore_elapsed=time.time()-getattr(tr,"_task19_resume_start",time.time())
            if int(state.global_step)!=20:raise RuntimeError(f"restore did not load global_step20: {state.global_step}")
            if abs(float(tr.optimizer.param_groups[0]["lr"])-1e-6)>1e-12:raise RuntimeError("restored LR differs")
            steps=[];dc=collections.Counter()
            for st in opt.state.values():
                if "step" in st:steps.append(stepval(st["step"]))
                for key in ("exp_avg","exp_avg_sq"):
                    if torch.is_tensor(st.get(key)):dc[key+":"+str(st[key].dtype)]+=1
            if not steps or min(steps)!=20 or max(steps)!=20:raise RuntimeError(f"AdamW step state not restored to20: {min(steps) if steps else None}..{max(steps) if steps else None}")
            if not dc or any("torch.float32" not in k for k in dc):raise RuntimeError(f"AdamW moments not FP32: {dict(dc)}")
            if not cpu_snapshot:
                snapshot_params={n:p.detach().cpu().clone() for n,p in tr.model.named_parameters() if p.requires_grad}
                snapshot_buffers={n:b.detach().cpu().clone() for n,b in tr.model.named_buffers()}
                snapshot_optimizer={}
                optimizer_bytes=0
                for group in opt.param_groups:
                    for p in group["params"]:
                        st=opt.state.get(p,{})
                        frozen={k:(v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k,v in st.items()}
                        snapshot_optimizer[id(p)]=frozen
                        optimizer_bytes+=sum(v.numel()*v.element_size() for v in frozen.values() if torch.is_tensor(v))
                snapshot_groups=[{k:copy.deepcopy(v) for k,v in g.items() if k!="params"} for g in opt.param_groups]
                scheduler_snapshot=copy.deepcopy(tr.lr_scheduler.state_dict())
                if scheduler_snapshot is None:raise RuntimeError("Step20 scheduler snapshot missing")
                import numpy as np
                rng_snapshot={"python":random.getstate(),"numpy":np.random.get_state(),
                    "torch_cpu":torch.get_rng_state().cpu().clone(),"torch_cuda":[x.cpu().clone() for x in torch.cuda.get_rng_state_all()]}
                model_bytes=sum(v.numel()*v.element_size() for v in snapshot_params.values())+sum(v.numel()*v.element_size() for v in snapshot_buffers.values())
                cpu_snapshot.update({"params":snapshot_params,"buffers":snapshot_buffers,"optimizer":snapshot_optimizer,
                    "optimizer_groups":snapshot_groups,"scheduler":scheduler_snapshot,"rng":rng_snapshot,
                    "parameter_names":sorted(snapshot_params),"buffer_names":sorted(snapshot_buffers),
                    "cpu_snapshot_bytes":model_bytes+optimizer_bytes})
                event("IN_PROCESS_STEP20_STATE_SNAPSHOT",branch_id=branch_id,rank=rank,process_id=os.getpid(),
                    trainable_parameters=len(snapshot_params),model_and_buffer_bytes=model_bytes,
                    optimizer_state_entries=len(snapshot_optimizer),optimizer_state_bytes=optimizer_bytes,
                    scheduler_state=scheduler_snapshot,lr=float(opt.param_groups[0]["lr"]))
            pars=[(n,p) for n,p in tr.model.named_parameters() if p.requires_grad and p.numel()>0]
            small=sorted(pars,key=lambda x:(x[1].numel(),x[0]))[:4]
            large=sorted(pars,key=lambda x:(-x[1].numel(),x[0]))[:4]
            selected={n:(p,"full") for n,p in small}
            for n,p in large:
                if n not in selected:selected[n]=(p,"prefix_256")
            probes=[]
            for name,(p,mode) in selected.items():
                st=opt.state.get(p,{})
                if not all(k in st for k in ("exp_avg","exp_avg_sq","step")):
                    raise RuntimeError(f"missing restored AdamW state for probe parameter {name}")
                count=p.numel() if mode=="full" else min(256,p.numel())
                def probe_tensor(x):return x.detach().float().reshape(-1)[:count].cpu().clone()
                probes.append({"name":name,"shape":list(p.shape),"sample_mode":mode,"sample_numel":count,
                    "parameter":probe_tensor(p),"exp_avg":probe_tensor(st["exp_avg"]),
                    "exp_avg_sq":probe_tensor(st["exp_avg_sq"]),"step":stepval(st["step"])})
            restore_file.parent.mkdir(parents=True,exist_ok=True)
            try:
                import numpy as np
                numpy_rng=np.random.get_state()
            except Exception:
                numpy_rng=None
            sched_state=tr.lr_scheduler.state_dict() if tr.lr_scheduler is not None else None
            if sched_state is None:raise RuntimeError("scheduler state was not restored before train_begin")
            rng_probe={"python":random.getstate(),"numpy":numpy_rng,"torch_cpu":torch.get_rng_state().cpu(),
                       "torch_cuda":[x.cpu() for x in torch.cuda.get_rng_state_all()]}
            torch.save({"branch_id":branch_id,"rank":rank,"process_id":os.getpid(),"global_step":int(state.global_step),"lr":float(tr.optimizer.param_groups[0]["lr"]),
                "optimizer_state_entries":len(steps),"optimizer_step_min":min(steps),"optimizer_step_max":max(steps),
                "moment_dtype_counts":dict(dc),"foreach":opt.defaults.get("foreach"),"fused":opt.defaults.get("fused"),
                "scheduler_state":sched_state,"rng_probe":rng_probe,"probes":probes},restore_file)
            event("CHECKPOINT_RESTORED",branch_id=branch_id,rank=rank,restore_elapsed_seconds=restore_elapsed,global_step=int(state.global_step),lr=float(tr.optimizer.param_groups[0]["lr"]),
                optimizer_state_entries=len(steps),optimizer_step_min=min(steps),optimizer_step_max=max(steps),moment_dtypes=dict(dc),
                scheduler_last_epoch=sched_state.get("last_epoch"),foreach=opt.defaults.get("foreach"),fused=opt.defaults.get("fused"))
            return control
        def _write_and_check_frozen_coverage(self,stage):
            tr=trainer_ref["value"]
            expected={str(r["request_id"]) for r in rolls}
            actual=collections.Counter(map(str,tr._consumed_request_ids))
            by_request={str(r["request_id"]):str(r["question_id"]) for r in rolls}
            actual_qid=collections.Counter(by_request[rid] for rid in actual.elements() if rid in by_request)
            missing=sorted(expected-set(actual))
            unexpected=sorted(set(actual)-expected)
            duplicated=sorted(rid for rid,count in actual.items() if count!=1)
            qid_counts={qid:int(actual_qid.get(qid,0)) for qid in qids}
            payload={"status":"PASS" if not(missing or unexpected or duplicated or any(n!=8 for n in qid_counts.values())) else "FAIL",
                     "stage":stage,"branch_id":branch_id,"generation_calls":int(tr._generate_calls),
                     "consumed_rows":sum(actual.values()),"unique_request_ids":len(actual),
                     "expected_rows":len(expected),"missing_request_ids":missing,"unexpected_request_ids":unexpected,
                     "duplicate_or_reused_request_ids":duplicated,"question_slot_counts":qid_counts,
                     "expected_request_ids":sorted(expected),"consumed_request_id_counts":dict(actual)}
            if rank==0:writej(out/"frozen_rollout_coverage.json",payload)
            event("FROZEN_ROLLOUT_COVERAGE",branch_id=branch_id,rank=rank,stage=stage,status=payload["status"],
                  generation_calls=payload["generation_calls"],consumed_rows=payload["consumed_rows"],
                  unique_request_ids=payload["unique_request_ids"],missing=len(missing),unexpected=len(unexpected),
                  duplicated=len(duplicated),question_slot_counts=qid_counts)
            if payload["status"]!="PASS" or int(tr._generate_calls)!=1:
                raise RuntimeError(f"frozen Rollout coverage failed at {stage}: calls={tr._generate_calls}, consumed={sum(actual.values())}/256, unique={len(actual)}/256, missing={len(missing)}, unexpected={len(unexpected)}, duplicated={len(duplicated)}, qid_counts={qid_counts}")
        def on_pre_optimizer_step(self,args,state,control,model=None,optimizer=None,**kwargs):
            tr=trainer_ref["value"]
            if tr._task22_seen!=set(task22_ids) or tr._task22_steps!=128:
                raise RuntimeError(f"Task22 actual loss coverage failure: {len(tr._task22_seen)}/256, steps={tr._task22_steps}/128")
            writej(out/"task22_actual_loss_coverage.json",{"status":"PASS","unique_request_ids":len(tr._task22_seen),"microsteps":tr._task22_steps,"order":task22_mode})
            self._write_and_check_frozen_coverage("before_optimizer_step")
            self.forward_backward_seconds=(time.perf_counter()-self.step_started) if self.step_started is not None else None
            if int(state.global_step)!=20:raise RuntimeError("pre-update state is not global step20")
            if model is None:model=trainer_ref["value"].model
            self.before={};layout=[];local_sq=torch.zeros((),device=torch.cuda.current_device(),dtype=torch.float64)
            gradfile=vecdir/f"{branch_id}.rank{rank}.grad.f32"
            with gradfile.open("wb") as f:
                for name,p in model.named_parameters():
                    if not p.requires_grad:continue
                    before=p.detach().float().cpu().clone();self.before[name]=before
                    layout.append({"name":name,"shape":list(p.shape),"numel":int(p.numel())})
                    if p.grad is None:g=torch.zeros_like(before,dtype=torch.float32)
                    else:
                        local_sq+=torch.sum(p.grad.detach().float().double()**2)
                        g=p.grad.detach().float().cpu().contiguous()
                    g.contiguous().numpy().tofile(f)
                f.flush();os.fsync(f.fileno())
            dist.all_reduce(local_sq);self.grad_norm=float(torch.sqrt(local_sq).item())
            writej(layout_file,{"branch_id":branch_id,"rank":rank,"parameters":layout,"local_numel":sum(x["numel"] for x in layout)})
            self.t0=time.perf_counter()
            event("BACKWARD_DONE",branch_id=branch_id,rank=rank,gradient_norm_global=self.grad_norm,
                  raw_preclip_gradient_norm=clip_metadata.get("raw_norm"),
                  forward_backward_seconds=self.forward_backward_seconds)
            return control
        def on_optimizer_step(self,args,state,control,model=None,optimizer=None,**kwargs):
            _optimizer_elapsed=time.perf_counter()-self.t0 if self.t0 is not None else None
            if model is None:model=trainer_ref["value"].model
            local_sq=torch.zeros((),device=torch.cuda.current_device(),dtype=torch.float64)
            local_dot=torch.zeros((),device=torch.cuda.current_device(),dtype=torch.float64)
            max_abs=torch.zeros((),device=torch.cuda.current_device(),dtype=torch.float64)
            updatefile=vecdir/f"{branch_id}.rank{rank}.update.f32";seen=set()
            with updatefile.open("wb") as f:
                for name,p in model.named_parameters():
                    if not p.requires_grad:continue
                    if name not in self.before:raise RuntimeError(f"missing pre-step parameter {name}")
                    delta=p.detach().float().cpu()-self.before[name]
                    devdelta=delta.to(device=torch.cuda.current_device(),dtype=torch.float64)
                    local_sq+=torch.sum(devdelta*devdelta);max_abs=torch.maximum(max_abs,delta.abs().max().to(device=torch.cuda.current_device(),dtype=torch.float64))
                    if p.grad is not None:local_dot+=torch.sum(p.grad.detach().float().double()*devdelta)
                    delta.contiguous().numpy().tofile(f);seen.add(name)
                if seen!=set(self.before):raise RuntimeError("local parameter layout changed during update")
                f.flush();os.fsync(f.fileno())
            dist.all_reduce(local_sq);dist.all_reduce(local_dot);dist.all_reduce(max_abs,op=dist.ReduceOp.MAX)
            un=float(torch.sqrt(local_sq).item());gn=self.grad_norm;dot=float(local_dot.item())
            self.update={"global_step":21,"gradient_norm_global":gn,"parameter_update_norm_global":un,
                "parameter_update_max_abs":float(max_abs.item()),"gradient_update_dot":dot,
                "gradient_update_cosine":dot/(gn*un) if gn>0 and un>0 else None,
                "nonzero_update":un>0,"vector_file":str(updatefile)}
            event("OPTIMIZER_STEP_DONE",branch_id=branch_id,rank=rank,step=21,gradient_norm=gn,update_norm=un,
                optimizer_and_delta_seconds=_optimizer_elapsed,max_abs_delta=self.update["parameter_update_max_abs"],
                cosine=self.update["gradient_update_cosine"],peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            return control
        def on_step_end(self,args,state,control,**kwargs):
            if int(state.global_step)!=21:raise RuntimeError(f"expected one optimizer update, got {state.global_step}")
            self._write_and_check_frozen_coverage("after_optimizer_step")
            local={"rank":rank,"rewards":list(results),"advantages":dict(advstat),"update":self.update}
            gathered=[None for _ in range(world)];dist.all_gather_object(gathered,local)
            allrows=[r for x in gathered for r in x["rewards"]];byq=collections.defaultdict(list)
            for r in allrows:byq[r["question_id"]].append(r["reward"])
            summary={"branch_id":branch_id,"batch_id":bid,"global_step_before":20,"global_step_after":21,
                "global_prompt_groups":len(byq),"global_rollouts":len(allrows),"unique_request_ids":len({r["request_id"] for r in allrows}),
                "reward_0":sum(r["reward"]==0 for r in allrows),"reward_1":sum(r["reward"]==1 for r in allrows),
                "mixed_reward_groups":sum(len(set(v))>1 for v in byq.values()),
                "advantages_count":sum(x["advantages"]["count"] for x in gathered),
                "advantages_nonzero":sum(x["advantages"]["nonzero"] for x in gathered),
                "advantages_finite":all(x["advantages"]["finite"] for x in gathered),
                "weight_sum":sum(weights.values()),"changed_rollouts":branch["changed_rollouts"],
                "loss_normalizer":"unweighted valid response tokens; only normalized advantages multiplied by branch weight",
                "loss_normalizer_value":int(task22_expected_den),
                "rank_updates":[x["update"] for x in gathered],"reward_rows":allrows,
                "raw_preclip_gradient_norm":clip_metadata.get("raw_norm"),
                "slot_counts":dict(trainer_ref["value"]._slot_counts),"elapsed_seconds":time.time()-trainer_ref["value"]._branch_start}
            if rank==0:writej(out/"branch_train_step_metrics.json",summary);event("BRANCH_STEP_METRICS",branch_id=branch_id,
                prompts=len(byq),rollouts=len(allrows),reward0=summary["reward_0"],reward1=summary["reward_1"],
                mixed_groups=summary["mixed_reward_groups"],advantages_nonzero=summary["advantages_nonzero"])
            return control

    trainer_ref={"value":None}
    trace=Trace()
    trainer=FrozenTrainer(model=model,reward_funcs=scorer,args=args,train_dataset=ds,processing_class=tok,callbacks=[ResetGlobalStepCallback(),trace])
    trainer_ref["value"]=trainer;trainer._branch_start=time.time()
    # Capture the norm returned by the real clipping call before the clip is applied.
    # This leaves optimizer semantics untouched and makes the active clip Jacobian identifiable.
    clip_metadata={"raw_norm":None}
    _clip_grad_norm=trainer.accelerator.clip_grad_norm_
    def _capture_clip_norm(*args,**kwargs):
        value=_clip_grad_norm(*args,**kwargs)
        clip_metadata["raw_norm"]=float(value.detach().float().cpu().item() if torch.is_tensor(value) else value)
        return value
    trainer.accelerator.clip_grad_norm_=_capture_clip_norm
    trainer.create_optimizer();opt=optbase(trainer.optimizer)
    if not isinstance(opt,torch.optim.AdamW) or opt.defaults.get("foreach") is not False or opt.defaults.get("fused") is not False:
        raise RuntimeError("AdamW type/foreach/fused mismatch")
    if any(p.dtype!=torch.float32 for p in trainer.model.parameters() if p.requires_grad):raise RuntimeError("FP32 master gate failed")
    if trainer.args.use_vllm is not False:raise RuntimeError("use_vllm must be false")
    event("TRAINER_INITIALIZED",branch_id=branch_id,rank=rank,python=sys.executable,model=str(BASE),restore=str(RESTORE_CHECKPOINT),
        world_size=world,gpus=devices,fp32_master=True,bf16=True,optimizer=type(opt).__name__,lr=float(opt.param_groups[0]["lr"]),
        global_prompts=32,rollouts=256,group_size=8,microbatch=2,gradient_accumulation=128,
        generation_batch_size=256,steps_per_generation=128,loss="dapo",use_vllm=False,weight_sum=sum(weights.values()))
    sequence_rows=[]
    for sequence_index, next_branch_id in enumerate(branch_ids):
        if sequence_index > 0:
            branch_id=next_branch_id
            branch=branch_plan_by_id[branch_id]
            weights={str(k):float(v) for k,v in branch["weight_map"].items()}
            out=BATCH_OUT/"branches"/branch_id
            trainer_dir=out/"trainer"
            layout_file=vecdir/f"{branch_id}.rank{rank}.layout.json"
            restore_file=BATCH_OUT/"restore_probes"/f"{branch_id}.rank{rank}.pt"
            if (out/"branch_train_result.json").is_file():
                raise FileExistsError(f"ABA branch already has a completed result: {out}")
            if rank==0:
                if out.exists() and any(out.iterdir()):
                    archive=BATCH_OUT/"branch_incomplete_attempts"/f"{branch_id}_{int(time.time())}"
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    os.replace(out,archive)
                    event("ARCHIVED_INCOMPLETE_BRANCH_ATTEMPT",branch_id=branch_id,archive=str(archive))
                out.mkdir(parents=True,exist_ok=True)
            dist.barrier()
            trainer.args.output_dir=str(trainer_dir)
        # Reset only per-branch measurement state. Model, optimizer, scheduler and RNG
        # are restored by Trainer.train from the same in-memory Step20 snapshot each time.
        results.clear()
        advstat.clear();advstat.update({"count":0,"nonzero":0,"finite":True})
        trainer._slot_counts=collections.Counter()
        trainer._generate_calls=0
        trainer._consumed_request_ids=[]
        trainer._task22_seen=set(); trainer._task22_steps=0
        if (out/"task22_microsteps.jsonl").exists():
            raise RuntimeError("Task22 trace already exists; use a fresh run directory")
        trace.before={};trace.grad_norm=0.;trace.update=None;trace.t0=None
        trace.step_started=None;trace.forward_backward_seconds=None
        trainer._branch_start=time.time()
        trainer._task19_resume_start=time.time()
        event("SAME_PROCESS_BRANCH_BEGIN",sequence_index=sequence_index+1,sequence_length=len(branch_ids),branch_id=branch_id,
              restore_checkpoint=str(RESTORE_CHECKPOINT),same_python_process=True,process_id=os.getpid(),
              restore_mode=("frozen_checkpoint_initial_load" if sequence_index==0 else "same_process_in_memory_step20_restore"))
        if sequence_index==0:
            trainer.train(resume_from_checkpoint=str(RESTORE_CHECKPOINT))
        else:
            if not cpu_snapshot:raise RuntimeError("same-process Step20 CPU state snapshot was not captured")
            restore_t0=time.time()
            current_params={n:p for n,p in trainer.model.named_parameters() if p.requires_grad}
            current_buffers={n:b for n,b in trainer.model.named_buffers()}
            if sorted(current_params)!=cpu_snapshot["parameter_names"] or sorted(current_buffers)!=cpu_snapshot["buffer_names"]:
                raise RuntimeError("model parameter/buffer layout changed across in-process branch restore")
            with torch.no_grad():
                for name,p in current_params.items():p.copy_(cpu_snapshot["params"][name])
                for name,b in current_buffers.items():b.copy_(cpu_snapshot["buffers"][name])
            opt=optbase(trainer.optimizer)
            state_entries=0
            for group in opt.param_groups:
                for p in group["params"]:
                    saved=cpu_snapshot["optimizer"].get(id(p))
                    if saved is None:raise RuntimeError("optimizer parameter identity changed during same-process restore")
                    target=opt.state[p]
                    if set(target)!=set(saved):raise RuntimeError(f"optimizer state keys changed for parameter: {set(target)} != {set(saved)}")
                    for key,value in saved.items():
                        current=target[key]
                        if torch.is_tensor(value):
                            if not torch.is_tensor(current) or current.shape!=value.shape or current.dtype!=value.dtype:
                                raise RuntimeError(f"optimizer tensor layout changed at {key}")
                            current.copy_(value)
                        else:target[key]=copy.deepcopy(value)
                    state_entries+=1
            if len(opt.param_groups)!=len(cpu_snapshot["optimizer_groups"]):raise RuntimeError("optimizer group count changed")
            for group,saved_group in zip(opt.param_groups,cpu_snapshot["optimizer_groups"],strict=True):
                for key,value in saved_group.items():group[key]=copy.deepcopy(value)
            trainer.lr_scheduler.load_state_dict(copy.deepcopy(cpu_snapshot["scheduler"]))
            random.setstate(cpu_snapshot["rng"]["python"])
            import numpy as np
            np.random.set_state(cpu_snapshot["rng"]["numpy"])
            torch.set_rng_state(cpu_snapshot["rng"]["torch_cpu"])
            torch.cuda.set_rng_state_all(cpu_snapshot["rng"]["torch_cuda"])
            trainer.optimizer.zero_grad(set_to_none=True);trainer.model.zero_grad(set_to_none=True)
            trainer._step=0;trainer._buffered_inputs=None
            # Compare every trainable parameter and every AdamW state tensor exactly before updating.
            parameter_exact=True;buffer_exact=True;optimizer_exact=True
            for name,p in current_params.items():
                if not torch.equal(p.detach().cpu(),cpu_snapshot["params"][name]):parameter_exact=False;break
            for name,b in current_buffers.items():
                if not torch.equal(b.detach().cpu(),cpu_snapshot["buffers"][name]):buffer_exact=False;break
            for group in opt.param_groups:
                for p in group["params"]:
                    saved=cpu_snapshot["optimizer"][id(p)];current=opt.state[p]
                    for key,value in saved.items():
                        actual=current[key]
                        if torch.is_tensor(value):
                            if not torch.equal(actual.detach().cpu(),value):optimizer_exact=False;break
                        elif actual!=value:optimizer_exact=False;break
                    if not optimizer_exact:break
                if not optimizer_exact:break
            scheduler_exact=(trainer.lr_scheduler.state_dict()==cpu_snapshot["scheduler"])
            rng_exact=(random.getstate()==cpu_snapshot["rng"]["python"] and np.array_equal(np.random.get_state()[1],cpu_snapshot["rng"]["numpy"][1])
                and torch.equal(torch.get_rng_state(),cpu_snapshot["rng"]["torch_cpu"])
                and all(torch.equal(a.cpu(),b) for a,b in zip(torch.cuda.get_rng_state_all(),cpu_snapshot["rng"]["torch_cuda"],strict=True)))
            restore_payload={"status":"PASS" if all((parameter_exact,buffer_exact,optimizer_exact,scheduler_exact,rng_exact)) else "FAIL",
                "branch_id":branch_id,"process_id":os.getpid(),"same_python_process":True,"restore_mode":"in_memory_full_state_copy",
                "global_step_before_update":20,"parameters_exact":parameter_exact,"buffers_exact":buffer_exact,
                "optimizer_all_state_exact":optimizer_exact,"optimizer_state_entries":state_entries,
                "scheduler_exact":scheduler_exact,"rng_exact":rng_exact,"restore_seconds":time.time()-restore_t0,
                "lr":float(opt.param_groups[0]["lr"])}
            writej(BATCH_OUT/"in_process_restore_checks"/f"{branch_id}.json",restore_payload)
            event("SAME_PROCESS_FULL_STATE_RESTORE",**restore_payload)
            if restore_payload["status"]!="PASS":raise RuntimeError(f"same-process restore failed for {branch_id}: {restore_payload}")
            trainer._task19_resume_start=time.time()
            trainer.train()
        trainer.accelerator.wait_for_everyone()
        if int(trainer.state.global_step)!=21:raise RuntimeError(f"expected resumed step21, got {trainer.state.global_step}")
        cp=trainer_dir/"checkpoint-21"
        if not cp.is_dir() or not (cp/"config.json").is_file():raise RuntimeError(f"branch model checkpoint missing: {cp}")
        if not (out/"branch_train_step_metrics.json").is_file():raise RuntimeError("branch step metrics missing")
        dist.barrier()
        if rank==0:
            met=json.loads((out/"branch_train_step_metrics.json").read_text(encoding="utf-8"))
            branch_result={"status":"BRANCH_UPDATE_COMPLETE","branch_id":branch_id,"batch_id":bid,
                "source_checkpoint":str(STEP20),"restore_checkpoint":str(RESTORE_CHECKPOINT),"branch_checkpoint":str(cp),
                "global_step_before":20,"global_step_after":21,"restored_lr":1e-6,"trainer_step":int(trainer.state.global_step),
                "branch_metrics":met,"model_weights_only_checkpoint":True,"source_checkpoint_untouched":True,
                "aba_sequence_index":sequence_index+1,"same_python_process":True}
            writej(out/"branch_train_result.json",branch_result)
            sequence_rows.append({"branch_id":branch_id,"checkpoint":str(cp),"update_norm":met["rank_updates"][0]["parameter_update_norm_global"],
                "gradient_norm":met["rank_updates"][0]["gradient_norm_global"],"max_abs_delta":met["rank_updates"][0]["parameter_update_max_abs"],
                "coverage_status":"PASS","reward0":met["reward_0"],"reward1":met["reward_1"],"mixed_groups":met["mixed_reward_groups"]})
            writej(out/"TASK27_BRANCH_PROGRESS.json",{"status":"IN_PROGRESS","same_python_process":True,"completed_branches":sequence_rows})
            event("BRANCH_UPDATE_COMPLETE",branch_id=branch_id,checkpoint=str(cp),global_step=21,sequence_index=sequence_index+1)
        trainer.accelerator.wait_for_everyone()
    if rank==0:
        writej(out/"TASK27_BRANCH_PROGRESS.json",{"status":"SINGLE_BRANCH_PROCESS_COMPLETE" if len(branch_ids)==1 else "SAME_PROCESS_BRANCH_PAIR_COMPLETE","same_python_process":True,
            "restore_checkpoint":str(RESTORE_CHECKPOINT),"sequence":branch_ids,"completed_branches":sequence_rows})
        event("SAME_PROCESS_BRANCH_PAIR_COMPLETE",branches=[x["branch_id"] for x in sequence_rows],same_python_process=True)
    trainer.accelerator.wait_for_everyone()

if __name__=="__main__":
    main()
