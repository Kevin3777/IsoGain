import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_task30_a_r3 as r3
import bench_task30_r3_perf as perf


def compare_dicts(ref, cur):
    sq_diff = 0.0
    sq_ref = 0.0
    sq_cur = 0.0
    dot = 0.0
    for k in ref:
        a = ref[k].double()
        b = cur[k].double()
        d = b - a
        sq_diff += float((d * d).sum().item())
        sq_ref += float((a * a).sum().item())
        sq_cur += float((b * b).sum().item())
        dot += float((a * b).sum().item())
    rel_l2 = (sq_diff ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    cos = dot / max((sq_ref ** 0.5) * (sq_cur ** 0.5), 1e-12)
    norm_ratio = (sq_cur ** 0.5) / max(sq_ref ** 0.5, 1e-12)
    return { relative_l2: rel_l2, cosine: cos, norm_ratio: norm_ratio}


def adamw_delta(init_state, grads_cpu, lr=1e-6, weight_decay=0.0):
    params = []
    for k, v in init_state.items():
        p = v.clone().detach().float().requires_grad_(True)
        p.grad = grads_cpu[k].clone().detach().float()
        params.append((k, p))
    opt = torch.optim.AdamW([p for _, p in params], lr=lr, weight_decay=weight_decay)
    opt.step()
    deltas = {}
    for k, p in params:
        deltas[k] = (p.detach() - init_state[k].float()).cpu()
    return deltas


def main():
    model_path = "/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/models/Qwen3-1.7B-Base"
    questions_path = "/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task30_b_screen/task30_b_screen_questions.json"
    out_dir = Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task30_a_engine/repair_r3")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    questions = r3.load_questions(questions_path)
    
    llm = LLM(
        model=model_path,
        dtype='bfloat16',
        seed=42,
        max_model_len=1024,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.35,
        max_num_seqs=64,
        disable_log_stats=True,
        enforce_eager=True,
        enable_sleep_mode=True,
    )
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=512, n=8, seed=42)
    # Use 8 questions * 8 = 64 rollouts
    batch_q = questions[:8]
    prompts = [(q.prompt if hasattr(q, 'prompt') else q['prompt']) for q in batch_q]
    outputs = llm.generate(prompts, sp)
    items = []
    for q, out in zip(batch_q, outputs):
        rewards = [float(r3.load_scorer().score('C2', o.text, q.get('answer', q.get('gold', '')))[2]) for o in out.outputs]
        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
        if std_r < 1e-6:
            continue
        for o, r in zip(out.outputs, rewards):
            adv = (r - mean_r) / (std_r + 1e-6)
            p_ids = list(out.prompt_token_ids)
            c_ids = list(o.token_ids)
            if len(c_ids) > 0:
                items.append({'prompt_ids': p_ids, 'comp_ids': c_ids, 'adv': adv})
    llm.sleep(level=2)
    del llm
    torch.cuda.empty_cache()
    
    # Keep 32 items (multiple of 16) with non-zero adv
    items = [it for it in items if abs(it['adv']) > 1e-6][:32]
    total_tokens = sum(len(it['comp_ids']) for it in items)
    print(json.dumps({event: DIAG_BATCH, items: len(items), total_tokens: total_tokens}))

    # 1. FP32 model
    model_fp32 = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32, device_map=cuda)
    model_fp32.train()
    init_state = {k: v.detach().cpu().clone() for k, v in model_fp32.named_parameters() if v.requires_grad}
    
    _, _, g_fp32_mb1 = perf.run_backward_timed(model_fp32, items, pad_id, mb=1, total=total_tokens, fp32_accum=True)
    _, _, g_fp32_mb16 = perf.run_backward_timed(model_fp32, items, pad_id, mb=16, total=total_tokens, fp32_accum=True)
    
    del model_fp32
    torch.cuda.empty_cache()

    # 2. BF16 model (default sdpa)
    model_bf16 = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map=cuda)
    model_bf16.train()
    _, _, g_bf16_mb1 = perf.run_backward_timed(model_bf16, items, pad_id, mb=1, total=total_tokens, fp32_accum=True)
    _, _, g_bf16_mb16 = perf.run_backward_timed(model_bf16, items, pad_id, mb=16, total=total_tokens, fp32_accum=True)
    del model_bf16
    torch.cuda.empty_cache()

    res = {
        fp32_mb1_vs_fp32_mb16: compare_dicts(g_fp32_mb1, g_fp32_mb16),
        bf16_mb1_vs_bf16_mb16: compare_dicts(g_bf16_mb1, g_bf16_mb16),
        bf16_mb16_vs_fp32_mb16: compare_dicts(g_fp32_mb16, g_bf16_mb16),
        bf16_mb1_vs_fp32_mb1: compare_dicts(g_fp32_mb1, g_bf16_mb1),
        bf16_mb16_vs_fp32_mb1: compare_dicts(g_fp32_mb1, g_bf16_mb16),
    }

    # 3. AdamW update comparison
    d_fp32_mb1 = adamw_delta(init_state, g_fp32_mb1)
    d_fp32_mb16 = adamw_delta(init_state, g_fp32_mb16)
    d_bf16_mb16 = adamw_delta(init_state, g_bf16_mb16)
    res[adamw_bf16_mb16_vs_fp32_mb1] = compare_dicts(d_fp32_mb1, d_bf16_mb16)
    res[adamw_bf16_mb16_vs_fp32_mb16] = compare_dicts(d_fp32_mb16, d_bf16_mb16)
    res[adamw_fp32_mb16_vs_fp32_mb1] = compare_dicts(d_fp32_mb1, d_fp32_mb16)

    print(json.dumps({event: DIAG_RESULTS, results: res}, indent=2))


if __name__ == "__main__":
    main()
