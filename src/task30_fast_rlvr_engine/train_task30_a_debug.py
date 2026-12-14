import argparse
import gc
import json
import os
import re
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams


def extract_boxed_answer(text: str) -> str:
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    if matches:
        return matches[-1].strip()
    return ""


def verify_math_answer(response: str, ground_truth: str) -> float:
    pred = extract_boxed_answer(response)
    if not pred:
        return 0.0
    return 1.0 if pred == str(ground_truth).strip() else 0.0


def chunked_selected_log_probs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute selected token log-probs in token chunks without materializing full FP32 logits."""
    # logits: [B, T, V], target_ids: [B, T]
    B, T, _ = logits.shape
    out = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        chunk_logits = logits[:, start:end, :].float()
        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature
        chunk_lp = F.log_softmax(chunk_logits, dim=-1)
        chunk_target = target_ids[:, start:end].unsqueeze(-1)
        selected = chunk_lp.gather(-1, chunk_target).squeeze(-1)
        out.append(selected)
    return torch.cat(out, dim=1)


def compute_microbatch_loss_and_grad(
    model,
    items: List[Dict],
    pad_id: int,
    microbatch_size: int,
    total_valid_tokens: int,
    clip_eps: float = 0.2,
    temperature: float = 1.0,
) -> Tuple[float, float, float]:
    """Run forward/backward over microbatches with DAPO global token normalization."""
    model.zero_grad(set_to_none=True)
    total_loss_val = 0.0
    ratios_all = []
    clipped_count = 0
    total_tok_count = 0

    for i in range(0, len(items), microbatch_size):
        mb = items[i : i + microbatch_size]
        max_len = max(len(x["full_ids"]) for x in mb)
        bsz = len(mb)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=model.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=model.device)
        target_ids = torch.zeros((bsz, max_len - 1), dtype=torch.long, device=model.device)
        loss_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=model.device)
        adv_tensor = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=model.device)

        for row, x in enumerate(mb):
            ids = x["full_ids"]
            L = len(ids)
            p_len = x["prompt_len"]
            input_ids[row, :L] = torch.tensor(ids, dtype=torch.long, device=model.device)
            attn_mask[row, :L] = 1
            target_ids[row, : L - 1] = input_ids[row, 1:L]
            if L > p_len:
                loss_mask[row, p_len - 1 : L - 1] = 1.0
                adv_tensor[row, p_len - 1 : L - 1] = float(x["advantage"])

        outputs = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        shift_logits = outputs.logits[:, :-1, :]
        new_lp = chunked_selected_log_probs(shift_logits, target_ids, temperature=temperature)

        # On-policy old_logprob consistency: detach current policy log-probs
        old_lp = new_lp.detach()
        ratio = torch.exp(new_lp - old_lp)
        unclipped = ratio * adv_tensor
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tensor
        pg_loss = -torch.min(unclipped, clipped) * loss_mask

        mb_loss = pg_loss.sum() / float(total_valid_tokens)
        mb_loss.backward()
        total_loss_val += float(mb_loss.item())

        valid_bool = loss_mask > 0
        if valid_bool.any():
            r_valid = ratio[valid_bool].detach()
            ratios_all.append(r_valid)
            clipped_count += int(((r_valid < 1.0 - clip_eps) | (r_valid > 1.0 + clip_eps)).sum().item())
            total_tok_count += int(valid_bool.sum().item())

    mean_ratio = float(torch.cat(ratios_all).mean().item()) if ratios_all else 1.0
    clip_frac = float(clipped_count / max(1, total_tok_count))
    return total_loss_val, mean_ratio, clip_frac


def verify_microbatch_invariance(
    model,
    items: List[Dict],
    pad_id: int,
    total_valid_tokens: int,
    microbatch_size: int,
) -> float:
    """Verify that microbatching produces identical gradients to full-batch (within bf16/fp32 tol)."""
    if len(items) <= 1:
        return 0.0
    sub_items = items[: min(len(items), max(2, microbatch_size))]
    sub_valid = sum(max(0, len(x["full_ids"]) - x["prompt_len"]) for x in sub_items)
    if sub_valid == 0:
        return 0.0

    model.eval()
    compute_microbatch_loss_and_grad(model, sub_items, pad_id, len(sub_items), sub_valid)
    grad_full = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    compute_microbatch_loss_and_grad(model, sub_items, pad_id, 1, sub_valid)
    grad_mb1 = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    max_diff = 0.0
    for gf, gm in zip(grad_full, grad_mb1):
        diff = float((gf - gm).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    model.zero_grad(set_to_none=True)
    model.train()
    return max_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/models/Qwen3-0.6B-Base")
    parser.add_argument("--output_dir", type=str, default="artifacts/p1b1_v2/task30_a_engine/debug_run")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--microbatch_size", type=int, default=8)
    parser.add_argument("--max_num_seqs", type=int, default=128)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--verify_microbatch_invariance", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts_data = [
        {"prompt": "Solve: What is 15 + 27? Put your final answer in \\boxed{}.", "answer": "42"},
        {"prompt": "Solve: What is 12 * 11? Put your final answer in \\boxed{}.", "answer": "132"},
        {"prompt": "Solve: What is 100 - 37? Put your final answer in \\boxed{}.", "answer": "63"},
        {"prompt": "Solve: What is 144 / 12? Put your final answer in \\boxed{}.", "answer": "12"},
    ]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.35,
        max_num_seqs=args.max_num_seqs,
        dtype="bfloat16",
        trust_remote_code=True,
        enforce_eager=True,
    )
    t_vllm_init = time.perf_counter() - t0
    sampling_params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=args.max_tokens, n=args.group_size)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).cuda()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    metrics_log = []
    for step in range(args.steps):
        step_t0 = time.perf_counter()
        batch_prompts = [prompts_data[(step * args.batch_size + i) % len(prompts_data)] for i in range(args.batch_size)]
        raw_prompts = [x["prompt"] for x in batch_prompts]

        t_roll0 = time.perf_counter()
        outputs = llm.generate(raw_prompts, sampling_params)
        t_rollout = time.perf_counter() - t_roll0

        items = []
        rewards_all = []
        for p_idx, out in enumerate(outputs):
            prompt_ids = tokenizer.encode(raw_prompts[p_idx], add_special_tokens=True)
            gt = batch_prompts[p_idx]["answer"]
            group_rewards = [verify_math_answer(cand.text, gt) for cand in out.outputs]
            mean_r = sum(group_rewards) / len(group_rewards)
            std_r = (sum((r - mean_r) ** 2 for r in group_rewards) / len(group_rewards)) ** 0.5
            for cand, r in zip(out.outputs, group_rewards):
                adv = (r - mean_r) / (std_r + 1e-6)
                comp_ids = list(cand.token_ids)
                items.append({
                    "full_ids": prompt_ids + comp_ids,
                    "prompt_len": len(prompt_ids),
                    "advantage": adv,
                    "reward": r,
                })
                rewards_all.append(r)

        total_valid_tokens = sum(max(0, len(x["full_ids"]) - x["prompt_len"]) for x in items)
        inv_diff = None
        if args.verify_microbatch_invariance and step == 0:
            inv_diff = verify_microbatch_invariance(
                model, items, tokenizer.pad_token_id, total_valid_tokens, args.microbatch_size
            )

        t_train0 = time.perf_counter()
        loss_val, mean_ratio, clip_frac = compute_microbatch_loss_and_grad(
            model, items, tokenizer.pad_token_id, args.microbatch_size, max(1, total_valid_tokens)
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        t_train = time.perf_counter() - t_train0

        step_info = {
            "step": step,
            "mean_reward": sum(rewards_all) / max(1, len(rewards_all)),
            "total_valid_tokens": total_valid_tokens,
            "loss": loss_val,
            "mean_ratio": mean_ratio,
            "clip_frac": clip_frac,
            "microbatch_invariance_max_diff": inv_diff,
            "t_rollout_s": round(t_rollout, 3),
            "t_train_s": round(t_train, 3),
            "t_step_s": round(time.perf_counter() - step_t0, 3),
        }
        metrics_log.append(step_info)
        print(f"[Step {step}] {json.dumps(step_info)}", flush=True)

    # Checkpoint save & independent reload torch.equal check
    ckpt_dir = os.path.join(args.output_dir, "ckpt_final")
    t_save0 = time.perf_counter()
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    t_save = time.perf_counter() - t_save0

    orig_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    del model, optimizer, llm
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16, trust_remote_code=True)
    reloaded_state = reloaded.state_dict()
    all_equal = all(torch.equal(orig_state[k], reloaded_state[k].cpu()) for k in orig_state)
    print(f"[Checkpoint] saved={ckpt_dir} t_save_s={t_save:.3f} torch_equal={all_equal}", flush=True)

    summary = {
        "model_path": args.model_path,
        "t_vllm_init_s": round(t_vllm_init, 3),
        "t_save_s": round(t_save, 3),
        "ckpt_torch_equal": all_equal,
        "steps": metrics_log,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
