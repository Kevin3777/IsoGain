import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

REPAIR_DIR = Path(__file__).resolve().parent
if str(REPAIR_DIR) not in sys.path:
    sys.path.insert(0, str(REPAIR_DIR))

import train_task30_a_r3 as r3


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', required=True)
    p.add_argument('--questions_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--group_size', type=int, default=8)
    p.add_argument('--max_tokens', type=int, default=512)
    p.add_argument('--max_model_len', type=int, default=1024)
    p.add_argument('--max_num_seqs', type=int, default=128)
    p.add_argument('--max_attempts', type=int, default=16)
    p.add_argument('--microbatches', type=str, default='2,4,8,16,32')
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def padding_stats(items, mb):
    valid_tokens = sum(len(x['ids']) - x['prompt_len'] for x in items)
    padded_tokens = 0
    for i in range(0, len(items), mb):
        chunk = items[i:i + mb]
        max_len = max(len(x['ids']) for x in chunk)
        padded_tokens += len(chunk) * max_len
    waste = (padded_tokens - valid_tokens) / padded_tokens if padded_tokens > 0 else 0.0
    return {
        'valid_tokens': valid_tokens,
        'padded_tokens': padded_tokens,
        'padding_waste_ratio': waste,
    }


def compare_grads(ref_grads, cur_grads):
    diff, norm_ref, norm_cur, dot = 0.0, 0.0, 0.0, 0.0
    for name, a in ref_grads.items():
        b = cur_grads.get(name)
        if b is None:
            raise RuntimeError(f'Missing grad for {name}')
        diff += (a - b).square().sum().item()
        norm_ref += a.square().sum().item()
        norm_cur += b.square().sum().item()
        dot += (a * b).sum().item()
    if norm_ref <= 0 or norm_cur <= 0:
        return {'gradient_relative_l2': float('nan'), 'gradient_cosine': float('nan'), 'gradient_norm_ratio': float('nan')}
    return {
        'gradient_relative_l2': math.sqrt(diff / norm_ref),
        'gradient_cosine': dot / math.sqrt(norm_ref * norm_cur),
        'gradient_norm_ratio': math.sqrt(norm_cur / norm_ref),
    }


def run_backward_timed(model, items, pad_id, mb, total, fp32_accum=False):
    model.zero_grad(set_to_none=True)
    fp32_grads = {} if fp32_accum else None
    fwd_s = 0.0
    bwd_s = 0.0
    tokens = 0
    for i in range(0, len(items), mb):
        chunk = items[i:i + mb]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ids, mask, pos, target, adv, sampled = r3.prepare_batch(chunk, pad_id, model.device)
        lp = r3.selected_logprobs(model, ids, mask, pos, target)
        if not torch.isfinite(lp).all():
            raise RuntimeError('Nonfinite logprobs')
        ratio = torch.exp(lp - lp.detach())
        loss = -(ratio * adv).sum() / total
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        fwd_s += t1 - t0
        bwd_s += t2 - t1
        tokens += len(target)
        if fp32_accum:
            for name, p in model.named_parameters():
                if p.grad is not None:
                    g = p.grad.detach().float().cpu()
                    if name in fp32_grads:
                        fp32_grads[name].add_(g)
                    else:
                        fp32_grads[name] = g.clone()
            model.zero_grad(set_to_none=True)
    if tokens != total:
        raise RuntimeError('Token denominator mismatch')
    if not fp32_accum:
        fp32_grads = {
            name: p.grad.detach().float().cpu().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        model.zero_grad(set_to_none=True)
    return fwd_s, bwd_s, fp32_grads


def time_optimizer_step(params, masters, optimizer, grads_cpu, device):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for (name, _), master in zip(params, masters):
        g = grads_cpu.get(name)
        if g is not None:
            master.grad = g.to(device=device, dtype=torch.float32)
    torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main():
    args = parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    questions = r3.load_questions(args.questions_path)
    rpc = r3.load_scorer()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    snapshot = out / 'rollout_snapshot'

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa'
    )
    r3.write_snapshot(model, tokenizer, snapshot)

    t0 = time.perf_counter()
    llm = LLM(
        model=str(snapshot),
        dtype='bfloat16',
        tensor_parallel_size=1,
        gpu_memory_utilization=0.35,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_sleep_mode=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        trust_remote_code=False,
        seed=args.seed,
    )
    r3.event('BENCH_VLLM_INIT', seconds=time.perf_counter() - t0)

    # Collect one frozen rollout batch with nonzero learning signal
    items = None
    cursor = 0
    for attempt in range(args.max_attempts):
        batch = [questions[(cursor + i) % len(questions)] for i in range(args.batch_size)]
        cursor += args.batch_size
        t_r = time.perf_counter()
        cand_items, groups = r3.collect_rollouts(llm, tokenizer, batch, args, rpc, attempt)
        mixed = sum(0 < g < args.group_size for g in groups)
        r3.event('BENCH_ROLLOUT', attempt=attempt, rollouts=len(cand_items), mixed_groups=mixed, seconds=time.perf_counter() - t_r)
        if mixed > 0:
            items = cand_items
            break
    if items is None:
        raise RuntimeError('Failed to collect nonzero-signal rollout batch')

    llm.sleep(level=2)
    model.cuda()
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    named_params = list(model.named_parameters())
    masters = [torch.nn.Parameter(p.detach().float().clone()) for _, p in named_params]
    optimizer = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0, foreach=False)

    pad_id = tokenizer.pad_token_id
    total_valid = sum(len(x['ids']) - x['prompt_len'] for x in items)
    r3.event('BENCH_FROZEN_BATCH', rollouts=len(items), valid_tokens=total_valid)

    # 1. Reference FP32 gradient accumulation at mb=1
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fwd_ref, bwd_ref, fp32_ref_grads = run_backward_timed(model, items, pad_id, 1, total_valid, fp32_accum=True)
    r3.event('BENCH_FP32_REF_DONE', mb=1, forward_seconds=fwd_ref, backward_seconds=bwd_ref)

    # 2. BF16 gradient accumulation at mb=1 vs FP32 ref
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fwd_bf16_1, bwd_bf16_1, bf16_1_grads = run_backward_timed(model, items, pad_id, 1, total_valid, fp32_accum=False)
    cmp_bf16_1 = compare_grads(fp32_ref_grads, bf16_1_grads)
    r3.event('BENCH_BF16_MB1_VS_FP32_REF', mb=1, **cmp_bf16_1)

    results = {
        'rollouts': len(items),
        'valid_tokens': total_valid,
        'bf16_mb1_vs_fp32_ref': cmp_bf16_1,
        'microbatches': [],
    }

    mbs = [int(x.strip()) for x in args.microbatches.split(',') if x.strip()]
    for mb in mbs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pstats = padding_stats(items, mb)
        rec = {'microbatch': mb, **pstats, 'oom': False}
        try:
            fwd_s, bwd_s, bf16_grads = run_backward_timed(model, items, pad_id, mb, total_valid, fp32_accum=False)
            peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
            peak_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
            opt_s = time_optimizer_step(named_params, masters, optimizer, bf16_grads, model.device)
            train_s = fwd_s + bwd_s + opt_s
            cmp_bf16 = compare_grads(fp32_ref_grads, bf16_grads)

            # Also check FP32 accumulation at this mb to isolate BF16 accumulation error
            _, _, fp32_mb_grads = run_backward_timed(model, items, pad_id, mb, total_valid, fp32_accum=True)
            cmp_fp32 = compare_grads(fp32_ref_grads, fp32_mb_grads)

            rec.update({
                'forward_seconds': fwd_s,
                'backward_seconds': bwd_s,
                'optimizer_seconds': opt_s,
                'train_seconds': train_s,
                'valid_tokens_per_second': total_valid / train_s if train_s > 0 else 0.0,
                'peak_allocated_gib': peak_alloc,
                'peak_reserved_gib': peak_res,
                **cmp_bf16,
                'fp32_accum_relative_l2': cmp_fp32['gradient_relative_l2'],
                'fp32_accum_cosine': cmp_fp32['gradient_cosine'],
            })
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if 'out of memory' in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                rec['oom'] = True
                rec['error'] = str(e).splitlines()[0]
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
            else:
                raise
        r3.event('BENCH_MB_RESULT', **rec)
        results['microbatches'].append(rec)

    (out / 'bench_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    r3.event('BENCH_COMPLETED', output=str(out / 'bench_results.json'))


if __name__ == '__main__':
    main()
