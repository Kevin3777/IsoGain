#!/usr/bin/env python3
"""Task30-A 500-step formal training entrypoint (reuses repair_r3/train_task30_a_r3.py core)."""
import argparse, gzip, shutil
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

REPAIR_DIR = Path(__file__).resolve().parent
if str(REPAIR_DIR) not in sys.path:
    sys.path.insert(0, str(REPAIR_DIR))

import train_task30_a_r3 as r3


def parse_step_set(s: str) -> set[int]:
    if not s or not s.strip():
        return set()
    return {int(x.strip()) for x in s.split(',') if x.strip()}


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model_path', required=True)
    p.add_argument('--questions_path', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--group_size', type=int, default=8)
    p.add_argument('--microbatch_size', type=int, default=16)
    p.add_argument('--max_num_seqs', type=int, default=256)
    p.add_argument('--max_tokens', type=int, default=1024)
    p.add_argument('--max_model_len', type=int, default=4096)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=36127)
    p.add_argument('--max_attempts', type=int, default=1000)
    p.add_argument('--verify_microbatch_invariance', action='store_true')
    p.add_argument('--grad_rel_tol', type=float, default=0.10)
    p.add_argument('--logprob_mae_tol', type=float, default=0.10)
    p.add_argument('--checkpoint_steps', type=str, default='0,10,20,50,100,150,200,300,400,500')
    p.add_argument('--recovery_steps', type=str, default='50,100,200,300,400,500')
    p.add_argument('--resume_from', type=str, default='')
    p.add_argument('--preflight_only', action='store_true')
    return p.parse_args()


def save_checkpoint_weights(model, tokenizer, out_dir: Path, step: int):
    ckpt_dir = out_dir / 'checkpoints' / f'step_{step}'
    r3.write_snapshot(model, tokenizer, ckpt_dir)
    r3.event('CHECKPOINT_SAVED', step=step, path=str(ckpt_dir))
    return str(ckpt_dir)


def save_full_recovery(model, tokenizer, masters, optimizer, out_dir: Path, step: int, cursor: int, attempt: int, args):
    import torch
    rec_dir = out_dir / 'recovery' / f'step_{step}'
    r3.write_snapshot(model, tokenizer, rec_dir)
    torch.save({
        'step': step,
        'cursor': cursor,
        'attempt': attempt,
        'masters': [m.detach().cpu() for m in masters],
        'optimizer': optimizer.state_dict(),
        'args': vars(args),
        'rng_python': random.getstate(),
        'rng_torch': torch.get_rng_state(),
        'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, rec_dir / 'trainer_state.pt')
    r3.event('RECOVERY_SAVED', step=step, cursor=cursor, attempt=attempt, path=str(rec_dir))
    return str(rec_dir)


def load_full_recovery(rec_dir: Path, model, masters, optimizer):
    import torch
    state = torch.load(rec_dir / 'trainer_state.pt', map_location='cpu', weights_only=False)
    for m, saved_m in zip(masters, state['masters']):
        m.data.copy_(saved_m.to(m.device, dtype=m.dtype))
    with torch.no_grad():
        for p, m in zip(model.parameters(), masters):
            p.copy_(m.to(p.dtype))
    optimizer.load_state_dict(state['optimizer'])
    if 'rng_python' in state:
        random.setstate(state['rng_python'])
    if 'rng_torch' in state:
        torch.set_rng_state(state['rng_torch'])
    if state.get('rng_cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['rng_cuda'])
    return int(state['step']), int(state['cursor']), int(state['attempt'])


def main():
    args = arguments()
    ckpt_steps = parse_step_set(args.checkpoint_steps)
    rec_steps = parse_step_set(args.recovery_steps)
    questions = r3.load_questions(args.questions_path)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        r3.event('PREFLIGHT_OK', questions=len(questions), steps=args.steps, batch_size=args.batch_size,
                 group_size=args.group_size, microbatch_size=args.microbatch_size,
                 checkpoint_steps=sorted(ckpt_steps), recovery_steps=sorted(rec_steps))
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rpc = r3.load_scorer()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    snapshot = out / 'sync_snapshot'
    init_model_path = args.resume_from if args.resume_from else args.model_path
    model = AutoModelForCausalLM.from_pretrained(
        init_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',
        local_files_only=True,
        trust_remote_code=False,
    )
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    r3.write_snapshot(model, tokenizer, snapshot)

    llm = LLM(
        model=str(snapshot),
        tokenizer=str(snapshot),
        dtype='bfloat16',
        trust_remote_code=False,
        gpu_memory_utilization=0.35,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enable_sleep_mode=True,
        enable_prefix_caching=False,
        enforce_eager=True,
        seed=args.seed,
    )
    probe_names = [n for n, p in model.named_parameters() if p.numel() > 0 and (n in ('model.embed_tokens.weight', 'model.norm.weight') or n.endswith('.mlp.down_proj.weight'))]
    spec = {n: [0, dict(model.named_parameters())[n].numel() - 1] for n in probe_names}
    r3.sync_check(llm, model, spec)
    llm.sleep(level=2)
    model = model.to('cuda')
    params = list(model.parameters())
    masters = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    optimizer = torch.optim.AdamW(masters, lr=args.lr, weight_decay=0.0, foreach=False)

    step, cursor, attempt = 0, 0, 0
    if args.resume_from:
        step, cursor, attempt = load_full_recovery(Path(args.resume_from), model, masters, optimizer)
        r3.write_snapshot(model, tokenizer, snapshot)
        r3.event('RESUMED_FROM_RECOVERY', path=args.resume_from, step=step, cursor=cursor, attempt=attempt)
    elif 0 in ckpt_steps:
        save_checkpoint_weights(model, tokenizer, out, 0)

    metrics = []
    mbcheck = None
    buffer_path = out / 'rolling_all_correct_buffer.jsonl.gz'

    while step < args.steps and attempt < args.max_attempts:
        start = time.perf_counter()
        sync_start = time.perf_counter()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        llm.wake_up(tags=['weights'])
        llm.collective_rpc('reload_weights')
        r3.sync_check(llm, model, spec)
        llm.wake_up(tags=['kv_cache'])
        sync_s = time.perf_counter() - sync_start
        r3.event('WEIGHT_SYNC_COMPLETED', policy_step=step, seconds=sync_s)

        batch = [questions[(cursor + i) % len(questions)] for i in range(args.batch_size)]
        cursor += args.batch_size
        t = time.perf_counter()
        items, groups = r3.collect_rollouts(llm, tokenizer, batch, args, rpc, attempt)
        rollout_s = time.perf_counter() - t
        llm.sleep(level=2)
        attempt += 1

        all_correct_records = []
        gs = args.group_size
        for idx, (q, g) in enumerate(zip(batch, groups)):
            if g == gs:
                grp_items = items[idx * gs : (idx + 1) * gs]
                all_correct_records.append({
                    'question_id': q['id'],
                    'policy_step': step,
                    'attempt': attempt,
                    'group_size': gs,
                    'group_correct': g,
                    'rollouts': [
                        {
                            'rollout_index': r_i,
                            'ids': it.get('ids', []),
                            'prompt_len': it.get('prompt_len', 0),
                            'sampled_lp': it.get('sampled_lp', []),
                            'reward': it.get('reward', 1.0),
                            'adv': it.get('adv', 0.0),
                            'semantic_correct': it.get('semantic_correct', True),
                            'format_valid': it.get('format_valid', True),
                            'finish_reason': it.get('finish_reason', 'stop'),
                        }
                        for r_i, it in enumerate(grp_items)
                    ],
                })
        if all_correct_records:
            with gzip.open(buffer_path, 'at', encoding='utf-8') as bf:
                for rec in all_correct_records:
                    bf.write(json.dumps(rec, ensure_ascii=False) + '\n')

        mixed = sum(0 < g < args.group_size for g in groups)
        r3.event('ROLLOUT_COMPLETED', policy_step=step, attempt=attempt, rollouts=len(items),
                 all_correct=len(all_correct_records), seconds=rollout_s)
        r3.event('REWARD_COMPLETED', policy_step=step, mixed_groups=mixed, group_correct=groups)
        if mixed == 0:
            r3.event('SKIP_ZERO_SIGNAL', attempt=attempt)
            continue

        total = sum(len(x['ids']) - x['prompt_len'] for x in items)
        if args.verify_microbatch_invariance and mbcheck is None:
            mbcheck = r3.check_microbatch(model, items, tokenizer.pad_token_id, args.microbatch_size, args.grad_rel_tol)

        t = time.perf_counter()
        m = r3.backward_batch(model, items, tokenizer.pad_token_id, args.microbatch_size, total)
        r3.event('BACKWARD_COMPLETED', **m)
        if m['raw_logprob_mae'] > args.logprob_mae_tol:
            raise RuntimeError('Sampler/trainer raw logprob mismatch')

        optimizer.zero_grad(set_to_none=True)
        for p, master in zip(params, masters):
            if p.grad is not None:
                master.grad = p.grad.detach().float()
        gn = float(torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True))
        if not math.isfinite(gn) or gn <= 0:
            raise RuntimeError('No finite nonzero gradient')

        optimizer.step()
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        changed = 0
        changed_probe = None
        with torch.no_grad():
            for name, p, master in zip([n for n, _ in model.named_parameters()], params, masters):
                new = master.to(p.dtype)
                unequal = new.ne(p)
                num = int(unequal.sum().item())
                changed += num
                if changed_probe is None and num and name in spec:
                    idx = int(unequal.reshape(-1).to(torch.uint8).argmax().item())
                    spec[name] = sorted(set(spec[name] + [idx]))
                    changed_probe = name
                p.copy_(new)
        if changed <= 0 or changed_probe is None:
            raise RuntimeError('Update not observable in BF16 worker-comparable parameters')

        step += 1
        train_s = time.perf_counter() - t
        r3.event('OPTIMIZER_STEP_COMPLETED', step=step, grad_norm=gn, changed_bf16_elements=changed, changed_probe=changed_probe)

        t = time.perf_counter()
        r3.write_snapshot(model, tokenizer, snapshot)
        save_s = time.perf_counter() - t

        if step in ckpt_steps:
            save_checkpoint_weights(model, tokenizer, out, step)
        if step in rec_steps:
            save_full_recovery(model, tokenizer, masters, optimizer, out, step, cursor, attempt, args)

        m.update(
            step=step, attempt=attempt, mixed_groups=mixed, rollouts=len(items),
            all_correct_groups=len(all_correct_records),
            mean_reward=sum(x['reward'] for x in items) / len(items),
            truncated=sum(x['finish_reason'] == 'length' for x in items),
            rollout_s=rollout_s, train_s=train_s, sync_s=sync_s, snapshot_s=save_s,
            step_s=time.perf_counter() - start, grad_norm=gn, changed_bf16_elements=changed,
            peak_trainer_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        metrics.append(m)
        r3.event('STEP_METRICS', **m)
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(m) + '\n')

    if step != args.steps:
        raise RuntimeError(f'Reached step={step} < target steps={args.steps} after {attempt} attempts')

    summary = {
        'status': 'COMPLETED',
        'steps_completed': step,
        'attempts': attempt,
        'rolling_all_correct_buffer': str(buffer_path),
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    r3.event('TRAINING_COMPLETED', **summary)


if __name__ == '__main__':
    main()
