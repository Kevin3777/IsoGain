import argparse
import copy
import gzip
import json
import math
import pathlib
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path("/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR")
T31 = ROOT / "artifacts/p1b1_v2/task31_forgetting_environment"
T32 = ROOT / "artifacts/p1b1_v2/task32_online_iso_gain"
sys.path.insert(0, str(T31 / "aligned_r1/src"))
sys.path.insert(0, str(T32 / "aligned_r5_2/src"))
sys.path.insert(0, str(T32 / "aligned_r5_2"))

import iso_gain_solver as solver
import adamw_mapping as amap
from rolling_anchor_buffer import RollingAnchorBuffer
import train_task32_aligned_r5_2 as r5
t31 = r5.t31


def load_gz_jsonl(path: pathlib.Path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def snapshot_cpu_grads(params):
    return [None if p.grad is None else p.grad.detach().float().cpu().clone() for p in params]


def grad_diff_metrics(g_ref, g_cur):
    sq_diff = 0.0
    sq_ref = 0.0
    sq_cur = 0.0
    dot = 0.0
    for a, b in zip(g_ref, g_cur):
        if a is None and b is None:
            continue
        va = torch.zeros_like(b) if a is None else a.reshape(-1).double()
        vb = torch.zeros_like(a) if b is None else b.reshape(-1).double()
        sq_diff += float(((va - vb) ** 2).sum().item())
        sq_ref += float((va ** 2).sum().item())
        sq_cur += float((vb ** 2).sum().item())
        dot += float((va * vb).sum().item())
    rel_l2 = (sq_diff ** 0.5) / max(sq_ref ** 0.5, 1e-30)
    cos = dot / max((sq_ref ** 0.5) * (sq_cur ** 0.5), 1e-30)
    return {
        "ref_norm": sq_ref ** 0.5,
        "cur_norm": sq_cur ** 0.5,
        "relative_l2": rel_l2,
        "cosine": cos,
    }


def build_runner_args(ckpt_dir: pathlib.Path, out_dir: pathlib.Path):
    r5_cfg = json.loads((ckpt_dir.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    _, task_cfg = r5.task31_run_config(pathlib.Path(r5_cfg["initial_checkpoint"]))
    seed = int(task_cfg["seed"])
    args = argparse.Namespace(
        run_id="T32-R5_2-val",
        model_path=str(ROOT / "models/Qwen3-0.6B-Base"),
        questions_path=str(T31 / "data/processed/train.jsonl"),
        output_dir=str(out_dir),
        lr=float(task_cfg["lr"]),
        target_steps=383,
        batch_size=64,
        group_size=8,
        response_normalization_length=2048,
        fixed_denominator=64 * 8 * 2048,
        max_response_length=2048,
        max_prompt_length=int(task_cfg["max_prompt_length"]),
        max_model_len=4096,
        max_num_seqs=128,
        gpu_memory_utilization=0.35,
        seed=seed,
        temperature=float(task_cfg["sampling"]["temperature"]),
        top_p=float(task_cfg["sampling"]["top_p"]),
        top_k=int(task_cfg["sampling"]["top_k"]),
        clip_range=0.2,
        objective_mode=task_cfg["objective_mode"],
        old_logprob_mode=task_cfg["old_logprob_mode"],
        clip_ratio_c=float(task_cfg["clip_ratio_c"]),
        log_ratio_clamp=task_cfg.get("log_ratio_clamp"),
        length_protection_mode="strict",
        micro_responses=int(task_cfg["micro_responses"]),
        save_every=1,
        permanent_steps="383",
        resume=False,
    )
    return task_cfg, args


def recover_historical_anchors(ckpt_dir: pathlib.Path, current_question_ids: set[str]):
    state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    anchor_index = state.get("anchor_index", {})
    buf_state = anchor_index.get("__task32_anchor_buffer_state__")
    if not isinstance(buf_state, dict):
        raise RuntimeError(f"Missing __task32_anchor_buffer_state__ in {ckpt_dir}/trainer_state.pt; keys={list(anchor_index.keys())[:10]}")
    buf = RollingAnchorBuffer.from_state_dict(buf_state)
    available = buf.select(current_question_ids, 383)
    anchors = available[-16:]
    anchor_ids = [str(a["question_id"]) for a in anchors]
    acq_steps = [int(a.get("acquisition_step", a.get("policy_step", -1))) for a in anchors]
    overlap = len(set(anchor_ids).intersection(current_question_ids))
    anchor_tokens = sum(len(a["reference_token_ids"]) for a in anchors)
    meta = {
        "anchor_count": len(anchors),
        "unique_anchor_count": len(set(anchor_ids)),
        "max_acquisition_step": max(acq_steps) if acq_steps else None,
        "min_acquisition_step": min(acq_steps) if acq_steps else None,
        "current_batch_overlap": overlap,
        "anchor_tokens": anchor_tokens,
        "anchor_ids": anchor_ids,
        "anchor_ages": [383 - s for s in acq_steps],
    }
    assert meta["anchor_count"] == 16, meta
    assert meta["unique_anchor_count"] == 16, meta
    assert meta["max_acquisition_step"] <= 382, meta
    assert meta["current_batch_overlap"] == 0, meta
    assert meta["anchor_tokens"] == 5904, meta
    return anchors, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu_preflight_only", action="store_true")
    cli = p.parse_args()

    ckpt_dir = T32 / "aligned_r5/runs/iso_gain_m2_r1/recovery/rolling_1"
    out_dir = T32 / "aligned_r5_2/reports"
    comp = json.loads((ckpt_dir / "complete.json").read_text())
    assert comp["complete"] is True and comp["step"] == 382, f"Unexpected complete.json: {comp}"

    task_cfg, args = build_runner_args(ckpt_dir, out_dir)
    batch_path = T32 / "aligned_r5/runs/iso_gain_m2_r1/rollouts/update_000383_attempt_000383.jsonl.gz"
    raw_items = load_gz_jsonl(batch_path)
    current_qids = {str(r["question_id"]) for r in raw_items}
    anchors, anchor_meta = recover_historical_anchors(ckpt_dir, current_qids)

    step383_ref = json.loads((T32 / "aligned_r5/runs/iso_gain_m2_r1/steps/step_000383.json").read_text())
    if "anchor_ids" in step383_ref:
        assert anchor_meta["anchor_ids"] == step383_ref["anchor_ids"], "Anchor IDs mismatch with step_000383.json!"

    # Verify old_lp == actor_old_lp_bf16
    old_lp_match = all(r.get("old_lp") == r.get("actor_old_lp_bf16") for r in raw_items)
    assert old_lp_match, "old_lp != actor_old_lp_bf16 in frozen batch!"

    preflight_info = {
        "ckpt_step": comp["step"],
        "runner_args": vars(args),
        "anchor_meta": anchor_meta,
        "batch_rollouts": len(raw_items),
        "batch_questions": len(current_qids),
        "old_lp_equals_actor_old_lp_bf16": old_lp_match,
    }
    if cli.cpu_preflight_only:
        (out_dir / "cpu_preflight.json").write_text(json.dumps(preflight_info, indent=2))
        print("R5_2_CPU_PREFLIGHT_PASS:", json.dumps(anchor_meta))
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    questions = t31.load_questions(args.questions_path)

    def restore_state():
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_dir, torch_dtype=torch.bfloat16, local_files_only=True,
            attn_implementation="sdpa", trust_remote_code=False
        ).to("cuda")
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = list(model.parameters())
        masters = [torch.nn.Parameter(x.detach().float().clone()) for x in params]
        optimizer = torch.optim.AdamW(masters, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        sampler = r5.FrozenRandomBatchStream(len(questions), 64, args.seed)
        payload, _, restore_checks = t31.restore_full_checkpoint(ckpt_dir, model, masters, optimizer, scheduler, sampler)
        assert int(payload["step"]) == 382
        return model, params, masters, optimizer, scheduler, restore_checks

    def find_max_ratio_loc(model, items_list):
        was_training = model.training
        model.eval()
        best = {"ratio_max": -1.0}
        with torch.no_grad():
            for start in range(0, len(items_list), args.micro_responses):
                chunk = items_list[start:start + args.micro_responses]
                ids, att, pos, tgt, old, adv = t31.response_layout(chunk, pad_id, model.device)
                cur = t31.selected_logprobs(model, ids, att, pos, tgt)
                diff = cur - old
                ratio = torch.exp(diff)
                offset = 0
                for row in chunk:
                    n = len(row["response_token_ids"])
                    r_slice = ratio[offset:offset + n]
                    rmax = float(r_slice.max().item())
                    if rmax > best["ratio_max"]:
                        tok_idx = int(torch.argmax(r_slice).item())
                        best = {
                            "ratio_max": rmax,
                            "question_id": str(row["question_id"]),
                            "rollout_index": int(row["rollout_index"]),
                            "token_pos": tok_idx,
                            "cur_lp": float(cur[offset + tok_idx].item()),
                            "old_lp": float(old[offset + tok_idx].item()),
                        }
                    offset += n
        model.train(was_training)
        return best

    # --- Stage 1 & 2: Baseline Replay & Zero-Perturbation Numerical Diagnosis (A/B/C/D) ---
    model, params, masters, optimizer, scheduler, restore_checks = restore_state()
    items = copy.deepcopy(raw_items)
    actor_old_ref = [list(map(float, r["old_lp"])) for r in items]
    pre_fd_params = [p.detach().cpu().clone() for p in params]
    pre_fd_dtypes = [str(p.dtype) for p in params]
    pre_fd_training = model.training
    anchor_nll_before_ref = r5.anchor_nll(model, anchors)

    # A: Direct Standard Backward
    model.zero_grad(set_to_none=True)
    m_A = r5.backward_full_batch_fixed(model, items, pad_id, args.micro_responses, args)
    g_A_cpu = snapshot_cpu_grads(params)
    g0, g0_present, grad_norm0 = r5.snapshot_model_grads(params)
    max_ratio_A = find_max_ratio_loc(model, items)

    # B: No FD, delta=0 Weighted Backward
    model.zero_grad(set_to_none=True)
    weighted_zero = [dict(r, adv=float(r["adv"]) * 1.0) for r in items]
    m_B = r5.backward_full_batch_fixed(model, weighted_zero, pad_id, args.micro_responses, args)
    g_B_cpu = snapshot_cpu_grads(params)

    # C: Anchor Backward ONLY + clear grads, then delta=0 Weighted Backward
    model.zero_grad(set_to_none=True)
    hS, _, _ = r5.anchor_backward(model, anchors)
    model.zero_grad(set_to_none=True)
    m_C = r5.backward_full_batch_fixed(model, weighted_zero, pad_id, args.micro_responses, args)
    g_C_cpu = snapshot_cpu_grads(params)

    # D: Execute FD on main model and restore, then delta=0 Weighted Backward
    spec, av, vv, learn_dir, norm_dir, u0, grad_norm0, clip_scale = r5.optimizer_map(masters, g0, optimizer, 383)
    m2_cost_dir = [
        amap.m2_preconditioned_anchor(h, g, v, spec.lr, spec.beta1, spec.beta2, spec.eps, 383)
        for h, g, v in zip(hS, g0, vv, strict=True)
    ]
    prog_path = str(out_dir / "fd_progress.json")
    learn_scores_m2, cost_scores_m2, fd_sec_m2 = r5.direction_scores(
        model, items, pad_id, args, learn_dir, m2_cost_dir, {"progress_path": prog_path}
    )
    post_fd_equal = all(torch.equal(a, b.cpu()) for a, b in zip(pre_fd_params, params))
    post_fd_dtypes_equal = ([str(p.dtype) for p in params] == pre_fd_dtypes)
    post_fd_training_equal = (model.training == pre_fd_training)
    old_lp_unchanged = all(list(map(float, r["old_lp"])) == ref for r, ref in zip(items, actor_old_ref))

    model.zero_grad(set_to_none=True)
    m_D = r5.backward_full_batch_fixed(model, weighted_zero, pad_id, args.micro_responses, args)
    g_D_cpu = snapshot_cpu_grads(params)
    max_ratio_D = find_max_ratio_loc(model, items)

    # Norm FD on main model (for direction scores)
    learn_scores_norm, cost_scores_norm, fd_sec_norm = r5.direction_scores(
        model, items, pad_id, args, learn_dir, norm_dir, {"progress_path": prog_path}
    )

    # Clean-model isolation check: restore fresh BF16 model and run delta=0 Weighted Backward (E_clean_model_delta0)
    del model, params, masters, optimizer, scheduler, g0, hS, av, vv, learn_dir, norm_dir, u0, m2_cost_dir
    torch.cuda.empty_cache()

    model_clean, params_clean, masters_clean, opt_clean, sched_clean, _ = restore_state()
    model_clean.zero_grad(set_to_none=True)
    m_E_clean = r5.backward_full_batch_fixed(model_clean, weighted_zero, pad_id, args.micro_responses, args)
    g_E_cpu = snapshot_cpu_grads(params_clean)
    del model_clean, params_clean, masters_clean, opt_clean, sched_clean
    torch.cuda.empty_cache()

    # Project Norm & M2
    proj_m2, _, _, meta_m2 = r5.candidate_from_scores(
        torch.tensor(cost_scores_m2, device="cuda", dtype=torch.float64),
        torch.tensor(learn_scores_m2, device="cuda", dtype=torch.float64),
        items, "halfspace", 0.5, 0.5,
    )
    proj_norm, _, _, meta_norm = r5.candidate_from_scores(
        torch.tensor(cost_scores_norm, device="cuda", dtype=torch.float64),
        torch.tensor(learn_scores_norm, device="cuda", dtype=torch.float64),
        items, "halfspace", 0.5, 0.5,
    )
    delta_m2_cpu = proj_m2.delta.detach().cpu()
    delta_norm_cpu = proj_norm.delta.detach().cpu()

    diag = {
        "anchor_nll_before_ref": anchor_nll_before_ref,
        "restore_checks": restore_checks,
        "fd_recovery": {
            "params_torch_equal": post_fd_equal,
            "dtypes_equal": post_fd_dtypes_equal,
            "training_flag_equal": post_fd_training_equal,
            "actor_old_lp_unchanged": old_lp_unchanged,
            "fd_seconds_m2": fd_sec_m2,
            "fd_seconds_norm": fd_sec_norm,
        },
        "zero_perturbation_control": {
            "A_standard": m_A,
            "B_no_fd_delta0": m_B,
            "C_after_anchor_only_delta0": m_C,
            "D_after_fd_delta0": m_D,
            "E_clean_model_delta0": m_E_clean,
            "max_ratio_A": max_ratio_A,
            "max_ratio_D": max_ratio_D,
            "grad_B_vs_A": grad_diff_metrics(g_A_cpu, g_B_cpu),
            "grad_C_vs_B": grad_diff_metrics(g_B_cpu, g_C_cpu),
            "grad_D_vs_C": grad_diff_metrics(g_C_cpu, g_D_cpu),
            "grad_D_vs_A": grad_diff_metrics(g_A_cpu, g_D_cpu),
            "grad_E_clean_vs_A": grad_diff_metrics(g_A_cpu, g_E_cpu),
        },
        "projection_meta": {
            "norm_fixed": {**meta_norm, "fallback": proj_norm.fallback},
            "m2_fixed": {**meta_m2, "fallback": proj_m2.fallback},
        },
    }
    del g_A_cpu, g_B_cpu, g_C_cpu, g_D_cpu, g_E_cpu, pre_fd_params

    # --- Stage 3: Four-Arm Independent AdamW Update Validation (on clean restored BF16 model, isolating FD state) ---
    arms_out = {}
    for arm_name in ["A_standard", "B_standard_repeat", "C_norm_fixed", "D_m2_fixed"]:
        model, params, masters, optimizer, scheduler, _ = restore_state()
        anchor_nll_before = r5.anchor_nll(model, anchors)
        orig_before = r5.evaluate_fixed_objective(model, items, pad_id, args.micro_responses, args)

        if arm_name in ("A_standard", "B_standard_repeat"):
            delta_cpu = torch.zeros(len(items), dtype=torch.float64)
            fallback = False
            pred_learn = 0.0
            pred_cost = 0.0
        elif arm_name == "C_norm_fixed":
            delta_cpu = delta_norm_cpu
            fallback = proj_norm.fallback
            pred_learn = meta_norm["predicted_learning_gain_delta"]
            pred_cost = meta_norm["predicted_cost_delta"]
        else:
            delta_cpu = delta_m2_cpu
            fallback = proj_m2.fallback
            pred_learn = meta_m2["predicted_learning_gain_delta"]
            pred_cost = meta_m2["predicted_cost_delta"]

        model.zero_grad(set_to_none=True)
        w_items = [dict(r, adv=float(r["adv"]) * (1.0 + float(dw))) for r, dw in zip(items, delta_cpu.tolist())]
        w_metrics = r5.backward_full_batch_fixed(model, w_items, pad_id, args.micro_responses, args)
        source_grads, source_present, model_grad_norm = r5.snapshot_model_grads(params)
        model.zero_grad(set_to_none=True)

        installed_grad_norm, _ = r5.install_saved_master_grads(masters, source_grads, source_present)
        grad_norm_preclip = float(torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True))
        clip_activated = grad_norm_preclip > 1.0
        master_before_cpu = [m.detach().cpu().clone() for m in masters]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(params, masters, strict=True):
                p.data.copy_(m.to(torch.bfloat16))
        master_upd_l2 = sum(float(((m.detach().cpu() - bm) ** 2).sum().item()) for m, bm in zip(masters, master_before_cpu)) ** 0.5

        orig_after = r5.evaluate_fixed_objective(model, items, pad_id, args.micro_responses, args)
        anchor_nll_after = r5.anchor_nll(model, anchors)

        loss_before = float(orig_before["objective_loss"])
        loss_after = float(orig_after["objective_loss"])
        arms_out[arm_name] = {
            "nonzero_weights": int((delta_cpu.abs() > 1e-12).sum().item()),
            "weight_delta_l2": float(torch.linalg.vector_norm(delta_cpu).item()),
            "max_abs_delta": float(delta_cpu.abs().max().item()),
            "fallback": fallback,
            "predicted_learning_gain_delta": pred_learn,
            "predicted_cost_delta": pred_cost,
            "weighted_backward_metrics": w_metrics,
            "model_grad_norm": model_grad_norm,
            "installed_grad_norm": installed_grad_norm,
            "grad_norm_preclip": grad_norm_preclip,
            "clip_activated": clip_activated,
            "master_update_l2": master_upd_l2,
            "original_loss_before": loss_before,
            "original_loss_after": loss_after,
            "original_loss_delta": loss_after - loss_before,
            "original_learning_gain": loss_before - loss_after,
            "anchor_nll_before": anchor_nll_before,
            "anchor_nll_after": anchor_nll_after,
            "anchor_nll_delta": anchor_nll_after - anchor_nll_before,
        }
        del model, params, masters, optimizer, scheduler, source_grads, master_before_cpu
        torch.cuda.empty_cache()

    # Save per-rollout scores & deltas
    rollout_records = []
    for row, ln, cn, dn, lm, cm, dm in zip(
        items, learn_scores_norm, cost_scores_norm, delta_norm_cpu.tolist(),
        learn_scores_m2, cost_scores_m2, delta_m2_cpu.tolist(), strict=True
    ):
        rollout_records.append({
            "question_id": str(row["question_id"]),
            "rollout_index": int(row["rollout_index"]),
            "reward": float(row["reward"]),
            "adv": float(row["adv"]),
            "norm_learn_score": float(ln),
            "norm_cost_score": float(cn),
            "norm_delta_w": float(dn),
            "m2_learn_score": float(lm),
            "m2_cost_score": float(cm),
            "m2_delta_w": float(dm),
        })
    (out_dir / "per_rollout_scores_and_weights.json").write_text(json.dumps(rollout_records, indent=2))
    out_path = out_dir / "r5_2_protocol_corrected_validation.json"
    out_path.write_text(json.dumps({
        "preflight": preflight_info,
        "diagnostics": diag,
        "four_arm_validation": arms_out,
    }, indent=2))
    print("R5_2_VALIDATION_DONE:", out_path)


if __name__ == "__main__":
    main()
