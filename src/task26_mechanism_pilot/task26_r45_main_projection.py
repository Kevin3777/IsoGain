"""Fast fused projection adapter for the frozen Task26 A1/A2 matrix worker.

This keeps Task26's original question loss, token mask, parameter layout and
metrics, while replacing repeated CPU/memmap projections with the validated
bounded FP64 CUDA tile projector. Per-question rows are atomically checkpointed
so a later Slurm allocation can resume only missing questions.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

import task26_a1a2_matrix_v1 as worker
from task26_r45_online_projection import project_gradient_tile_online_cuda

SOURCE_VERSION = "task26-r4.5.1-main-fused-tile-v1"
_OPTIMIZER = None


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _capture_question_gradient(model, probe, params, layouts, torch, device):
    model.zero_grad(set_to_none=True)
    ids = list(map(int, probe["prompt_token_ids"])) + list(map(int, probe["response_token_ids"]))
    if not ids:
        raise RuntimeError(f"{probe['question_id']}: empty fixed response")
    input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    keep = len(probe["response_token_ids"]) + 1
    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}
    try:
        kwargs["logits_to_keep"] = keep
        with torch.autocast(device_type="cuda", enabled=False):
            logits = model(**kwargs).logits.float()
        if logits.shape[1] != keep:
            raise RuntimeError(f"logits_to_keep alignment: {logits.shape[1]} != {keep}")
        logits = logits[:, :-1, :]
    except TypeError:
        kwargs.pop("logits_to_keep", None)
        with torch.autocast(device_type="cuda", enabled=False):
            logits = model(**kwargs).logits.float()[:, -keep:-1, :]
    response_ids = torch.tensor(probe["response_token_ids"], dtype=torch.long, device=device)
    if logits.shape[1] != response_ids.numel():
        raise RuntimeError("retention response token alignment mismatch")
    log_probs = torch.log_softmax(logits[0] / worker.TEMP, dim=-1).gather(1, response_ids[:, None]).squeeze(1)
    loss = -log_probs.double().mean()
    loss.backward()

    total = sum(int(item["numel"]) for item in layouts)
    grad_out = np.empty(total, dtype=np.float32)
    offset = none = 0
    for item in layouts:
        name = worker.canonical_name(item["name"])
        grad = params[name][1].grad
        count = int(item["numel"])
        if grad is None:
            raise RuntimeError(f"{name}: missing per-question NLL gradient")
        arr = grad.detach().float().reshape(-1).cpu().numpy()
        if arr.size != count:
            raise RuntimeError(f"{name}: per-question gradient layout mismatch")
        grad_out[offset:offset + count] = arr
        offset += count
    if offset != total:
        raise RuntimeError("captured gradient does not cover canonical layout")
    model.zero_grad(set_to_none=True)
    return grad_out, none, float(loss.detach().cpu()), len(probe["response_token_ids"])


def _load_cached(path: Path, probe, state_name, batch_id):
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row.get("status") == "COMPLETE" and row.get("source_version") == SOURCE_VERSION
                and row.get("batch_id") == batch_id and row.get("state") == state_name
                and row.get("question_id") == str(probe["question_id"])):
            return row
    except (OSError, ValueError, TypeError):
        pass
    return None


def _clip_scales(batch_id):
    rows = worker.readcsv(worker.OUT / "results" / f"TASK26_{batch_id}_OPTIMIZER_MAPPING_CHECK_EARLY.csv")
    result = {}
    for direction in ("positive", "negative"):
        found = [row for row in rows if row.get("batch_id") == batch_id and row.get("direction") == direction]
        if len(found) != 1:
            raise RuntimeError(f"{batch_id}: expected one clipping row for {direction}, found {len(found)}")
        result[direction] = (float(found[0]["gradient_clip_scale_A"]), float(found[0]["gradient_clip_scale_B"]))
    return result


def _available_memory_bytes():
    """Best-effort cgroup-aware available RAM for bounded question tiling."""
    host_or_cgroup_available = 0
    for maximum, current in ((Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
                             (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                              Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"))):
        try:
            raw = maximum.read_text().strip()
            used = int(current.read_text().strip())
            if raw != "max":
                limit = int(raw)
                if limit < 1 << 60:
                    host_or_cgroup_available = max(0, limit - used)
                    break
        except (OSError, ValueError):
            pass
    if not host_or_cgroup_available:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    host_or_cgroup_available = int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            pass
    # Some clusters do not expose the Slurm cgroup to the batch process. In
    # that case the host's MemAvailable is not the allocation. Bound it by
    # SLURM_MEM_PER_NODE (MiB) minus this worker's resident set.
    try:
        allocation_mib = int(os.environ.get("SLURM_MEM_PER_NODE", "0"))
        if allocation_mib > 0:
            rss_bytes = 0
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss_bytes = int(line.split()[1]) * 1024
                    break
            allocation_available = max(0, allocation_mib * 1024 * 1024 - rss_bytes)
            host_or_cgroup_available = min(host_or_cgroup_available or allocation_available,
                                           allocation_available)
    except (OSError, ValueError, IndexError):
        pass
    return host_or_cgroup_available


def save_metrics_for_questions(model, state_name, probes, layouts, maps, actual_y,
                               baseline_delta, oracle_updates, outdir, torch, device):
    global _OPTIMIZER
    batch_id = os.environ.get("TASK26_BATCH_ID")
    if not batch_id:
        raise RuntimeError("TASK26_BATCH_ID is required by fused matrix projection")
    total = sum(int(item["numel"]) for item in layouts)
    params = {worker.canonical_name(name): (name, param)
              for name, param in model.named_parameters() if param.requires_grad}
    expected = {worker.canonical_name(item["name"]): item for item in layouts}
    if params.keys() != expected.keys():
        raise RuntimeError("retention model parameter set differs from frozen Task25 vector layout")
    for name, item in expected.items():
        if tuple(params[name][1].shape) != tuple(item["shape"]):
            raise RuntimeError(f"{name}: model/layout shape mismatch")

    if _OPTIMIZER is None:
        _OPTIMIZER = torch.load(worker.STEP20 / "optimizer.bin", map_location="cpu", mmap=True, weights_only=False)
    state = state_name
    row_dir = worker.OUT / "results" / "online_question_rows" / batch_id / state
    cached = {str(p["question_id"]): _load_cached(row_dir / f"{p['question_id']}.json", p, state, batch_id)
              for p in probes}
    todo = [p for p in probes if cached[str(p["question_id"])] is None]
    rows_by_id = {qid: row for qid, row in cached.items() if row is not None}
    if not todo:
        return [rows_by_id[str(p["question_id"])] for p in probes], {
            "state": state_name, "questions": len(probes), "reused_question_rows": len(probes),
            "elapsed_seconds": 0.0, "projection_backend": SOURCE_VERSION}

    vector_dir = worker.T25 / "updates" / batch_id / "vectors"
    g0_path = vector_dir / f"{batch_id}-baseline01.rank0.grad.f32"
    if not g0_path.is_file() or g0_path.stat().st_size != 4 * total:
        raise FileNotFoundError(f"baseline gradient missing or wrong size: {g0_path}")
    actual_u0_path = Path(outdir) / "_scratch_u0_actual.f32"
    if not actual_u0_path.exists():
        raise FileNotFoundError(f"actual baseline01 update link missing: {actual_u0_path}")
    actual_u0_path = actual_u0_path.resolve(strict=True)

    branch_paths = {}
    for direction in ("positive", "negative"):
        a, b = oracle_updates[direction]
        branch_paths[f"{direction}_A"] = str(a)
        branch_paths[f"{direction}_B"] = str(b)
    for name, path in branch_paths.items():
        if not Path(path).is_file() or Path(path).stat().st_size != 4 * total:
            raise FileNotFoundError(f"actual post-update oracle vector missing/wrong size: {name} {path}")

    dg_positive = str(maps["positive"]["Dg"])
    dg_negative = str(maps["negative"]["Dg"])
    for path in (dg_positive, dg_negative):
        if not Path(path).is_file() or Path(path).stat().st_size != 4 * total:
            raise FileNotFoundError(f"Dg vector missing or wrong size: {path}")
    clips = _clip_scales(batch_id)
    scales = {"euc_raw_scale": float(maps["positive"]["euc_raw_scale"]),
              "euc_norm_scale": float(maps["positive"]["euc_norm_scale"])}
    requested_tile = int(os.environ.get("TASK26_PROJECTION_TILE_SIZE", "4"))
    if requested_tile not in (1, 2, 4):
        raise ValueError("TASK26_PROJECTION_TILE_SIZE must be 1, 2, or 4")
    available_bytes = _available_memory_bytes()
    bytes_per_gradient = total * np.dtype(np.float32).itemsize
    tile_size = requested_tile
    while tile_size > 1 and available_bytes and available_bytes < tile_size * bytes_per_gradient * 1.35 + (12 << 30):
        tile_size //= 2
    print(json.dumps({"event": "PROJECTION_TILE_MEMORY_SELECTION", "requested_tile_size": requested_tile,
                      "effective_tile_size": tile_size, "available_host_bytes": available_bytes,
                      "gradient_bytes_each": bytes_per_gradient}, ensure_ascii=False), flush=True)
    chunk_elements = int(os.environ.get("TASK26_PROJECTION_CHUNK_ELEMENTS", "500000"))
    started = time.perf_counter()
    backward_seconds = projection_seconds = 0.0

    for start in range(0, len(todo), tile_size):
        group = todo[start:start + tile_size]
        gradients, none_counts, losses, lengths = [], [], [], []
        for probe in group:
            t = time.perf_counter()
            grad, none, loss_value, length = _capture_question_gradient(
                model, probe, params, layouts, torch, device)
            torch.cuda.synchronize(device)
            backward_seconds += time.perf_counter() - t
            gradients.append(grad)
            none_counts.append(none)
            losses.append(loss_value)
            lengths.append(length)
            print(json.dumps({"event": "ONLINE_MATRIX_GRADIENT_CAPTURED", "batch_id": batch_id,
                              "state": state_name, "question_id": probe["question_id"],
                              "gradient_seconds": time.perf_counter() - t,
                              "gradient_bytes": int(grad.nbytes)}, ensure_ascii=False), flush=True)

        euc = dict(scales, baseline_delta_nlls=[float(baseline_delta[q["question_id"]]) for q in group])
        t = time.perf_counter()
        projected, timing = project_gradient_tile_online_cuda(
            gradient_vectors=gradients, layout=layouts,
            baseline_gradient_path=g0_path, dg_positive_path=dg_positive,
            dg_negative_path=dg_negative, actual_update_path=actual_u0_path,
            optimizer_state=_OPTIMIZER, optimizer_param_groups=_OPTIMIZER["param_groups"],
            clip_scales=clips, euc_scales=euc, torch=torch,
            chunk_elements=chunk_elements, none_grad_parameter_counts=none_counts,
            oracle_update_paths=branch_paths)
        torch.cuda.synchronize(device)
        projection_seconds += time.perf_counter() - t

        for index, (probe, pred) in enumerate(zip(group, projected, strict=True)):
            qid = str(probe["question_id"])
            base = float(baseline_delta[qid])
            row = {
                "status": "COMPLETE", "source_version": SOURCE_VERSION,
                "job_id": os.environ.get("SLURM_JOB_ID", "manual"), "batch_id": batch_id,
                "state": state_name, "question_id": qid, "cohort": probe["cohort"],
                "response_tokens": int(lengths[index]), "source_request_id": probe["source_request_id"],
                "nll_gradient_definition": "FP32 model/logits, no autocast/TF32, log_softmax(logits/0.6), mean-token NLL",
                "objective_value_at_checkpoint": float(losses[index]),
                "a_actual_u0": float(pred["a_actual_u0_oracle"]),
                "a_pred_Ug0": float(pred["a_pred_u0"]),
                "actual_baseline01_delta_nll_per_token": base,
                "actual_baseline01_active": bool(base > 0.0),
                "actual_y_positive_signed_nll": float(actual_y[(qid, "positive")]["signed"]),
                "actual_y_positive_one_sided_nll": float(actual_y[(qid, "positive")]["one_sided"]),
                "actual_y_negative_signed_nll": float(actual_y[(qid, "negative")]["signed"]),
                "actual_y_negative_one_sided_nll": float(actual_y[(qid, "negative")]["one_sided"]),
                "gradient_norm": float(pred["gradient_norm"]),
                "projection_backend": "gpu_online_five_base_vectors_fp64_tiled",
                "projection_timing": timing,
                "optimizer_mapping_cache_materialized_by_original_a1_stage": True,
            }
            active = base > 0.0 if state_name.startswith("theta1") else float(pred["a_pred_u0"]) > 0.0
            for direction in ("positive", "negative"):
                mapping = {
                    "du_euc_raw": f"{direction}_signed_euclidean_raw",
                    "du_euc_norm": f"{direction}_signed_euclidean_norm_matched",
                    "du_precond_only": f"{direction}_signed_adamw_preconditioner",
                    "du_full_J": f"{direction}_signed_adamw_full_jacobian",
                    "du_finite": f"{direction}_finite_adamw",
                }
                for output_name, source_name in mapping.items():
                    value = float(pred[source_name])
                    row[f"s_{direction}_{output_name}"] = value
                    row[f"active_set_{direction}_{output_name}"] = float(active) * value
                finite_a = float(pred[f"{direction}_finite_A_projection"])
                finite_b = float(pred[f"{direction}_finite_B_projection"])
                finite_diff = finite_a - finite_b
                row[f"finite_A_{direction}"] = finite_a
                row[f"finite_B_{direction}"] = finite_b
                row[f"finite_hinge_{direction}"] = max(finite_a, 0.0) - max(finite_b, 0.0)
                center = base if state_name.startswith("theta1") else float(pred["a_pred_u0"])
                row[f"finite_hinge_midpoint_{direction}"] = (
                    max(float(pred["a_pred_u0"]) + 0.5 * finite_diff, 0.0)
                    - max(float(pred["a_pred_u0"]) - 0.5 * finite_diff, 0.0))
                full = float(pred[f"{direction}_signed_adamw_full_jacobian"])
                row[f"d_diag_fullJ_actualU0_{direction}"] = float(pred[f"{direction}_empirical_diag_fullJ_actualU0_proxy"])
                row[f"d_diag_fullJ_predU0_{direction}"] = float(pred[f"{direction}_empirical_diag_fullJ_predU0_proxy"])
                row[f"d_diag_finite_{direction}"] = float(pred[f"{direction}_empirical_diag_finite_proxy"])
                row[f"d_projected_full_predU0_{direction}"] = float(pred[f"{direction}_projected_full_second_moment_predU0"])
                row[f"d_projected_full_actualU0_{direction}"] = float(pred[f"{direction}_projected_full_second_moment_actualU0"])
                row[f"finite_hinge_m3_{direction}"] = max(center + 0.5 * full, 0.0) - max(center - 0.5 * full, 0.0)
                row[f"finite_hinge_m4_{direction}"] = max(center + finite_a - float(pred["a_pred_u0"]), 0.0) - max(center + finite_b - float(pred["a_pred_u0"]), 0.0)

                oracle = pred["oracle_update_projections"]
                dot_a = float(oracle[f"{direction}_A"]) - float(pred["a_actual_u0_oracle"])
                dot_b = float(oracle[f"{direction}_B"]) - float(pred["a_actual_u0_oracle"])
                dot_ab = dot_a - dot_b
                row[f"post_update_oracle_signed_{direction}"] = dot_ab
                row[f"post_update_oracle_active_set_{direction}"] = float(base > 0.0) * dot_ab
                row[f"post_update_oracle_finite_hinge_{direction}"] = max(base + dot_a, 0.0) - max(base + dot_b, 0.0)
                row[f"post_update_oracle_finite_hinge_m3_{direction}"] = max(base + 0.5 * dot_ab, 0.0) - max(base - 0.5 * dot_ab, 0.0)
            row_path = row_dir / f"{qid}.json"
            _atomic_json(row_path, row)
            rows_by_id[qid] = row
        print(json.dumps({"event": "ONLINE_MATRIX_TILE_SAVED", "batch_id": batch_id,
                          "state": state_name, "question_ids": [q["question_id"] for q in group],
                          "tile_size": len(group), "projection_seconds": timing["elapsed_seconds"],
                          "vector_read_seconds": timing["vector_read_seconds"],
                          "physical_read_bytes": timing["process_read_bytes_delta"],
                          "peak_gpu_allocated_bytes": timing["peak_gpu_allocated_bytes"],
                          "remaining_questions": max(0, len(todo) - start - len(group))},
                         ensure_ascii=False), flush=True)
        del gradients

    ordered = [rows_by_id[str(probe["question_id"])] for probe in probes]
    return ordered, {"state": state_name, "questions": len(ordered), "new_questions": len(todo),
                     "elapsed_seconds": time.perf_counter() - started,
                     "backward_seconds": backward_seconds, "vector_inner_seconds": projection_seconds,
                     "projection_backend": SOURCE_VERSION,
                     "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                     "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
