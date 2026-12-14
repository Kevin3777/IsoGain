#!/usr/bin/env python3
"""Resume only P1 theta1 diagnostics with the validated fused projector.

The existing complete theta0 matrix is read as an immutable input and is not
recomputed or rewritten. Question-level theta1 results are atomically saved.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import task26_a1a2_matrix_v1 as worker
import task26_r45_main_projection as fused


def main():
    job = os.environ.get("SLURM_JOB_ID", "manual")
    print(json.dumps({"event": "SOURCE_VERSION", "version": fused.SOURCE_VERSION,
                      "path": str(Path(__file__).resolve()), "job_id": job,
                      "batch_id": "P1", "state": "theta1_baseline01"}, ensure_ascii=False), flush=True)
    marker = worker.OUT / "results" / "TASK26_P1_THETA0_MATRIX_READY.json"
    early_csv = worker.OUT / "predictions" / "TASK26_P1_THETA0_EARLY_PER_QUESTION_SCORE_MATRIX.csv"
    if not marker.is_file() or not early_csv.is_file():
        raise FileNotFoundError("P1 theta0 ready marker/matrix is missing")
    ready = json.loads(marker.read_text(encoding="utf-8"))
    if ready.get("status") != "THETA0_MATRIX_READY" or int(ready.get("questions", -1)) != 38:
        raise RuntimeError("P1 theta0 matrix is not the frozen complete 38-question result")
    if ready.get("theta1_status") not in ("PENDING", "NOT_STARTED"):
        raise RuntimeError(f"P1 theta1 has a non-pending status: {ready.get('theta1_status')}")
    if (worker.OUT / "predictions" / "TASK26_PER_QUESTION_SCORE_MATRICES_P1.npz").exists():
        ready_final = worker.OUT / "results" / "TASK26_P1_THETA1_ONLINE_READY.json"
        if ready_final.is_file() and json.loads(ready_final.read_text(encoding="utf-8")).get("status") == "P1_THETA1_ONLINE_COMPLETE":
            print("P1 theta1 final matrix already complete; no duplicate work.", flush=True)
            return
        raise RuntimeError("P1 NPZ exists without a completed marker; preserving it and refusing overwrite")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "12")))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("P1 theta1 online resume requires exactly one visible H100")
    device = torch.device("cuda:0")

    batch_dir = worker.T25 / "updates" / "P1"
    vector_dir = batch_dir / "vectors"
    layout_path = vector_dir / "P1-baseline01.rank0.layout.json"
    layout = worker.canonical_layout(layout_path)
    total = sum(int(item["numel"]) for item in layout)
    if total != 4_022_468_096:
        raise RuntimeError(f"P1 canonical layout changed: {total}")
    cache_dir = worker.OUT / "a4" / "v2_step17_exposed_math" / "map_cache" / "P1"
    cache_meta = json.loads((cache_dir / "TASK26_A4_MAP_CACHE.json").read_text(encoding="utf-8"))
    if cache_meta.get("status") != "COMPLETE" or cache_meta.get("batch_id") != "P1":
        raise RuntimeError("P1 frozen map cache is incomplete")
    scales = cache_meta["map_scalars"]["positive"]
    maps = {
        "positive": {"Dg": str(cache_dir / "positive_Dg.f32"),
                     "euc_raw_scale": float(scales["euc_raw_scale"]),
                     "euc_norm_scale": float(scales["euc_norm_scale"])},
        "negative": {"Dg": str(cache_dir / "negative_Dg.f32"),
                     "euc_raw_scale": float(cache_meta["map_scalars"]["negative"]["euc_raw_scale"]),
                     "euc_norm_scale": float(cache_meta["map_scalars"]["negative"]["euc_norm_scale"])},
    }
    for direction in ("positive", "negative"):
        path = Path(maps[direction]["Dg"])
        if not path.is_file() or path.stat().st_size != 4 * total:
            raise FileNotFoundError(f"P1 {direction} Dg missing or wrong-sized: {path}")

    branch_result_path = batch_dir / "branches" / "P1-baseline01" / "branch_train_result.json"
    branch_result = json.loads(branch_result_path.read_text(encoding="utf-8"))
    if branch_result.get("status") != "BRANCH_UPDATE_COMPLETE" or int(branch_result.get("global_step_after", -1)) != 21:
        raise RuntimeError("P1 baseline01 Step21 branch is incomplete")
    checkpoint = Path(branch_result["branch_checkpoint"]).resolve()
    branch_root = (batch_dir / "branches").resolve()
    if branch_root not in checkpoint.parents or not checkpoint.is_dir():
        raise RuntimeError("P1 theta1 checkpoint path is outside the frozen branch directory")

    probes = sorted(worker.frozen_probes(), key=lambda x: (x["cohort"], x["question_id"]))
    if len(probes) != 38 or len({p["question_id"] for p in probes}) != 38:
        raise RuntimeError("frozen P1 Retained probe list does not contain 38 unique questions")
    retention_rows = worker.readcsv(worker.T25 / "TASK25_RETENTION_PER_QUESTION.csv")
    rr = {(r["batch_id"], r["state"], r["question_id"]): r for r in retention_rows}
    baseline_delta = {}
    actual_y = {}
    oracle_updates = {}
    for direction in ("positive", "negative"):
        a_paths = list(vector_dir.glob(f"P1-{direction}_A.rank0.update.f32"))
        b_paths = list(vector_dir.glob(f"P1-{direction}_B.rank0.update.f32"))
        if len(a_paths) != 1 or len(b_paths) != 1:
            raise FileNotFoundError(f"P1 {direction} actual A/B update vectors are missing")
        oracle_updates[direction] = (a_paths[0], b_paths[0])
        for probe in probes:
            qid = probe["question_id"]
            base = float(rr[("P1", "P1-baseline01", qid)]["signed_collateral_nll_per_token"])
            a = rr[("P1", f"P1-{direction}_A", qid)]
            b = rr[("P1", f"P1-{direction}_B", qid)]
            baseline_delta[qid] = base
            actual_y[(qid, direction)] = {
                "signed": float(a["signed_collateral_nll_per_token"]) - float(b["signed_collateral_nll_per_token"]),
                "one_sided": float(a["one_sided_collateral_nll_per_token"]) - float(b["one_sided_collateral_nll_per_token"]),
                "delta_A": float(a["signed_collateral_nll_per_token"]),
                "delta_B": float(b["signed_collateral_nll_per_token"]),
            }

    from task19_fp32_eval import configure_fp32, load_model
    configure_fp32(torch)
    model = load_model(checkpoint, torch, device)
    model.eval()
    ckpt_layers = worker.enable_layer_checkpointing(model, torch)
    print(json.dumps({"event": "MODEL_LOADED", "checkpoint": str(checkpoint),
                      "activation_checkpoint_layers": ckpt_layers}, ensure_ascii=False), flush=True)
    scratch = worker.OUT / "scratch" / "r46-p1-theta1" / str(job)
    scratch.mkdir(parents=True, exist_ok=True)
    outdir = scratch / "maps"
    outdir.mkdir(parents=True, exist_ok=True)
    actual_u0 = vector_dir / "P1-baseline01.rank0.update.f32"
    (outdir / "_scratch_u0_actual.f32").symlink_to(actual_u0)
    q1, summary1 = fused.save_metrics_for_questions(
        model, "theta1_baseline01", probes, layout, maps, actual_y,
        baseline_delta, oracle_updates, outdir, torch, device)
    del model
    torch.cuda.empty_cache()

    q0_rows = worker.readcsv(early_csv)
    q0_by_id = {}
    for row in q0_rows:
        qid = str(row["question_id"])
        if qid in q0_by_id:
            continue
        q0_by_id[qid] = {k: v for k, v in row.items() if k not in ("batch_id", "direction")}
    if len(q0_by_id) != 38:
        raise RuntimeError(f"P1 theta0 matrix has {len(q0_by_id)} unique questions, expected 38")
    q0 = [q0_by_id[p["question_id"]] for p in probes]
    rows = worker.merge_theta1_prediction_columns(q0, q1, "P1")
    sets = {"Expanded34": {p["question_id"] for p in probes if p["cohort"] == "Expanded"},
            "Core4": {p["question_id"] for p in probes if p["cohort"] == "Core"},
            "All38": {p["question_id"] for p in probes}}
    fidelity = worker.tier1_fidelity(rows, sets, state_prefix="", state_name="theta0")
    fidelity += worker.tier1_fidelity(rows, sets, state_prefix="theta1_", state_name="theta1_baseline01")
    result_dir = worker.OUT / "results"
    pred_dir = worker.OUT / "predictions"
    final_csv = pred_dir / "TASK26_P1_PER_QUESTION_SCORE_MATRIX.csv"
    if final_csv.exists():
        existing = worker.readcsv(final_csv)
        if len(existing) != 76 or len({str(r.get("question_id")) for r in existing}) != 38:
            archive = final_csv.with_name(final_csv.name + f".partial-job{job}")
            if archive.exists():
                raise RuntimeError(f"partial P1 score matrix already archived: {archive}")
            os.replace(final_csv, archive)
            print(json.dumps({"event": "PARTIAL_MATRIX_ARCHIVED", "path": str(archive)}, ensure_ascii=False), flush=True)
        else:
            raise RuntimeError("complete P1 score matrix already exists without ready marker; preserving it")
    worker.write_csv(final_csv, rows)
    worker.write_csv(result_dir / "TASK26_TIER1_FIDELITY_P1.csv", fidelity)
    metrics = [c for c in rows[0] if any(t in c for t in ["a_actual", "a_pred", "s_positive", "s_negative", "active_set", "finite_A", "finite_B", "finite_hinge", "d_diag", "d_projected", "actual_y", "post_update_oracle", "actual_update_oracle"])]
    npzpath = pred_dir / "TASK26_PER_QUESTION_SCORE_MATRICES_P1.npz"
    tmp_npz = npzpath.with_name(npzpath.name + f".tmp-{job}")
    with tmp_npz.open("wb") as f:
        np.savez_compressed(f, question_ids=np.asarray([str(x["question_id"]) for x in rows]),
            cohorts=np.asarray([str(x["cohort"]) for x in rows]), directions=np.asarray([str(x["direction"]) for x in rows]),
            metrics=np.asarray(metrics, dtype=str), values=np.asarray([[float(x[c]) for c in metrics] for x in rows], dtype=np.float64))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_npz, npzpath)
    summary = {"status": "P1_THETA1_ONLINE_COMPLETE", "batch_id": "P1", "source_version": fused.SOURCE_VERSION,
               "theta0_matrix_reused_immutable": str(early_csv), "theta1": summary1,
               "checkpoint": str(checkpoint), "rows": len(rows), "tier1_rows": len(fidelity),
               "projection_backend": fused.SOURCE_VERSION, "npz": str(npzpath)}
    worker.write_json(result_dir / "TASK26_P1_THETA1_ONLINE_READY.json", summary)
    a1_ready = json.loads((result_dir / "TASK26_P1_A1_MAPPING_READY.json").read_text(encoding="utf-8"))
    final_summary_path = result_dir / "TASK26_P1_A1_A2_SUMMARY.json"
    if not final_summary_path.exists():
        worker.write_json(final_summary_path, {
            "status": "P1_A1_A2_COMPLETE",
            "batch_id": "P1",
            "source_version": fused.SOURCE_VERSION,
            "n_parameters": total,
            "optimizer_step20": True,
            "fp64_adamw_reference": ready.get("fp64_adamw_reference"),
            "direction_gradients": a1_ready.get("direction_gradients"),
            "gradient_crosschecks": a1_ready.get("gradient_crosschecks"),
            "mapping_rows": a1_ready.get("mapping_rows"),
            "a4_crossdomain_map_cache": a1_ready.get("a4_map_cache"),
            "theta0": ready.get("theta0"),
            "theta1": summary1,
            "theta1_source_version": fused.SOURCE_VERSION,
            "theta0_matrix_reused_immutable": str(early_csv),
            "tier1_rows": len(fidelity),
            "npz_source_csv": str(final_csv),
            "notes": ["P1 theta0 matrix was reused without recalculation.",
                      "P1 theta1 projections use the validated FP64 fused online tile backend.",
                      "No model/optimizer update or new rollout was run."]})
    print(json.dumps({"event": "P1_THETA1_COMPLETE", "questions": len(q1),
                      "direction_rows": len(rows), "tier1_rows": len(fidelity),
                      "elapsed_seconds": summary1["elapsed_seconds"], "npz": str(npzpath)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
