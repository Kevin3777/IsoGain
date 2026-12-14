"""CPU-side Task27 P1 constraint and arm construction.

This module intentionally has no Target/Evaluation inputs.  It accepts only the
frozen candidate-pair coefficients and Anchor-side coefficients prepared by the
GPU gradient worker.  Target evaluation is implemented as a separate program.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np


ARMS = ("A0", "A1", "A2", "A3", "A4", "A5")
ALPHA = 0.5
FORBIDDEN_TARGET_FIELDS = {
    "target_gradient", "target_gradients", "target_mask", "target_masks",
    "target_activation", "target_activations", "target_nll", "target_nlls",
    "target_collateral", "target_collaterals", "target_damage", "target_outcome",
    "target_outcomes", "evaluation_label", "evaluation_labels",
}


def assert_solver_input_is_anchor_only(payload):
    """Reject target-derived payloads before any solver consumes its inputs.

    Target question IDs are permitted for the frozen split manifest, but target
    labels, gradients, masks, and post-update measurements are not.
    """
    def walk(value, path="root"):
        if isinstance(value, Mapping):
            for key, child in value.items():
                normalized = str(key).strip().lower()
                if normalized in FORBIDDEN_TARGET_FIELDS:
                    raise ValueError(f"solver input contains forbidden target field at {path}.{key}")
                walk(child, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for i, child in enumerate(value):
                walk(child, f"{path}[{i}]")
    walk(payload)
    return True


@dataclass(frozen=True)
class Pair:
    pair_id: str
    request_a: str
    request_b: str
    question_id: str
    reward: int
    advantage: float


def validate_pairs(pairs: Sequence[Pair], rollouts: Mapping[str, Mapping], focal_ids: Iterable[str]):
    """Validate frozen Task25 pairs, uniqueness, group, advantage and focal membership."""
    if not pairs:
        raise ValueError("empty candidate pair set")
    focal = set(map(str, focal_ids))
    seen_requests = set()
    for pair in pairs:
        if pair.request_a == pair.request_b:
            raise ValueError("pair members must be different requests")
        if pair.request_a in seen_requests or pair.request_b in seen_requests:
            raise ValueError("candidate pairs overlap in rollout identity")
        seen_requests.update((pair.request_a, pair.request_b))
        if pair.request_a not in rollouts or pair.request_b not in rollouts:
            raise ValueError("pair refers to request outside frozen batch")
        ra, rb = rollouts[pair.request_a], rollouts[pair.request_b]
        if str(ra["question_id"]) != str(rb["question_id"]) or str(ra["question_id"]) != pair.question_id:
            raise ValueError("pair question IDs disagree")
        if int(ra["train_reward"]) != int(rb["train_reward"]) or int(ra["train_reward"]) != pair.reward:
            raise ValueError("pair reward classes disagree")
        aa = float(ra["original_group_advantage"])
        ab = float(rb["original_group_advantage"])
        if not np.isclose(aa, ab, rtol=0.0, atol=1e-7) or not np.isclose(aa, pair.advantage, rtol=0.0, atol=1e-7):
            raise ValueError("pair frozen advantages disagree")
        if pair.question_id not in focal:
            raise ValueError("Task25 frozen candidate pair is outside the frozen focal set")
    return {"pair_count": len(pairs), "positive_pairs": sum(p.reward == 1 for p in pairs),
            "negative_pairs": sum(p.reward == 0 for p in pairs), "unique_rollouts": len(seen_requests)}


def svd_nullspace(a: np.ndarray, rtol: float | None = None):
    """Return an orthonormal nullspace basis and a scale-aware rank report."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("constraint matrix must be a finite 2-D array")
    # Row scaling leaves the nullspace unchanged and prevents differently scaled
    # Batch/Focal constraints from dominating the SVD.
    norms = np.linalg.norm(a, axis=1)
    scaled = a.copy()
    nz = norms > 0.0
    scaled[nz] /= norms[nz, None]
    u, s, vh = np.linalg.svd(scaled, full_matrices=True)
    tol = (np.finfo(np.float64).eps * max(scaled.shape) * (s[0] if s.size else 0.0)
           if rtol is None else float(rtol) * (s[0] if s.size else 0.0))
    rank = int(np.sum(s > tol))
    basis = vh[rank:].T.copy()
    return basis, {"singular_values_scaled": s.tolist(), "rank_tolerance": tol,
                   "rank": rank, "nullspace_dimension": int(a.shape[1] - rank),
                   "row_norms": norms.tolist()}


def _unit(v: np.ndarray, name: str, tol: float = 1e-12):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n <= tol:
        return None, {"status": "DEGENERATE_OBJECTIVE", "norm": n, "name": name}
    return v / n, {"status": "FEASIBLE", "norm": n, "name": name}


def build_arm_directions(c_batch, c_focal, c_a2, c_a3, c_a4, c_a5,
                         batch_index: int = 1, random_resamples: int = 8):
    """Build A1-A5 directions in the joint Batch/Focal nullspace.

    Coefficients are pair-coordinate directional derivatives. A0 is the
    unperturbed baseline and has no direction.
    """
    coeffs = [np.asarray(x, dtype=np.float64) for x in (c_batch, c_focal, c_a2, c_a3, c_a4, c_a5)]
    k = coeffs[0].size
    if k == 0 or any(x.shape != (k,) or not np.isfinite(x).all() for x in coeffs):
        raise ValueError("all frozen coefficient vectors must be finite length-K vectors")
    a = np.vstack((coeffs[0], coeffs[1]))
    basis, rank_report = svd_nullspace(a)
    if basis.shape[1] == 0:
        return {}, {"status": "DEGENERATE_NULLSPACE", "constraint": rank_report}
    projector = basis @ basis.T

    seed = 2027000 + int(batch_index)
    rng = np.random.default_rng(seed)
    z = None
    for _ in range(int(random_resamples)):
        candidate = projector @ rng.standard_normal(k)
        if np.linalg.norm(candidate) > 1e-12:
            z = candidate
            break
    if z is None:
        return {}, {"status": "DEGENERATE_NULLSPACE", "constraint": rank_report,
                    "seed": seed, "resamples": int(random_resamples)}

    raw = {"A1": z, "A2": -projector @ coeffs[2], "A3": -projector @ coeffs[3],
           "A4": -projector @ coeffs[4], "A5": -projector @ coeffs[5]}
    directions, statuses = {}, {}
    for arm, vec in raw.items():
        directions[arm], statuses[arm] = _unit(vec, arm)
        if arm != "A1" and statuses[arm]["status"] == "FEASIBLE":
            own_coeff = coeffs[{"A2": 2, "A3": 3, "A4": 4, "A5": 5}[arm]]
            directional_derivative = float(np.dot(own_coeff, directions[arm]))
            if not np.isfinite(directional_derivative) or directional_derivative >= -1e-12:
                statuses[arm] = {**statuses[arm], "status": "INVALID_SIGN", "directional_derivative": directional_derivative}
            else:
                statuses[arm] = {**statuses[arm], "directional_derivative": directional_derivative}
    return directions, {"status": "FEASIBLE", "constraint": rank_report,
                        "seed": seed, "random_resamples": int(random_resamples),
                        "projector_residual_fro": float(np.linalg.norm(a @ projector, ord="fro")),
                        "direction_status": statuses}


def freeze_common_weights(pairs: Sequence[Pair], rollout_ids: Sequence[str], directions: Mapping[str, np.ndarray],
                          reference_radius: float, alpha: float = ALPHA):
    """Apply one common rollout-weight L2 radius and enforce the frozen box cap."""
    if not np.isfinite(reference_radius) or reference_radius <= 0.0:
        raise ValueError("reference radius must be positive and finite")
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be positive and finite")
    k = len(pairs)
    if set(directions) != {f"A{i}" for i in range(1, 6)}:
        raise ValueError("all five non-baseline directions must be available for a six-arm comparison")
    for arm, vec in directions.items():
        if np.asarray(vec).shape != (k,) or not np.isclose(np.linalg.norm(vec), 1.0, rtol=0, atol=1e-10):
            raise ValueError("direction {} is not a unit K-vector".format(arm))
    r_box = min((np.sqrt(2.0) * alpha / np.max(np.abs(v))) for v in directions.values())
    radius = min(float(reference_radius), float(r_box))
    if radius <= 0.0:
        raise ValueError("NO_COMMON_POSITIVE_RADIUS")
    id_set = set(map(str, rollout_ids))
    weights = {rid: 1.0 for rid in id_set}
    deltas = {"A0": {rid: 0.0 for rid in id_set}}
    weights_out = {"A0": dict(weights)}
    report = {"status": "FEASIBLE", "reference_radius": float(reference_radius),
              "box_radius": float(r_box), "common_radius": radius, "alpha": float(alpha),
              "radius_is_rollout_weight_l2": True,
              "all_interventions_share_radius": True,
              "no_elementwise_clamp": True}
    for arm, e in directions.items():
        x = (radius / np.sqrt(2.0)) * np.asarray(e, dtype=np.float64)
        dw = {rid: 0.0 for rid in id_set}
        for coeff, pair in zip(x, pairs):
            if pair.request_a not in id_set or pair.request_b not in id_set:
                raise ValueError("pair rollout outside frozen batch IDs")
            dw[pair.request_a] += float(coeff)
            dw[pair.request_b] -= float(coeff)
        new = {rid: 1.0 + dw[rid] for rid in id_set}
        if not np.isclose(np.linalg.norm(list(dw.values())), radius, rtol=1e-10, atol=1e-12):
            raise RuntimeError("realized rollout weight perturbation does not equal common radius")
        if max(abs(x) for x in dw.values()) > alpha + 1e-12:
            raise RuntimeError("rollout weight perturbation exceeds frozen box cap")
        if min(new.values()) < 1.0 - alpha - 1e-12 or max(new.values()) > 1.0 + alpha + 1e-12:
            raise RuntimeError("rollout weights outside frozen [0.5, 1.5] bounds")
        deltas[arm] = dw
        weights_out[arm] = new
    return weights_out, deltas, report


def make_branch_plan(batch_id: str, rollout_ids: Sequence[str], pairs: Sequence[Pair], weights: Mapping[str, Mapping[str, float]]):
    """Serialize real Task25-worker-compatible plans for independently restored arms."""
    ids = list(map(str, rollout_ids))
    if len(ids) != len(set(ids)) or set(ids) != set(next(iter(weights.values()))):
        raise ValueError("weight maps must cover the unique frozen rollout IDs exactly")
    if set(weights) != set(ARMS):
        raise ValueError("six-arm branch plan must include A0-A5")
    rows = []
    pair_members = {rid for p in pairs for rid in (p.request_a, p.request_b)}
    for arm in ARMS:
        w = {str(k): float(v) for k, v in weights[arm].items()}
        if set(w) != set(ids) or not np.isfinite(list(w.values())).all():
            raise ValueError(f"{arm}: invalid or incomplete weight map")
        changed = [rid for rid, val in w.items() if not np.isclose(val, 1.0, rtol=0.0, atol=1e-14)]
        rows.append({"branch_id": f"P1-{arm}", "batch_id": batch_id,
                     "branch_type": "task27_active_control", "arm": arm,
                     "weight_map": w, "changed_rollouts": len(changed),
                     "candidate_pair_count": len(pairs),
                     "changed_pair_member_count": len(set(changed) & pair_members)})
    return rows


def adamw_m0_m2_jacobian(g0, m0, v0, lr, beta1, beta2, eps, next_step,
                         eta_m0, weight_decay=0.0):
    """Elementwise frozen definitions for Task26 M0, M2, and full J_U.

    M0 is the Task26 norm-matched Euclidean map ``-eta_m0 * I``.
    M2 is the *deployed Task26 source* precondition-only map, whose scalar is
    ``lr`` (not the M0 norm-match eta). The textual Task27 shorthand writes
    eta in the M2 expression; where that conflicts with the frozen Task26
    implementation, this helper follows Task26 as required by the protocol.
    The full Jacobian includes the derivative of the second moment; M2 does not.
    """
    g, m, v = (np.asarray(z, dtype=np.float64) for z in (g0, m0, v0))
    if not (g.shape == m.shape == v.shape) or not np.isfinite(g).all() or not np.isfinite(m).all() or not np.isfinite(v).all():
        raise ValueError("AdamW arrays must be finite and have identical shapes")
    if (np.any(v < 0) or lr <= 0 or not np.isfinite(eta_m0) or eta_m0 <= 0 or
            not (0 < beta1 < 1 and 0 < beta2 < 1) or eps <= 0 or next_step <= 0):
        raise ValueError("invalid AdamW parameters")
    b1c, b2c = 1.0 - beta1 ** next_step, 1.0 - beta2 ** next_step
    mhat = (beta1 * m + (1.0 - beta1) * g) / b1c
    vhat = (beta2 * v + (1.0 - beta2) * g * g) / b2c
    root = np.sqrt(vhat)
    den = root + eps
    # Decoupled weight decay contributes to finite U but has zero derivative
    # with respect to the current gradient in standard AdamW.
    m0_map = np.full_like(g, -eta_m0)
    m2 = -lr * ((1.0 - beta1) / b1c) / den
    ju = m2 + lr * (((1.0 - beta2) / b2c) * mhat * g / (np.maximum(root, np.finfo(np.float64).tiny) * den * den))
    ju[root == 0.0] = m2[root == 0.0]
    return m0_map, m2, ju


def norm_matched_euclidean_scale(actual_baseline_update, baseline_gradient):
    """Task26 euc_norm scale eta=||u0_actual||_2/||g0||_2, accumulated FP64."""
    u = np.asarray(actual_baseline_update, dtype=np.float64)
    g = np.asarray(baseline_gradient, dtype=np.float64)
    if u.shape != g.shape or not np.isfinite(u).all() or not np.isfinite(g).all():
        raise ValueError("u0 and g0 must be finite arrays with the same shape")
    gn = float(np.linalg.norm(g))
    if gn <= 0.0:
        raise ValueError("baseline gradient norm must be positive")
    return float(np.linalg.norm(u) / gn)


def weighted_gradient_from_pairs(g0, pair_grad_diffs, pair_coordinates):
    """Small synthetic/reference identity g(w)=g0+D x."""
    g0 = np.asarray(g0, dtype=np.float64)
    d = np.asarray(pair_grad_diffs, dtype=np.float64)
    x = np.asarray(pair_coordinates, dtype=np.float64)
    if d.shape != (g0.size, x.size):
        raise ValueError("pair gradient matrix must be [parameter, pair]")
    return g0 + d @ x
