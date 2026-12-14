"""Same-reward credit perturbation projections for Task32 online Iso-Gain."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable, Sequence

import torch


@dataclass
class ProjectionResult:
    delta: torch.Tensor
    equality_residual: float
    halfspace_margin: float | None
    box_violation: float
    l2_norm: float
    iterations: int
    fallback: bool
    gain_equality_residual: float | None = None


def _groups_to_indices(groups: Sequence[Hashable], n: int) -> list[list[int]]:
    if len(groups) != n:
        raise ValueError("group metadata length differs from weight vector")
    index: dict[Hashable, list[int]] = {}
    for i, group in enumerate(groups):
        index.setdefault(group, []).append(i)
    return list(index.values())


def center_same_reward_delta(delta: torch.Tensor, group_reward_keys: Sequence[Hashable],
                             eligible_groups: Iterable[Hashable] | None = None) -> torch.Tensor:
    """Enforce zero-sum perturbations within each (question, reward) subgroup.

    Singleton subgroups are set to zero. If eligible_groups is supplied,
    noneligible question groups retain zero perturbation.
    """
    out = delta.detach().clone()
    indices = _groups_to_indices(group_reward_keys, out.numel())
    eligible = None if eligible_groups is None else set(eligible_groups)
    for idx in indices:
        question_key = group_reward_keys[idx[0]][0] if isinstance(group_reward_keys[idx[0]], tuple) else group_reward_keys[idx[0]]
        if eligible is not None and question_key not in eligible:
            out[idx] = 0
        elif len(idx) <= 1:
            out[idx] = 0
        else:
            out[idx] -= out[idx].mean()
    return out


def equality_projection(delta: torch.Tensor, group_reward_keys: Sequence[Hashable],
                        eligible_groups: Iterable[Hashable] | None = None) -> torch.Tensor:
    return center_same_reward_delta(delta, group_reward_keys, eligible_groups)


def halfspace_projection(delta: torch.Tensor, normal: torch.Tensor,
                         group_reward_keys: Sequence[Hashable] | None = None,
                         eligible_groups: Iterable[Hashable] | None = None,
                         tolerance: float = 1e-12) -> tuple[torch.Tensor, bool]:
    """Project onto a^T delta >= 0, within the equality-constraint tangent."""
    if delta.shape != normal.shape:
        raise ValueError("halfspace normal shape differs from delta")
    d = delta.clone()
    a = normal.to(device=d.device, dtype=d.dtype).clone()
    if group_reward_keys is not None:
        d = equality_projection(d, group_reward_keys, eligible_groups)
        a = equality_projection(a, group_reward_keys, eligible_groups)
    margin = torch.dot(a.reshape(-1), d.reshape(-1))
    if float(margin.item()) >= -tolerance:
        return d, False
    norm_sq = torch.dot(a.reshape(-1), a.reshape(-1))
    if not torch.isfinite(norm_sq) or float(norm_sq.item()) <= tolerance:
        return torch.zeros_like(d), True
    d = d + (-margin / norm_sq) * a
    if group_reward_keys is not None:
        d = equality_projection(d, group_reward_keys, eligible_groups)
    if float(torch.dot(a.reshape(-1), d.reshape(-1)).item()) < -10 * tolerance:
        return torch.zeros_like(d), True
    return d, False


def gain_equality_projection(delta: torch.Tensor, normal: torch.Tensor,
                             group_reward_keys: Sequence[Hashable],
                             eligible_groups: Iterable[Hashable] | None = None,
                             tolerance: float = 1e-12) -> tuple[torch.Tensor, bool]:
    """Project onto subgroup zero-sum plus the first-order gain-neutral plane."""
    d = equality_projection(delta, group_reward_keys, eligible_groups)
    a = equality_projection(normal.to(device=d.device, dtype=d.dtype), group_reward_keys, eligible_groups)
    denom = torch.dot(a.reshape(-1), a.reshape(-1))
    if not torch.isfinite(denom) or float(denom.item()) <= tolerance:
        if abs(float(torch.dot(a.reshape(-1), d.reshape(-1)).item())) <= tolerance:
            return d, False
        return torch.zeros_like(d), True
    d = d - (torch.dot(a.reshape(-1), d.reshape(-1)) / denom) * a
    d = equality_projection(d, group_reward_keys, eligible_groups)
    if abs(float(torch.dot(a.reshape(-1), d.reshape(-1)).item())) > 10 * tolerance:
        return torch.zeros_like(d), True
    return d, False


def project_weight_delta(candidate: torch.Tensor, group_reward_keys: Sequence[Hashable],
                         halfspace_normal: torch.Tensor | None = None,
                         gain_equality_normal: torch.Tensor | None = None,
                         eligible_groups: Iterable[Hashable] | None = None,
                         alpha: float = 0.5, radius: float | None = None,
                         iterations: int = 100, tolerance: float = 1e-8) -> ProjectionResult:
    """Cyclic feasible projection then radial shrinkage; not a global joint optimum."""
    if alpha < 0 or iterations < 1:
        raise ValueError("invalid alpha or iteration limit")
    n = candidate.numel()
    if radius is None:
        radius = 0.1 * (n ** 0.5)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    keys = list(group_reward_keys)
    # Normalize halfspace_normal in FP64 after subgroup centering so small-scale
    # learning-gain coefficients are not falsely rejected by an absolute 1e-12 norm_sq threshold.
    hs_unit = None
    hs_fallback_reason = None
    if halfspace_normal is not None:
        a_centered = equality_projection(halfspace_normal.double(), keys, eligible_groups)
        a_norm = torch.linalg.vector_norm(a_centered.reshape(-1))
        if not torch.isfinite(a_norm) or float(a_norm.item()) <= 0.0:
            hs_fallback_reason = "nonfinite_or_zero_centered_halfspace_normal"
            zero = torch.zeros_like(candidate)
            return ProjectionResult(
                delta=zero, equality_residual=0.0, halfspace_margin=0.0,
                box_violation=0.0, l2_norm=0.0, iterations=0, fallback=True,
                gain_equality_residual=None if gain_equality_normal is None else 0.0,
            )
        hs_unit = (a_centered / a_norm).to(device=candidate.device, dtype=candidate.dtype)

    delta = equality_projection(candidate, keys, eligible_groups)
    fallback = False
    used = 0
    for used in range(1, iterations + 1):
        before = delta.clone()
        delta = torch.clamp(delta, min=-alpha, max=alpha)
        delta = equality_projection(delta, keys, eligible_groups)
        if gain_equality_normal is not None:
            delta, used_fallback = gain_equality_projection(delta, gain_equality_normal, keys, eligible_groups)
            fallback = fallback or used_fallback
            delta = torch.clamp(delta, min=-alpha, max=alpha)
            delta = equality_projection(delta, keys, eligible_groups)
        if hs_unit is not None:
            delta, used_fallback = halfspace_projection(delta, hs_unit, keys, eligible_groups)
            fallback = fallback or used_fallback
            delta = torch.clamp(delta, min=-alpha, max=alpha)
            delta = equality_projection(delta, keys, eligible_groups)
        if float(torch.linalg.vector_norm(delta - before).item()) <= tolerance:
            break
    if gain_equality_normal is not None:
        delta, used_fallback = gain_equality_projection(delta, gain_equality_normal, keys, eligible_groups)
        fallback = fallback or used_fallback
    if hs_unit is not None and float(torch.dot(delta.double().reshape(-1), hs_unit.double().reshape(-1)).item()) < -tolerance:
        delta, used_fallback = halfspace_projection(delta, hs_unit, keys, eligible_groups)
        fallback = fallback or used_fallback
    norm = float(torch.linalg.vector_norm(delta.double()).item())
    if norm > radius and norm > 0:
        delta *= radius / norm
    # Homogeneous equality/halfspace constraints survive radial shrinking.
    eq_resid = max((abs(float(delta[idx].sum().item())) for idx in _groups_to_indices(keys, n)), default=0.0)
    margin = None if halfspace_normal is None else float(torch.dot(delta.double().reshape(-1), halfspace_normal.double().reshape(-1)).item())
    gain_equality_residual = (None if gain_equality_normal is None else
                              abs(float(torch.dot(delta, gain_equality_normal).item())))
    box_v = max(0.0, float(delta.abs().max().item()) - alpha) if n else 0.0
    if (eq_resid > 10 * tolerance or (margin is not None and margin < -10 * tolerance) or
        (gain_equality_residual is not None and gain_equality_residual > 10 * tolerance) or box_v > 10 * tolerance):
        delta = torch.zeros_like(delta)
        fallback = True
        eq_resid = 0.0
        margin = None if halfspace_normal is None else 0.0
        box_v = 0.0
    return ProjectionResult(delta, eq_resid, margin, box_v,
                            float(torch.linalg.vector_norm(delta.double()).item()), used, fallback,
                            gain_equality_residual)


def eligible_mixed_questions(question_ids: Sequence[str], rewards: Sequence[float]) -> set[str]:
    if len(question_ids) != len(rewards):
        raise ValueError("question/reward lengths differ")
    reward_sets: dict[str, set[float]] = {}
    for q, r in zip(question_ids, rewards, strict=True):
        reward_sets.setdefault(str(q), set()).add(float(r))
    return {q for q, values in reward_sets.items() if len(values) > 1}

