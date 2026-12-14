"""Exact diagonal AdamW update map and its JVP/VJP for one optimizer step."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Optional

import torch


@dataclass(frozen=True)
class AdamWSpec:
    lr: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    step: int = 1
    clip_norm: Optional[float] = None
    maximize: bool = False

    def validate(self) -> None:
        if self.lr < 0 or not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("invalid AdamW lr/betas")
        if self.eps < 0 or self.weight_decay < 0 or self.step < 1:
            raise ValueError("invalid AdamW eps/weight_decay/step")
        if self.clip_norm is not None and self.clip_norm <= 0:
            raise ValueError("clip_norm must be positive")


def _check_shapes(theta: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor,
                  exp_avg_sq: torch.Tensor) -> None:
    if not (theta.shape == grad.shape == exp_avg.shape == exp_avg_sq.shape):
        raise ValueError("AdamW tensor shapes differ")
    if not all(torch.isfinite(x).all() for x in (theta, grad, exp_avg, exp_avg_sq)):
        raise FloatingPointError("nonfinite AdamW input")


def _clip_input(grad: torch.Tensor, spec: AdamWSpec) -> tuple[torch.Tensor, float, bool, float]:
    raw = -grad if spec.maximize else grad
    norm = torch.linalg.vector_norm(raw.double())
    norm_value = float(norm.item())
    if spec.clip_norm is None or norm_value <= spec.clip_norm:
        return raw, 1.0, False, norm_value
    scale = float(spec.clip_norm / max(norm_value, 1e-300))
    return raw * scale, scale, True, norm_value


def actual_adamw_update(theta: torch.Tensor, grad: torch.Tensor, exp_avg: torch.Tensor,
                        exp_avg_sq: torch.Tensor, spec: AdamWSpec) -> dict[str, torch.Tensor | float | bool]:
    """Return the real single-step parameter displacement and next moments."""
    spec.validate()
    _check_shapes(theta, grad, exp_avg, exp_avg_sq)
    g, clip_scale, clipped, raw_norm = _clip_input(grad, spec)
    b1c = 1.0 - spec.beta1 ** spec.step
    b2c = 1.0 - spec.beta2 ** spec.step
    m_new = exp_avg * spec.beta1 + g * (1.0 - spec.beta1)
    v_new = exp_avg_sq * spec.beta2 + g.square() * (1.0 - spec.beta2)
    m_hat = m_new / b1c
    v_hat = v_new / b2c
    denom = torch.sqrt(v_hat) + spec.eps
    update = -spec.lr * (m_hat / denom + spec.weight_decay * theta)
    if not torch.isfinite(update).all():
        raise FloatingPointError("nonfinite AdamW update")
    return {"update": update, "theta_new": theta + update, "exp_avg_new": m_new,
            "exp_avg_sq_new": v_new, "clip_scale": clip_scale, "clipped": clipped,
            "raw_grad_norm": raw_norm}


def _diagonal_d_update_d_clipped_grad(g: torch.Tensor, exp_avg: torch.Tensor,
                                      exp_avg_sq: torch.Tensor,
                                      spec: AdamWSpec) -> torch.Tensor:
    """Elementwise derivative of the AdamW displacement w.r.t. clipped g."""
    b1c = 1.0 - spec.beta1 ** spec.step
    b2c = 1.0 - spec.beta2 ** spec.step
    m_new = exp_avg * spec.beta1 + g * (1.0 - spec.beta1)
    v_new = exp_avg_sq * spec.beta2 + g.square() * (1.0 - spec.beta2)
    m_hat = m_new / b1c
    v_hat = v_new / b2c
    root = torch.sqrt(v_hat)
    denom = root + spec.eps
    dm = (1.0 - spec.beta1) / b1c
    dv_dg = 2.0 * (1.0 - spec.beta2) * g / b2c
    ddenom_dg = dv_dg / (2.0 * root.clamp_min(torch.finfo(root.dtype).tiny))
    return -spec.lr * (dm / denom - m_hat * ddenom_dg / denom.square())


def adamw_jvp(grad: torch.Tensor, tangent: torch.Tensor, exp_avg: torch.Tensor,
              exp_avg_sq: torch.Tensor, spec: AdamWSpec) -> torch.Tensor:
    """Compute J_U tangent, including the global-norm clipping Jacobian."""
    spec.validate()
    if not (grad.shape == tangent.shape == exp_avg.shape == exp_avg_sq.shape):
        raise ValueError("AdamW JVP tensor shapes differ")
    raw = -grad if spec.maximize else grad
    d_raw = -tangent if spec.maximize else tangent
    norm = torch.linalg.vector_norm(raw.double()).to(raw.dtype)
    if spec.clip_norm is not None and float(norm.item()) > spec.clip_norm:
        c = spec.clip_norm / norm
        d_clip = c * (d_raw - raw * (torch.sum(raw * d_raw) / norm.square()))
        g_clip = c * raw
    else:
        d_clip, g_clip = d_raw, raw
    q = _diagonal_d_update_d_clipped_grad(g_clip, exp_avg, exp_avg_sq, spec)
    return q * d_clip


def adamw_vjp(grad: torch.Tensor, cotangent: torch.Tensor, exp_avg: torch.Tensor,
              exp_avg_sq: torch.Tensor, spec: AdamWSpec) -> torch.Tensor:
    """Compute J_U^T cotangent, including clipping and maximize convention."""
    spec.validate()
    if not (grad.shape == cotangent.shape == exp_avg.shape == exp_avg_sq.shape):
        raise ValueError("AdamW VJP tensor shapes differ")
    raw = -grad if spec.maximize else grad
    norm = torch.linalg.vector_norm(raw.double()).to(raw.dtype)
    if spec.clip_norm is not None and float(norm.item()) > spec.clip_norm:
        c = spec.clip_norm / norm
        g_clip = c * raw
    else:
        c = torch.ones((), dtype=raw.dtype, device=raw.device)
        g_clip = raw
    q = _diagonal_d_update_d_clipped_grad(g_clip, exp_avg, exp_avg_sq, spec)
    z = q * cotangent
    if spec.clip_norm is not None and float(norm.item()) > spec.clip_norm:
        z = c * (z - raw * (torch.sum(raw * z) / norm.square()))
    if spec.maximize:
        z = -z
    return z


def m0_preconditioned_anchor(anchor_grad: torch.Tensor, lr: float) -> torch.Tensor:
    """Task27 M0 frozen mapping: P_M0=-eta*I."""
    if lr < 0 or not torch.isfinite(anchor_grad).all():
        raise ValueError("invalid M0 inputs")
    return -float(lr) * anchor_grad


def m2_preconditioned_anchor(anchor_grad: torch.Tensor, baseline_grad: torch.Tensor,
                             exp_avg_sq: torch.Tensor, lr: float, beta1: float = 0.9,
                             beta2: float = 0.999, eps: float = 1e-8,
                             next_step: int = 1) -> torch.Tensor:
    """Task27's frozen precondition-only M2, not the full AdamW Jacobian.

    Uses the next-step bias-corrected second moment constructed from the frozen
    old second moment and the current baseline gradient.
    """
    if not (anchor_grad.shape == baseline_grad.shape == exp_avg_sq.shape):
        raise ValueError("M2 tensor shapes differ")
    if not all(torch.isfinite(x).all() for x in (anchor_grad, baseline_grad, exp_avg_sq)):
        raise FloatingPointError("nonfinite M2 input")
    if lr < 0 or not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or eps < 0 or next_step < 1:
        raise ValueError("invalid M2 hyperparameters")
    v_next = beta2 * exp_avg_sq + (1.0 - beta2) * baseline_grad.square()
    v_hat_next = v_next / (1.0 - beta2 ** next_step)
    scale = -float(lr) * (1.0 - beta1) / (1.0 - beta1 ** next_step)
    return scale * anchor_grad / (torch.sqrt(v_hat_next) + eps)


def _global_clip_parts(grads: list[torch.Tensor], spec: AdamWSpec):
    raw = [(-g if spec.maximize else g) for g in grads]
    norm_sq = sum(torch.sum(g.double() * g.double()) for g in raw)
    norm = torch.sqrt(norm_sq)
    clipped = spec.clip_norm is not None and float(norm.item()) > float(spec.clip_norm)
    scale = float(spec.clip_norm / max(float(norm.item()), 1e-300)) if clipped else 1.0
    return raw, norm, scale, clipped


def actual_adamw_update_global(params: list[torch.Tensor], grads: list[torch.Tensor],
                               exp_avgs: list[torch.Tensor], exp_avg_sqs: list[torch.Tensor],
                               spec: AdamWSpec) -> dict[str, object]:
    """Actual global-norm-clipped AdamW update across a parameter list."""
    if not (len(params) == len(grads) == len(exp_avgs) == len(exp_avg_sqs)):
        raise ValueError("global AdamW parameter-list lengths differ")
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs, strict=True):
        _check_shapes(p, g, m, v)
    raw, norm, scale, clipped = _global_clip_parts(grads, spec)
    base = replace(spec, clip_norm=None, maximize=False)
    rows = [actual_adamw_update(p, g * scale, m, v, base)
            for p, g, m, v in zip(params, raw, exp_avgs, exp_avg_sqs, strict=True)]
    return {"rows": rows, "raw_grad_norm": float(norm.item()), "clip_scale": scale,
            "clipped": clipped}


def adamw_jvp_global(grads: list[torch.Tensor], tangents: list[torch.Tensor],
                     exp_avgs: list[torch.Tensor], exp_avg_sqs: list[torch.Tensor],
                     spec: AdamWSpec) -> list[torch.Tensor]:
    """J_U tangent with one global clipping Jacobian across all tensors."""
    if not (len(grads) == len(tangents) == len(exp_avgs) == len(exp_avg_sqs)):
        raise ValueError("global AdamW JVP list lengths differ")
    raw, norm, scale, clipped = _global_clip_parts(grads, spec)
    d_raw = [(-d if spec.maximize else d) for d in tangents]
    base = replace(spec, clip_norm=None, maximize=False)
    dot = sum(torch.sum(g.double() * d.double()) for g, d in zip(raw, d_raw, strict=True)) if clipped else None
    norm_sq = norm.double().square().clamp_min(1e-300)
    outs = []
    for i, (g, d) in enumerate(zip(raw, d_raw, strict=True)):
        g_clip = g * scale
        d_clip = scale * (d - g * (dot.to(d.dtype) / norm_sq.to(d.dtype))) if clipped else d
        q = _diagonal_d_update_d_clipped_grad(g_clip, exp_avgs[i], exp_avg_sqs[i], base)
        outs.append(q * d_clip)
    return outs


def adamw_vjp_global(grads: list[torch.Tensor], cotangents: list[torch.Tensor],
                     exp_avgs: list[torch.Tensor], exp_avg_sqs: list[torch.Tensor],
                     spec: AdamWSpec) -> list[torch.Tensor]:
    """J_U^T cotangent with one global clipping Jacobian across all tensors."""
    if not (len(grads) == len(cotangents) == len(exp_avgs) == len(exp_avg_sqs)):
        raise ValueError("global AdamW VJP list lengths differ")
    raw, norm, scale, clipped = _global_clip_parts(grads, spec)
    base = replace(spec, clip_norm=None, maximize=False)
    z = []
    for g, c, m, v in zip(raw, cotangents, exp_avgs, exp_avg_sqs, strict=True):
        g_clip = g * scale
        q = _diagonal_d_update_d_clipped_grad(g_clip, m, v, base)
        z.append(q * c)
    if clipped:
        norm_sq = norm.double().square().clamp_min(1e-300)
        dot = sum(torch.sum(g.double() * zi.double()) for g, zi in zip(raw, z, strict=True))
        z = [scale * (zi - g * (dot / norm_sq).to(g.dtype))
             for g, zi in zip(raw, z, strict=True)]
    if spec.maximize:
        z = [-x for x in z]
    return z

