"""
Task 27 Iso-Gain RLVR CPU 设计接口 (Pure CPU, Python 3.6+ 标准库).

约束声明:
- 不提前选择最终扰动强度 (step_size) 或最终 Anchor 数量。
- 不访问 Evaluation 数据。
- 不执行 GPU 更新。
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _is_finite_vec(vec: Sequence[float]) -> bool:
    return all(math.isfinite(x) for x in vec)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimension mismatch: {} vs {}".format(len(a), len(b)))
    return sum(x * y for x, y in zip(a, b))


def validate_anchor_eval_isolation(
    anchor_ids: Iterable[str],
    eval_ids: Optional[Iterable[str]] = None,
) -> None:
    """校验独立 Anchor 集合与 Evaluation 集合严格互斥."""
    if eval_ids is None:
        return
    anchor_set = set(anchor_ids)
    eval_set = set(eval_ids)
    overlap = anchor_set.intersection(eval_set)
    if overlap:
        raise ValueError(
            "Anchor-Eval isolation violated; overlapping IDs: {}".format(sorted(overlap))
        )


def aggregate_anchor_gradients(
    anchor_grads: Dict[str, Sequence[float]],
    anchor_weights: Optional[Dict[str, float]] = None,
    eval_ids: Optional[Iterable[str]] = None,
) -> List[float]:
    """
    Anchor-aware M2 聚合接口: 将各锚点梯度聚合为单个保持梯度.
    - Primary candidate (优先实现 A): Unweighted Mean Anchor-aware M2 (anchor_weights=None).
    - Competing candidate: Active-Set Anchor-aware M2 (传入显式 anchor_weights).
    不预设最终 Anchor 数量.
    """
    if not anchor_grads:
        raise ValueError("anchor_grads must be non-empty.")

    validate_anchor_eval_isolation(anchor_grads.keys(), eval_ids)

    ids = list(anchor_grads.keys())
    dim = len(anchor_grads[ids[0]])
    if dim == 0:
        raise ValueError("Gradient dimension must be > 0.")

    for aid in ids:
        g = anchor_grads[aid]
        if len(g) != dim:
            raise ValueError("Inconsistent gradient dimension for anchor {}".format(aid))
        if not _is_finite_vec(g):
            raise ValueError("Non-finite gradient detected for anchor {}".format(aid))

    if anchor_weights is None:
        w_map = {aid: 1.0 / len(ids) for aid in ids}
    else:
        w_sum = sum(anchor_weights.get(aid, 0.0) for aid in ids)
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            raise ValueError("anchor_weights must have positive finite sum.")
        w_map = {aid: anchor_weights.get(aid, 0.0) / w_sum for aid in ids}
        for aid, w in w_map.items():
            if w < 0.0 or not math.isfinite(w):
                raise ValueError("Invalid weight {} for anchor {}".format(w, aid))

    agg = [0.0] * dim
    for aid in ids:
        w = w_map[aid]
        g = anchor_grads[aid]
        for k in range(dim):
            agg[k] += w * g[k]
    return agg


def compute_optimizer_aware_adjoint(
    agg_ret_grad: Sequence[float],
    inv_preconditioner: Sequence[float],
) -> List[float]:
    """
    计算 Optimizer-aware 伴随向量: tilde_g_ret = P_t^{-1} g_ret.
    """
    if len(agg_ret_grad) != len(inv_preconditioner):
        raise ValueError("Dimension mismatch between agg_ret_grad and inv_preconditioner.")
    if not _is_finite_vec(agg_ret_grad) or not _is_finite_vec(inv_preconditioner):
        raise ValueError("Inputs to compute_optimizer_aware_adjoint must be finite.")
    for p in inv_preconditioner:
        if p <= 0.0:
            raise ValueError("inv_preconditioner entries must be strictly positive.")
    return [g * p for g, p in zip(agg_ret_grad, inv_preconditioner)]


class SampleRecord(object):
    """合成/CPU 样本记录，包含同题同奖励分组键 (question_id, reward)."""

    def __init__(
        self,
        sample_id: str,
        question_id: str,
        reward: float,
        base_weight: float,
        grad: Sequence[float],
    ) -> None:
        self.sample_id = sample_id
        self.question_id = question_id
        self.reward = reward
        self.base_weight = base_weight
        self.grad = list(grad)


class IsoGainPerturbationResult(object):
    """Iso-Gain 扰动求解结果."""

    def __init__(
        self,
        deltas: List[float],
        new_weights: List[float],
        updated_grad: List[float],
        gain_inner_product_change: float,
        retention_inner_product_change: float,
        group_delta_sums: Dict[Tuple[str, float], float],
        is_nonzero: bool,
        is_finite: bool,
    ) -> None:
        self.deltas = deltas
        self.new_weights = new_weights
        self.updated_grad = updated_grad
        self.gain_inner_product_change = gain_inner_product_change
        self.retention_inner_product_change = retention_inner_product_change
        self.group_delta_sums = group_delta_sums
        self.is_nonzero = is_nonzero
        self.is_finite = is_finite


def solve_isogain_perturbation(
    samples: Sequence[SampleRecord],
    adjoint_vec: Sequence[float],
    gain_direction: Sequence[float],
    step_size: float,
    anchor_ids: Optional[Iterable[str]] = None,
    eval_ids: Optional[Iterable[str]] = None,
) -> IsoGainPerturbationResult:
    """
    在同题同奖励组内权重守恒与 Batch/Focal 一阶等优化收益约束下，
    沿 Optimizer-aware 伴随向量负方向求解有限非零扰动.
    step_size 由调用方传入，接口不提前选择最终扰动强度.
    """
    if anchor_ids is not None:
        validate_anchor_eval_isolation(anchor_ids, eval_ids)

    if not samples:
        raise ValueError("samples must be non-empty.")
    if step_size <= 0.0 or not math.isfinite(step_size):
        raise ValueError("step_size must be positive and finite.")
    if not _is_finite_vec(adjoint_vec) or not _is_finite_vec(gain_direction):
        raise ValueError("adjoint_vec and gain_direction must be finite.")

    dim = len(adjoint_vec)
    if len(gain_direction) != dim:
        raise ValueError("gain_direction dimension mismatch.")

    n = len(samples)
    s = [0.0] * n
    u = [0.0] * n
    groups: Dict[Tuple[str, float], List[int]] = {}

    for idx, rec in enumerate(samples):
        if len(rec.grad) != dim:
            raise ValueError("Sample {} grad dimension mismatch.".format(rec.sample_id))
        if not _is_finite_vec(rec.grad) or not math.isfinite(rec.base_weight):
            raise ValueError("Non-finite data in sample {}.".format(rec.sample_id))
        s[idx] = _dot(adjoint_vec, rec.grad)
        u[idx] = _dot(gain_direction, rec.grad)
        key = (rec.question_id, rec.reward)
        groups.setdefault(key, []).append(idx)

    # 1. 同题同奖励组内中心化，确保 sum_{i in C_{q,r}} delta_i = 0
    s_hat = [0.0] * n
    u_hat = [0.0] * n
    for indices in groups.values():
        m = float(len(indices))
        s_mean = sum(s[i] for i in indices) / m
        u_mean = sum(u[i] for i in indices) / m
        for i in indices:
            s_hat[i] = s[i] - s_mean
            u_hat[i] = u[i] - u_mean

    # 2. Batch/Focal 一阶等优化收益正交投影: <u_hat, delta> = 0
    uu = sum(x * x for x in u_hat)
    if uu > 1e-18:
        su = sum(x * y for x, y in zip(s_hat, u_hat))
        coeff = su / uu
        s_tilde = [x - coeff * y for x, y in zip(s_hat, u_hat)]
    else:
        s_tilde = list(s_hat)

    deltas = [-step_size * x for x in s_tilde]
    new_weights = [samples[i].base_weight + deltas[i] for i in range(n)]

    # 计算更新后梯度与一阶变化量
    updated_grad = [0.0] * dim
    for i in range(n):
        w = new_weights[i]
        g = samples[i].grad
        for k in range(dim):
            updated_grad[k] += w * g[k]

    gain_change = sum(deltas[i] * u[i] for i in range(n))
    ret_change = sum(deltas[i] * s[i] for i in range(n))
    group_delta_sums = {
        key: sum(deltas[i] for i in indices) for key, indices in groups.items()
    }

    is_nonzero = any(abs(d) > 1e-15 for d in deltas)
    is_finite = (
        _is_finite_vec(deltas)
        and _is_finite_vec(new_weights)
        and _is_finite_vec(updated_grad)
        and math.isfinite(gain_change)
        and math.isfinite(ret_change)
    )

    return IsoGainPerturbationResult(
        deltas=deltas,
        new_weights=new_weights,
        updated_grad=updated_grad,
        gain_inner_product_change=gain_change,
        retention_inner_product_change=ret_change,
        group_delta_sums=group_delta_sums,
        is_nonzero=is_nonzero,
        is_finite=is_finite,
    )