#!/usr/bin/env python3
"""Task29-B R1.1 Frozen Beyond-Chance Forgetting Statistics."""
import math
from typing import Optional, Sequence


N_PER_ARM = 32
N_TOTAL = 64
MIN_CS = 24
MIN_DIFF = 9


def _comb(n: int, k: int) -> int:
    if hasattr(math, "comb"):
        return math.comb(n, k)
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    res = 1
    for i in range(k):
        res = res * (n - i) // (i + 1)
    return res


class QuestionPair:
    def __init__(self, qid: str, n_base: int, c_base: int, n_target: int, c_target: int) -> None:
        self.qid = qid
        self.n_base = n_base
        self.c_base = c_base
        self.n_target = n_target
        self.c_target = c_target


def indicator_forgetting(c_s: int, c_t: int) -> int:
    """I_q = int(c_s >= 24 and c_s - c_t >= 9)."""
    return int(c_s >= MIN_CS and (c_s - c_t) >= MIN_DIFF)


def h_hypergeom(K: int) -> float:
    """Exact hypergeometric null probability h(K) for N_s=32, N_t=32."""
    if K < 0 or K > N_TOTAL:
        raise ValueError(f"K={K} out of valid range [0, {N_TOTAL}]")
    denom = _comb(N_TOTAL, K)
    total = 0.0
    for a in range(max(0, K - N_PER_ARM), min(N_PER_ARM, K) + 1):
        if a >= MIN_CS and (2 * a - K) >= MIN_DIFF:
            total += _comb(N_PER_ARM, a) * _comb(N_PER_ARM, K - a) / denom
    return total


def compute_beyond_chance_forgetting_r11(
    pairs: Sequence[QuestionPair],
    noop_pairs: Optional[Sequence[QuestionPair]] = None,
) -> dict:
    """Compute frozen R1.1 metrics: F, E, F_beyond (unclamped)."""
    f_list = []
    e_list = []

    for p in pairs:
        if p.n_base != N_PER_ARM or p.n_target != N_PER_ARM:
            raise ValueError(
                f"Question {p.qid} has n_base={p.n_base}, n_target={p.n_target}; expected {N_PER_ARM}"
            )
        f_q = indicator_forgetting(p.c_base, p.c_target)
        k_q = p.c_base + p.c_target
        e_q = h_hypergeom(k_q)
        f_list.append(f_q)
        e_list.append(e_q)

    total_f = sum(f_list)
    total_e = sum(e_list)
    f_beyond = total_f - total_e

    res = {
        "protocol": "R1.1",
        "num_questions": len(pairs),
        "F": total_f,
        "E": total_e,
        "F_beyond": f_beyond,
    }

    if noop_pairs is not None:
        noop_res = compute_beyond_chance_forgetting_r11(noop_pairs, noop_pairs=None)
        res["noop_control"] = {
            "num_questions": noop_res["num_questions"],
            "F": noop_res["F"],
            "E": noop_res["E"],
            "F_beyond": noop_res["F_beyond"],
        }

    return res