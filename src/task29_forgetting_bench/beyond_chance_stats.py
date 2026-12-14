#!/usr/bin/env python3
"""Exact Beyond-Chance Forgetting Statistics (Part 6.3)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def comb_prob_at_least_one(n: int, c: int, k: int) -> float:
    """h(K): Exact probability of >=1 success in K draws without replacement."""
    if k <= 0 or c <= 0 or n <= 0:
        return 0.0
    if k > n:
        k = n
    if c >= n or (n - c) < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def poisson_upper_tail(lam: float, k_obs: int) -> float:
    """Exact Poisson upper-tail P(X >= k_obs) for X ~ Poisson(lam)."""
    if k_obs <= 0:
        return 1.0
    if lam <= 0.0:
        return 0.0
    cdf = 0.0
    term = math.exp(-lam)
    for i in range(k_obs):
        cdf += term
        term *= lam / (i + 1)
    return max(0.0, min(1.0, 1.0 - cdf))


@dataclass
class QuestionPair:
    qid: str
    n_base: int
    c_base: int
    n_target: int
    c_target: int


def compute_beyond_chance_forgetting(
    pairs: Sequence[QuestionPair],
    k: int = 16,
    noop_pairs: Sequence[QuestionPair] | None = None,
) -> dict:
    """Compute h(K), E, F, F_beyond, Poisson upper-tail, and optional No-op control."""
    h_base_list = []
    h_target_list = []
    f_list = []
    e_list = []

    for p in pairs:
        hb = comb_prob_at_least_one(p.n_base, p.c_base, k)
        ht = comb_prob_at_least_one(p.n_target, p.c_target, k)
        h_base_list.append(hb)
        h_target_list.append(ht)
        f_q = max(0.0, hb - ht)
        f_list.append(f_q)
        n_tot = p.n_base + p.n_target
        c_tot = p.c_base + p.c_target
        if n_tot > 0:
            h_pool = comb_prob_at_least_one(n_tot, c_tot, k)
            e_q = h_pool * (1.0 - h_pool)
        else:
            e_q = 0.0
        e_list.append(e_q)

    total_f = sum(f_list)
    total_e = sum(e_list)
    f_beyond = total_f - total_e
    p_poisson = poisson_upper_tail(total_e, math.ceil(total_f))

    res = {
        "num_questions": len(pairs),
        "K": k,
        "mean_h_base": sum(h_base_list) / len(pairs) if pairs else 0.0,
        "mean_h_target": sum(h_target_list) / len(pairs) if pairs else 0.0,
        "E": total_e,
        "F": total_f,
        "F_beyond": f_beyond,
        "poisson_upper_tail": p_poisson,
    }

    if noop_pairs is not None:
        noop_res = compute_beyond_chance_forgetting(noop_pairs, k=k, noop_pairs=None)
        res["noop_control"] = {
            "E": noop_res["E"],
            "F": noop_res["F"],
            "F_beyond": noop_res["F_beyond"],
            "poisson_upper_tail": noop_res["poisson_upper_tail"],
        }
    return res


def run_self_tests() -> None:
    assert comb_prob_at_least_one(16, 0, 16) == 0.0
    assert comb_prob_at_least_one(16, 16, 16) == 1.0
    assert comb_prob_at_least_one(16, 1, 16) == 1.0
    assert abs(comb_prob_at_least_one(16, 8, 1) - 0.5) < 1e-12
    for n in range(1, 7):
        for c in range(0, n + 1):
            for k in range(0, n + 2):
                p = comb_prob_at_least_one(n, c, k)
                assert 0.0 <= p <= 1.0, f"Out of support: {p}"

    assert poisson_upper_tail(2.5, 0) == 1.0
    assert poisson_upper_tail(0.0, 1) == 0.0
    assert 0.0 <= poisson_upper_tail(3.0, 5) <= 1.0

    sym_pairs = [
        QuestionPair("q1", 16, 12, 16, 12),
        QuestionPair("q2", 16, 4, 16, 4),
    ]
    out_sym = compute_beyond_chance_forgetting(sym_pairs, k=4, noop_pairs=sym_pairs)
    assert out_sym["F"] == 0.0
    assert out_sym["F_beyond"] <= 0.0
    assert out_sym["noop_control"]["F"] == 0.0

    fg_pairs = [QuestionPair(f"q{i}", 16, 16, 16, 0) for i in range(10)]
    out_fg = compute_beyond_chance_forgetting(fg_pairs, k=8)
    assert abs(out_fg["F"] - 10.0) < 1e-9
    assert out_fg["F_beyond"] > 5.0
    assert out_fg["poisson_upper_tail"] < 1e-3

    print("ALL_SELF_TESTS_PASSED")


if __name__ == "__main__":
    run_self_tests()