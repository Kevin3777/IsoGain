#!/usr/bin/env python3
"""Minimal mathematical unit tests for Task29-B R1.1 Beyond-Chance Statistics."""

from beyond_chance_stats_r11 import _comb

from beyond_chance_stats_r11 import (
    N_PER_ARM,
    N_TOTAL,
    QuestionPair,
    compute_beyond_chance_forgetting_r11,
    h_hypergeom,
    indicator_forgetting,
)


def test_fixed_examples() -> None:
    assert indicator_forgetting(32, 23) == 1
    assert indicator_forgetting(32, 24) == 0
    assert indicator_forgetting(24, 15) == 1
    assert indicator_forgetting(23, 0) == 0


def test_hypergeom_exhaustive_k() -> None:
    for K in range(0, N_TOTAL + 1):
        denom = _comb(N_TOTAL, K)
        a_min = max(0, K - N_PER_ARM)
        a_max = min(N_PER_ARM, K)

        # Conditional distribution probability mass sums to 1
        pmf_sum = sum(
            _comb(N_PER_ARM, a) * _comb(N_PER_ARM, K - a) / denom
            for a in range(a_min, a_max + 1)
        )
        assert abs(pmf_sum - 1.0) < 1e-12, f"K={K}: pmf_sum={pmf_sum}"

        # h(K) range and support check:
        # a >= 24 and 2*a - K >= 9 => 24 <= a <= 32 and K <= 2*32 - 9 = 55
        hk = h_hypergeom(K)
        assert 0.0 <= hk <= 1.0, f"K={K}: h(K)={hk} out of [0, 1]"
        if K < 24 or K > 55:
            assert hk == 0.0, f"K={K}: expected h(K)==0.0 outside support, got {hk}"
        else:
            assert hk > 0.0, f"K={K}: expected h(K)>0.0 inside support, got {hk}"


def test_unclamped_f_beyond() -> None:
    # F=0, E>0 => F_beyond < 0 (must not be clamped to 0)
    pairs = [QuestionPair("q1", 32, 20, 32, 20)]  # K=40, I_q=0, h(40)>0
    res = compute_beyond_chance_forgetting_r11(pairs)
    assert res["F"] == 0
    assert res["E"] > 0.0
    assert res["F_beyond"] < 0.0
    assert abs(res["F_beyond"] - (res["F"] - res["E"])) < 1e-12


def main() -> None:
    test_fixed_examples()
    test_hypergeom_exhaustive_k()
    test_unclamped_f_beyond()
    print("TEST_BEYOND_CHANCE_R11_PASSED")


if __name__ == "__main__":
    main()