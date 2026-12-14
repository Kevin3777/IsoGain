"""
Task 27 Iso-Gain RLVR 小型合成 CPU 单元测试.
"""

import unittest

from task27_isogain_interface import (
    SampleRecord,
    aggregate_anchor_gradients,
    compute_optimizer_aware_adjoint,
    solve_isogain_perturbation,
    validate_anchor_eval_isolation,
)


class TestTask27IsoGainInterface(unittest.TestCase):
    def test_1a_unweighted_mean_anchor_aggregation(self):
        """测试 Primary candidate: Unweighted Mean Anchor-aware M2 (优先实现 A)."""
        anchor_grads = {
            "anchor_1": [1.0, 2.0, -1.0],
            "anchor_2": [3.0, 0.0, 1.0],
        }
        agg = aggregate_anchor_gradients(anchor_grads, eval_ids=["eval_1"])
        self.assertEqual(len(agg), 3)
        self.assertAlmostEqual(agg[0], 2.0, places=12)
        self.assertAlmostEqual(agg[1], 1.0, places=12)
        self.assertAlmostEqual(agg[2], 0.0, places=12)

    def test_1b_active_set_anchor_aggregation(self):
        """测试 Active-Set Anchor-aware M2 单个聚合保持梯度."""
        anchor_grads = {
            "anchor_1": [1.0, 2.0, -1.0],
            "anchor_2": [3.0, 0.0, 1.0],
        }
        weights = {"anchor_1": 0.25, "anchor_2": 0.75}
        agg = aggregate_anchor_gradients(anchor_grads, weights, eval_ids=["eval_1"])
        self.assertEqual(len(agg), 3)
        self.assertAlmostEqual(agg[0], 2.5, places=12)
        self.assertAlmostEqual(agg[1], 0.5, places=12)
        self.assertAlmostEqual(agg[2], 0.5, places=12)

    def test_2_optimizer_aware_adjoint(self):
        """测试 Optimizer-aware 伴随向量计算."""
        agg_ret = [2.0, -4.0, 1.5]
        inv_precond = [0.5, 0.25, 2.0]
        adjoint = compute_optimizer_aware_adjoint(agg_ret, inv_precond)
        self.assertAlmostEqual(adjoint[0], 1.0, places=12)
        self.assertAlmostEqual(adjoint[1], -1.0, places=12)
        self.assertAlmostEqual(adjoint[2], 3.0, places=12)

    def test_3_4_5_group_conservation_isogain_nonzero_finite(self):
        """
        测试:
        - 同题同奖励组内权重守恒
        - Batch/Focal 一阶等优化收益约束
        - 非零扰动及有限更新验证
        """
        adjoint = [1.0, 0.0, 0.0]
        gain_dir = [0.0, 1.0, 0.0]
        samples = [
            # 同题 q1, 同奖励 1.0 组 (3 个样本，确保组内投影后仍有自由度)
            SampleRecord("s1", "q1", 1.0, 1.0, [2.0, 1.0, 0.0]),
            SampleRecord("s2", "q1", 1.0, 1.0, [0.0, 2.0, 0.0]),
            SampleRecord("s3", "q1", 1.0, 1.0, [1.0, 0.0, 1.0]),
            # 同题 q1, 不同奖励 0.0 组 (2 个样本)
            SampleRecord("s4", "q1", 0.0, 1.0, [1.5, 0.5, 0.0]),
            SampleRecord("s5", "q1", 0.0, 1.0, [0.5, 1.5, 0.0]),
        ]
        res = solve_isogain_perturbation(
            samples=samples,
            adjoint_vec=adjoint,
            gain_direction=gain_dir,
            step_size=0.1,
            anchor_ids=["anchor_1", "anchor_2"],
            eval_ids=["eval_1", "eval_2"],
        )

        # 5. 非零扰动及有限更新
        self.assertTrue(res.is_nonzero)
        self.assertTrue(res.is_finite)

        # 3. 同题同奖励组内权重守恒
        for key, delta_sum in res.group_delta_sums.items():
            self.assertAlmostEqual(delta_sum, 0.0, places=12, msg="Group {} violated conservation".format(key))

        # 4. Batch/Focal 一阶等优化收益约束
        self.assertAlmostEqual(res.gain_inner_product_change, 0.0, places=12)

        # 保持方向内积应严格下降 (<= 0)
        self.assertLess(res.retention_inner_product_change, 0.0)

    def test_6_anchor_eval_isolation(self):
        """测试独立 Anchor 与 Evaluation 隔离."""
        # 无交集应通过
        validate_anchor_eval_isolation(["a1", "a2"], ["e1", "e2"])
        # 有交集应报错
        with self.assertRaises(ValueError):
            validate_anchor_eval_isolation(["a1", "e1"], ["e1", "e2"])
        with self.assertRaises(ValueError):
            aggregate_anchor_gradients(
                {"a1": [1.0, 2.0], "eval_leak": [0.5, 0.5]},
                eval_ids=["eval_leak"],
            )


if __name__ == "__main__":
    unittest.main()