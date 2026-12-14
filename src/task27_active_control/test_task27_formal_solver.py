import inspect
import unittest

import numpy as np

from task27_formal_solver import (
    Pair, adamw_m0_m2_jacobian, assert_solver_input_is_anchor_only,
    build_arm_directions, freeze_common_weights, make_branch_plan,
    norm_matched_euclidean_scale, svd_nullspace, validate_pairs, weighted_gradient_from_pairs,
)


class TestTask27FormalSolver(unittest.TestCase):
    def setUp(self):
        self.pairs = [
            Pair("p0", "r0", "r1", "q0", 1, 0.5),
            Pair("p1", "r2", "r3", "q1", 0, -0.5),
            Pair("p2", "r4", "r5", "q2", 1, 0.5),
            Pair("p3", "r6", "r7", "q3", 0, -0.5),
        ]
        self.rollouts = {}
        for p in self.pairs:
            for rid in (p.request_a, p.request_b):
                self.rollouts[rid] = {"question_id": p.question_id, "train_reward": p.reward,
                                      "original_group_advantage": p.advantage}

    def test_pair_identity_reward_advantage_and_nonoverlap(self):
        got = validate_pairs(self.pairs, self.rollouts, ["q0", "q1", "q2", "q3"])
        self.assertEqual(got, {"pair_count": 4, "positive_pairs": 2,
                               "negative_pairs": 2, "unique_rollouts": 8})
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_pairs(self.pairs + [Pair("bad", "r0", "r8", "q0", 1, 0.5)],
                           {**self.rollouts, "r8": dict(self.rollouts["r0"])},
                           ["q0", "q1", "q2", "q3"])

    def test_rank_deficient_constraint_svd(self):
        a = np.array([[1., 2., 3., 4.], [2., 4., 6., 8.]])
        basis, report = svd_nullspace(a)
        self.assertEqual(report["rank"], 1)
        self.assertEqual(report["nullspace_dimension"], 3)
        self.assertLess(np.linalg.norm(a @ basis), 1e-12)

    def test_all_directions_and_fixed_seed(self):
        c_batch = np.array([1., 2., 0., -1.])
        c_focal = np.array([0., 1., 2., 1.])
        coeff = [np.array([2., 0., 1., -1.]), np.array([1., -1., 0., 2.]),
                 np.array([0., 2., -1., 1.]), np.array([1., 1., -2., 0.])]
        d1, r1 = build_arm_directions(c_batch, c_focal, *coeff, batch_index=1)
        d2, _ = build_arm_directions(c_batch, c_focal, *coeff, batch_index=1)
        self.assertEqual(set(d1), {"A1", "A2", "A3", "A4", "A5"})
        for arm in d1:
            np.testing.assert_array_equal(d1[arm], d2[arm])
            self.assertAlmostEqual(np.linalg.norm(d1[arm]), 1.0, places=12)
            self.assertLess(np.linalg.norm(np.vstack((c_batch, c_focal)) @ d1[arm]), 1e-10)
            if arm != "A1":
                self.assertLess(float(np.dot(coeff[{"A2": 0, "A3": 1, "A4": 2, "A5": 3}[arm]], d1[arm])), 0.0)
        self.assertEqual(r1["seed"], 2027001)
        self.assertNotIn("target_gradients", inspect.signature(build_arm_directions).parameters)
        with self.assertRaises(TypeError):
            build_arm_directions(c_batch, c_focal, *coeff, target_gradients=[1.0])

    def test_solver_rejects_target_derived_fields(self):
        self.assertTrue(assert_solver_input_is_anchor_only({"pairs": [], "anchor_coefficients": [1.0],
                                                              "target_question_ids": ["id-only-allowed"]}))
        with self.assertRaisesRegex(ValueError, "forbidden target field"):
            assert_solver_input_is_anchor_only({"anchor": {"coefficients": [1.0]},
                                                "target": {"target_gradients": [0.1]}})

    def test_common_rollout_weight_l2_and_box(self):
        c_batch = np.array([1., 2., 0., -1.])
        c_focal = np.array([0., 1., 2., 1.])
        coeff = [np.array([2., 0., 1., -1.]), np.array([1., -1., 0., 2.]),
                 np.array([0., 2., -1., 1.]), np.array([1., 1., -2., 0.])]
        directions, _ = build_arm_directions(c_batch, c_focal, *coeff)
        ids = sorted(self.rollouts)
        weights, deltas, report = freeze_common_weights(self.pairs, ids, directions, 0.70)
        self.assertEqual(report["common_radius"], 0.70)
        for arm in ("A1", "A2", "A3", "A4", "A5"):
            self.assertAlmostEqual(np.linalg.norm(list(deltas[arm].values())), 0.70, places=12)
            self.assertLessEqual(max(abs(x) for x in deltas[arm].values()), 0.5 + 1e-12)
            self.assertGreaterEqual(min(weights[arm].values()), 0.5 - 1e-12)
            self.assertLessEqual(max(weights[arm].values()), 1.5 + 1e-12)
            for pair in self.pairs:
                self.assertAlmostEqual(deltas[arm][pair.request_a] + deltas[arm][pair.request_b], 0.0, places=12)

        plan = make_branch_plan("P1", ids, self.pairs, weights)
        self.assertEqual({x["arm"] for x in plan}, {"A0", "A1", "A2", "A3", "A4", "A5"})
        self.assertTrue(all(sum(x["weight_map"].values()) == len(ids) for x in plan))

    def test_linear_weighted_gradient_identity(self):
        # Two-rollout pair gradients are columns of D; pairwise +/- weights
        # conserve each same-question/same-reward group.
        ga = np.array([[1., 3., -2., 4.], [0.5, -1., 5., 2.]])
        gb = np.array([[0., 2., 1., 1.], [-1., 2., 1., 0.]])
        d = ga - gb
        x = np.array([0.1, -0.2])
        g0 = ga.sum(axis=0) + gb.sum(axis=0)
        actual_pairwise = ((1.0 + x[:, None]) * ga + (1.0 - x[:, None]) * gb).sum(axis=0)
        base = (ga + gb).sum(axis=0)
        linear = weighted_gradient_from_pairs(base, d.T, x)
        np.testing.assert_allclose(actual_pairwise, linear, rtol=0, atol=1e-14)

    def test_m0_m2_full_jacobian_are_distinct(self):
        g = np.array([0.2, -0.5, 1.0], dtype=np.float64)
        m = np.array([0.1, 0.2, -0.1], dtype=np.float64)
        v = np.array([0.03, 0.04, 0.02], dtype=np.float64)
        eta = norm_matched_euclidean_scale(np.array([-2e-6, 4e-6, 1e-6]), g)
        m0, m2, ju = adamw_m0_m2_jacobian(g, m, v, 1e-6, 0.9, 0.999, 1e-8, 21, eta)
        np.testing.assert_array_equal(m0, np.full_like(g, -eta))
        self.assertFalse(np.allclose(m0, -1e-6))
        self.assertFalse(np.allclose(m2, m0))
        self.assertFalse(np.allclose(ju, m2, rtol=0, atol=1e-12))
        self.assertTrue(np.isfinite(ju).all())
        self.assertAlmostEqual(eta, np.linalg.norm([-2e-6, 4e-6, 1e-6]) / np.linalg.norm(g), places=20)

    def test_jacobian_matches_fp64_adamw_finite_difference(self):
        g = np.array([0.2, -0.5, 1.0], dtype=np.float64)
        m = np.array([0.1, 0.2, -0.1], dtype=np.float64)
        v = np.array([0.03, 0.04, 0.02], dtype=np.float64)
        eps = 1e-8
        _, _, ju = adamw_m0_m2_jacobian(g, m, v, 1e-6, 0.9, 0.999, eps, 21, 1e-6)
        # Compare directional derivative against torch.optim.AdamW from the
        # same FP64 moments. This includes PyTorch's bias correction/epsilon.
        import torch
        p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
        opt = torch.optim.AdamW([p], lr=1e-6, betas=(0.9, 0.999), eps=eps,
                                weight_decay=0.0, foreach=False, fused=False)
        opt.state[p] = {"step": torch.tensor(20.0),
                        "exp_avg": torch.from_numpy(m.copy()),
                        "exp_avg_sq": torch.from_numpy(v.copy())}
        direction = np.array([0.3, -0.2, 0.5], dtype=np.float64)
        h = 1e-5
        outs = []
        for sign in (-1.0, 1.0):
            q = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
            o = torch.optim.AdamW([q], lr=1e-6, betas=(0.9, 0.999), eps=eps,
                                  weight_decay=0.0, foreach=False, fused=False)
            o.state[q] = {"step": torch.tensor(20.0),
                          "exp_avg": torch.from_numpy(m.copy()),
                          "exp_avg_sq": torch.from_numpy(v.copy())}
            q.grad = torch.from_numpy((g + sign * h * direction).copy())
            o.step()
            outs.append(q.detach().numpy().copy())
        fd = (outs[1] - outs[0]) / (2 * h)
        analytic = ju * direction
        np.testing.assert_allclose(fd, analytic, rtol=3e-7, atol=1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
