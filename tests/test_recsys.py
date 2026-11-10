"""Reproduce every number printed in the chapter "Recommender Systems and Ranking" (numpy, and torch on one CPU thread for
the two-tower model, in code/.venv). The simulated world has known preferences, so the true ranking, the oracle recall,
the true value of a policy and the true utility are exact references."""
import math
import unittest

try:
    import numpy as np
    import torch
    from aiguide import recsys as R_raw
    from aiguide.memo import memo_module
    R = memo_module(R_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

H1, H2, H3, H4 = 0.051, 0.0051, 0.00051, 0.000051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestMissingNotAtRandom(unittest.TestCase):
    def test_worked_example(self):
        pi = [0.01, 0.02, 0.04, 0.08, 0.16]
        num = sum(r * p for r, p in zip(range(1, 6), pi))
        self.assertAlmostEqual(num, 1.29)
        self.assertAlmostEqual(sum(pi), 0.31)
        self.assertAlmostEqual(1.29 / 0.31, 4.161, delta=H3)
        # IPS on an expected sample of 1000 ratings per level: weights 1 / pi recover the uniform mean 3
        counts = [1000 * p for p in pi]
        vals = [r for r, c in zip(range(1, 6), counts) for _ in range(int(round(c)))]
        props = [pi[r - 1] for r in vals]
        self.assertAlmostEqual(R_raw.ips_mean(vals, props), 3.0)

    def test_experiment(self):
        r = R.mnar_experiment()
        self.assertAlmostEqual(100 * r["density"], 5.57, delta=H2)
        self.assertAlmostEqual(r["true_mean"], 3.02, delta=H2)
        self.assertAlmostEqual(r["naive_mean"], 3.90, delta=H2)
        self.assertAlmostEqual(r["closed_naive"], 3.90, delta=H2)
        self.assertAlmostEqual(r["ips_mean"], 3.01, delta=H2)
        for got, want in zip(r["dist_true"], (11.6, 22.5, 30.6, 23.3, 12.0)):
            self.assertAlmostEqual(100 * got, want, delta=H1)
        for got, want in zip(r["dist_obs"], (2.1, 8.2, 21.9, 33.6, 34.2)):
            self.assertAlmostEqual(100 * got, want, delta=H1)
        self.assertAlmostEqual(r["mae_naive"], 0.612, delta=H3)
        self.assertAlmostEqual(r["mae_ips"], 0.083, delta=H3)
        self.assertAlmostEqual(r["spearman_naive"], 0.994, delta=H3)
        self.assertAlmostEqual(r["spearman_ips"], 0.989, delta=H3)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestImplicit(unittest.TestCase):
    def test_recall(self):
        r = R.implicit_experiment()
        self.assertAlmostEqual(100 * r["density"], 1.99, delta=H2)
        for k, v in {"random": 0.019, "popularity": 0.162, "item_knn": 0.231, "implicit_als": 0.249, "oracle": 0.395}.items():
            with self.subTest(k=k):
                self.assertAlmostEqual(r[k], v, delta=H3)
        self.assertAlmostEqual(0.162 / 0.019, 8.5, delta=H1)
        self.assertAlmostEqual(0.395 - 0.249, 0.146, delta=1e-9)

    def test_wals_reduces_to_ridge(self):
        rng = np.random.default_rng(0)
        Q = rng.normal(size=(6, 2))
        p = R_raw.wals_user(Q, [1, 4], [1, 1], 0.0, 0.5)
        y = np.zeros(6)
        y[[1, 4]] = 1
        ridge = np.linalg.solve(Q.T @ Q + 0.5 * np.eye(2), Q.T @ y)
        self.assertTrue(np.allclose(p, ridge))


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestTwoTower(unittest.TestCase):
    def test_experiment(self):
        r = R.two_tower_experiment()
        self.assertEqual(r["cold_items"], 105)
        self.assertAlmostEqual(r["plain"]["recall_warm"], 0.088, delta=H3)
        self.assertAlmostEqual(r["logq"]["recall_warm"], 0.291, delta=H3)
        self.assertAlmostEqual(r["oracle_warm"], 0.510, delta=H3)
        self.assertAlmostEqual(r["plain"]["pop_percentile"], 0.613, delta=H3)
        self.assertAlmostEqual(r["logq"]["pop_percentile"], 0.855, delta=H3)
        self.assertAlmostEqual(r["oracle_pop_percentile"], 0.942, delta=H3)
        self.assertAlmostEqual(r["plain"]["recall_cold"], 0.348, delta=H3)
        self.assertAlmostEqual(r["logq"]["recall_cold"], 0.344, delta=H3)
        self.assertAlmostEqual(r["oracle_cold"], 0.788, delta=H3)
        self.assertAlmostEqual(r["random_cold"], 0.094, delta=H3)
        self.assertAlmostEqual(0.348 / 0.094, 3.7, delta=H1)

    def test_logq_example(self):
        u = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        v = torch.tensor([[2., 0.], [0., 1.], [1., 1.]])
        q = torch.tensor([0.5, 0.1, 0.4])
        p0 = torch.softmax(u @ v.T, 1)
        p1 = torch.softmax(u @ v.T - torch.log(q), 1)
        self.assertAlmostEqual(p0[0, 0].item(), 0.665, delta=H3)
        self.assertAlmostEqual(p1[0, 0].item(), 0.468, delta=H3)
        self.assertAlmostEqual(p0[1, 1].item(), 0.422, delta=H3)
        self.assertAlmostEqual(p1[1, 1].item(), 0.756, delta=H3)
        self.assertAlmostEqual(R_raw.in_batch_loss(u, v, torch.zeros(3)).item(), 0.711, delta=H3)
        self.assertAlmostEqual(R_raw.in_batch_loss(u, v, torch.log(q)).item(), 0.742, delta=H3)
        self.assertAlmostEqual(math.exp(2) / (math.exp(2) + 1 + math.e), 0.665, delta=H3)
        self.assertAlmostEqual(-math.log(0.5), 0.693, delta=H3)
        self.assertAlmostEqual(-math.log(0.1), 2.303, delta=H3)
        self.assertAlmostEqual(-math.log(0.4), 0.916, delta=H3)
        self.assertAlmostEqual(math.exp(2.693) / (math.exp(2.693) + math.exp(2.303) + math.exp(1.916)), 0.468, delta=H3)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestCandidates(unittest.TestCase):
    def test_experiment(self):
        r = R.candidates_experiment()
        for k, v in {10: 0.255, 20: 0.322, 50: 0.363, 100: 0.386, 200: 0.389, "cheap_only": 0.255,
                     "ranker_all": 0.395}.items():
            with self.subTest(k=k):
                self.assertAlmostEqual(r[k], v, delta=H3)

    def test_share_of_full_ranking(self):
        self.assertAlmostEqual(100 * 0.386 / 0.395, 97.7, delta=H1)

    def test_cost_example(self):
        self.assertAlmostEqual(500 * 20e-6, 0.01)
        self.assertAlmostEqual(1e7 * 20e-6, 200.0)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestOffPolicy(unittest.TestCase):
    def test_worked_example(self):
        ips, snips = R_raw.ips_value([0, 1, 1, 2, 1], [1, 0, 1, 1, 0], [0.8, 0.1, 0.1, 0.1, 0.1], [1, 1, 1, 1, 1])
        self.assertAlmostEqual(ips, 2.0)
        self.assertAlmostEqual(snips, 1 / 3)

    def test_experiment(self):
        r = R.ope_experiment()
        self.assertAlmostEqual(r["true_value"], 0.0746, delta=H4)
        self.assertEqual(r["target_matches_logging"], 0)
        expect = {0.05: (0.0739, 0.0268, 0.0735, 0.0259, 0.0533), 0.2: (0.0743, 0.0137, 0.0741, 0.0135, 0.0524),
                  1.0: (0.0745, 0.0058, 0.0745, 0.0056, 0.0471)}
        for eps, (im, isd, sm, ssd, lv) in expect.items():
            e = r[eps]
            with self.subTest(eps=eps):
                self.assertAlmostEqual(e["ips"]["mean"], im, delta=H4)
                self.assertAlmostEqual(e["ips"]["sd"], isd, delta=H4)
                self.assertAlmostEqual(e["snips"]["mean"], sm, delta=H4)
                self.assertAlmostEqual(e["snips"]["sd"], ssd, delta=H4)
                self.assertAlmostEqual(e["logging_value"], lv, delta=H4)
        self.assertAlmostEqual(100 * 0.0268 / 0.0746, 35.9, delta=H1)
        self.assertAlmostEqual(100 * 0.0058 / 0.0746, 7.8, delta=H1)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestFeedbackLoop(unittest.TestCase):
    def test_experiment(self):
        r = R.feedback_loop()
        self.assertAlmostEqual(r["oracle_utility"], 0.173, delta=H3)
        self.assertAlmostEqual(r["mean_quality"], 0.063, delta=H3)
        expect = {0.0: (0.975, 0.0, 0.056), 0.05: (0.911, 1.0, 0.163), 0.2: (0.775, 1.0, 0.148)}
        for eps, (g, disc, util) in expect.items():
            with self.subTest(eps=eps):
                self.assertAlmostEqual(r[eps]["gini"], g, delta=H3)
                self.assertEqual(r[eps]["top10_discovered"], disc)
                self.assertAlmostEqual(r[eps]["utility"], util, delta=H3)

    def test_gini(self):
        self.assertEqual(R_raw.gini([1, 1, 1, 1]), 0.0)
        self.assertAlmostEqual(R_raw.gini([0, 0, 0, 1]), 0.75)


if __name__ == "__main__":
    unittest.main()
