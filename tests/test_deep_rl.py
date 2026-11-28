"""Reproduce every number printed in the chapter "Deep Reinforcement Learning" (numpy and torch, one CPU thread, in
code/.venv). Exact answers come from value iteration, linear solves and closed forms; learning runs use fixed seeds."""
import math
import unittest
from aiguide.refplatform import reference_numbers

try:
    import numpy as np
    import torch  # noqa: F401
    from aiguide import deep_rl as D_raw
    from aiguide.memo import memo_module
    D = memo_module(D_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HALF = 0.00051


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestDQN(unittest.TestCase):
    @reference_numbers
    def test_ablation(self):
        r = D.dqn_summary()
        self.assertEqual(r["dqn"]["optimal_seeds"], 4)
        self.assertEqual(r["no_target"]["optimal_seeds"], 4)
        self.assertEqual(r["no_replay"]["optimal_seeds"], 0)
        self.assertEqual(r["dqn"]["per_seed"], [2.442, 2.548, 2.548, 2.548, 2.548])
        self.assertEqual(r["no_target"]["per_seed"], [2.548, 2.548, 2.041, 2.548, 2.548])
        self.assertEqual(r["no_replay"]["per_seed"], [1.035, 1.821, -0.079, 1.821, 1.821])
        for k, (err, g) in {"dqn": (0.442, 2.527), "no_target": (0.413, 2.447), "no_replay": (0.432, 1.284)}.items():
            self.assertAlmostEqual(r[k]["mean_err"], err, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["greedy"], g, delta=HALF, msg=k)

    def test_optimal_value(self):
        P, R, terminal = D_raw.grid()
        from aiguide import mdp
        V, _, _ = mdp.value_iteration(P, R, 0.9)
        live = [s for s in range(25) if s not in terminal]
        self.assertEqual(len(live), 21)
        self.assertAlmostEqual(float(V[live].mean()), 2.548, delta=HALF)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestPolicyGradient(unittest.TestCase):
    def test_reinforce(self):
        r = D.reinforce_experiment()
        self.assertAlmostEqual(r["J"], -9.556, delta=HALF)
        self.assertAlmostEqual(r["grad_norm"], 0.933, delta=HALF)
        self.assertAlmostEqual(r["plain"]["variance"], 309.2, delta=0.051)
        self.assertAlmostEqual(r["baseline"]["variance"], 28.94, delta=0.0051)
        self.assertAlmostEqual(r["variance_ratio"], 10.7, delta=0.051)
        self.assertAlmostEqual(r["plain"]["rel_err_mean"], 0.322, delta=HALF)
        self.assertAlmostEqual(r["plain"]["rel_err_predicted"], 0.298, delta=HALF)
        self.assertAlmostEqual(r["baseline"]["rel_err_mean"], 0.082, delta=HALF)
        self.assertAlmostEqual(r["baseline"]["rel_err_predicted"], 0.091, delta=HALF)
        self.assertLess(abs(r["fd_check"]), 1e-6)
        self.assertAlmostEqual(math.sqrt(309.2 / 4000) / 0.933, 0.298, delta=HALF)

    def test_log_softmax_gradient_by_hand(self):
        theta = np.zeros((9, 4))
        g = D_raw.reinforce_gradient(theta, [(0, 2, 5.0)], 0.9)
        np.testing.assert_allclose(g[0], [-1.25, -1.25, 3.75, -1.25])
        g = D_raw.reinforce_gradient(theta, [(0, 2, 5.0)], 0.9, baseline=np.full(9, 3.0))
        np.testing.assert_allclose(g[0], [-0.5, -0.5, 1.5, -0.5])


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestPPO(unittest.TestCase):
    def test_clip_worked_example(self):
        r = D_raw.ppo_clip_objective(np.array([1.5, 0.5, 1.5, 0.5]), np.array([2.0, 2.0, -2.0, -2.0]))
        np.testing.assert_allclose(r, [2.4, 1.0, -3.0, -1.6])

    def test_bandit(self):
        t = D.bandit_table()
        want = {1.0: {"pg1": (0.528, 3.0, 0.0097), "pg_epochs": (0.544, 5.7, 2.195), "ppo": (0.545, 2.7, 0.0538)},
                2.0: {"pg1": (0.539, 2.3, 0.0436), "pg_epochs": (0.540, 17.0, 4.871), "ppo": (0.544, 6.3, 0.0898)},
                4.0: {"pg1": (0.544, 4.0, 0.1808), "pg_epochs": (0.523, 32.7, 96.76), "ppo": (0.544, 6.7, 0.1690)}}
        for lr, d in want.items():
            for m, (final, wrong, klmax) in d.items():
                r = t[lr][m]
                self.assertAlmostEqual(r["final"], final, delta=HALF, msg=(lr, m))
                self.assertAlmostEqual(100 * r["wrong"], wrong, delta=0.051, msg=(lr, m))
                self.assertAlmostEqual(r["kl_max"] / klmax, 1, delta=0.006, msg=(lr, m))
        for lr in want:                                                      # "PPO keeps KL below 0.17 and errors below 7%"
            self.assertLess(t[lr]["ppo"]["kl_max"], 0.17)
            self.assertLess(t[lr]["ppo"]["wrong"], 0.07)


@unittest.skipUnless(HAVE, "needs numpy and torch")
class TestOfflineLLMAndShaping(unittest.TestCase):
    def test_offline(self):
        r = D.offline_experiment()
        self.assertAlmostEqual(r["optimal"], 4.967, delta=HALF)
        self.assertAlmostEqual(r["behaviour"], -2.641, delta=HALF)
        self.assertAlmostEqual(r["naive"], -2.541, delta=HALF)
        self.assertAlmostEqual(r["pessimistic"], 3.174, delta=HALF)
        self.assertAlmostEqual(r["naive_overestimate"], 9.05, delta=0.0051)
        self.assertAlmostEqual(r["naive_min"], -10.0, places=6)

    def test_kl_optimum(self):
        r = D_raw.kl_example()
        np.testing.assert_allclose(r[1.0]["pi"], [0.3600, 0.5871, 0.0530], atol=5e-5)
        self.assertAlmostEqual(r[1.0]["reward"], 1.534, delta=HALF)
        self.assertAlmostEqual(r[1.0]["kl"], 0.2055, delta=0.00005)
        self.assertAlmostEqual(r[0.1]["reward"], 2.000, delta=HALF)
        self.assertAlmostEqual(r[0.1]["kl"], 1.203, delta=HALF)
        self.assertAlmostEqual(r[10.0]["reward"], 1.149, delta=HALF)
        self.assertAlmostEqual(r[10.0]["kl"], 0.0024, delta=0.00005)
        self.assertAlmostEqual(r["ref_reward"], 1.1, places=12)
        # by hand: weights 0.5 e, 0.3 e^2, 0.2 and their sum
        self.assertAlmostEqual(0.5 * math.e, 1.35914, delta=5e-6)
        self.assertAlmostEqual(0.3 * math.e ** 2, 2.21672, delta=5e-6)
        self.assertAlmostEqual(1.35914 + 2.21672 + 0.2, 3.77586, places=9)
        for w, p in ((1.35914, 0.3600), (2.21672, 0.5871), (0.2, 0.0530)):
            self.assertAlmostEqual(w / 3.77586, p, delta=5e-5)

    def test_shaping(self):
        r = D_raw.shaping_experiment()
        self.assertAlmostEqual(r["true"], 2.5483, delta=0.00005)
        self.assertAlmostEqual(r["proxy"], -10.0, places=6)
        self.assertTrue(r["potential_same"])
        self.assertEqual(r["proxy_policy"][1], "N")                      # stays next to the goal, bumping the wall
        self.assertAlmostEqual(-1 / (1 - 0.9), -10.0, places=9)
        self.assertAlmostEqual((-1 + 2) / (1 - 0.9), 10.0, places=9)    # proxy value of looping next to the goal


if __name__ == "__main__":
    unittest.main()
