"""Reproduce every number printed in the chapter "Markov Decision Processes and Dynamic Programming" (numpy in
code/.venv). Rewards, prices and probabilities are illustrative assumptions stated in the chapter; exact values come
from linear solves, and simulations use fixed seeds."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import mdp as M_raw
    from aiguide.memo import memo_module
    M = memo_module(M_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/reinforcement-learning/mdp-dp"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy")
class TestReturnsAndBellman(unittest.TestCase):
    def test_discounted_return(self):
        self.assertAlmostEqual(M_raw.discounted_return([-1, -1, 9], 0.9), -1 - 0.9 + 0.81 * 9, places=12)
        self.assertAlmostEqual(-1 - 0.9 + 7.29, 5.39, places=12)
        self.assertAlmostEqual(1 / (1 - 0.9), 10, places=12)
        self.assertAlmostEqual(1 / (1 - 0.99), 100, places=9)

    def test_two_state(self):
        r = M.two_state(0.5)
        self.assertAlmostEqual(r["quick"][0], 2.0, places=12)
        self.assertAlmostEqual(r["slow"][0], 8 / 3, places=12)
        self.assertAlmostEqual(r["slow"][1], 16 / 3, places=12)
        self.assertEqual(r["policy"], 1)
        self.assertAlmostEqual(8 / 3, 2.6667, delta=0.00005)
        self.assertAlmostEqual(16 / 3, 5.3333, delta=0.00005)
        lo, at, hi = M.two_state(0.2), M.two_state(1 / 3), M.two_state(0.9)
        self.assertEqual(lo["policy"], 0)
        self.assertAlmostEqual(at["quick"][0], at["slow"][0], places=12)      # the threshold gamma = 1/3
        self.assertAlmostEqual(lo["quick"][0], 1.25, places=12)
        self.assertAlmostEqual(lo["slow"][0], 0.8333, delta=0.00005)
        self.assertAlmostEqual(hi["quick"][0], 10.0, places=9)
        self.assertAlmostEqual(hi["slow"][0], 18.9474, delta=0.00005)

    def test_gridworld(self):
        r = M.gridworld_solution()
        V = r["V"]
        want = [6.2760, 8.5366, 0.0, 4.2911, 6.2760, 0.0, 2.5483, 4.2911, 2.5483]
        for got, w in zip(V, want):
            self.assertAlmostEqual(got, w, delta=0.00005)
        self.assertEqual(r["policy"][:2], ["E", "E"])
        self.assertEqual(r["policy"][4], "N")
        self.assertEqual(r["policy"][7], "N")
        self.assertEqual(r["policy"][8], "W")
        self.assertEqual(r["ties"], [3, 6])
        self.assertLess(r["max_gap"], 1e-9)
        self.assertEqual(r["vi_sweeps"], 22)
        self.assertEqual(r["pi_iterations"], 3)
        self.assertAlmostEqual(r["risky"][8], -10.9756, delta=0.00005)
        # by hand: (0, 1) going east, then (0, 0) going east
        self.assertAlmostEqual(0.8 * (-1 + 10) + 0.2 * (-1), 7.0, places=12)
        self.assertAlmostEqual(7.0 / (1 - 0.2 * 0.9), 8.5366, delta=0.00005)
        self.assertAlmostEqual(0.8 * (-1 + 0.9 * 8.5366) + 0.2 * (-1), 5.1464, delta=0.00005)
        self.assertAlmostEqual(5.1464 / 0.82, 6.2761, delta=0.00005)
        self.assertAlmostEqual(-1 / (1 - 0.18) - 0.8 * 10 / 0.82, -10.9756, delta=0.00005)


@unittest.skipUnless(HAVE, "needs numpy")
class TestDynamicProgramming(unittest.TestCase):
    def test_inventory(self):
        r = M.inventory_experiment()
        a, b = r[0.9], r[0.99]
        self.assertEqual((a["vi_sweeps"], a["pi_iterations"]), (230, 5))
        self.assertEqual((b["vi_sweeps"], b["pi_iterations"]), (2646, 6))
        for x in (a, b):
            self.assertTrue(x["agree"])
            self.assertTrue(x["is_sS"])
            self.assertLess(x["max_gap"], 1e-7)
        self.assertEqual((a["s"], a["S"]), (2, 12))
        self.assertEqual((b["s"], b["S"]), (3, 14))
        self.assertAlmostEqual(a["V0"], 152.00, delta=0.0051)
        self.assertAlmostEqual(b["V0"], 1739.24, delta=0.0051)
        self.assertAlmostEqual(b["mean_up"], 892.36, delta=0.0051)
        self.assertAlmostEqual(b["every"], 573.78, delta=0.0051)
        self.assertAlmostEqual((1 - 0.99) * 1739.24, 17.39, delta=0.0051)
        self.assertAlmostEqual(1739.24 / 892.36, 1.95, delta=0.0051)          # "almost twice"
        self.assertAlmostEqual(2646 / 230, 11.5, delta=0.051)                  # "about 1 / (1 - gamma) times"

    def test_convergence(self):
        r = M.policy_convergence()
        self.assertEqual(r["first_optimal_policy"], 6)
        self.assertEqual(r["sweeps"], 2646)
        self.assertEqual(r["bound"], 2741)
        self.assertAlmostEqual(r["delta1"], 45.66, delta=0.0051)
        target = 1e-8 * 0.01 / 1.98
        self.assertAlmostEqual(math.log(target / 45.66) / math.log(0.99), 2740, delta=1)

    def test_simulation(self):
        P, R = M_raw.inventory()
        V, pol, _ = M_raw.policy_iteration(P, R, 0.99)
        self.assertAlmostEqual(M.simulate_inventory(pol), 1739.15, delta=0.0051)
        self.assertLess(0.99 ** 1500, 3e-7)


@unittest.skipUnless(HAVE, "needs numpy")
class TestBandits(unittest.TestCase):
    def test_worked_example(self):
        counts, sums = np.array([20.0, 5.0]), np.array([4.0, 2.0])
        self.assertEqual(M_raw.ucb1(counts, sums, 25), 1)
        self.assertAlmostEqual(math.log(25), 3.2189, delta=0.00005)
        self.assertAlmostEqual(math.sqrt(2 * 3.2189 / 20), 0.5674, delta=0.00005)
        self.assertAlmostEqual(math.sqrt(2 * 3.2189 / 5), 1.1347, delta=0.00005)
        self.assertAlmostEqual(0.2 + 0.5674, 0.7674, places=12)
        self.assertAlmostEqual(0.4 + 1.1347, 1.5347, places=12)
        self.assertAlmostEqual(5 / 22, 0.2273, delta=0.00005)
        self.assertAlmostEqual(3 / 7, 0.4286, delta=0.00005)
        # P(theta_B > theta_A) for Beta(3, 4) and Beta(5, 17), by Monte Carlo with a fixed seed
        rng = np.random.default_rng(0)
        pb = float((rng.beta(3, 4, 2_000_000) > rng.beta(5, 17, 2_000_000)).mean())
        self.assertAlmostEqual(pb, 0.841, delta=0.001)

    def test_regret(self):
        r = M.run_bandits()
        want = {"uniform": (2800.0, 280.0), "eps_greedy": (353.5, 78.4), "ucb1": (698.5, 182.0), "thompson": (91.2, 57.3)}
        for k, (end, tenth) in want.items():
            self.assertAlmostEqual(r[k]["regret"], end, delta=0.051, msg=k)
            self.assertAlmostEqual(r[k]["tenth"], tenth, delta=0.051, msg=k)
        self.assertAlmostEqual(r["lower_bound"], 202.7, delta=0.051)
        self.assertAlmostEqual(r["lower_bound_tenth"], 159.6, delta=0.051)
        self.assertAlmostEqual(r["lower_bound"] - r["lower_bound_tenth"], 43.1, delta=0.051)
        self.assertAlmostEqual(r["uniform_formula"], 2800, places=6)
        self.assertAlmostEqual(r["eps_formula"], 280, places=6)
        self.assertAlmostEqual(353.5 / 78.4, 4.5, delta=0.051)
        self.assertAlmostEqual(698.5 / 182.0, 3.84, delta=0.0051)
        self.assertAlmostEqual(91.2 / 57.3, 1.59, delta=0.0051)
        self.assertAlmostEqual(r["thompson"]["regret"] - r["thompson"]["tenth"], 33.9, delta=0.051)
        self.assertAlmostEqual(r["thompson"]["pulls_second"], 865.2, delta=0.051)
        self.assertAlmostEqual(r["eps_greedy"]["regret_sd"], 162.9, delta=0.051)
        self.assertAlmostEqual(r["thompson"]["regret_sd"], 31.9, delta=0.051)
        self.assertAlmostEqual(M_raw.bernoulli_kl(0.16, 0.2), 0.00528, delta=0.000005)
        self.assertAlmostEqual(0.04 / 0.00528, 7.58, delta=0.0051)
        self.assertAlmostEqual(r["lower_bound"] / math.log(50_000), 18.74, delta=0.0051)    # the constant C
        self.assertAlmostEqual(18.74 * math.log(10), 43.1, delta=0.051)
        self.assertAlmostEqual(np.mean(M_raw.ARMS.max() - M_raw.ARMS), 0.056, places=12)
        self.assertAlmostEqual(r["lower_bound"] / r["lower_bound_tenth"], 1.27, delta=0.0051)

    def test_precision(self):
        r = M.ab_precision()
        self.assertAlmostEqual(r["uniform"], 0.0054, delta=0.00005)
        self.assertAlmostEqual(r["thompson"], 0.0126, delta=0.00005)
        self.assertAlmostEqual(0.0126 / 0.0054, 2.3, delta=0.051)

    def test_regret_figure(self):
        pts = M_raw.regret_points()
        for name in ("uniform", "eps_greedy", "ucb1", "thompson"):
            for got in figure_points(f"regret:{name}").values():
                self.assertEqual(got, pts[name])


if __name__ == "__main__":
    unittest.main()
