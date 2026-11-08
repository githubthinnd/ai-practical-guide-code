"""Reproduce every number printed in the chapter "Model-Free Reinforcement Learning" (numpy in code/.venv). The
environments are the MDPs of aiguide.mdp; exact values come from linear solves, learning runs use fixed seeds."""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import model_free as F_raw
    from aiguide.memo import memo_module
    F = memo_module(F_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/reinforcement-learning/model-free-rl"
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
class TestPrediction(unittest.TestCase):
    def test_exact_values(self):
        V = F_raw.random_policy_value()
        want = [-6.3001, -2.4549, 0.0, -8.0897, -7.9840, 0.0, -8.9239, -9.1602, -10.1062]
        for got, w in zip(V, want):
            self.assertAlmostEqual(got, w, delta=0.00005)

    def test_worked_examples(self):
        # Monte Carlo return of the episode (2, 0) -> (1, 0) -> (0, 0) -> (0, 1) -> goal
        self.assertAlmostEqual(-1 + 0.9 * (-1) + 0.81 * (-1) + 0.729 * 9, 3.851, places=9)
        # one TD(0) update at (0, 1) with V(0, 1) = 0, alpha = 0.1, moving into the goal
        V = np.zeros(9)
        F_raw.td0_update(V, 1, 9.0, 2, True, 0.1, 0.9)
        self.assertAlmostEqual(V[1], 0.9, places=12)
        # then at (0, 0), moving to (0, 1)
        F_raw.td0_update(V, 0, -1.0, 1, False, 0.1, 0.9)
        self.assertAlmostEqual(V[0], 0.1 * (-1 + 0.9 * 0.9), places=12)
        self.assertAlmostEqual(0.1 * (-1 + 0.81), -0.019, places=12)

    def test_curves(self):
        r = F.prediction_experiment()
        want = {"mc": [2.007, 1.065, 0.587, 0.337, 0.179], "td0.02": [7.351, 6.321, 3.875, 1.005, 0.368],
                "td0.1": [5.576, 2.812, 0.891, 0.810, 0.813], "td1/n": [4.290, 3.478, 2.850, 2.378, 1.958]}
        for k, ws in want.items():
            for got, w in zip(r[k], ws):
                self.assertAlmostEqual(got, w, delta=HALF, msg=k)
        self.assertAlmostEqual(r["mean_length_from_start"], 19.75, delta=0.0051)

    def test_figure(self):
        pts = F_raw.prediction_points()
        for k, marker in (("mc", "pred:mc"), ("td0.02", "pred:td002"), ("td0.1", "pred:td01"), ("td1/n", "pred:tdn")):
            for got in figure_points(marker).values():
                self.assertEqual(got, pts[k])


@unittest.skipUnless(HAVE, "needs numpy")
class TestControl(unittest.TestCase):
    def test_hand_episodes(self):
        self.assertEqual(F_raw.hand_episodes(), [(-0.5, 4.5), (1.275, 6.75)])
        self.assertAlmostEqual(0.5 * (-1 + 0.9 * 0 - 0), -0.5, places=12)
        self.assertAlmostEqual(0.5 * (9 - 0), 4.5, places=12)
        self.assertAlmostEqual(-1 + 0.9 * 4.5, 3.05, places=12)
        self.assertAlmostEqual(-0.5 + 0.5 * (3.05 + 0.5), 1.275, places=12)
        self.assertAlmostEqual(4.5 + 0.5 * (9 - 4.5), 6.75, places=12)

    def test_exact_targets(self):
        qs, qe = F_raw.exact_q(0.0), F_raw.exact_q(0.1)
        np.testing.assert_allclose(qs[3], [4.2911, 1.6072, 4.2911, 2.8620], atol=5e-5)
        np.testing.assert_allclose(qe[3], [3.8503, 1.0940, 3.5433, 2.3629], atol=5e-5)
        np.testing.assert_allclose(qs[6], [2.5483, 1.2935, 2.5483, 1.2935], atol=5e-5)
        np.testing.assert_allclose(qe[6], [2.0456, 0.7767, 1.7242, 0.7767], atol=5e-5)
        self.assertAlmostEqual(qs[4, 2], -7.8703, delta=0.00005)
        self.assertAlmostEqual(qe[4, 2], -8.0323, delta=0.00005)

    def test_learning(self):
        r = F.control_experiment()
        q, s = r["q_learning"], r["sarsa"]
        self.assertAlmostEqual(q["err_star"], 0.033, delta=HALF)
        self.assertAlmostEqual(q["err_eps"], 0.985, delta=HALF)
        self.assertAlmostEqual(s["err_star"], 0.803, delta=HALF)
        self.assertAlmostEqual(s["err_eps"], 0.149, delta=HALF)
        self.assertAlmostEqual(100 * q["trap_share"], 1.44, delta=0.0051)
        self.assertAlmostEqual(100 * s["trap_share"], 0.20, delta=0.0051)
        self.assertAlmostEqual(q["mean_return"], 1.81, delta=0.0051)
        self.assertAlmostEqual(s["mean_return"], 1.98, delta=0.0051)
        self.assertAlmostEqual(1.44 / 0.20, 7.2, places=9)                      # "seven times less often"
        Qq, Qs = np.array(q["Q"]), np.array(s["Q"])
        np.testing.assert_allclose(Qq[3, [0, 2]], [4.255, 4.260], atol=5e-4)
        np.testing.assert_allclose(Qs[3, [0, 2]], [3.843, 3.563], atol=5e-4)


@unittest.skipUnless(HAVE, "needs numpy")
class TestApproximation(unittest.TestCase):
    def test_linear(self):
        r = F.approximation_experiment()
        self.assertAlmostEqual(r["V0"], 152.00, delta=0.0051)
        self.assertAlmostEqual(r["V12"], 215.00, delta=0.0051)
        self.assertAlmostEqual(r["V_scale"], 174.88, delta=0.0051)
        self.assertAlmostEqual(r["err_proj"], 1.389, delta=HALF)
        self.assertAlmostEqual(r["err_td"], 1.397, delta=HALF)
        self.assertAlmostEqual(r["err_sim"], 1.454, delta=HALF)
        self.assertAlmostEqual(r["gap_sim_td"], 0.425, delta=HALF)
        self.assertAlmostEqual(r["factor"], 2.294, delta=HALF)
        self.assertLess(r["err_td"], r["factor"] * r["err_proj"])
        self.assertAlmostEqual(1.389 / 174.88 * 100, 0.79, delta=0.0051)
        self.assertAlmostEqual(1 / math.sqrt(1 - 0.81), 2.294, delta=HALF)

    def test_divergence(self):
        r = F_raw.divergence()
        self.assertAlmostEqual(r["factor"], 1.08, places=12)
        self.assertAlmostEqual(r["w"], r["formula"], places=6)
        self.assertAlmostEqual(r["w"], 2200, delta=0.5)
        self.assertLess(F_raw.divergence(gamma=0.4)["w"], 1)            # contracts when gamma < 1/2


if __name__ == "__main__":
    unittest.main()
