"""Reproduce every number printed in the chapter "From Business Problems to AI Problems" (numpy, scikit-learn 1.7.2
in code/.venv). The business figures (customer value, offer cost, save rate, prices) are illustrative assumptions
stated in the chapter."""
import math
import re
import unittest
from aiguide.refplatform import reference_numbers
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
    from aiguide import framing as F_raw
    from aiguide.memo import memo_module
    F = memo_module(F_raw)                   # experiments cached on disk, see aiguide/memo.py
    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/problem-framing"
HALF = 0.00051


def figure_points(marker):
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"% " + re.escape(marker) + r"\n.*?coordinates \{(.*?)\};", text, re.S)
        assert block is not None, (lang, marker)
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestPolicies(unittest.TestCase):
    def test_break_even_worked_example(self):
        self.assertAlmostEqual(F_raw.break_even(2400, 100, 0.3), 0.1389, places=4)
        self.assertAlmostEqual(F_raw.break_even(2400, 300, 0.3), 0.4167, places=4)
        self.assertAlmostEqual(0.3 * 2400, 720)
        self.assertAlmostEqual(0.3 * 0.5 * 2400 - 100, 260)       # a customer with churn probability 0.5
        self.assertAlmostEqual(0.3 * 0.1 * 2400 - 100, -28)       # and one with 0.1

    def test_policies(self):
        cheap, dear = F.policy_experiment(100.0), F.policy_experiment(300.0)
        self.assertAlmostEqual(cheap["base_rate"], 0.185, delta=HALF)
        want_cheap = {"nothing": (0, 0.0), "everyone": (49842, 100.0), "rule": (20282, 8.3), "model": (74191, 57.9),
                      "oracle": (74694, 59.2)}
        want_dear = {"nothing": (0, 0.0), "everyone": (-250158, 100.0), "rule": (-4718, 8.3), "model": (5179, 4.6),
                     "oracle": (5429, 5.5)}
        for r, want in ((cheap, want_cheap), (dear, want_dear)):
            for k, (profit, share) in want.items():
                self.assertAlmostEqual(r[k]["profit"], profit, delta=0.51, msg=k)
                self.assertAlmostEqual(100 * r[k]["share"], share, delta=0.051, msg=k)
        self.assertAlmostEqual(cheap["rule"]["precision"], 0.364, delta=HALF)
        self.assertAlmostEqual(dear["model"]["precision"], 0.521, delta=HALF)
        self.assertAlmostEqual(100 * cheap["model"]["profit"] / cheap["oracle"]["profit"], 99.3, delta=0.051)
        self.assertAlmostEqual(100 * dear["model"]["profit"] / dear["oracle"]["profit"], 95.4, delta=0.051)
        # section 3: value over the best baseline (contacting everyone) and its scale
        gain = round(cheap["model"]["profit"]) - round(cheap["everyone"]["profit"])
        self.assertEqual(gain, 24349)
        per = gain / 1500
        self.assertAlmostEqual(per, 16.2, delta=0.051)
        self.assertAlmostEqual(per * 500_000 * 4 / 1e6, 32.5, delta=0.051)    # thousand dong -> billion dong a year
        self.assertAlmostEqual(per * 5_000 * 4 / 1e3, 325, delta=0.51)        # -> million dong a year
        self.assertAlmostEqual(cheap["model"]["profit"] / cheap["everyone"]["profit"], 1.5, delta=0.05)  # "about half more"
        self.assertLess(cheap["rule"]["precision"], 0.4167)                   # the rule loses with the dear offer

    @reference_numbers
    def test_metrics(self):
        r = F.metric_experiment()
        self.assertEqual(r["k"], 75)
        want = {"plan": (0.589, 0.230, 4897), "login": (0.562, 0.317, 9621), "calls+plan": (0.666, 0.441, 16323),
                "tenure+calls": (0.650, 0.452, 16882)}
        for k, (auc, prec, profit) in want.items():
            self.assertAlmostEqual(r[k]["auc"], auc, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["precision_top"], prec, delta=HALF, msg=k)
            self.assertAlmostEqual(r[k]["profit_top"], profit, delta=0.51, msg=k)
        self.assertAlmostEqual(r["login"]["profit_top"] / r["plan"]["profit_top"], 2, delta=0.05)   # "almost double"


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestFeasibility(unittest.TestCase):
    def test_learning_curve_and_figure(self):
        r = F.learning_curve()
        self.assertAlmostEqual(r["ceiling"], 0.693, delta=HALF)
        want = [(50, 0.627), (100, 0.647), (200, 0.669), (500, 0.681), (1000, 0.688), (2000, 0.689), (3500, 0.690)]
        for (n, a), (n2, a2) in zip(r["rows"], want):
            self.assertEqual(n, n2)
            self.assertAlmostEqual(a, a2, delta=HALF)
        fit = F_raw.power_law_fit(r["rows"], r["ceiling"])
        self.assertAlmostEqual(fit["b"], 0.78, delta=0.0051)
        self.assertAlmostEqual(fit["n_for_0.01"], 604, delta=0.51)
        self.assertAlmostEqual(r["ceiling"] - r["rows"][-1][1], 0.003, delta=HALF)
        pts = F.curve_points()
        for got in figure_points("lc:auc").values():
            self.assertEqual(got, [(float(n), a) for n, a in pts["auc"]])
        for got in figure_points("lc:ceiling").values():
            self.assertEqual(got, [(40.0, pts["ceiling"]), (4000.0, pts["ceiling"])])


@unittest.skipUnless(HAVE, "needs numpy and scikit-learn")
class TestBuyBuildAndPlanning(unittest.TestCase):
    def test_costs(self):
        r = F_raw.cost_curve()
        self.assertEqual(r["break_even"], 1_875_000)
        self.assertEqual([tuple(map(round, x)) for x in r["rows"]],
                         [(100000, 2000, 30400), (500000, 10000, 32000), (1000000, 20000, 34000),
                          (2000000, 40000, 38000), (5000000, 100000, 50000)])
        self.assertAlmostEqual(30_000 / (0.02 - 0.004), 1_875_000)
        self.assertAlmostEqual(r["break_even"] / 1e6, 1.9, delta=0.051)

    def test_planning(self):
        r = F.planning_experiment()
        self.assertAlmostEqual(r["p_success"], 0.28)
        self.assertAlmostEqual(r["upfront"], -130)
        self.assertAlmostEqual(r["gated"], 125)
        self.assertAlmostEqual(r["gated_sim"], 125.6, delta=0.051)
        self.assertAlmostEqual(r["reverse"], -60)
        # by hand, from the last stage backwards
        self.assertAlmostEqual(-300 + 0.8 * 1500, 900)
        self.assertAlmostEqual(-200 + 0.5 * 900, 250)
        self.assertAlmostEqual(-50 + 0.7 * 250, 125)
        self.assertAlmostEqual(-50 + 0.7 * (-200 + 0.5 * 1500), 335)    # exercise C3 (no adoption risk)


if __name__ == "__main__":
    unittest.main()
