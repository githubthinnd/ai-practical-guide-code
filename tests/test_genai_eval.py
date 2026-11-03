"""Reproduce every number printed in the chapter "Evaluating Generative AI Applications" (NumPy, fixed seeds).

Printed values with three decimals are checked with a half-unit tolerance (0.0005), so ties such as 0.6455 -> 0.646 pass.
"""
import math
import re
import unittest
from pathlib import Path

try:
    import numpy as np
    from aiguide import genai_eval as GE
except ImportError:                                  # pragma: no cover
    GE = None

CHAPTER = Path(__file__).resolve().parents[2] / "book/parts/ai-engineering/genai-evaluation"
HALF = 0.00051


def _needs_libs():
    if GE is None:
        raise unittest.SkipTest("numpy not installed; run `make venv`")


def _figure_points(name: str) -> dict:
    out = {}
    for lang in ("vi", "en"):
        text = (CHAPTER / f"{lang}.tex").read_text(encoding="utf-8")
        block = re.search(r"%% %s\n.*?coordinates \{(.*?)\};" % re.escape(name), text, re.S)
        assert block is not None, f"{lang}: curve {name} not found"
        out[lang] = [tuple(map(float, p.split(","))) for p in re.findall(r"\(([^)]*)\)", block.group(1))]
    return out


class TestVariance(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(0.21 - 0.05, 0.16)
        for (n, r), var, se in (((200, 1), 0.00105, 0.0324), ((200, 5), 0.00041, 0.0202), ((1000, 1), 0.00021, 0.0145)):
            got = GE.accuracy_se(0.05, 0.7, n, r)
            self.assertAlmostEqual(got ** 2, var, places=10)
            self.assertAlmostEqual(got, se, places=4)
        self.assertAlmostEqual(0.05 / 200, 0.00025)
        self.assertAlmostEqual(0.16 / 200, 0.0008)
        self.assertAlmostEqual(0.16 / 1000, 0.00016)
        self.assertAlmostEqual(1.96 * 0.0324, 0.064, places=3)

    def test_simulation(self):
        for (n, r), sd in (((200, 1), 0.0329), ((200, 5), 0.0203), ((1000, 1), 0.0146)):
            self.assertAlmostEqual(float(GE.simulate_accuracy(0.7, 0.05, n, r).std()), sd, places=4)
        d = GE.rerun_difference(0.7, 0.05, 200)
        self.assertAlmostEqual(float(np.mean(np.abs(d) >= 0.05 - 1e-12)), 0.24, delta=0.005)


class TestDataset(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_size(self):
        self.assertEqual(GE.items_for_halfwidth(0.8, 0.03), 683)
        self.assertAlmostEqual(1.96 ** 2, 3.8416)
        self.assertAlmostEqual(3.8416 * 0.8 * 0.2, 0.614656)
        self.assertAlmostEqual(0.614656 / 0.0009, 682.95, places=2)

    def test_clustered(self):
        r = GE.clustered_experiment()
        self.assertAlmostEqual(r["rho"], 0.190, places=3)
        self.assertAlmostEqual(r["design_effect"], 2.33, places=2)
        self.assertEqual(int(400 / r["design_effect"]), 171)
        self.assertAlmostEqual(100 * r["naive"], 81.4, delta=0.051)
        self.assertAlmostEqual(100 * r["clustered"], 94.2, delta=0.051)
        self.assertAlmostEqual(r["se_ratio"], 1.51, places=2)
        self.assertAlmostEqual(math.sqrt(2.33), 1.53, places=2)
        self.assertAlmostEqual(8 / r["design_effect"], 3.43, places=2)

    def test_clustered_se_matches_independent_case(self):
        # one question per cluster: the clustered SE is the plain SE with divisor n instead of n - 1
        s = np.array([1, 0, 1, 1, 0, 1, 1, 1], float)
        plain = s.std(ddof=0) / math.sqrt(len(s))
        self.assertAlmostEqual(GE.clustered_se(s, np.arange(len(s))), plain, places=12)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        ref = ["gói", "A", "có", "giá", "120"]
        self.assertAlmostEqual(GE.token_f1(["giá", "của", "gói", "A", "là", "120"], ref), 8 / 11)
        self.assertAlmostEqual(8 / 11, 0.7273, places=4)
        self.assertAlmostEqual(GE.token_f1(["gói", "A", "có", "giá", "210"], ref), 0.8)

    def test_table(self):
        r = GE.metric_experiment()
        want = {"A": (0.000, 0.691, 0.803), "B": (0.692, 0.938, 0.692)}
        for name, (em, f1, ok) in want.items():
            self.assertAlmostEqual(r[name]["exact_match"], em, delta=HALF)
            self.assertAlmostEqual(r[name]["token_f1"], f1, delta=HALF)
            self.assertAlmostEqual(r[name]["value_check"], ok, delta=HALF)
        self.assertGreater(r["B"]["token_f1"], r["A"]["token_f1"])
        self.assertGreater(r["A"]["value_check"], r["B"]["value_check"])


class TestJudge(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(GE.corrected_rate(0.75, 0.9, 0.8), 0.55 / 0.7)
        self.assertAlmostEqual(0.55 / 0.7, 0.7857, places=4)
        self.assertAlmostEqual(0.9 * 0.7857, 0.7071, places=4)
        self.assertAlmostEqual(0.2 * 0.2143, 0.0429, places=4)
        self.assertAlmostEqual(0.7071 + 0.0429, 0.75)
        self.assertAlmostEqual(0.95 * 0.735 + 0.4 * 0.265, 0.80425)
        self.assertEqual(GE.corrected_rate(0.99, 0.9, 0.8), 1.0)

    def test_table(self):
        r = GE.judge_experiment()
        self.assertAlmostEqual(r["naive_mean"], 0.8041, places=4)
        self.assertAlmostEqual(r["corrected_mean"], 0.7327, places=4)
        self.assertAlmostEqual(r["observed_expected"], 0.80425)
        self.assertEqual(r["coverage"]["naive"], 0.0)
        self.assertAlmostEqual(100 * r["coverage"]["eval_only"], 67.4, places=6)
        self.assertAlmostEqual(100 * r["coverage"]["bootstrap"], 94.6, places=6)

    def test_position_bias(self):
        want = {0.5: (0.646, 0.360, 0.503, 0.286, 0.504), 0.6: (0.721, 0.432, 0.576, 0.290, 0.607)}
        for t, vals in want.items():
            r = GE.position_bias(t, 0.3)
            for key, w in zip(("a_first", "a_second", "swapped", "disagree", "corrected"), vals):
                self.assertAlmostEqual(r[key], w, delta=HALF, msg=f"t={t} {key}")
        # exact expectations of the model: q + (1-q)t, (1-q)t, q/2 + (1-q)t, q
        self.assertAlmostEqual(0.3 + 0.7 * 0.5, 0.65)
        self.assertAlmostEqual(0.15 + 0.7 * 0.6, 0.57)


class TestAgreement(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(GE.cohen_kappa([[45, 5], [10, 40]]), 0.7)
        self.assertAlmostEqual(0.50 * 0.55 + 0.50 * 0.45, 0.5)
        self.assertAlmostEqual(GE.cohen_kappa([[85, 5], [5, 5]]), 0.08 / 0.18)
        self.assertAlmostEqual(0.08 / 0.18, 0.444, places=3)
        self.assertAlmostEqual(0.9 * 0.9 + 0.1 * 0.1, 0.82)

    def test_raters(self):
        r = GE.rater_experiment()
        self.assertAlmostEqual(r["expected_agree"], 0.82)
        self.assertAlmostEqual(r["hh_agree"], 0.8310, places=4)
        self.assertAlmostEqual(r["jh_agree"], 0.8185, places=4)
        self.assertAlmostEqual(r["hh_kappa"], 0.6053, places=4)
        self.assertAlmostEqual(r["jh_kappa"], 0.5774, places=4)
        self.assertAlmostEqual(GE.majority_accuracy(0.9), 0.972)
        self.assertAlmostEqual(0.9 ** 3, 0.729)
        self.assertAlmostEqual(3 * 0.9 ** 2 * 0.1, 0.243)

    def test_exercise_c2(self):
        p_e = 0.725 * 0.675 + 0.275 * 0.325
        self.assertAlmostEqual(p_e, 0.57875)
        self.assertAlmostEqual(GE.cohen_kappa([[120, 25], [15, 40]]), (0.8 - 0.57875) / (1 - 0.57875))
        self.assertAlmostEqual((0.8 - 0.57875) / (1 - 0.57875), 0.5252, places=4)


class TestGate(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertEqual(sum(math.comb(16, i) for i in range(5)), 2517)
        self.assertAlmostEqual(2517 / 65536, 0.0384, places=4)
        self.assertEqual(sum(math.comb(15, i) for i in range(6)), 4944)
        self.assertAlmostEqual(4944 / 32768, 0.1509, places=4)
        old = np.array([True] * 12 + [False] * 4 + [True] * 100 + [False] * 84)
        new = np.array([False] * 12 + [True] * 4 + [True] * 100 + [False] * 84)
        self.assertTrue(GE.regression_gate(old, new))
        old2 = np.array([True] * 10 + [False] * 5 + [True] * 100 + [False] * 85)
        new2 = np.array([False] * 10 + [True] * 5 + [True] * 100 + [False] * 85)
        self.assertFalse(GE.regression_gate(old2, new2))
        self.assertEqual((12 - 4) / 200, 0.04)
        self.assertEqual((10 - 5) / 200, 0.025)

    def test_figure(self):
        c = GE.gate_curve()
        series = {"gate:n200": c[200], "gate:n500": c[500], "gate:n1000": c[1000],
                  "gate:naive200": [(d, float(v)) for d, v in c["naive200"]]}
        for name, pts in series.items():
            fig = _figure_points(name)
            for lang in ("vi", "en"):
                self.assertEqual(fig[lang], [(float(d), float(v)) for d, v in pts], f"{lang} {name}")
        self.assertEqual([v for _, v in c[200]][0], 0.035)
        self.assertEqual([v for _, v in c[500]][0], 0.042)
        self.assertEqual([v for _, v in c[1000]][0], 0.053)
        self.assertEqual(dict(c["naive200"])[0.0], 0.292)
        self.assertEqual(dict(c[200])[0.03], 0.19)
        self.assertEqual(dict(c[1000])[0.03], 0.604)
        self.assertEqual(dict(c[1000])[0.05], 0.921)


class TestBenchmarks(unittest.TestCase):
    def setUp(self):
        _needs_libs()

    def test_worked_example(self):
        self.assertAlmostEqual(math.sqrt(0.21 / 500), 0.020494, places=6)
        self.assertAlmostEqual(GE.expected_max_normal(20), 1.8675, places=4)
        self.assertAlmostEqual(0.020494 * 1.8675, 0.0383, places=4)
        r = GE.winners_curse(20)
        self.assertAlmostEqual(r["winner"], 0.7380, places=4)
        self.assertAlmostEqual(r["fresh"], 0.6999, places=4)

    def test_growth_with_k(self):
        sigma = math.sqrt(0.21 / 500)
        for k, sim, pred in ((5, 0.7237, 0.7238), (20, 0.7380, 0.7383), (100, 0.7507, 0.7514)):
            self.assertAlmostEqual(GE.winners_curse(k)["winner"], sim, places=4)
            self.assertAlmostEqual(0.7 + sigma * GE.expected_max_normal(k), pred, places=4)
        self.assertAlmostEqual(math.sqrt(0.75 * 0.25 / 500), 0.019, places=3)   # plainwords: about 2 points


if __name__ == "__main__":
    unittest.main()
